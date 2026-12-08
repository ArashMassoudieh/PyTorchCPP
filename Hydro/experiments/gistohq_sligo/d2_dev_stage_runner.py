#!/usr/bin/env python3
"""D2 development-stage runner: EXACTLY six fits {ffn,lstm} x seeds {42,43,44}, no retries. NOT yet executed on real data.
  d2_dev_stage_runner.py --protocol d2_protocol.json --mode execute|selftest NEW_ROOT_DIR
Guarantees: (1) the job table in the protocol must be exactly the six frozen (family, seed) pairs in the frozen order and every seed is parsed strictly BEFORE anything runs;
(2) every pinned input (trainer, verifier, CSV gate, daily.csv, physics file, stored dev result, this script) is verified by full SHA-256; (3) an exclusive persistent STAGE claim is created
before the first fit and never deleted; (4) each fit has its own exclusive persistent claim BEFORE training, and its own completion or failure receipt; (5) any failure - trainer error, timeout,
memory limit, artifact cap, verifier FAIL, or the stage wall-clock - stops the stage immediately with a stage failure receipt (no retry, no skipping ahead); (6) limits: per-fit wall time (ONE deadline shared by training and reload verification: each child gets only the REMAINING time), whole-stage
wall time (interval timer, child process group killed), RESIDENT memory per child (sampled every 20 ms from /proc, child process group killed when exceeded; the peak is recorded), a SEPARATE virtual
address-space ceiling per child, artifact bytes per fit, one thread; (7) after all six verified fits the FROZEN advancement rule is evaluated
and result.json is written exclusively. Receipts live next to the protocol: <protocol>.STAGE_CLAIM.json, .STAGE_FAILURE_RECEIPT.json, .STAGE_COMPLETION_RECEIPT.json, .FIT_CLAIM.<fam>_s<seed>.json,
.FIT_FAILURE.<fam>_s<seed>.json, .FIT_COMPLETION.<fam>_s<seed>.json."""
import argparse,datetime,hashlib,json,os,resource,signal,socket,subprocess,sys,time
from pathlib import Path
import numpy as np,pandas as pd
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
FROZEN_JOBS=[('ffn',42),('ffn',43),('ffn',44),('lstm',42),('lstm',43),('lstm',44)]
class Stop(Exception):pass
class WallClock(Exception):pass
def fail(msg):raise Stop(msg)
STATE=dict(stage='startup',t0=time.monotonic(),child=None,fit=None)
def utcnow():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def exclusive_json(path,obj):
    fd=os.open(str(path),os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o644)
    with os.fdopen(fd,'w') as f:f.write(json.dumps(obj,indent=1,default=float)+'\n');f.flush();os.fsync(f.fileno())
def kill_child():
    c=STATE.get('child')
    if c is not None and c.poll() is None:
        try:os.killpg(os.getpgid(c.pid),signal.SIGKILL)
        except ProcessLookupError:pass
        try:c.wait(timeout=10)
        except Exception:pass
def on_alarm(signum,frame):
    kill_child();raise WallClock(f'stage wall-time cap exceeded (stage: {STATE["stage"]}, fit: {STATE["fit"]}, elapsed {time.monotonic()-STATE["t0"]:.1f} s)')
def strict_seed(v):
    if isinstance(v,bool) or not isinstance(v,int):fail(f'job seed must be a JSON integer, got {v!r}')
    return v
def validate_jobs(proto):
    jobs=proto.get('jobs')
    if not isinstance(jobs,list) or len(jobs)!=6:fail(f'job table must contain exactly six jobs (got {len(jobs) if isinstance(jobs,list) else jobs!r})')
    got=[]
    for j in jobs:
        if not isinstance(j,dict) or set(j)!={'family','seed'}:fail(f'malformed job {j!r}')
        if j['family'] not in ('ffn','lstm'):fail(f'unknown family {j["family"]!r}')
        got.append((j['family'],strict_seed(j['seed'])))
    if got!=FROZEN_JOBS:fail(f'job table differs from the frozen table {FROZEN_JOBS}: got {got}')
    lim=proto['limits']
    for k in ('per_fit_wall_seconds','stage_wall_seconds','resident_bytes_per_child','address_space_bytes_per_child','artifact_bytes_per_fit'):
        if k not in lim or not isinstance(lim[k],(int,float)) or isinstance(lim[k],bool) or lim[k]<=0:fail(f'limit {k} must be present and positive')
    if lim['resident_bytes_per_child']>lim['address_space_bytes_per_child']:fail('resident-memory cap must not exceed the virtual address-space ceiling')
    if lim.get('retries',None)!=0 or lim.get('threads')!=1:fail('protocol must state retries=0 and threads=1')
def rss_bytes(pid):
    try:
        for line in open(f'/proc/{pid}/status'):
            if line.startswith('VmRSS:'):return int(line.split()[1])*1024
    except (FileNotFoundError,ProcessLookupError,PermissionError):return None
    return None
def run_child(cmd,limits,timeout,log,what):
    """Runs one child with: only the REMAINING time as its timeout, a sampled RESIDENT-memory cap (killed when exceeded), a separate virtual address-space ceiling, one thread. Returns (returncode, peak_rss_bytes)."""
    def pre():resource.setrlimit(resource.RLIMIT_AS,(int(limits['address_space_bytes_per_child']),)*2)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');cap=int(limits['resident_bytes_per_child']);peak=0;t0=time.monotonic()
    with open(log,'wb') as lf:
        c=subprocess.Popen([str(x) for x in cmd],stdout=lf,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=pre,env=env);STATE['child']=c
        while True:
            try:rc=c.wait(timeout=0.02)
            except subprocess.TimeoutExpired:
                r=rss_bytes(c.pid)
                if r is not None:
                    peak=max(peak,r)
                    if r>cap:
                        kill_child();STATE['child']=None;raise Stop(f'{what}: resident-memory cap exceeded (sampled RSS {r} bytes > cap {cap} bytes); child killed')
                if time.monotonic()-t0>timeout:
                    kill_child();STATE['child']=None;raise Stop(f'{what}: per-fit wall limit exceeded (training and reload verification share one deadline of {limits["per_fit_wall_seconds"]} s; this child had {timeout:.2f} s left); child killed')
                continue
            break
        STATE['child']=None
    return rc,peak
def metrics(o,p):
    nse=1-((o-p)**2).sum()/((o-o.mean())**2).sum();return dict(NSE=float(nse),R2=float(np.corrcoef(o,p)[0,1]**2),PBIAS=float(100*(p.sum()-o.sum())/o.sum()),n=int(len(o)))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--protocol',required=True);ap.add_argument('--mode',choices=['execute','selftest'],required=True);ap.add_argument('root');A=ap.parse_args()
    proto=json.loads(Path(A.protocol).read_text());assert proto['schema']=='DailyHybridDevStageProtocol-v1'
    PRO=str(A.protocol);side=lambda s:Path(PRO+s);root=Path(A.root)
    # ---- 1. validation before ANYTHING is claimed or run
    STATE['stage']='validation';validate_jobs(proto)
    if root.exists():fail('refusing existing output root')
    pins=proto['pins']
    for name,info in pins.items():
        if not Path(info['path']).is_file():fail(f'pinned file missing: {name}')
        if sha(info['path'])!=info['sha256']:fail(f'pinned file hash mismatch: {name}')
    if sha(__file__)!=proto['script_sha256']:fail('this runner differs from the protocol-pinned runner')
    d=pd.read_csv(pins['daily_csv']['path'],index_col=0,parse_dates=True);synthetic=bool((d.q_source=='synthetic').all());real=bool((d.q_source!='synthetic').any())
    if A.mode=='execute' and synthetic:fail('execute mode refuses synthetic data')
    if A.mode=='selftest' and real:fail('selftest mode refuses real data')
    rc=subprocess.run([pins['validate_csv']['path'],pins['daily_csv']['path']],capture_output=True,text=True)
    if rc.returncode!=0 or not rc.stdout.startswith('VALID'):fail('daily csv failed the strict reader gate: '+(rc.stderr or rc.stdout).strip())
    lim=proto['limits'];signal.signal(signal.SIGALRM,on_alarm)
    # ---- 2. persistent stage claim, then ONE whole-stage timer
    STATE['stage']='claim'
    try:exclusive_json(side('.STAGE_CLAIM.json'),dict(schema='D2StageClaim-v1',utc=utcnow(),pid=os.getpid(),host=socket.gethostname(),mode=A.mode,protocol_sha256=sha(PRO),script_sha256=sha(__file__),root=str(root),jobs=FROZEN_JOBS,limits=lim,
        note='Permanent. A second launch of this protocol is refused whether this attempt succeeds, fails or times out. No retries.'))
    except FileExistsError:fail('stage claim already exists: this protocol has already been launched; a new protocol and approval are required')
    STATE['t0']=time.monotonic();signal.setitimer(signal.ITIMER_REAL,float(lim['stage_wall_seconds']));completed=[]
    try:
        root.mkdir(parents=True);(root/'fits').mkdir()
        for fam,seed in FROZEN_JOBS:
            tag=f'{fam}_s{seed}';STATE['stage']=f'fit {tag}';STATE['fit']=tag;fitdir=root/'fits'/tag;t_fit=time.monotonic();fit_deadline=t_fit+float(lim['per_fit_wall_seconds'])
            def remaining(step):
                r=fit_deadline-time.monotonic()
                if r<=0:fail(f'{step}: per-fit wall limit exhausted before the step started (training and reload verification share one deadline of {lim["per_fit_wall_seconds"]} s)')
                return r
            try:exclusive_json(side(f'.FIT_CLAIM.{tag}.json'),dict(schema='D2FitClaim-v1',utc=utcnow(),pid=os.getpid(),family=fam,seed=seed,bundle=str(fitdir/'bundle'),attempt=1,note='One attempt only.'))
            except FileExistsError:fail(f'fit claim already exists for {tag}: a prior attempt consumed it')
            try:
                fitdir.mkdir();bundle=fitdir/'bundle'
                rcode,peak_t=run_child([pins['trainer']['path'],fam,str(seed),'dev',pins['daily_csv']['path'],pins['physics_file']['path'],bundle],lim,remaining('training'),fitdir/'trainer.log','training')
                if rcode!=0:fail(f'trainer exited with code {rcode}: '+(fitdir/'trainer.log').read_text().strip().splitlines()[-1] if (fitdir/'trainer.log').read_text().strip() else f'trainer exited with code {rcode}')
                size=sum(f.stat().st_size for f in bundle.rglob('*') if f.is_file())
                if size>lim['artifact_bytes_per_fit']:fail(f'artifact bytes {size} exceed the cap {lim["artifact_bytes_per_fit"]}')
                rcode,peak_v=run_child([pins['verifier']['path'],bundle,pins['daily_csv']['path'],pins['physics_file']['path'],fitdir/'verify_report.txt'],lim,remaining('reload verification'),fitdir/'verifier.log','reload verification')
                vlog=(fitdir/'verifier.log').read_text().strip()
                if rcode!=0 or not vlog.startswith('PASS'):fail('fresh-process reload verifier did not PASS: '+vlog.splitlines()[-1] if vlog else 'verifier produced no output')
                if time.monotonic()>fit_deadline:fail(f'per-fit wall limit of {lim["per_fit_wall_seconds"]} s exceeded in total (training + reload verification + checks)')
                exclusive_json(side(f'.FIT_COMPLETION.{tag}.json'),dict(schema='D2FitCompletion-v1',utc=utcnow(),family=fam,seed=seed,bundle_manifest_sha256=sha(bundle/'manifest.csv'),verify_report_sha256=sha(fitdir/'verify_report.txt'),artifact_bytes=size,
                    trainer_peak_sampled_rss_bytes=peak_t,verifier_peak_sampled_rss_bytes=peak_v,wall_seconds_training_plus_verification=round(time.monotonic()-t_fit,2)))
                completed.append(tag)
            except BaseException as e:
                kill_child()
                try:exclusive_json(side(f'.FIT_FAILURE.{tag}.json'),dict(schema='D2FitFailure-v1',utc=utcnow(),family=fam,seed=seed,error=type(e).__name__+': '+str(e),wall_seconds=round(time.monotonic()-t_fit,1),note='No retry.'))
                except FileExistsError:pass
                raise
        # ---- 3. frozen advancement rule (all six verified fits exist)
        STATE['stage']='scoring';STATE['fit']=None
        stored=json.loads(Path(pins['stored_dev']['path']).read_text());ref=stored['windows']['dev_2015_2018']['reference'];bar=ref['NSE']+proto['rule']['min_gain_nse']
        h2=[r['NSE'] for r in stored['windows']['dev_2015_2018']['H2']]
        res=dict(schema='D2DevStageResult-v1',mode=A.mode,synthetic=synthetic,protocol_sha256=sha(PRO),script_sha256=sha(__file__),reference_nse=ref['NSE'],bar=bar,rule=proto['rule']['text'],h2_physics_kernel_nse_reported_not_gating=h2,families={})
        for fam in ('ffn','lstm'):
            per={};preds=[];obs=None;dates=None
            for seed in (42,43,44):
                p=pd.read_csv(root/'fits'/f'{fam}_s{seed}'/'bundle'/'predictions.csv')
                if dates is None:dates=list(p.date);obs=p.observed.values
                elif list(p.date)!=dates or not np.array_equal(p.observed.values,obs):fail(f'seeds disagree on dates/observations for {fam}')
                per[str(seed)]=metrics(p.observed.values,p.predicted.values);preds.append(p.predicted.values)
            ens=metrics(obs,np.mean(preds,axis=0));res['families'][fam]=dict(per_seed=per,ensemble=ens,advances=bool(ens['NSE']>=bar),practical_gate=bool(ens['NSE']>0.7 and ens['R2']>0.7 and abs(ens['PBIAS'])<=2))
        res['verdict']={f:('ADVANCES: ensemble NSE >= bar; a separate approval is needed for any confirmation' if v['advances'] else 'DOES NOT ADVANCE: stop; confirmation stays closed') for f,v in res['families'].items()}
        with (root/'result.json').open('x') as f:f.write(json.dumps(res,indent=1,default=float)+'\n')
        signal.setitimer(signal.ITIMER_REAL,0)
        exclusive_json(side('.STAGE_COMPLETION_RECEIPT.json'),dict(schema='D2StageCompletion-v1',utc=utcnow(),fits_completed=completed,result_sha256=sha(root/'result.json'),wall_seconds=round(time.monotonic()-STATE['t0'],1)))
        print('DONE',{f:v for f,v in res['verdict'].items()},'ensemble NSE',{f:round(v['ensemble']['NSE'],4) for f,v in res['families'].items()},'bar',round(bar,4))
    except BaseException as e:
        signal.setitimer(signal.ITIMER_REAL,0);kill_child()
        try:exclusive_json(side('.STAGE_FAILURE_RECEIPT.json'),dict(schema='D2StageFailure-v1',utc=utcnow(),stage=STATE['stage'],fit=STATE['fit'],error=type(e).__name__+': '+str(e),completed_fits=completed,not_run=[f'{a}_s{b}' for a,b in FROZEN_JOBS if f'{a}_s{b}' not in completed and f'{a}_s{b}'!=STATE['fit']],
            elapsed_seconds=round(time.monotonic()-STATE['t0'],1),note='Stage consumed. No retry without a new protocol and approval.'))
        except FileExistsError:pass
        raise
if __name__=='__main__':
    try:main()
    except (Stop,WallClock) as e:print('FAIL',e);sys.exit(1)
    except Exception as e:print('FAIL',type(e).__name__+':',e);sys.exit(1)
