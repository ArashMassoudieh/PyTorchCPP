#!/usr/bin/env python3
"""D1 (frozen protocol, NOT yet executed on real data): daily fit-length comparison, reusing stored calibrations.
Fit windows (all scored on the SAME windows 2019-01-01..2023-10-14 and 2019-01-01..2021-12-31):
  1 year       : 2015-01-01..2015-12-31                -> THREE NEW differential-evolution calibrations (DE seeds 0,1,2)
  ~6.25 years  : October 2008..2014-12-31              -> stored calibrations (daily_hybrid_dev.json); ridge replay only, NO calibration
  ~10.25 years : October 2008..2018-12-31              -> stored calibrations (daily_hybrid_confirm.json); ridge replay only, NO calibration
The frozen functions (physics sim, DE, objective, ridge, bootstrap, reference features) are IMPORTED from analysis_20261206/daily_hybrid.py and
daily_simulation_reference.py and are never edited or re-implemented. Before any new calibration the stored dev and confirm results are REPLAYED and must be
reproduced to 1e-9; every pinned input is verified by full SHA-256; the number of objective calls is counted and hard-capped.
  execute : daily_hybrid_fitlength.py --protocol d1_protocol.json --mode execute  DAILY.csv NEW_OUT.json
  selftest: same with --mode selftest on SYNTHETIC data (q_source=synthetic) and a synthetic protocol; refuses real data.  'execute' refuses synthetic data.
Correction round 1: (1) ONE wall-clock deadline (protocol limits.wall_seconds_total) covers the ENTIRE run - pin verification, replay, calibration, scoring, bootstrap and output -
via a real-time interval timer, and the calibration workers are terminated; (2) an EXCLUSIVE, PERSISTENT launch claim <protocol>.LAUNCH_CLAIM.json is created (O_EXCL) after the pins/mode/
output checks and BEFORE any replay or calibration; a claim that already exists refuses the launch for good (new protocol + approval required); (3) every failure after the claim - including a
timeout - writes an exclusive <protocol>.FAILURE_RECEIPT.json and a success writes <protocol>.COMPLETION_RECEIPT.json; the claim is never deleted."""
import argparse,datetime,hashlib,json,multiprocessing as mp,os,resource,signal,socket,sys,time
from pathlib import Path
import numpy as np,pandas as pd
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Stop(Exception):pass
class WallClock(Exception):pass
def fail(msg):raise Stop(msg)
STATE=dict(stage='startup',claim_made=False,t0=time.monotonic())
_DE=dict()   # set by run() before the pool forks: H (frozen module), per_seed (call budget), address_space (bytes)
class CallCap(Exception):pass
def de_counted(args):
    """Worker: runs the FROZEN differential evolution with a counting wrapper around the frozen objective; hard-caps and verifies the number of objective calls.
    Module-level so multiprocessing can pickle it."""
    H=_DE['H'];resource.setrlimit(resource.RLIMIT_AS,(_DE['address_space'],)*2)
    orig=H.objective;state=dict(n=0)
    def counting(p,r,dy,q24_,f):
        state['n']+=1
        if state['n']>_DE['per_seed']:raise CallCap('objective-call cap exceeded')
        v=orig(p,r,dy,q24_,f)
        if not np.isfinite(v):raise FloatingPointError('non-finite objective')
        return v
    H.objective=counting
    try:seed,params,fv=H.de(args)
    finally:H.objective=orig
    return seed,params,fv,state['n']
def utcnow():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def on_alarm(signum,frame):raise WallClock(f'wall-time cap exceeded (stage: {STATE["stage"]}, elapsed {time.monotonic()-STATE["t0"]:.1f} s)')
def stage(name):STATE['stage']=name
def exclusive_json(path,obj):
    fd=os.open(str(path),os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o644)   # raises FileExistsError if it already exists - never overwrites
    with os.fdopen(fd,'w') as f:f.write(json.dumps(obj,indent=1,default=float)+'\n');f.flush();os.fsync(f.fileno())
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--protocol',required=True);ap.add_argument('--mode',choices=['execute','selftest'],required=True);ap.add_argument('daily');ap.add_argument('out');A=ap.parse_args()
    proto=json.loads(Path(A.protocol).read_text());assert proto['schema']=='DailyFitLengthProtocol-v1'
    wall=float(proto['limits']['wall_seconds_total'])
    signal.signal(signal.SIGALRM,on_alarm);signal.setitimer(signal.ITIMER_REAL,wall)   # ONE deadline for the whole run, started before the first hash is computed
    deadline=STATE['t0']+wall
    CLAIM=Path(str(A.protocol)+'.LAUNCH_CLAIM.json');FAILURE=Path(str(A.protocol)+'.FAILURE_RECEIPT.json');COMPLETION=Path(str(A.protocol)+'.COMPLETION_RECEIPT.json')
    # ------------------------------------------------------------ pins: every input verified by FULL sha256 before anything runs
    stage('pins');pins=proto['pins']
    if Path(A.out).exists():fail('refusing existing output')
    for name,info in pins.items():
        if not Path(info['path']).is_file():fail(f'pinned file missing: {name}')
        if sha(info['path'])!=info['sha256']:fail(f'pinned file hash mismatch: {name}')
    if sha(__file__)!=proto['script_sha256']:fail('this script differs from the protocol-pinned script')
    if sha(A.daily)!=pins['daily_csv']['sha256']:fail('daily csv is not the pinned input')
    d=pd.read_csv(A.daily,index_col=0,parse_dates=True);synthetic=bool((d.q_source=='synthetic').all());real=bool((d.q_source!='synthetic').any())
    if A.mode=='execute' and synthetic:fail('execute mode refuses synthetic data')
    if A.mode=='selftest' and real:fail('selftest mode refuses real data')
    # ------------------------------------------------------------ exclusive persistent launch claim: BEFORE any replay or calibration; never deleted
    stage('claim')
    try:exclusive_json(CLAIM,dict(schema='DailyFitLengthLaunchClaim-v1',utc=utcnow(),pid=os.getpid(),host=socket.gethostname(),mode=A.mode,protocol_sha256=sha(A.protocol),script_sha256=sha(__file__),
        daily_csv_sha256=sha(A.daily),output=str(A.out),wall_seconds_total=wall,note='This claim is permanent. A second launch of this protocol is refused whether this attempt succeeds, fails or times out.'))
    except FileExistsError:fail(f'launch claim already exists ({CLAIM.name}): this protocol has already been launched; a new protocol and a new approval are required')
    STATE['claim_made']=True
    try:
        result=run(A,proto,pins,d,synthetic,deadline,wall)
        stage('output');out=Path(A.out)
        with out.open('x') as f:f.write(json.dumps(result,indent=1,default=float)+'\n')   # exclusive create
        exclusive_json(COMPLETION,dict(schema='DailyFitLengthCompletionReceipt-v1',utc=utcnow(),claim=CLAIM.name,output=str(out),output_sha256=sha(out),verdict=result['rule_outcome']['verdict'],wall_seconds=round(time.monotonic()-STATE['t0'],1)))
        signal.setitimer(signal.ITIMER_REAL,0)
        print('DONE',result['rule_outcome']['verdict'],'dNSE(10.25y-1y, H2, seed0) =',round(result['rule_outcome']['primary']['dNSE_10y_minus_1y'],4),'calls',result['objective_calls'],'wall',result['wall_seconds'],'s')
    except BaseException as e:
        signal.setitimer(signal.ITIMER_REAL,0)
        try:exclusive_json(FAILURE,dict(schema='DailyFitLengthFailureReceipt-v1',utc=utcnow(),claim=CLAIM.name,stage=STATE['stage'],error=type(e).__name__+': '+str(e),elapsed_seconds=round(time.monotonic()-STATE['t0'],1),
            output_written=Path(A.out).exists(),note='Attempt consumed. No retry without a new protocol and approval.'))
        except FileExistsError:pass
        raise
def run(A,proto,pins,d,synthetic,deadline,wall):
    stage('imports')
    sys.path.insert(0,str(Path(pins['daily_hybrid_py']['path']).parent));sys.path.insert(0,str(Path(pins['daily_reference_py']['path']).parent))
    import daily_hybrid as H                       # frozen (imported)
    from daily_simulation_reference import design,metrics,monthly,SPIN
    # frozen constants must be what the protocol states
    assert [list(b) for b in H.BOUNDS.tolist()]==proto['de']['bounds'] and H.NAMES==proto['de']['param_names'] and H.SEEDS==proto['de']['seeds'],'frozen bounds/names/seeds differ from the protocol'
    NP,GENS=proto['de']['population'],proto['de']['generations'];PER_SEED=NP+GENS*NP;TOTAL=PER_SEED*len(H.SEEDS)
    assert PER_SEED==proto['de']['objective_calls_per_seed'] and TOTAL==proto['de']['objective_call_cap_total']
    assert 'NP=54' in Path(pins['daily_hybrid_py']['path']).read_text().replace(' ','') and 'range(160)' in Path(pins['daily_hybrid_py']['path']).read_text(),'frozen DE budget differs from the protocol'
    rain=d.rain_mm.values.astype(float);doy=d.index.dayofyear.values;q=d.q_mm_h.values;lab=np.array([str(t)[:10] for t in d.index]);idx=pd.DatetimeIndex(d.index.tz_convert(None))
    assert lab[-1]<='2023-10-14' and len(d)>SPIN;q24=np.where(np.isfinite(q),q*24,np.nan);RX=design(rain,doy,True,True)
    WINDOWS=proto['evaluation_windows'];FITS=proto['fit_windows']
    def fitmask(a,b):return (lab>=a)&(lab<=b)&(np.arange(len(d))>=SPIN)&np.isfinite(q)
    def scoremask(a,b):return (lab>=a)&(lab<=b)&np.isfinite(q)
    def predictions(params,fit):
        qp,sat,qf,qg=H.sim(params,rain,doy);qp=qp/24
        return dict(phys=qp,H2=H.ridge_predict(np.column_stack([RX,qp,sat,qf/24,qg/24]),q,fit))
    def refpred(fit):return H.ridge_predict(RX,q,fit)
    def score(pred,a,b):
        sc=scoremask(a,b);o=q[sc];m=metrics(o,pred[sc]);m['monthly']=monthly(idx[sc],o,pred[sc]);return m
    stored={k:json.loads(Path(pins[k]['path']).read_text()) for k in ('stored_dev','stored_confirm')}
    # ------------------------------------------------------------ 1. REPLAY stored calibrations (no DE) and require reproduction of the stored metrics
    def replay(st_name,fitw):
        st=stored['stored_'+st_name];fit=fitmask(*fitw);out={};ref=refpred(fit)
        for cal in st['calibration']:
            p=[cal['params'][n] for n in H.NAMES];P=predictions(p,fit);out[cal['seed']]=dict(params=cal['params'],preds=P)
        for w,wd in st['windows'].items():
            a,b={'dev_2015_2018':('2015-01-01','2018-12-31'),'confirm_2019_2021':('2019-01-01','2021-12-31'),'confirm_2019_2023':('2019-01-01','2023-10-14')}[w]
            m=score(ref,a,b);r=wd['reference']
            if not(abs(m['NSE']-r['NSE'])<1e-9 and abs(m['PBIAS']-r['PBIAS'])<1e-9 and m['n']==r['n']):fail(f'replay mismatch ({st_name}/{w}/reference)')
            for variant in ('phys','H2'):
                for rec in wd[variant]:
                    m=score(out[rec['seed']]['preds'][variant],a,b)
                    if not(abs(m['NSE']-rec['NSE'])<1e-9 and abs(m['PBIAS']-rec['PBIAS'])<1e-9 and m['n']==rec['n']):fail(f'replay mismatch ({st_name}/{w}/{variant}/seed {rec["seed"]})')
        return fit,ref,out
    stage('replay')
    fit_dev,ref_dev,rep_dev=replay('dev',(FITS['dev_6y']['start'],FITS['dev_6y']['end']))
    fit_cf,ref_cf,rep_cf=replay('confirm',(FITS['confirm_10y']['start'],FITS['confirm_10y']['end']))
    # ------------------------------------------------------------ 2. the ONLY new calibrations: 3 DE runs on the one-year window, with a hard objective-call cap
    stage('calibration')
    fit_1y=fitmask(FITS['one_year']['start'],FITS['one_year']['end']);n1=int(fit_1y.sum())
    if A.mode=='execute' and n1!=proto['one_year_expected_valid_days']:fail(f'one-year window has {n1} valid days, protocol expects {proto["one_year_expected_valid_days"]}')
    _DE.update(H=H,per_seed=PER_SEED,address_space=proto['limits']['address_space_bytes_per_worker'])
    pool=mp.Pool(len(H.SEEDS))
    try:
        remaining=max(0.001,deadline-time.monotonic())
        cal=pool.map_async(de_counted,[(s,rain,doy,q24,fit_1y) for s in H.SEEDS]).get(timeout=remaining)
    except mp.TimeoutError:fail(f'wall-time cap exceeded (stage: calibration, elapsed {time.monotonic()-STATE["t0"]:.1f} s)')
    except (Stop,WallClock):raise
    except Exception as e:fail(f'calibration stopped: {e!r}')
    finally:pool.terminate();pool.join()   # workers never outlive the attempt
    calls={int(s):n for s,_,_,n in cal}
    if any(n!=PER_SEED for n in calls.values()) or sum(calls.values())!=TOTAL:fail(f'objective call count {calls} differs from the frozen budget {PER_SEED}/seed, {TOTAL} total')
    new1y={int(s):dict(params=dict(zip(H.NAMES,p)),objective=float(fv),preds=predictions(list(p),fit_1y)) for s,p,fv,_ in cal}
    for s,v in new1y.items():
        for k,x in v['preds'].items():
            if not np.all(np.isfinite(x)):fail(f'non-finite prediction (1y, seed {s}, {k})')
    ref_1y=refpred(fit_1y)
    # ------------------------------------------------------------ 3. scoring on the fixed evaluation windows + frozen decision statistic
    stage('scoring')
    res=dict(schema='DailyFitLengthResult-v1',mode=A.mode,synthetic=synthetic,protocol_sha256=sha(A.protocol),script_sha256=sha(__file__),daily_csv_sha256=sha(A.daily),pins={k:v['sha256'] for k,v in pins.items()},
             objective_calls=calls,calibrated_new=dict(fit_window=FITS['one_year'],n_valid_days=n1,seeds={str(s):dict(params=v['params'],objective=v['objective']) for s,v in new1y.items()}),replay_checks='stored dev and confirm metrics reproduced to 1e-9',windows={})
    sets={'1y':(ref_1y,new1y),'6.25y':(ref_dev,{s:dict(preds=v['preds']) for s,v in rep_dev.items()}),'10.25y':(ref_cf,{s:dict(preds=v['preds']) for s,v in rep_cf.items()})}
    for wname,(a,b) in WINDOWS.items():
        sc=scoremask(a,b);o=q[sc];wr=dict(n_days=int(sc.sum()),fit_lengths={})
        for fl,(ref,cs) in sets.items():
            e=dict(reference=score(ref,a,b))
            for variant in ('phys','H2'):e[variant]=[dict(seed=s,**score(cs[s]['preds'][variant],a,b)) for s in sorted(cs)]
            wr['fit_lengths'][fl]=e
        stat={}
        for variant in ('H2','reference'):
            for s in sorted(new1y):
                pl=(ref_cf if variant=='reference' else rep_cf[s]['preds']['H2'])[sc];ps=(ref_1y if variant=='reference' else new1y[s]['preds']['H2'])[sc]
                lo,hi,pw=H.boot(o,pl,ps,idx[sc]);nse=lambda p:1-((o-p)**2).sum()/((o-o.mean())**2).sum()
                stat[f'{variant}|seed{s}']=dict(dNSE_10y_minus_1y=float(nse(pl)-nse(ps)),boot_5=lo,boot_95=hi,P_gt0=pw,rule_supported=bool(nse(pl)-nse(ps)>=proto['rule']['min_dNSE'] and lo>0))
                if variant=='reference':break   # reference has no DE seed dependence on the 10y side; 1y reference uses no calibration
        wr['decision_statistic_10y_minus_1y']=stat;res['windows'][wname]=wr
    prim=res['windows'][proto['rule']['primary_window']]['decision_statistic_10y_minus_1y']['H2|seed0']
    agree=len({res['windows'][proto['rule']['primary_window']]['decision_statistic_10y_minus_1y'][f'H2|seed{s}']['rule_supported'] for s in sorted(new1y)})==1
    res['rule_outcome']=dict(rule=proto['rule']['text'],primary=prim,seeds_agree=agree,verdict=('SUPPORTED' if prim['rule_supported'] and agree else ('NOT SUPPORTED' if agree else 'UNSTABLE ACROSS DE SEEDS')))
    res['wall_seconds']=round(time.monotonic()-STATE['t0'],1)
    if time.monotonic()>deadline:raise WallClock(f'wall-time cap exceeded (stage: scoring, elapsed {res["wall_seconds"]} s)')
    return res
if __name__=='__main__':
    try:main()
    except (Stop,WallClock) as e:print('FAIL',e);sys.exit(1)
    except Exception as e:print('FAIL',type(e).__name__+':',e);sys.exit(1)
