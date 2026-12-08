#!/usr/bin/env python3
"""Targeted tests of d2_dev_stage_runner.py: job table, strict seeds, persistent claims/receipts, no retries, limits, pins. Stand-in trainer/verifier for the fast tests; ONE integration run with the real
binaries on SYNTHETIC data (S1). Real data is never trained on; the real CSV is only read for the 'selftest refuses real data' check.
  d2_runner_tests.py BIN_DIR SCRATCH SYNTH.csv SYNTH_PHYSICS.txt SYNTH_STORED_DEV.json ACCEPTED_VAL_DIR REAL_CSV REAL_PHYSICS EVIDENCE.json"""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
BIN,SCR,CSV,PHYS,STORED,ACC,RCSV,RPHYS,EVID=[Path(a) for a in sys.argv[1:10]];SCR.mkdir(parents=True,exist_ok=True)
HERE=Path(__file__).resolve().parent;RUN=HERE/'d2_dev_stage_runner.py';MK=HERE/'make_d2_protocol.py';FT,FV=HERE/'d2_fake_trainer.py',HERE/'d2_fake_verifier.py'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();results=[]
def rec(name,ok,detail=''):results.append(dict(test=name,passed=bool(ok),detail=str(detail)));print(('OK   ' if ok else 'FAIL ')+name.ljust(84)+str(detail)[:80],flush=True)
SIDE=lambda p,s:Path(str(p)+s)
def protocol(tag,fake=True,edit=None,csv=CSV,phys=PHYS):
    p=SCR/f'{tag}_protocol.json'
    for f in SCR.glob(f'{tag}_protocol.json*'):f.unlink()
    t,v=(FT,FV) if fake else (BIN/'daily_hybrid_trainer',BIN/'daily_hybrid_reload_verifier')
    c=subprocess.run(['python3',MK,p,csv,phys,STORED,t,v,BIN/'daily_hybrid_validate_csv'],capture_output=True,text=True);assert c.returncode==0,c.stderr
    if edit:j=json.loads(p.read_text());edit(j);p.write_text(json.dumps(j,indent=1)+'\n')
    return p
def env(tag,beh=None):
    e=dict(os.environ,FAKE_LOG=str(SCR/f'{tag}_invocations.log'));(SCR/f'{tag}_invocations.log').write_text('')
    if beh is not None:(SCR/f'{tag}_behavior.json').write_text(json.dumps(beh));e['FAKE_BEHAVIOR']=str(SCR/f'{tag}_behavior.json')
    return e
def launch(p,tag,beh=None,mode='selftest',root=None):
    root=root or SCR/f'{tag}_root'
    if root.exists() and 'race' not in str(root):shutil.rmtree(root)
    return subprocess.Popen(['python3',RUN,'--protocol',p,'--mode',mode,root],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env(tag,beh)),root
def fin(pr):
    t=time.monotonic();o,_=pr.communicate();return pr.returncode,(o.strip().splitlines()[-1] if o.strip() else ''),time.monotonic()-t
def invocations(tag):return [l.split()[0] for l in (SCR/f'{tag}_invocations.log').read_text().splitlines() if l]
def orphans():return int(subprocess.run("ps -eo args | grep -E 'd2_fake_trainer' | grep -v grep | wc -l",shell=True,capture_output=True,text=True).stdout.strip())   # only the stand-in (the real-binary integration run is concurrent)
def no_claim(p):return not any(SIDE(p,s).exists() for s in ('.STAGE_CLAIM.json','.STAGE_FAILURE_RECEIPT.json','.STAGE_COMPLETION_RECEIPT.json'))
J=lambda *pairs:[dict(family=f,seed=s) for f,s in pairs]
FROZEN=[('ffn',42),('ffn',43),('ffn',44),('lstm',42),('lstm',43),('lstm',44)]
# ---- S1 (long, real binaries on synthetic data) runs in the background from the start
p_s1=protocol('s1',fake=False);pr_s1,root_s1=launch(p_s1,'s1')
# ---- J: job table / strict seeds / limits / pins: refused BEFORE any claim, nothing created
bad={'five jobs':J(*FROZEN[:5]),'seven jobs':J(*FROZEN,('ffn',42)),'duplicate job':J(*FROZEN[:2],('ffn',43),*FROZEN[3:]),'seed 45':J(*FROZEN[:2],('ffn',45),*FROZEN[3:]),'seed "42abc"':J(('ffn','42abc'),*FROZEN[1:]),
     'seed float 42.0':J(('ffn',42.0),*FROZEN[1:]),'seed true':J(('ffn',True),*FROZEN[1:]),'seed 042 as string':J(('ffn','042'),*FROZEN[1:]),'wrong order':J(*FROZEN[1:2],*FROZEN[:1],*FROZEN[2:]),'unknown family gru':J(('gru',42),*FROZEN[1:]),
     'lstm and ffn swapped':J(*FROZEN[3:],*FROZEN[:3])}
for name,jobs in bad.items():
    p=protocol('j_'+name.replace(' ','_').replace('"',''),edit=lambda j,jobs=jobs:j.update(jobs=jobs));pr,root=launch(p,'j');c,m,_=fin(pr)
    rec(f'J job table refused: {name}',c!=0 and ('job' in m or 'seed' in m or 'family' in m or 'table' in m) and no_claim(p) and not root.exists() and invocations('j')==[],m)
p=protocol('j_extra_key',edit=lambda j:j['jobs'][0].update(note='x'));pr,root=launch(p,'j');c,m,_=fin(pr);rec('J job entry with an extra key refused',c!=0 and 'malformed job' in m and no_claim(p),m)
for name,f in (('retries=1',lambda j:j['limits'].update(retries=1)),('threads=2',lambda j:j['limits'].update(threads=2)),('negative wall limit',lambda j:j['limits'].update(per_fit_wall_seconds=-1)),('zero artifact cap',lambda j:j['limits'].update(artifact_bytes_per_fit=0))):
    p=protocol('l_'+name.replace('=','').replace(' ','_'),edit=f);pr,root=launch(p,'j');c,m,_=fin(pr);rec(f'J limits refused: {name}',c!=0 and no_claim(p) and not root.exists(),m)
p=protocol('p_pin',edit=lambda j:j['pins']['physics_file'].update(sha256='0'*64));pr,root=launch(p,'j');c,m,_=fin(pr);rec('P pin hash mismatch refused before the claim',c!=0 and 'pinned file hash mismatch' in m and no_claim(p),m)
p=protocol('p_runner',edit=lambda j:j.update(script_sha256='1'*64));pr,root=launch(p,'j');c,m,_=fin(pr);rec('P runner differs from the pinned runner: refused before the claim',c!=0 and 'differs from the protocol-pinned runner' in m and no_claim(p),m)
p=protocol('p_exec');pr,root=launch(p,'j',mode='execute');c,m,_=fin(pr);rec('P execute mode on synthetic data refused before the claim',c!=0 and 'execute mode refuses synthetic data' in m and no_claim(p),m)
p=protocol('p_real',csv=RCSV,phys=RPHYS);pr,root=launch(p,'j',mode='selftest');c,m,_=fin(pr);rec('P selftest mode on REAL data refused before the claim (real csv only read)',c!=0 and 'selftest mode refuses real data' in m and no_claim(p) and invocations('j')==[],m)
(SCR/'existing_root').mkdir(exist_ok=True);p=protocol('p_root');pr=subprocess.Popen(['python3',RUN,'--protocol',p,'--mode','selftest',SCR/'existing_root'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env('j'));c,m,_=fin(pr);rec('P existing output root refused before the claim',c!=0 and 'existing output root' in m and no_claim(p),m)
# ---- C: claims
pc=protocol('c1');procs=[launch(pc,'c1',root=SCR/f'race_root_{i}')[0] for i in range(4)];r=[fin(p) for p in procs]
ok=[x for x in r if x[0]==0];ref=[x for x in r if x[0]!=0 and 'stage claim already exists' in x[1]]
rec('C stage race: 4 simultaneous launches -> exactly one proceeds, three refused by the claim',len(ok)==1 and len(ref)==3,[x[0] for x in r])
inv=invocations('c1');rec('C exactly six trainer invocations in total (one per frozen job, no extras)',sorted(inv)==sorted(f'{a}_s{b}' for a,b in FROZEN),inv)
rec('C six fit claims + six fit completions + one stage completion, no failure receipts',all(SIDE(pc,f'.FIT_CLAIM.{a}_s{b}.json').exists() and SIDE(pc,f'.FIT_COMPLETION.{a}_s{b}.json').exists() for a,b in FROZEN) and SIDE(pc,'.STAGE_COMPLETION_RECEIPT.json').exists() and not SIDE(pc,'.STAGE_FAILURE_RECEIPT.json').exists() and not list(SCR.glob('c1_protocol.json.FIT_FAILURE*')),'')
h=sha(SIDE(pc,'.STAGE_CLAIM.json'));pr,root=launch(pc,'c1b',root=SCR/'c1_again');c,m,_=fin(pr);rec('C relaunch after success refused; claim unchanged; no new invocations',c!=0 and 'stage claim already exists' in m and sha(SIDE(pc,'.STAGE_CLAIM.json'))==h and len(invocations('c1'))==6 and invocations('c1b')==[] and not (SCR/'c1_again').exists(),m)
res=json.loads(next(SCR.glob('race_root_*/result.json')).read_text());stored=json.loads(STORED.read_text());rec('C result.json: bar = stored reference NSE + 0.05; H2 reported but not used as the bar',abs(res['bar']-(stored['windows']['dev_2015_2018']['reference']['NSE']+0.05))<1e-12 and 'h2_physics_kernel_nse_reported_not_gating' in res,round(res['bar'],4))
# ---- F: per-fit claim, failures, no retries, verifier
pf=protocol('f1');(SIDE(pf,'.FIT_CLAIM.ffn_s43.json')).write_text('{"pre-existing": true}');pr,root=launch(pf,'f1');c,m,_=fin(pr);fr=json.loads(SIDE(pf,'.STAGE_FAILURE_RECEIPT.json').read_text()) if SIDE(pf,'.STAGE_FAILURE_RECEIPT.json').exists() else {}
rec('F pre-existing fit claim: stage stops at that fit, nothing trained for it; earlier fit kept; later fits NOT run; stage failure receipt names it (the claim belongs to the prior attempt, so no fit-failure receipt is written)',c!=0 and invocations('f1')==['ffn_s42'] and SIDE(pf,'.FIT_COMPLETION.ffn_s42.json').exists() and not SIDE(pf,'.FIT_FAILURE.ffn_s43.json').exists() and fr.get('fit')=='ffn_s43' and 'fit claim already exists' in fr.get('error','') and 'ffn_s44' in fr.get('not_run',[]),m)
pf2=protocol('f2');pr,root=launch(pf2,'f2',beh={'ffn_s43':'fail'});c,m,_=fin(pr);rec('F trainer failure: exactly ONE attempt for the failing job, no retry, later jobs not run, stage failure receipt',c!=0 and invocations('f2')==['ffn_s42','ffn_s43'] and SIDE(pf2,'.FIT_FAILURE.ffn_s43.json').exists() and SIDE(pf2,'.STAGE_FAILURE_RECEIPT.json').exists() and not SIDE(pf2,'.STAGE_COMPLETION_RECEIPT.json').exists(),invocations('f2'))
pr,root=launch(pf2,'f2');c,m,_=fin(pr);rec('F relaunch after a FAILED stage refused; nothing re-run',c!=0 and 'stage claim already exists' in m and invocations('f2')==[],m)
pf3=protocol('f3');pr,root=launch(pf3,'f3',beh={'ffn_s44':'badverify'});c,m,_=fin(pr);fr=json.loads(SIDE(pf3,'.FIT_FAILURE.ffn_s44.json').read_text()) if SIDE(pf3,'.FIT_FAILURE.ffn_s44.json').exists() else {}
rec('F verifier FAIL stops the stage (later fits not run)',c!=0 and 'verifier' in fr.get('error','') and invocations('f3')==['ffn_s42','ffn_s43','ffn_s44'],fr.get('error','')[:60])
# ---- M: limits
pm=protocol('m1',edit=lambda j:j['limits'].update(per_fit_wall_seconds=1));pr,root=launch(pm,'m1',beh={'ffn_s42':'sleep:8'});c,m,t=fin(pr);time.sleep(0.5)
rec('M per-fit wall limit: child killed, failure receipt, stage stops, no orphan process',c!=0 and 'per-fit wall limit' in json.loads(SIDE(pm,'.FIT_FAILURE.ffn_s42.json').read_text())['error'] and t<6 and orphans()==0,f'{t:.1f}s')
pm=protocol('m2',edit=lambda j:j['limits'].update(stage_wall_seconds=3));pr,root=launch(pm,'m2',beh={'ffn_s43':'sleep:20'});c,m,t=fin(pr);time.sleep(0.5);fr=json.loads(SIDE(pm,'.STAGE_FAILURE_RECEIPT.json').read_text()) if SIDE(pm,'.STAGE_FAILURE_RECEIPT.json').exists() else {}
rec('M whole-stage wall limit: enforced during a later fit, child killed, stage receipt names the fit, no orphan',c!=0 and 'stage wall-time cap exceeded' in m and fr.get('fit')=='ffn_s43' and orphans()==0 and t<8,f'{t:.1f}s')
pm=protocol('m3',edit=lambda j:j['limits'].update(artifact_bytes_per_fit=100000));pr,root=launch(pm,'m3',beh={'ffn_s42':'big:2000000'});c,m,t=fin(pr);rec('M artifact cap: oversized bundle stops the stage',c!=0 and 'artifact bytes' in json.loads(SIDE(pm,'.FIT_FAILURE.ffn_s42.json').read_text())['error'],m)
pm=protocol('m4',edit=lambda j:j['limits'].update(address_space_bytes_per_child=500*1024**2));pr,root=launch(pm,'m4',beh={'ffn_s42':'oom'});c,m,t=fin(pr);rec('M address-space limit: a child that exceeds it fails, stage stops',c!=0 and SIDE(pm,'.FIT_FAILURE.ffn_s42.json').exists() and invocations('m4')==['ffn_s42'],m)
rec('M one thread: every child sees OMP_NUM_THREADS=1',all('OMP=1' in l for l in (SCR/'c1_invocations.log').read_text().splitlines()),'')
# ---- S1 result
c,m,t=fin(pr_s1)
if c==0:
    ev1=json.loads((root_s1/'result.json').read_text());same={f'{f}42':all(sha(root_s1/'fits'/f'{f}_s42'/'bundle'/n)==sha(ACC/f'{f}42'/n) for n in ('weights.pt','predictions.csv','scalers.csv','config.txt','training_history.csv','physics_params.txt')) for f in ('ffn','lstm')}
    rec('S1 real binaries on synthetic data: six fits verified, result.json written, receipts complete',len(list((root_s1/'fits').iterdir()))==6 and all(SIDE(p_s1,f'.FIT_COMPLETION.{a}_s{b}.json').exists() for a,b in FROZEN) and SIDE(p_s1,'.STAGE_COMPLETION_RECEIPT.json').exists(),f'{t:.0f}s')
    rec('S1 seed-42 bundles byte-identical to the accepted synthetic bundles (ffn and lstm)',all(same.values()),same)
    rec('S1 rule evaluated with the frozen bar; verdict recorded per family',set(ev1['verdict'])=={'ffn','lstm'} and all(k in ev1['families'][f]['ensemble'] for f in ('ffn','lstm') for k in ('NSE','R2','PBIAS')),{f:round(v['ensemble']['NSE'],3) for f,v in ev1['families'].items()})
else:rec('S1 real binaries on synthetic data completes',False,m)
ev=dict(schema='D2RunnerTestEvidence-v1',synthetic_only=True,real_data_trained=False,runner_sha256=sha(RUN),protocol_generator_sha256=sha(MK),tests=results,passed=sum(r['passed'] for r in results),total=len(results),all_passed=all(r['passed'] for r in results))
EVID.write_text(json.dumps(ev,indent=1)+'\n');print(f"\n{ev['passed']}/{ev['total']} passed",'ALL PASSED' if ev['all_passed'] else 'FAILURES PRESENT')
