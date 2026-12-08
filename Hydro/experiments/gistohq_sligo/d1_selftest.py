#!/usr/bin/env python3
"""D1 self-test on SYNTHETIC data only: one full run at the frozen DE budget plus refusal/tamper tests of daily_hybrid_fitlength.py.
  d1_selftest.py SCRATCH_DIR SYNTH_DAILY.csv SYNTH_STORED_DEV.json SYNTH_STORED_CONFIRM.json REAL_PROTOCOL.json EVIDENCE.json"""
import json,shutil,subprocess,sys,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
SCR,CSV,DEV,CF,REALP,EVID=[Path(a) for a in sys.argv[1:7]];SCR.mkdir(parents=True,exist_ok=True)
HERE=Path(__file__).resolve().parent;SCRIPT=HERE/'daily_hybrid_fitlength.py';MK=HERE/'make_d1_protocol.py'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sh(cmd,timeout=3000):
    r=subprocess.run([str(c) for c in cmd],capture_output=True,text=True,timeout=timeout);return r.returncode,(r.stderr+r.stdout).strip()
def protocol(tag,dev=DEV,cf=CF,csv=CSV,edit=None):
    p=SCR/f'{tag}_protocol.json'
    if p.exists():p.unlink()
    code,msg=sh(['python3','-W','ignore',MK,p,csv,dev,cf,'--synthetic']);assert code==0,msg
    if edit:j=json.loads(p.read_text());edit(j);p.write_text(json.dumps(j,indent=1)+'\n')
    return p
def run(tag,proto,mode='selftest',csv=CSV,preexisting=False):
    out=SCR/f'{tag}_out.json'
    if out.exists():out.unlink()
    if preexisting:out.write_text('{}')
    code,msg=sh(['python3','-W','ignore',SCRIPT,'--protocol',proto,'--mode',mode,csv,out]);return code,(msg.splitlines()[-1] if msg else ''),out
results=[]
def rec(name,ok,detail=''):results.append(dict(test=name,passed=bool(ok),detail=str(detail)));print(('OK   ' if ok else 'FAIL ')+name.ljust(60)+str(detail)[:130],flush=True)
base=protocol('main')
def main_run():return run('main',base)
def stop(name,args,frag):
    code,msg,out=args;rec(name,code!=0 and frag in msg and not out.exists(),msg)
tamper_dev=SCR/'stored_dev_tampered.json';j=json.loads(DEV.read_text());j['windows']['dev_2015_2018']['H2'][0]['NSE']+=1e-6;tamper_dev.write_text(json.dumps(j,indent=1))
tests=[('S2 execute mode refuses synthetic data',lambda:run('s2',base,mode='execute'),'execute mode refuses synthetic data'),
 ('S3 selftest mode refuses REAL data (real protocol; refusal happens before any computation)',lambda:run('s3',REALP,mode='selftest',csv=Path(json.loads(REALP.read_text())['pins']['daily_csv']['path'])),'selftest mode refuses real data'),
 ('S4 stored result tampered by 1e-6 -> replay mismatch stops the run',lambda:run('s4',protocol('s4',dev=tamper_dev)),'replay mismatch'),
 ('S5 pinned input hash mismatch',lambda:run('s5',protocol('s5',edit=lambda j:j['pins']['stored_dev'].update(sha256='0'*64))),'pinned file hash mismatch'),
 ('S6 script differs from the pinned script',lambda:run('s6',protocol('s6',edit=lambda j:j.update(script_sha256='1'*64))),'differs from the protocol-pinned script'),
 ('S7 existing output refused',lambda:run('s7',base,preexisting=True),'refusing existing output'),
 ('S8 daily csv is not the pinned input',lambda:run('s8',base,csv=DEV),'daily csv is not the pinned input'),
 ('S9 objective-call budget in protocol differs from the frozen DE budget',lambda:run('s9',protocol('s9',edit=lambda j:j['de'].update(objective_calls_per_seed=8693,objective_call_cap_total=26079))),'Error'),
 ('S10 wall-time cap enforced (1 s)',lambda:run('s10',protocol('s10',edit=lambda j:j['limits'].update(wall_seconds_total=1))),'wall-time cap exceeded')]
with ThreadPoolExecutor(8) as ex:
    fm=ex.submit(main_run);fs=[ex.submit(t[1]) for t in tests]
    for t,f in zip(tests,fs):
        code,msg,out=f.result()
        if t[0].startswith('S9'):rec(t[0],code!=0 and not out.exists(),msg)
        elif t[0].startswith('S7'):rec(t[0],code!=0 and t[2] in msg and out.read_text()=='{}',msg)   # pre-created file must be left untouched
        else:rec(t[0],code!=0 and t[2] in msg and not out.exists(),msg)
    code,msg,out=fm.result()
ok=code==0 and out.exists()
rec('S1 full run at the frozen budget completes on synthetic data',ok,msg)
if ok:
    r=json.loads(out.read_text());per=r['objective_calls']
    rec('S1a objective calls exactly 8694 per DE seed (26082 total)',all(v==8694 for v in per.values()) and sum(per.values())==26082,per)
    rec('S1b stored dev+confirm replay reproduced before new calibration',r['replay_checks'].startswith('stored dev and confirm'),'')
    rec('S1c only the 3 one-year calibrations are new (seeds 0,1,2); no other calibration present',sorted(r['calibrated_new']['seeds'])==['0','1','2'] and r['calibrated_new']['fit_window']['start']=='2015-01-01','')
    rec('S1d all three fit lengths scored on identical windows',all(set(w['fit_lengths'])=={'1y','6.25y','10.25y'} for w in r['windows'].values()) and r['windows']['2019_2023_10_14']['n_days']>0,{k:v['n_days'] for k,v in r['windows'].items()})
    rec('S1e decision statistic and verdict present',r['rule_outcome']['verdict'] in ('SUPPORTED','NOT SUPPORTED','UNSTABLE ACROSS DE SEEDS'),r['rule_outcome']['verdict'])
    rec('S1f synthetic flag set',r['synthetic'] is True and r['mode']=='selftest','')
ev=dict(schema='D1SelftestEvidence-v1',synthetic_only=True,real_data_calibrated=False,script_sha256=sha(SCRIPT),protocol_generator_sha256=sha(MK),tests=results,passed=sum(x['passed'] for x in results),total=len(results),all_passed=all(x['passed'] for x in results))
EVID.write_text(json.dumps(ev,indent=1)+'\n');print(f"\n{ev['passed']}/{ev['total']} passed",'ALL PASSED' if ev['all_passed'] else 'FAILURES PRESENT')
