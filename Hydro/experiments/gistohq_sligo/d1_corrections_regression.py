#!/usr/bin/env python3
"""D1 correction round 1: TARGETED regressions of the launch claim, failure/completion receipts and the whole-run wall-clock cap. SYNTHETIC data only; real data never touched.
  d1_corrections_regression.py SCRATCH SYNTH.csv SYNTH_DEV.json SYNTH_CONFIRM.json PREVIOUS_ACCEPTED_MAIN_OUT.json EVIDENCE.json"""
import hashlib,json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
SCR,CSV,DEV,CF,PREV,EVID=[Path(a) for a in sys.argv[1:7]];SCR.mkdir(parents=True,exist_ok=True)
HERE=Path(__file__).resolve().parent;SCRIPT=HERE/'daily_hybrid_fitlength.py';MK=HERE/'make_d1_protocol.py';HARN=HERE/'d1_test_harness.py'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
results=[]
def rec(name,ok,detail=''):results.append(dict(test=name,passed=bool(ok),detail=str(detail)));print(('OK   ' if ok else 'FAIL ')+name.ljust(78)+str(detail)[:100],flush=True)
def protocol(tag,dev=DEV,edit=None):
    p=SCR/f'{tag}_protocol.json'
    for s in ('','.LAUNCH_CLAIM.json','.FAILURE_RECEIPT.json','.COMPLETION_RECEIPT.json'):
        f=Path(str(p)+s)
        if f.exists():f.unlink()
    c=subprocess.run(['python3','-W','ignore',MK,p,CSV,dev,CF,'--synthetic'],capture_output=True,text=True);assert c.returncode==0,c.stderr
    if edit:j=json.loads(p.read_text());edit(j);p.write_text(json.dumps(j,indent=1)+'\n')
    return p
def launch(proto,out,hopts=(),mode='selftest',csv=CSV):
    out=Path(out)
    if out.exists():out.unlink()
    return subprocess.Popen(['python3','-W','ignore',HARN,*hopts,'--','--protocol',proto,'--mode',mode,csv,out],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
def finish(pr):
    t=time.monotonic();o,_=pr.communicate();return pr.returncode,(o.strip().splitlines()[-1] if o.strip() else ''),time.monotonic()-t
def side(proto,s):return Path(str(proto)+s)
CLAIM,FAIL,DONE='.LAUNCH_CLAIM.json','.FAILURE_RECEIPT.json','.COMPLETION_RECEIPT.json'
# ---- C7 (long): the unstubbed corrected script on synthetic data must reproduce the previously accepted output exactly (started first, runs in the background)
p7=protocol('c7');o7=SCR/'c7_out.json';pr7=subprocess.Popen(['python3','-W','ignore',SCRIPT,'--protocol',p7,'--mode','selftest',CSV,o7],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
# ---- C1 race: four launches of the SAME protocol at once; exactly one may proceed
p1=protocol('c1');procs=[launch(p1,SCR/f'c1_out_{i}.json',['--h-stub-de']) for i in range(4)];r1=[finish(p) for p in procs]
ok=[r for r in r1 if r[0]==0];refused=[r for r in r1 if r[0]!=0 and 'launch claim already exists' in r[1]]
rec('C1 race: 4 simultaneous launches -> exactly one proceeds, three refused by the claim',len(ok)==1 and len(refused)==3,[r[0] for r in r1])
outs=[SCR/f'c1_out_{i}.json' for i in range(4)];rec('C1 only the winner wrote an output; one claim, one completion receipt, no failure receipt',sum(o.exists() for o in outs)==1 and side(p1,CLAIM).exists() and side(p1,DONE).exists() and not side(p1,FAIL).exists(),'')
# ---- C2 after success the claim is permanent
h=sha(side(p1,CLAIM));c,m,_=finish(launch(p1,SCR/'c1_again.json',['--h-stub-de']));rec('C2 relaunch after a SUCCESSFUL run is refused (fresh output path)',c!=0 and 'launch claim already exists' in m and not (SCR/'c1_again.json').exists(),m)
rec('C2 claim file unchanged by the refused relaunch; completion receipt names the output hash',sha(side(p1,CLAIM))==h and json.loads(side(p1,DONE).read_text())['output_sha256']==sha([o for o in outs if o.exists()][0]),'')
cl=json.loads(side(p1,CLAIM).read_text());rec('C2 claim records protocol/script/csv hashes, pid, host, time',all(k in cl for k in ('protocol_sha256','script_sha256','daily_csv_sha256','pid','host','utc')) and cl['protocol_sha256']==sha(p1),'')
# ---- C3 failure after the claim writes a failure receipt and consumes the attempt
p3=protocol('c3');c,m,_=finish(launch(p3,SCR/'c3_out.json',['--h-stub-de','--h-fail-boot']));fr=json.loads(side(p3,FAIL).read_text()) if side(p3,FAIL).exists() else {}
rec('C3 failure during scoring: exit 1, failure receipt (stage scoring), claim kept, no output, no completion',c!=0 and fr.get('stage')=='scoring' and 'injected failure' in fr.get('error','') and side(p3,CLAIM).exists() and not (SCR/'c3_out.json').exists() and not side(p3,DONE).exists(),fr.get('stage'))
fh=sha(side(p3,FAIL));c,m,_=finish(launch(p3,SCR/'c3_retry.json',['--h-stub-de']));rec('C3 retry after a FAILED attempt is refused; failure receipt not overwritten',c!=0 and 'launch claim already exists' in m and sha(side(p3,FAIL))==fh,m)
# ---- C4 replay-stage failure (before any calibration) also consumes the claim and leaves a receipt
tam=SCR/'stored_dev_tampered.json';j=json.loads(DEV.read_text());j['windows']['dev_2015_2018']['H2'][0]['NSE']+=1e-6;tam.write_text(json.dumps(j,indent=1))
p4=protocol('c4',dev=tam);c,m,_=finish(launch(p4,SCR/'c4_out.json',['--h-stub-de']));fr=json.loads(side(p4,FAIL).read_text()) if side(p4,FAIL).exists() else {}
rec('C4 replay mismatch: failure receipt (stage replay), claim kept, calibration never started',c!=0 and fr.get('stage')=='replay' and 'replay mismatch' in fr.get('error','') and side(p4,CLAIM).exists(),fr.get('stage'))
# ---- C5 refusals BEFORE the claim leave no claim and no receipt
p5=protocol('c5',edit=lambda j:j['pins']['stored_dev'].update(sha256='0'*64));c,m,_=finish(launch(p5,SCR/'c5_out.json'));rec('C5 pin mismatch is refused before the claim (no claim, no receipt)',c!=0 and 'pinned file hash mismatch' in m and not side(p5,CLAIM).exists() and not side(p5,FAIL).exists(),m)
p5b=protocol('c5b');(SCR/'c5b_out.json').write_text('{}');pr=subprocess.Popen(['python3','-W','ignore',HARN,'--','--protocol',p5b,'--mode','selftest',CSV,SCR/'c5b_out.json'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);c,m,_=finish(pr)
rec('C5 existing output is refused before the claim (no claim, output untouched)',c!=0 and 'refusing existing output' in m and not side(p5b,CLAIM).exists() and (SCR/'c5b_out.json').read_text()=='{}',m)
p5c=protocol('c5c');c,m,_=finish(launch(p5c,SCR/'c5c_out.json',mode='execute'));rec('C5 wrong mode (execute on synthetic) is refused before the claim',c!=0 and 'execute mode refuses synthetic data' in m and not side(p5c,CLAIM).exists(),m)
# ---- C6 the wall-clock cap covers the ENTIRE run
p6a=protocol('c6a',edit=lambda j:j['limits'].update(wall_seconds_total=1));c,m,t=finish(launch(p6a,SCR/'c6a_out.json',['--h-stub-de','--h-slow-ridge','2']));fr=json.loads(side(p6a,FAIL).read_text()) if side(p6a,FAIL).exists() else {}
rec('C6a cap enforced during REPLAY (ridge slowed): stage replay, receipt written, stops in <6 s',c!=0 and 'wall-time cap exceeded (stage: replay' in m and fr.get('stage')=='replay' and t<6,f'{t:.1f}s')
p6b=protocol('c6b',edit=lambda j:j['limits'].update(wall_seconds_total=8));pr=launch(p6b,SCR/'c6b_out.json',[]);c,m,t=finish(pr);fr=json.loads(side(p6b,FAIL).read_text()) if side(p6b,FAIL).exists() else {}
left=subprocess.run("ps -eo args | grep d1_test_harness | grep -v grep | wc -l",shell=True,capture_output=True,text=True).stdout.strip()
stopped=c!=0 and 'wall-time cap exceeded (stage: calibration' in m and fr.get('stage')=='calibration'
rec('C6b cap enforced during CALIBRATION (real DE): stage calibration, receipt, no worker processes left',stopped and left=='0',f'{t:.1f}s, leftover={left}')
p6c=protocol('c6c',edit=lambda j:j['limits'].update(wall_seconds_total=10));c,m,t=finish(launch(p6c,SCR/'c6c_out.json',['--h-stub-de','--h-slow-boot','60']));fr=json.loads(side(p6c,FAIL).read_text()) if side(p6c,FAIL).exists() else {}
rec('C6c cap enforced during SCORING/BOOTSTRAP (bootstrap slowed): stage scoring, receipt, no output',c!=0 and 'wall-time cap exceeded (stage: scoring' in m and fr.get('stage')=='scoring' and not (SCR/'c6c_out.json').exists() and 9<=t<=20,f'{t:.1f}s')
p6d=protocol('c6d',edit=lambda j:j['limits'].update(wall_seconds_total=600));c,m,t=finish(launch(p6d,SCR/'c6d_out.json',['--h-stub-de']));rec('C6d a run inside the cap completes; timer cleared (no late timeout)',c==0 and (SCR/'c6d_out.json').exists() and side(p6d,DONE).exists() and not side(p6d,FAIL).exists(),f'{t:.1f}s')
# ---- C7 result
c,m,t=finish(pr7)
if c==0 and o7.exists():
    new=json.loads(o7.read_text());old=json.loads(Path(PREV).read_text());keys=('windows','calibrated_new','objective_calls','rule_outcome','replay_checks')
    # rule_outcome contains only numbers/strings; compare all scientific content exactly
    same={k:(json.dumps(new[k],sort_keys=True)==json.dumps(old[k],sort_keys=True)) for k in keys}
    rec('C7 corrected script, unstubbed full run: scientific output IDENTICAL to the previously accepted run',all(same.values()),{k:v for k,v in same.items() if not v} or 'windows, calibrated_new, objective_calls, rule_outcome, replay_checks all equal')
    rec('C7 claim + completion receipt written, no failure receipt',side(p7,CLAIM).exists() and side(p7,DONE).exists() and not side(p7,FAIL).exists(),f'{t:.0f}s')
else:rec('C7 corrected script, unstubbed full run completes',False,m)
ev=dict(schema='D1CorrectionRound1Evidence-v1',synthetic_only=True,real_data_touched=False,script_sha256=sha(SCRIPT),harness_sha256=sha(HARN),tests=results,passed=sum(r['passed'] for r in results),total=len(results),all_passed=all(r['passed'] for r in results))
EVID.write_text(json.dumps(ev,indent=1)+'\n');print(f"\n{ev['passed']}/{ev['total']} passed",'ALL PASSED' if ev['all_passed'] else 'FAILURES PRESENT')
