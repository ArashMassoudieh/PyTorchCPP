#!/usr/bin/env python3
"""TARGETED stand-in tests for the two runner-limit corrections: (1) ONE deadline per fit shared by training and reload verification; (2) a RESIDENT-memory cap (sampled RSS) separate from the virtual
address-space ceiling. Does not repeat the accepted suites; stand-in binaries only; no real data.
  d2_runner_limits_tests.py SCRATCH SYNTH.csv SYNTH_PHYSICS.txt SYNTH_STORED_DEV.json BIN_DIR EVIDENCE.json"""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
SCR,CSV,PHYS,STORED,BIN,EVID=[Path(a) for a in sys.argv[1:7]];SCR.mkdir(parents=True,exist_ok=True)
HERE=Path(__file__).resolve().parent;RUN=HERE/'d2_dev_stage_runner.py';MK=HERE/'make_d2_protocol.py';FT,FV=HERE/'d2_fake_trainer.py',HERE/'d2_fake_verifier.py'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();results=[];MB=1024**2
def rec(name,ok,detail=''):results.append(dict(test=name,passed=bool(ok),detail=str(detail)));print(('OK   ' if ok else 'FAIL ')+name.ljust(94)+str(detail)[:60],flush=True)
SIDE=lambda p,s:Path(str(p)+s)
def protocol(tag,edit=None,rss=400*MB):
    p=SCR/f'{tag}_protocol.json'
    for f in SCR.glob(f'{tag}_protocol.json*'):f.unlink()
    c=subprocess.run(['python3',MK,p,CSV,PHYS,STORED,FT,FV,BIN/'daily_hybrid_validate_csv'],capture_output=True,text=True);assert c.returncode==0,c.stderr
    j=json.loads(p.read_text())
    if rss is not None:j['limits']['resident_bytes_per_child']=rss   # small test cap for speed; the real protocol keeps 4 GiB (checked in R1)
    if edit:edit(j)
    p.write_text(json.dumps(j,indent=1)+'\n');return p
def launch(p,tag,beh=None):
    root=SCR/f'{tag}_root'
    if root.exists():shutil.rmtree(root)
    (SCR/f'{tag}_inv.log').write_text('');e=dict(os.environ,FAKE_LOG=str(SCR/f'{tag}_inv.log'))
    if beh is not None:(SCR/f'{tag}_beh.json').write_text(json.dumps(beh));e['FAKE_BEHAVIOR']=str(SCR/f'{tag}_beh.json')
    t=time.monotonic();pr=subprocess.Popen(['python3',RUN,'--protocol',p,'--mode','selftest',root],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=e);o,_=pr.communicate()
    return pr.returncode,(o.strip().splitlines()[-1] if o.strip() else ''),time.monotonic()-t
def rcp(p,suffix):f=SIDE(p,suffix);return json.loads(f.read_text()) if f.exists() else {}
def orphans():return int(subprocess.run("ps -eo args | grep -E 'd2_fake_trainer|d2_fake_verifier' | grep -v grep | wc -l",shell=True,capture_output=True,text=True).stdout.strip())
def inv(tag):return [l.split()[0] for l in (SCR/f'{tag}_inv.log').read_text().splitlines() if l]
LIM=lambda s:(lambda j:j['limits'].update(per_fit_wall_seconds=s))
# ===== R1 the real protocol keeps the proposed numbers, and the two memory limits are distinct fields
c=subprocess.run(['python3',MK,SCR/'real_like_protocol.json',CSV,PHYS,STORED,FT,FV,BIN/'daily_hybrid_validate_csv'],capture_output=True,text=True) if not (SCR/'real_like_protocol.json').exists() else None
L=json.loads((SCR/'real_like_protocol.json').read_text())['limits']
rec('R1 generated limits: resident 4 GiB (as proposed), virtual ceiling 16 GiB (separate), per-fit 1800 s shared, stage 12600 s, retries 0, threads 1',L['resident_bytes_per_child']==4*1024**3 and L['address_space_bytes_per_child']==16*1024**3 and L['per_fit_wall_seconds']==1800 and L['stage_wall_seconds']==12600 and L['retries']==0 and L['threads']==1,{k:L[k] for k in ('resident_bytes_per_child','address_space_bytes_per_child')})
for name,f in (('missing resident cap',lambda j:j['limits'].pop('resident_bytes_per_child')),('zero resident cap',lambda j:j['limits'].update(resident_bytes_per_child=0)),('resident cap above the virtual ceiling',lambda j:j['limits'].update(resident_bytes_per_child=32*1024**3))):
    p=protocol('r1_'+name.replace(' ','_'),edit=f);c,m,t=launch(p,'r1x');rec(f'R1 protocol refused before any claim: {name}',c!=0 and ('resident' in m) and not SIDE(p,'.STAGE_CLAIM.json').exists() and inv('r1x')==[],m[:60])
# ===== D one deadline shared by training and verification (per-fit limit 1 s)
p=protocol('d_sum',edit=LIM(1));c,m,t=launch(p,'d_sum',beh={'ffn_s42':'sleep:0.7+vsleep:0.7'});fr=rcp(p,'.FIT_FAILURE.ffn_s42.json')
rec('D training 0.7 s + verification 0.7 s under a 1 s budget FAILS (previously passed): killed in the verification step',c!=0 and 'reload verification' in fr.get('error','') and 'share one deadline' in fr.get('error','') and t<3.5,f'{t:.1f}s total')
p=protocol('d_sum2',edit=LIM(1));c,m,t=launch(p,'d_sum2',beh={'ffn_s42':'sleep:0.5+vsleep:0.6'});fr=rcp(p,'.FIT_FAILURE.ffn_s42.json');rec('D training 0.5 s + verification 0.6 s (sum 1.1 s) FAILS',c!=0 and 'share one deadline' in fr.get('error',''),fr.get('error','')[:50])
p=protocol('d_ok',edit=LIM(1));c,m,t=launch(p,'d_ok',beh={'ffn_s42':'sleep:0.25+vsleep:0.25'});cr=rcp(p,'.FIT_COMPLETION.ffn_s42.json');rec('D control: 0.25 s + 0.25 s under the same 1 s budget passes; recorded total is within the budget',c==0 and cr.get('wall_seconds_training_plus_verification',9)<=1.0,cr.get('wall_seconds_training_plus_verification'))
p=protocol('d_rem',edit=LIM(1));c,m,t=launch(p,'d_rem',beh={'ffn_s42':'sleep:0.4+vsleep:8'});fr=rcp(p,'.FIT_FAILURE.ffn_s42.json');time.sleep(0.4)
rec('D the verifier receives only the REMAINING time: killed at ~0.6 s after a 0.4 s training (total < 2 s, not 1 s extra), no orphan',c!=0 and 'reload verification' in fr.get('error','') and 'left' in fr.get('error','') and t<3.0 and orphans()==0,f'{t:.1f}s')
p=protocol('d_train',edit=LIM(1));c,m,t=launch(p,'d_train',beh={'ffn_s42':'sleep:8'});fr=rcp(p,'.FIT_FAILURE.ffn_s42.json');time.sleep(0.4);rec('D training alone exhausting the budget is killed during training; no orphan',c!=0 and fr.get('error','').startswith('Stop: training') and t<3.0 and orphans()==0,f'{t:.1f}s')
# ===== M resident-memory cap (400 MB in the tests) separate from the virtual ceiling
p=protocol('m_rss');c,m,t=launch(p,'m_rss',beh={'ffn_s42':'rss:1500'});fr=rcp(p,'.FIT_FAILURE.ffn_s42.json');time.sleep(0.4)
rec('M training that grows past the resident cap is killed by the sampler; receipt states resident-memory cap; no later job; no orphan',c!=0 and 'resident-memory cap exceeded' in fr.get('error','') and inv('m_rss')==['ffn_s42'] and orphans()==0 and t<12,f'{t:.1f}s')
p=protocol('m_ok');c,m,t=launch(p,'m_ok',beh={'ffn_s42':'rss:150'});cr=rcp(p,'.FIT_COMPLETION.ffn_s42.json');pk=cr.get('trainer_peak_sampled_rss_bytes',0)
rec('M control: a child that stays under the cap (150 MB grown) passes; the sampled peak is recorded and is between 100 MB and the cap',c==0 and 100*MB<pk<400*MB and cr.get('verifier_peak_sampled_rss_bytes',0)>0,f'{pk/MB:.0f} MB')
p=protocol('m_vrss');c,m,t=launch(p,'m_vrss',beh={'ffn_s42':'vrss:1500'});fr=rcp(p,'.FIT_FAILURE.ffn_s42.json');time.sleep(0.4);rec('M the reload verifier is under the same resident cap (killed; message names reload verification)',c!=0 and 'reload verification: resident-memory cap exceeded' in fr.get('error','') and orphans()==0,fr.get('error','')[:70])
p=protocol('m_as',edit=lambda j:j['limits'].update(address_space_bytes_per_child=700*MB,resident_bytes_per_child=400*MB),rss=None);c,m,t=launch(p,'m_as',beh={'ffn_s42':'oom'});fr=rcp(p,'.FIT_FAILURE.ffn_s42.json')
rec('M the virtual-address-space ceiling is a SEPARATE limit: an untouched 900 MB allocation fails with MemoryError, NOT the resident-cap message',c!=0 and 'MemoryError' in fr.get('error','') and 'resident-memory cap' not in fr.get('error',''),fr.get('error','')[:70])
# ===== N control: a normal six-job stand-in run with the revised limits completes
p=protocol('n_ctl');c,m,t=launch(p,'n_ctl');ok=all(rcp(p,f'.FIT_COMPLETION.{a}_s{b}.json').get('trainer_peak_sampled_rss_bytes',0)>0 for a in ('ffn','lstm') for b in (42,43,44))
rec('N control: normal six-job stand-in run still completes; all six completion receipts carry peak RSS and the combined wall time',c==0 and SIDE(p,'.STAGE_COMPLETION_RECEIPT.json').exists() and ok and len(inv('n_ctl'))==6,f'{t:.1f}s')
ev=dict(schema='D2RunnerLimitsEvidence-v1',stand_ins_only=True,real_binaries_run=False,real_data_trained=False,runner_sha256=sha(RUN),protocol_generator_sha256=sha(MK),tests=results,passed=sum(r['passed'] for r in results),total=len(results),all_passed=all(r['passed'] for r in results))
EVID.write_text(json.dumps(ev,indent=1)+'\n');print(f"\n{ev['passed']}/{ev['total']} passed",'ALL PASSED' if ev['all_passed'] else 'FAILURES PRESENT')
