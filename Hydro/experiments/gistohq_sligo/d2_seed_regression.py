#!/usr/bin/env python3
"""D2 correction round 3, seeds: strict parsing + restriction to the frozen seeds 42/43/44. TARGETED; SYNTHETIC data only.
  d2_seed_regression.py NEW_BIN_DIR PREVIOUS_VAL_DIR SCRATCH EVIDENCE.json"""
import hashlib,json,shutil,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
BIN,PREV,SCR,EVID=[Path(a) for a in sys.argv[1:5]];SCR.mkdir(parents=True,exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
T,V=BIN/'daily_hybrid_trainer',BIN/'daily_hybrid_reload_verifier';DAILY,PHYS=PREV/'synth_daily.csv',PREV/'synth_physics.txt';results=[]
def rec(name,ok,detail=''):results.append(dict(test=name,passed=bool(ok),detail=str(detail)));print(('OK   ' if ok else 'FAIL ')+name.ljust(78)+str(detail)[:90],flush=True)
def sh(cmd):
    r=subprocess.run([str(c) for c in cmd],capture_output=True,text=True,timeout=3000);m=(r.stderr+r.stdout).strip();return r.returncode,(m.splitlines()[-1] if m else '')
bad=[('42abc','Invalid seed'),(' 42','Invalid seed'),('42 ','Invalid seed'),('+42','Invalid seed'),('-42','Invalid seed'),('042','Invalid seed'),('','Invalid seed'),('4.2','Invalid seed'),('0x2a','Invalid seed'),('99999999999','Invalid seed'),
     ('45','frozen job-table seeds'),('41','frozen job-table seeds'),('0','frozen job-table seeds'),('1','frozen job-table seeds')]
for s,frag in bad:
    out=SCR/f'bad_{abs(hash(s))%10**8}'
    if out.exists():shutil.rmtree(out)
    c,m=sh([T,'ffn',s,'dev',DAILY,PHYS,out]);rec(f'trainer refuses seed {s!r}',c!=0 and frag in m and not out.exists(),m)
def train(fam,seed,tag):
    out=SCR/tag
    if out.exists():shutil.rmtree(out)
    c,m=sh([T,fam,seed,'dev',DAILY,PHYS,out]);return fam,seed,out,c,m
with ThreadPoolExecutor(3) as ex:jobs=list(ex.map(lambda a:train(*a),[('ffn','42','ok_ffn42'),('lstm','42','ok_lstm42'),('ffn','44','ok_ffn44')]))
for fam,seed,out,c,m in jobs:
    if seed=='42':
        old=PREV/f'{fam}42';same={n:sha(out/n)==sha(old/n) for n in ('weights.pt','predictions.csv','scalers.csv','config.txt','training_history.csv','physics_params.txt')}
        rec(f'valid seed 42 ({fam}): output byte-identical to the accepted bundle',c==0 and all(same.values()),{k:v for k,v in same.items() if not v} or 'all 6 files identical')
    else:rec(f'valid frozen seed {seed} ({fam}) accepted',c==0 and (out/'manifest.csv').exists(),m)
def manifest(d):
    names=['config.txt','scalers.csv','weights.pt','predictions.csv','training_history.csv','physics_params.txt']
    (d/'manifest.csv').write_text('file,size_bytes,sha256\n'+''.join(f'{n},{(d/n).stat().st_size},{sha(d/n)}\n' for n in names))
for s,frag in (('42abc','Invalid bundle seed'),('042','Invalid bundle seed'),(' 42','Invalid bundle seed')):
    d=SCR/f'cfg_{abs(hash(s))%10**8}'
    if d.exists():shutil.rmtree(d)
    shutil.copytree(PREV/'ffn42',d);t=(d/'config.txt').read_text().replace('seed=42\n',f'seed={s}\n',1);(d/'config.txt').write_text(t);manifest(d)
    rp=SCR/(d.name+'_r.txt')
    if rp.exists():rp.unlink()
    c,m=sh([V,d,DAILY,PHYS,rp]);rec(f'verifier stops a bundle whose config seed is {s!r}',c!=0 and frag in m,m)
rp=SCR/'ctl_r.txt'
if rp.exists():rp.unlink()
c,m=sh([V,PREV/'ffn42',DAILY,PHYS,rp]);rec('verifier valid control still PASSES the accepted bundle',c==0 and m.startswith('PASS'),m)
ev=dict(schema='D2CorrectionRound3SeedEvidence-v1',synthetic_only=True,trainer_sha256=sha(T),verifier_sha256=sha(V),tests=results,passed=sum(r['passed'] for r in results),total=len(results),all_passed=all(r['passed'] for r in results))
EVID.write_text(json.dumps(ev,indent=1)+'\n');print(f"\n{ev['passed']}/{ev['total']} passed",'ALL PASSED' if ev['all_passed'] else 'FAILURES PRESENT')
