#!/usr/bin/env python3
"""D2 correction round 2: the reload verifier must parse stored observed/predicted values strictly. TARGETED: two negative checks + one valid control, for both families.
SYNTHETIC bundles only; no retraining (the accepted bundles are reused byte-for-byte).
  d2_verifier_stored_values_regression.py NEW_VERIFIER PREVIOUS_VERIFIER PREVIOUS_VAL_DIR SCRATCH EVIDENCE.json"""
import hashlib,json,shutil,subprocess,sys
from pathlib import Path
NEW,OLD,PREV,SCR,EVID=[Path(a) for a in sys.argv[1:6]];SCR.mkdir(parents=True,exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
DAILY,PHYS=PREV/'synth_daily.csv',PREV/'synth_physics.txt';results=[]
def rec(name,ok,detail=''):results.append(dict(test=name,passed=bool(ok),detail=str(detail)));print(('OK   ' if ok else 'FAIL ')+name.ljust(84)+str(detail)[:90],flush=True)
def run(binary,d,tag):
    rp=SCR/f'{d.name}_{tag}.txt'
    if rp.exists():rp.unlink()
    r=subprocess.run([str(binary),str(d),str(DAILY),str(PHYS),str(rp)],capture_output=True,text=True);m=(r.stderr+r.stdout).strip();return r.returncode,(m.splitlines()[-1] if m else '')
def manifest(d):
    names=['config.txt','scalers.csv','weights.pt','predictions.csv','training_history.csv','physics_params.txt']
    (d/'manifest.csv').write_text('file,size_bytes,sha256\n'+''.join(f'{n},{(d/n).stat().st_size},{sha(d/n)}\n' for n in names))
def variant(fam,tag,col,suffix):
    d=SCR/f'{fam}_{tag}'
    if d.exists():shutil.rmtree(d)
    shutil.copytree(PREV/f'{fam}42',d);L=(d/'predictions.csv').read_text().splitlines();c=L[6].split(',');c[col]+=suffix;L[6]=','.join(c);(d/'predictions.csv').write_text('\n'.join(L)+'\n');manifest(d);return d
for fam in ('ffn','lstm'):
    good=PREV/f'{fam}42';c,m=run(NEW,good,'new');rec(f'{fam} valid control: the unmodified accepted bundle still PASSES the corrected verifier',c==0 and m.startswith('PASS') and 'max_abs_reload_diff=0' in m,m)
    for tag,col,suffix,frag in (('obs_junk',1,'junk','Non-numeric stored observed value'),('pred_junk',2,'junk','Non-numeric stored prediction')):
        d=variant(fam,tag,col,suffix);co,mo=run(OLD,d,'old');rec(f'{fam} {tag}: PREVIOUS verifier passes trailing junk (finding reproduced)',co==0 and mo.startswith('PASS'),mo)
        cn,mn=run(NEW,d,'new');rec(f'{fam} {tag}: corrected verifier STOPS trailing junk',cn!=0 and frag in mn,mn)
ev=dict(schema='D2CorrectionRound2Evidence-v1',synthetic_only=True,retrained=False,new_verifier_sha256=sha(NEW),previous_verifier_sha256=sha(OLD),tests=results,passed=sum(r['passed'] for r in results),total=len(results),all_passed=all(r['passed'] for r in results))
EVID.write_text(json.dumps(ev,indent=1)+'\n');print(f"\n{ev['passed']}/{ev['total']} passed",'ALL PASSED' if ev['all_passed'] else 'FAILURES PRESENT')
