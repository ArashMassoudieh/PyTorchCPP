#!/usr/bin/env python3
"""D2 correction round 1: TARGETED regressions only (does not repeat the accepted synthetic suite).  SYNTHETIC data only.
 R1 corrected trainer reproduces the previously accepted bundles byte-for-byte (no behaviour change on valid input)
 R2 the reported defect: an all-NaN model with all-zero stored predictions passed the OLD verifier; the corrected verifier must stop (all-NaN / one-NaN / inf)
 R3 finite-value unit self-test
 R4 strict parsing/calendar: each malformed CSV stops the shared reader (validate tool) and the trainer/probe; positive controls are accepted
  d2_corrections_regression.py NEW_BIN_DIR OLD_VERIFIER PREVIOUS_VAL_DIR SCRATCH EVIDENCE.json"""
import hashlib,json,shutil,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
BIN,OLDV,PREV,SCR,EVID=[Path(a) for a in sys.argv[1:6]];SCR.mkdir(parents=True,exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
T,V,PR,VC,HP=BIN/'daily_hybrid_trainer',BIN/'daily_hybrid_reload_verifier',BIN/'daily_hybrid_probe',BIN/'daily_hybrid_validate_csv',BIN/'daily_hybrid_test_helper'
DAILY,PHYS=PREV/'synth_daily.csv',PREV/'synth_physics.txt';results=[]
def rec(name,ok,detail=''):results.append(dict(test=name,passed=bool(ok),detail=str(detail)));print(('OK   ' if ok else 'FAIL ')+name.ljust(66)+str(detail)[:110],flush=True)
def sh(cmd,timeout=3000):
    r=subprocess.run([str(c) for c in cmd],capture_output=True,text=True,timeout=timeout);return r.returncode,(r.stderr+r.stdout).strip()
def last(m):return m.splitlines()[-1] if m else ''
def manifest(d):
    names=['config.txt','scalers.csv','weights.pt','predictions.csv','training_history.csv','physics_params.txt']
    (d/'manifest.csv').write_text('file,size_bytes,sha256\n'+''.join(f'{n},{(d/n).stat().st_size},{sha(d/n)}\n' for n in names))
# ---------------------------------------------------------------- R1 behaviour preserved on valid input (retrain; compare with accepted bundles)
def retrain(fam):
    d=SCR/f'r1_{fam}'
    if d.exists():shutil.rmtree(d)
    code,msg=sh([T,fam,42,'dev',DAILY,PHYS,d]);return fam,d,code,msg
with ThreadPoolExecutor(2) as ex:
    for fam,d,code,msg in ex.map(retrain,('ffn','lstm')):
        old=PREV/f'{fam}42';same={n:sha(d/n)==sha(old/n) for n in ('weights.pt','predictions.csv','scalers.csv','config.txt','training_history.csv','physics_params.txt')}
        rec(f'R1 {fam}: corrected trainer reproduces the accepted bundle byte-for-byte',code==0 and all(same.values()),{k:v for k,v in same.items() if not v} or 'all 6 files identical')
        c,m=sh([V,d,DAILY,PHYS,SCR/f'r1_{fam}_report.txt']) if not (SCR/f'r1_{fam}_report.txt').exists() else (1,'exists');rec(f'R1 {fam}: corrected verifier PASSES the valid bundle',c==0 and m.startswith('PASS'),m)
# ---------------------------------------------------------------- R2 the reported defect
def nanbundle(fam,mode,zero_preds):
    d=SCR/f'r2_{fam}_{mode}_{"zero" if zero_preds else "orig"}'
    if d.exists():shutil.rmtree(d)
    shutil.copytree(PREV/f'{fam}42',d);c,m=sh([HP,'nan-weights',fam,PREV/f'{fam}42'/'weights.pt',SCR/f'w_{fam}_{mode}.pt',mode]) if not (SCR/f'w_{fam}_{mode}.pt').exists() else (0,'')
    assert c==0,m;shutil.copy2(SCR/f'w_{fam}_{mode}.pt',d/'weights.pt')
    if zero_preds:
        L=(d/'predictions.csv').read_text().splitlines();(d/'predictions.csv').write_text('\n'.join([L[0]]+[','.join(l.split(',')[:2]+['0']) for l in L[1:]])+'\n')   # what max(0,NaN) used to produce
    manifest(d);return d
def runv(binary,d,tag):
    rp=SCR/f'{d.name}_{tag}.txt'
    if rp.exists():rp.unlink()
    return sh([binary,d,DAILY,PHYS,rp])
for fam in ('ffn','lstm'):
    for mode in ('all-nan',):
        d=nanbundle(fam,mode,True);co,mo=runv(OLDV,d,'old');rec(f'R2 {fam}: OLD verifier passes the all-NaN model with all-zero predictions (defect reproduced)',co==0 and mo.startswith('PASS'),last(mo))
        cn,mn=runv(V,d,'new');rec(f'R2 {fam}: corrected verifier STOPS the all-NaN model with all-zero predictions',cn!=0 and 'Nonfinite values in reloaded model' in last(mn),last(mn))
    for mode in ('one-nan','inf'):
        d=nanbundle(fam,mode,True);cn,mn=runv(V,d,'new');rec(f'R2 {fam}: corrected verifier stops {mode} parameters',cn!=0 and 'Nonfinite values in reloaded model' in last(mn),last(mn))
    d=nanbundle(fam,'all-nan',False);cn,mn=runv(V,d,'new');rec(f'R2 {fam}: all-NaN weights with the original predictions also stop',cn!=0,last(mn))
# ---------------------------------------------------------------- R3 unit self-test
c,m=sh([HP,'finite-selftest']);rec('R3 finite-value unit self-test (NaN/Inf tensors and parameters, max(0,NaN)==0 documented)',c==0 and 'ALL PASSED' in m,last(m))
# ---------------------------------------------------------------- R4 strict parsing / calendar
L=DAILY.read_text().split('\n');H,rows=L[0],[l for l in L[1:] if l]
def write(tag,lines,crlf=False,trailing='\n'):
    p=SCR/f'r4_{tag}.csv';sep='\r\n' if crlf else '\n';p.write_text(sep.join(lines)+(sep if trailing else ''));return p
def field(row,i,val):c=row.split(',');c[i]=val;return ','.join(c)
R=rows[:]
cases=[
 ('header_mismatch',[H.replace('rain_mm','rain')]+R,'Unexpected daily csv header'),
 ('six_fields',[H]+[R[0]+',x']+R[1:],'exactly five fields'),
 ('four_fields',[H]+[','.join(R[0].split(',')[:4])]+R[1:],'exactly five fields'),
 ('stamp_wrong_time',[H]+[R[0].replace('05:00:00','06:00:00')]+R[1:],'Bad day stamp'),
 ('stamp_no_zone',[H]+[R[0].replace('+00:00','')]+R[1:],'Bad day stamp'),
 ('invalid_calendar_date',[H]+R[:5]+[R[5].replace(R[5][:10],'2008-10-31').replace('2008-10-31','2009-02-30')]+R[6:],'Invalid calendar date'),
 ('rain_trailing_junk',[H]+R[:10]+[field(R[10],1,'1.5abc')]+R[11:],'Non-numeric rain'),
 ('rain_two_dots',[H]+R[:10]+[field(R[10],1,'1..5')]+R[11:],'Invalid numeric rain'),
 ('rain_hex',[H]+R[:10]+[field(R[10],1,'0x10')]+R[11:],'Non-numeric rain'),
 ('rain_nan',[H]+R[:10]+[field(R[10],1,'nan')]+R[11:],'Non-numeric rain'),
 ('rain_inf',[H]+R[:10]+[field(R[10],1,'inf')]+R[11:],'Non-numeric rain'),
 ('rain_empty',[H]+R[:10]+[field(R[10],1,'')]+R[11:],'Non-numeric rain'),
 ('rain_leading_space',[H]+R[:10]+[field(R[10],1,' 1.5')]+R[11:],'Non-numeric rain'),
 ('rain_negative',[H]+R[:10]+[field(R[10],1,'-1.0')]+R[11:],'Negative rain'),
 ('rain_overflow',[H]+R[:10]+[field(R[10],1,'1e999')]+R[11:],'Invalid numeric rain'),
 ('q_trailing_junk',[H]+R[:10]+[field(R[10],2,'0.1x')]+R[11:],'Non-numeric discharge'),
 ('q_negative',[H]+R[:10]+[field(R[10],2,'-0.001')]+R[11:],'Negative observed discharge'),
 ('q_nan_token',[H]+R[:10]+[field(R[10],2,'nan')]+R[11:],'Non-numeric discharge'),
 ('duplicate_date',[H]+R[:10]+[R[10]]+R[10:],'Missing, duplicate or out-of-order day'),
 ('missing_day',[H]+R[:10]+R[11:],'Missing, duplicate or out-of-order day'),
 ('out_of_order',[H]+R[:10]+[R[11],R[10]]+R[12:],'Missing, duplicate or out-of-order day'),
 ('series_starts_late',[H]+R[1:],'must start on 2008-10-01'),
 ('blank_line_inside',[H]+R[:10]+['']+R[10:],'Blank line inside daily csv'),
]
for tag,lines,frag in cases:
    p=write(tag,lines);c,m=sh([VC,p]);rec(f'R4 reader stops: {tag}',c!=0 and frag in last(m),last(m))
# the same reader is what the production programs use
for tag in ('rain_trailing_junk','duplicate_date','q_negative','missing_day'):
    p=SCR/f'r4_{tag}.csv';out=SCR/f'r4_train_{tag}'
    if out.exists():shutil.rmtree(out)
    c,m=sh([T,'ffn',42,'dev',p,PHYS,out]);rec(f'R4 trainer refuses: {tag}',c!=0 and not out.exists(),last(m))
    po=SCR/f'r4_probe_{tag}.csv'
    if po.exists():po.unlink()
    c,m=sh([PR,PHYS,p,po]);rec(f'R4 probe refuses: {tag}',c!=0 and not po.exists(),last(m))
# positive controls
for tag,lines,kw in (('ctl_plain',[H]+R,{}),('ctl_crlf',[H]+R,dict(crlf=True)),('ctl_no_trailing_newline',[H]+R,dict(trailing='')),('ctl_exponent',[H]+R[:10]+[field(R[10],1,'1.5e0')]+R[11:],{}),('ctl_empty_q_allowed',[H]+R[:10]+[field(R[10],2,'')]+R[11:],{})):
    p=write(tag,lines,**kw);c,m=sh([VC,p]);rec(f'R4 positive control accepted: {tag}',c==0 and m.startswith('VALID'),last(m)[:100])
c,m=sh([VC,'/home/arash/Dropbox/HydroPINN paper/data/hydropinn_daily_simulation_20261203/daily.csv']);rec('R4 the REAL daily.csv passes the strict reader (format gate only; no calibration or training)',c==0 and 'rows=5491' in m and 'with_discharge=5398' in m,m)
ev=dict(schema='D2CorrectionRound1Evidence-v1',synthetic_only=True,real_data_calibrated_or_trained=False,real_csv_validated_format_only=True,binaries_sha256={p.name:sha(p) for p in (T,V,PR,VC,HP)},old_verifier_sha256=sha(OLDV),tests=results,passed=sum(r['passed'] for r in results),total=len(results),all_passed=all(r['passed'] for r in results))
EVID.write_text(json.dumps(ev,indent=1)+'\n');print(f"\n{ev['passed']}/{ev['total']} passed",'ALL PASSED' if ev['all_passed'] else 'FAILURES PRESENT')
