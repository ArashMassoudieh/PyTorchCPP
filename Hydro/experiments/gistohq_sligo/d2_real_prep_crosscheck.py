#!/usr/bin/env python3
"""D2: independent NumPy cross-check of the TRAIN-only input/target scalers, the fit/score sample membership and the float32 input/target tensors produced by the C++ preparation code
(daily_hybrid_prep_dump -> same code path as trainer and verifier), for BOTH families, on the real series. NO training, NO calibration; reads rain, discharge (for masks and the target scaler)
and the stored dev physics parameters. Includes negative controls on COPIES of the dump.
  d2_real_prep_crosscheck.py PREP_DUMP_BIN DAILY.csv PHYSICS.txt STORED_DEV.json SCRATCH EVIDENCE.json"""
import hashlib,json,shutil,subprocess,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,'/home/arash/Dropbox/HydroPINN paper/analysis_20261206');sys.path.insert(0,'/mnt/3rd900/Projects/PyTorchCPP/Hydro/experiments/gistohq_sligo')
from daily_hybrid import sim,NAMES            # frozen physics (imported)
from daily_simulation_reference import design,SPIN   # frozen features
BIN,DAILY,PHYS,STORED,SCR,EVID=[Path(a) for a in sys.argv[1:7]];SCR.mkdir(parents=True,exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
FIT_END,SC_A,SC_B='2014-12-31','2015-01-01','2018-12-31'
d=pd.read_csv(DAILY,index_col=0,parse_dates=True);rain=d.rain_mm.values.astype(float);doy=d.index.dayofyear.values;q=d.q_mm_h.values.astype(float);lab=np.array([str(t)[:10] for t in d.index]);n=len(d)
kv=dict(l.split('=',1) for l in PHYS.read_text().split('\n') if l);pv=[float(kv[k]) for k in NAMES]
qd,sat,qf,qg=sim(pv,rain,doy);phys=np.column_stack([qd/24,sat,qf/24,qg/24]);X=design(rain,doy,True,True)
idx=np.arange(n);valid=np.isfinite(q);fit=np.where((idx>=SPIN)&valid&(lab<=FIT_END))[0];score=np.where((idx>=SPIN)&valid&(lab>=SC_A)&(lab<=SC_B))[0]
stored=json.loads(STORED.read_text());STORED_NFIT=stored['n_fit'];STORED_NSCORE=stored['windows']['dev_2015_2018']['reference']['n']
def independent(family):
    lstm=family=='lstm';cols=np.column_stack([rain,X[:,13],X[:,14],phys]) if lstm else np.column_stack([X,phys]);mean=cols[fit].mean(0);sd=np.maximum(cols[fit].std(0),1e-9)
    if lstm:mean[1]=mean[2]=0.;sd[1]=sd[2]=1.
    qm,qs=float(q[fit].mean()),float(q[fit].std())
    def build(ix):
        if not lstm:return ((cols[ix]-mean)/sd).astype(np.float32)
        out=np.empty((len(ix),90,7),np.float32)
        for r,i in enumerate(ix):out[r]=((cols[i-89:i+1]-mean)/sd).astype(np.float32)
        return out
    return dict(mean=mean,sd=sd,qm=qm,qs=qs,xf=build(fit),xs=build(score),yf=((q[fit]-qm)/qs).astype(np.float32))
def compare(family,dump,ind):
    sc=pd.read_csv(dump/'scalers.csv',index_col=0);C=len(sc)-2;res={}
    rel=lambda a,b:float(np.max(np.abs(a-b)/(1+np.abs(b))))
    res['channels']=list(sc.index[:C]);res['scaler_mean_max_rel_diff']=rel(sc['mean'].values[:C],ind['mean']);res['scaler_sd_max_rel_diff']=rel(sc['sd'].values[:C],ind['sd'])
    res['target_mean_rel_diff']=rel(np.array([sc.loc['target_mean','mean']]),np.array([ind['qm']]));res['target_sd_rel_diff']=rel(np.array([sc.loc['target_sd','mean']]),np.array([ind['qs']]))
    fd=(dump/'fit_dates.txt').read_text().split();sd_=(dump/'score_dates.txt').read_text().split()
    res['fit_dates_equal']=fd==list(lab[fit]);res['score_dates_equal']=sd_==list(lab[score]);res['n_fit']=len(fd);res['n_score']=len(sd_)
    res['counts_match_stored_dev_results']=len(fd)==STORED_NFIT and len(sd_)==STORED_NSCORE
    for name,ix_len in (('xf',len(fit)),('xs',len(score))):
        a=np.fromfile(dump/f'{name}.f32',dtype=np.float32);b=ind[name].ravel();res[f'{name}_elements_match_count']=bool(a.size==b.size)
        if a.size==b.size:
            diff=np.abs(a-b)/(1+np.abs(b));res[f'{name}_max_rel_diff_float32']=float(diff.max());res[f'{name}_fraction_bit_identical']=float((a==b).mean())
    a=np.fromfile(dump/'yf.f32',dtype=np.float32);b=ind['yf'];res['yf_max_rel_diff_float32']=float((np.abs(a-b)/(1+np.abs(b))).max()) if a.size==b.size else None;res['yf_fraction_bit_identical']=float((a==b).mean()) if a.size==b.size else None
    TOL=2.5e-7
    res['conditions']=dict(scaler_means=res['scaler_mean_max_rel_diff']<1e-12,scaler_sds=res['scaler_sd_max_rel_diff']<1e-12,target_mean=res['target_mean_rel_diff']<1e-12,target_sd=res['target_sd_rel_diff']<1e-12,
        fit_dates_equal=res['fit_dates_equal'],score_dates_equal=res['score_dates_equal'],counts_match_stored=res['counts_match_stored_dev_results'],
        xf_same_size=res['xf_elements_match_count'],xs_same_size=res['xs_elements_match_count'],
        xf_tensor=res.get('xf_max_rel_diff_float32') is not None and res['xf_max_rel_diff_float32']<=TOL,xs_tensor=res.get('xs_max_rel_diff_float32') is not None and res['xs_max_rel_diff_float32']<=TOL,
        yf_tensor=res['yf_max_rel_diff_float32'] is not None and res['yf_max_rel_diff_float32']<=TOL)
    ok=all(res['conditions'].values())
    res['passed']=bool(ok);return res
ev=dict(schema='D2RealPrepCrosscheck-v1',no_training=True,no_calibration=True,series=dict(rows=n,first=lab[0],last=lab[-1]),criteria=dict(scalers='max relative diff (vs 1+|x|) < 1e-12 for channel means, channel sds, target mean and sd',membership='fit and score sample dates exactly equal; counts equal the stored dev results (n_fit and n)',
   tensors='float32 input/target tensors: max relative diff <= 2.5e-7 (two float32 ulps)'),stored_reference=dict(n_fit=STORED_NFIT,n_score=STORED_NSCORE),families={},negative_controls=[])
def run(family):
    out=SCR/f'dump_{family}'
    if out.exists():shutil.rmtree(out)
    r=subprocess.run([str(BIN),family,str(DAILY),str(PHYS),str(out)],capture_output=True,text=True);assert r.returncode==0,r.stderr
    ind=independent(family);res=compare(family,out,ind);res['dump_hashes']={f.name:sha(f) for f in sorted(out.iterdir())};ev['families'][family]=res;return out,ind
dumps={f:run(f) for f in ('ffn','lstm')}
for f,r in ev['families'].items():print(f"{f}: passed={r['passed']} n_fit={r['n_fit']} n_score={r['n_score']} scaler rel mean/sd={r['scaler_mean_max_rel_diff']:.1e}/{r['scaler_sd_max_rel_diff']:.1e} target={r['target_mean_rel_diff']:.1e}/{r['target_sd_rel_diff']:.1e} tensors xf={r['xf_max_rel_diff_float32']:.1e} (bit-identical {r['xf_fraction_bit_identical']:.4f}) xs={r['xs_max_rel_diff_float32']:.1e} yf={r['yf_max_rel_diff_float32']:.1e}")
# ---- negative controls on COPIES of the dump (the check must be able to fail)
def control(name,family,edit):
    src,ind=dumps[family];cp=SCR/f'ctl_{family}_{name}'
    if cp.exists():shutil.rmtree(cp)
    shutil.copytree(src,cp);edit(cp);res=compare(family,cp,ind);ev['negative_controls'].append(dict(control=f'{family}: {name}',detected=not res['passed']));print(('OK   ' if not res['passed'] else 'FAIL ')+f'control detected: {family} {name}')
def edit_scaler(cp):
    t=(cp/'scalers.csv').read_text().splitlines();c=t[5].split(',');c[1]=repr(float(c[1])*(1+1e-9));t[5]=','.join(c);(cp/'scalers.csv').write_text('\n'.join(t)+'\n')
def edit_target(cp):
    t=(cp/'scalers.csv').read_text().splitlines();c=t[-1].split(',');c[1]=repr(float(c[1])*(1+1e-9));t[-1]=','.join(c);(cp/'scalers.csv').write_text('\n'.join(t)+'\n')
def drop_fit_date(cp):L=(cp/'fit_dates.txt').read_text().split();del L[100];(cp/'fit_dates.txt').write_text('\n'.join(L)+'\n')
def swap_score_date(cp):L=(cp/'score_dates.txt').read_text().split();L[10],L[11]=L[11],L[10];(cp/'score_dates.txt').write_text('\n'.join(L)+'\n')
def corrupt_tensor(cp):a=np.fromfile(cp/'xf.f32',dtype=np.float32);a[12345]+=1e-3;a.tofile(cp/'xf.f32')
def corrupt_target(cp):a=np.fromfile(cp/'yf.f32',dtype=np.float32);a[50]+=1e-3;a.tofile(cp/'yf.f32')
for fam in ('ffn','lstm'):
    for nm,ed in (('channel mean altered by 1e-9 relative',edit_scaler),('target sd altered by 1e-9 relative',edit_target),('one fit date dropped',drop_fit_date),('two score dates swapped',swap_score_date),('one input tensor element altered by 1e-3',corrupt_tensor),('one target element altered by 1e-3',corrupt_target)):control(nm,fam,ed)
ev['hashes']=dict(daily_csv=sha(DAILY),physics_file=sha(PHYS),stored_dev_json=sha(STORED),prep_dump_binary=sha(BIN),frozen_daily_hybrid_py=sha('/home/arash/Dropbox/HydroPINN paper/analysis_20261206/daily_hybrid.py'))
ev['all_passed']=all(r['passed'] for r in ev['families'].values()) and all(c['detected'] for c in ev['negative_controls']);EVID.write_text(json.dumps(ev,indent=1,default=float)+'\n');print('ALL PASSED' if ev['all_passed'] else 'FAILURES PRESENT')
