#!/usr/bin/env python3
"""D2 SYNTHETIC validation of the daily neural-physics hybrid code (physics port, features, channel/scaler binding, export/reload, guards, causality).
Uses ONLY synthetic data (q_source=synthetic). No real discharge is read, no real calibration or training is performed.
  d2_synthetic_validation.py BIN_DIR SCRATCH_DIR EVIDENCE.json     (run with a python that has numpy+pandas)"""
import copy,hashlib,json,re,shutil,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,'/home/arash/Dropbox/HydroPINN paper/analysis_20261206');sys.path.insert(0,'/mnt/3rd900/Projects/PyTorchCPP/Hydro/experiments/gistohq_sligo')
from daily_hybrid import sim,NAMES,BOUNDS            # frozen Python physics (imported, never edited)
from daily_simulation_reference import design        # frozen Python reference features
BIN,SCR,EVID=Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]);SCR.mkdir(parents=True,exist_ok=True)
HERE=Path('/mnt/3rd900/Projects/PyTorchCPP/Hydro/experiments/gistohq_sligo')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
T,V,P=BIN/'daily_hybrid_trainer',BIN/'daily_hybrid_reload_verifier',BIN/'daily_hybrid_probe'
DAILY,PHYS=SCR/'synth_daily.csv',SCR/'synth_physics.txt'
results=[];t0=time.time()
def rec(name,ok,detail=''):results.append(dict(test=name,passed=bool(ok),detail=str(detail)));print(('OK   ' if ok else 'FAIL ')+name.ljust(52)+str(detail)[:120],flush=True)
def sh(cmd,timeout=3000):
    r=subprocess.run([str(c) for c in cmd],capture_output=True,text=True,timeout=timeout);return r.returncode,(r.stderr+r.stdout).strip()
def stops(name,cmd,frag):
    code,msg=sh(cmd);last=msg.splitlines()[-1] if msg else '';rec(name,code!=0 and frag in last,last)
def train(tag,family,seed,daily=DAILY,phys=PHYS):
    d=SCR/tag
    if d.exists():shutil.rmtree(d)
    code,msg=sh([T,family,seed,'dev',daily,phys,d]);return d,code,msg
def manifest(d):
    names=['config.txt','scalers.csv','weights.pt','predictions.csv','training_history.csv','physics_params.txt']
    (d/'manifest.csv').write_text('file,size_bytes,sha256\n'+''.join(f'{n},{(d/n).stat().st_size},{sha(d/n)}\n' for n in names))
def clone(src,tag,edit,update_manifest=True):
    d=SCR/tag
    if d.exists():shutil.rmtree(d)
    shutil.copytree(src,d);edit(d)
    if update_manifest:manifest(d)
    return d
def verify(d,daily=DAILY,phys=PHYS,tag='v'):
    rp=SCR/f'{d.name}_{tag}_report.txt'
    if rp.exists():rp.unlink()
    return sh([V,d,daily,phys,rp])
# ---------------------------------------------------------------- build inputs + record provenance of tooling
bins={p.name:sha(p) for p in (T,V,P)};src={p.name:sha(HERE/p.name) for p in (HERE/'daily_hybrid_common.h',HERE/'daily_hybrid_trainer.cpp',HERE/'daily_hybrid_reload_verifier.cpp',HERE/'daily_hybrid_probe.cpp')}
assert DAILY.exists() and PHYS.exists(),'run make_synthetic_daily.py and extract_physics_params.py first (synthetic)'
d=pd.read_csv(DAILY,index_col=0,parse_dates=True);assert (d.q_source=='synthetic').all(),'real data refused'
# ---------------------------------------------------------------- P1/P2: physics port + features vs frozen Python
rng=np.random.default_rng(20261206);rain=d.rain_mm.values.astype(float);doy=d.index.dayofyear.values;X=design(rain,doy,True,True)
worst=dict(q=0,sat=0,qf=0,qg=0,feat=0)
for k in range(50):
    pv=[float(rng.uniform(*BOUNDS[i])) for i in range(9)];pf=SCR/f'rand_{k}.txt'
    pf.write_text('schema=DailyHybridPhysicsParams-v1\nsource_sha256='+'0'*64+'\nfit_end=2014-12-31\n'+''.join(f'{n}={v!r}\n' for n,v in zip(NAMES,pv)));out=SCR/f'rand_{k}.csv'
    if out.exists():out.unlink()
    code,msg=sh([P,pf,DAILY,out]);assert code==0,msg;c=pd.read_csv(out);q,sat,qf,qg=sim(pv,rain,doy)
    for key,ref,col in (('q',q,'phys_q_mm_day'),('sat',sat,'phys_sat'),('qf',qf,'phys_fast_mm_day'),('qg',qg,'phys_slow_mm_day')):worst[key]=max(worst[key],float(np.max(np.abs(c[col].values-ref)/(1+np.abs(ref)))))
    worst['feat']=max(worst['feat'],float(np.abs(c[[f'f{j}' for j in range(15)]].values-X).max()))
rec('P1 physics port vs frozen Python sim (50 random parameter sets)',max(worst['q'],worst['sat'],worst['qf'],worst['qg'])<1e-9,{k:f'{v:.2e}' for k,v in worst.items() if k!='feat'})
rec('P2 15 reference features vs frozen Python design()',worst['feat']<1e-12,f"{worst['feat']:.2e}")
# ---------------------------------------------------------------- L1: no discharge enters physics/features
dq=d.copy();m=dq.q_mm_h.notna();dq.loc[m,'q_mm_h']=np.random.default_rng(1).uniform(.001,.5,int(m.sum()));DQ=SCR/'synth_daily_Qrandom.csv';dq.to_csv(DQ,float_format='%.10g')
a,b=SCR/'probe_a.csv',SCR/'probe_b.csv'
for f in (a,b):
    if f.exists():f.unlink()
sh([P,PHYS,DAILY,a]);sh([P,PHYS,DQ,b]);rec('L1 physics+feature channels identical when ALL discharge is replaced',a.read_bytes()==b.read_bytes())
# ---------------------------------------------------------------- trainings (parallel, 1 thread each)
dpert_score=d.copy();ds=(dpert_score.index.year>=2015)&(dpert_score.index.year<=2018)&dpert_score.q_mm_h.notna();dpert_score.loc[ds,'q_mm_h']*=1.7;DS=SCR/'synth_daily_scorepert.csv';dpert_score.to_csv(DS,float_format='%.10g')
dpert_fit=d.copy();df=(dpert_fit.index.year>=2010)&(dpert_fit.index.year<=2011)&dpert_fit.q_mm_h.notna();dpert_fit.loc[df,'q_mm_h']*=1.7;DF=SCR/'synth_daily_fitpert.csv';dpert_fit.to_csv(DF,float_format='%.10g')
jobs=[('ffn42','ffn',42,DAILY),('ffn42b','ffn',42,DAILY),('ffn43','ffn',43,DAILY),('ffn_sp','ffn',42,DS),('ffn_fp','ffn',42,DF),('lstm42','lstm',42,DAILY),('lstm43','lstm',43,DAILY),('lstm_sp','lstm',42,DS),('lstm_fp','lstm',42,DF)]
with ThreadPoolExecutor(9) as ex:outs=dict((j[0],r) for j,r in zip(jobs,ex.map(lambda j:train(j[0],j[1],j[2],j[3]),jobs)))
for tag,(dd,code,msg) in outs.items():rec(f'T0 trainer completes on synthetic data: {tag}',code==0,msg.splitlines()[-1] if msg else '')
B={k:v[0] for k,v in outs.items()}
for tag in ('ffn42','lstm42','ffn43','lstm43'):
    code,msg=verify(B[tag]);rec(f'V0 fresh-process reload verifier PASS: {tag}',code==0 and msg.startswith('PASS'),msg)
def nse(dd):
    p=pd.read_csv(dd/'predictions.csv');return float(1-((p.observed-p.predicted)**2).sum()/((p.observed-p.observed.mean())**2).sum())
rec('S1 sanity: synthetic-truth NSE of the two hybrids (not a gate)',True,{t:round(nse(B[t]),3) for t in ('ffn42','lstm42')})
rec('L4 determinism: same seed twice gives byte-identical predictions',(B['ffn42']/'predictions.csv').read_bytes()==(B['ffn42b']/'predictions.csv').read_bytes())
def predcol(dd):return pd.read_csv(dd/'predictions.csv').predicted.values
for fam in ('ffn','lstm'):
    base=B[f'{fam}42'];rec(f'L2 {fam}: changing score-window discharge leaves predictions unchanged (no Q input)',np.array_equal(predcol(base),predcol(B[f'{fam}_sp'])))
    rec(f'L3 {fam}: control, changing fit-window discharge changes predictions',not np.array_equal(predcol(base),predcol(B[f'{fam}_fp'])))
# ---------------------------------------------------------------- P3/P4: scalers and channel order vs independent numpy recomputation
def check_scalers(tag,lstm):
    dd=B[tag];pf=dict(l.split('=') for l in PHYS.read_text().split('\n') if '=' in l);pv=[float(pf[k]) for k in NAMES];q,sat,qf,qg=sim(pv,rain,doy);phys=np.column_stack([q/24,sat,qf/24,qg/24])
    lab=np.array([str(t)[:10] for t in d.index]);fit=(np.arange(len(d))>=128)&np.isfinite(d.q_mm_h.values)&(lab<='2014-12-31')
    cols=(np.column_stack([rain,X[:,13],X[:,14],phys]) if lstm else np.column_stack([X,phys]));sc=pd.read_csv(dd/'scalers.csv',index_col=0);ok=True;worst=0.
    for j,name in enumerate(sc.index[:-2]):
        if lstm and j in (1,2):m_,s_=0.,1.
        else:m_,s_=cols[fit,j].mean(),max(cols[fit,j].std(),1e-9)
        worst=max(worst,abs(sc.loc[name,'mean']-m_)/(1+abs(m_)),abs(sc.loc[name,'sd']-s_)/(1+abs(s_)))
    qq=d.q_mm_h.values[fit];worst=max(worst,abs(sc.loc['target_mean','mean']-qq.mean())/(1+qq.mean()),abs(sc.loc['target_sd','mean']-qq.std())/(1+qq.std()))
    return worst,list(sc.index[:-2])
exp_f=['kernel_tau0.5','kernel_tau1','kernel_tau2','kernel_tau4','kernel_tau8','kernel_tau16','kernel_tau32','kernel_tau64','kernel_tau128','square_tau0.5','square_tau1','square_tau2','square_tau4','annual_sin','annual_cos','phys_q_mm_h','phys_saturation','phys_fast_mm_h','phys_slow_mm_h']
exp_l=['rain_mm','annual_sin','annual_cos','phys_q_mm_h','phys_saturation','phys_fast_mm_h','phys_slow_mm_h']
for tag,lstm,exp in (('ffn42',False,exp_f),('lstm42',True,exp_l)):
    w,names=check_scalers(tag,lstm);rec(f'P3 {tag}: TRAIN-only scalers equal independent numpy recomputation',w<1e-12,f'{w:.2e}');rec(f'P4 {tag}: channel order/names bound as specified ({len(exp)} channels)',names==exp)
# ---------------------------------------------------------------- W*: tampering must stop the verifier (copies only)
def edit_text(name,fn):return lambda dd:(dd/name).write_text(fn((dd/name).read_text()))
for fam in ('ffn','lstm'):
    base,other=B[f'{fam}42'],B[f'{fam}43']
    stops(f'W1 {fam}: weights byte flipped, manifest not updated',[V,clone(base,f'w1_{fam}',lambda dd:(dd/'weights.pt').write_bytes(bytes(b^1 if i==1000 else b for i,b in enumerate((dd/'weights.pt').read_bytes()))),False),DAILY,PHYS,SCR/f'w1_{fam}_r.txt'],'Manifest hash/size mismatch')
    stops(f'W2 {fam}: other-seed weights swapped in, manifest updated',[V,clone(base,f'w2_{fam}',lambda dd:shutil.copy2(other/'weights.pt',dd/'weights.pt')),DAILY,PHYS,SCR/f'w2_{fam}_r.txt'],'Reloaded predictions differ')
    stops(f'W3 {fam}: scaler mean altered, manifest updated',[V,clone(base,f'w3_{fam}',edit_text('scalers.csv',lambda t:re.sub(r'(phys_q_mm_h,)([^,]+)',lambda m:m.group(1)+repr(float(m.group(2))+1e-3),t,count=1))),DAILY,PHYS,SCR/f'w3_{fam}_r.txt'],'Archived scalers differ')
    stops(f'W4 {fam}: two channel names swapped in config, manifest updated',[V,clone(base,f'w4_{fam}',edit_text('config.txt',lambda t:t.replace('phys_q_mm_h,phys_saturation','phys_saturation,phys_q_mm_h'))),DAILY,PHYS,SCR/f'w4_{fam}_r.txt'],'Config differs')
    stops(f'W5 {fam}: physics parameter altered in config, manifest updated',[V,clone(base,f'w5_{fam}',edit_text('config.txt',lambda t:re.sub(r'physics_C=[^\n]+','physics_C=211.5',t))),DAILY,PHYS,SCR/f'w5_{fam}_r.txt'],'Config differs')
    stops(f'W6 {fam}: bundled physics file altered, provided file original',[V,clone(base,f'w6_{fam}',edit_text('physics_params.txt',lambda t:t.replace('C=210.5','C=211.5'))),DAILY,PHYS,SCR/f'w6_{fam}_r.txt'],'Provided physics file differs')
    pmod=SCR/f'phys_mod_{fam}.txt';pmod.write_text(PHYS.read_text().replace('C=210.5','C=211.5'))
    stops(f'W7 {fam}: provided physics file altered consistently in bundle copy and input',[V,clone(base,f'w7_{fam}',lambda dd:(dd/'physics_params.txt').write_text(pmod.read_text())),DAILY,pmod,SCR/f'w7_{fam}_r.txt'],'Config differs')
    dmod=SCR/f'daily_mod_{fam}.csv';t=DAILY.read_text().splitlines();t[100]=t[100].replace(t[100].split(',')[1],'99.0',1);dmod.write_text('\n'.join(t)+'\n')
    stops(f'W8 {fam}: daily.csv altered after training',[V,base,dmod,PHYS,SCR/f'w8_{fam}_r.txt'],'Config differs')
    stops(f'W9 {fam}: one stored prediction altered, manifest updated',[V,clone(base,f'w9_{fam}',edit_text('predictions.csv',lambda t:(lambda L:'\n'.join(L[:5]+[','.join(L[5].split(',')[:2]+[repr(float(L[5].split(',')[2])*1.5)])]+L[6:])+'\n')(t.splitlines()))),DAILY,PHYS,SCR/f'w9_{fam}_r.txt'],'Reloaded predictions differ')
    stops(f'W10 {fam}: last prediction row removed, manifest updated',[V,clone(base,f'w10_{fam}',edit_text('predictions.csv',lambda t:'\n'.join(t.splitlines()[:-1])+'\n')),DAILY,PHYS,SCR/f'w10_{fam}_r.txt'],'Stored prediction count differs')
    stops(f'W11 {fam}: artifact file deleted',[V,clone(base,f'w11_{fam}',lambda dd:(dd/'training_history.csv').unlink(),False),DAILY,PHYS,SCR/f'w11_{fam}_r.txt'],'Cannot read')
    stops(f'W12 {fam}: unexpected extra file',[V,clone(base,f'w12_{fam}',lambda dd:(dd/'extra.txt').write_text('x'),False),DAILY,PHYS,SCR/f'w12_{fam}_r.txt'],'Unexpected file in bundle')
    stops(f'W13 {fam}: stage changed to confirm in config, manifest updated',[V,clone(base,f'w13_{fam}',edit_text('config.txt',lambda t:t.replace('stage=dev','stage=confirm'))),DAILY,PHYS,SCR/f'w13_{fam}_r.txt'],'not a development-stage bundle')
    stops(f'W14 {fam}: confirmation flag opened in config, manifest updated',[V,clone(base,f'w14_{fam}',edit_text('config.txt',lambda t:t.replace('confirmation=closed','confirmation=open'))),DAILY,PHYS,SCR/f'w14_{fam}_r.txt'],'not a development-stage bundle')
    stops(f'W15 {fam}: manifest row removed',[V,clone(base,f'w15_{fam}',edit_text('manifest.csv',lambda t:'\n'.join(t.splitlines()[:-1])+'\n'),False),DAILY,PHYS,SCR/f'w15_{fam}_r.txt'],'Manifest file set differs')
    ex=SCR/f'w16_{fam}_r.txt';ex.write_text('x');stops(f'W16 {fam}: existing report refused',[V,base,DAILY,PHYS,ex],'Refusing existing report')
# ---------------------------------------------------------------- G*: trainer guards
nb=SCR/'g_out'
def gtrain(name,args,frag,phys=PHYS,daily=DAILY):
    if nb.exists():shutil.rmtree(nb)
    code,msg=sh([T,*args[:3],daily,phys,nb]);last=msg.splitlines()[-1] if msg else '';rec(name,code!=0 and frag in last and not nb.exists(),last)
def pfile(name,fn):p=SCR/f'pf_{name}.txt';p.write_text(fn(PHYS.read_text()));return p
gtrain('G2 stage confirm refused (confirmation closed)',['ffn',42,'confirm'],'confirmation is closed')
gtrain('G3 unknown family refused',['gru',42,'dev'],'family must be ffn or lstm')
nb.mkdir(exist_ok=True);code,msg=sh([T,'ffn',42,'dev',DAILY,PHYS,nb]);rec('G1 existing output directory refused',code!=0 and 'Refusing existing bundle directory' in msg,msg.splitlines()[-1] if msg else '')
shutil.rmtree(nb)
gtrain('G4 missing parameter refused',['ffn',42,'dev'],'exactly',pfile('miss',lambda t:t.replace('ks=0.04\n','')))
gtrain('G5 duplicate key refused',['ffn',42,'dev'],'Duplicate physics key',pfile('dup',lambda t:t+'C=210.5\n'))
gtrain('G6 parameter outside frozen bounds refused',['ffn',42,'dev'],'out of frozen bounds',pfile('oob',lambda t:t.replace('C=210.5','C=1000.0')))
gtrain('G7 non-finite parameter refused',['ffn',42,'dev'],'out of frozen bounds',pfile('nan',lambda t:t.replace('g=1.8','g=nan')))
gtrain('G8 wrong schema refused',['ffn',42,'dev'],'Unsupported physics file schema',pfile('schema',lambda t:t.replace('DailyHybridPhysicsParams-v1','v0')))
gtrain('G9 parameters not from the development fit window refused',['ffn',42,'dev'],'development fit window',pfile('fit',lambda t:t.replace('fit_end=2014-12-31','fit_end=2018-12-31')))
gtrain('G10 abbreviated source hash refused',['ffn',42,'dev'],'full 64-hex',pfile('sha',lambda t:re.sub(r'source_sha256=[0-9a-f]+','source_sha256=7c460943',t)))
gtrain('G11 extra key refused',['ffn',42,'dev'],'exactly',pfile('extra',lambda t:t+'foo=1\n'))
dn=SCR/'daily_nan.csv';L=DAILY.read_text().splitlines();L[50]=L[50].split(',')[0]+',nan,'+','.join(L[50].split(',')[2:]);dn.write_text('\n'.join(L)+'\n');gtrain('G12 non-finite rain refused',['ffn',42,'dev'],'Nonfinite/negative daily input',daily=dn)
dg=SCR/'daily_neg.csv';L=DAILY.read_text().splitlines();L[50]=L[50].split(',')[0]+',-1.0,'+','.join(L[50].split(',')[2:]);dg.write_text('\n'.join(L)+'\n');gtrain('G13 negative rain refused',['ffn',42,'dev'],'Nonfinite/negative daily input',daily=dg)
de=SCR/'daily_early.csv';de.write_text('\n'.join(DAILY.read_text().splitlines()[:2300])+'\n');gtrain('G14 data ending inside the score window refused',['ffn',42,'dev'],'does not cover the full development score window',daily=de)
# ---------------------------------------------------------------- C1: recipe constants identical to the closed trainer
closed=(HERE/'daily_simulation_trainer.cpp').read_text();common=(HERE/'daily_hybrid_common.h').read_text()
ok=all(s in closed for s in ('AdamOptions(2e-3).weight_decay(1e-4)','lstm?150:600,batch=128','spin=128,seq=90','Linear(in,32)','Linear(32,32)','LSTMOptions(in,32)'))
ok=ok and all(s in common for s in ('kSpin = 128, kSeq = 90, kWidth = 32, kBatch = 128, kFfnEpochs = 600, kLstmEpochs = 150','kLr = 2e-3, kWeightDecay = 1e-4','kFitEnd = "2014-12-31"','kScoreEnd = "2018-12-31"'))
rec('C1 recipe/windows identical to the closed trainer; confirmation window absent',ok and 'confirm' not in common.replace('confirmation','').replace('closed',''),'')
summary=dict(schema='D2SyntheticValidationEvidence-v1',synthetic_only=True,real_data_read=False,real_calibration_or_training=False,binaries_sha256=bins,sources_sha256=src,synthetic_daily_sha256=sha(DAILY),synthetic_physics_sha256=sha(PHYS),
    tests=results,passed=sum(r['passed'] for r in results),total=len(results),all_passed=all(r['passed'] for r in results),wall_seconds=round(time.time()-t0,1))
EVID.write_text(json.dumps(summary,indent=1)+'\n');print(f"\n{summary['passed']}/{summary['total']} passed in {summary['wall_seconds']} s",'ALL PASSED' if summary['all_passed'] else 'FAILURES PRESENT')
