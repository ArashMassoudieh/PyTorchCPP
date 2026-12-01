#!/usr/bin/env python3
"""Forecast v12 (persistence_with_soil_feature_v1) Stage A: FFN hybrid, seeds 42/43/44, arms train2015 and
train2015_2016 (record storm unseen). Single factor vs the matching v11 jobs of the verified 2018 batch: reference
recipe + native package (v4 dual-stream). Frozen criteria are in CLAUDE_V12_STAGE_A_PLAN_DRAFT_20261201.md.
6 neural fits, no physical runs, no retries. Uses helpers from existing pinned scripts; modifies none of them."""
import argparse,csv,json,math,os,shutil,statistics,subprocess
from pathlib import Path
from run_hydrofusion_six_fit_screen import bounded_fit,digest,write_new,directory_bytes
from run_hydrofusion_preissue_screen import LIMITS
from evaluate_causal_forecast_methods import metrics
from verify_one_year_inner_reliability import integer
HERE=Path(__file__).resolve().parent
BASE=Path('/home/arash/Dropbox/HydroPINN paper')
DATA=BASE/'data/hydrofusion_multi_year_2018_inputs_20261201_b'
PRIOR=BASE/'results/hydrofusion_multi_year_2018_scaling_20261201'
FAMILY='ffn_physical_forecast';RECIPE='persistence_with_soil_feature_v1'
ARMS={'train2015':dict(train_end=8760,train_rows=5693,validation_rows=20044),'train2015_2016':dict(train_end=17544,train_rows=12197,validation_rows=13533)}
VALIDATION_END=35063;TEST_END=35064
V4=DATA/'native_v4_eval2018_end35063/native_input_manifest.json'
ENV=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='',MALLOC_ARENA_MAX='2')
def name(arm,seed):return f'v12a_{arm}_{FAMILY}_s{seed}'
def read_support(path,arm):
 a=ARMS[arm];out={'train':{},'validation':{}}
 for z in csv.DictReader(Path(path).open()):
  s=z['split'];x=integer(z['target_x']);assert s in out and (0<x<=a['train_end'] if s=='train' else a['train_end']<x<=VALIDATION_END) and x not in out[s]
  y=float(z['observed']);assert math.isfinite(y) and y>=0;out[s][x]=y
 assert {k:len(v) for k,v in out.items()}=={'train':a['train_rows'],'validation':a['validation_rows']};return out
def check(p):
 assert p['limits']==LIMITS and p['new_neural_fits']==6 and p['physical_evaluations']==0 and len(p['jobs'])==6
 assert {(j['arm'],j['seed']) for j in p['jobs']}=={(a,s) for a in ARMS for s in (42,43,44)}
 for f,h in p['pins'].items():assert digest(f)==h,f
 allowed={'experiment_id','hydrofusion_reference_recipe','hydrofusion_native_manifest_path','hydrofusion_native_manifest_sha256'}
 for j in p['jobs']:
  c=json.loads(Path(j['config']).read_text());o=json.loads(Path(j['control_config']).read_text())
  diff={k for k in set(c)|set(o) if c.get(k)!=o.get(k)};assert diff<=allowed and 'hydrofusion_reference_recipe' in diff,(j['name'],diff)
  assert c['hydrofusion_reference_recipe']==RECIPE and c['hydrofusion_native_manifest_path']==str(V4) and c['epochs']==50 and c['train_end_x']==ARMS[j['arm']]['train_end'] and c['validation_end_x']==VALIDATION_END and c['hydrofusion_development_only']
def prepare(a):
 r=a.root;r.mkdir(exist_ok=False)
 for d in ['executables','configs','provenance']:(r/d).mkdir()
 shutil.copy2('/mnt/3rd900/Projects/PyTorchCPP/build-v12-soil-20261201/HydroBatchSoilV12',r/'executables/HydroBatch');shutil.copy2('/tmp/v12/verifier_v12',r/'executables/verifier')
 shutil.copy2('/tmp/v12/v12_feature_preflight',r/'provenance/v12_feature_preflight')
 for arm in ARMS:shutil.copy2(DATA/f'v12_support/support_{arm}.csv',r/f'support_{arm}.csv');read_support(r/f'support_{arm}.csv',arm)
 dispatch=HERE.parents[2]/'build-v12-soil-20261201'/('stage_a_'+digest(r/'support_train2015.csv')[:10]);dispatch.mkdir(exist_ok=False);jobs=[]
 for arm in ARMS:
  for seed in (42,43,44):
   ctrl=PRIOR/'configs'/f'm2018_{arm}_{FAMILY}_s{seed}.json';base=json.loads(ctrl.read_text());assert base['hydrofusion_reference_recipe']=='persistence_with_physics_context_v1'
   c=dict(base,experiment_id=name(arm,seed),hydrofusion_reference_recipe=RECIPE,hydrofusion_native_manifest_path=str(V4),hydrofusion_native_manifest_sha256=digest(V4))
   cfg=dispatch/(name(arm,seed)+'.json');write_new(cfg,c);batch=cfg.with_suffix('.batch');batch.write_text(f'{FAMILY} {cfg.name}\n');shutil.copy2(cfg,r/'configs'/cfg.name);shutil.copy2(batch,r/'configs'/batch.name)
   jobs.append(dict(name=name(arm,seed),arm=arm,family=FAMILY,seed=seed,neural=True,config=str(cfg),batch=str(batch),control_config=str(ctrl)))
 src=[HERE/n for n in ['hydrofusion_soil_feature.h','hydrofusion_prepared_native_package_v4.h','hydrofusion_v12_training_preflight.cpp','build_v12_feature_preflight.sh','run_v12_stage_a.py','verify_v12_stage_a.py','verify_v12_stage_a_prelaunch.py']]
 files=[p for d in ['executables','configs','provenance'] for p in (r/d).rglob('*') if p.is_file()]+[r/f'support_{a_}.csv' for a_ in ARMS]+src+[V4,*V4.parent.rglob('*.json'),*V4.parent.rglob('intervals.csv'),DATA/'preissue_rain.csv',DATA/'preissue_rain_provenance.json']+[Path(j[k]) for j in jobs for k in ('config','batch','control_config')]+[PRIOR/'independent_final_check.json']
 plan=dict(schema='V12StageA-v1',authorization='User chat 2026-12-01 "Go ahead with your recommendation" (Stage A as drafted: 6 FFN fits)',jobs=jobs,new_neural_fits=6,physical_evaluations=0,
  binary=str(r/'executables/HydroBatch'),verifier=str(r/'executables/verifier'),limits=LIMITS,pins={str(f):digest(f) for f in sorted(set(files),key=str)},no_retries=True,no_expansion=True,
  criteria=dict(primary='v12 seed-ensemble NSE >= matching v11 ensemble NSE + 0.03 on the intersection of v12 and v11 eligible rows within 2017-2018, in BOTH arms',coprimary='SSE on rows with origin rain rate >= 10 mm/h lower for v12 in BOTH arms',reported='R2, bias, 2018-only rows, POT3, per-seed paired differences, onset-hour SSE, NSE vs 0.80 stretch',verdict='SUPPORTED only if primary and co-primary hold in both arms; else NOT SUPPORTED; no rescue analyses'),
  scope='2018 is a quasi-held-out year, not a certified blind test; v12 eligibility is a subset of v11 eligibility; controls are the verified v11 FFN hybrid jobs of the 2018 batch (same seeds and recipe except reference recipe and package)',
  commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
 write_new(r/'screen_plan.json',plan);check(plan);print('PREPARED 6 v12 FFN-hybrid fits')
def launch(a):
 r=a.root;p=json.loads((r/'screen_plan.json').read_text());check(p);assert (r/'independent_prelaunch.json').exists()
 write_new(r/'launch_claim.json',dict(plan_sha=digest(r/'screen_plan.json'),new_neural_fits=6));(r/'fits').mkdir();done=[]
 data={arm:read_support(r/f'support_{arm}.csv',arm) for arm in ARMS};q90={}
 for arm in ARMS:
  v=sorted(data[arm]['train'].values());t=.9*(len(v)-1);i=int(t);q90[arm]=v[i]+(v[i+1]-v[i])*(t-i)
 try:
  for j in p['jobs']:
   check(p);fit=r/'fits'/j['name'];fit.mkdir();write_new(fit/'launch_claim.json',dict(config_sha=digest(j['config'])));print('START',j['name'],flush=True)
   receipt=bounded_fit([p['binary'],j['batch'],str(fit/'bundles')],fit,ENV,LIMITS);bundle=fit/'bundles'/j['name']
   history=list(csv.DictReader((bundle/'training_history.csv').open()));assert len(history)==50 and [k for k,z in enumerate(history) if z['selected_checkpoint']=='1']==[49]
   assert list(csv.DictReader((bundle/'models.csv').open()))[0]['format']=='hydrofusion-forecast-v12'
   with (fit/'fresh_reload.log').open('x') as f:subprocess.run([p['verifier'],str(bundle),str(fit/'validation_predictions.csv')],stdout=f,stderr=subprocess.STDOUT,env=ENV,check=True,timeout=3600)
   truth=data[j['arm']]['validation'];seen=set();y=[];pred=[]
   for z in csv.DictReader((fit/'validation_predictions.csv').open()):
    x=integer(z['x']);assert x in truth and x not in seen and z['split']=='validation' and z['approach']==FAMILY;seen.add(x);v=float(z['observed']);o=float(z['predicted']);assert v==truth[x] and math.isfinite(o) and o>=0;y.append(v);pred.append(o)
   assert seen==set(truth);m=metrics(y,pred,q90[j['arm']]);m['r_squared']=statistics.correlation(y,pred)**2 if statistics.pstdev(pred)>0 else None
   assert directory_bytes(fit)<LIMITS['artifact_bytes_per_fit'];receipt.update(score=m,sha256={str(f.relative_to(fit)):digest(f) for f in fit.rglob('*') if f.is_file()});write_new(fit/'completion.json',receipt)
   done.append(dict(name=j['name'],arm=j['arm'],seed=j['seed'],score=m));print('VERIFIED',json.dumps(done[-1]),flush=True)
  write_new(r/'screen_completion.json',dict(plan_sha=digest(r/'screen_plan.json'),completed=done,new_neural_fits=6,no_expansion=True))
 except BaseException as e:write_new(r/'screen_failure.json',dict(error=repr(e),completed=done,no_retry=True));raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--launch',action='store_true');a=p.parse_args();launch(a) if a.launch else prepare(a)
