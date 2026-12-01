#!/usr/bin/env python3
"""2018-evaluation multi-year data-scaling study: train 2015 / 2015-2016 / 2015-2017, common 2018 scoring.

Single factor = number of training years. Every other setting is copied from the closed
full-2015/2016 stage configs. 24 neural fits + 2 physical evaluations; the 2015-2016 physical
calibration was run before plan creation (TRAIN-only, 321 calls). Reuses helpers from
run_full_year_training_methods.py's imports; does not modify any pinned prior source.
"""
import argparse,csv,json,math,os,shutil,statistics,subprocess
from pathlib import Path
from run_hydrofusion_six_fit_screen import bounded_fit,digest,write_new,directory_bytes
from run_hydrofusion_preissue_screen import LIMITS
from evaluate_causal_forecast_methods import metrics
from verify_one_year_inner_reliability import integer
HERE=Path(__file__).resolve().parent
BASE=Path('/home/arash/Dropbox/HydroPINN paper')
DATA=BASE/'data/hydrofusion_multi_year_2018_inputs_20261201_b'
PRIOR=BASE/'data/hydrofusion_multi_year_scaling_20261130'
CLOSED=BASE/'results/hydrofusion_full_year_train2015_eval2016_20261129'
MULTI1=BASE/'results/hydrofusion_multi_year_scaling_20261130'
NEURAL=['ffn_causal_forecast','lstm_hydrofusion','ffn_physical_forecast','lstm_physical_forecast']
PHYSICS_FAMILIES=['ffn_physical_forecast','lstm_physical_forecast','pinn_causal_forecast']
ARMS={'train2015':dict(train_end=8760,train_rows=6112,validation_rows=20757,params=None),
      'train2015_2016':dict(train_end=17544,train_rows=13073,validation_rows=13789,params=str(PRIOR/'physical_TRAIN_selected_train2015_2016_run1.json')),
      'train2015_2017':dict(train_end=26304,train_rows=20208,validation_rows=6678,params=str(DATA/'physical_TRAIN_selected_train2015_2017_run1.json'))}
VALIDATION_END=35063;TEST_END=35064;PHYS=['storage_coeff','lambda_decay','runoff_coeff','forcing_gain']
ENV=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='',MALLOC_ARENA_MAX='2')
PACKAGE=dict(manifest=DATA/'native_eval2018_end35063/native_input_manifest.json',
             rain=DATA/'preissue_rain.csv',
             provenance=DATA/'preissue_rain_provenance.json')

def read_support(path,arm):
 a=ARMS[arm];out={'train':{},'validation':{}}
 for z in csv.DictReader(Path(path).open()):
  s=z['split'];x=integer(z['target_x']);assert s in out and (0<x<=a['train_end'] if s=='train' else a['train_end']<x<=VALIDATION_END) and x not in out[s]
  y=float(z['observed']);assert math.isfinite(y) and y>=0;out[s][x]=y
 assert {k:len(v) for k,v in out.items()}=={'train':a['train_rows'],'validation':a['validation_rows']};return out

def job_name(arm,family,seed):return f'm2018_{arm}_{family}_s{seed}'

def check(p):
 assert p['limits']==LIMITS and p['new_neural_fits']==36 and p['physical_evaluations']==3 and len(p['jobs'])==39
 want={(arm,f,s) for arm in ARMS for f in NEURAL for s in [42,43,44]}|{(arm,'pinn_causal_forecast',42) for arm in ARMS}
 assert {(j['arm'],j['family'],j['seed']) for j in p['jobs']}==want
 for f,h in p['pins'].items():assert digest(f)==h,f
 for j in p['jobs']:
  c=json.loads(Path(j['config']).read_text());a=ARMS[j['arm']]
  assert c['epochs']==50 and c['train_end_x']==a['train_end'] and c['validation_end_x']==VALIDATION_END and c['test_end_x']==TEST_END
  assert c['hydrofusion_checkpoint_selection']==('fixed_last_epoch_v1' if j['neural'] else 'best_validation_v1') and c['hydrofusion_hidden_dropout']==0. and c['hydrofusion_development_only'] and not c['shuffle_training']
  assert c['hydrofusion_native_manifest_path']==str(PACKAGE['manifest']) and c['hydrofusion_preissue_rain_path']==str(PACKAGE['rain'])

def prepare(a):
 r=a.root;r.mkdir(exist_ok=False)
 for d in ['executables','configs','provenance']:(r/d).mkdir()
 feat=BASE/'results/hydrofusion_physics_feature_hybrid_six_fit_20261129'
 assert (feat/'independent_final_check.json').exists()
 for name in ['HydroBatch','verifier']:shutil.copy2(feat/'executables'/name,r/'executables'/name)
 for name in ['calibrate_multi_year_2018_physical','multi_year_2018_feature_preflight']:shutil.copy2(Path('/tmp/multiyear2018_bins')/name,r/'provenance'/name)
 for arm in ARMS:shutil.copy2(DATA/f'support_{arm}.csv',r/f'support_{arm}.csv');read_support(r/f'support_{arm}.csv',arm)
 manifest=json.loads(PACKAGE['manifest'].read_text());assert manifest['end_interval_x_exclusive']==35063
 hashes=dict(hydrofusion_native_manifest_sha256=digest(PACKAGE['manifest']),hydrofusion_preissue_rain_sha256=digest(PACKAGE['rain']),hydrofusion_preissue_rain_provenance_sha256=digest(PACKAGE['provenance']))
 dispatch=HERE.parents[2]/'build-hf-state-reference-20261128'/('multi_year2018_'+digest(r/'support_train2015_2017.csv')[:10]);dispatch.mkdir(exist_ok=False);jobs=[];extra=[]
 for arm,a_ in ARMS.items():
  params=json.loads(Path(a_['params']).read_text()) if a_['params'] else json.loads((BASE/'audits/full_year_training_recovery_20261129/physical_TRAIN_selected.json').read_text())
  if a_['params']:assert params['train_end_x']==a_['train_end'] and params['train_rows']==a_['train_rows'] and params['objective_calls']==321
  for family in NEURAL+['pinn_causal_forecast']:
   for seed in ([42,43,44] if family in NEURAL else [42]):
    src=CLOSED/'configs'/f'train2015_eval2016_{family}_s{seed}.json';base=json.loads(src.read_text());name=job_name(arm,family,seed)
    c=dict(base,experiment_id=name,train_end_x=a_['train_end'],validation_end_x=VALIDATION_END,test_end_x=TEST_END,**hashes)
    c['hydrofusion_native_manifest_path']=str(PACKAGE['manifest']);c['hydrofusion_preissue_rain_path']=str(PACKAGE['rain'])
    if family in PHYSICS_FAMILIES:c.update({k:params[k] for k in PHYS})
    cfg=dispatch/(name+'.json');write_new(cfg,c);batch=cfg.with_suffix('.batch');batch.write_text(f'{family} {cfg.name}\n');shutil.copy2(cfg,r/'configs'/cfg.name);shutil.copy2(batch,r/'configs'/batch.name)
    jobs.append(dict(name=name,arm=arm,family=family,seed=seed,neural=family in NEURAL,config=str(cfg),batch=str(batch)))
 files=[p for d in ['executables','configs'] for p in (r/d).rglob('*') if p.is_file()]+[r/f'support_{arm}.csv' for arm in ARMS]+[p for p in (DATA).glob('*.json')]+[p for p in DATA.glob('*support*.csv')]+[p for p in (r/'provenance').iterdir()]+[HERE/n for n in ['hydrofusion_multi_year_2018_training_preflight.cpp','calibrate_multi_year_2018_physical.cpp','build_multi_year_2018_feature_preflight.sh','build_multi_year_2018_physical_calibrator.sh','extract_mrms_preissue_2018_extension.py']]+[PACKAGE['manifest'],PACKAGE['manifest'].parent/manifest['interval_csv'],PACKAGE['rain'],PACKAGE['provenance'],*[Path(v['params']) for v in ARMS.values() if v['params']],Path(__file__),HERE/'verify_multi_year_2018_training_methods.py',HERE/'verify_multi_year_2018_prelaunch.py',HERE/'build_multi_year_2018_inputs.py',HERE/'run_hydrofusion_six_fit_screen.py']+[Path(j[k]) for j in jobs for k in ['config','batch']]
 plan=dict(schema='MultiYearDataScaling2018-v1',authorization='PENDING USER APPROVAL of this exact job table (not yet granted)',jobs=jobs,new_neural_fits=36,physical_evaluations=3,physical_parameter_fits=1,
  physical_calibration_status='2015-2017 TRAIN-only 321-call fit run twice before plan (identical); 2015 and 2015-2016 calibrations replayed bit-identical by the 2018 tool; 2015-2016 params reused from the verified multi-year batch',
  binary=str(r/'executables/HydroBatch'),verifier=str(r/'executables/verifier'),limits=LIMITS,pins={str(f):digest(f) for f in files},no_retries=True,no_expansion=True,
  calendar='Arms train2015 (eval 2016-2018), train2015_2016 (eval 2017-2018), train2015_2017 (eval 2018); common 2018 intersection scoring plus per-year windows and POT3 event diagnostics',
  policy='Fixed 50 epochs last checkpoint; no evaluation-based selection or adaptation; configs copied from the closed 2015/2016 stage with only window/package/physical-parameter fields changed',
  scope='2018 pre-issue rain is newly extracted and 2018 has not been scored with these pre-issue-rain recipes (though 2018 discharge was used in earlier, different pipelines), so it is a quasi-held-out year, not a certified blind final test; 2016/2017 are reused development years; no reserved reads (seal x>=77016)',
  gates=dict(practical=0.70,stretch=0.80,metrics=['nse','r_squared'],bias_abs_percent=2.0,scaling_hypothesis='per neural family, seed-ensemble NSE on common 2018 rows must rise by >=0.03 at each step T1->T2->T3 in >=3 of 4 neural families; otherwise recorded as NOT supported',event_diagnostic='POT3 on observed 2018 hourly discharge (largest 3n hourly peaks over n years, >=7 day separation), simulated peak matched within +-24 h, success = APE<=20% and TE<=3 h; reported, not gated'),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),equal_seed_ensemble_rule='Fixed arithmetic mean, no evaluation-fitted weights')
 write_new(r/'screen_plan.json',plan);check(plan);print('PREPARED 24 neural fits + 2 physical evaluations')

def launch(a):
 r=a.root;p=json.loads((r/'screen_plan.json').read_text());check(p);assert (r/'independent_prelaunch.json').exists()
 write_new(r/'launch_claim.json',dict(plan_sha=digest(r/'screen_plan.json'),new_neural_fits=36,physical_evaluations=3));(r/'fits').mkdir();done=[]
 data={arm:read_support(r/f'support_{arm}.csv',arm) for arm in ARMS};q90={}
 for arm in ARMS:
  v=sorted(data[arm]['train'].values());t=.9*(len(v)-1);i=int(t);q90[arm]=v[i]+(v[i+1]-v[i])*(t-i)
 try:
  for j in p['jobs']:
   check(p);fit=r/'fits'/j['name'];fit.mkdir();write_new(fit/'launch_claim.json',dict(config_sha=digest(j['config']),neural_fit=j['neural']));print('START',j['name'],flush=True)
   receipt=bounded_fit([p['binary'],j['batch'],str(fit/'bundles')],fit,ENV,LIMITS);bundle=fit/'bundles'/j['name']
   if j['neural']:
    history=list(csv.DictReader((bundle/'training_history.csv').open()));assert len(history)==50 and [k for k,z in enumerate(history) if z['selected_checkpoint']=='1']==[49]
   with (fit/'fresh_reload.log').open('x') as f:subprocess.run([p['verifier'],str(bundle),str(fit/'validation_predictions.csv')],stdout=f,stderr=subprocess.STDOUT,env=ENV,check=True,timeout=3600)
   truth=data[j['arm']]['validation'];seen=set();y=[];pred=[]
   for z in csv.DictReader((fit/'validation_predictions.csv').open()):
    x=integer(z['x']);assert x in truth and x not in seen and z['split']=='validation' and z['approach']==j['family'];seen.add(x);v=float(z['observed']);o=float(z['predicted']);assert v==truth[x] and math.isfinite(o) and o>=0;y.append(v);pred.append(o)
   assert seen==set(truth);m=metrics(y,pred,q90[j['arm']]);m['r_squared']=statistics.correlation(y,pred)**2 if statistics.pstdev(pred)>0 else None
   assert directory_bytes(fit)<LIMITS['artifact_bytes_per_fit'];receipt.update(score=m,sha256={str(f.relative_to(fit)):digest(f) for f in fit.rglob('*') if f.is_file()});write_new(fit/'completion.json',receipt)
   done.append(dict(name=j['name'],arm=j['arm'],family=j['family'],seed=j['seed'],score=m));print('VERIFIED',json.dumps(done[-1]),flush=True)
  write_new(r/'screen_completion.json',dict(plan_sha=digest(r/'screen_plan.json'),completed=done,new_neural_fits=36,physical_evaluations=3,no_expansion=True))
 except BaseException as e:write_new(r/'screen_failure.json',dict(error=repr(e),completed=done,no_retry=True));raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--launch',action='store_true');a=p.parse_args();launch(a) if a.launch else prepare(a)
