#!/usr/bin/env python3
"""2019-2023-evaluation multi-year data-scaling study, staged by rain availability.

Stage s1  : train 2015-2018 (x<=35064), evaluate 2019 (x<=43824).        13 jobs: 12 neural + 1 physical.
Stage s2  : train 2015-2018 and 2015-2020 (x<=52608), both evaluated through 2021 (x<=61368); common window 2021. 26 jobs.
Stage full: s1 arm evaluated through target x=77014 (2023-10-14 22:00Z interval end) plus train 2015-2020 (x<=52608) evaluated 2021 .. 2023-10-14;
            common-window scoring on 2021 .. 2023-10-14.                  26 jobs: 24 neural + 2 physical.
Single factor = number of training years. Every other setting is copied from the closed full-2015/2016 stage configs, with
the same binaries and recipes as the verified 2018 batch (v11 FFN hybrid, v9 LSTM hybrid). TRAIN-only 321-call physical
calibration per arm is run before plan creation. Row counts come from the preflight supports at prepare time and are pinned
in the plan. Observed-Q seal x>=77016; the last evaluated target is x=77014 (validateSplitCutoffs needs validation_end<test_end<77016, so 77015 cannot be a validation target). Reuses helpers from the pinned prior scripts.
"""
import argparse,csv,json,math,os,shutil,statistics,subprocess
from pathlib import Path
from run_hydrofusion_six_fit_screen import bounded_fit,digest,write_new,directory_bytes
from run_hydrofusion_preissue_screen import LIMITS
from evaluate_causal_forecast_methods import metrics
from verify_one_year_inner_reliability import integer
HERE=Path(__file__).resolve().parent
BASE=Path('/home/arash/Dropbox/HydroPINN paper')
CLOSED=BASE/'results/hydrofusion_full_year_train2015_eval2016_20261129'
FEAT=BASE/'results/hydrofusion_physics_feature_hybrid_six_fit_20261129'
NEURAL=['ffn_causal_forecast','lstm_hydrofusion','ffn_physical_forecast','lstm_physical_forecast']
PHYSICS_FAMILIES=['ffn_physical_forecast','lstm_physical_forecast','pinn_causal_forecast']
ARMS={'train2015_2018':35064,'train2015_2020':52608}
STAGES={'s1':dict(arms=['train2015_2018'],validation_end=43824,data='hydrofusion_multi_year_2023_inputs_s1_eval2019'),
        's2':dict(arms=['train2015_2018','train2015_2020'],validation_end=61368,data='hydrofusion_multi_year_2023_inputs_s2_eval2021'),
        'full':dict(arms=['train2015_2018','train2015_2020'],validation_end=77014,data='hydrofusion_multi_year_2023_inputs_full')}
PHYS=['storage_coeff','lambda_decay','runoff_coeff','forcing_gain']
V1=BASE/'results/hydrofusion_multi_year_2023_s2_20261203'
ENV=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='',MALLOC_ARENA_MAX='2')

def stage_paths(stage):
 st=STAGES[stage];d=BASE/'data'/st['data'];return st,d,dict(manifest=d/f"main_end{st['validation_end']}/native_input_manifest.json",rain=d/'preissue_rain.csv',provenance=d/'preissue_rain_provenance.json')

def read_support(path,arm,validation_end,counts=None):
 end=ARMS[arm];out={'train':{},'validation':{}}
 for z in csv.DictReader(Path(path).open()):
  s=z['split'];x=integer(z['target_x']);assert s in out and (0<x<=end if s=='train' else end<x<=validation_end) and x not in out[s]
  y=float(z['observed']);assert math.isfinite(y) and y>=0;out[s][x]=y
 if counts is not None:assert {k:len(v) for k,v in out.items()}==counts
 return out

def job_name(stage,arm,family,seed):return f'm2023{stage}_{arm}_{family}_s{seed}'

def check(p):
 st,d,pk=stage_paths(p['stage']);arms=st['arms'];VAL=st['validation_end']
 assert p['limits']==LIMITS and p['new_neural_fits']==12*len(arms) and p['physical_evaluations']==len(arms) and len(p['jobs'])==13*len(arms) and set(p['arms'])==set(arms)
 want={(arm,f,s) for arm in arms for f in NEURAL for s in [42,43,44]}|{(arm,'pinn_causal_forecast',42) for arm in arms}
 assert {(j['arm'],j['family'],j['seed']) for j in p['jobs']}==want
 for f,h in p['pins'].items():assert digest(f)==h,f
 for j in p['jobs']:
  c=json.loads(Path(j['config']).read_text())
  assert c['epochs']==50 and c['train_end_x']==ARMS[j['arm']] and c['validation_end_x']==VAL and c['test_end_x']==VAL+1
  assert c['hydrofusion_checkpoint_selection']==('fixed_last_epoch_v1' if j['neural'] else 'best_validation_v1') and c['hydrofusion_hidden_dropout']==0. and c['hydrofusion_development_only'] and not c['shuffle_training']
  assert c['hydrofusion_native_manifest_path']==str(pk['manifest']) and c['hydrofusion_preissue_rain_path']==str(pk['rain'])

def prepare(a):
 st,DATA,PACKAGE=stage_paths(a.stage);arms=st['arms'];VAL=st['validation_end'];r=a.root;r.mkdir(exist_ok=False)
 for d in ['executables','configs','provenance']:(r/d).mkdir()
 assert (FEAT/'independent_final_check.json').exists()
 shutil.copy2(FEAT/'executables'/'HydroBatch',r/'executables'/'HydroBatch');shutil.copy2(V1/'executables/verifier_1thread',r/'executables'/'verifier')  # verifier = torch threads=1 build (matches training; s2 resume addendum)
 for n in ['hydrofusion_native_family_reproduction_1thread.cpp','build_forecast_native_verifier_1thread.sh']:shutil.copy2(V1/'provenance'/n,r/'provenance'/n)
 for name in ['calibrate_multi_year_2023_physical','multi_year_2023_feature_preflight']:shutil.copy2(Path('/tmp/multiyear2023_bins')/name,r/'provenance'/name)
 counts={}
 for arm in arms:
  shutil.copy2(DATA/f'support_{arm}.csv',r/f'support_{arm}.csv');d=read_support(r/f'support_{arm}.csv',arm,VAL);counts[arm]={k:len(v) for k,v in d.items()}
 manifest=json.loads(PACKAGE['manifest'].read_text());assert manifest['end_interval_x_exclusive']==VAL
 hashes=dict(hydrofusion_native_manifest_sha256=digest(PACKAGE['manifest']),hydrofusion_preissue_rain_sha256=digest(PACKAGE['rain']),hydrofusion_preissue_rain_provenance_sha256=digest(PACKAGE['provenance']))
 dispatch=HERE.parents[2]/'build-hf-state-reference-20261128'/(f'multi_year2023{a.stage}_'+digest(r/'support_train2015_2018.csv')[:10]);dispatch.mkdir(exist_ok=False);jobs=[]
 for arm in arms:
  params=json.loads((DATA/f'physical_TRAIN_selected_{arm}.json').read_text())
  assert params['train_end_x']==ARMS[arm] and params['train_rows']==counts[arm]['train'] and params['objective_calls']==321
  for family in NEURAL+['pinn_causal_forecast']:
   for seed in ([42,43,44] if family in NEURAL else [42]):
    src=CLOSED/'configs'/f'train2015_eval2016_{family}_s{seed}.json';base=json.loads(src.read_text());name=job_name(a.stage,arm,family,seed)
    c=dict(base,experiment_id=name,train_end_x=ARMS[arm],validation_end_x=VAL,test_end_x=VAL+1,**hashes)
    c['hydrofusion_native_manifest_path']=str(PACKAGE['manifest']);c['hydrofusion_preissue_rain_path']=str(PACKAGE['rain'])
    if family in PHYSICS_FAMILIES:c.update({k:params[k] for k in PHYS})
    cfg=dispatch/(name+'.json');write_new(cfg,c);batch=cfg.with_suffix('.batch');batch.write_text(f'{family} {cfg.name}\n');shutil.copy2(cfg,r/'configs'/cfg.name);shutil.copy2(batch,r/'configs'/batch.name)
    jobs.append(dict(name=name,arm=arm,family=family,seed=seed,neural=family in NEURAL,config=str(cfg),batch=str(batch)))
 srcs=[HERE/n for n in ['hydrofusion_multi_year_2023_training_preflight.cpp','calibrate_multi_year_2023_physical.cpp','build_multi_year_2023_feature_preflight.sh','build_multi_year_2023_physical_calibrator.sh','build_multi_year_2023_inputs.py','extract_mrms_preissue_2019_2023_extension.py','extract_mrms_preissue_2019_2023_continuation.py','audit_mrms_2019_2023_parts.py','run_multi_year_2023_full_stage.py','verify_multi_year_2023_full_prelaunch.py','verify_multi_year_2023_full_final.py','prepare_multi_year_2023_full_inputs.sh']]
 files=[p for d in ['executables','configs'] for p in (r/d).rglob('*') if p.is_file()]+[r/f'support_{arm}.csv' for arm in arms]+[p for p in DATA.glob('*.json')]+[p for p in DATA.glob('*support*.csv')]+[p for p in (r/'provenance').iterdir()]+srcs+[PACKAGE['manifest'],PACKAGE['rain'],PACKAGE['provenance'],PACKAGE['manifest'].parent/'intervals.csv']
 plan=dict(schema='MultiYearDataScaling2023-v2',stage=a.stage,authorization='PENDING USER APPROVAL of this exact job table (not yet granted)',jobs=jobs,new_neural_fits=12*len(arms),physical_evaluations=len(arms),physical_parameter_fits=len(arms),arms=counts,
  physical_calibration_status='TRAIN-only 321-call coordinate fits per arm run before plan creation with calibrate_multi_year_2023_physical',
  binary=str(r/'executables/HydroBatch'),verifier=str(r/'executables/verifier'),limits=LIMITS,pins={str(f):digest(f) for f in sorted(set(files),key=str)},no_retries=True,no_expansion=True,
  calendar={'s1':'Arm train2015_2018 evaluated on 2019 (x 35065..43824)','s2':'Arms train2015_2018 (eval 2019-2021, x 35065..61368) and train2015_2020 (eval 2021, x 52609..61368); common-window scoring on 2021 plus own-window, per-year and POT3 diagnostics','full':'Arms train2015_2018 (eval 2019-2023-10-14) and train2015_2020 (eval 2021 .. x=77014); common-window scoring on 2021 .. x=77014 plus own-window, per-year and POT3 diagnostics'}[a.stage],
  policy='Fixed 50 epochs last checkpoint; no evaluation-based selection or adaptation; configs copied from the closed 2015/2016 stage with only window/package/physical-parameter fields changed; binaries identical to the verified 2018 batch',
  scope='2019-2023 pre-issue rain is newly extracted; discharge in these years influenced earlier, different pipelines and decisions (HANDOFF), so this is a quasi-held-out evaluation, not a certified blind final test; no reserved reads (seal x>=77016, last evaluated target x=77015); archive release times are an assumed proxy; stage s1 predictions on 2019 are a subset of what the full stage will score for the same arm (fits are independent of the validation window)',
  gates=dict(practical=0.70,stretch=0.80,metrics=['nse','r_squared'],bias_abs_percent=2.0,scaling_hypothesis='stages s2 and full (two arms): per neural family, seed-ensemble NSE on the common window (2021 for s2, 2021 .. x=77014 for full) must rise by >=0.03 from train2015_2018 to train2015_2020 in >=3 of 4 neural families; otherwise recorded as NOT supported',event_diagnostic='POT3 on observed common-window hourly discharge, reported only'),
  commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
 write_new(r/'screen_plan.json',plan);check(plan);print(f"PREPARED stage {a.stage}: {plan['new_neural_fits']} neural fits + {plan['physical_evaluations']} physical evaluations")

def launch(a):
 r=a.root;p=json.loads((r/'screen_plan.json').read_text());check(p);assert (r/'independent_prelaunch.json').exists()
 st,_,_=stage_paths(p['stage']);arms=st['arms'];VAL=st['validation_end']
 write_new(r/'launch_claim.json',dict(plan_sha=digest(r/'screen_plan.json'),new_neural_fits=p['new_neural_fits'],physical_evaluations=p['physical_evaluations']));(r/'fits').mkdir();done=[]
 data={arm:read_support(r/f'support_{arm}.csv',arm,VAL,p['arms'][arm]) for arm in arms};q90={}
 for arm in arms:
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
  write_new(r/'screen_completion.json',dict(plan_sha=digest(r/'screen_plan.json'),completed=done,new_neural_fits=p['new_neural_fits'],physical_evaluations=p['physical_evaluations'],no_expansion=True))
 except BaseException as e:write_new(r/'screen_failure.json',dict(error=repr(e),completed=done,no_retry=True));raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--stage',choices=list(STAGES),help='required for prepare');p.add_argument('--launch',action='store_true');a=p.parse_args()
 if a.launch:launch(a)
 else:
  assert a.stage;prepare(a)
