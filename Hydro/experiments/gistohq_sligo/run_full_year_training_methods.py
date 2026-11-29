#!/usr/bin/env python3
"""Full2015training/2016retrospective comparison: 12 neural fits + 1 physical evaluation."""
import argparse,csv,json,math,os,shutil,statistics,subprocess
from pathlib import Path
from run_hydrofusion_six_fit_screen import bounded_fit,digest,write_new,directory_bytes
from run_hydrofusion_preissue_screen import LIMITS
from evaluate_causal_forecast_methods import metrics
from verify_one_year_inner_reliability import integer
HERE=Path(__file__).resolve().parent
BASE=Path('/home/arash/Dropbox/HydroPINN paper')
NEURAL=['ffn_causal_forecast','lstm_hydrofusion','ffn_physical_forecast','lstm_physical_forecast']
ENV=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='',MALLOC_ARENA_MAX='2')
def support(r):
 out={'train':{},'validation':{}}
 for z in csv.DictReader((r/'support.csv').open()):
  s=z['split'];x=integer(z['target_x']);assert s in out and (0<x<=8760 if s=='train' else 8760<x<=17544) and x not in out[s];y=float(z['observed']);assert math.isfinite(y) and y>=0;out[s][x]=y
 assert {k:len(v) for k,v in out.items()}=={'train':6112,'validation':6944};return out

def check(p):
 assert len(p['jobs'])==13 and p['new_neural_fits']==12 and p['limits']==LIMITS
 assert {(j['family'],j['seed']) for j in p['jobs'] if j['neural']}=={(f,s) for f in NEURAL for s in [42,43,44]}
 for f,h in p['pins'].items():assert digest(f)==h,f
 for j in p['jobs']:
  c=json.loads(Path(j['config']).read_text());assert c['epochs']==50 and c['train_end_x']==8760 and c['validation_end_x']==17544 and c['hydrofusion_checkpoint_selection']==('fixed_last_epoch_v1' if j['neural'] else 'best_validation_v1') and c['hydrofusion_hidden_dropout']==0. and c['hydrofusion_development_only'] and not c['shuffle_training']

def prepare(a):
 r=a.root;r.mkdir(exist_ok=False)
 for d in ['executables','configs','provenance']:(r/d).mkdir()
 old=BASE/'results/hydrofusion_all_five_reliability_batch_20261128';feat=BASE/'results/hydrofusion_physics_feature_hybrid_six_fit_20261129';parent=json.loads((old/'screen_plan.json').read_text());fp=json.loads((feat/'screen_plan.json').read_text());assert (feat/'independent_final_check.json').exists()
 for name in ['HydroBatch','verifier']:shutil.copy2(feat/'executables'/name,r/'executables'/name)
 data=BASE/'data/hydrofusion_train2015_evaluate2016_20261129';shutil.copy2(data/'support.csv',r/'support.csv');support(r)
 template=json.loads((data/'feature_preflight_config.json').read_text());m=Path(template['hydrofusion_native_manifest_path']);weather=Path(template['hydrofusion_preissue_rain_path']);manifest=json.loads(m.read_text());assert manifest['end_interval_x_exclusive']==17544 and digest(m)==template['hydrofusion_native_manifest_sha256'] and digest(weather)==template['hydrofusion_preissue_rain_sha256']
 selected=BASE/'audits/full_year_training_recovery_20261129/physical_TRAIN_selected.json';params=json.loads(selected.read_text());dispatch=HERE.parents[2]/'build-hf-state-reference-20261128'/('full_year_train_'+digest(r/'support.csv')[:10]);dispatch.mkdir(exist_ok=False);jobs=[]
 for family in NEURAL+['pinn_causal_forecast']:
  if family=='ffn_physical_forecast':base=json.loads(Path(fp['jobs'][0]['config']).read_text())
  elif family=='lstm_physical_forecast':base=json.loads(Path(next(z for z in parent['neural_jobs'] if z['family']==family)['config']).read_text())
  elif family in NEURAL:base=json.loads(Path(next(z for z in parent['neural_jobs'] if z['family']==family)['config']).read_text())
  else:base=json.loads(Path(parent['physical']['config']).read_text());base.update({k:params[k] for k in ['storage_coeff','lambda_decay','runoff_coeff','forcing_gain']})
  if family in ['ffn_physical_forecast','lstm_physical_forecast']:base.update({k:params[k] for k in ['storage_coeff','lambda_decay','runoff_coeff','forcing_gain']})
  for seed in ([42,43,44] if family in NEURAL else [42]):
   name='train2015_eval2016_'+family+'_s'+str(seed);c=dict(base,experiment_id=name,epochs=50,random_seed=seed,train_end_x=8760,validation_end_x=17544,test_end_x=26304,hydrofusion_checkpoint_selection='fixed_last_epoch_v1' if family in NEURAL else 'best_validation_v1',hydrofusion_hidden_dropout=0.)
   for k in ['hydrofusion_native_manifest_path','hydrofusion_native_manifest_sha256','hydrofusion_preissue_rain_path','hydrofusion_preissue_rain_sha256','hydrofusion_preissue_rain_provenance_sha256']:c[k]=template[k]
   cfg=dispatch/(name+'.json');write_new(cfg,c);batch=cfg.with_suffix('.batch');batch.write_text(f'{family} {cfg.name}\n');shutil.copy2(cfg,r/'configs'/cfg.name);shutil.copy2(batch,r/'configs'/batch.name);jobs.append(dict(name=name,family=family,seed=seed,neural=family in NEURAL,config=str(cfg),batch=str(batch)))
 files=[p for d in ['executables','configs'] for p in (r/d).rglob('*') if p.is_file()]+[r/'support.csv',m,m.parent/manifest['interval_csv'],weather,selected,Path(__file__),HERE/'verify_full_year_training_methods.py',HERE/'run_hydrofusion_six_fit_screen.py']+[Path(j[k]) for j in jobs for k in ['config','batch']]
 plan=dict(schema='FullYearTraining2015Evaluation2016-v1',authorization='Human continue towardgoalwithatleastfull1yrtraining',jobs=jobs,new_neural_fits=12,physical_evaluations=1,physical_parameter_fits=1,physical_calibration_status="CLOSED_BEFORE_LAUNCH_INDEPENDENTLY_REPLAYED",binary=str(r/'executables/HydroBatch'),verifier=str(r/'executables/verifier'),limits=LIMITS,pins={str(f):digest(f) for f in files},no_retries=True,no_expansion=True,calendar='Full2015TRAIN/full2016retrospectiveevaluation',policy='Fixed50lastcheckpoint, no2016 checkpoint selection or configuration adaptation',scope='Reused2016evaluation, NOT blind or final paper evidence; no decade/sealed reads',references={'ffn':'originQ','lstm':'originQ','ffn_hybrid':'physics-feature originQ with anchored inputs','lstm_hybrid':'reliability-gated physical reference','physical':'full2015TRAINcalibrated free-running reservoirs, noQassimilation'},commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip());write_new(r/'screen_plan.json',plan);check(plan);print('PREPARED12neuralfits+1fixedphysicalevaluation')

def launch(a):
 r=a.root;p=json.loads((r/'screen_plan.json').read_text());check(p);assert (r/'independent_prelaunch.json').exists();write_new(r/'launch_claim.json',dict(plan_sha=digest(r/'screen_plan.json'),new_neural_fits=12,physical_evaluations=1));(r/'fits').mkdir();data=support(r);v=sorted(data['train'].values());t=.9*(len(v)-1);i=int(t);q90=v[i]+(v[i+1]-v[i])*(t-i);done=[]
 try:
  for j in p['jobs']:
   check(p);fit=r/'fits'/j['name'];fit.mkdir();write_new(fit/'launch_claim.json',dict(config_sha=digest(j['config']),neural_fit=j['neural']));print('START',j['name'],flush=True);receipt=bounded_fit([p['binary'],j['batch'],str(fit/'bundles')],fit,ENV,LIMITS);bundle=fit/'bundles'/j['name']
   if j['neural']:
    history=list(csv.DictReader((bundle/'training_history.csv').open()));assert len(history)==50 and [k for k,z in enumerate(history) if z['selected_checkpoint']=='1']==[49]
   with (fit/'fresh_reload.log').open('x') as f:subprocess.run([p['verifier'],str(bundle),str(fit/'validation_predictions.csv')],stdout=f,stderr=subprocess.STDOUT,env=ENV,check=True,timeout=1800)
   seen=set();y=[];pred=[]
   for z in csv.DictReader((fit/'validation_predictions.csv').open()):
    x=integer(z['x']);assert x in data['validation'] and x not in seen and z['split']=='validation' and z['approach']==j['family'];seen.add(x);v=float(z['observed']);o=float(z['predicted']);assert v==data['validation'][x] and math.isfinite(o) and o>=0;y.append(v);pred.append(o)
   assert seen==set(data['validation']);m=metrics(y,pred,q90);m['r_squared']=statistics.correlation(y,pred)**2 if statistics.pstdev(pred)>0 else None;assert directory_bytes(fit)<LIMITS['artifact_bytes_per_fit'];receipt.update(score=m,sha256={str(f.relative_to(fit)):digest(f) for f in fit.rglob('*') if f.is_file()});write_new(fit/'completion.json',receipt);done.append(dict(name=j['name'],family=j['family'],seed=j['seed'],score=m));print('VERIFIED',json.dumps(done[-1]),flush=True)
  write_new(r/'screen_completion.json',dict(plan_sha=digest(r/'screen_plan.json'),completed=done,new_neural_fits=12,physical_evaluations=1,no_expansion=True))
 except BaseException as e:write_new(r/'screen_failure.json',dict(error=repr(e),completed=done,no_retry=True));raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--launch',action='store_true');a=p.parse_args();launch(a) if a.launch else prepare(a)
