#!/usr/bin/env python3
"""Three fabricated calibrated-physics dispatch/reload checks; zero research fits."""
import argparse,csv,json,os,subprocess
from pathlib import Path
from run_hydrofusion_six_fit_screen import digest,write_new
p=argparse.ArgumentParser();p.add_argument('campaign',type=Path);p.add_argument('prior',type=Path);p.add_argument('root',type=Path);p.add_argument('dispatch',type=Path);a=p.parse_args();a.root.mkdir(exist_ok=False);a.dispatch.mkdir(exist_ok=False);plan=json.loads((a.campaign/'screen_plan.json').read_text());jobs=[]
for family in sorted({j['family'] for j in plan['jobs'] if j['family'] in ['ffn_physical_forecast','lstm_physical_forecast','pinn_causal_forecast']}):
 real=next(j for j in plan['jobs'] if j['family']==family);c=json.loads(Path(real['config']).read_text());tiny=json.loads((a.prior/'configs'/('native_'+family+'_rate_hold_v1.json')).read_text());manifest=json.loads(Path(tiny['hydrofusion_native_manifest_path']).read_text());assert manifest['end_interval_x_exclusive']<=300 and manifest['catchment_area_source']=='fabricated geometry only'
 for k in ['train_end_x','validation_end_x','test_end_x','hydrofusion_native_manifest_path','hydrofusion_native_manifest_sha256','hydrofusion_preissue_rain_path','hydrofusion_preissue_rain_sha256','hydrofusion_preissue_rain_provenance_sha256']:c[k]=tiny[k]
 name='fixed_policy_'+family;c.update(epochs=3,experiment_id=name,hydrofusion_checkpoint_selection='best_validation_v1' if family=='pinn_causal_forecast' else 'fixed_last_epoch_v1');cfg=a.dispatch/(name+'.json');write_new(cfg,c);batch=cfg.with_suffix('.batch');batch.write_text(f'{family} {cfg.name}\n');jobs.append(dict(name=name,family=family,config=str(cfg),batch=str(batch),config_sha=digest(cfg)))
write_new(a.root/'plan.json',dict(binary_sha=digest(plan['binary']),verifier_sha=digest(plan['verifier']),jobs=jobs,research_fits=0));done=[];env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
try:
 for j in jobs:
  assert digest(j['config'])==j['config_sha'];bundle=a.root/j['name']/j['name']
  with (a.root/(j['name']+'.log')).open('x') as f:subprocess.run([plan['binary'],j['batch'],str(a.root/j['name'])],check=True,stdout=f,stderr=subprocess.STDOUT,env=env,timeout=180)
  with (a.root/(j['name']+'_reload.log')).open('x') as f:subprocess.run([plan['verifier'],str(bundle),str(a.root/(j['name']+'_predictions.csv'))],check=True,stdout=f,stderr=subprocess.STDOUT,env=env,timeout=180)
  if j['family']!='pinn_causal_forecast':
   h=list(csv.DictReader((bundle/'training_history.csv').open()));assert len(h)==3 and [i for i,z in enumerate(h) if z['selected_checkpoint']=='1']==[2]
  done.append(j['name'])
 write_new(a.root/'completion.json',dict(status='PASS',jobs=done,research_fits=0,fixed_last_policy=True))
except BaseException as e:write_new(a.root/'failure.json',dict(error=repr(e),completed=done,no_retry=True));raise
