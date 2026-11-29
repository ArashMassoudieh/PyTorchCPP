#!/usr/bin/env python3
"""Fabricated-only physics-feature CLI acceptance, no research data."""
import argparse,csv,hashlib,json,os,shutil,subprocess
from pathlib import Path
from check_state_reference_rejections import refresh

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('binary',type=Path);p.add_argument('verifier',type=Path);p.add_argument('prior',type=Path);p.add_argument('output',type=Path);p.add_argument('dispatch',type=Path);a=p.parse_args()
 a.output.mkdir(exist_ok=False);a.dispatch.mkdir(exist_ok=False)
 env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='');jobs=[]
 for family in ['ffn_causal_forecast','lstm_hydrofusion','ffn_physical_forecast','lstm_physical_forecast','pinn_causal_forecast']:
  old='native_'+family+'_rate_hold_v1';base=json.loads((a.prior/'configs'/(old+'.json')).read_text());m=json.loads(Path(base['hydrofusion_native_manifest_path']).read_text())
  assert base['epochs']==3 and m['end_interval_x_exclusive']<=300 and m['catchment_area_source']=='fabricated geometry only'
  for gated in ([False,True] if family in ['ffn_physical_forecast','lstm_physical_forecast'] else [False]):
   name=('reliability_' if gated else 'legacy_')+old;c=dict(base,experiment_id=name)
   if gated:c.update(hydrofusion_reference_recipe='persistence_with_physics_context_v1',hydrofusion_objective='shared_log_flow_mse_v3',optimizer='adamw',weight_decay=0.,hydrofusion_hidden_dropout=0.)
   cfg=a.dispatch/(name+'.json');cfg.write_text(json.dumps(c,indent=2)+'\n');batch=a.dispatch/(name+'.batch');batch.write_text(f'{family} {cfg.name}\n');jobs.append(dict(id=name,gated=gated,config=str(cfg),sha=sha(cfg),batch=str(batch),old_bundle=str(a.prior/old/old)))
 (a.output/'plan.json').write_text(json.dumps(dict(synthetic_only=True,research_fits=0,binary_sha=sha(a.binary),verifier_sha=sha(a.verifier),jobs=jobs),indent=2)+'\n');done=[]
 try:
  for j in jobs:
   assert sha(j['config'])==j['sha'];b=a.output/j['id']/j['id']
   with (a.output/(j['id']+'.log')).open('x') as log:subprocess.run([str(a.binary),j['batch'],str(a.output/j['id'])],check=True,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=180)
   with (a.output/(j['id']+'_reload.log')).open('x') as log:subprocess.run([str(a.verifier),str(b),str(a.output/(j['id']+'_validation.csv'))],check=True,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=180)
   if not j['gated']:assert (b/'predictions.csv').read_bytes()==(Path(j['old_bundle'])/'predictions.csv').read_bytes()
   else:
    assert list(csv.DictReader((b/'models.csv').open()))[0]['format']=='hydrofusion-forecast-v11'
    bad=a.output/('corrupt_'+j['id']);shutil.copytree(b,bad);schema=bad/'hydrofusion_reference_schema.txt';schema.write_text(schema.read_text()+'unbound=true\n');refresh(bad,schema.name)
    run=subprocess.run([str(a.verifier),str(bad),str(a.output/(j['id']+'_corrupt.csv'))],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,timeout=120);(a.output/(j['id']+'_corrupt.log')).write_text(run.stdout);assert run.returncode and 'schema mismatch' in run.stdout
   if j['gated']:
    bad=a.output/('corrupt_reference_'+j['id']);shutil.copytree(b,bad);cfg=bad/'experiment_config.json';c=json.loads(cfg.read_text());c['hydrofusion_reference_recipe']='reliability_anchor_v1';cfg.write_text(json.dumps(c,indent=2)+'\n');refresh(bad,cfg.name)
    run=subprocess.run([str(a.verifier),str(bad),str(a.output/(j['id']+'_dropout_corrupt.csv'))],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,timeout=120);(a.output/(j['id']+'_dropout_corrupt.log')).write_text(run.stdout);assert run.returncode and 'Forecast checkpoint recipe/scale mismatch' in run.stdout
   done.append(j['id'])
  (a.output/'completion.json').write_text(json.dumps(dict(status='PASS',jobs=done,legacy_byte_identical=5,new_native_reload=2,schema_rejections=2,dropout_rejections=2,research_fits=0),indent=2)+'\n')
 except BaseException as e:
  (a.output/'failure.json').write_text(json.dumps(dict(error=repr(e),completed=done,no_retry=True),indent=2)+'\n');raise
if __name__=='__main__':main()
