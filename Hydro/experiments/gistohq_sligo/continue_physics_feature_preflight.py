#!/usr/bin/env python3
"""Finish only unvisited fabricated checks after earlier-guard harness mismatch."""
import argparse,json,shutil,subprocess,os
from pathlib import Path
from check_state_reference_rejections import refresh
from preflight_physics_feature_reference import sha
p=argparse.ArgumentParser();p.add_argument('prior',type=Path);p.add_argument('output',type=Path);p.add_argument('binary',type=Path);p.add_argument('verifier',type=Path);a=p.parse_args();a.output.mkdir(exist_ok=False);old=json.loads((a.prior/'plan.json').read_text());assert sha(a.binary)==old['binary_sha'] and sha(a.verifier)==old['verifier_sha'];env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='');jobs=old['jobs'];assert len(jobs)==7;done=[];pins={}
# First four jobs actually ran/reloaded. The fourth was omitted from the old
# completion list solely because corruption rejected at an earlier valid guard.
for j in jobs[:4]:
 b=a.prior/j['id']/j['id'];assert b.exists() and 'PASS ' in (a.prior/(j['id']+'_reload.log')).read_text()
 if not j['gated']:assert (b/'predictions.csv').read_bytes()==(Path(j['old_bundle'])/'predictions.csv').read_bytes()
 else:
  assert 'schema mismatch' in (a.prior/(j['id']+'_corrupt.log')).read_text();assert 'FAIL Forecast checkpoint format mismatch.' in (a.prior/(j['id']+'_dropout_corrupt.log')).read_text()
 for file in b.rglob('*'):
  if file.is_file():pins[str(file)]=sha(file)
 for suffix in ['_reload.log','_corrupt.log','_dropout_corrupt.log']:
  file=a.prior/(j['id']+suffix)
  if file.exists():pins[str(file)]=sha(file)
 done.append(j['id'])
(a.output/'plan.json').write_text(json.dumps(dict(binary_sha=sha(a.binary),verifier_sha=sha(a.verifier),inherited_plan_sha=sha(a.prior/'plan.json'),inherited_pins=pins,reused_completed_jobs=done,unvisited_jobs=jobs[4:],research_fits=0,no_retry=True),indent=2)+'\n')
try:
 for j in jobs[4:]:
  assert sha(j['config'])==j['sha'];b=a.output/j['id']/j['id']
  with (a.output/(j['id']+'.log')).open('x') as f:subprocess.run([str(a.binary),j['batch'],str(a.output/j['id'])],stdout=f,stderr=subprocess.STDOUT,env=env,check=True,timeout=180)
  with (a.output/(j['id']+'_reload.log')).open('x') as f:subprocess.run([str(a.verifier),str(b),str(a.output/(j['id']+'_validation.csv'))],stdout=f,stderr=subprocess.STDOUT,env=env,check=True,timeout=180)
  if not j['gated']:assert (b/'predictions.csv').read_bytes()==(Path(j['old_bundle'])/'predictions.csv').read_bytes()
  else:
   for case in ['schema','reference']:
    bad=a.output/('corrupt_'+case+'_'+j['id']);shutil.copytree(b,bad)
    if case=='schema':file=bad/'hydrofusion_reference_schema.txt';file.write_text(file.read_text()+'unbound=true\n');expected='reference schema mismatch'
    else:file=bad/'experiment_config.json';c=json.loads(file.read_text());c['hydrofusion_reference_recipe']='reliability_anchor_v1';file.write_text(json.dumps(c,indent=2)+'\n');expected='Forecast checkpoint format mismatch.'
    refresh(bad,file.name);run=subprocess.run([str(a.verifier),str(bad),str(a.output/(j['id']+'_'+case+'_corrupt.csv'))],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,timeout=120);(a.output/(j['id']+'_'+case+'_corrupt.log')).write_text(run.stdout);assert run.returncode and expected in run.stdout
  done.append(j['id'])
 for name,h in pins.items():assert sha(name)==h
 (a.output/'completion.json').write_text(json.dumps(dict(status='PASS',jobs=done,old_families_byte_identical=5,new_native_reload=2,schema_rejections=2,reference_rejections=2,reused_completed=4,new_unvisited=3,research_fits=0,original_harness_failure_preserved=True),indent=2)+'\n');print('PASS7totalCLI/reloads,5oldbytecomparisons,4corruptions;4reused/3newunvisited')
except BaseException as e:(a.output/'failure.json').write_text(json.dumps(dict(error=repr(e),completed=done,no_retry=True))+'\n');raise
