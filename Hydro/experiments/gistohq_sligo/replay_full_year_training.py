#!/usr/bin/env python3
"""Bounded saved-checkpoint TRAIN replay; no optimizer, retries or configuration selection."""
import argparse,csv,json,math,os,subprocess,time
from pathlib import Path
from verify_one_year_inner_reliability import sha,integer,metrics
p=argparse.ArgumentParser();p.add_argument('campaign',type=Path);p.add_argument('extractor',type=Path);p.add_argument('output',type=Path);p.add_argument('--wait-seconds',type=int,default=0);a=p.parse_args();a.output.mkdir(exist_ok=False);plan=json.loads((a.campaign/'screen_plan.json').read_text());assert len(plan['jobs'])==13;truth={}
for z in csv.DictReader((a.campaign/'support.csv').open()):
 if z['split']=='train':
  x=integer(z['target_x']);assert 0<x<=8760 and x not in truth;truth[x]=float(z['observed'])
assert len(truth)==6112;v=sorted(truth.values());t=.9*(len(v)-1);i=int(t);q90=v[i]+(v[i+1]-v[i])*(t-i);extractor_sha=sha(a.extractor);started=time.monotonic();done=[];env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
(a.output/'plan.json').write_text(json.dumps(dict(schema='FullYearSavedTRAINReplay-v1',extractor_sha=extractor_sha,source_sha=sha(__file__),campaign_plan_sha=sha(a.campaign/'screen_plan.json'),rows_each=6112,max_jobs=13,new_fits=0,no_retries=True),indent=2)+'\n')
try:
 for j in plan['jobs']:
  fit=a.campaign/'fits'/j['name'];receipt=fit/'completion.json'
  while not receipt.exists():
   if (a.campaign/'screen_failure.json').exists():raise RuntimeError('Campaignfailed; no retry')
   if time.monotonic()-started>a.wait_seconds:raise TimeoutError('No fit cancelled/retried')
   time.sleep(10)
  assert sha(a.extractor)==extractor_sha;rc=json.loads(receipt.read_text())
  for file,h in rc['sha256'].items():assert sha(fit/file)==h
  output=a.output/(j['name']+'.csv')
  with (a.output/(j['name']+'.log')).open('x') as log:subprocess.run([str(a.extractor),str(fit/'bundles'/j['name']),str(output)],stdout=log,stderr=subprocess.STDOUT,check=True,env=env,timeout=900)
  rows={};references={};previous=-1
  for z in csv.DictReader(output.open()):
   x=integer(z['target_x']);assert previous<x<=8760 and x in truth;previous=x;y=float(z['observed']);v=float(z['predicted']);r=float(z['reference']);assert y==truth[x] and all(math.isfinite(w) and w>=0 for w in [v,r]);rows[x]=(y,v);references[x]=(y,r)
  assert set(rows)==set(truth);done.append(dict(name=j['name'],family=j['family'],seed=j['seed'],train=metrics(rows,q90),reference_train=metrics(references,q90),evaluation_2016=rc['score'],output_sha=sha(output)));(a.output/'progress.json').write_text(json.dumps(dict(completed=done,new_fits=0),indent=2)+'\n');print('VERIFIED TRAIN',j['name'],done[-1]['train'],flush=True)
 (a.output/'completion.json').write_text(json.dumps(dict(status='FULL_YEAR_SAVED_TRAIN_REPLAY_COMPLETE',new_fits=0,rows_each=6112,results=done,scope='Descriptive savedTRAIN versus reused2016evaluation; no evaluation-fitted change'),indent=2)+'\n')
except BaseException as e:(a.output/'failure.json').write_text(json.dumps(dict(error=repr(e),completed=done,no_retry=True),indent=2)+'\n');raise
