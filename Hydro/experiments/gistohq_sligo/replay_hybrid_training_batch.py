#!/usr/bin/env python3
"""No-fit saved hybrid TRAIN replay with independent raw-math gap review."""
import argparse,csv,json,math,statistics,subprocess,os
from pathlib import Path
from verify_one_year_inner_reliability import sha,metrics,integer
p=argparse.ArgumentParser();p.add_argument('campaign',type=Path);p.add_argument('extractor',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(exist_ok=False);parent=json.loads((a.campaign/'screen_plan.json').read_text());report=json.loads((a.campaign/'independent_final_check.json').read_text());reuse={j['name']:j for j in parent['reuse']};truth={}
with (a.campaign/'support.csv').open() as f:
 for row in csv.DictReader(f):
  if row['split']=='train':x=integer(row['target_x']);assert 0<x<=4343 and x not in truth;truth[x]=float(row['observed'])
assert len(truth)==2131;ys=sorted(truth.values());t=.9*(len(ys)-1);i=int(t);q90=ys[i]+(ys[i+1]-ys[i])*(t-i);jobs=[]
for j in report['results']:
 if j['family'] not in ['ffn_physical_forecast','lstm_physical_forecast']:continue
 fit=Path(reuse[j['name']]['fit']) if j['kind']=='reused_verified' else a.campaign/'fits'/j['name'];receipt=json.loads((fit/'completion.json').read_text());jobs.append(dict(name=j['name'],family=j['family'],seed=j['seed'],bundle=str(fit/'bundles'/j['name']),receipt=str(fit/'completion.json'),receipt_sha=sha(fit/'completion.json'),validation_score=j['score']))
assert len(jobs)==6;plan=dict(schema='SavedHybridTRAINReplay-v1',new_fits=0,jobs=jobs,extractor_sha=sha(a.extractor),source_sha=sha(__file__),parent_report_sha=sha(a.campaign/'independent_final_check.json'));(a.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');done=[]
for j in jobs:
 assert sha(j['receipt'])==j['receipt_sha'];receipt=json.loads(Path(j['receipt']).read_text());fit=Path(j['receipt']).parent
 for name,h in receipt['sha256'].items():assert sha(fit/name)==h
 output=a.output/(j['name']+'.csv')
 with (a.output/(j['name']+'.log')).open('x') as log:subprocess.run([str(a.extractor),j['bundle'],str(output)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=''))
 rows={};references={};previous=-1
 with output.open() as f:
  for z in csv.DictReader(f):
   x=integer(z['target_x']);assert previous<x<=4343 and x in truth;previous=x;y=float(z['observed']);v=float(z['predicted']);ref=float(z['reference']);assert y==truth[x] and all(math.isfinite(w) and w>=0 for w in [y,v,ref]);rows[x]=(y,v);references[x]=(y,ref)
 assert set(rows)==set(truth);m=metrics(rows,q90);rm=metrics(references,q90);done.append(dict(name=j['name'],family=j['family'],seed=j['seed'],train=m,reference_train=rm,validation=j['validation_score'],raw_sha=sha(output)))
(a.output/'completion.json').write_text(json.dumps(dict(status='SAVED_HYBRID_TRAIN_REPLAY_COMPLETE',new_fits=0,rows_each=2131,results=done),indent=2)+'\n');print(json.dumps(done,indent=2))
