#!/usr/bin/env python3
"""Independent raw validation scoring and immutable receipt audit; never fits models."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
r=Path(sys.argv[1]).resolve(strict=True)
p=json.loads((r/'screen_plan.json').read_text());claim=json.loads((r/'launch_claim.json').read_text());done=json.loads((r/'screen_completion.json').read_text())
assert claim['plan_sha256']==done['plan_sha256']==sha(r/'screen_plan.json')
assert not (r/'screen_failure.json').exists() and len(done['completed'])==len(p['jobs'])==6
for f,h in p['pins'].items():assert sha(f)==h,f
with (r/'support.csv').open() as f:support=list(csv.DictReader(f))
train=[float(v['observed']) for v in support if v['split']=='train'];valid={int(v['target_x']):float(v['observed']) for v in support if v['split']=='validation'}
assert len(train)==14369 and len(valid)==8476 and all(v['split'] in ['train','validation'] for v in support)
train.sort();position=(len(train)-1)*.9;lo=int(position);q90=train[lo]+(train[min(lo+1,len(train)-1)]-train[lo])*(position-lo)
summary=json.loads((r/'results_summary.json').read_text());scores={}
for j in p['jobs']:
 fit=r/'fits'/j['name'];rec=json.loads((fit/'completion.json').read_text())
 assert rec['exit_code']==0
 for f,h in rec['sha256'].items():assert sha(fit/f)==h,f
 raw=list(csv.DictReader((fit/'validation_predictions.csv').open()));values={}
 for row in raw:
  token=float(row['x']);assert math.isfinite(token) and token.is_integer() and 17543<token<=26303 and row['split']=='validation'
  x=int(token);assert x not in values and float(row['observed'])==valid[x]
  pred=float(row['predicted']);assert math.isfinite(pred) and pred>=0
  values[x]=pred
 assert set(values)==set(valid)
 o=[valid[x] for x in sorted(valid)];v=[values[x] for x in sorted(valid)];mu=statistics.fmean(o)
 sse=math.fsum((a-b)**2 for a,b in zip(o,v));sst=math.fsum((a-mu)**2 for a in o)
 high=[(a-b)**2 for a,b in zip(o,v) if a>=q90]
 m=dict(nse=1-sse/sst,r_squared=statistics.correlation(o,v)**2,mae=statistics.fmean(abs(a-b) for a,b in zip(o,v)),pbias_percent=100*math.fsum(b-a for a,b in zip(o,v))/math.fsum(o),high_flow_rmse=math.sqrt(math.fsum(high)/len(high)))
 for k,value in m.items():assert math.isclose(value,summary['validation'][j['name']][k],rel_tol=1e-10,abs_tol=1e-10),(j['name'],k)
 bundle=fit/'bundles'/j['name'];qref=[l for l in (bundle/'hydrofusion_metadata.txt').read_text().splitlines() if l.startswith('q_ref=')]
 assert len(qref)==1 and float(qref[0].split('=')[1])==statistics.median(x for x in train if x>0)
 assert 'all_validation_rows=8476' in (fit/'fresh_reload.log').read_text()
 exported=list(csv.DictReader((bundle/'predictions.csv').open()));assert len(exported)==8476 and all(row['split']=='validation' for row in exported)
 scores[j['name']]=m
record=dict(status='COMPLETE_INDEPENDENTLY_VERIFIED_NOT_ADVANCED',plan_sha256=sha(r/'screen_plan.json'),scores=scores,neural_fits=6,test_scores=0,goal_met=False,selected_variants=[],unused_confirmation_fits=8,
 limitation='One-seed reused-validation architecture screen; hypotheses failed, not a blind generalization result or proof no better hybrid exists.')
assert all(d['selected_recipe'] is None for d in summary['decisions'].values())
for family in ['ffn_physical_forecast','lstm_physical_forecast']:
 assert all(scores[family+'_'+variant+'_s42']['nse']<scores[family+'_zero25_s42']['nse'] for variant in ['absolute25','anchored25'])
assert not any(m['nse']>=.8 and m['r_squared']>=.8 for m in scores.values())
with (r/'independent_final_check.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
print(json.dumps(record,indent=2))
