#!/usr/bin/env python3
"""Independent receipt, raw metric and conditional-budget verification; zero fits."""
import argparse,csv,json,math,statistics,time
from pathlib import Path
from verify_one_year_inner_reliability import sha,raw,metrics,integer
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--wait-seconds',type=int,default=0);a=p.parse_args();r=a.root;start=time.monotonic()
while not (r/'screen_completion.json').exists():
 if (r/'screen_failure.json').exists():raise RuntimeError((r/'screen_failure.json').read_text())
 if time.monotonic()-start>=a.wait_seconds:raise TimeoutError('Wait ended; no fit retried/interrupted')
 time.sleep(10)
plan=json.loads((r/'screen_plan.json').read_text());done=json.loads((r/'screen_completion.json').read_text());assert done['plan_sha']==sha(r/'screen_plan.json')==json.loads((r/'launch_claim.json').read_text())['plan_sha']
for name,h in plan['pins'].items():assert sha(name)==h
truth={};train=[]
with (r/'support.csv').open() as f:
 for z in csv.DictReader(f):
  x=integer(z['target_x']);y=float(z['observed']);assert math.isfinite(y) and y>=0
  if z['split']=='train':assert 0<x<=4343;train.append(y)
  else:assert z['split']=='validation' and 4343<x<=6551 and x not in truth;truth[x]=y
assert len(train)==2131 and len(truth)==2023;train.sort();t=.9*(len(train)-1);i=int(t);q90=train[i]+(train[i+1]-train[i])*(t-i);results=[]
for j in done['completed']:
 fit=r/'fits'/j['name'];receipt=json.loads((fit/'completion.json').read_text())
 for name,h in receipt['sha256'].items():assert sha(fit/name)==h
 log=(fit/'fresh_reload.log').read_text();assert 'PASS all_validation_rows=2023' in log and 'production_target_free_checks=12' in log
 rows=raw(fit/'validation_predictions.csv',j['family'],truth);exported=raw(fit/'bundles'/j['name']/'predictions.csv',j['family'],truth);assert all(math.isclose(rows[x][1],exported[x][1],rel_tol=1e-5,abs_tol=1e-5) for x in truth);m=metrics(rows,q90)
 for k,v in m.items():assert math.isclose(v,j['score'][k],rel_tol=1e-10,abs_tol=1e-12)
 results.append(dict(name=j['name'],family=j['family'],seed=j['seed'],score=m))
decisions=[];g=plan['gates']
for family in ['ffn_physical_forecast','lstm_physical_forecast']:
 control=next(j for j in plan['controls'] if j['family']==family);old=Path(control['fit']);assert sha(old/'completion.json')==control['receipt_sha'];b=metrics(raw(old/'validation_predictions.csv',family,truth),q90);c=next(j['score'] for j in results if j['family']==family and j['seed']==42);checks=dict(nse=c['nse']>=b['nse']+g['nse_gain'],r_squared=c['r_squared']>=b['r_squared']+g['r_squared_gain'],mae=c['mae']<=b['mae']*g['mae_max_ratio'],high_flow=c['high_flow_rmse']<=b['high_flow_rmse']*g['high_flow_max_ratio'],bias=abs(c['pbias_percent'])<=abs(b['pbias_percent'])+g['absolute_pbias_increase_points']);expected=next(j for j in done['decisions'] if j['family']==family);assert checks==expected['checks'] and all(checks.values())==expected['qualified'];seeds=sorted(j['seed'] for j in results if j['family']==family);assert seeds==([42,43,44] if all(checks.values()) else [42]);decisions.append(dict(family=family,baseline=b,candidate=c,checks=checks,qualified=all(checks.values()),seeds=seeds))
assert len(results)==done['charged_fits'] and 6-len(results)==done['unused_conditional_fits'];report=dict(status='INDEPENDENTLY_VERIFIED_CONTEXT_ABLATION',charged_fits=len(results),unused_conditional_fits=6-len(results),results=results,decisions=decisions,outer_validation_rows=0,test_rows=0,no_retry=True,scope='Reused original2015TRAIN innerfold, not final1yr/10yr/paper skill',reviewer_source_sha=sha(__file__))
with (r/'independent_final_check.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
lines=['# Reference-only hybrid ablation — independently verified','', '| Hybrid | Seed | NSE | Pearson R² |','|---|---:|---:|---:|']
for j in results:lines.append(f"| {j['family']} | {j['seed']} | {j['score']['nse']:.6f} | {j['score']['r_squared']:.6f} |")
lines+=['',f"Charged fits: {len(results)}; unused conditional fits: {6-len(results)}. No outer validation/test scoring; not final1yr/10yr evidence. Gate outcomes: "+', '.join(d['family']+' '+('PASS' if d['qualified'] else 'FAIL') for d in decisions)+'.'];(r/'RESULT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(report,indent=2),flush=True)
