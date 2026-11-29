#!/usr/bin/env python3
"""Independent paired-three-seed physics-feature review; no fitting or adaptive search."""
import argparse,csv,json,math,statistics,time
from pathlib import Path
from verify_one_year_inner_reliability import sha,raw,metrics,integer
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--wait-seconds',type=int,default=0);a=p.parse_args();r=a.root;start=time.monotonic()
while not (r/'screen_completion.json').exists():
 if (r/'screen_failure.json').exists():raise RuntimeError((r/'screen_failure.json').read_text())
 if time.monotonic()-start>=a.wait_seconds:raise TimeoutError('Wait expired; no training interrupted/retried')
 time.sleep(10)
plan=json.loads((r/'screen_plan.json').read_text());done=json.loads((r/'screen_completion.json').read_text());assert done['charged_fits']==len(done['completed'])==6 and done['unused_conditional_fits']==0;assert done['plan_sha']==sha(r/'screen_plan.json')==json.loads((r/'launch_claim.json').read_text())['plan_sha']
for name,h in plan['pins'].items():assert sha(name)==h
truth={};train=[]
with (r/'support.csv').open() as f:
 for z in csv.DictReader(f):
  x=integer(z['target_x']);y=float(z['observed']);assert math.isfinite(y) and y>=0
  if z['split']=='train':assert 0<x<=4343;train.append(y)
  else:assert z['split']=='validation' and 4343<x<=6551 and x not in truth;truth[x]=y
assert len(train)==2131 and len(truth)==2023;train.sort();t=.9*(len(train)-1);i=int(t);q90=train[i]+(train[i+1]-train[i])*(t-i);results=[];base=[]
def review(fit,name,family):
 receipt=json.loads((fit/'completion.json').read_text())
 for file,h in receipt['sha256'].items():assert sha(fit/file)==h
 log=(fit/'fresh_reload.log').read_text();assert 'PASS all_validation_rows=2023' in log and 'production_target_free_checks=12' in log
 rows=raw(fit/'validation_predictions.csv',family,truth);exported=raw(fit/'bundles'/name/'predictions.csv',family,truth);assert all(math.isclose(rows[x][1],exported[x][1],rel_tol=1e-5,abs_tol=1e-5) for x in truth);m=metrics(rows,q90)
 for k,v in m.items():assert math.isclose(v,receipt['score'][k],rel_tol=1e-10,abs_tol=1e-12)
 return m
for j in done['completed']:
 m=review(r/'fits'/j['name'],j['name'],j['family']);results.append(dict(name=j['name'],family=j['family'],seed=j['seed'],score=m))
for j in plan['controls']:
 fit=Path(j['fit']);assert sha(fit/'completion.json')==j['receipt_sha'];m=review(fit,j['name'],j['family']);base.append(dict(name=j['name'],family=j['family'],seed=j['seed'],score=m))
decisions=[];g=plan['gates'];avg=lambda rows,key:statistics.mean(z['score'][key] for z in rows)
for family in ['ffn_physical_forecast','lstm_physical_forecast']:
 b=[z for z in base if z['family']==family];c=[z for z in results if z['family']==family];assert sorted(z['seed'] for z in b)==sorted(z['seed'] for z in c)==[42,43,44];positive=sum(next(z['score']['nse'] for z in c if z['seed']==x['seed'])>x['score']['nse'] for x in b);checks=dict(nse=avg(c,'nse')>=avg(b,'nse')+g['nse_gain'],r_squared=avg(c,'r_squared')>=avg(b,'r_squared')+g['r_squared_gain'],mae=avg(c,'mae')<=avg(b,'mae')*g['mae_max_ratio'],high_flow=avg(c,'high_flow_rmse')<=avg(b,'high_flow_rmse')*g['high_flow_max_ratio'],bias=statistics.mean(abs(z['score']['pbias_percent']) for z in c)<=statistics.mean(abs(z['score']['pbias_percent']) for z in b)+g['absolute_pbias_increase_points'],positive_seeds=positive>=g['minimum_positive_seeds'],minimum_seed_nse=min(z['score']['nse'] for z in c)>=min(z['score']['nse'] for z in b)-g['minimum_seed_nse_max_drop']);reported=next(z for z in done['decisions'] if z['family']==family);assert checks==reported['checks'] and all(checks.values())==reported['qualified'];decisions.append(dict(family=family,checks=checks,qualified=all(checks.values()),positive_seeds=positive,baseline_mean={k:avg(b,k) for k in ['nse','r_squared','mae','high_flow_rmse']},candidate_mean={k:avg(c,k) for k in ['nse','r_squared','mae','high_flow_rmse']}))
report=dict(status='INDEPENDENTLY_VERIFIED_THREE_SEED_PHYSICS_FEATURE_CONTRAST',charged_fits=6,results=results,baselines=base,decisions=decisions,outer_validation_rows=0,test_rows=0,scope='Original2015TRAIN chronological innerfold only, not final1yr/10yr/paper skill',reviewer_source_sha=sha(__file__))
with (r/'independent_final_check.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
lines=['# Hybrid physics-feature contrast — independently verified','', '| Hybrid | Baseline mean NSE | Physics-feature mean NSE | Baseline mean R² | Physics-feature mean R² | Gate |','|---|---:|---:|---:|---:|---|']
for d in decisions:lines.append(f"| {d['family']} | {d['baseline_mean']['nse']:.6f} | {d['candidate_mean']['nse']:.6f} | {d['baseline_mean']['r_squared']:.6f} | {d['candidate_mean']['r_squared']:.6f} | {'PASS' if d['qualified'] else 'FAIL'} |")
lines+=['','Six new fits, six archived matched controls. No retries, expansion, outer validation/test evaluation or paper promotion.'];(r/'RESULT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(report,indent=2),flush=True)
