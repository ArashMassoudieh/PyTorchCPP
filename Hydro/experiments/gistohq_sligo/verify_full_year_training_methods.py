#!/usr/bin/env python3
"""Independent frozen one-year receipts/raw-math/ensemble review. No fitting."""
import argparse,csv,json,math,statistics,time
from pathlib import Path
from verify_one_year_inner_reliability import sha,integer,raw,metrics

def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--wait-seconds',type=int,default=0);a=p.parse_args();r=a.root;t=time.monotonic()
 while not (r/'screen_completion.json').exists():
  if (r/'screen_failure.json').exists():raise RuntimeError((r/'screen_failure.json').read_text())
  if time.monotonic()-t>a.wait_seconds:raise TimeoutError('No retries launched')
  time.sleep(10)
 plan=json.loads((r/'screen_plan.json').read_text());done=json.loads((r/'screen_completion.json').read_text());assert len(done['completed'])==len(plan['jobs'])==13 and done['new_neural_fits']==12 and done['physical_evaluations']==1
 assert done['plan_sha']==sha(r/'screen_plan.json')==json.loads((r/'launch_claim.json').read_text())['plan_sha']
 for f,h in plan['pins'].items():assert sha(f)==h
 train={};truth={}
 for z in csv.DictReader((r/'support.csv').open()):
  x=integer(z['target_x']);s=z['split'];assert s in ['train','validation'] and (0<x<=8760 if s=='train' else 8760<x<=17544);target=train if s=='train' else truth;assert x not in target;y=float(z['observed']);assert math.isfinite(y) and y>=0;target[x]=y
 assert len(train)==6112 and len(truth)==6944;v=sorted(train.values());t=.9*(len(v)-1);i=int(t);q90=v[i]+(v[i+1]-v[i])*(t-i);results=[];predictions={}
 for j in plan['jobs']:
  fit=r/'fits'/j['name'];rc=json.loads((fit/'completion.json').read_text())
  for f,h in rc['sha256'].items():assert sha(fit/f)==h
  log=(fit/'fresh_reload.log').read_text();assert 'PASS all_validation_rows=6944' in log and 'production_target_free_checks=12' in log
  rows=raw(fit/'validation_predictions.csv',j['family'],truth);exported=raw(fit/'bundles'/j['name']/'predictions.csv',j['family'],truth);assert all(math.isclose(rows[x][1],exported[x][1],rel_tol=1e-5,abs_tol=1e-5) for x in truth);m=metrics(rows,q90)
  for k,v in m.items():assert (v is None and rc['score'][k] is None) or math.isclose(v,rc['score'][k],rel_tol=1e-10,abs_tol=1e-12)
  if j['neural']:
   h=list(csv.DictReader((fit/'bundles'/j['name']/'training_history.csv').open()));assert len(h)==50 and [i for i,z in enumerate(h) if z['selected_checkpoint']=='1']==[49]
  results.append(dict(name=j['name'],family=j['family'],seed=j['seed'],score=m));predictions[j['name']]=rows
 summary=[]
 for f in sorted({j['family'] for j in plan['jobs']}):
  jobs=[j for j in plan['jobs'] if j['family']==f];assert len(jobs)==(1 if f=='pinn_causal_forecast' else 3);ensemble={x:(truth[x],statistics.mean(predictions[j['name']][x][1] for j in jobs)) for x in sorted(truth)};m=metrics(ensemble,q90);means={k:statistics.mean(z['score'][k] for z in results if z['family']==f) for k in ['nse','r_squared','mae','high_flow_rmse']};summary.append(dict(family=f,seed_mean=means,equal_seed_ensemble=m,practical=m['nse']>.7 and m['r_squared']>.7,stretch=m['nse']>.8 and m['r_squared']>.8))
 report=dict(status='INDEPENDENTLY_VERIFIED_FULL_YEAR_TRAINING',new_neural_fits=12,physical_evaluations=1,physical_parameter_fits=plan['physical_parameter_fits'],results=results,summary=summary,scope=plan['scope'],q90_training_only=q90)
 with (r/'independent_final_check.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
 lines=['# Full2015training / 2016retrospective comparison','', 'Full2015training; 2016reused retrospective evaluation. Fixed 50 epochs; no evaluation-based checkpoint selection. Equal-seed ensembles are fixed arithmetic means. Not a blind holdout or final paper result.','', '| Method | Mean NSE | Mean R² | Ensemble NSE | Ensemble R² |','|---|---:|---:|---:|---:|']
 for z in summary:lines.append(f"| {z['family']} | {z['seed_mean']['nse']:.6f} | {z['seed_mean']['r_squared']:.6f} | {z['equal_seed_ensemble']['nse']:.6f} | {z['equal_seed_ensemble']['r_squared']:.6f} |")
 (r/'RESULT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
