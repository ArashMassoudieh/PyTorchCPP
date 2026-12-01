#!/usr/bin/env python3
"""Independent receipts/raw-math/ensemble review for the multi-year data-scaling stage. No fitting."""
import argparse,csv,json,math,statistics,time
from pathlib import Path
from verify_one_year_inner_reliability import sha,integer,raw,metrics
ARMS={'train2015':dict(train_end=8760,train_rows=6112,validation_rows=14079),'train2015_2016':dict(train_end=17544,train_rows=13073,validation_rows=7111)}
VALIDATION_END=26303

def load_support(path,arm):
 a=ARMS[arm];train={};truth={}
 for z in csv.DictReader(Path(path).open()):
  x=integer(z['target_x']);s=z['split'];assert s in ['train','validation'] and (0<x<=a['train_end'] if s=='train' else a['train_end']<x<=VALIDATION_END)
  t=train if s=='train' else truth;assert x not in t;y=float(z['observed']);assert math.isfinite(y) and y>=0;t[x]=y
 assert len(train)==a['train_rows'] and len(truth)==a['validation_rows'];v=sorted(train.values());t=.9*(len(v)-1);i=int(t);return train,truth,v[i]+(v[i+1]-v[i])*(t-i)

def restrict(rows,keys):return {x:rows[x] for x in sorted(keys)}

def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--wait-seconds',type=int,default=0);a=p.parse_args();r=a.root;t=time.monotonic()
 while not (r/'screen_completion.json').exists():
  if (r/'screen_failure.json').exists():raise RuntimeError((r/'screen_failure.json').read_text())
  if time.monotonic()-t>a.wait_seconds:raise TimeoutError('No retries launched')
  time.sleep(10)
 plan=json.loads((r/'screen_plan.json').read_text());done=json.loads((r/'screen_completion.json').read_text())
 assert len(done['completed'])==len(plan['jobs'])==26 and done['new_neural_fits']==24 and done['physical_evaluations']==2
 assert done['plan_sha']==sha(r/'screen_plan.json')==json.loads((r/'launch_claim.json').read_text())['plan_sha']
 for f,h in plan['pins'].items():assert sha(f)==h
 truth={};q90={}
 for arm in ARMS:_,truth[arm],q90[arm]=load_support(r/f'support_{arm}.csv',arm)
 common=set(truth['train2015_2016'])&{x for x in truth['train2015'] if x>17544};assert common==set(truth['train2015_2016'])
 y2016={x for x in truth['train2015'] if x<=17544};y2017_t1={x for x in truth['train2015'] if x>17544}
 results=[];preds={}
 for j in plan['jobs']:
  fit=r/'fits'/j['name'];rc=json.loads((fit/'completion.json').read_text());tr=truth[j['arm']]
  for f,h in rc['sha256'].items():assert sha(fit/f)==h
  log=(fit/'fresh_reload.log').read_text();n=len(tr);expected_checks=len({0,n-1}|set(range(0,n,max(1,n//10))));assert f"PASS all_validation_rows={n} " in log and f"production_target_free_checks={expected_checks} " in log,(j['name'],expected_checks)
  rows=raw(fit/'validation_predictions.csv',j['family'],tr);exported=raw(fit/'bundles'/j['name']/'predictions.csv',j['family'],tr)
  assert all(math.isclose(rows[x][1],exported[x][1],rel_tol=1e-5,abs_tol=1e-5) for x in tr);m=metrics(rows,q90[j['arm']])
  for k,v in m.items():assert (v is None and rc['score'][k] is None) or math.isclose(v,rc['score'][k],rel_tol=1e-10,abs_tol=1e-12)
  if j['neural']:
   h=list(csv.DictReader((fit/'bundles'/j['name']/'training_history.csv').open()));assert len(h)==50 and [i for i,z in enumerate(h) if z['selected_checkpoint']=='1']==[49]
  c17=metrics(restrict(rows,common),q90['train2015_2016']);results.append(dict(name=j['name'],arm=j['arm'],family=j['family'],seed=j['seed'],own_window=m,common2017=c17));preds[j['name']]=rows
 summary=[];W={'common2017':common,'2016_only':y2016}
 for arm in ARMS:
  for f in sorted({j['family'] for j in plan['jobs']}):
   jobs=[j for j in plan['jobs'] if j['arm']==arm and j['family']==f];assert len(jobs)==(1 if f=='pinn_causal_forecast' else 3)
   ens={x:(truth[arm][x],statistics.mean(preds[j['name']][x][1] for j in jobs)) for x in sorted(truth[arm])}
   entry=dict(arm=arm,family=f,ensemble_common2017=metrics(restrict(ens,common),q90['train2015_2016']),seed_mean_common2017_nse=statistics.mean(z['common2017']['nse'] for z in results if z['arm']==arm and z['family']==f))
   if arm=='train2015':entry['ensemble_2016_only']=metrics(restrict(ens,y2016),q90['train2015'])
   summary.append(entry)
 gates=[]
 for f in sorted({j['family'] for j in plan['jobs']}):
  s1=next(z for z in summary if z['arm']=='train2015' and z['family']==f)['ensemble_common2017'];s2=next(z for z in summary if z['arm']=='train2015_2016' and z['family']==f)['ensemble_common2017']
  gates.append(dict(family=f,nse_gain=s2['nse']-s1['nse'],r2_gain=(s2['r_squared']-s1['r_squared']) if s1['r_squared'] is not None and s2['r_squared'] is not None else None,
   practical_met_by_2015_2016=(s2['nse']>=.7 and s2['r_squared'] is not None and s2['r_squared']>=.7 and abs(s2['pbias_percent'])<=2.0),stretch_met_by_2015_2016=(s2['nse']>=.8 and s2['r_squared'] is not None and s2['r_squared']>=.8)))
 report=dict(status='INDEPENDENTLY_VERIFIED_MULTI_YEAR_DATA_SCALING',new_neural_fits=24,physical_evaluations=2,results=results,summary=summary,scaling_gates=gates,scope=plan['scope'],q90_training_only=q90,common_2017_rows=len(common))
 with (r/'independent_final_check.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
 lines=['# Multi-year data-scaling: train 2015 vs train 2015-2016, common 2017 scoring','','2016/2017 are reused development years, not blind or final paper evidence. Fixed 50 epochs, last checkpoint, equal-seed arithmetic-mean ensembles.','','| Method | Arm | Ensemble NSE | Ensemble R² | PBIAS % |','|---|---|---:|---:|---:|']
 for z in summary:
  e=z['ensemble_common2017'];lines.append(f"| {z['family']} | {z['arm']} | {e['nse']:.6f} | {(e['r_squared'] if e['r_squared'] is not None else float('nan')):.6f} | {e['pbias_percent']:.2f} |")
 (r/'RESULT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(dict(summary=summary,scaling_gates=gates),indent=2))
if __name__=='__main__':main()
