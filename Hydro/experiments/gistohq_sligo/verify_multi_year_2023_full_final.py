#!/usr/bin/env python3
"""Independent receipts/raw-math/ensemble/event review for the 2019-2023-evaluation multi-year stage. No fitting."""
import argparse,csv,json,math,statistics,time
from pathlib import Path
import math as _m
import verify_one_year_inner_reliability as _base
from verify_one_year_inner_reliability import sha,integer,raw
def metrics(rows,q90):
    # Same as the shared helper except high flow = observed >= training q90, matching evaluate_causal_forecast_methods.metrics
    out=_base.metrics(rows,q90);high=[(a,b) for a,b in rows.values() if a>=q90];assert high
    out['high_flow_rmse']=_m.sqrt(_m.fsum((b-a)**2 for a,b in high)/len(high));return out
ARMS={'train2015_2018':dict(train_end=35064),'train2015_2020':dict(train_end=52608)}
VALIDATION_END=77014
YEARS={'2019':(35064,43824),'2020':(43824,52608),'2021':(52608,61368),'2022':(61368,70128),'2023':(70128,77014)}
def load_support(path,arm,counts):
 a=ARMS[arm];train={};truth={}
 for z in csv.DictReader(Path(path).open()):
  x=integer(z['target_x']);s=z['split'];assert s in ['train','validation'] and (0<x<=a['train_end'] if s=='train' else a['train_end']<x<=VALIDATION_END)
  t=train if s=='train' else truth;assert x not in t;y=float(z['observed']);assert math.isfinite(y) and y>=0;t[x]=y
 assert len(train)==counts['train'] and len(truth)==counts['validation'];v=sorted(train.values());t=.9*(len(v)-1);i=int(t);return train,truth,v[i]+(v[i+1]-v[i])*(t-i)
def restrict(rows,keys):return {x:rows[x] for x in sorted(keys)}
def pot3(obs,years,separation=168):
 """Largest 3n hourly observed peaks, minimum separation in hours. obs: {x:q}."""
 chosen=[]
 for x,q in sorted(obs.items(),key=lambda kv:-kv[1]):
  if all(abs(x-c)>=separation for c in chosen):chosen.append(x)
  if len(chosen)==3*years:break
 return sorted(chosen)
def event_scores(rows,events,half=24):
 out=[]
 for x0 in events:
  cand=[(rows[x][1],x) for x in range(x0-half,x0+half+1) if x in rows]
  if not cand:out.append(None);continue
  p,xp=max(cand);q=rows[x0][0];ape=abs(p-q)/q if q>0 else None
  out.append(dict(obs_peak_x=x0,obs_peak=q,sim_peak=p,ape=ape,timing_error_h=xp-x0,success=bool(ape is not None and ape<=.2 and abs(xp-x0)<=3)))
 return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--wait-seconds',type=int,default=0);a=ap.parse_args();r=a.root;t=time.monotonic()
 while not (r/'screen_completion.json').exists():
  if (r/'screen_failure.json').exists():raise RuntimeError((r/'screen_failure.json').read_text())
  if time.monotonic()-t>a.wait_seconds:raise TimeoutError('No retries launched')
  time.sleep(10)
 plan=json.loads((r/'screen_plan.json').read_text());done=json.loads((r/'screen_completion.json').read_text())
 arms=[a for a in ARMS if a in plan['arms']];assert len(done['completed'])==len(plan['jobs'])==13*len(arms) and done['new_neural_fits']==12*len(arms) and done['physical_evaluations']==len(arms)
 assert done['plan_sha']==sha(r/'screen_plan.json')==json.loads((r/'launch_claim.json').read_text())['plan_sha']
 for f,h in plan['pins'].items():assert sha(f)==h
 truth={};q90={}
 for arm in arms:_,truth[arm],q90[arm]=load_support(r/f'support_{arm}.csv',arm,plan['arms'][arm])
 ref=arms[-1];common=set(truth[ref]);assert all(common<=set(truth[a]) for a in arms)
 results=[];preds={}
 for j in plan['jobs']:
  fit=r/'fits'/j['name'];rc=json.loads((fit/'completion.json').read_text());tr=truth[j['arm']]
  for f,h in rc['sha256'].items():assert sha(fit/f)==h
  log=(fit/'fresh_reload.log').read_text();n=len(tr);ec=len({0,n-1}|set(range(0,n,max(1,n//10))))
  assert f"PASS all_validation_rows={n} " in log and f"production_target_free_checks={ec} " in log,(j['name'],ec)
  rows=raw(fit/'validation_predictions.csv',j['family'],tr);exported=raw(fit/'bundles'/j['name']/'predictions.csv',j['family'],tr)
  assert all(math.isclose(rows[x][1],exported[x][1],rel_tol=1e-5,abs_tol=1e-5) for x in tr);m=metrics(rows,q90[j['arm']])
  for k,v in m.items():assert (v is None and rc['score'][k] is None) or math.isclose(v,rc['score'][k],rel_tol=1e-10,abs_tol=1e-12)
  if j['neural']:
   h=list(csv.DictReader((fit/'bundles'/j['name']/'training_history.csv').open()));assert len(h)==50 and [i for i,z in enumerate(h) if z['selected_checkpoint']=='1']==[49]
  results.append(dict(name=j['name'],arm=j['arm'],family=j['family'],seed=j['seed'],own_window=m,common_window=metrics(restrict(rows,common),q90[ref])));preds[j['name']]=rows
 summary=[];obsc={x:truth[ref][x] for x in common};events=pot3(obsc,max(1,round(len(common)/8760)))
 for arm in arms:
  for f in sorted({j['family'] for j in plan['jobs']}):
   jobs=[j for j in plan['jobs'] if j['arm']==arm and j['family']==f];assert len(jobs)==(1 if f=='pinn_causal_forecast' else 3)
   ens={x:(truth[arm][x],statistics.mean(preds[j['name']][x][1] for j in jobs)) for x in sorted(truth[arm])}
   entry=dict(arm=arm,family=f,ensemble_common_window=metrics(restrict(ens,common),q90[ref]),seed_nse_common_window=[z['common_window']['nse'] for z in results if z['arm']==arm and z['family']==f],
     events_pot3_common_window=event_scores(ens,events),windows={})
   for yr,(lo,hi) in YEARS.items():
    ks=[x for x in ens if lo<x<=hi]
    if len(ks)>1000 and arm_covers(arm,lo):entry['windows'][yr]=metrics(restrict(ens,ks),q90[arm])
   summary.append(entry)
 gates=[]
 neural=[f for f in sorted({j['family'] for j in plan['jobs']}) if f!='pinn_causal_forecast'];steps=0;by={ (z['arm'],z['family']):z['ensemble_common_window'] for z in summary}
 per={}
 if len(arms)==2:
  for f in neural:
   n1,n2=[by[(arm,f)]['nse'] for arm in arms];ok=(n2-n1>=.03);per[f]=dict(nse=[n1,n2],gain=n2-n1,gain_ge_0p03=ok);steps+=int(ok)
 for z in summary:
  e=z['ensemble_common_window'];gates.append(dict(arm=z['arm'],family=z['family'],practical=bool(e['nse']>=.7 and e['r_squared'] is not None and e['r_squared']>=.7 and abs(e['pbias_percent'])<=2.0),stretch=bool(e['nse']>=.8 and e['r_squared'] is not None and e['r_squared']>=.8)))
 report=dict(status='INDEPENDENTLY_VERIFIED_MULTI_YEAR_2023_'+plan['stage'],new_neural_fits=12*len(arms),physical_evaluations=len(arms),results=results,summary=summary,gates=gates,scaling_hypothesis=(dict(per_family=per,families_supporting=steps,supported=steps>=3) if len(arms)==2 else 'not applicable: single-arm stage'),scope=plan['scope'],q90_training_only=q90,common_window_rows=len(common),pot3_events_x=events)
 with (r/'independent_final_check.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
 lines=['# 2019-2023-10-14 evaluation multi-year data scaling','','2019-2023 is a quasi-held-out evaluation (see plan scope), not a certified blind test. Fixed 50 epochs, last checkpoint, equal-seed arithmetic-mean ensembles, identical common 2021-2023-10-14 rows.','','| Method | Arm | NSE | R² | PBIAS % | POT3 successes |','|---|---|---:|---:|---:|---:|']
 for z in summary:
  e=z['ensemble_common_window'];ev=[x for x in z['events_pot3_common_window'] if x];lines.append(f"| {z['family']} | {z['arm']} | {e['nse']:.4f} | {(e['r_squared'] if e['r_squared'] is not None else float('nan')):.4f} | {e['pbias_percent']:.2f} | {sum(x['success'] for x in ev)}/{len(ev)} |")
 (r/'RESULT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(dict(gates=gates,scaling_hypothesis=report['scaling_hypothesis']),indent=2))
def arm_covers(arm,lo):return lo>=ARMS[arm]['train_end']
if __name__=='__main__':main()
