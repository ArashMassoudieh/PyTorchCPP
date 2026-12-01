#!/usr/bin/env python3
"""Independent receipts/raw-math review + frozen-criteria verdict for v12 Stage A. No fitting.
Criteria (frozen in the plan before any v12 result):
 primary   : v12 seed-ensemble NSE >= matching v11 ensemble NSE + 0.03 on intersection rows within 2017-2018, BOTH arms
 co-primary: SSE on rows whose pre-issue rain rate (row target_x of the combined sidecar) >= 10 mm/h lower for v12, BOTH arms
Everything else is reported, not gated."""
import argparse,csv,json,math,statistics,time
from pathlib import Path
import verify_multi_year_2018_training_methods_v2 as V2
from verify_one_year_inner_reliability import sha,integer,raw
BASE=Path('/home/arash/Dropbox/HydroPINN paper')
PRIOR=BASE/'results/hydrofusion_multi_year_2018_scaling_20261201'
RAIN=BASE/'data/hydrofusion_multi_year_2018_inputs_20261201_b/preissue_rain.csv'
FAMILY='ffn_physical_forecast'
ARMS={'train2015':dict(train_end=8760,train_rows=5693,validation_rows=20044),'train2015_2016':dict(train_end=17544,train_rows=12197,validation_rows=13533)}
WINDOW_LO=17544 # 2017-2018 for both arms
def load(path,arm,a):
 train={};truth={}
 for z in csv.DictReader(Path(path).open()):
  x=integer(z['target_x']);s=z['split'];assert s in ('train','validation') and (0<x<=a['train_end'] if s=='train' else a['train_end']<x<=35063)
  t=train if s=='train' else truth;assert x not in t;t[x]=float(z['observed'])
 v=sorted(train.values());t=.9*(len(v)-1);i=int(t);return train,truth,v[i]+(v[i+1]-v[i])*(t-i)
def rain_rates():
 out={}
 for z in csv.DictReader(RAIN.open(newline='')):
  if z['usable']=='1':out[int(z['target_x'])]=float(z['rate_mm_h'])
 return out
def sse(rows,keys):return math.fsum((rows[x][1]-rows[x][0])**2 for x in keys)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--wait-seconds',type=int,default=0);a=ap.parse_args();r=a.root;t0=time.monotonic()
 while not (r/'screen_completion.json').exists():
  if (r/'screen_failure.json').exists():raise RuntimeError((r/'screen_failure.json').read_text())
  if time.monotonic()-t0>a.wait_seconds:raise TimeoutError('No retries launched')
  time.sleep(10)
 plan=json.loads((r/'screen_plan.json').read_text());done=json.loads((r/'screen_completion.json').read_text())
 assert len(done['completed'])==len(plan['jobs'])==6 and done['new_neural_fits']==6
 assert done['plan_sha']==sha(r/'screen_plan.json')==json.loads((r/'launch_claim.json').read_text())['plan_sha']
 for f,h in plan['pins'].items():assert sha(f)==h,f
 rates=rain_rates();res={};per_seed=[];arm_report={}
 for arm,spec in ARMS.items():
  _,truth,q90=load(r/f'support_{arm}.csv',arm,spec);assert len(truth)==spec['validation_rows']
  _,ctruth,cq90=load(PRIOR/f'support_{arm}.csv',arm,dict(train_end=spec['train_end']));assert set(truth)<=set(ctruth)
  v12={};v11={}
  for seed in (42,43,44):
   name=f'v12a_{arm}_{FAMILY}_s{seed}';fit=r/'fits'/name;rc=json.loads((fit/'completion.json').read_text())
   for f,h in rc['sha256'].items():assert sha(fit/f)==h
   log=(fit/'fresh_reload.log').read_text();n=len(truth);ec=len({0,n-1}|set(range(0,n,max(1,n//10))))
   assert f'PASS all_validation_rows={n} ' in log and f'production_target_free_checks={ec} ' in log,(name,ec)
   rows=raw(fit/'validation_predictions.csv',FAMILY,truth);exported=raw(fit/'bundles'/name/'predictions.csv',FAMILY,truth)
   assert all(math.isclose(rows[x][1],exported[x][1],rel_tol=1e-5,abs_tol=1e-5) for x in truth)
   h=list(csv.DictReader((fit/'bundles'/name/'training_history.csv').open()));assert len(h)==50 and [i for i,z in enumerate(h) if z['selected_checkpoint']=='1']==[49]
   assert list(csv.DictReader((fit/'bundles'/name/'models.csv').open()))[0]['format']=='hydrofusion-forecast-v12'
   cname=f'm2018_{arm}_{FAMILY}_s{seed}';crows=raw(PRIOR/'fits'/cname/'validation_predictions.csv',FAMILY,ctruth)
   v12[seed]=rows;v11[seed]=crows
  keys=sorted(x for x in truth if x>WINDOW_LO);assert keys and all(x in ctruth for x in keys)
  heavy=[x for x in keys if rates.get(x,0)>=10.0];assert heavy
  ens12={x:(truth[x],statistics.mean(v12[s][x][1] for s in v12)) for x in keys};ens11={x:(truth[x],statistics.mean(v11[s][x][1] for s in v11)) for x in keys}
  assert all(ens11[x][0]==ctruth[x] for x in keys)
  m12=V2.metrics(ens12,cq90);m11=V2.metrics(ens11,cq90)
  y18=[x for x in keys if x>26304];m12_18=V2.metrics({x:ens12[x] for x in y18},cq90);m11_18=V2.metrics({x:ens11[x] for x in y18},cq90)
  seed_pairs=[dict(seed=s,v12_nse=V2.metrics({x:(truth[x],v12[s][x][1]) for x in keys},cq90)['nse'],v11_nse=V2.metrics({x:(truth[x],v11[s][x][1]) for x in keys},cq90)['nse']) for s in (42,43,44)]
  s12=sse(ens12,heavy);s11=sse(ens11,heavy);onset=[x for x in keys if rates.get(x,0)>=0]
  arm_report[arm]=dict(rows=len(keys),heavy_rows=len(heavy),v12=m12,v11=m11,delta_nse=m12['nse']-m11['nse'],primary=bool(m12['nse']>=m11['nse']+0.03),
   heavy_sse_v12=s12,heavy_sse_v11=s11,coprimary=bool(s12<s11),only2018=dict(rows=len(y18),v12=m12_18,v11=m11_18),per_seed=seed_pairs,q90_control_training=cq90,
   peak_obs=max(truth[x] for x in keys),peak_pred_v12=max(ens12[x][1] for x in keys),peak_pred_v11=max(ens11[x][1] for x in keys))
 supported=all(arm_report[a]['primary'] and arm_report[a]['coprimary'] for a in ARMS)
 report=dict(status='INDEPENDENTLY_VERIFIED_V12_STAGE_A',verdict='SUPPORTED' if supported else 'NOT SUPPORTED',arms=arm_report,scope=plan['scope'],criteria=plan['criteria'])
 with (r/'independent_final_check.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
 lines=['# Forecast v12 Stage A (FFN soil-feature hybrid vs matching v11)','',f'Verdict (frozen criteria): **{report["verdict"]}**','','Rows: intersection of v12 and v11 eligible rows, 2017-2018 (x>17544). 2018 is quasi-held-out, not a blind test.','','| Arm | rows | v11 NSE | v12 NSE | dNSE (>=+0.03) | heavy-rain SSE v11 | heavy-rain SSE v12 | v12 R2 | v12 PBIAS % |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for arm,z in arm_report.items():lines.append(f"| {arm} | {z['rows']} | {z['v11']['nse']:.4f} | {z['v12']['nse']:.4f} | {z['delta_nse']:+.4f} | {z['heavy_sse_v11']:.3f} | {z['heavy_sse_v12']:.3f} | {z['v12']['r_squared']:.4f} | {z['v12']['pbias_percent']:.2f} |")
 (r/'RESULT.md').write_text('\n'.join(lines)+'\n');print(json.dumps({a:dict(dnse=z['delta_nse'],primary=z['primary'],coprimary=z['coprimary'],v11=z['v11']['nse'],v12=z['v12']['nse'],heavy=[z['heavy_sse_v11'],z['heavy_sse_v12']]) for a,z in arm_report.items()},indent=1));print('VERDICT',report['verdict'])
if __name__=='__main__':main()
