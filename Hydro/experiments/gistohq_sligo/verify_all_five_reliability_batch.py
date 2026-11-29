#!/usr/bin/env python3
"""Independent raw scores, support, provenance and all-seed goal review. No fits."""
import argparse,csv,json,math,statistics
from pathlib import Path
from verify_one_year_inner_reliability import raw,metrics,sha,integer
NEURAL=['ffn_causal_forecast','lstm_hydrofusion','ffn_physical_forecast','lstm_physical_forecast']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();r=a.root;p=json.loads((r/'screen_plan.json').read_text());completed=json.loads((r/'screen_completion.json').read_text());assert completed['plan_sha256']==sha(r/'screen_plan.json')==json.loads((r/'launch_claim.json').read_text())['plan_sha256'];assert len(completed['completed'])==14
 for name,h in p['pins'].items():assert sha(name)==h
 truth={};train=[];seen=set()
 with (r/'support.csv').open() as f:
  for z in csv.DictReader(f):
   x=integer(z['target_x']);s=z['split'];assert (s,x) not in seen;seen.add((s,x));assert (0<x<=4343 if s=='train' else s=='validation' and 4343<x<=6551);y=float(z['observed']);assert math.isfinite(y) and y>=0
   if s=='train':train.append(y)
   else:truth[x]=y
 assert len(train)==2131 and len(truth)==2023;train.sort();t=.9*(len(train)-1);i=int(t);q90=train[i]+(train[i+1]-train[i])*(t-i);out=[]
 reuse={j['name']:j for j in p['reuse']}
 for z in completed['completed']:
  fit=Path(reuse[z['name']]['fit']) if z['kind']=='reused_verified' else r/'fits'/z['name'];receipt=json.loads((fit/'completion.json').read_text())
  if z['family'] in NEURAL:
   history=list(csv.DictReader((fit/'bundles'/z['name']/'training_history.csv').open()));losses=[float(h['validation_loss']) for h in history];assert len(history)==50 and all(math.isfinite(v) for v in losses) and [i for i,h in enumerate(history) if h['selected_checkpoint']=='1']==[min(range(50),key=lambda i:losses[i])]
  for name,h in receipt['sha256'].items():assert sha(fit/name)==h
  log=(fit/'fresh_reload.log').read_text();assert 'PASS all_validation_rows=2023' in log and 'production_target_free_checks=12' in log
  rows=raw(fit/'validation_predictions.csv',z['family'],truth);export=raw(fit/'bundles'/z['name']/'predictions.csv',z['family'],truth);assert all(math.isclose(rows[x][1],export[x][1],rel_tol=1e-5,abs_tol=1e-5) for x in truth);m=metrics(rows,q90)
  for k,v in m.items():assert (v is None and z['score'][k] is None) or math.isclose(v,z['score'][k],rel_tol=1e-10,abs_tol=1e-12)
  out.append(dict(name=z['name'],family=z['family'],seed=z['seed'],kind=z['kind'],score=m))
 selected=json.loads((r/'physical_train/selected.json').read_text());binding=json.loads((r/'physical_train/selected_config_binding.json').read_text());assert selected['objective_calls']==321 and selected['train_rows']==2131 and selected['selected_sse']<=selected['initial_sse'] and binding['selected_sha']==sha(r/'physical_train/selected.json')
 config=Path(p['dispatch'])/'allfive_physical_train_calibrated.json';assert binding['config_sha']==sha(config) and binding['batch_sha']==sha(config.with_suffix('.batch'));c=json.loads(config.read_text());assert all(c[k]==selected[k] for k in ['storage_coeff','lambda_decay','runoff_coeff','forcing_gain'])
 summary=[]
 for family in NEURAL:
  rows=[z for z in out if z['family']==family];assert sorted(z['seed'] for z in rows)==[42,43,44];mean_nse=statistics.mean(z['score']['nse'] for z in rows);mean_r2=statistics.mean(z['score']['r_squared'] for z in rows);expected=next(z for z in completed['summary'] if z['family']==family);assert math.isclose(mean_nse,expected['mean_nse'],abs_tol=1e-12) and math.isclose(mean_r2,expected['mean_r_squared'],abs_tol=1e-12);summary.append(dict(family=family,mean_nse=mean_nse,mean_r_squared=mean_r2,nse_sd=statistics.stdev(z['score']['nse'] for z in rows),all_seeds_practical=all(z['score']['nse']>.7 and z['score']['r_squared']>.7 for z in rows),all_seeds_stretch=all(z['score']['nse']>.8 and z['score']['r_squared']>.8 for z in rows)))
 report=dict(status='INDEPENDENTLY_VERIFIED_ALL_FIVE_INNER_BATCH',new_neural_fits=10,reused_neural_fits=2,physical_parameter_fits=1,physical_evaluations=2,results=out,summary=summary,outer_validation_rows=0,test_rows=0,scope='Original2015TRAIN Jan-Jun fit/Jul-Sep chronological inner validation only; no final1yr/10yr or paper claim; goals not guaranteed')
 with a.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
