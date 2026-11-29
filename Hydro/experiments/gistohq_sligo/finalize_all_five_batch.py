#!/usr/bin/env python3
"""Bounded receipt-wait + independent verification + fixed equal-seed analysis.
Never launches a training job or retries a failed campaign.
"""
import argparse,csv,json,math,statistics,subprocess,sys,time
from pathlib import Path
from verify_one_year_inner_reliability import raw,metrics,sha

def main():
 ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--wait-seconds',type=int,default=3600);a=ap.parse_args();r=a.root;start=time.monotonic()
 while not (r/'screen_completion.json').exists():
  if (r/'screen_failure.json').exists():raise RuntimeError('Campaign failed; no retries: '+(r/'screen_failure.json').read_text())
  if time.monotonic()-start>a.wait_seconds:raise TimeoutError('Receipt wait expired; training was not interrupted')
  time.sleep(10)
 independent=r/'independent_final_check.json';verifier=Path(__file__).with_name('verify_all_five_reliability_batch.py')
 with (r/'independent_final_check.log').open('x') as f:subprocess.run([sys.executable,str(verifier),str(r),str(independent)],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300)
 report=json.loads(independent.read_text());p=json.loads((r/'screen_plan.json').read_text());plan=json.loads((r/'ensemble_analysis_plan.json').read_text());assert plan['seeds']==[42,43,44] and plan['weights']==[1/3]*3 and plan['no_validation_weight_tuning']
 support=list(csv.DictReader((r/'support.csv').open()));truth={int(z['target_x']):float(z['observed']) for z in support if z['split']=='validation'};train=sorted(float(z['observed']) for z in support if z['split']=='train');t=.9*(len(train)-1);i=int(t);q90=train[i]+(train[i+1]-train[i])*(t-i);ensembles=[];reuse={j['name']:j for j in p['reuse']}
 for family in [z['family'] for z in report['summary']]:
  jobs=[z for z in report['results'] if z['family']==family];assert sorted(z['seed'] for z in jobs)==[42,43,44];members=[]
  for j in sorted(jobs,key=lambda z:z['seed']):
   fit=Path(reuse[j['name']]['fit']) if j['kind']=='reused_verified' else r/'fits'/j['name'];members.append(raw(fit/'validation_predictions.csv',family,truth))
  ensemble={x:(truth[x],math.fsum(member[x][1] for member in members)/3) for x in truth};m=metrics(ensemble,q90);ensembles.append(dict(family=family,score=m,practical=m['nse']>.7 and m['r_squared']>.7,stretch=m['nse']>.8 and m['r_squared']>.8))
 result=dict(status='FIXED_EQUAL_SEED_ANALYSIS_VERIFIED',analysis_plan_sha=sha(r/'ensemble_analysis_plan.json'),ensembles=ensembles,scope='Same reused innervalidation, no weights fitted; ensemble score distinct from per-seed scores; not final1yr/10yr/paper claim')
 with (r/'ensemble_analysis.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
 lines=['# All-five reliability batch — independently verified','', 'Original2015TRAIN chronological inner fold only: Jan–Jun training, Jul–Sep inner validation. No outer Oct–Dec or test evaluation.','', '| Method | Seed-mean NSE | Seed-mean R² | Equal-seed ensemble NSE | Ensemble R² |','|---|---:|---:|---:|---:|']
 for s in report['summary']:
  e=next(z['score'] for z in ensembles if z['family']==s['family']);lines.append(f"| {s['family']} | {s['mean_nse']:.6f} | {s['mean_r_squared']:.6f} | {e['nse']:.6f} | {e['r_squared']:.6f} |")
 for z in report['results']:
  if z['family']=='pinn_causal_forecast':lines.append(f"| {z['kind']} | {z['score']['nse']:.6f} | {z['score']['r_squared']:.6f} | — | — |")
 lines+=['','10 new neural fits, 2 prior verified fits reused, one TRAIN-only physical parameter fit and two physical evaluations. All predictions freshly reloaded and independently checked. Original physical state equations retained; no Q assimilation. No automatic expansion or promised ranking. All-five goals require examining each method; this is not final one-year/ten-year evidence.'];(r/'RESULT.md').write_text('\n'.join(lines)+'\n')
 (r/'finalization_completion.json').write_text(json.dumps(dict(status='PASS',independent_report_sha=sha(independent),ensemble_report_sha=sha(r/'ensemble_analysis.json'),verifier_sha=sha(verifier),finalizer_sha=sha(__file__),new_research_fits=0),indent=2)+'\n');print('\n'.join(lines),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:print('FINALIZATION_FAILED',repr(e),file=sys.stderr,flush=True);raise
