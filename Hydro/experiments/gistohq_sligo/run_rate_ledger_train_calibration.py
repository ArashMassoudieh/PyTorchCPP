#!/usr/bin/env python3
"""ONE finite TRAIN-only parameter fit for a distinct causal forcing ledger.
No neural fits, validation selection, retries or old campaign replacement.
"""
import argparse,csv,json,os,subprocess
from pathlib import Path
from verify_one_year_inner_reliability import sha
HERE=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('parent',type=Path);p.add_argument('calibrator',type=Path);p.add_argument('probe',type=Path);a=p.parse_args();r=a.root;r.mkdir(exist_ok=False)
 prior=json.loads((a.parent/'screen_plan.json').read_text());assert (a.parent/'finalization_completion.json').exists();cfg=Path(prior['physical']['config']);manifest=Path(prior['physical_train_manifest']);weather=Path(prior['physical_train_weather']);support=Path(prior['physical_train_support']);assert json.loads(manifest.read_text())['target_cutoff_x']==4343
 with support.open() as f:
  rows=list(csv.DictReader(f));assert len(rows)==2131 and all(0<int(z['target_x'])<=4343 for z in rows)
 files=[cfg,manifest,manifest.parent/'intervals.csv',weather,support,a.calibrator,a.probe,Path(__file__)]+[HERE/name for name in ['calibrate_inner_rate_ledger.cpp','hydrofusion_preissue_rate_ledger.h','test_preissue_rate_ledger.cpp','diagnose_preissue_rate_ledger.cpp']]
 plan=dict(schema='RateLedgerTRAINCalibration-v1',authorization='User focus on hybrids and physical; distinct TRAIN-only forcing-state hypothesis',parameter_fits=1,neural_fits=0,objective_calls=321,iterations=40,initial_parameters={'fast':1.,'slow':.1,'fraction':.7,'gain':1.},bounds={'fast':[.01,2.],'slow':[.001,1.],'fraction':[.05,.95],'gain':[.05,2.]},objective='Matched2131TRAIN discharge SSE',max_target=4343,validation_rows=0,test_rows=0,no_retry=True,no_automatic_expansion=True,pins={str(x):sha(x) for x in files})
 (r/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
 try:
  for path,h in plan['pins'].items():assert sha(path)==h
  (r/'launch_claim.json').write_text(json.dumps(dict(plan_sha=sha(r/'plan.json'),charged_parameter_fits=1))+'\n')
  with (r/'calibration.log').open('x') as f:subprocess.run([str(a.calibrator),str(cfg),str(manifest),str(weather),str(support),str(r/'selected.json')],stdout=f,stderr=subprocess.STDOUT,check=True,env=env,timeout=300)
  selected=json.loads((r/'selected.json').read_text());assert selected['objective_calls']==321 and selected['selected_sse']<=selected['initial_sse']
  c=json.loads(cfg.read_text());c.update({k:selected[k] for k in ['storage_coeff','lambda_decay','runoff_coeff','forcing_gain']});c['experiment_id']='TRAIN_rate_ledger_calibrated';newcfg=r/'selected_config.json';newcfg.write_text(json.dumps(c,indent=2)+'\n')
  with (r/'replay.log').open('x') as f:subprocess.run([str(a.probe),str(newcfg),str(manifest),str(weather),str(support),str(r/'train_replay.csv')],stdout=f,stderr=subprocess.STDOUT,check=True,env=env,timeout=180)
  (r/'completion.json').write_text(json.dumps(dict(status='TRAIN_CALIBRATION_AND_SEPARATE_PROCESS_REPLAY_COMPLETE',selected=selected,parameter_fits=1,neural_fits=0,validation_rows=0,test_rows=0,files={x.name:sha(x) for x in [r/'selected.json',newcfg,r/'train_replay.csv']}),indent=2)+'\n')
 except BaseException as e:(r/'failure.json').write_text(json.dumps(dict(error=repr(e),no_retry=True))+'\n');raise
if __name__=='__main__':main()
