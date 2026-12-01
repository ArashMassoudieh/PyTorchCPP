#!/usr/bin/env python3
"""Independent pre-launch check for the multi-year data-scaling plan. Re-derives everything from
files (does not import the runner); writes independent_prelaunch.json only if all checks pass."""
import csv,hashlib,json,math,sys
from pathlib import Path
BASE=Path('/home/arash/Dropbox/HydroPINN paper')
CLOSED=BASE/'results/hydrofusion_full_year_train2015_eval2016_20261129'
FEAT=BASE/'results/hydrofusion_physics_feature_hybrid_six_fit_20261129'
SEAL=77016
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(root):
 r=Path(root);p=json.loads((r/'screen_plan.json').read_text());out={}
 for f,h in p['pins'].items():assert sha(f)==h,f
 out['pins_checked']=len(p['pins'])
 for n in ['HydroBatch','verifier']:assert sha(r/'executables'/n)==sha(FEAT/'executables'/n)
 out['binaries_identical_to_accepted_physics_feature_stage']=True
 assert len(p['jobs'])==26 and sum(j['neural'] for j in p['jobs'])==24
 allowed={'experiment_id','train_end_x','validation_end_x','test_end_x','hydrofusion_native_manifest_path','hydrofusion_native_manifest_sha256','hydrofusion_preissue_rain_path','hydrofusion_preissue_rain_sha256','hydrofusion_preissue_rain_provenance_sha256','storage_coeff','lambda_decay','runoff_coeff','forcing_gain'}
 deltas={};train_ends={'train2015':8760,'train2015_2016':17544}
 calib=json.loads((BASE/'data/hydrofusion_multi_year_scaling_20261130/physical_TRAIN_selected_train2015_2016_run1.json').read_text());calib2=json.loads((BASE/'data/hydrofusion_multi_year_scaling_20261130/physical_TRAIN_selected_train2015_2016_run2.json').read_text())
 assert calib==calib2 and calib['objective_calls']==321 and calib['train_rows']==13073 and calib['train_end_x']==17544
 for j in p['jobs']:
  c=json.loads(Path(j['config']).read_text());o=json.loads((CLOSED/'configs'/f"train2015_eval2016_{j['family']}_s{j['seed']}.json").read_text())
  diff={k for k in set(c)|set(o) if c.get(k)!=o.get(k)};assert diff<=allowed,(j['name'],diff-allowed)
  assert c['train_end_x']==train_ends[j['arm']] and c['validation_end_x']==26303 and c['test_end_x']==35064
  assert c['epochs']==50 and c['random_seed']==j['seed'] and c['experiment_id']==j['name']
  if j['arm']=='train2015':assert not ({'storage_coeff','lambda_decay','runoff_coeff','forcing_gain'}&diff)
  elif j['family'] in ['ffn_physical_forecast','lstm_physical_forecast','pinn_causal_forecast']:assert all(c[k]==calib[k] for k in ['storage_coeff','lambda_decay','runoff_coeff','forcing_gain'])
  else:assert not ({'storage_coeff','lambda_decay','runoff_coeff','forcing_gain'}&diff)
  deltas[j['name']]=sorted(diff)
 out['config_delta_fields_all_within_allowlist']=True
 for arm,te,tr,va in [('train2015',8760,6112,14079),('train2015_2016',17544,13073,7111)]:
  rows=list(csv.DictReader((r/f'support_{arm}.csv').open()));seen=set()
  for z in rows:
   x=float(z['target_x']);assert x.is_integer() and 0<x<=26303<SEAL and x not in seen;seen.add(x);assert math.isfinite(float(z['observed']))
   assert (z['split']=='train')==(x<=te)
  assert sum(z['split']=='train' for z in rows)==tr and sum(z['split']=='validation' for z in rows)==va
 out['supports_checked_no_row_beyond_26303_and_far_below_seal_77016']=True
 m=json.loads((BASE/'results/hydrofusion_joint_fixed_epoch_refits_20261124/prepared_input/native_input_manifest.json').read_text());assert m['end_interval_x_exclusive']==26303
 s1=set(int(z['target_x']) for z in csv.DictReader((r/'support_train2015.csv').open()) if z['split']=='validation' and int(z['target_x'])>17544);s2=set(int(z['target_x']) for z in csv.DictReader((r/'support_train2015_2016.csv').open()) if z['split']=='validation')
 assert s2<=s1;out['common_2017_rows']=len(s2);out['train2015_only_2017_rows']=len(s1-s2)
 orig=json.loads((BASE/'audits/full_year_training_recovery_20261129/physical_TRAIN_selected.json').read_text());out['physical_2015_calibration_in_closed_stage']=orig['selected_sse'];out['physical_2015_2016_selected_sse']=calib['selected_sse']
 out['status']='INDEPENDENT_PRELAUNCH_PASS';(r/'independent_prelaunch.json').open('x').write(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
if __name__=='__main__':main(sys.argv[1])
