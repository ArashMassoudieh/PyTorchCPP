#!/usr/bin/env python3
"""Independent pre-launch check for the 2018-evaluation multi-year plan. Re-derives everything from files
(does not import the runner); writes independent_prelaunch.json only if all checks pass."""
import csv,hashlib,json,math,sys
from pathlib import Path
BASE=Path('/home/arash/Dropbox/HydroPINN paper')
CLOSED=BASE/'results/hydrofusion_full_year_train2015_eval2016_20261129'
FEAT=BASE/'results/hydrofusion_physics_feature_hybrid_six_fit_20261129'
DATA=BASE/'data/hydrofusion_multi_year_2018_inputs_20261201_b'
SEAL=77016
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(root):
 r=Path(root);p=json.loads((r/'screen_plan.json').read_text());out={}
 for f,h in p['pins'].items():assert sha(f)==h,f
 out['pins_checked']=len(p['pins'])
 for n in ['HydroBatch','verifier']:assert sha(r/'executables'/n)==sha(FEAT/'executables'/n)
 out['binaries_identical_to_accepted_stage']=True
 assert len(p['jobs'])==39 and sum(j['neural'] for j in p['jobs'])==36 and p['new_neural_fits']==36 and p['physical_evaluations']==3
 ext=json.loads((BASE/'data/mrms_preissue_rate_2018_extension_20261130/independent_audit/review.json').read_text());assert ext['status']=='EXTENSION_AUDITED_NATIVE_INTEGRATION_PENDING' and ext['observations']==0
 prov=json.loads((DATA/'preissue_rain_provenance.json').read_text());assert prov['weather_sha256']==sha(DATA/'preissue_rain.csv') and prov['extension_review_sha256']==sha(BASE/'data/mrms_preissue_rate_2018_extension_20261130/independent_audit/review.json')
 old=(BASE/'data/hydrofusion_preissue_native_input_20261124/preissue_rain.csv').read_bytes();assert (DATA/'preissue_rain.csv').read_bytes().startswith(old);out['combined_rain_starts_with_exact_old_bytes']=True
 rows=list(csv.reader((DATA/'preissue_rain.csv').open(newline='')));assert [int(z[0]) for z in rows[1:]]==list(range(1,35064)) and 35063<SEAL
 m=json.loads((DATA/'native_eval2018_end35063/native_input_manifest.json').read_text());assert m['end_interval_x_exclusive']==35063 and m['row_count']==35063 and m['execution_scope']=='train_validation_only'
 allowed={'experiment_id','train_end_x','validation_end_x','test_end_x','hydrofusion_native_manifest_path','hydrofusion_native_manifest_sha256','hydrofusion_preissue_rain_path','hydrofusion_preissue_rain_sha256','hydrofusion_preissue_rain_provenance_sha256','storage_coeff','lambda_decay','runoff_coeff','forcing_gain'}
 phys=['storage_coeff','lambda_decay','runoff_coeff','forcing_gain'];ends={'train2015':8760,'train2015_2016':17544,'train2015_2017':26304}
 calib={'train2015':json.loads((BASE/'audits/full_year_training_recovery_20261129/physical_TRAIN_selected.json').read_text()),
        'train2015_2016':json.loads((BASE/'data/hydrofusion_multi_year_scaling_20261130/physical_TRAIN_selected_train2015_2016_run1.json').read_text()),
        'train2015_2017':json.loads((DATA/'physical_TRAIN_selected_train2015_2017_run1.json').read_text())}
 c2=json.loads((DATA/'physical_TRAIN_selected_train2015_2017_run2.json').read_text());assert c2==calib['train2015_2017'] and calib['train2015_2017']['objective_calls']==321 and calib['train2015_2017']['train_rows']==20208
 for j in p['jobs']:
  c=json.loads(Path(j['config']).read_text());o=json.loads((CLOSED/'configs'/f"train2015_eval2016_{j['family']}_s{j['seed']}.json").read_text())
  diff={k for k in set(c)|set(o) if c.get(k)!=o.get(k)};assert diff<=allowed,(j['name'],diff-allowed)
  assert c['train_end_x']==ends[j['arm']] and c['validation_end_x']==35063 and c['test_end_x']==35064 and c['epochs']==50 and c['random_seed']==j['seed'] and c['experiment_id']==j['name']
  if j['family'] in ['ffn_physical_forecast','lstm_physical_forecast','pinn_causal_forecast']:assert all(c[k]==calib[j['arm']][k] for k in phys)
  else:assert not (set(phys)&diff)
 out['config_deltas_within_allowlist_and_physical_params_match_arm_calibration']=True
 for arm,tr,va in [('train2015',6112,20757),('train2015_2016',13073,13789),('train2015_2017',20208,6678)]:
  s=list(csv.DictReader((r/f'support_{arm}.csv').open()));seen=set()
  for z in s:
   x=float(z['target_x']);assert x.is_integer() and 0<x<=35063<SEAL and x not in seen;seen.add(x);assert math.isfinite(float(z['observed']));assert (z['split']=='train')==(x<=ends[arm])
  assert sum(z['split']=='train' for z in s)==tr and sum(z['split']=='validation' for z in s)==va
 s3={int(z['target_x']) for z in csv.DictReader((r/'support_train2015_2017.csv').open()) if z['split']=='validation'};assert all(s3<= {int(z['target_x']) for z in csv.DictReader((r/f'support_{a}.csv').open()) if z['split']=='validation'} for a in ('train2015','train2015_2016'))
 out['supports_ok_common_2018_rows']=len(s3);out['status']='INDEPENDENT_PRELAUNCH_PASS';(r/'independent_prelaunch.json').open('x').write(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
if __name__=='__main__':main(sys.argv[1])
