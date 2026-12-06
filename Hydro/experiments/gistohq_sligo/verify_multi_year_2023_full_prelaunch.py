#!/usr/bin/env python3
"""Independent pre-launch check for the 2019-2023 multi-year plan. Re-derives everything from files
(does not import the runner); writes independent_prelaunch.json only if all checks pass."""
import csv,hashlib,json,math,sys
from pathlib import Path
BASE=Path('/home/arash/Dropbox/HydroPINN paper')
CLOSED=BASE/'results/hydrofusion_full_year_train2015_eval2016_20261129'
FEAT=BASE/'results/hydrofusion_physics_feature_hybrid_six_fit_20261129'
STAGES={'s1':dict(arms=['train2015_2018'],validation_end=43824,data='hydrofusion_multi_year_2023_inputs_s1_eval2019'),'s2':dict(arms=['train2015_2018','train2015_2020'],validation_end=61368,data='hydrofusion_multi_year_2023_inputs_s2_eval2021'),'full':dict(arms=['train2015_2018','train2015_2020'],validation_end=77014,data='hydrofusion_multi_year_2023_inputs_full')}
OLD2018=BASE/'data/hydrofusion_multi_year_2018_inputs_20261201_b'
SEAL=77016
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(root):
 r=Path(root);p=json.loads((r/'screen_plan.json').read_text());out={}
 st=STAGES[p['stage']];arms=st['arms'];VAL=st['validation_end'];DATA=BASE/'data'/st['data'];EXT=BASE/'data'/('mrms_preissue_rate_2019_2023_audit_upto77015_20261204' if p['stage']=='full' else f'mrms_preissue_rate_2019_2023_audit_upto{VAL}_20261202')
 assert (DATA/'preissue_rain_provenance.json').exists() and set(p['arms'])==set(arms)
 for f,h in p['pins'].items():assert sha(f)==h,f
 out['pins_checked']=len(p['pins'])
 V1=BASE/'results/hydrofusion_multi_year_2023_s2_20261203';assert sha(r/'executables/HydroBatch')==sha(FEAT/'executables/HydroBatch') and sha(r/'executables/verifier')==sha(V1/'executables/verifier_1thread')==json.loads((V1/'resume_addendum.json').read_text())['verifier_1thread_sha256']
 out['binaries_identical_to_accepted_stage']=True;out['verifier_is_1thread_build']=True
 assert len(p['jobs'])==13*len(arms) and sum(j['neural'] for j in p['jobs'])==12*len(arms) and p['new_neural_fits']==12*len(arms) and p['physical_evaluations']==len(arms) and p['no_retries'] and p['no_expansion']
 ext=json.loads((EXT/'independent_audit/review.json').read_text());assert ext['status']=='EXTENSION_AUDITED_NATIVE_INTEGRATION_PENDING' and ext['observations']==0 and ext['last_target']>=VAL and ext['hours']==ext['last_target']-35063
 prov=json.loads((DATA/'preissue_rain_provenance.json').read_text());assert prov['weather_sha256']==sha(DATA/'preissue_rain.csv') and prov['extension_review_sha256']==sha(EXT/'independent_audit/review.json') and prov['parent_old_weather_sha256']==sha(OLD2018/'preissue_rain.csv')
 old=(OLD2018/'preissue_rain.csv').read_bytes();assert (DATA/'preissue_rain.csv').read_bytes().startswith(old);out['combined_rain_starts_with_exact_2018_file_bytes']=True
 rows=list(csv.reader((DATA/'preissue_rain.csv').open(newline='')));assert [int(z[0]) for z in rows[1:]]==list(range(1,VAL+1)) and VAL<SEAL
 m=json.loads((DATA/f'main_end{VAL}/native_input_manifest.json').read_text());assert m['end_interval_x_exclusive']==VAL and m['row_count']==VAL and m['execution_scope']=='train_validation_only' and m['rainfall_product']=='MRMS_RadarOnly_QPE_01H'
 allowed={'experiment_id','train_end_x','validation_end_x','test_end_x','hydrofusion_native_manifest_path','hydrofusion_native_manifest_sha256','hydrofusion_preissue_rain_path','hydrofusion_preissue_rain_sha256','hydrofusion_preissue_rain_provenance_sha256','storage_coeff','lambda_decay','runoff_coeff','forcing_gain'}
 phys=['storage_coeff','lambda_decay','runoff_coeff','forcing_gain'];ends={a:{'train2015_2018':35064,'train2015_2020':52608}[a] for a in arms}
 calib={a:json.loads((DATA/f'physical_TRAIN_selected_{a}.json').read_text()) for a in ends}
 for a in ends:assert calib[a]['objective_calls']==321 and calib[a]['train_end_x']==ends[a] and calib[a]['train_rows']==p['arms'][a]['train']
 for j in p['jobs']:
  c=json.loads(Path(j['config']).read_text());o=json.loads((CLOSED/'configs'/f"train2015_eval2016_{j['family']}_s{j['seed']}.json").read_text())
  diff={k for k in set(c)|set(o) if c.get(k)!=o.get(k)};assert diff<=allowed,(j['name'],diff-allowed)
  assert c['train_end_x']==ends[j['arm']] and c['validation_end_x']==VAL and c['test_end_x']==VAL+1 and c['epochs']==50 and c['random_seed']==j['seed'] and c['experiment_id']==j['name']
  assert c['hydrofusion_native_manifest_sha256']==sha(DATA/f'main_end{VAL}/native_input_manifest.json') and c['hydrofusion_preissue_rain_sha256']==sha(DATA/'preissue_rain.csv')
  if j['family'] in ['ffn_physical_forecast','lstm_physical_forecast','pinn_causal_forecast']:assert all(c[k]==calib[j['arm']][k] for k in phys)
  else:assert not (set(phys)&diff)
 out['config_deltas_within_allowlist_and_physical_params_match_arm_calibration']=True
 val={}
 for arm,end in ends.items():
  s=list(csv.DictReader((r/f'support_{arm}.csv').open()));seen=set();tr=va=0
  for z in s:
   x=float(z['target_x']);assert x.is_integer() and 0<x<=VAL<SEAL and x not in seen;seen.add(x);assert math.isfinite(float(z['observed']));assert (z['split']=='train')==(x<=end)
   tr+=z['split']=='train';va+=z['split']=='validation'
  assert tr==p['arms'][arm]['train'] and va==p['arms'][arm]['validation'];val[arm]={int(z['target_x']) for z in s if z['split']=='validation'}
 if len(arms)==2:assert val['train2015_2020']<=val['train2015_2018'];out['common_rows']=len(val['train2015_2020'])
 out['status']='INDEPENDENT_PRELAUNCH_PASS';(r/'independent_prelaunch.json').open('x').write(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
if __name__=='__main__':main(sys.argv[1])
