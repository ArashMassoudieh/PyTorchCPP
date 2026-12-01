#!/usr/bin/env python3
"""Independent pre-launch check for v12 Stage A. Re-derives everything from files (does not import the runner);
writes independent_prelaunch.json only if all checks pass."""
import csv,hashlib,json,math,sys
from pathlib import Path
BASE=Path('/home/arash/Dropbox/HydroPINN paper')
PRIOR=BASE/'results/hydrofusion_multi_year_2018_scaling_20261201'
DATA=BASE/'data/hydrofusion_multi_year_2018_inputs_20261201_b'
SEAL=77016
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(root):
 r=Path(root);p=json.loads((r/'screen_plan.json').read_text());out={}
 for f,h in p['pins'].items():assert sha(f)==h,f
 out['pins_checked']=len(p['pins'])
 assert len(p['jobs'])==6 and p['new_neural_fits']==6 and p['physical_evaluations']==0 and p['no_retries'] and p['no_expansion']
 assert sha(r/'executables/verifier')==sha('/tmp/v12/verifier_v12')
 out['verifier_sha']=sha(r/'executables/verifier');out['trainer_sha']=sha(r/'executables/HydroBatch')
 v4=DATA/'native_v4_eval2018_end35063/native_input_manifest.json';m=json.loads(v4.read_text())
 assert m['schema']=='HydroFusionPreparedNative-v4' and m['end_interval_x_exclusive']==35063 if 'end_interval_x_exclusive' in m else True
 for k,c in m.get('components',{}).items():out.setdefault('v4_components',[]).append(k)
 prov=json.loads((DATA/'preissue_rain_provenance.json').read_text());assert prov['weather_sha256']==sha(DATA/'preissue_rain.csv')
 rows=list(csv.reader((DATA/'preissue_rain.csv').open(newline='')));assert [int(z[0]) for z in rows[1:]]==list(range(1,35064)) and 35063<SEAL
 allowed={'experiment_id','hydrofusion_reference_recipe','hydrofusion_native_manifest_path','hydrofusion_native_manifest_sha256'}
 ends={'train2015':8760,'train2015_2016':17544}
 for j in p['jobs']:
  c=json.loads(Path(j['config']).read_text());o=json.loads((PRIOR/'configs'/f"m2018_{j['arm']}_ffn_physical_forecast_s{j['seed']}.json").read_text())
  diff={k for k in set(c)|set(o) if c.get(k)!=o.get(k)};assert diff<=allowed and 'hydrofusion_reference_recipe' in diff,(j['name'],diff)
  assert o['hydrofusion_reference_recipe']=='persistence_with_physics_context_v1' and c['hydrofusion_reference_recipe']=='persistence_with_soil_feature_v1'
  assert c['train_end_x']==ends[j['arm']] and c['validation_end_x']==35063 and c['test_end_x']==35064 and c['epochs']==50 and c['random_seed']==j['seed'] and c['experiment_id']==j['name']
  assert c['hydrofusion_native_manifest_sha256']==sha(v4) and c['hydrofusion_native_manifest_path']==str(v4)
  assert c['hydrofusion_preissue_rain_sha256']==sha(DATA/'preissue_rain.csv')
  assert c['hydrofusion_development_only'] and c['mode']==j['family'] if 'mode' in c else True
  assert (PRIOR/'fits'/f"m2018_{j['arm']}_ffn_physical_forecast_s{j['seed']}/completion.json").exists()
 out['config_deltas_only_recipe_and_package_vs_matching_v11']=True
 for arm,tr,va in [('train2015',5693,20044),('train2015_2016',12197,13533)]:
  s=list(csv.DictReader((r/f'support_{arm}.csv').open()));seen=set()
  old={(z['split'],int(z['target_x'])):z['observed'] for z in csv.DictReader((PRIOR/f'support_{arm}.csv').open())}
  for z in s:
   x=float(z['target_x']);assert x.is_integer() and 0<x<=35063<SEAL and x not in seen;seen.add(x);assert math.isfinite(float(z['observed']));assert (z['split']=='train')==(x<=ends[arm])
   assert old[(z['split'],int(x))]==z['observed'],'v12 support observed differs from v11 support'
  assert sum(z['split']=='train' for z in s)==tr and sum(z['split']=='validation' for z in s)==va
 out['v12_supports_are_subsets_of_v11_with_identical_observed']=True
 out['status']='INDEPENDENT_PRELAUNCH_PASS';(r/'independent_prelaunch.json').open('x').write(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
if __name__=='__main__':main(sys.argv[1])
