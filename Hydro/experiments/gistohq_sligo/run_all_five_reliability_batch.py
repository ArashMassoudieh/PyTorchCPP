#!/usr/bin/env python3
"""Finite matched all-five inner-development batch; never promises target skill."""
import argparse,csv,hashlib,json,math,os,shutil,statistics,subprocess,zipfile
from pathlib import Path
from run_one_year_inner_reliability import support,scores
from run_hydrofusion_six_fit_screen import bounded_fit,digest,write_new,directory_bytes
from run_hydrofusion_preissue_screen import LIMITS
from prepare_hydrofusion_search_slice import prepare as crop
from build_hydrofusion_frozen import inventory
HERE=Path(__file__).resolve().parent
NEURAL=['ffn_causal_forecast','lstm_hydrofusion','ffn_physical_forecast','lstm_physical_forecast']
ENV=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='',MALLOC_ARENA_MAX='2')
def verify(p):
 assert p['limits']==LIMITS and len(p['neural_jobs'])==10 and len(p['reuse'])==2 and p['physical_fit_calls']==321
 for name,h in p['pins'].items():assert digest(name)==h,name
 assert {(j['family'],j['seed']) for j in p['neural_jobs']+p['reuse']}=={(f,s) for f in NEURAL for s in [42,43,44]}
 for j in p['neural_jobs']:
  c=json.loads(Path(j['config']).read_text());expected=dict(random_seed=j['seed'],epochs=50,hidden_layers='32',optimizer='adamw',weight_decay=0.,hydrofusion_objective='shared_log_flow_mse_v3',hydrofusion_reference_recipe='reliability_anchor_v1' if 'physical' in j['family'] else 'legacy_reference_v1',train_end_x=4343,validation_end_x=6551,test_end_x=17544,hydrofusion_development_only=True)
  assert all(c[k]==v for k,v in expected.items())
def prepare(a):
 r=a.root;r.mkdir(exist_ok=False);parent=json.loads((a.parent/'screen_plan.json').read_text());previous=json.loads((a.reliability/'screen_plan.json').read_text());accepted=json.loads((a.reliability/'independent_final_check.json').read_text());assert accepted['fits']==4
 for old in [parent,previous]:
  for name,h in old['pins'].items():assert digest(name)==h
 for d in ['executables','configs','provenance','physical_train']:(r/d).mkdir()
 for src,name in [(Path(previous['binary']),'HydroBatch'),(Path(previous['verifier']),'verifier'),(a.calibrator,'calibrator')]:shutil.copy2(src,r/'executables'/name)
 shutil.copy2(a.parent/'support.csv',r/'support.csv');data=support(r);assert {k:len(v) for k,v in data.items()}=={'train':2131,'validation':2023}
 dispatch=HERE.parents[2]/'build-hf-state-reference-20261128'/('all_five_'+hashlib.sha256(str(r).encode()).hexdigest()[:12]);dispatch.mkdir(exist_ok=False);jobs=[];reuse=[]
 def config_job(c,name,family,seed):
  c=dict(c,experiment_id=name);cfg=dispatch/(name+'.json');write_new(cfg,c);batch=dispatch/(name+'.batch');batch.write_text(f'{family} {cfg.name}\n');shutil.copy2(cfg,r/'configs'/cfg.name);shutil.copy2(batch,r/'configs'/batch.name);return dict(name=name,family=family,seed=seed,config=str(cfg),batch=str(batch))
 for family in NEURAL:
  old=next(j for j in parent['jobs'] if j['family']==family and j['decay']==0);base=json.loads(Path(old['config']).read_text());base.update(hydrofusion_objective='shared_log_flow_mse_v3',hydrofusion_reference_recipe='reliability_anchor_v1' if 'physical' in family else 'legacy_reference_v1')
  for seed in [42,43,44]:
   if 'physical' in family and seed==42:
    j=next(j for j in previous['jobs'] if j['family']==family and j['reference']=='reliability_anchor_v1');fit=a.reliability/'fits'/j['name'];receipt=json.loads((fit/'completion.json').read_text())
    for name,h in receipt['sha256'].items():assert digest(fit/name)==h
    reuse.append(dict(name=j['name'],family=family,seed=seed,fit=str(fit),receipt_sha=digest(fit/'completion.json')));continue
   c=dict(base,random_seed=seed);jobs.append(config_job(c,'allfive_'+family+'_s'+str(seed),family,seed))
 # Original free-running physical structure retained, TRAIN-only parameter fit.
 phys=json.loads((a.original/'configs/y1_pinn_causal_forecast_h32_s42.json').read_text());base=json.loads(Path(parent['jobs'][0]['config']).read_text())
 for k,v in base.items():
  if k in ['train_end_x','validation_end_x','test_end_x'] or k.startswith('hydrofusion_native_manifest') or k.startswith('hydrofusion_preissue_rain_path') or k.startswith('hydrofusion_preissue_rain_sha') or k.startswith('hydrofusion_preissue_rain_provenance'):phys[k]=v
 phys.update(epochs=50,hydrofusion_reference_recipe='legacy_reference_v1');physical=config_job(phys,'allfive_physical_baseline','pinn_causal_forecast',42)
 manifest=crop(Path(phys['hydrofusion_native_manifest_path']),r/'physical_train/native',4343)
 weather=r/'physical_train/rain.csv'
 with Path(phys['hydrofusion_preissue_rain_path']).open() as inp,weather.open('x') as out:
  out.write(next(inp))
  for line in inp:
   target=int(line.partition(',')[0])
   if target>4343:break
   out.write(line)
 truth=r/'physical_train/support.csv'
 with truth.open('x') as f:
  f.write('target_x,observed\n')
  for x,y in data['train'].items():f.write(f'{x},{y:.17g}\n')
 sources=inventory(HERE.parents[2])
 with zipfile.ZipFile(r/'provenance/source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
  for name,h in sources.items():
   raw=(HERE.parents[2]/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==h;z.writestr(name,raw)
 paths=[f for d in ['executables','configs','provenance','physical_train'] for f in (r/d).rglob('*') if f.is_file()]+[Path(__file__),r/'support.csv']+[Path(j[k]) for j in jobs+[physical] for k in ['config','batch']]
 pins=dict(parent['pins']);pins.update(previous['pins']);pins.update({str(f):digest(f) for f in paths});pins.update({str(Path(j['fit'])/'completion.json'):j['receipt_sha'] for j in reuse})
 plan=dict(schema='AllFiveReliabilityInnerBatch-v1',authorization='User explicitly requested all-five batch based on current findings',neural_jobs=jobs,reuse=reuse,physical=physical,physical_train_manifest=str(manifest),physical_train_weather=str(weather),physical_train_support=str(truth),physical_fit_calls=321,physical_fit_iterations=40,physical_fit_bounds={'fast':[.01,2.],'slow':[.001,1.],'fraction':[.05,.95],'gain':[.05,2.]},physical_fit_objective='TRAIN discharge SSE only',binary=str(r/'executables/HydroBatch'),verifier=str(r/'executables/verifier'),calibrator=str(r/'executables/calibrator'),dispatch=str(dispatch),limits=LIMITS,goals={'nse':.70,'r_squared':.70,'stretch':.80},pins=pins,no_retries=True,no_automatic_expansion=True,outer_validation_rows=0,test_rows=0,limitations=['Original2015TRAIN innerfold only; not final1yr/10yr','Seed42hybrids reused rather than refitted','No posthoc bias correction or fixed ranking','Purephysical uses original state equations, no observed-Q assimilation'])
 write_new(r/'screen_plan.json',plan);verify(plan);print('PREPARED:10new neural fits,2reused,1TRAINphysical calibration,2physical evaluations')
def launch(a):
 r=a.root;p=json.loads((r/'screen_plan.json').read_text());verify(p);assert (r/'independent_prelaunch.json').exists();write_new(r/'launch_claim.json',dict(plan_sha256=digest(r/'screen_plan.json'),new_neural_fits=10,reused_neural_fits=2,physical_parameter_fits=1,no_retries=True));data=support(r);v=sorted(data['train'].values());t=.9*(len(v)-1);i=int(t);q90=v[i]+(v[i+1]-v[i])*(t-i);(r/'fits').mkdir();done=[]
 def run(j,kind):
  fit=r/'fits'/j['name'];fit.mkdir();write_new(fit/'launch_claim.json',dict(kind=kind,config_sha256=digest(j['config'])));print('START',j['name'],flush=True);receipt=bounded_fit([p['binary'],j['batch'],str(fit/'bundles')],fit,ENV,LIMITS);bundle=fit/'bundles'/j['name']
  with (fit/'fresh_reload.log').open('x') as f:subprocess.run([p['verifier'],str(bundle),str(fit/'validation_predictions.csv')],check=True,stdout=f,stderr=subprocess.STDOUT,env=ENV,timeout=1800)
  m=scores(fit/'validation_predictions.csv',j['family'],data['validation'],q90);scores(bundle/'predictions.csv',j['family'],data['validation'],q90);assert directory_bytes(fit)<LIMITS['artifact_bytes_per_fit'];receipt.update(score=m,sha256={str(f.relative_to(fit)):digest(f) for f in fit.rglob('*') if f.is_file()});write_new(fit/'completion.json',receipt);row=dict(name=j['name'],family=j['family'],seed=j['seed'],kind=kind,score=m);done.append(row);print('VERIFIED',json.dumps(row),flush=True)
 try:
  verify(p)
  with (r/'physical_train/calibration.log').open('x') as f:subprocess.run([p['calibrator'],p['physical']['config'],p['physical_train_manifest'],p['physical_train_weather'],p['physical_train_support'],str(r/'physical_train/selected.json')],stdout=f,stderr=subprocess.STDOUT,env=ENV,check=True,timeout=300)
  selected=json.loads((r/'physical_train/selected.json').read_text());assert selected['objective_calls']==321 and selected['selected_sse']<=selected['initial_sse'];run(p['physical'],'physical_baseline_evaluation')
  c=json.loads(Path(p['physical']['config']).read_text());c.update({k:selected[k] for k in ['storage_coeff','lambda_decay','runoff_coeff','forcing_gain']});name='allfive_physical_train_calibrated';c['experiment_id']=name;cfg=Path(p['dispatch'])/(name+'.json');write_new(cfg,c);batch=cfg.with_suffix('.batch');batch.write_text(f'pinn_causal_forecast {cfg.name}\n');write_new(r/'physical_train/selected_config_binding.json',dict(selected_sha=digest(r/'physical_train/selected.json'),config_sha=digest(cfg),batch_sha=digest(batch),source_plan_sha=digest(r/'screen_plan.json')));run(dict(name=name,family='pinn_causal_forecast',seed=42,config=str(cfg),batch=str(batch)),'physical_TRAIN_calibrated')
  for j in p['reuse']:
   fit=Path(j['fit']);assert digest(fit/'completion.json')==j['receipt_sha'];m=scores(fit/'validation_predictions.csv',j['family'],data['validation'],q90);done.append(dict(name=j['name'],family=j['family'],seed=j['seed'],kind='reused_verified',score=m))
  for j in p['neural_jobs']:verify(p);run(j,'new_neural_fit')
  summary=[]
  for family in NEURAL:
   rows=[z for z in done if z['family']==family];assert len(rows)==3;summary.append(dict(family=family,mean_nse=statistics.mean(z['score']['nse'] for z in rows),mean_r_squared=statistics.mean(z['score']['r_squared'] for z in rows),all_seeds_practical=all(z['score']['nse']>.7 and z['score']['r_squared']>.7 for z in rows),all_seeds_stretch=all(z['score']['nse']>.8 and z['score']['r_squared']>.8 for z in rows)))
  write_new(r/'screen_completion.json',dict(plan_sha256=digest(r/'screen_plan.json'),completed=done,summary=summary,outer_validation_rows=0,test_rows=0,no_automatic_expansion=True))
 except BaseException as e:write_new(r/'screen_failure.json',dict(error=repr(e),completed=done,no_retry=True));raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--launch',action='store_true')
 for name in ['parent','reliability','original','calibrator']:ap.add_argument('--'+name,type=Path)
 a=ap.parse_args();launch(a) if a.launch else prepare(a)
