#!/usr/bin/env python3
"""Fixed six-fit paired three-seed hybrid physics-feature reference contrast."""
import argparse,csv,json,math,os,shutil,statistics,subprocess,hashlib,zipfile
from pathlib import Path
from run_one_year_inner_reliability import support,scores
from run_hydrofusion_six_fit_screen import bounded_fit,digest,write_new,directory_bytes
from run_hydrofusion_preissue_screen import LIMITS
from build_hydrofusion_frozen import inventory
HERE=Path(__file__).resolve().parent
FAMILIES=['ffn_physical_forecast','lstm_physical_forecast']
ENV=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='',MALLOC_ARENA_MAX='2')
def verify(p):
 assert p['limits']==LIMITS and len(p['jobs'])==6 and p['max_neural_fits']==6 and len(p['controls'])==6
 assert {(j['family'],j['seed']) for j in p['controls']}=={(f,s) for f in FAMILIES for s in [42,43,44]}
 for name,h in p['pins'].items():assert digest(name)==h,name
 for j in p['jobs']:
  c=json.loads(Path(j['config']).read_text());assert c['hydrofusion_context_recipe']=='anchored25' and c['hydrofusion_hidden_dropout']==0. and c['hydrofusion_reference_recipe']=='persistence_with_physics_context_v1' and c['hydrofusion_objective']=='shared_log_flow_mse_v3' and c['random_seed']==j['seed'] and c['train_end_x']==4343 and c['validation_end_x']==6551 and c['epochs']==50 and c['hidden_layers']=='32' and c['weight_decay']==0 and c['optimizer']=='adamw'
def prepare(a):
 r=a.root;r.mkdir(exist_ok=False);accepted=json.loads(a.preflight.read_text());pre=json.loads((a.preflight.parent/'plan.json').read_text());assert accepted['status']=='PASS' and accepted['reference_rejections']==2 and digest(a.binary)==pre['binary_sha'] and digest(a.verifier)==pre['verifier_sha'];parent=json.loads((a.parent/'screen_plan.json').read_text());assert (a.parent/'finalization_completion.json').exists()
 for name,h in parent['pins'].items():assert digest(name)==h
 for name in ['executables','configs','provenance']:(r/name).mkdir()
 for src,name in [(a.binary,'HydroBatch'),(a.verifier,'verifier')]:shutil.copy2(src,r/'executables'/name)
 shutil.copy2(a.parent/'support.csv',r/'support.csv');assert {k:len(v) for k,v in support(r).items()}=={'train':2131,'validation':2023};dispatch=HERE.parents[2]/'build-hf-state-reference-20261128'/('physics_feature_'+hashlib.sha256(str(r).encode()).hexdigest()[:12]);dispatch.mkdir(exist_ok=False);jobs=[];controls=[]
 for family in FAMILIES:
  control=next(j for j in parent['reuse'] if j['family']==family);receipt=Path(control['fit'])/'completion.json';assert digest(receipt)==control['receipt_sha'];controls.append(dict(family=family,fit=control['fit'],name=control['name'],receipt_sha=digest(receipt),seed=42))
  original=next(j for j in parent['neural_jobs'] if j['family']==family and j['seed']==43);base=json.loads(Path(original['config']).read_text())
  for seed in [42,43,44]:
   name='physics_feature_'+family+'_s'+str(seed);c=dict(base,experiment_id=name,random_seed=seed,hydrofusion_context_recipe='anchored25',hydrofusion_hidden_dropout=0.,hydrofusion_reference_recipe='persistence_with_physics_context_v1');cfg=dispatch/(name+'.json');write_new(cfg,c);batch=cfg.with_suffix('.batch');batch.write_text(f'{family} {cfg.name}\n');shutil.copy2(cfg,r/'configs'/cfg.name);shutil.copy2(batch,r/'configs'/batch.name);jobs.append(dict(name=name,family=family,seed=seed,config=str(cfg),batch=str(batch)))
 for j in parent['neural_jobs']:
  if j['family'] in FAMILIES and j['seed'] in [43,44]:
   fit=a.parent/'fits'/j['name'];receipt=fit/'completion.json';controls.append(dict(family=j['family'],fit=str(fit),name=j['name'],receipt_sha=digest(receipt),seed=j['seed']))
 sources=inventory(HERE.parents[2])
 with zipfile.ZipFile(r/'provenance/source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
  for name,h in sources.items():
   raw=(HERE.parents[2]/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==h;z.writestr(name,raw)
 paths=[x for d in ['executables','configs','provenance'] for x in (r/d).rglob('*') if x.is_file()]+[r/'support.csv',Path(__file__),a.preflight]+[Path(j[k]) for j in jobs for k in ['config','batch']];pins=dict(parent['pins']);pins.update({str(x):digest(x) for x in paths});pins.update({str(Path(j['fit'])/'completion.json'):j['receipt_sha'] for j in controls})
 plan=dict(schema='HybridPhysicsFeatureSixFit-v1',authorization='Human explicit goahead tofindsolution; bounded output-reference-only three-seed physics-feature hybrid comparison',hypothesis='Exact origin-Q reference with unchanged anchored physical inputs versus archived gated reference; same common loss and three matched seeds',jobs=jobs,controls=controls,limits=LIMITS,max_neural_fits=6,fixed_fits=6,conditional_fits_max=0,conditional_rule='Allsix fixed before launch; no adaptive expansion',gates={'minimum_positive_seeds':2,'minimum_seed_nse_max_drop':.02,'nse_gain':.02,'r_squared_gain':.01,'mae_max_ratio':1.02,'high_flow_max_ratio':1.02,'absolute_pbias_increase_points':2},binary=str(r/'executables/HydroBatch'),verifier=str(r/'executables/verifier'),pins=pins,no_retries=True,no_expansion=True,outer_validation_rows=0,test_rows=0,scope='Original2015TRAIN innerfold only; no paper1yr/10yr claim');write_new(r/'screen_plan.json',plan);verify(plan);print('PREPARED6fixed physics-feature fits with6archivedpairedcontrols')
def launch(a):
 r=a.root;p=json.loads((r/'screen_plan.json').read_text());verify(p);assert (r/'independent_prelaunch.json').exists();write_new(r/'launch_claim.json',dict(plan_sha=digest(r/'screen_plan.json'),max_neural_fits=6,no_retry=True));(r/'fits').mkdir();data=support(r);v=sorted(data['train'].values());t=.9*(len(v)-1);i=int(t);q90=v[i]+(v[i+1]-v[i])*(t-i);done=[];decisions=[]
 def fit(j):
  verify(p);root=r/'fits'/j['name'];root.mkdir();write_new(root/'launch_claim.json',dict(config_sha=digest(j['config']),charged_fit=1));print('START',j['name'],flush=True);receipt=bounded_fit([p['binary'],j['batch'],str(root/'bundles')],root,ENV,LIMITS);bundle=root/'bundles'/j['name'];history=list(csv.DictReader((bundle/'training_history.csv').open()));losses=[float(z['validation_loss']) for z in history];assert len(history)==50 and all(math.isfinite(v) for v in losses) and [i for i,z in enumerate(history) if z['selected_checkpoint']=='1']==[min(range(50),key=lambda i:losses[i])]
  with (root/'fresh_reload.log').open('x') as f:subprocess.run([p['verifier'],str(bundle),str(root/'validation_predictions.csv')],stdout=f,stderr=subprocess.STDOUT,env=ENV,check=True,timeout=1800)
  m=scores(root/'validation_predictions.csv',j['family'],data['validation'],q90);scores(bundle/'predictions.csv',j['family'],data['validation'],q90);assert directory_bytes(root)<LIMITS['artifact_bytes_per_fit'];receipt.update(score=m,sha256={str(x.relative_to(root)):digest(x) for x in root.rglob('*') if x.is_file()});write_new(root/'completion.json',receipt);done.append(dict(name=j['name'],family=j['family'],seed=j['seed'],score=m));print('VERIFIED',j['name'],json.dumps(m),flush=True);return m
 try:
  baselines=[]
  for control in p['controls']:
   old=Path(control['fit']);assert digest(old/'completion.json')==control['receipt_sha'];b=scores(old/'validation_predictions.csv',control['family'],data['validation'],q90);baselines.append(dict(family=control['family'],seed=control['seed'],score=b))
  assert len(baselines)==6
  for j in p['jobs']:fit(j)
  for family in FAMILIES:
   base=[x for x in baselines if x['family']==family];cand=[x for x in done if x['family']==family];assert sorted(x['seed'] for x in base)==sorted(x['seed'] for x in cand)==[42,43,44]
   avg=lambda rows,key:statistics.mean(x['score'][key] for x in rows)
   g=p['gates'];positive=sum(next(x['score']['nse'] for x in cand if x['seed']==b['seed'])>b['score']['nse'] for b in base)
   checks=dict(nse=avg(cand,'nse')>=avg(base,'nse')+g['nse_gain'],r_squared=avg(cand,'r_squared')>=avg(base,'r_squared')+g['r_squared_gain'],mae=avg(cand,'mae')<=avg(base,'mae')*g['mae_max_ratio'],high_flow=avg(cand,'high_flow_rmse')<=avg(base,'high_flow_rmse')*g['high_flow_max_ratio'],bias=statistics.mean(abs(x['score']['pbias_percent']) for x in cand)<=statistics.mean(abs(x['score']['pbias_percent']) for x in base)+g['absolute_pbias_increase_points'],positive_seeds=positive>=g['minimum_positive_seeds'],minimum_seed_nse=min(x['score']['nse'] for x in cand)>=min(x['score']['nse'] for x in base)-g['minimum_seed_nse_max_drop'])
   decisions.append(dict(family=family,checks=checks,qualified=all(checks.values()),positive_seeds=positive,baseline_mean={k:avg(base,k) for k in ['nse','r_squared','mae','high_flow_rmse']},candidate_mean={k:avg(cand,k) for k in ['nse','r_squared','mae','high_flow_rmse']}))
  write_new(r/'screen_completion.json',dict(plan_sha=digest(r/'screen_plan.json'),completed=done,baselines=baselines,decisions=decisions,charged_fits=6,unused_conditional_fits=0,outer_validation_rows=0,test_rows=0,no_retries=True))
 except BaseException as e:write_new(r/'screen_failure.json',dict(error=repr(e),completed=done,no_retry=True));raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--launch',action='store_true')
 for name in ['parent','binary','verifier','preflight']:ap.add_argument('--'+name,type=Path)
 a=ap.parse_args();launch(a) if a.launch else prepare(a)
