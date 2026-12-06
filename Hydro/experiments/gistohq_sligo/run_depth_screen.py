#!/usr/bin/env python3
"""Depth / regularisation / history screen for the four neural HydroFusion families (user-approved 2026-12-05:
"Go ahead and try all, train all, and get back me with real results").

  d1  SEARCH: arm train2015_2018 (x<=35064), evaluated on 2019 only (stage-s1 package, validation_end 43824).
      Per family: CANDIDATES configs x 2 seeds, 100 epochs, last checkpoint saved, per-epoch 2019 validation loss recorded.
      Selection uses the per-epoch 2019 validation loss curve only (min over epochs, mean of the 2 seeds); 2019 is never part of the
      final comparison window. The winner's epoch count is the mean argmin epoch (prospective early stopping; no test peeking).
  d2  CONFIRM: each family's winner (epochs = chosen epoch) x seeds 42,43,44 x arms train2015_2018 and train2015_2020 on the full package
      (evaluation through x=77014); scored on the identical common 2021..x=77014 rows as the closed full stage.

Architecture options exist only for development-only neural rain recipes (validateForecastConfig); single-layer defaults are unchanged.
Every fit is followed by the 1-thread fresh-reload verifier (exact scaler equality), as in the closed stages. Several fits run in
parallel, each pinned to its own 2 CPUs. No retries; a failed job stops that job's result from counting and is recorded.
  run_depth_screen.py ROOT --stage d1|d2 [--workers N] [--smoke]
"""
import argparse,csv,json,math,os,random,shutil,statistics,subprocess,sys,threading,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from run_multi_year_2023_full_stage import BASE,CLOSED,NEURAL,ARMS,STAGES,PHYS,stage_paths,digest,write_new,bounded_fit,LIMITS,metrics,integer,directory_bytes,ENV
REPO=Path(__file__).resolve().parents[3]
BIN=REPO/'build-depth-20261205/HydroBatchSoilV12'
VER=BASE/'results/hydrofusion_depth_screen_20261205/executables/verifier_depth'
SEEDS_D1=[42,43]
HIST={'base':('0,1,3,6,12,23',24),'mid':('0,1,3,6,12,24,48',49),'long':('0,1,3,6,12,24,48,95',96)}
LAM=dict(wall_seconds_per_fit=6*3600,rss_bytes=16*1024**3,threads=2,gpu=False,artifact_bytes_per_fit=600000000,epochs=0)
LIM=dict(LIMITS,**LAM)
def candidates(family):
 """Deterministic random search; candidate 0 = control (current recipe), candidate 1 = ASM-paper-like (3 layers, width 24, strong dropout, low lr)."""
 rnd=random.Random(20261205+sum(map(ord,family)));ffn=family.startswith('ffn')
 out=[dict(depth=1,width=32,dropout=0.0,lr=1e-3,hist='base'),dict(depth=3,width=24,dropout=0.5,lr=3e-4,hist='mid' if ffn else 'base')]
 seen={tuple(sorted(c.items())) for c in out}
 while len(out)<8:
  c=dict(depth=rnd.choice([1,2,3]),width=rnd.choice([24,32,48,64] if ffn else [24,32,48]),dropout=rnd.choice([0.0,0.1,0.3,0.5]),lr=rnd.choice([1e-4,3e-4,1e-3]),
         hist=rnd.choice(['base','mid','long'] if ffn else ['base','mid']))
  k=tuple(sorted(c.items()))
  if k not in seen:seen.add(k);out.append(c)
 return out
def cid(c):return f"d{c['depth']}w{c['width']}p{int(c['dropout']*10)}lr{c['lr']:.0e}h{c['hist']}".replace('-0','m').replace('+','')
def make_config(family,seed,arm,stage,cand,epochs,name):
 st,DATA,PK=stage_paths(stage);VAL=st['validation_end'];base=json.loads((CLOSED/'configs'/f'train2015_eval2016_{family}_s{seed}.json').read_text())
 hashes=dict(hydrofusion_native_manifest_sha256=digest(PK['manifest']),hydrofusion_preissue_rain_sha256=digest(PK['rain']),hydrofusion_preissue_rain_provenance_sha256=digest(PK['provenance']))
 c=dict(base,experiment_id=name,train_end_x=ARMS[arm],validation_end_x=VAL,test_end_x=VAL+1,**hashes)
 c['hydrofusion_native_manifest_path']=str(PK['manifest']);c['hydrofusion_preissue_rain_path']=str(PK['rain'])
 params=json.loads((DATA/f'physical_TRAIN_selected_{arm}.json').read_text());assert params['train_end_x']==ARMS[arm]
 if family in ['ffn_physical_forecast','lstm_physical_forecast']:c.update({k:params[k] for k in PHYS})
 hist,seq=HIST[cand['hist']];ffn=family.startswith('ffn')
 c.pop('hidden_layers_csv',None);c.update(hidden_layers=','.join([str(cand['width'])]*cand['depth']),hydrofusion_hidden_dropout=cand['dropout'],learning_rate=cand['lr'],epochs=epochs,
          lstm_sequence_length=seq,hydrofusion_history_hours=hist if ffn else '0',hydrofusion_checkpoint_selection='fixed_last_epoch_v1')
 assert c['hydrofusion_development_only'] and not c['shuffle_training']
 return c
def job_list(stage,spec):
 jobs=[]
 for fam in NEURAL:
  if stage=='d1':
   for i,cand in enumerate(candidates(fam)):
    for s in SEEDS_D1:jobs.append(dict(family=fam,seed=s,arm='train2015_2018',stage='s1',cand=cand,cand_index=i,epochs=spec['epochs'],name=f'dp1_{fam}_c{i}_{cid(cand)}_s{s}'))
  else:
   w=spec['winners'][fam]
   for arm in ['train2015_2018','train2015_2020']:
    for s in [42,43,44]:jobs.append(dict(family=fam,seed=s,arm=arm,stage='full',cand=w['cand'],cand_index=w['cand_index'],epochs=w['epochs'],name=f'dp2_{arm}_{fam}_s{s}'))
 return jobs
def run_job(j,root,cpus,smoke):
 os.sched_setaffinity(0,set(cpus))
 fit=root/'fits'/j['name']
 if (fit/'completion.json').exists():return json.loads((fit/'completion.json').read_text())
 fit.mkdir(parents=True,exist_ok=False)
 cfg=make_config(j['family'],j['seed'],j['arm'],j['stage'],j['cand'],2 if smoke else j['epochs'],j['name'])
 disp=REPO/'build-depth-20261205/dispatch'/root.name;disp.mkdir(parents=True,exist_ok=True)  # HydroBatch locates the repo root from the batch path
 path=disp/(j['name']+'.json');write_new(path,cfg);batch=disp/(j['name']+'.batch');batch.write_text(f"{j['family']} {path.name}\n");shutil.copy2(path,fit/'config.json');shutil.copy2(batch,fit/'job.batch')
 t=time.monotonic();rec=bounded_fit([str(BIN),str(batch),str(fit/'bundles')],fit,ENV,LIM);bundle=fit/'bundles'/j['name']
 hist=list(csv.DictReader((bundle/'training_history.csv').open()))
 bc=json.loads((bundle/'experiment_config.json').read_text())  # guard: the loader must have applied the requested architecture
 assert bc['hidden_layers']==cfg['hidden_layers'] and bc['learning_rate']==cfg['learning_rate'] and bc['hydrofusion_hidden_dropout']==cfg['hydrofusion_hidden_dropout'] and bc['hydrofusion_history_hours']==cfg['hydrofusion_history_hours'] and bc['lstm_sequence_length']==cfg['lstm_sequence_length'],'bundle config differs from requested'
 with (fit/'fresh_reload.log').open('x') as f:subprocess.run([str(VER),str(bundle),str(fit/'validation_predictions.csv')],stdout=f,stderr=subprocess.STDOUT,env=ENV,check=True,timeout=7200)
 truth={};preds={}
 for z in csv.DictReader((fit/'validation_predictions.csv').open()):
  x=integer(z['x']);assert z['split']=='validation' and x not in preds;preds[x]=float(z['predicted']);truth[x]=float(z['observed']);assert math.isfinite(preds[x]) and preds[x]>=0
 xs=sorted(preds);y=[truth[x] for x in xs];p=[preds[x] for x in xs];m=metrics(y,p,sorted(y)[int(.9*len(y))]);m['r_squared']=statistics.correlation(y,p)**2 if statistics.pstdev(p)>0 else None
 vl=[float(h['validation_loss']) for h in hist]
 out=dict(j,wall=time.monotonic()-t,rows=len(xs),score=m,val_loss=vl,min_val_loss=min(vl),argmin_epoch=1+vl.index(min(vl)),final_val_loss=vl[-1],peak_rss=rec.get('peak_sampled_rss_bytes'))
 write_new(fit/'completion.json',out);return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--stage',choices=['d1','d2'],required=True);ap.add_argument('--workers',type=int,default=8);ap.add_argument('--smoke',action='store_true');ap.add_argument('--epochs',type=int,default=100);a=ap.parse_args()
 root=a.root;root.mkdir(parents=True,exist_ok=True);spec_path=root/'spec.json'
 if a.stage=='d1':spec=dict(epochs=a.epochs,seeds=SEEDS_D1,candidates={f:candidates(f) for f in NEURAL},bin_sha=digest(BIN),verifier_sha=digest(VER))
 else:
  d1=json.loads((root.parent/'d1/selection.json').read_text());spec=dict(winners=d1['winners'],bin_sha=digest(BIN),verifier_sha=digest(VER))
 if not spec_path.exists():spec_path.write_text(json.dumps(spec,indent=1))
 jobs=job_list(a.stage,spec)
 if a.smoke:
  seen=set();keep=[]
  for j in jobs:
   k=(j['family'],j['cand']['depth'],j['cand']['hist'],j['cand']['dropout']>0)
   if j['seed']==42 and k not in seen:seen.add(k);keep.append(j)
  jobs=keep
 print(len(jobs),'jobs',flush=True)
 ncpu=sorted(os.sched_getaffinity(0));slots=[ncpu[2*i:2*i+2] for i in range(min(a.workers,len(ncpu)//2))];lock=threading.Lock();free=list(range(len(slots)));results=[];failed=[]
 def work(j):
  with lock:k=free.pop()
  try:return run_job(j,root,slots[k],a.smoke)
  finally:
   with lock:free.append(k)
 with ThreadPoolExecutor(len(slots)) as ex:
  futs={ex.submit(work,j):j for j in jobs}
  for f in as_completed(futs):
   j=futs[f]
   try:r=f.result();results.append(r);print('DONE',j['name'],'NSE %.3f'%r['score']['nse'],'min_val %.4f@%d'%(r['min_val_loss'],r['argmin_epoch']),'%.0fs'%r['wall'],flush=True)
   except BaseException as e:failed.append(dict(name=j['name'],error=repr(e)));print('FAIL',j['name'],repr(e),flush=True)
 (root/('results_smoke.json' if a.smoke else 'results.json')).write_text(json.dumps(dict(results=results,failed=failed),indent=1));print('FINISHED',len(results),'ok',len(failed),'failed')
if __name__=='__main__':main()
