#!/usr/bin/env python3
"""26-fit full-stage re-run of the closed recipe with ONLY the rain input replaced by the AORC hour-ending accumulation package
(data/hydrofusion_aorc_rain_full_20261206; build_aorc_rain_package.py). Everything else (configs, seeds, 50 epochs, last checkpoint, arms,
evaluation through x=77014, 1-thread fresh-reload verifier) is copied from the closed full stage. AORC is retrospective, so this is an
input-representation test, not an operational claim.   run_aorc_rain_full.py ROOT [--workers N] [--smoke]"""
import argparse,csv,json,math,os,shutil,statistics,subprocess,threading,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import run_depth_screen as D
from run_depth_screen import REPO,BIN,VER,LIM,ENV,digest,write_new,bounded_fit,metrics,integer
B=Path('/home/arash/Dropbox/HydroPINN paper');CL=B/'results/hydrofusion_multi_year_2023_full_20261204/configs';PK=B/'data/hydrofusion_aorc_rain_full_20261206'
def jobs():
 return [p.stem for p in sorted(CL.glob('m2023full_*.json'))]
def make_config(name,new):
 c=json.loads((CL/(name+'.json')).read_text());c['experiment_id']=new
 c.update(hydrofusion_preissue_rain_path=str(PK/'preissue_rain.csv'),hydrofusion_preissue_rain_sha256=digest(PK/'preissue_rain.csv'),hydrofusion_preissue_rain_provenance_sha256=digest(PK/'preissue_rain_provenance.json'))
 assert c['validation_end_x']==77014 and c['hydrofusion_preissue_rain_recipe']=='rate_hold_v1';return c
def run_job(name,root,cpus,smoke):
 os.sched_setaffinity(0,set(cpus));new=name.replace('m2023full_','aorc_');fit=root/'fits'/new
 if (fit/'completion.json').exists():return json.loads((fit/'completion.json').read_text())
 fit.mkdir(parents=True,exist_ok=False);cfg=make_config(name,new)
 if smoke:cfg['epochs']=2
 fam=next(f for f in ['ffn_causal_forecast','lstm_hydrofusion','ffn_physical_forecast','lstm_physical_forecast','pinn_causal_forecast'] if f in name)
 disp=REPO/'build-depth-20261205/dispatch'/root.name;disp.mkdir(parents=True,exist_ok=True);path=disp/(new+'.json');write_new(path,cfg);batch=disp/(new+'.batch');batch.write_text(f'{fam} {path.name}\n')
 shutil.copy2(path,fit/'config.json');shutil.copy2(batch,fit/'job.batch');t=time.monotonic();rec=bounded_fit([str(BIN),str(batch),str(fit/'bundles')],fit,ENV,LIM);bundle=fit/'bundles'/new
 bc=json.loads((bundle/'experiment_config.json').read_text());assert bc['hydrofusion_preissue_rain_sha256']==cfg['hydrofusion_preissue_rain_sha256']
 with (fit/'fresh_reload.log').open('x') as f:subprocess.run([str(VER),str(bundle),str(fit/'validation_predictions.csv')],stdout=f,stderr=subprocess.STDOUT,env=ENV,check=True,timeout=7200)
 preds={};truth={}
 for z in csv.DictReader((fit/'validation_predictions.csv').open()):
  x=integer(z['x']);assert z['split']=='validation' and x not in preds and x<=77014;preds[x]=float(z['predicted']);truth[x]=float(z['observed']);assert math.isfinite(preds[x]) and preds[x]>=0
 xs=sorted(preds);y=[truth[x] for x in xs];p=[preds[x] for x in xs];m=metrics(y,p,sorted(y)[int(.9*len(y))])
 out=dict(name=new,source=name,family=fam,wall=time.monotonic()-t,rows=len(xs),score=m);write_new(fit/'completion.json',out);return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--workers',type=int,default=8);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();root=a.root;root.mkdir(parents=True,exist_ok=True)
 J=jobs();J=[j for j in J if j.endswith('_s42')] if a.smoke else J;print(len(J),'jobs',flush=True)
 (root/'spec.json').write_text(json.dumps(dict(jobs=J,rain_sha=digest(PK/'preissue_rain.csv'),bin_sha=digest(BIN),verifier_sha=digest(VER)),indent=1)) if not (root/'spec.json').exists() else None
 ncpu=sorted(os.sched_getaffinity(0));slots=[ncpu[2*i:2*i+2] for i in range(min(a.workers,len(ncpu)//2))];lock=threading.Lock();free=list(range(len(slots)));res=[];fail=[]
 def work(j):
  with lock:k=free.pop()
  try:return run_job(j,root,slots[k],a.smoke)
  finally:
   with lock:free.append(k)
 with ThreadPoolExecutor(len(slots)) as ex:
  fs={ex.submit(work,j):j for j in J}
  for f in as_completed(fs):
   try:r=f.result();res.append(r);print('DONE',r['name'],'NSE %.3f'%r['score']['nse'],'%.0fs'%r['wall'],flush=True)
   except BaseException as e:fail.append(dict(name=fs[f],error=repr(e)));print('FAIL',fs[f],repr(e),flush=True)
 (root/('results_smoke.json' if a.smoke else 'results.json')).write_text(json.dumps(dict(results=res,failed=fail),indent=1));print('FINISHED',len(res),'ok',len(fail),'failed')
if __name__=='__main__':main()
