#!/usr/bin/env python3
"""No-fit retrospective diagnosis of frozen campaigns; sealed identities rejected before Q parsing."""
import csv,json,math,statistics,hashlib,argparse,datetime
from pathlib import Path
from verify_one_year_inner_reliability import integer,raw,metrics
BASE=Path('/home/arash/Dropbox/HydroPINN paper')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def describe(v):
 v=sorted(v);q=lambda f:v[int(f*(len(v)-1))];return dict(n=len(v),mean=statistics.mean(v),std=statistics.pstdev(v),p50=q(.5),p90=q(.9),p99=q(.99),maximum=v[-1])
def diagnose(y,p,origin,q90):
 a=list(y.values());b=[p[x] for x in y];mean=statistics.mean(a);std=statistics.pstdev(a);sse=math.fsum((p[x]-y[x])**2 for x in y);sst=math.fsum((v-mean)**2 for v in a);persist=math.fsum((origin[x]-y[x])**2 for x in y);r=statistics.correlation(a,b);alpha=statistics.pstdev(b)/std;beta=(statistics.mean(b)-mean)/std;nse=1-sse/sst;parts=dict(correlation=1-r*r,amplitude=(alpha-r)**2,mean_bias=beta*beta);assert math.isclose(sum(parts.values()),1-nse,rel_tol=1e-9,abs_tol=1e-10)
 errors=sorted(((p[x]-y[x])**2,x) for x in y);high=[x for x in y if y[x]>q90];rising=[x for x in y if y[x]>origin[x]];falling=[x for x in y if y[x]<origin[x]]
 return dict(n=len(y),nse=nse,r_squared=r*r,correlation=r,amplitude_ratio=alpha,normalized_mean_bias=beta,nse_error_decomposition=parts,persistence_nse=1-persist/sst,skill_vs_persistence_sse=1-sse/persist,sse=sse,high_flow_count=len(high),high_flow_sse_fraction=math.fsum((p[x]-y[x])**2 for x in high)/sse,top10_hours_sse_fraction=math.fsum(z[0] for z in errors[-10:])/sse,rising_count=len(rising),rising_sse_fraction=math.fsum((p[x]-y[x])**2 for x in rising)/sse,falling_sse_fraction=math.fsum((p[x]-y[x])**2 for x in falling)/sse,top10_error_target_x=[z[1] for z in errors[-10:]])
def campaign(root):
 plan=json.loads((root/'screen_plan.json').read_text());done=json.loads((root/'screen_completion.json').read_text());assert len(done['completed'])==len(plan['jobs']);support={'train':{},'validation':{}}
 for z in csv.DictReader((root/'support.csv').open()):
  x=integer(z['target_x']);assert 0<x<77016;s=z['split'];assert s in support and x not in support[s];v=float(z['observed']);assert math.isfinite(v) and v>=0;support[s][x]=v
 first=json.loads(Path(plan['jobs'][0]['config']).read_text());m=Path(first['hydrofusion_native_manifest_path']);assert sha(m)==first['hydrofusion_native_manifest_sha256'];manifest=json.loads(m.read_text());assert manifest['end_interval_x_exclusive']<77016;path=m.parent/manifest['interval_csv'];assert sha(path)==manifest['interval_csv_sha256'];q={}
 for z in csv.DictReader(path.open()):
  t=integer(z['epoch_seconds']);x,rem=divmod(t-1420070400,3600);x+=1;assert rem==0 and 0<x<=manifest['end_interval_x_exclusive']<77016
  if z['discharge_valid']=='1':
   v=float(z['q_m3_s'])*3600000/manifest['catchment_area_m2'];assert math.isfinite(v) and v>=0;q[x]=v
 for values in support.values():
  for x,y in values.items():assert math.isclose(y,q[x],rel_tol=1e-12,abs_tol=1e-14)
 v=sorted(support['train'].values());t=.9*(len(v)-1);i=int(t);q90=v[i]+(v[i+1]-v[i])*(t-i);truth=support['validation'];origin={x:q[x-1] for x in truth};families={};histories=[]
 for j in plan['jobs']:
  fit=root/'fits'/j['name'];rows=raw(fit/'validation_predictions.csv',j['family'],truth);families.setdefault(j['family'],[]).append({x:rows[x][1] for x in truth})
  history=fit/'bundles'/j['name']/'training_history.csv'
  if history.exists():
   h=list(csv.DictReader(history.open()))
   if h:
    loss=[float(z['validation_loss']) for z in h];trainloss=[float(z['training_loss']) for z in h];histories.append(dict(name=j['name'],selected_epoch=[i+1 for i,z in enumerate(h) if z['selected_checkpoint']=='1'],min_logged_evaluation_loss_epoch=min(range(len(h)),key=lambda i:loss[i])+1,first_train_loss=trainloss[0],last_train_loss=trainloss[-1],first_evaluation_loss=loss[0],last_evaluation_loss=loss[-1],warning='Evaluation-loss minimum is diagnostic only; not an approved checkpoint-selection rule'))
 models=[]
 for f,ps in families.items():
  pred={x:statistics.mean(p[x] for p in ps) for x in truth};models.append(dict(family=f,diagnosis=diagnose(truth,pred,origin,q90)))
 eligible={}
 for s,ys in support.items():
  monthly={}
  for x,y in ys.items():
   month=datetime.datetime.fromtimestamp(1420070400+x*3600,datetime.timezone.utc).strftime('%Y-%m');monthly.setdefault(month,[]).append(y)
  eligible[s]={k:describe(v) for k,v in monthly.items()}
 return dict(root=str(root),plan_sha=sha(root/'screen_plan.json'),native_csv_sha=sha(path),support_sha=sha(root/'support.csv'),train=describe(support['train'].values()),evaluation=describe(truth.values()),training_q90=q90,persistence=diagnose(truth,origin,origin,q90),models=models,training_histories=histories,eligible_months=eligible,limitations=['All evaluation already reused; explanatory not confirmatory','Full-year and inner-fold scores have different training support, seasons and checkpoint policies; no single-factor causal attribution','No training, new observations or posthoc prediction correction'])
def main():
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(exist_ok=False);roots=['hydrofusion_physics_feature_hybrid_six_fit_20261129','hydrofusion_one_year_frozen_methods_20261129'];result=dict(scope='No-fit trajectory review, two frozen campaigns plus original baselines',campaigns=[campaign(BASE/'results'/r) for r in roots],script_sha=sha(__file__));(a.output/'trajectory_diagnostics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps([{k:c[k] for k in ['root','train','evaluation','persistence','models']} for c in result['campaigns']],indent=2))
if __name__=='__main__':main()
