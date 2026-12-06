#!/usr/bin/env python3
"""Resume a stopped multi-year 2023 stage after a verifier-harness fault (no retraining of any completed fit).

Context (s2, 2026-12-03): the first train2015_2020 fit trained normally but the fresh-reload verifier (torch intra-op threads=2)
recomputed the training flow-scale / target-scaler with a different parallel reduction order than training (threads=1) once the
training set exceeded torch's ~32k-element reduction grain, giving a 2.9e-11 difference and a deterministic exact-equality FAIL.
The same bundle passes with bit-exact predictions (max_abs=0) when the verifier uses 1 thread. Exact scaler equality is KEPT.
This script: re-verifies the already-trained bundle with the 1-thread verifier (no retraining), then runs the remaining jobs of
screen_plan.json in plan order with the same bounded_fit/limits/scoring as the original runner, using executables/verifier_1thread.
Pinned plan files are untouched; the new verifier and this addendum are pinned in resume_addendum.json.
"""
import argparse,csv,json,math,shutil,statistics,subprocess
from pathlib import Path
from run_multi_year_2023_training_methods import check,read_support,stage_paths,ENV,LIMITS,bounded_fit,digest,write_new,directory_bytes,metrics,integer

def main():
 ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);a=ap.parse_args();r=a.root.resolve(strict=True)
 p=json.loads((r/'screen_plan.json').read_text());check(p);add=json.loads((r/'resume_addendum.json').read_text())
 verifier=r/'executables/verifier_1thread';assert digest(verifier)==add['verifier_1thread_sha256'] and digest(r/'screen_plan.json')==add['plan_sha256']
 assert (r/'screen_failure.json').exists() and not (r/'screen_completion.json').exists()
 prior=json.loads((r/'screen_failure.json').read_text())['completed'];assert len(prior)==add['prior_completed']==13
 st,_,_=stage_paths(p['stage']);arms=st['arms'];VAL=st['validation_end']
 write_new(r/'resume_claim.json',dict(addendum_sha=digest(r/'resume_addendum.json'),plan_sha=digest(r/'screen_plan.json'),prior_completed=len(prior)))
 data={arm:read_support(r/f'support_{arm}.csv',arm,VAL,p['arms'][arm]) for arm in arms};q90={}
 for arm in arms:
  v=sorted(data[arm]['train'].values());t=.9*(len(v)-1);i=int(t);q90[arm]=v[i]+(v[i+1]-v[i])*(t-i)
 done=list(prior);have={d['name'] for d in done}
 for d in prior:assert (r/'fits'/d['name']/'completion.json').exists()
 try:
  for j in p['jobs']:
   if j['name'] in have:continue
   check(p);fit=r/'fits'/j['name'];bundle=fit/'bundles'/j['name']
   if fit.exists():
    assert j['name']==add['reverify_job'] and not (fit/'validation_predictions.csv').exists() and not (fit/'completion.json').exists()
    (fit/'fresh_reload.log').rename(fit/'fresh_reload_FAILED_2thread_verifier.log')
    receipt=dict(training_receipt='not captured: original runner aborted at verification; training.log retained',training_log_sha256=digest(fit/'training.log'),reverified_without_retraining=True)
    print('REVERIFY',j['name'],flush=True)
   else:
    fit.mkdir();write_new(fit/'launch_claim.json',dict(config_sha=digest(j['config']),neural_fit=j['neural']));print('START',j['name'],flush=True)
    receipt=bounded_fit([p['binary'],j['batch'],str(fit/'bundles')],fit,ENV,LIMITS)
   if j['neural']:
    history=list(csv.DictReader((bundle/'training_history.csv').open()));assert len(history)==50 and [k for k,z in enumerate(history) if z['selected_checkpoint']=='1']==[49]
   with (fit/'fresh_reload.log').open('x') as f:subprocess.run([str(verifier),str(bundle),str(fit/'validation_predictions.csv')],stdout=f,stderr=subprocess.STDOUT,env=ENV,check=True,timeout=3600)
   truth=data[j['arm']]['validation'];seen=set();y=[];pred=[]
   for z in csv.DictReader((fit/'validation_predictions.csv').open()):
    x=integer(z['x']);assert x in truth and x not in seen and z['split']=='validation' and z['approach']==j['family'];seen.add(x);v=float(z['observed']);o=float(z['predicted']);assert v==truth[x] and math.isfinite(o) and o>=0;y.append(v);pred.append(o)
   assert seen==set(truth);m=metrics(y,pred,q90[j['arm']]);m['r_squared']=statistics.correlation(y,pred)**2 if statistics.pstdev(pred)>0 else None
   assert directory_bytes(fit)<LIMITS['artifact_bytes_per_fit'];receipt.update(score=m,verifier='verifier_1thread',sha256={str(f.relative_to(fit)):digest(f) for f in fit.rglob('*') if f.is_file()});write_new(fit/'completion.json',receipt)
   done.append(dict(name=j['name'],arm=j['arm'],family=j['family'],seed=j['seed'],score=m));print('VERIFIED',json.dumps(done[-1]),flush=True)
  write_new(r/'screen_completion.json',dict(plan_sha=digest(r/'screen_plan.json'),completed=done,new_neural_fits=p['new_neural_fits'],physical_evaluations=p['physical_evaluations'],no_expansion=True,resumed=True,addendum_sha=digest(r/'resume_addendum.json')))
 except BaseException as e:write_new(r/'resume_failure.json',dict(error=repr(e),completed=done,no_retry=True));raise
if __name__=='__main__':main()
