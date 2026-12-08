#!/usr/bin/env python3
"""No-fit validation error attribution on individually completed, hash-verified jobs."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

EPOCH=datetime(2015,1,1,tzinfo=timezone.utc)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def diagnose(root,output):
    root,output=Path(root).resolve(strict=True),Path(output)
    if output.exists():raise FileExistsError('New diagnostic output required')
    plan=json.loads((root/'screen_plan.json').read_text())
    claim=json.loads((root/'launch_claim.json').read_text())
    if claim['plan_sha256']!=sha(root/'screen_plan.json') or plan['pins'][str(root/'support.csv')]!=sha(root/'support.csv'):raise ValueError('Frozen plan/support changed')
    train=[];truth={};persistence={}
    with (root/'support.csv').open() as f:
        for r in csv.DictReader(f):
            x=int(r['target_x']);s=r['split']
            if not 0<=x<77016 or s not in ('train','validation') or (s=='train' and x>17543) or (s=='validation' and not 17543<x<=26303):raise ValueError('Wrong development identity')
            q=float(r['observed'])
            if not math.isfinite(q) or q<0:raise ValueError('Invalid Q')
            if s=='train':train.append(q)
            else:
                if x in truth:raise ValueError('Duplicate validation identity')
                truth[x]=q;persistence[x]=float(r['persistence'])
    if len(train)!=14369 or len(truth)!=8476:raise ValueError('Support changed')
    train.sort();pos=(len(train)-1)*.9;i=int(pos);q90=train[i]+(train[min(i+1,len(train)-1)]-train[i])*(pos-i)
    mu=statistics.mean(truth.values());sst=sum((v-mu)**2 for v in truth.values())
    # Freeze events from observed validation threshold crossings, not prediction errors.
    events=[]
    for x in sorted(truth):
        if truth[x]<q90:continue
        if not events or x!=events[-1][-1]+1:events.append([])
        events[-1].append(x)
    models={}
    for job in plan['jobs']:
        fit=root/'fits'/job['name'];receipt=fit/'completion.json'
        if not receipt.exists():continue
        rec=json.loads(receipt.read_text())
        for file,h in rec['sha256'].items():
            if sha(fit/file)!=h:raise ValueError('Completed artifact changed')
        pred={}
        with (fit/'validation_predictions.csv').open() as f:
            for r in csv.DictReader(f):
                token=float(r['x'])
                if not math.isfinite(token) or not token.is_integer() or r['split']!='validation' or not 17543<token<=26303:raise ValueError('Invalid prediction identity before Q')
                x=int(token)
                if x in pred or x not in truth or float(r['observed'])!=truth[x]:raise ValueError('Unmatched support')
                p=float(r['predicted'])
                if not math.isfinite(p) or p<0:raise ValueError('Invalid prediction')
                pred[x]=p
        if set(pred)!=set(truth):raise ValueError('Incomplete validation')
        errors={x:pred[x]-truth[x] for x in truth};sse=sum(e*e for e in errors.values())
        attribution=[]
        for event in events:
            peak=max(event,key=lambda x:truth[x]);pp=max(event,key=lambda x:pred[x])
            attribution.append(dict(start_x=event[0],end_x=event[-1],peak_x=peak,
                peak_utc=(EPOCH+timedelta(hours=peak)).isoformat(),hours=len(event),
                sse=sum(errors[x]**2 for x in event),observed_peak=truth[peak],
                predicted_at_observed_peak=pred[peak],predicted_peak_within_high_flow_run=pred[pp],
                peak_lag_hours_within_high_flow_run=pp-peak))
        high=sum(a['sse'] for a in attribution)
        other=sum(e*e for x,e in errors.items() if truth[x]<q90)
        if not math.isclose(high+other,sse,rel_tol=1e-12,abs_tol=1e-12):raise ValueError('SSE partition failed')
        monthly={}
        for x in truth:
            month=(EPOCH+timedelta(hours=x)).strftime('%Y-%m');m=monthly.setdefault(month,dict(n=0,sse=0.,observed_sum=0.,signed_error_sum=0.))
            m['n']+=1;m['sse']+=errors[x]**2;m['observed_sum']+=truth[x];m['signed_error_sum']+=errors[x]
        if not math.isclose(sum(v['sse'] for v in monthly.values()),sse,rel_tol=1e-12,abs_tol=1e-12):raise ValueError('Monthly SSE partition failed')
        models[job['name']]=dict(nse=1-sse/sst,sse=sse,
            squared_pearson_r2=statistics.correlation(list(truth.values()),[pred[x] for x in truth])**2 if statistics.pstdev(pred.values()) else None,
            fraction_sse_high_flow=high/sse if sse else 0,
            required_sse_reduction_for_nse_070=max(0.,1-.3*sst/sse) if sse else 0,
            required_sse_reduction_for_nse_080=max(0.,1-.2*sst/sse) if sse else 0,
            top_events_by_observed_peak=sorted(attribution,key=lambda a:a['observed_peak'],reverse=True)[:10],
            monthly=monthly,completion_sha256=sha(receipt))
    if not models:raise ValueError('No individually verified completed fit')
    report=dict(schema='HydroFusionContextValidationEventAudit-v1',plan_sha256=sha(root/'screen_plan.json'),support_sha256=sha(root/'support.csv'),
                models=models,training_q90=q90,high_flow_runs=len(events),test_scores=0,new_fits=0,
                limitations=['Reused validation evidence, not an independent test.','Peak lag is restricted to each observed high-flow run, not full storm/recession timing.','Only individually completed hash-verified jobs are included; absent jobs are not assumed failed.'])
    with output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:{x:v[x] for x in ['nse','fraction_sse_high_flow','required_sse_reduction_for_nse_080']} for k,v in models.items()},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('campaign',type=Path);p.add_argument('new_output',type=Path)
    a=p.parse_args();diagnose(a.campaign,a.new_output)
