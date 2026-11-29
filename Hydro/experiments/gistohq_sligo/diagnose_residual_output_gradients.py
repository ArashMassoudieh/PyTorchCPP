#!/usr/bin/env python3
"""Frozen TRAIN CSV diagnostic: objective derivatives w.r.t. standardized output.
Not parameter gradients, causality proof, or a fitting/selection procedure.
"""
import csv,hashlib,json,math,argparse
from pathlib import Path

def derivatives(delta,required,reference,observed,qref,target_scale,flow_scale):
    z=math.log1p(reference/qref)+delta
    raw=qref*math.expm1(z);q=max(0.,raw)
    log_error=(delta-required)/target_scale
    log_term=.5*log_error**2
    flow_term=.5*((q-observed)/flow_scale)**2
    glog=log_error
    gflow=(q-observed)*(q+qref)*target_scale/(flow_scale**2) if raw>=0 else 0.
    return log_term,flow_term,glog,gflow

def analyze(csv_path,bundle):
    config=json.loads((bundle/'experiment_config.json').read_text())
    assert config['hydrofusion_objective']=='log_flow_mse_v2'
    qref=float(dict(line.split('=',1) for line in (bundle/'hydrofusion_metadata.txt').read_text().splitlines())['q_ref'])
    scales=list(csv.DictReader((bundle/'scalers.csv').open()));target=[z for z in scales if z['kind']=='target'];assert len(target)==1
    scale=float(target[0]['scale']);assert math.isfinite(scale) and scale>0
    rows=[];previous=-1
    for z in csv.DictReader(csv_path.open()):
        token=z['target_x'];x=float(token)
        assert math.isfinite(x) and x.is_integer() and previous<x<=int(config['train_end_x'])<77016
        previous=int(x)
        vals={k:float(z[k]) for k in ['observed','reference','learned_log_delta','required_log_delta']}
        assert all(math.isfinite(v) for v in vals.values()) and vals['observed']>=0 and vals['reference']>=0
        rows.append(vals)
    assert rows
    mean=math.fsum(z['observed'] for z in rows)/len(rows)
    flow_scale=math.sqrt(math.fsum((z['observed']-mean)**2 for z in rows)/len(rows));flow_scale=1. if flow_scale<1e-12 else flow_scale
    q90=.08029380368969798
    out={}
    for label,subset in [('all',rows),('high',[z for z in rows if z['observed']>q90]),('remaining',[z for z in rows if z['observed']<=q90])]:
        v=[derivatives(z['learned_log_delta'],z['required_log_delta'],z['reference'],z['observed'],qref,scale,flow_scale) for z in subset]
        out[label]={'n':len(v),'log_loss_sum':math.fsum(x[0] for x in v),'flow_loss_sum':math.fsum(x[1] for x in v),'abs_log_output_derivative_sum':math.fsum(abs(x[2]) for x in v),'abs_flow_output_derivative_sum':math.fsum(abs(x[3]) for x in v),'abs_combined_output_derivative_sum':math.fsum(abs(x[2]+x[3]) for x in v),'signed_combined_output_derivative_sum':math.fsum(x[2]+x[3] for x in v),'positive_combined_rows':sum(x[2]+x[3]>0 for x in v),'negative_combined_rows':sum(x[2]+x[3]<0 for x in v),'opposing_output_derivatives':sum(x[2]*x[3]<0 for x in v)}
    out['provenance']={'csv_sha256':hashlib.sha256(csv_path.read_bytes()).hexdigest(),'config_sha256':hashlib.sha256((bundle/'experiment_config.json').read_bytes()).hexdigest(),'scalers_sha256':hashlib.sha256((bundle/'scalers.csv').read_bytes()).hexdigest(),'qref':qref,'target_scale':scale,'flow_scale_recomputed_from_eligible_train_csv':flow_scale,'limitation':'Analytical output-space derivatives from exported float values, not parameter-gradient attribution; no fitting or held-out selection.'}
    return out
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('csv',type=Path);a.add_argument('bundle',type=Path);a.add_argument('output',type=Path);v=a.parse_args()
    result=analyze(v.csv,v.bundle)
    with v.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
