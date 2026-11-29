#!/usr/bin/env python3
"""One predeclared, parameter-free causal reliability gate, inner TRAIN only.
Gate derives from current observed-versus-model flow, never target error.
No neural fits or parameter fitting, no internal/outer validation selection.
"""
import argparse,csv,json,math,statistics,hashlib
from pathlib import Path
from decimal import Decimal

def reliability_reference(origin_q,current_model,next_model,qref):
    if not all(math.isfinite(v) and v>=0 for v in [origin_q,current_model,next_model]) or not math.isfinite(qref) or qref<=0:raise ValueError('Invalid causal gate input')
    weight=(qref+min(origin_q,current_model))/(qref+max(origin_q,current_model))
    result=max(0.,origin_q+weight*(next_model-current_model))
    if not math.isfinite(result):raise ValueError('Derived gate overflow')
    return result,weight

def main():
    ap=argparse.ArgumentParser();ap.add_argument('components',type=Path);ap.add_argument('inner_root',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();a.output.mkdir(exist_ok=False);bundle=a.inner_root/'fits/inner_ffn_physical_forecast_wd0/bundles/inner_ffn_physical_forecast_wd0';metadata=bundle/'hydrofusion_metadata.txt';meta=dict(s.split('=',1) for s in metadata.read_text().splitlines());qref=float(meta['q_ref']);pins=[a.components,metadata,a.inner_root/'support.csv',Path(__file__)];(a.output/'plan.json').write_text(json.dumps({'fits':0,'parameter_fits':0,'support':'Jan-Jun2015innerTRAINonly,maxx4343','formula':'w=(qref+min(Qorigin,Qphysical_current))/(qref+max(Qorigin,Qphysical_current)); ref=max(0,Qorigin+w*(Qphysical_next-Qphysical_current))','selection':'One fixed formula, no gamma/grid/target-conditioned gate','pins':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in pins}},indent=2)+'\n');truth={}
    with (a.inner_root/'support.csv').open() as f:
        for z in csv.DictReader(f):
            x=int(z['target_x'])
            if x<=4343:assert z['split']=='train';truth[x]=float(z['observed'])
    assert len(truth)==2131;positive=[y for y in truth.values() if y>0];assert math.isclose(statistics.median(positive),qref,rel_tol=1e-12,abs_tol=1e-12)
    records=[]
    with a.components.open() as f:
        for z in csv.DictReader(f):
            t=Decimal(z['target_x']);assert t.is_finite() and t==t.to_integral_value();x=int(t)
            if x>4343:continue
            assert x in truth;y=float(z['observed']);assert y==truth[x];origin=float(z['origin_q']);current=float(z['current_physical']);next_=float(z['held_next']);candidate,w=reliability_reference(origin,current,next_,qref);records.append((x,y,float(z['anchored_next']),candidate,origin,w))
    assert len(records)==len(truth)
    report={}
    for key,index in [('old_anchored',2),('reliability_gated',3),('persistence',4)]:
        y=[r[1] for r in records];p=[r[index] for r in records];required=[math.log1p(v/qref)-math.log1p(b/qref) for v,b in zip(y,p)];sse=math.fsum((v-b)**2 for v,b in zip(y,p));report[key]={'nse':1-sse/((len(y)-1)*statistics.variance(y)),'r_squared':statistics.correlation(y,p)**2 if statistics.pstdev(p)>0 else None,'mae':statistics.mean(abs(v-b) for v,b in zip(y,p)),'required_log_residual_std':statistics.pstdev(required)}
    with (a.output/'references.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['target_x','observed','old_anchored','reliability_gated','persistence','causal_gate_weight']);w.writerows(records)
    result={'status':'FIXED_GATE_INNER_TRAIN_DIAGNOSIS','rows':len(records),'neural_fits':0,'parameter_fits':0,'validation_rows':0,'qref_recomputed_from_innerTRAIN':qref,'results':report,'limitation':'Training-only reference hypothesis, not trained hybrid forecast skill or a replacement physical baseline.'}
    with (a.output/'completion.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(result)
if __name__=='__main__':main()
