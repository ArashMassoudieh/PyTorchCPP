#!/usr/bin/env python3
"""Independent TRAIN-only component identities and NONDEPLOYABLE oracle bound.
The per-row oracle uses the TRAIN target to bound a proposed rain-only remedy.
It is not a model, achieved score, forecast skill, or promotion candidate.
"""
import argparse,csv,json,math,statistics,hashlib
from decimal import Decimal
from pathlib import Path

def summarize(y,p):
    return {'nse':1-math.fsum((a-b)**2 for a,b in zip(y,p))/((len(y)-1)*statistics.variance(y)),'r_squared':statistics.correlation(y,p)**2 if statistics.pstdev(p)>0 else None,'pbias_percent':100*math.fsum(b-a for a,b in zip(y,p))/math.fsum(y)}
def analyze(rows):
    y=[r['observed'] for r in rows];dry=[r['dry_next'] for r in rows];held=[r['held_next'] for r in rows];assert all(a<=b+1e-12 for a,b in zip(dry,held));projected=[max(lo,min(hi,value)) for value,lo,hi in zip(y,dry,held)]
    over=math.fsum(max(0,lo-value)**2 for value,lo in zip(y,dry));under=math.fsum(max(0,value-hi)**2 for value,hi in zip(y,held));floor=math.fsum((a-b)**2 for a,b in zip(y,projected));assert math.isclose(floor,over+under,rel_tol=1e-12,abs_tol=1e-12)
    return {'held':summarize(y,held),'dry':summarize(y,dry),'anchored':summarize(y,[r['anchored_next'] for r in rows]),'persistence':summarize(y,[r['origin_q'] for r in rows]),'NONDEPLOYABLE_ORACLE_fixed_state_rain_envelope':{'label':'USES_TARGET_Q_PER_ROW_ONLY_A_TRAIN_BOUND_NOT_FORECAST_SKILL','optimistic_nse_upper_bound':summarize(y,projected)['nse'],'unavoidable_sse':floor,'storage_excess_sse':over,'unreachable_peak_sse':under,'rain_only_cannot_reach_point70_on_this_TRAIN_support':summarize(y,projected)['nse']<.7},'NONDEPLOYABLE_ORACLE_unbounded_nonnegative_rain_fixed_state':{'label':'USES_TARGET_Q_PER_ROW_ONLY_A_TRAIN_BOUND_NOT_FORECAST_SKILL','optimistic_nse_upper_bound':1-over/((len(y)-1)*statistics.variance(y)),'assumption':'Allow any nonnegative future effective rain, but keep observed stored state and reservoir parameters fixed; output cannot fall below dry forecast.'},'rows':len(rows)}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('csv',type=Path);ap.add_argument('physical_train',type=Path);ap.add_argument('hybrid_train',type=Path);ap.add_argument('config',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();rows=[];prior=-1
    with a.csv.open() as f:
        for z in csv.DictReader(f):
            t=Decimal(z['target_x']);assert t.is_finite() and t==t.to_integral_value();x=int(t);assert prior<x<=6551;prior=x;r={k:float(v) for k,v in z.items()};assert all(math.isfinite(v) and v>=-1e-12 for k,v in r.items());r['target_x']=x;rows.append(r)
    assert len(rows)==4178
    c=json.loads(a.config.read_text());k=c['storage_coeff'];s=c['lambda_decay'];fraction=c['runoff_coeff'];gain=c['forcing_gain']
    coeff=gain*(fraction*(1-(-math.expm1(-k))/k)+(1-fraction)*(1-(-math.expm1(-s))/s))
    with a.physical_train.open() as f:physical={int(z['target_x']):z for z in csv.DictReader(f)}
    with a.hybrid_train.open() as f:hybrid={int(z['target_x']):z for z in csv.DictReader(f)}
    assert {r['target_x'] for r in rows}==set(physical)==set(hybrid)
    for r in rows:
        x=r['target_x'];p=physical[x];h=hybrid[x];assert r['observed']==float(p['observed'])==float(h['observed']);assert math.isclose(r['held_next'],float(p['predicted']),rel_tol=1e-12,abs_tol=1e-12);assert math.isclose(r['anchored_next'],float(h['reference']),rel_tol=1e-12,abs_tol=1e-12);expected=coeff*max(0,r['available_rate']-r['pet_at_origin']);assert math.isclose(r['held_next']-r['dry_next'],expected,rel_tol=1e-10,abs_tol=1e-12)
    result=analyze(rows);result.update(status='TRAIN_COMPONENT_DIAGNOSTIC_INDEPENDENTLY_VERIFIED',neural_fits=0,parameter_fits=0,validation_rows=0,sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.csv,a.physical_train,a.hybrid_train,a.config]})
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
