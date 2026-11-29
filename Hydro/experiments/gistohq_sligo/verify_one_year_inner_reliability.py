#!/usr/bin/env python3
"""Independent raw score, support, receipt and prospective gate review; zero fits."""
import argparse,csv,json,math,statistics,hashlib
from pathlib import Path
from decimal import Decimal

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def integer(s):
    x=Decimal(s)
    if not x.is_finite() or x!=x.to_integral_value():raise ValueError('Invalid identity')
    return int(x)
def raw(path,family,truth):
    rows={};previous=-1
    with path.open() as f:
        for i,z in enumerate(csv.DictReader(f)):
            x=integer(z['x']);assert x>previous and x in truth and z['split']=='validation' and z['approach']==family and integer(z['index'])==i;previous=x;y=float(z['observed']);p=float(z['predicted']);assert y==truth[x] and math.isfinite(p) and p>=0;rows[x]=(y,p)
    assert set(rows)==set(truth);return rows

def metrics(rows,q90):
    y=[v[0] for v in rows.values()];p=[v[1] for v in rows.values()];high=[(a,b) for a,b in rows.values() if a>q90];assert high
    sse=math.fsum((b-a)**2 for a,b in rows.values());return {'nse':1-sse/((len(y)-1)*statistics.variance(y)),'r_squared':statistics.correlation(y,p)**2 if statistics.pstdev(p)>0 else None,'mae':statistics.mean(abs(a-b) for a,b in rows.values()),'pbias_percent':100*math.fsum(b-a for a,b in rows.values())/math.fsum(y),'high_flow_rmse':math.sqrt(math.fsum((b-a)**2 for a,b in high)/len(high))}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();p=json.loads((a.root/'screen_plan.json').read_text());done=json.loads((a.root/'screen_completion.json').read_text());assert len(p['jobs'])==len(done['completed'])==4;assert done['plan_sha256']==sha(a.root/'screen_plan.json')==json.loads((a.root/'launch_claim.json').read_text())['plan_sha256']
    for name,h in p['pins'].items():assert sha(Path(name))==h
    truth={};train=[];seen=set()
    with (a.root/'support.csv').open() as f:
        for z in csv.DictReader(f):
            x=integer(z['target_x']);s=z['split'];assert (s,x) not in seen;seen.add((s,x));assert (0<x<=4343 if s=='train' else s=='validation' and 4343<x<=6551);y=float(z['observed']);assert math.isfinite(y) and y>=0
            if s=='train':train.append(y)
            else:truth[x]=y
    assert len(train)==2131 and len(truth)==2023;train.sort();t=.9*(len(train)-1);i=int(t);q90=train[i]+(train[i+1]-train[i])*(t-i);out=[]
    for j in p['jobs']:
        fit=a.root/'fits'/j['name'];receipt=json.loads((fit/'completion.json').read_text())
        for name,h in receipt['sha256'].items():assert sha(fit/name)==h
        log=(fit/'fresh_reload.log').read_text();assert 'PASS all_validation_rows=2023' in log and 'production_target_free_checks=12' in log
        model=raw(fit/'validation_predictions.csv',j['family'],truth);exported=raw(fit/'bundles'/j['name']/'predictions.csv',j['family'],truth);assert all(math.isclose(model[x][1],exported[x][1],rel_tol=1e-5,abs_tol=1e-5) for x in truth);m=metrics(model,q90)
        for key,v in m.items():assert (v is None and receipt['score'][key] is None) or math.isclose(v,receipt['score'][key],rel_tol=1e-10,abs_tol=1e-12)
        out.append(dict(family=j['family'],reference=j['reference'],score=m))
    decisions=[];g=p['gates']
    for f in sorted({j['family'] for j in p['jobs']}):
        b=next(z['score'] for z in out if z['family']==f and z['reference']=='legacy_reference_v1');c=next(z['score'] for z in out if z['family']==f and z['reference']=='reliability_anchor_v1');checks={'nse':c['nse']>=b['nse']+g['nse_gain'],'r_squared':c['r_squared'] is not None and b['r_squared'] is not None and c['r_squared']>=b['r_squared']+g['r_squared_gain'],'mae':c['mae']<=b['mae']*g['mae_max_ratio'],'high_flow':c['high_flow_rmse']<=b['high_flow_rmse']*g['high_flow_max_ratio'],'bias':abs(c['pbias_percent'])<=abs(b['pbias_percent'])+g['absolute_pbias_increase_points']};expected=next(z for z in done['decisions'] if z['family']==f);assert checks==expected['checks'] and all(checks.values())==expected['qualified'];decisions.append(dict(family=f,checks=checks,qualified=all(checks.values())))
    report={'status':'INDEPENDENTLY_VERIFIED_INNER_TRAINING_CONTRAST','fits':4,'outer_validation_rows':0,'test_rows':0,'q90_training_only':q90,'results':out,'decisions':decisions,'scope':'Jan-Jun2015TRAIN/Jul-Sep2015innerVAL, all formerTRAIN. Not final1year/10year or blind paper skill; no automatic expansion.'}
    with a.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
