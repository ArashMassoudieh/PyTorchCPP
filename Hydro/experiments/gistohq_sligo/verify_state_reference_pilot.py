#!/usr/bin/env python3
"""Independent raw-row/hash/gate review. No training, saved verifier reruns or test access."""
import csv,json,math,hashlib,argparse
from decimal import Decimal
from pathlib import Path

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def integer(token):
    x=Decimal(token)
    if not x.is_finite() or x!=x.to_integral_value():raise ValueError('Noninteger identity')
    return int(x)
def nonnegative(token):
    x=float(token)
    if not math.isfinite(x) or x<0:raise ValueError('Invalid value')
    return x

def read(path,family,truth):
    out={};previous=-1
    with path.open() as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=['approach','index','split','x','observed','predicted','residual']:raise ValueError('Prediction schema')
        for n,z in enumerate(reader):
            x=integer(z['x'])
            if not 17543<x<=26303 or x<=previous or x not in truth or z['split']!='validation' or z['approach']!=family or integer(z['index'])!=n:raise ValueError('Identity/scope mismatch')
            previous=x;y=nonnegative(z['observed']);pred=nonnegative(z['predicted']);res=float(z['residual'])
            if y!=truth[x] or not math.isfinite(res) or not math.isclose(res,pred-y,rel_tol=1e-9,abs_tol=1e-12):raise ValueError('Truth/residual mismatch')
            out[x]=(y,pred)
    if set(out)!=set(truth):raise ValueError('Eligible support mismatch')
    return out

def scores(rows,q90):
    pairs=list(rows.values());y=[x[0] for x in pairs];p=[x[1] for x in pairs];n=len(y);my=math.fsum(y)/n;mp=math.fsum(p)/n
    sy=math.fsum((x-my)**2 for x in y);sp=math.fsum((x-mp)**2 for x in p);cov=math.fsum((a-my)*(b-mp) for a,b in pairs);sse=math.fsum((b-a)**2 for a,b in pairs);high=[(a,b) for a,b in pairs if a>q90]
    if sy<=0 or not high:raise ValueError('Undefined observed score/support')
    return {'nse':1-sse/sy,'r_squared':cov*cov/(sy*sp) if sp>0 else None,'mae':math.fsum(abs(b-a) for a,b in pairs)/n,'pbias_percent':100*math.fsum(b-a for a,b in pairs)/math.fsum(y),'high_flow_rmse':math.sqrt(math.fsum((b-a)**2 for a,b in high)/len(high)),'rows':n}

def review(root):
    plan=json.loads((root/'screen_plan.json').read_text());claim=json.loads((root/'launch_claim.json').read_text());complete=json.loads((root/'screen_completion.json').read_text());assert claim['plan_sha256']==sha(root/'screen_plan.json')==complete['plan_sha256']
    for path,h in plan['pins'].items():assert sha(Path(path))==h,path
    truth={};train=[];seen=set()
    for z in csv.DictReader((root/'support.csv').open()):
        x=integer(z['target_x']);s=z['split'];assert (s,x) not in seen;seen.add((s,x))
        if s=='train':assert 0<x<=17543;train.append(nonnegative(z['observed']))
        else:assert s=='validation' and 17543<x<=26303;truth[x]=nonnegative(z['observed'])
    assert len(train)==13072 and len(truth)==7112
    train.sort();f=.9*(len(train)-1);i=int(f);q90=train[i]+(train[i+1]-train[i])*(f-i);result=[]
    for j in plan['jobs']:
        fit=root/'fits'/j['name'];receipt=json.loads((fit/'completion.json').read_text())
        for name,h in receipt['sha256'].items():assert sha(fit/name)==h,name
        log=(fit/'fresh_reload.log').read_text();assert 'PASS all_validation_rows=7112' in log and 'production_target_free_checks=12' in log
        bundle=fit/'bundles'/j['name'];a=read(fit/'validation_predictions.csv',j['family'],truth);b=read(bundle/'predictions.csv',j['family'],truth)
        assert all(abs(a[x][1]-b[x][1])<=1e-5+1e-5*abs(b[x][1]) for x in truth)
        history=list(csv.DictReader((bundle/'training_history.csv').open()));loss=[float(z['validation_loss']) for z in history];assert len(history)==50 and [integer(z['epoch']) for z in history]==list(range(1,51));assert all(math.isfinite(x) for x in loss);assert [i for i,z in enumerate(history) if z['selected_checkpoint']=='1']==[min(range(50),key=lambda i:loss[i])]
        candidate=scores(a,q90);control=scores(read(Path(j['control_predictions']),j['family'],truth),q90)
        for key in ['nse','r_squared','mae','pbias_percent','high_flow_rmse']:
            assert (candidate[key] is None and receipt['candidate'][key] is None) or (candidate[key] is not None and receipt['candidate'][key] is not None and math.isclose(candidate[key],receipt['candidate'][key],rel_tol=1e-10,abs_tol=1e-12)),key
        g=plan['gates'];checks={'nse':candidate['nse']>=control['nse']+g['nse_gain'],'r_squared':candidate['r_squared'] is not None and control['r_squared'] is not None and candidate['r_squared']>=control['r_squared']+g['r_squared_gain'],'mae':candidate['mae']<=control['mae']*g['mae_max_ratio'],'high_flow':candidate['high_flow_rmse']<=control['high_flow_rmse']*g['high_flow_max_ratio'],'bias':abs(candidate['pbias_percent'])<=abs(control['pbias_percent'])+g['absolute_pbias_increase_points']};assert checks==receipt['checks'];result.append({'family':j['family'],'candidate':candidate,'control':control,'checks':checks,'advanced':all(checks.values())})
    return {'status':'INDEPENDENTLY_VERIFIED_EXPLORATORY_VALIDATION','test_rows':0,'training_q90':q90,'results':result,'scope':'Two seed42 fits, reused2017validation, not one-year2015 or blind generalization.'}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();out=review(a.root)
    with a.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps(out,indent=2))
