#!/usr/bin/env python3
"""Two frozen small causal OLS benchmarks inside former2015TRAIN only.
Research mechanism benchmarks, not replacements for any of the five methods.
No optimization on Oct-Dec, no future inputs, no neural fits or parameter sweep.
"""
import argparse,csv,json,math,hashlib,statistics
from pathlib import Path
from decimal import Decimal
import numpy as np
EPOCH=1420070400

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def integer(s):
    x=Decimal(s)
    if not x.is_finite() or x!=x.to_integral_value():raise ValueError('Invalid identity')
    return int(x)
def features(origin,q,rain,mode):
    if not 1<=origin<6551:raise ValueError('Origin outside declared training prefix')
    if mode=='ar1_rain':v=[q[origin],rain[origin]]
    elif mode=='ar2_rain_trend':v=[q[origin],q[origin-1],rain[origin],rain[origin-1]]
    else:raise ValueError('Unknown frozen feature model')
    if not all(math.isfinite(x) and x>=0 for x in v):raise ValueError('Invalid available feature')
    return v

def fit(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float);mean=x.mean(0);scale=x.std(0)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or np.any(scale<=0):raise ValueError('Degenerate fit')
    a=np.column_stack([np.ones(len(x)),(x-mean)/scale]);w,_,rank,_=np.linalg.lstsq(a,y,rcond=None)
    if rank!=a.shape[1] or not np.all(np.isfinite(w)):raise ValueError('Rank/finite gate')
    return mean,scale,w

def predict(model,x):
    mean,scale,w=model;return np.maximum(0,np.column_stack([np.ones(len(x)),(np.asarray(x)-mean)/scale])@w)
def score(y,p):
    y=list(map(float,y));p=list(map(float,p));sse=math.fsum((a-b)**2 for a,b in zip(y,p));return {'nse':1-sse/((len(y)-1)*statistics.variance(y)),'r_squared':statistics.correlation(y,p)**2 if statistics.pstdev(p)>0 else None,'mae':statistics.mean(abs(a-b) for a,b in zip(y,p)),'pbias_percent':100*math.fsum(b-a for a,b in zip(y,p))/math.fsum(y)}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('data_root',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();r=a.data_root;meta=json.loads((r/'native/native_input_manifest.json').read_text());assert meta['target_cutoff_x']==meta['end_interval_x_exclusive']==6551;native=r/'native/intervals.csv';assert sha(native)==meta['interval_csv_sha256'];weather=r/'weather/preissue_rain.csv';source=r/'support.csv';a.output.mkdir(exist_ok=False)
    (a.output/'plan.json').write_text(json.dumps({'parameter_fits':2,'neural_fits':0,'models':['ar1_rain','ar2_rain_trend'],'train_target_max_x':4343,'inner_validation_max_x':6551,'outer_validation_rows':0,'no_retries_or_expansion':True,'role':'Fixed causal low-capacity mechanism benchmarks; not replacement PINN/hybrid or achieved paper goal','pins':{str(p):sha(p) for p in [Path(__file__),r/'native/native_input_manifest.json',native,weather,source]}},indent=2)+'\n')
    q={};factor=3600000/meta['catchment_area_m2'];previous=0
    with native.open() as f:
        for z in csv.DictReader(f):
            epoch=integer(z['epoch_seconds']);delta=epoch-EPOCH;assert delta>=0 and delta%3600==0;x=delta//3600+1;assert x==previous+1 and x<=6551;previous=x
            if z['discharge_valid']=='1' and z['native']=='1' and z['interpolated']=='0' and float(z['native_coverage'])>=meta['minimum_native_coverage']:
                value=float(z['q_m3_s']);assert math.isfinite(value) and value>=0;q[x]=value*factor
    rain={};expected=1
    with weather.open() as f:
        for z in csv.DictReader(f):
            x=integer(z['target_x']);origin=integer(z['origin_x']);assert x==expected<=6551 and origin==x-1;expected+=1
            if z['usable']=='1':
                assert integer(z['valid_seconds'])==EPOCH+origin*3600-600 and integer(z['valid_seconds'])<=integer(z['release_proxy_seconds'])<=integer(z['issue_seconds'])==EPOCH+origin*3600
                value=float(z['rate_mm_h']);assert math.isfinite(value) and value>=0;rain[origin]=value
    split={'train':[],'validation':[]};truth={}
    with source.open() as f:
        for z in csv.DictReader(f):
            x=integer(z['target_x']);s=z['split'];assert s in split and (0<x<=4343 if s=='train' else 4343<x<=6551);y=float(z['observed']);assert math.isclose(y,q[x],rel_tol=1e-12,abs_tol=1e-12) and math.isclose(float(z['persistence']),q[x-1],rel_tol=1e-12,abs_tol=1e-12);split[s].append(x);truth[x]=y
    assert len(split['train'])==2131 and len(split['validation'])==2023;results=[]
    for mode in ['ar1_rain','ar2_rain_trend']:
        tr=split['train'];va=split['validation'];xt=[features(x-1,q,rain,mode) for x in tr];xv=[features(x-1,q,rain,mode) for x in va];model=fit(xt,[truth[x] for x in tr]);train_pred=predict(model,xt);val_pred=predict(model,xv)
        # A future-value mutation may alter the supervised label, never a feature.
        for x in [tr[0],tr[len(tr)//2],tr[-1]]:
            modified=dict(q);modified[x]=1e99;future_rain=dict(rain);future_rain[x]=1e99;assert features(x-1,modified,future_rain,mode)==features(x-1,q,rain,mode)
        artifact={'feature_mean_train_only':model[0].tolist(),'feature_scale_train_only':model[1].tolist(),'standardized_linear_coefficients':model[2].tolist(),'nonnegative_output_clip':True};(a.output/(mode+'_model.json')).write_text(json.dumps(artifact,indent=2)+'\n')
        # Real persisted model reload reproduces predictions before results are accepted.
        loaded=json.loads((a.output/(mode+'_model.json')).read_text());reload=(np.array(loaded['feature_mean_train_only']),np.array(loaded['feature_scale_train_only']),np.array(loaded['standardized_linear_coefficients']));assert np.array_equal(val_pred,predict(reload,xv))
        with (a.output/(mode+'_predictions.csv')).open('x') as f:
            w=csv.writer(f);w.writerow(['split','target_x','observed','predicted'])
            for label,ids,preds in [('train',tr,train_pred),('validation',va,val_pred)]:
                for x,p in zip(ids,preds):w.writerow([label,x,format(truth[x],'.17g'),format(float(p),'.17g')])
        result={'model':mode,'train':score([truth[x] for x in tr],train_pred),'inner_validation':score([truth[x] for x in va],val_pred),'future_feature_mutation_checks':3,'reload_prediction_difference':0};results.append(result);print(result,flush=True)
    (a.output/'completion.json').write_text(json.dumps({'status':'TWO_LINEAR_CAUSAL_BENCHMARKS_COMPLETE','parameter_fits':2,'neural_fits':0,'outer_validation_rows':0,'test_rows':0,'results':results,'no_method_substitution':True},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
