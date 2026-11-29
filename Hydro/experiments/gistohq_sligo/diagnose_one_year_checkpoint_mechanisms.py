#!/usr/bin/env python3
"""Saved first-year TRAIN mechanism diagnosis, fixed width32 across five families.
No fitting, validation-based choice, or reserved observations. Replays existing bundles.
"""
import argparse,csv,json,math,hashlib,os,subprocess,shutil
from decimal import Decimal
from pathlib import Path
FAMILIES=['ffn_causal_forecast','lstm_hydrofusion','ffn_physical_forecast','lstm_physical_forecast','pinn_causal_forecast']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def number(s):
    v=float(s)
    if not math.isfinite(v) or v<0:raise ValueError('Invalid domain')
    return v
def rows(path,cutoff):
    out=[];previous=-1
    with path.open() as stream:
        for z in csv.DictReader(stream):
            d=Decimal(z['target_x'])
            if not d.is_finite() or d!=d.to_integral_value():raise ValueError('Noninteger identity')
            x=int(d)
            if not previous<x<=cutoff<77016:raise ValueError('Non-TRAIN or unordered identity')
            previous=x;out.append({'x':x,**{k:number(z[k]) for k in ['observed','reference','predicted','origin_q']},'rain':number(z['preissue_rate'])})
    if not out:raise ValueError('Empty support')
    return out
def score(values,key):
    y=[v['observed'] for v in values];p=[v[key] for v in values];n=len(y);my=math.fsum(y)/n;mp=math.fsum(p)/n;sy=math.fsum((v-my)**2 for v in y);sp=math.fsum((v-mp)**2 for v in p);sse=math.fsum((a-b)**2 for a,b in zip(y,p));cov=math.fsum((a-my)*(b-mp) for a,b in zip(y,p))
    return {'rows':n,'nse':1-sse/sy if sy>0 else None,'r_squared':cov*cov/(sy*sp) if sy*sp>0 else None,'sse':sse,'mae':math.fsum(abs(a-b) for a,b in zip(y,p))/n,'pbias_percent':100*math.fsum(b-a for a,b in zip(y,p))/math.fsum(y) if sum(y)>0 else None}
def analyze(data):
    v=sorted(x['observed'] for x in data);t=.9*(len(v)-1);i=int(t);q90=v[i]+(v[min(i+1,len(v)-1)]-v[i])*(t-i)
    total=score(data,'predicted');out={'training_q90':q90,'checkpoint':total,'reference':score(data,'reference'),'persistence':score(data,'origin_q'),'partitions':{}}
    for label,predicate in [('high_flow',lambda x:x['observed']>q90),('remaining',lambda x:x['observed']<=q90),('rising',lambda x:x['observed']>x['origin_q']),('falling_or_flat',lambda x:x['observed']<=x['origin_q']),('rain_positive',lambda x:x['rain']>0),('rain_zero',lambda x:x['rain']==0)]:
        part=[x for x in data if predicate(x)]
        if part:
            s=score(part,'predicted');s['sse_fraction']=s['sse']/total['sse'] if total['sse'] else 0;out['partitions'][label]=s
    assert math.isclose(sum(out['partitions'][x]['sse'] for x in ['high_flow','remaining']),total['sse'],rel_tol=1e-12,abs_tol=1e-12)
    return out
def main():
    ap=argparse.ArgumentParser();ap.add_argument('binary',type=Path);ap.add_argument('prior',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();a.output.mkdir(exist_ok=False);shutil.copy2(a.binary,a.output/'extractor');jobs=[]
    for f in FAMILIES:
        name='y1_'+f+'_h32_s42';b=a.prior/'jobs'/name/'bundles'/name;c=json.loads((b/'experiment_config.json').read_text())
        if c['train_end_x']!=6551 or c['validation_end_x']!=8759 or c['epochs']!=200 or str(c['hidden_layers'])!='32':raise ValueError('Not frozen first-year width32 study')
        jobs.append({'family':f,'bundle':str(b),'artifact_manifest_sha':sha(b/'artifact_manifest.csv'),'config_sha':sha(b/'experiment_config.json')})
    (a.output/'plan.json').write_text(json.dumps({'fits':0,'scope':'Saved first-year TRAIN only; fixed width32, no model selection','extractor_sha':sha(a.output/'extractor'),'jobs':jobs},indent=2)+'\n');result=[];truth=None
    for j in jobs:
        b=Path(j['bundle']);assert sha(b/'artifact_manifest.csv')==j['artifact_manifest_sha'] and sha(b/'experiment_config.json')==j['config_sha'];p=a.output/(j['family']+'.csv')
        with (a.output/(j['family']+'.log')).open('x') as log:subprocess.run([str(a.output/'extractor'),str(b),str(p)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=''))
        data=rows(p,6551);identity=[(z['x'],z['observed'],z['origin_q'],z['rain']) for z in data]
        if truth is None:truth=identity
        if identity!=truth or len(data)!=4178:raise ValueError('Nonmatched native TRAIN support')
        result.append({'family':j['family'],'data_sha256':sha(p),'analysis':analyze(data)});print(j['family'],result[-1]['analysis']['checkpoint'],flush=True)
    (a.output/'completion.json').write_text(json.dumps({'status':'SAVED_TRAIN_DIAGNOSIS_COMPLETE','fits':0,'validation_predictions':0,'results':result},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
