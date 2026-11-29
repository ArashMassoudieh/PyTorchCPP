#!/usr/bin/env python3
"""Independent saved TRAIN-versus-development-validation evidence; zero fits."""
import argparse,csv,json,hashlib,math,statistics
from pathlib import Path
from decimal import Decimal
FAMILIES=['ffn_causal_forecast','lstm_hydrofusion','ffn_physical_forecast','lstm_physical_forecast','pinn_causal_forecast']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(path,key,lo,hi):
    out={};prev=-1
    with path.open() as f:
        for z in csv.DictReader(f):
            n=Decimal(z[key]);assert n.is_finite() and n==n.to_integral_value();x=int(n);assert lo<x<=hi<77016 and x>prev;prev=x
            y=float(z['observed']);p=float(z['predicted']);assert all(math.isfinite(t) and t>=0 for t in [y,p]);out[x]=(y,p,z)
    assert out;return out
def score(data):
    y=[a for a,b,z in data.values()];p=[b for a,b,z in data.values()];sse=math.fsum((a-b)**2 for a,b in zip(y,p));return {'rows':len(y),'nse':1-sse/((len(y)-1)*statistics.variance(y)),'r_squared':statistics.correlation(y,p)**2 if statistics.pstdev(p)>0 else None,'mae':statistics.mean(abs(a-b) for a,b in zip(y,p))}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('train',type=Path);ap.add_argument('prior',type=Path);ap.add_argument('decomposition',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();result=[];pins={}
    plan=json.loads((a.train/'plan.json').read_text());completed=json.loads((a.train/'completion.json').read_text());assert completed['fits']==0 and len(completed['results'])==5
    assert sha(a.train/'extractor')==plan['extractor_sha']
    for f in FAMILIES:
        n='y1_'+f+'_h32_s42';b=a.prior/'jobs'/n/'bundles'/n;tp=a.train/(f+'.csv');vp=a.prior/'jobs'/n/'validation_predictions.csv';tr=load(tp,'target_x',0,6551);va=load(vp,'x',6551,8759);assert len(tr)==4178 and len(va)==1909
        ts=score(tr);vs=score(va);saved=next(x for x in completed['results'] if x['family']==f)
        assert sha(tp)==saved['data_sha256']
        for key in ['nse','r_squared','mae']:assert math.isclose(ts[key],saved['analysis']['checkpoint'][key],rel_tol=1e-10,abs_tol=1e-12)
        history=list(csv.DictReader((b/'training_history.csv').open()));selected=[int(z['epoch']) for z in history if z['selected_checkpoint']=='1'];record={'family':f,'train':ts,'development_validation':vs,'selected_epochs':selected,'nse_generalization_gap':ts['nse']-vs['nse']}
        if f in ['ffn_physical_forecast','lstm_physical_forecast']:
            dp=a.decomposition/(f+'.csv');decomp=load(dp,'target_x',6551,8759);assert set(va)==set(decomp)
            for x in va:assert va[x][0]==decomp[x][0] and math.isclose(va[x][1],decomp[x][1],rel_tol=1e-5,abs_tol=1e-5)
            config=json.loads((b/'experiment_config.json').read_text());meta=dict(z.split('=',1) for z in (b/'hydrofusion_metadata.txt').read_text().splitlines());qref=float(meta['q_ref']);required={}
            for label,data in [('train',tr),('validation',decomp)]:
                pairs=[(y,float(z['reference']),p) for y,p,z in data.values()];req=[math.log1p(y/qref)-math.log1p(r/qref) for y,r,p in pairs];required[label]=req
                ref_sse=math.fsum((y-r)**2 for y,r,p in pairs);corrected_sse=math.fsum((y-p)**2 for y,r,p in pairs)
                record[label+'_reference_correction']={'reference_sse':ref_sse,'corrected_sse':corrected_sse,'fraction_reference_sse_removed':1-corrected_sse/ref_sse,'required_log_residual_mean':statistics.mean(req),'required_log_residual_std':statistics.pstdev(req),'required_log_residual_min':min(req),'required_log_residual_max':max(req)}
            lo=min(required['train']);hi=max(required['train']);record['validation_required_residual_outside_training_range']=sum(x<lo or x>hi for x in required['validation']);pins[str(dp)]=sha(dp)
        pins[str(tp)]=sha(tp);pins[str(vp)]=sha(vp);pins[str(b/'experiment_config.json')]=sha(b/'experiment_config.json');result.append(record)
    report={'status':'INDEPENDENT_SAVED_LEARNING_GAP_VERIFIED','fits':0,'test_rows':0,'train_rows_each':4178,'validation_rows_each':1909,'results':result,'sha256':pins,'limitations':['Reused first-year2015development validation, not blind test.','TRAINfit does not prove full implementation correctness or future skill.','Fixed width32 across methods, not each method best selected width.','Physical baseline is not a neural PDE-constrained PINN.']}
    with a.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
