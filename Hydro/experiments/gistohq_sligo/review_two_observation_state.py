#!/usr/bin/env python3
"""Independent NumPy NNLS active-set replay of fixed TRAIN state prototype."""
import argparse,csv,json,hashlib,math,statistics
from decimal import Decimal
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);a=ap.parse_args();plan=json.loads((a.root/'plan.json').read_text())
    for p,h in plan['pins'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    paths=list(plan['pins']);cfg=json.loads(Path(next(p for p in paths if p.endswith('experiment_config.json'))).read_text());meta_path=Path(next(p for p in paths if p.endswith('native_input_manifest.json')));meta=json.loads(meta_path.read_text());assert meta['end_interval_x_exclusive']==6551
    q={};rain={};factor=3600000/meta['catchment_area_m2']
    with (meta_path.parent/'intervals.csv').open() as f:
        for z in csv.DictReader(f):
            t=Decimal(z['epoch_seconds']);assert t.is_finite() and t==t.to_integral_value();x=(int(t)-1420070400)//3600+1;assert 0<x<=6551
            if z['discharge_valid']=='1':q[x]=float(z['q_m3_s'])*factor
            if z['rainfall_valid']=='1':rain[x]=float(z['p_mm_h'])
    fast=cfg['storage_coeff'];slow=cfg['lambda_decay'];fraction=cfg['runoff_coeff'];gain=cfg['forcing_gain'];ef=np.exp(-np.array([fast,slow]));release=1-ef;partition=np.array([fraction,1-fraction]);rates=np.array([fast,slow]);A=np.vstack([release,ef*release]);largest=0;actual=[];truth=[];previous=-1
    def step(state,forcing):
        inputs=forcing*gain*partition;out=float(np.sum(state*release+inputs*(1-release/rates)));return ef*state+release/rates*inputs,out
    with (a.root/'components.csv').open() as f:
        for z in csv.DictReader(f):
            x=int(z['target_x']);assert previous<x<=6551;previous=x;origin=x-1;current=q[origin];previous_q=q[origin-1];assert math.isclose(current,float(z['origin_q']),rel_tol=1e-12,abs_tol=1e-12)
            pet=float(z['pet_at_origin']);r1=max(0,rain[origin-1]-pet);r2=max(0,float(z['available_rate'])-pet);zero,b1=step(np.zeros(2),r1);_,b2=step(zero,r2);rhs=np.array([previous_q-b1,current-b2]);choices=[np.zeros(2)]
            for j in range(2):
                s=np.zeros(2);s[j]=max(0,float(A[:,j]@rhs/(A[:,j]@A[:,j])));choices.append(s)
            interior=np.linalg.solve(A,rhs)
            if np.all(interior>=0):choices.append(interior)
            initial=min(choices,key=lambda s:float(np.sum((A@s-rhs)**2)));s,q1=step(initial,r1);s,q2=step(s,r2);s,pred=step(s,r2);assert math.isclose(float(initial.sum()),float(z['analysis_water']),rel_tol=1e-10,abs_tol=1e-10);assert math.isclose((q1-previous_q)**2+(q2-current)**2,float(z['analysis_observation_sse']),rel_tol=1e-10,abs_tol=1e-10)
            error=abs(pred-float(z['two_observation_next']));assert error<1e-10*(1+abs(pred));largest=max(largest,error);actual.append(pred);truth.append(float(z['observed']))
    assert len(actual)==4178;sse=math.fsum((a-b)**2 for a,b in zip(truth,actual));nse=1-sse/((len(truth)-1)*statistics.variance(truth));r2=statistics.correlation(truth,actual)**2
    result={'status':'INDEPENDENT_TRAIN_PROTOTYPE_REJECTED','train_nse':nse,'train_r_squared':r2,'maximum_scalar_replay_difference':largest,'rows':len(actual),'neural_fits':0,'parameter_fits':0,'validation_rows':0,'interpretation':'Fixed original-parameter two-observation analysis worsens TRAIN and is rejected without validation. Not evidence all assimilation variants fail; no original baseline replaced.'}
    with (a.root/'independent_review.json').open('x') as f:json.dump(result,f,indent=2)
    print(result)
if __name__=='__main__':main()
