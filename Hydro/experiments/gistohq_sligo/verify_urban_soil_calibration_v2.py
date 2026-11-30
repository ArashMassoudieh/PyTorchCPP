#!/usr/bin/env python3
"""Review v2: preserve original fit/pins; tolerate only exp/log bound roundoff.
Original strict verifier rejected 1440.0000000000005 against1440; no refit.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from run_urban_soil_calibration import sha,save,OLD,BASE
from prototype_asof_soil_routing import AsOfSoilRouting,ReleasedRain,RateSnapshot
from prototype_urban_soil_routing import Parameters,State

def replay(config,parameters):
    c=json.loads(Path(config).read_text());manifest=Path(c['hydrofusion_native_manifest_path']);m=json.loads(manifest.read_text())
    assert m['end_interval_x_exclusive'] in [8760,17544]
    weather=[]
    for i,z in enumerate(csv.DictReader((manifest.parent/m['interval_csv']).open())):
        assert int(z['epoch_seconds'])==1420070400+i*3600
        weather.append((float(z['p_mm_h']),z['rainfall_valid']=='1',z['forcing_valid']=='1'))
    assert len(weather)==m['end_interval_x_exclusive']
    days={int(z['day_start_epoch_seconds'])+86400:z for z in m['daily_pet']}
    snapshots={}
    for z in csv.DictReader(open(c['hydrofusion_preissue_rain_path'])):
        if z['usable']=='1':snapshots[int(z['origin_x'])]=RateSnapshot(int(z['valid_seconds'])-1420070400,int(z['release_proxy_seconds'])-1420070400,float(z['rate_mm_h']))
    model=None;pred={}
    for origin in range(1,len(weather)):
        rain,met=origin-2,origin-25
        end=(1420070400+origin*3600-86400-7*3600)//86400*86400+7*3600
        petrow=days.get(end)
        if not(rain>=0 and met>=0 and weather[rain][1] and weather[met][2] and petrow and petrow['valid']):model=None;continue
        if model is None:model=AsOfSoilRouting(parameters,initial_state=State(),initial_state_basis='Explicit empty model segment restart')
        pet=petrow['reference_et_mm_day']/24;release=(end+86400-1420070400)//3600
        model.commit(ReleasedRain(origin-1,origin,weather[rain][0],pet,release),issue_hour=origin)
        if origin in snapshots:
            pred[origin+1]=model.forecast(origin_hour=origin,pet_demand_estimate_mm=pet,
                pet_estimate_release_hour=release,snapshot=snapshots[origin]).next_discharge_depth_mm
    return pred

def raw(path,key,truth):
    rows={}
    for z in csv.DictReader(path.open()):
        value=float(z[key]);assert math.isfinite(value) and value==int(value);x=int(value)
        assert x in truth and x not in rows
        y,p=float(z['observed']),float(z['predicted']);assert y==truth[x] and math.isfinite(p) and p>=0
        rows[x]=(y,p)
    assert rows.keys()==truth.keys();return rows

def metrics(rows,q90):
    y=[a for a,b in rows.values()];p=[b for a,b in rows.values()];mean=statistics.mean(y)
    sse=math.fsum((a-b)**2 for a,b in rows.values());high=[(a,b) for a,b in rows.values() if a>q90]
    return dict(n=len(y),sse=sse,nse=1-sse/math.fsum((a-mean)**2 for a in y),
        r_squared=statistics.correlation(y,p)**2 if statistics.pstdev(p)>0 else None,
        mae=statistics.mean(abs(a-b) for a,b in rows.values()),
        high_flow_rmse=math.sqrt(math.fsum((a-b)**2 for a,b in high)/len(high)),
        pbias_percent=100*math.fsum(b-a for a,b in rows.values())/math.fsum(y))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();r=a.root
    plan=json.loads((r/'plan.json').read_text());done=json.loads((r/'completion.json').read_text())
    assert sha(r/'plan.json')==done['plan_sha']==json.loads((r/'launch_claim.json').read_text())['plan_sha']
    for f,h in plan['pins'].items():assert sha(Path(f))==h,f
    for f,h in done['hashes'].items():assert sha(r/f)==h,f
    fit=json.loads((r/'selected_parameters.json').read_text());assert fit['calls']==321 and fit['sweeps']==32 and fit['rows']==6112
    values=fit['parameters'];assert len(values)==5
    for v,(lo,hi) in zip(values,plan['bounds']):
        assert math.isfinite(v)
        assert v>=lo or math.isclose(v,lo,rel_tol=1e-12,abs_tol=1e-12)
        assert v<=hi or math.isclose(v,hi,rel_tol=1e-12,abs_tol=1e-12)
    truth={s:{} for s in ['train','validation']}
    for z in csv.DictReader((OLD/'support.csv').open()):
        x=int(z['target_x']);assert (0<x<=8760 if z['split']=='train' else 8760<x<=17544)
        truth[z['split']][x]=float(z['observed'])
    assert [len(truth[s]) for s in truth]==[6112,6944]
    ordered=sorted(truth['train'].values());i=.9*(len(ordered)-1);lo=int(i);q90=ordered[lo]+(i-lo)*(ordered[lo+1]-ordered[lo])
    out={};maxdiff={}
    for split,file,config in [('train','train_predictions.csv','train_config'),('validation','evaluation_predictions.csv','evaluation_config')]:
        rows=raw(r/file,'target_x',truth[split]);pred=replay(plan[config],Parameters(*values))
        maxdiff[split]=max(abs(p-pred[x]) for x,(_,p) in rows.items());assert maxdiff[split]<1e-10
        out[split]=metrics(rows,q90)
    assert math.isclose(out['train']['sse'],fit['selected_sse'],rel_tol=1e-10,abs_tol=1e-10)
    assert (r/'train_predictions.csv').read_bytes()==(r/'fresh_train_predictions.csv').read_bytes()
    baseline=raw(OLD/'fits/train2015_eval2016_pinn_causal_forecast_s42/validation_predictions.csv','x',truth['validation'])
    b=metrics(baseline,q90);c=out['validation'];g=plan['acceptance']
    checks=dict(nse=c['nse']>=b['nse']+g['nse_delta_min'],r2=c['r_squared']>=b['r_squared']+g['r2_delta_min'],
        mae=c['mae']<=b['mae']*g['mae_ratio_max'],high_flow=c['high_flow_rmse']<=b['high_flow_rmse']*g['high_flow_rmse_ratio_max'],
        bias=abs(c['pbias_percent'])<=abs(b['pbias_percent'])+g['absolute_bias_increase_pp_max'])
    report=dict(status='INDEPENDENTLY_VERIFIED_ADVANCED' if all(checks.values()) else 'INDEPENDENTLY_VERIFIED_NOT_ADVANCED',
        candidate=out,baseline_evaluation=b,checks=checks,advanced=all(checks.values()),
        practical_goal=c['nse']>.7 and c['r_squared']>.7,max_native_python_difference=maxdiff,
        q90_training_only=q90,parameters=values,new_parameter_fits=1,new_neural_fits=0,
        boundary_roundoff_disclosure='One exp/log upper boundary serialized1440.0000000000005 vs1440; original verifier failed;v2 uses1e-12 tolerance, preserves all fit outputs and does not refit',
        review_source_sha=sha(Path(__file__)),
        scope='Full2015TRAIN, reused2016retrospective evaluation; standalone research process model, not native managed checkpoint or paper claim')
    save(r/'independent_final_check.json',report)
    (r/'RESULT.txt').write_text('One new321call soil/runoff/routing calibration, no neuralfits.\n'+json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
