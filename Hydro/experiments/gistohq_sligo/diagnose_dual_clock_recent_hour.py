#!/usr/bin/env python3
"""One TRAIN-only issued-rate projection contrast, fixed parameters, no fitting.

The recent hour is unobserved. The alternative ESTIMATES its depth by holding
an available issue-minus-ten-minute rate over that hour. This is an explicit
backward-persistence hypothesis, not measured rain or an operational guarantee.
No evaluation package is opened; the selected process parameters stay fixed.
"""
import argparse,csv,json,math
from pathlib import Path
from run_urban_soil_calibration import sha,save
from prototype_urban_soil_routing import Parameters,State,step
from verify_urban_soil_calibration_v2 import metrics

def main(root,out):
    assert not out.exists();out.mkdir()
    plan=json.loads((root/'plan.json').read_text());fit=json.loads((root/'selected_parameters.json').read_text());assert fit['state_recipe']=='dual_clock_aorc_radar_v1'
    parameters=Parameters(*fit['parameters'])
    c=json.loads(Path(plan['train_config']).read_text());bc=json.loads(Path(plan['background_train_config']).read_text())
    files=[Path(__file__),root/'selected_parameters.json',root/'train_predictions.csv',Path(plan['train_config']),Path(plan['background_train_config'])]
    def load(config):
        p=Path(config['hydrofusion_native_manifest_path']);m=json.loads(p.read_text());assert m['end_interval_x_exclusive']==8760
        assert sha(p)==config['hydrofusion_native_manifest_sha256'];data=p.parent/m['interval_csv'];assert sha(data)==m['interval_csv_sha256'];files.extend([p,data])
        return m,list(csv.DictReader(data.open()))
    m,weather=load(c);bm,bg=load(bc);assert len(weather)==len(bg)==8760
    snapshots={};snapshotpath=Path(c['hydrofusion_preissue_rain_path']);assert sha(snapshotpath)==c['hydrofusion_preissue_rain_sha256'];files.append(snapshotpath)
    for z in csv.DictReader(snapshotpath.open()):
        if z['usable']=='1':
            h=int(z['origin_x']);assert int(z['release_proxy_seconds'])<=int(z['issue_seconds'])==1420070400+h*3600 and int(z['valid_seconds'])==1420070400+h*3600-600
            rate=float(z['rate_mm_h']);assert math.isfinite(rate) and rate>=0;snapshots[h]=rate
    truth={int(z['target_x']):(float(z['observed']),float(z['predicted'])) for z in csv.DictReader((root/'train_predictions.csv').open())}
    assert len(truth)==6112 and all(0<x<=8760 for x in truth)
    # Freeze exactly one contrast BEFORE calculating the new outputs. No search.
    save(out/'plan.json',dict(schema='RecentHourProjectionTRAINContrast-v1',parameters=fit['parameters'],
        control='Unknown recent hour dry projection',candidate='Issue-minus10min instantaneous rate held over unknown recent hour AND forecast hour',
        limitations='Estimated rain depth, not observed; extrapolation backward and forward, archive release proxy only',
        fixed_comparisons=1,new_parameter_fits=0,new_neural_fits=0,evaluation_rows=0,
        acceptance='Mechanism diagnostic only: no promotion, no evaluation opened, no automatic fitting',pins={str(p):sha(p) for p in files}))
    days={int(z['day_start_epoch_seconds'])+86400:z for z in m['daily_pet']};bdays={int(z['day_start_epoch_seconds'])+86400:z for z in bm['daily_pet']}
    def pet(h,days):
        end=(1420070400+h*3600-86400-7*3600)//86400*86400+7*3600;z=days.get(end)
        return z['reference_et_mm_day']/24 if z and z['valid'] else None
    def available(h):return h>=25 and weather[h-2]['rainfall_valid']=='1' and weather[h-25]['forcing_valid']=='1' and pet(h,days) is not None
    state=State();started=False;control={};candidate={}
    for h in range(1,8760):
        bp=pet(h,bdays);valid=h>=25 and bg[h-25]['forcing_valid']=='1' and bp is not None
        if not valid:assert not started;continue
        started=True;state=step(state,parameters,float(bg[h-25]['p_mm_h']),bp).state
        if h+1 not in truth:continue
        assert h in snapshots and all(available(j) for j in range(h-22,h+1))
        copy=state
        for j in range(h-22,h+1):copy=step(copy,parameters,float(weather[j-2]['p_mm_h']),pet(j,days)).state
        rate=snapshots[h];et=pet(h,days);y,old=truth[h+1]
        dry=step(step(copy,parameters,0,et).state,parameters,rate,et).discharge_depth_mm
        held=step(step(copy,parameters,rate,et).state,parameters,rate,et).discharge_depth_mm
        assert abs(dry-old)<1e-10
        control[h+1]=(y,dry);candidate[h+1]=(y,held)
    assert candidate.keys()==control.keys()==truth.keys()
    q=sorted(y for y,p in truth.values());i=.9*(len(q)-1);lo=int(i);q90=q[lo]+(i-lo)*(q[lo+1]-q[lo])
    a=metrics(control,q90);b=metrics(candidate,q90)
    with (out/'TRAIN_projection_predictions.csv').open('x') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['target_x','observed','dry_control','held_recent_estimate'])
        for x,(y,p) in candidate.items():writer.writerow([x,y,control[x][1],p])
    report=dict(status='COMPLETE_FIXED_PARAMETER_TRAIN_DIAGNOSIS',control=a,candidate=b,new_parameter_fits=0,new_neural_fits=0,evaluation_rows=0,
        result='TRAIN improvement only; requires separate causal native preflight and prospectively frozen comparison before research use' if b['nse']>a['nse'] else 'No TRAIN improvement; reject this fixed-parameter recent-hour projection, no fitting expansion',
        promoted=False,plan_sha=sha(out/'plan.json'),predictions_sha=sha(out/'TRAIN_projection_predictions.csv'))
    save(out/'review.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args();main(a.root,a.output)
