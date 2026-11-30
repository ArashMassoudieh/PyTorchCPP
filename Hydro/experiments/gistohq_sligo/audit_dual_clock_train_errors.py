#!/usr/bin/env python3
"""New candidate TRAIN-only mechanism diagnosis; no fitting or evaluation selection."""
import csv,json,math,sys
from pathlib import Path
from run_urban_soil_calibration import BASE,sha,save

def main(root):
    plan=json.loads((root/'plan.json').read_text());c=json.loads(Path(plan['train_config']).read_text());mp=Path(c['hydrofusion_native_manifest_path']);m=json.loads(mp.read_text())
    weather=list(csv.DictReader((mp.parent/m['interval_csv']).open()));assert len(weather)==8760
    def rows(path):return {int(z['target_x']):z for z in csv.DictReader(path.open())}
    new=rows(root/'train_predictions.csv');oldpath=BASE/'results/urban_soil_static_full_year_20261130/train_predictions.csv';old=rows(oldpath)
    originpath=BASE/'audits/full_year_training_recovery_20261129/saved_TRAIN_replays_001/train2015_eval2016_pinn_causal_forecast_s42.csv';origins=rows(originpath)
    assert new.keys()==old.keys()==origins.keys() and len(new)==6112
    q=sorted(float(z['observed']) for z in new.values());i=.9*(len(q)-1);lo=int(i);q90=q[lo]+(i-lo)*(q[lo+1]-q[lo])
    groups={k:[] for k in ['rising','not_rising','above_TRAIN_Q90','within24h_of_radar_gap','beyond24h_of_radar_gap']};last=-100000
    since=[]
    for i,z in enumerate(weather):
        if z['rainfall_valid']!='1':last=i
        since.append(i-last)
    for x,z in new.items():
        assert 0<x<=8760
        y=float(z['observed']);assert y==float(old[x]['observed'])==float(origins[x]['observed'])
        row=(x,y,float(old[x]['predicted']),float(z['predicted']))
        groups['rising' if y>float(origins[x]['origin_q']) else 'not_rising'].append(row)
        if y>q90:groups['above_TRAIN_Q90'].append(row)
        groups['within24h_of_radar_gap' if since[x-3]<=24 else 'beyond24h_of_radar_gap'].append(row)
    def summarize(a):
        return dict(n=len(a),old_sse=math.fsum((y-o)**2 for _,y,o,n in a),new_sse=math.fsum((y-n)**2 for _,y,o,n in a),new_signed_error=math.fsum(n-y for _,y,o,n in a))
    out={k:summarize(a) for k,a in groups.items()}
    worst=sorted(groups['rising']+groups['not_rising'],key=lambda z:(z[1]-z[3])**2,reverse=True)[:10]
    report=dict(status='COMPLETE_TRAIN_ONLY_NO_FITS',groups=out,top10_TRAIN_error_hours=[dict(target_x=x,observed=y,prior=o,candidate=n) for x,y,o,n in worst],q90=q90,
        interpretation='Changed rainfall source plus persistent state improves fit; this contrast does not isolate continuity alone. MAE/bias evaluation gates remain failed; no hybrid promotion.',
        next_hypothesis='Before another fit, distinguish instantaneous-rate persistence error from runoff/routing error using only issued weather and TRAIN event timing; no future-rain predictor and no new parameter sweep.',
        source_sha=sha(Path(__file__)),pins={str(p):sha(p) for p in [root/'train_predictions.csv',oldpath,originpath,mp,mp.parent/m['interval_csv']]},new_fits=0,evaluation_rows_inspected=0)
    save(root/'TRAIN_mechanism_diagnosis.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
