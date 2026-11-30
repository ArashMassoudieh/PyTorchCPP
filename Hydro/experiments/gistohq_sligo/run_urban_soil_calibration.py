#!/usr/bin/env python3
"""One immutable 321-call static physical calibration, never a neural sweep."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time

BASE=Path('/home/arash/Dropbox/HydroPINN paper')
OLD=BASE/'results/hydrofusion_full_year_train2015_eval2016_20261129'
SRC=Path(__file__).resolve().parent

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def save(p,d):
    with p.open('x') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n')

def limits():
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE,(100*1024**2,100*1024**2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','run']);p.add_argument('root',type=Path)
    p.add_argument('--binary',type=Path)
    a=p.parse_args();r=a.root
    if a.mode=='prepare':
        assert a.binary and a.binary.is_file()
        r.mkdir(exist_ok=False);(r/'executables').mkdir();(r/'configs').mkdir()
        binary=r/'executables/fit_urban_soil';shutil.copy2(a.binary,binary)
        paths=[BASE/'data/hydrofusion_full_year_training_2015_20261129/train_audit_config.json',
               OLD/'configs/train2015_eval2016_pinn_causal_forecast_s42.json']
        configs=[];pins={}
        for name,path in zip(['train','evaluation'],paths):
            copied=r/'configs'/(name+'.json');shutil.copy2(path,copied);configs.append(str(copied))
            c=json.loads(copied.read_text());manifest=Path(c['hydrofusion_native_manifest_path']);m=json.loads(manifest.read_text())
            assert m['end_interval_x_exclusive']==(8760 if name=='train' else 17544)
            for q in [copied,manifest,manifest.parent/m['interval_csv'],Path(c['hydrofusion_preissue_rain_path'])]:pins[str(q)]=sha(q)
        sources=[SRC/z for z in ['run_urban_soil_calibration.py','verify_urban_soil_calibration.py',
            'fit_urban_soil_routing.cpp','urban_soil_routing_core.h','prototype_urban_soil_routing.py',
            'prototype_asof_soil_routing.py','test_urban_soil_routing_core.cpp']]
        for q in sources+[binary,OLD/'independent_final_check.json',OLD/'support.csv',
            OLD/'fits/train2015_eval2016_pinn_causal_forecast_s42/completion.json',
            OLD/'fits/train2015_eval2016_pinn_causal_forecast_s42/validation_predictions.csv',
            BASE/'audits/full_year_training_recovery_20261129/saved_TRAIN_replays_001/train2015_eval2016_pinn_causal_forecast_s42.csv']:
            pins[str(q)]=sha(q)
        plan=dict(schema='UrbanSoilFullYearStaticCalibration-v1',authorization='Human Lets do training after renewed execution capacity',
            candidate='Five-static-parameter soil storage + impervious fast path + routed slow store; not classical PINN',
            mode='One new physical calibration, zero neural fits',new_parameter_fits=1,max_calls=321,sweeps=32,
            algorithm='Normalized-coordinate deterministic pattern search; log coordinates for capacity/time constants, step.2, reduce*.7 after unimprovedsweep; no retries',
            initial=[.3,50,120,.5,72],bounds=[[.01,.99],[1,300],[6,1440],[.05,12],[6,1440]],
            objective='Unweighted physical-discharge TRAIN SSE only',
            train='Full2015:8760calendarhours/6112eligible',evaluation='2016reusedretrospective6944rows; no selection/tuning/restarts',
            baseline='Reuse frozen original four-parameter 321-call full2015TRAINcalibration and predictions; do not repeat fit',
            attribution_limit='Five vs four parameters and different process structure/search coordinates; no structure-only causal attribution',
            acceptance=dict(nse_delta_min=.03,r2_delta_min=0,mae_ratio_max=1.02,high_flow_rmse_ratio_max=.98,absolute_bias_increase_pp_max=2),
            practical_goal=dict(nse=.7,r2=.7),initialization='Same weather-gap model-empty restart convention as accepted baseline, not observed physical state',
            rainfall_assumptions='Released-hour depth committed, unknownrecenthour dry copy, issue-10min instantaneous rate held only futurehour',
            binary=str(binary),train_config=configs[0],evaluation_config=configs[1],pins=pins,
            limits=dict(wall_seconds_per_command=1800,cpu_threads=2,no_gpu=True,address_space_bytes=1024**3,per_file_bytes=100*1024**2),
            no_retries=True,no_expansion=True,preflight='17Pythonchecks;10000C++ledgersteps withASan/UBSan(leaksdisabled afterptraceLSanerror);native/Python6112fixedrows maxdiff1.776e-15')
        save(r/'plan.json',plan);print('PREPARED',sha(r/'plan.json'));return
    plan=json.loads((r/'plan.json').read_text())
    for q,h in plan['pins'].items():assert sha(Path(q))==h,q
    assert plan['max_calls']==321 and plan['new_parameter_fits']==1
    save(r/'launch_claim.json',dict(plan_sha=sha(r/'plan.json'),pid=os.getpid(),new_parameter_fits=1,no_retry=True))
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
    commands=[['fit',plan['train_config'],str(r/'selected_parameters.json'),str(r/'train_predictions.csv')],
              ['reload',plan['train_config'],str(r/'selected_parameters.json'),str(r/'fresh_train_predictions.csv')],
              ['evaluate',plan['evaluation_config'],str(r/'selected_parameters.json'),str(r/'evaluation_predictions.csv')]]
    started=time.monotonic();finished=[]
    try:
        for command in commands:
            for q,h in plan['pins'].items():assert sha(Path(q))==h,q
            with (r/(command[0]+'.log')).open('x') as log:
                subprocess.run([plan['binary']]+command,stdout=log,stderr=subprocess.STDOUT,env=env,
                    timeout=1800,preexec_fn=limits,check=True)
            finished.append(command[0])
        assert (r/'train_predictions.csv').read_bytes()==(r/'fresh_train_predictions.csv').read_bytes()
        selected=json.loads((r/'selected_parameters.json').read_text());assert selected['calls']==321 and selected['rows']==6112
        files=['selected_parameters.json','train_predictions.csv','fresh_train_predictions.csv','evaluation_predictions.csv','fit.log','reload.log','evaluate.log']
        save(r/'completion.json',dict(status='COMPLETE_PENDING_INDEPENDENT_REVIEW',plan_sha=sha(r/'plan.json'),
            wall_seconds=time.monotonic()-started,new_parameter_fits=1,finished=finished,
            hashes={f:sha(r/f) for f in files},new_neural_fits=0))
    except BaseException as e:
        save(r/'failure.json',dict(error=repr(e),finished=finished,no_retry=True));raise
    print('COMPLETE one321-call calibration and two fresh processes; no expansion')

if __name__=='__main__':main()
