#!/usr/bin/env python3
"""One prospectively pinned state-continuity contrast; reuse closed controls."""
import argparse,csv,json,math,os,shutil,subprocess,time
from pathlib import Path
from run_urban_soil_calibration import BASE,OLD,SRC,sha,save,limits
from verify_urban_soil_calibration_v2 import replay as legacy_replay,raw,metrics
from prototype_urban_soil_routing import Parameters,State,step

RECIPE='dual_clock_aorc_radar_v1'
PRIOR=BASE/'results/urban_soil_static_full_year_20261130'

def replay(config,background,parameters):
    c=json.loads(Path(config).read_text());b=json.loads(Path(background).read_text())
    def package(c):
        mpath=Path(c['hydrofusion_native_manifest_path']);m=json.loads(mpath.read_text())
        assert sha(mpath)==c['hydrofusion_native_manifest_sha256']
        p=mpath.parent/m['interval_csv'];assert sha(p)==m['interval_csv_sha256']
        rows=list(csv.DictReader(p.open()));assert len(rows)==m['row_count']<=17544
        return m,rows
    m,weather=package(c);bm,bg=package(b);assert len(weather)==len(bg)
    assert bm['hourly_forcing_delay_hours']==24
    days={int(z['day_start_epoch_seconds'])+86400:z for z in m['daily_pet']}
    bdays={int(z['day_start_epoch_seconds'])+86400:z for z in bm['daily_pet']}
    def pet(h,days):
        end=(1420070400+h*3600-86400-7*3600)//86400*86400+7*3600
        z=days.get(end)
        return z['reference_et_mm_day']/24 if z and z['valid'] else None
    def available(h):
        return h>=25 and weather[h-2]['rainfall_valid']=='1' and weather[h-25]['forcing_valid']=='1' and pet(h,days) is not None
    snapshots={}
    for z in csv.DictReader(open(c['hydrofusion_preissue_rain_path'])):
        if z['usable']=='1':
            h=int(z['origin_x']);assert int(z['valid_seconds'])<=1420070400+h*3600 and int(z['release_proxy_seconds'])<=1420070400+h*3600
            snapshots[h]=float(z['rate_mm_h'])
    ledger=State();started=False;out={}
    for h in range(1,len(weather)):
        assert int(bg[h]['epoch_seconds'])==1420070400+h*3600
        bp=pet(h,bdays)
        valid=h>=25 and bg[h-25]['forcing_valid']=='1' and bp is not None
        if not valid:
            assert not started,'Background gap after initialization'
            continue
        started=True
        ledger=step(ledger,parameters,float(bg[h-25]['p_mm_h']),bp).state
        if h not in snapshots or h<22 or not all(available(j) for j in range(h-22,h+1)):continue
        copy=ledger
        for j in range(h-22,h+1):copy=step(copy,parameters,float(weather[j-2]['p_mm_h']),pet(j,days)).state
        copy=step(copy,parameters,0,pet(h,days)).state
        out[h+1]=step(copy,parameters,snapshots[h],pet(h,days)).discharge_depth_mm
    return out

def prefix(root,name,n,primary):
    source=BASE/'results/hydrofusion_corrected_gauge_2015_2018/native_input_manifest.json';m=json.loads(source.read_text());d=root/'background'/name;d.mkdir(parents=True)
    with (source.parent/m['interval_csv']).open('rb') as f,(d/'intervals.csv').open('xb') as out:
        out.write(f.readline())
        for i in range(n):
            line=f.readline();assert int(line.split(b',')[0])==1420070400+i*3600;out.write(line)
    m.update(row_count=n,end_interval_x_exclusive=n,interval_csv_sha256=sha(d/'intervals.csv'))
    m['daily_pet']=[z for z in m['daily_pet'] if int(z['day_start_epoch_seconds'])<1420070400+n*3600]
    m['prefix_provenance']=dict(parent_manifest_sha256=sha(source),calendar_hours=n,original_unchanged=True)
    save(d/'native_input_manifest.json',m);c=json.loads(Path(primary).read_text())
    c.update(hydrofusion_native_manifest_path=str(d/'native_input_manifest.json'),hydrofusion_native_manifest_sha256=sha(d/'native_input_manifest.json'))
    save(d/'config.json',c);return str(d/'config.json')

def prepare(root,binary):
    subprocess.run(['python3',str(SRC/'run_urban_soil_calibration.py'),'prepare',str(root),'--binary',str(binary)],check=True)
    p=json.loads((root/'plan.json').read_text())
    p.update(schema='DualClockSoilContrast-v1',state_recipe=RECIPE,
        candidate='Same five-parameter soil model, continuous delayed AORC background and 23 released radar hourly depths on issue copy',
        initialization='One explicit model-empty startup; continuous AORC background; never reset at radar gaps',
        attribution_limit='Background source plus continuity change together; not a continuity-only causal attribution',
        preflight='PENDING incremental native/Python/default compatibility and recipe rejection; launch requires saved PASS',
        baseline='Reuse original physical AND closed radar-reset soil outputs without refit')
    p['background_train_config']=prefix(root,'train',8760,p['train_config'])
    p['background_evaluation_config']=prefix(root,'evaluation',17544,p['evaluation_config'])
    p['prior_soil_predictions']=str(PRIOR/'evaluation_predictions.csv')
    for q in list((root/'background').rglob('*'))+[Path(__file__),SRC/'verify_urban_soil_calibration_v2.py',PRIOR/'evaluation_predictions.csv']:
        if q.is_file():p['pins'][str(q)]=sha(q)
    # Preserve exact prospective code/input/executable bytes, not only mutable source names.
    archive=root/'provenance';archive.mkdir();mapping={}
    for path,h in p['pins'].items():
        target=archive/h
        if not target.exists():shutil.copyfile(path,target)
        mapping[path]=dict(sha256=h,archive=str(target))
    save(archive/'mapping.json',mapping)
    (root/'plan.json').write_text(json.dumps(p,indent=2)+'\n')
    print('PREPARED',sha(root/'plan.json'))

def checkpins(root):
    p=json.loads((root/'plan.json').read_text());assert p['state_recipe']==RECIPE
    for f,h in p['pins'].items():assert sha(Path(f))==h,f
    return p

def command(root,p,mode,config,parameters,output,background=None):
    args=[p['binary'],mode,config,str(parameters),str(output)]+([background] if background else [])
    with (root/(output.stem+'.log')).open('x') as log:
        subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=1800,preexec_fn=limits,check=True,
            env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=''))

def preflight(root):
    p=checkpins(root);d=root/'preflight';d.mkdir();maxdiff={}
    for name,mode in [('train','fixed'),('evaluation','fixed_evaluation')]:
        output=d/(name+'.csv');command(root,p,mode,p[name+'_config'],'unused',output,p['background_'+name+'_config'])
        expected=replay(p[name+'_config'],p['background_'+name+'_config'],Parameters(.3,50,120,.5,72))
        rows=list(csv.DictReader(output.open()));assert len(rows)==(6112 if name=='train' else 6944)
        maxdiff[name]=max(abs(float(z['predicted'])-expected[int(z['target_x'])]) for z in rows);assert maxdiff[name]<1e-10
    # One unchanged fixed control checks the opt-in branch, never a calibration replay.
    output=d/'legacy.csv';command(root,p,'fixed',p['train_config'],'unused',output)
    expected=legacy_replay(p['train_config'],Parameters(.3,50,120,.5,72))
    maxdiff['legacy']=max(abs(float(z['predicted'])-expected[int(z['target_x'])]) for z in csv.DictReader(output.open()));assert maxdiff['legacy']<1e-10
    # A selected state bundle cannot silently reload under a different state recipe.
    wrong=d/'wrong_recipe.json';save(wrong,dict(schema='UrbanSoilStaticFit-v1',state_recipe='radar_reset_v1',parameters=[.3,50,120,.5,72]))
    z=subprocess.run([p['binary'],'reload',p['train_config'],str(wrong),str(d/'must_not_exist.csv'),p['background_train_config']],capture_output=True,text=True)
    assert z.returncode==1 and 'State recipe binding' in z.stderr and not (d/'must_not_exist.csv').exists()
    save(d/'rejection.json',dict(exit=z.returncode,stderr=z.stderr))
    save(root/'preflight.json',dict(status='PASS',plan_sha=sha(root/'plan.json'),max_native_python_difference=maxdiff,new_parameter_fits=0,new_neural_fits=0,
        hashes={str(q.relative_to(root)):sha(q) for q in d.iterdir() if q.is_file()}))
    print('PREFLIGHT PASS',maxdiff)

def run(root):
    p=checkpins(root);pre=json.loads((root/'preflight.json').read_text());assert pre['status']=='PASS' and pre['plan_sha']==sha(root/'plan.json')
    for f,h in pre['hashes'].items():assert sha(root/f)==h
    save(root/'launch_claim.json',dict(plan_sha=sha(root/'plan.json'),pid=os.getpid(),new_parameter_fits=1,no_retry=True))
    started=time.monotonic();finished=[]
    try:
        for mode,name,file in [('fit','train','train_predictions.csv'),('reload','train','fresh_train_predictions.csv'),('evaluate','evaluation','evaluation_predictions.csv')]:
            checkpins(root);command(root,p,mode,p[name+'_config'],root/'selected_parameters.json',root/file,p['background_'+name+'_config']);finished.append(mode)
        assert (root/'train_predictions.csv').read_bytes()==(root/'fresh_train_predictions.csv').read_bytes()
        files=['selected_parameters.json','train_predictions.csv','fresh_train_predictions.csv','evaluation_predictions.csv']
        save(root/'completion.json',dict(plan_sha=sha(root/'plan.json'),status='COMPLETE_PENDING_REVIEW',finished=finished,wall_seconds=time.monotonic()-started,new_parameter_fits=1,new_neural_fits=0,hashes={f:sha(root/f) for f in files}))
    except BaseException as e:save(root/'failure.json',dict(error=repr(e),finished=finished,no_retry=True));raise

def verify(root):
    p=checkpins(root);done=json.loads((root/'completion.json').read_text());assert done['plan_sha']==sha(root/'plan.json')==json.loads((root/'launch_claim.json').read_text())['plan_sha']
    for f,h in done['hashes'].items():assert sha(root/f)==h
    fit=json.loads((root/'selected_parameters.json').read_text());assert fit['state_recipe']==RECIPE and fit['calls']==321 and fit['sweeps']==32 and fit['rows']==6112
    values=fit['parameters'];assert len(values)==5 and all(math.isfinite(v) and lo<=v<=hi for v,(lo,hi) in zip(values,p['bounds']))
    truth={s:{} for s in ['train','validation']}
    for z in csv.DictReader((OLD/'support.csv').open()):truth[z['split']][int(z['target_x'])]=float(z['observed'])
    assert list(map(len,truth.values()))==[6112,6944]
    ordered=sorted(truth['train'].values());i=.9*(len(ordered)-1);lo=int(i);q90=ordered[lo]+(i-lo)*(ordered[lo+1]-ordered[lo])
    scores={};diff={}
    for split,name,file in [('train','train','train_predictions.csv'),('validation','evaluation','evaluation_predictions.csv')]:
        rows=raw(root/file,'target_x',truth[split]);expected=replay(p[name+'_config'],p['background_'+name+'_config'],Parameters(*values))
        diff[split]=max(abs(v-expected[x]) for x,(_,v) in rows.items());assert diff[split]<1e-10;scores[split]=metrics(rows,q90)
    assert math.isclose(scores['train']['sse'],fit['selected_sse'],rel_tol=1e-10)
    assert (root/'train_predictions.csv').read_bytes()==(root/'fresh_train_predictions.csv').read_bytes()
    b=metrics(raw(OLD/'fits/train2015_eval2016_pinn_causal_forecast_s42/validation_predictions.csv','x',truth['validation']),q90)
    prior=metrics(raw(Path(p['prior_soil_predictions']),'target_x',truth['validation']),q90)
    c=scores['validation'];g=p['acceptance'];checks=dict(nse=c['nse']>=b['nse']+g['nse_delta_min'],r2=c['r_squared']>=b['r_squared'],mae=c['mae']<=b['mae']*g['mae_ratio_max'],high_flow=c['high_flow_rmse']<=b['high_flow_rmse']*g['high_flow_rmse_ratio_max'],bias=abs(c['pbias_percent'])<=abs(b['pbias_percent'])+g['absolute_bias_increase_pp_max'])
    report=dict(status='CLOSED_INDEPENDENTLY_VERIFIED_ADVANCED' if all(checks.values()) else 'CLOSED_INDEPENDENTLY_VERIFIED_NOT_ADVANCED',candidate=scores,original_physical=b,prior_reset_soil=prior,checks=checks,advanced=all(checks.values()),max_native_python_difference=diff,new_parameter_fits=1,remaining_budget=0,new_neural_fits=0,scope='Full2015 TRAIN; reused2016 evaluation, not blind paper skill',recipe=RECIPE)
    save(root/'independent_final_check.json',report);save(root/'finalization_completion.json',dict(status=report['status'],review_sha=sha(root/'independent_final_check.json')))
    with (root/'RESULT.txt').open('x') as f:f.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','preflight','run','verify']);a.add_argument('root',type=Path);a.add_argument('--binary',type=Path);args=a.parse_args()
    if args.mode=='prepare':prepare(args.root,args.binary)
    else:globals()[args.mode](args.root)
