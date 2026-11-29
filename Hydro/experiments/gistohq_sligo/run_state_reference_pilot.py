#!/usr/bin/env python3
"""NEW two-fit reference-only pilot, never retries or expands a closed campaign."""
import argparse,csv,json,math,os,shutil,statistics,subprocess,zipfile,hashlib
from pathlib import Path
from build_hydrofusion_frozen import inventory,compile_identity
from run_hydrofusion_six_fit_screen import bounded_fit,digest,write_new,directory_bytes
from run_hydrofusion_preissue_screen import support,LIMITS
from evaluate_causal_forecast_methods import metrics,load_predictions
HERE=Path(__file__).resolve().parent
FAMILIES=('ffn_physical_forecast','lstm_physical_forecast')
def verify(plan):
    if len(plan['jobs'])!=2 or {j['family'] for j in plan['jobs']}!=set(FAMILIES) or plan['limits']!=LIMITS:raise ValueError('Finite inventory/limits changed')
    for path,value in plan['pins'].items():
        if digest(path)!=value:raise ValueError('Pinned file changed '+path)
    for j in plan['jobs']:
        c=json.loads(Path(j['config']).read_text());old=json.loads(Path(j['control_config']).read_text());changed={k for k in set(c)|set(old) if c.get(k)!=old.get(k)}
        if changed!={'experiment_id','hydrofusion_reference_recipe','hydrofusion_native_manifest_path','hydrofusion_preissue_rain_path'}:raise ValueError('Unexpected treatment config delta '+str(changed))
        if c['hydrofusion_reference_recipe']!='observed_state_trainselected_v1' or c['epochs']!=50 or c['random_seed']!=42 or c['hidden_layers']!='32' or not c['hydrofusion_development_only']:raise ValueError('Frozen recipe changed')
        if c['hydrofusion_native_manifest_sha256']!=digest(c['hydrofusion_native_manifest_path']) or c['hydrofusion_preissue_rain_sha256']!=digest(c['hydrofusion_preissue_rain_path']):raise ValueError('Input hash binding changed')
def prepare(a):
    root=a.root;root.mkdir(exist_ok=False);old=a.prior;meta=json.loads((old/'prepared_input/native_input_manifest.json').read_text())
    if meta.get('execution_scope')!='train_validation_only' or meta['target_cutoff_x']!=26303 or meta['end_interval_x_exclusive']!=26303:raise ValueError('Uncropped development inputs')
    for name in ['prepared_input','weather']:shutil.copytree(old/name,root/name)
    for name in ['executables','configs','provenance','controls']:(root/name).mkdir()
    for src,name in [(a.binary,'HydroBatch'),(a.verifier,'native_reload')]:shutil.copy2(src,root/'executables'/name)
    shutil.copy2(old/'support.csv',root/'support.csv');support(root)
    accepted=json.loads(a.preflight.read_text());reject=json.loads(a.rejections.read_text());compat=json.loads(a.compatibility.read_text())
    preflight_plan=json.loads((a.preflight.parent/'plan.json').read_text())
    if digest(a.binary)!=preflight_plan['binary_sha'] or digest(a.verifier)!=preflight_plan['verifier_sha']:raise ValueError('Preflight binary binding mismatch')
    if accepted['status']!='CLI_NATIVE_RELOAD_AND_LEGACY_PASS' or len(accepted['results'])!=7 or reject['status']!='ALL_REJECTED' or len(compat['results'])!=2:raise ValueError('Preflight acceptance missing')
    dispatch=Path('/mnt/3rd900/Projects/PyTorchCPP/build-hf-state-reference-20261128')/('research_dispatch_'+hashlib.sha256(str(root).encode()).hexdigest()[:12]);dispatch.mkdir(exist_ok=False)
    jobs=[]
    for family in FAMILIES:
        previous=family+'_rate_hold_v1_s42';bundle=old/'fits'/previous/'bundles'/previous;c=json.loads((bundle/'experiment_config.json').read_text());control=root/'controls'/family;control.mkdir();shutil.copy2(bundle/'experiment_config.json',control/'config.json');shutil.copy2(old/'fits'/previous/'validation_predictions.csv',control/'validation.csv')
        name='observed_state_'+family+'_s42';c.update(experiment_id=name,hydrofusion_reference_recipe='observed_state_trainselected_v1',hydrofusion_native_manifest_path=str(root/'prepared_input/native_input_manifest.json'),hydrofusion_preissue_rain_path=str(root/'weather/preissue_rain.csv'))
        cp=dispatch/(name+'.json');write_new(cp,c);shutil.copy2(cp,root/'configs'/cp.name);batch=dispatch/(name+'.batch');batch.write_text(f'{family} {cp.name}\n');shutil.copy2(batch,root/'configs'/batch.name)
        jobs.append(dict(name=name,family=family,config=str(cp),batch=str(batch),control_config=str(control/'config.json'),control_predictions=str(control/'validation.csv')))
    for src in [Path(__file__),HERE/'run_hydrofusion_six_fit_screen.py',HERE/'run_hydrofusion_preissue_screen.py',HERE/'evaluate_causal_forecast_methods.py',a.preflight,a.rejections,a.compatibility]:shutil.copy2(src,root/'provenance'/src.name)
    repo=HERE.parents[2];source=inventory(repo);snapshot=root/'provenance/source_snapshot.zip'
    with zipfile.ZipFile(snapshot,'x',zipfile.ZIP_DEFLATED) as archive:
        for name,value in source.items():
            data=(repo/name).read_bytes()
            if hashlib.sha256(data).hexdigest()!=value:raise ValueError('Source changed while archiving')
            archive.writestr(name,data)
    with zipfile.ZipFile(snapshot) as archive:
        if any(hashlib.sha256(archive.read(name)).hexdigest()!=value for name,value in source.items()):raise ValueError('Source archive mismatch')
    write_new(root/'provenance/postbuild_source_inventory.json',{'scope':'Postbuild inventory captured before research launch; not misrepresented as precompile receipt','sources':source,'source_commit':subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),'compiler':compile_identity(a.binary.parent/'Makefile')})
    (root/'provenance/pending_source.diff').write_text(subprocess.check_output(['git','-C',str(repo),'diff','--binary','HEAD'],text=True))
    pins=[p for folder in ['prepared_input','weather','executables','configs','provenance','controls'] for p in (root/folder).rglob('*') if p.is_file()]+[root/'support.csv',Path(__file__),HERE/'run_hydrofusion_six_fit_screen.py',HERE/'run_hydrofusion_preissue_screen.py',HERE/'evaluate_causal_forecast_methods.py']+[Path(j[k]) for j in jobs for k in ['config','batch']]
    plan=dict(schema='HydroFusionObservedStatePilot-v1',authorization='Human takeover and continue toward goal; NEW finite stage after native preflight',jobs=jobs,limits=LIMITS,binary=str(root/'executables/HydroBatch'),verifier=str(root/'executables/native_reload'),neural_fits=2,test_rows=0,no_retries=True,no_automatic_expansion=True,gates={'nse_gain':.02,'r_squared_gain':.01,'mae_max_ratio':1.02,'high_flow_max_ratio':1.02,'absolute_pbias_increase_points':2},pins={str(p):digest(p) for p in pins},limitations=['Reused2017validation, not blind generalization.','Prior TRAIN-selected physical state reset, idealized origin-Q availability.','Reference treatment includes correctly TRAIN-fitted target scaler; not physics-only attribution.','Single seed pilot; goal not confirmed across seeds.','One-year2015skill remains separate and unsolved.'])
    write_new(root/'screen_plan.json',plan);verify(plan);print('Two-fit plan frozen; not launched')
def score(rows,common,q90):
    if set(rows)!=set(common) or any(rows[x][0]!=common[x] for x in rows):raise ValueError('Support/truth mismatch')
    x=sorted(rows);obs=[rows[i][0] for i in x];pred=[rows[i][1] for i in x];out=metrics(obs,pred,q90);out['r_squared']=statistics.correlation(obs,pred)**2 if statistics.pstdev(pred)>0 else None;return out

def launch(a):
    root=a.root;plan=json.loads((root/'screen_plan.json').read_text());verify(plan);common=support(root);v=sorted(common['train'].values());q=(len(v)-1)*.9;i=int(q);q90=v[i]+(v[i+1]-v[i])*(q-i)
    write_new(root/'launch_claim.json',{'plan_sha256':digest(root/'screen_plan.json'),'fits':2,'no_retries':True});(root/'fits').mkdir(exist_ok=False);done=[];env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='',MALLOC_ARENA_MAX='2')
    try:
        for j in plan['jobs']:
            verify(plan);fit=root/'fits'/j['name'];fit.mkdir();write_new(fit/'launch_claim.json',{'config_sha256':digest(j['config']),'charged_fit':1});print('START '+j['name'],flush=True)
            receipt=bounded_fit([plan['binary'],j['batch'],str(fit/'bundles')],fit,env,LIMITS);bundle=fit/'bundles'/j['name']
            history=list(csv.DictReader((bundle/'training_history.csv').open()));losses=[float(z['validation_loss']) for z in history]
            if len(history)!=50 or [int(z['epoch']) for z in history]!=list(range(1,51)) or not all(math.isfinite(x) for x in losses+[float(z['training_loss']) for z in history]) or [i for i,z in enumerate(history) if z['selected_checkpoint']=='1']!=[min(range(50),key=lambda i:losses[i])]:raise ValueError('Invalid training/checkpoint history')
            with (fit/'fresh_reload.log').open('x') as log:subprocess.run([plan['verifier'],str(bundle),str(fit/'validation_predictions.csv')],stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=3600)
            prediction=load_predictions(fit/'validation_predictions.csv',j['family'],'validation');exported=load_predictions(bundle/'predictions.csv',j['family'],'validation')
            for path,rows in [(bundle/'predictions.csv',exported),(fit/'validation_predictions.csv',prediction)]:
                if len(list(csv.DictReader(path.open())))!=len(rows):raise ValueError('Duplicate or extra prediction rows')
                score(rows,common['validation'],q90)
            control=score(load_predictions(j['control_predictions'],j['family'],'validation'),common['validation'],q90);candidate=score(prediction,common['validation'],q90);g=plan['gates']
            checks={'nse':candidate['nse']>=control['nse']+g['nse_gain'],'r_squared':candidate['r_squared'] is not None and candidate['r_squared']>=control['r_squared']+g['r_squared_gain'],'mae':candidate['mae']<=control['mae']*g['mae_max_ratio'],'high_flow':candidate['high_flow_rmse']<=control['high_flow_rmse']*g['high_flow_max_ratio'],'bias':abs(candidate['pbias_percent'])<=abs(control['pbias_percent'])+g['absolute_pbias_increase_points']}
            if directory_bytes(fit)>LIMITS['artifact_bytes_per_fit']:raise ValueError('Artifact size cap')
            receipt.update(control=control,candidate=candidate,checks=checks,advanced=all(checks.values()),sha256={str(p.relative_to(fit)):digest(p) for p in fit.rglob('*') if p.is_file()});write_new(fit/'completion.json',receipt);done.append({'name':j['name'],'candidate':candidate,'control':control,'checks':checks,'advanced':all(checks.values())});print('VERIFIED '+j['name']+' '+json.dumps(done[-1]),flush=True)
        write_new(root/'screen_completion.json',{'completed':done,'plan_sha256':digest(root/'screen_plan.json'),'no_automatic_expansion':True,'test_rows':0})
    except BaseException as e:write_new(root/'screen_failure.json',{'completed':done,'error':repr(e),'no_retry':True});raise
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--launch',action='store_true');ap.add_argument('--prior',type=Path);ap.add_argument('--binary',type=Path);ap.add_argument('--verifier',type=Path);ap.add_argument('--preflight',type=Path);ap.add_argument('--rejections',type=Path);ap.add_argument('--compatibility',type=Path);a=ap.parse_args()
    if a.launch:launch(a)
    else:prepare(a)
