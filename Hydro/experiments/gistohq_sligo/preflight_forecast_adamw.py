#!/usr/bin/env python3
"""Finite fabricated-native AdamW acceptance; preserves old forecast defaults."""
import argparse,json,hashlib,subprocess,os,csv,shutil
from pathlib import Path
from check_state_reference_rejections import refresh
FAMILIES=['ffn_causal_forecast','lstm_hydrofusion','ffn_physical_forecast','lstm_physical_forecast','pinn_causal_forecast']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('binary',type=Path);ap.add_argument('verifier',type=Path);ap.add_argument('prior',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--dispatch',type=Path,required=True);a=ap.parse_args();a.output.mkdir(exist_ok=False);a.dispatch.mkdir(exist_ok=False);jobs=[];done=[];env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
    for f in FAMILIES:
        old='native_'+f+'_rate_hold_v1';base=json.loads((a.prior/'configs'/(old+'.json')).read_text());manifest=json.loads(Path(base['hydrofusion_native_manifest_path']).read_text());assert base['epochs']==3 and manifest['end_interval_x_exclusive']<=300 and manifest['catchment_area_source']=='fabricated geometry only'
        for regularized in ([False] if f=='pinn_causal_forecast' else [False,True]):
            name=('adamw_' if regularized else '')+old;c=dict(base,experiment_id=name)
            if regularized:c.update(optimizer='adamw',weight_decay=.1)
            cfg=a.dispatch/(name+'.json');cfg.write_text(json.dumps(c,indent=2)+'\n');batch=a.dispatch/(name+'.batch');batch.write_text(f'{f} {cfg.name}\n');jobs.append({'family':f,'id':name,'regularized':regularized,'config':str(cfg),'sha':sha(cfg),'batch':str(batch),'old_bundle':str(a.prior/old/old)})
    (a.output/'plan.json').write_text(json.dumps({'synthetic_only':True,'fits':8,'physical_runs':1,'epochs':3,'no_retries':True,'binary_sha':sha(a.binary),'verifier_sha':sha(a.verifier),'jobs':jobs},indent=2)+'\n')
    try:
        for j in jobs:
            assert sha(j['config'])==j['sha'];b=a.output/j['id']/j['id']
            with (a.output/(j['id']+'.log')).open('x') as log:subprocess.run([str(a.binary),j['batch'],str(a.output/j['id'])],stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=180)
            with (a.output/(j['id']+'_reload.log')).open('x') as log:subprocess.run([str(a.verifier),str(b),str(a.output/(j['id']+'_validation.csv'))],stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=180)
            if not j['regularized']:assert (b/'predictions.csv').read_bytes()==(Path(j['old_bundle'])/'predictions.csv').read_bytes(),'Default prediction drift'
            else:
                model=list(csv.DictReader((b/'models.csv').open()));assert len(model)==1 and model[0]['format']=='hydrofusion-forecast-v8'
                bad=a.output/('corrupt_decay_'+j['family']);shutil.copytree(b,bad);p=bad/'experiment_config.json';c=json.loads(p.read_text());c['weight_decay']=.2;p.write_text(json.dumps(c,indent=2)+'\n');refresh(bad,p.name)
                run=subprocess.run([str(a.verifier),str(bad),str(a.output/(j['id']+'_corrupt.csv'))],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,timeout=120);(a.output/(j['id']+'_corrupt.log')).write_text(run.stdout);assert run.returncode and 'Forecast checkpoint recipe/scale mismatch' in run.stdout
            done.append({'id':j['id'],'regularized':j['regularized'],'prediction_sha':sha(b/'predictions.csv')})
        (a.output/'completion.json').write_text(json.dumps({'status':'ADAMW_CLI_RELOAD_DEFAULT_PASS','jobs':done,'old_families_byte_identical':5,'decay_corruptions_rejected':4,'research_fits':0},indent=2)+'\n');print('PASS9nativeCLI/reloads,5oldbytecomparisons,4recipe-corruptionrejections')
    except BaseException as e:(a.output/'failure.json').write_text(json.dumps({'error':repr(e),'completed':done,'no_retry':True},indent=2)+'\n');raise
if __name__=='__main__':main()
