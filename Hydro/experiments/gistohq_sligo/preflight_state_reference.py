#!/usr/bin/env python3
"""Finite fabricated-native preflight, six tiny development fits + fixed physics.
No real observations or research fit. Old reference controls byte-compared.
"""
import argparse,csv,hashlib,json,os,subprocess
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('binary',type=Path);ap.add_argument('verifier',type=Path);ap.add_argument('old_audit',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--dispatch',type=Path,required=True);a=ap.parse_args()
    a.output.mkdir(exist_ok=False);env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
    families=['ffn_causal_forecast','lstm_hydrofusion','pinn_causal_forecast','ffn_physical_forecast','lstm_physical_forecast'];jobs=[]
    for family in families:
        eid='native_'+family+'_rate_hold_v1';old=a.old_audit/eid/eid;c=json.loads((old/'experiment_config.json').read_text())
        manifest=Path(c['hydrofusion_native_manifest_path']);meta=json.loads(manifest.read_text());assert meta['end_interval_x_exclusive']<=300 and meta['catchment_area_source']=='fabricated geometry only'
        assert c['epochs']==3 and c['validation_end_x']==220
        jobs.append((family,eid,c,old))
        if family in ['ffn_physical_forecast','lstm_physical_forecast']:
            new=dict(c,experiment_id='state_'+family,hydrofusion_reference_recipe='observed_state_trainselected_v1');jobs.append((family,new['experiment_id'],new,None))
    cfg=a.output/'configs';cfg.mkdir();a.dispatch.mkdir(exist_ok=False);declared=[]
    for family,eid,c,old in jobs:
        path=cfg/(eid+'.json');path.write_text(json.dumps(c,indent=2)+'\n');dispatch_config=a.dispatch/path.name;dispatch_config.write_bytes(path.read_bytes());batch=a.dispatch/(eid+'.batch');batch.write_text(f'{family} {dispatch_config.name}\n');declared.append({'family':family,'experiment':eid,'config':str(path),'config_sha256':sha(path),'batch':str(batch),'prior_bundle':str(old) if old else None})
    (a.output/'plan.json').write_text(json.dumps({'scope':'Fabricated native only','neural_fits':6,'epochs_each':3,'fixed_physical_runs':1,'no_retries':True,'binary_sha':sha(a.binary),'verifier_sha':sha(a.verifier),'jobs':declared},indent=2)+'\n')
    results=[]
    try:
        for j in declared:
            eid=j['experiment'];out=a.output/eid
            with (a.output/(eid+'.log')).open('x') as log:subprocess.run([str(a.binary),j['batch'],str(out)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
            bundle=out/eid
            with (a.output/(eid+'_reload.log')).open('x') as log:subprocess.run([str(a.verifier),str(bundle),str(a.output/(eid+'_validation.csv'))],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
            if j['prior_bundle']:
                assert (Path(j['prior_bundle'])/'predictions.csv').read_bytes()==(bundle/'predictions.csv').read_bytes(), 'Legacy predictions changed: '+eid
            results.append({'id':eid,'legacy_byte_identical':bool(j['prior_bundle']),'predictions_sha':sha(bundle/'predictions.csv')})
        (a.output/'completion.json').write_text(json.dumps({'status':'CLI_NATIVE_RELOAD_AND_LEGACY_PASS','results':results},indent=2)+'\n')
    except Exception as e:
        (a.output/'failure.json').write_text(json.dumps({'error':repr(e),'completed':results,'no_retry':True},indent=2)+'\n');raise
if __name__=='__main__':main()
