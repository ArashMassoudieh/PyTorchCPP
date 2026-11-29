#!/usr/bin/env python3
"""Finite fabricated-native check: four unchanged-case comparisons + four new loss cases."""
import argparse,csv,json,hashlib,os,subprocess,zipfile
from pathlib import Path
from inspect_forecast_head_bounds import ArchiveReader

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('binary',type=Path);ap.add_argument('verifier',type=Path);ap.add_argument('prior_preflight',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--dispatch',type=Path,required=True);a=ap.parse_args();a.output.mkdir(exist_ok=False);a.dispatch.mkdir(exist_ok=False);jobs=[]
    for family in ['ffn_physical_forecast','lstm_physical_forecast']:
        for reference in ['legacy','state']:
            oldid='native_'+family+'_rate_hold_v1' if reference=='legacy' else 'state_'+family
            original=json.loads((a.prior_preflight/'configs'/(oldid+'.json')).read_text());m=json.loads(Path(original['hydrofusion_native_manifest_path']).read_text());assert m['end_interval_x_exclusive']<=300 and m['catchment_area_source']=='fabricated geometry only' and original['epochs']==3
            for loss in ['log_flow_mse_v2','shared_log_flow_mse_v3']:
                eid=oldid if loss=='log_flow_mse_v2' else 'common_'+reference+'_'+family;c=dict(original,experiment_id=eid,hydrofusion_objective=loss);cfg=a.dispatch/(eid+'.json');cfg.write_text(json.dumps(c,indent=2)+'\n');batch=a.dispatch/(eid+'.batch');batch.write_text(f'{family} {cfg.name}\n');jobs.append({'family':family,'id':eid,'config':str(cfg),'config_sha':sha(cfg),'batch':str(batch),'new_loss':loss=='shared_log_flow_mse_v3','old_bundle':str(a.prior_preflight/oldid/oldid)})
    (a.output/'plan.json').write_text(json.dumps({'fits':8,'epochs':3,'synthetic_native_only':True,'no_retries':True,'binary_sha':sha(a.binary),'verifier_sha':sha(a.verifier),'jobs':jobs},indent=2)+'\n');done=[];scales=[];env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
    try:
        for j in jobs:
            assert sha(j['config'])==j['config_sha'];out=a.output/j['id'];bundle=out/j['id']
            with (a.output/(j['id']+'.log')).open('x') as log:subprocess.run([str(a.binary),j['batch'],str(out)],stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=180)
            with (a.output/(j['id']+'_reload.log')).open('x') as log:subprocess.run([str(a.verifier),str(bundle),str(a.output/(j['id']+'_validation.csv'))],stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=180)
            if not j['new_loss']:assert (bundle/'predictions.csv').read_bytes()==(Path(j['old_bundle'])/'predictions.csv').read_bytes(),'Legacy loss predictions changed'
            else:
                with zipfile.ZipFile(bundle/'models'/(j['family']+'.pt')) as z:checkpoint=ArchiveReader(z).load()
                scales.append(checkpoint.training_log_scale.values()[0]);assert json.loads((bundle/'experiment_config.json').read_text())['hydrofusion_objective']=='shared_log_flow_mse_v3'
            done.append({'id':j['id'],'new_loss':j['new_loss'],'prediction_sha':sha(bundle/'predictions.csv')})
        assert len(scales)==4 and max(scales)-min(scales)<1e-12,'Log normalizer differs across arms/families'
        (a.output/'completion.json').write_text(json.dumps({'status':'COMMON_LOG_NATIVE_PREFLIGHT_PASS','jobs':done,'common_log_scales':scales,'legacy_byte_identical':4},indent=2)+'\n');print('PASS8nativeCLI/reloads,4legacybytecomparisons,4identicalTRAINlogscales')
    except BaseException as e:(a.output/'failure.json').write_text(json.dumps({'error':repr(e),'completed':done,'no_retry':True},indent=2)+'\n');raise
if __name__=='__main__':main()
