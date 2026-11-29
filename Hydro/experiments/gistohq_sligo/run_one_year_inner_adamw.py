#!/usr/bin/env python3
"""Distinct fixed eight-fit inner-TRAIN regularization contrast; no outer-year scoring."""
import argparse,csv,hashlib,json,math,os,shutil,subprocess,zipfile,statistics
from pathlib import Path
from decimal import Decimal
from prepare_hydrofusion_search_slice import prepare as crop
from run_hydrofusion_six_fit_screen import bounded_fit,digest,write_new,directory_bytes
from run_hydrofusion_preissue_screen import LIMITS
from build_hydrofusion_frozen import inventory
from evaluate_causal_forecast_methods import metrics
HERE=Path(__file__).resolve().parent
FAMILIES=['ffn_causal_forecast','lstm_hydrofusion','ffn_physical_forecast','lstm_physical_forecast']
def support(root):
    out={'train':{},'validation':{}}
    with (root/'support.csv').open() as f:
        for z in csv.DictReader(f):
            x=Decimal(z['target_x']);assert x.is_finite() and x==x.to_integral_value();x=int(x);s=z['split'];assert s in out and (0<x<=4343 if s=='train' else 4343<x<=6551);assert x not in out[s];y=float(z['observed']);assert math.isfinite(y) and y>=0;out[s][x]=y
    assert min(map(len,out.values()))>100;return out
def verify(plan):
    assert plan['limits']==LIMITS and len(plan['jobs'])==8
    assert {(j['family'],j['decay']) for j in plan['jobs']}=={(f,d) for f in FAMILIES for d in [0.,.1]}
    for p,h in plan['pins'].items():assert digest(p)==h,p
    for j in plan['jobs']:
        c=json.loads(Path(j['config']).read_text());expected={'epochs':50,'train_end_x':4343,'validation_end_x':6551,'test_end_x':17544,'optimizer':'adamw','weight_decay':j['decay'],'hidden_layers':'32','random_seed':42,'shuffle_training':False,'hydrofusion_checkpoint_selection':'best_validation_v1','hydrofusion_objective':'log_flow_mse_v2','hydrofusion_development_only':True}
        assert all(c[k]==v for k,v in expected.items())
        for stem in ['hydrofusion_native_manifest','hydrofusion_preissue_rain']:assert digest(c[stem+'_path'])==c[stem+'_sha256']
def prepare(a):
    r=a.root;r.mkdir(exist_ok=False)
    accepted=json.loads(a.preflight.read_text());pp=json.loads((a.preflight.parent/'plan.json').read_text());assert accepted['status']=='ADAMW_CLI_RELOAD_DEFAULT_PASS' and accepted['old_families_byte_identical']==5 and accepted['decay_corruptions_rejected']==4
    assert digest(a.binary)==pp['binary_sha'] and digest(a.verifier)==pp['verifier_sha']
    native=crop(a.prior/'native/native_input_manifest.json',r/'native',6551)
    for name in ['weather','executables','configs','provenance']:(r/name).mkdir()
    parent=a.prior/'weather/preissue_rain.csv';weather=r/'weather/preissue_rain.csv'
    with parent.open() as inp,weather.open('x') as out:
        out.write(next(inp));expected=1
        for line in inp:
            token=line.partition(',')[0];assert token.isdecimal() and int(token)==expected
            if expected>6551:break
            out.write(line);expected+=1
        assert expected==6552
    weather_meta=r/'weather/preissue_rain_provenance.json';write_new(weather_meta,{'schema':'InnerTrainingRainPrefix-v1','prefix_target_end_x':6551,'parent_csv_sha256':digest(parent),'parent_provenance_sha256':digest(parent.parent/'preissue_rain_provenance.json'),'parent_provenance':json.loads((parent.parent/'preissue_rain_provenance.json').read_text())})
    for src,name in [(a.binary,'HydroBatch'),(a.verifier,'verifier'),(a.probe,'feature_probe')]:shutil.copy2(src,r/'executables'/name)
    base=json.loads((a.prior/'configs/y1_ffn_causal_forecast_h32_s42.json').read_text());base.update(epochs=50,train_end_x=4343,validation_end_x=6551,test_end_x=17544,hydrofusion_native_manifest_path=str(native),hydrofusion_native_manifest_sha256=digest(native),hydrofusion_preissue_rain_path=str(weather),hydrofusion_preissue_rain_sha256=digest(weather),hydrofusion_preissue_rain_provenance_sha256=digest(weather_meta))
    probe=r/'feature_config.json';write_new(probe,base)
    with (r/'feature_preflight.log').open('x') as log:subprocess.run([str(r/'executables/feature_probe'),str(probe),str(r/'support.csv')],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=''))
    counts={k:len(v) for k,v in support(r).items()};dispatch=HERE.parents[2]/'build-hf-state-reference-20261128'/('inner_adamw_'+hashlib.sha256(str(r).encode()).hexdigest()[:12]);dispatch.mkdir(exist_ok=False);jobs=[]
    for f in FAMILIES:
        original=json.loads((a.prior/'configs'/('y1_'+f+'_h32_s42.json')).read_text())
        for decay in [0.,.1]:
            name='inner_'+f+('_wd0' if decay==0 else '_wd01');c=dict(original,**{k:v for k,v in base.items() if k in ['epochs','train_end_x','validation_end_x','test_end_x'] or k.startswith('hydrofusion_native_manifest') or k.startswith('hydrofusion_preissue_rain_path') or k.startswith('hydrofusion_preissue_rain_sha') or k.startswith('hydrofusion_preissue_rain_provenance')});c.update(experiment_id=name,optimizer='adamw',weight_decay=decay)
            cfg=dispatch/(name+'.json');write_new(cfg,c);batch=dispatch/(name+'.batch');batch.write_text(f'{f} {cfg.name}\n');shutil.copy2(cfg,r/'configs'/cfg.name);shutil.copy2(batch,r/'configs'/batch.name);jobs.append({'name':name,'family':f,'decay':decay,'config':str(cfg),'batch':str(batch)})
    for src in [Path(__file__),HERE/'run_hydrofusion_six_fit_screen.py',HERE/'run_hydrofusion_preissue_screen.py',HERE/'evaluate_causal_forecast_methods.py',a.preflight]:shutil.copy2(src,r/'provenance'/src.name)
    repo=HERE.parents[2];sources=inventory(repo)
    with zipfile.ZipFile(r/'provenance/source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name,h in sources.items():
            raw=(repo/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==h;z.writestr(name,raw)
    with zipfile.ZipFile(r/'provenance/source_snapshot.zip') as z:assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in sources.items())
    write_new(r/'provenance/postbuild_source_inventory.json',{'scope':'Postbuild/prelaunch, not precompile identity proof','sources':sources})
    paths=[p for folder in ['native','weather','executables','configs','provenance'] for p in (r/folder).rglob('*') if p.is_file()]+[r/'support.csv',probe,Path(__file__),HERE/'run_hydrofusion_six_fit_screen.py',HERE/'evaluate_causal_forecast_methods.py']+[Path(j[k]) for j in jobs for k in ['config','batch']]
    p={'schema':'FirstYearInnerAdamWContrast-v1','authorization':'Human autonomous goal continuation after no-fit learning-gap diagnosis and native preflight','hypothesis':'Decoupled weight decay reduces first-year hybrid generalization gap; compare AdamW decay0 versus0.1 with identical training trajectory settings. Not inferred causal from old200epoch scores.','jobs':jobs,'limits':LIMITS,'binary':str(r/'executables/HydroBatch'),'verifier':str(r/'executables/verifier'),'support_counts':counts,'fits':8,'outer_validation_rows':0,'test_rows':0,'no_retries':True,'no_automatic_expansion':True,'gates':{'nse_gain':.02,'r_squared_gain':.01,'mae_max_ratio':1.02,'high_flow_max_ratio':1.02,'absolute_pbias_increase_points':2},'pins':{str(f):digest(f) for f in paths},'limitations':['Only original2015Jan-SepTRAIN; Jan-JuninnerTRAIN/Jul-SepinnerVAL.','No Oct-Decouterfit or evaluation in this claim.','Seed42only; parameterregularization hypothesis not proven skill.','Purephysicalbaseline needs a distinct structural hypothesis.','No ten-year input acceptance or reserved access.']};write_new(r/'screen_plan.json',p);verify(p);print('PREPARED8NEW innerfits',counts)
def scores(path,family,truth,q90):
    obs=[];pred=[];seen=set()
    with path.open() as f:
        for z in csv.DictReader(f):
            x=Decimal(z['x']);assert x.is_finite() and x==x.to_integral_value();x=int(x);assert 4343<x<=6551 and x in truth and x not in seen and z['split']=='validation' and z['approach']==family;seen.add(x);y=float(z['observed']);p=float(z['predicted']);assert y==truth[x] and math.isfinite(p) and p>=0;obs.append(y);pred.append(p)
    assert seen==set(truth);m=metrics(obs,pred,q90);m['r_squared']=statistics.correlation(obs,pred)**2 if statistics.pstdev(pred)>0 else None;return m
def launch(a):
    r=a.root;p=json.loads((r/'screen_plan.json').read_text());verify(p);data=support(r);v=sorted(data['train'].values());t=.9*(len(v)-1);i=int(t);q90=v[i]+(v[i+1]-v[i])*(t-i);write_new(r/'launch_claim.json',{'plan_sha256':digest(r/'screen_plan.json'),'fits':8,'no_retries':True});(r/'fits').mkdir(exist_ok=False);done=[];env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='',MALLOC_ARENA_MAX='2')
    try:
        for j in p['jobs']:
            verify(p);fit=r/'fits'/j['name'];fit.mkdir();write_new(fit/'launch_claim.json',{'config_sha256':digest(j['config']),'charged_fit':1});print('START',j['name'],flush=True);receipt=bounded_fit([p['binary'],j['batch'],str(fit/'bundles')],fit,env,LIMITS);bundle=fit/'bundles'/j['name'];history=list(csv.DictReader((bundle/'training_history.csv').open()));losses=[float(z['validation_loss']) for z in history];assert len(history)==50 and all(math.isfinite(x) for x in losses) and [i for i,z in enumerate(history) if z['selected_checkpoint']=='1']==[min(range(50),key=lambda i:losses[i])]
            with (fit/'fresh_reload.log').open('x') as log:subprocess.run([p['verifier'],str(bundle),str(fit/'validation_predictions.csv')],stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=1800)
            m=scores(fit/'validation_predictions.csv',j['family'],data['validation'],q90);scores(bundle/'predictions.csv',j['family'],data['validation'],q90);assert directory_bytes(fit)<LIMITS['artifact_bytes_per_fit'];receipt.update(score=m,sha256={str(f.relative_to(fit)):digest(f) for f in fit.rglob('*') if f.is_file()});write_new(fit/'completion.json',receipt);done.append(dict(name=j['name'],family=j['family'],decay=j['decay'],score=m));print('VERIFIED',j['name'],json.dumps(m),flush=True)
        decisions=[];g=p['gates']
        for family in FAMILIES:
            baseline=next(x['score'] for x in done if x['family']==family and x['decay']==0);candidate=next(x['score'] for x in done if x['family']==family and x['decay']==.1);checks={'nse':candidate['nse']>=baseline['nse']+g['nse_gain'],'r_squared':candidate['r_squared'] is not None and baseline['r_squared'] is not None and candidate['r_squared']>=baseline['r_squared']+g['r_squared_gain'],'mae':candidate['mae']<=baseline['mae']*g['mae_max_ratio'],'high_flow':candidate['high_flow_rmse']<=baseline['high_flow_rmse']*g['high_flow_max_ratio'],'bias':abs(candidate['pbias_percent'])<=abs(baseline['pbias_percent'])+g['absolute_pbias_increase_points']};decisions.append(dict(family=family,checks=checks,qualified=all(checks.values())))
        write_new(r/'screen_completion.json',{'completed':done,'decisions':decisions,'plan_sha256':digest(r/'screen_plan.json'),'outer_validation_rows':0,'test_rows':0,'no_automatic_expansion':True})
    except BaseException as e:write_new(r/'screen_failure.json',{'error':repr(e),'completed':done,'no_retry':True});raise
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--launch',action='store_true')
    for n in ['prior','binary','verifier','probe','preflight']:ap.add_argument('--'+n,type=Path)
    a=ap.parse_args();launch(a) if a.launch else prepare(a)
