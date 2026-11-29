#!/usr/bin/env python3
"""Distinct fixed four-fit inner-TRAIN causal reference contrast; no outer-year scoring."""
import argparse,csv,hashlib,json,math,os,shutil,subprocess,zipfile,statistics
from pathlib import Path
from decimal import Decimal
from prepare_hydrofusion_search_slice import prepare as crop
from run_hydrofusion_six_fit_screen import bounded_fit,digest,write_new,directory_bytes
from run_hydrofusion_preissue_screen import LIMITS
from build_hydrofusion_frozen import inventory
from evaluate_causal_forecast_methods import metrics
HERE=Path(__file__).resolve().parent
FAMILIES=['ffn_physical_forecast','lstm_physical_forecast']
def support(root):
    out={'train':{},'validation':{}}
    with (root/'support.csv').open() as f:
        for z in csv.DictReader(f):
            x=Decimal(z['target_x']);assert x.is_finite() and x==x.to_integral_value();x=int(x);s=z['split'];assert s in out and (0<x<=4343 if s=='train' else 4343<x<=6551);assert x not in out[s];y=float(z['observed']);assert math.isfinite(y) and y>=0;out[s][x]=y
    assert min(map(len,out.values()))>100;return out
def verify(plan):
    assert plan['limits']==LIMITS and len(plan['jobs'])==4
    assert {(j['family'],j['reference']) for j in plan['jobs']}=={(f,d) for f in FAMILIES for d in ['legacy_reference_v1','reliability_anchor_v1']}
    for p,h in plan['pins'].items():assert digest(p)==h,p
    for j in plan['jobs']:
        c=json.loads(Path(j['config']).read_text());expected={'epochs':50,'train_end_x':4343,'validation_end_x':6551,'test_end_x':17544,'optimizer':'adamw','weight_decay':0.,'hydrofusion_reference_recipe':j['reference'],'hidden_layers':'32','random_seed':42,'shuffle_training':False,'hydrofusion_checkpoint_selection':'best_validation_v1','hydrofusion_objective':'shared_log_flow_mse_v3','hydrofusion_development_only':True}
        assert all(c[k]==v for k,v in expected.items())
        for stem in ['hydrofusion_native_manifest','hydrofusion_preissue_rain']:assert digest(c[stem+'_path'])==c[stem+'_sha256']
def prepare(a):
    r=a.root;r.mkdir(exist_ok=False)
    accepted=json.loads(a.preflight.read_text());pp=json.loads((a.preflight.parent/'plan.json').read_text())
    assert accepted['status']=='PASS' and accepted['legacy_byte_identical']==5 and accepted['schema_rejections']==2
    assert digest(a.binary)==pp['binary_sha'] and digest(a.verifier)==pp['verifier_sha']
    parent=json.loads((a.prior/'screen_plan.json').read_text())
    assert (a.prior/'independent_final_check.json').exists()
    for path,h in parent['pins'].items():assert digest(path)==h
    for name in ['executables','configs','provenance']:(r/name).mkdir()
    shutil.copy2(a.prior/'support.csv',r/'support.csv')
    assert {k:len(v) for k,v in support(r).items()}=={'train':2131,'validation':2023}
    for src,name in [(a.binary,'HydroBatch'),(a.verifier,'verifier')]:shutil.copy2(src,r/'executables'/name)
    dispatch=HERE.parents[2]/'build-hf-state-reference-20261128'/('reliability_inner_'+hashlib.sha256(str(r).encode()).hexdigest()[:12]);dispatch.mkdir(exist_ok=False);jobs=[]
    for family in FAMILIES:
        original=next(j for j in parent['jobs'] if j['family']==family and j['decay']==0)
        base=json.loads(Path(original['config']).read_text())
        assert base.get('hydrofusion_reference_recipe','legacy_reference_v1')=='legacy_reference_v1'
        for reference in ['legacy_reference_v1','reliability_anchor_v1']:
            name='inner_'+family+('_legacy' if reference=='legacy_reference_v1' else '_reliability')
            c=dict(base,experiment_id=name,hydrofusion_objective='shared_log_flow_mse_v3',hydrofusion_reference_recipe=reference)
            cfg=dispatch/(name+'.json');write_new(cfg,c);batch=dispatch/(name+'.batch');batch.write_text(f'{family} {cfg.name}\n');shutil.copy2(cfg,r/'configs'/cfg.name);shutil.copy2(batch,r/'configs'/batch.name);jobs.append(dict(name=name,family=family,reference=reference,config=str(cfg),batch=str(batch)))
    repo=HERE.parents[2];sources=inventory(repo)
    with zipfile.ZipFile(r/'provenance/source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name,h in sources.items():
            raw=(repo/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==h;z.writestr(name,raw)
    with zipfile.ZipFile(r/'provenance/source_snapshot.zip') as z:assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in sources.items())
    write_new(r/'provenance/postbuild_source_inventory.json',{'scope':'postbuild/prelaunch, not precompile identity proof','sources':sources})
    paths=[f for folder in ['executables','configs','provenance'] for f in (r/folder).rglob('*') if f.is_file()]+[r/'support.csv',Path(__file__),HERE/'run_hydrofusion_six_fit_screen.py',HERE/'evaluate_causal_forecast_methods.py',a.preflight]+[Path(j[k]) for j in jobs for k in ['config','batch']]
    pins=dict(parent['pins']);pins.update({str(f):digest(f) for f in paths})
    plan=dict(schema='InnerReliabilityReferenceContrast-v1',authorization='Human explicit autonomous continuation; distinct reference-only hypothesis after native acceptance',hypothesis='Causal disagreement gate improves hybrid generalization; common physical-log loss removes target-scale weighting confound',jobs=jobs,limits=LIMITS,binary=str(r/'executables/HydroBatch'),verifier=str(r/'executables/verifier'),support_counts={'train':2131,'validation':2023},fits=4,outer_validation_rows=0,test_rows=0,no_retries=True,no_automatic_expansion=True,gates=parent['gates'],pins=pins,limitations=['Only original2015TRAIN chronological inner folds; no Oct-Dec or test','Seed42 only; not final1yr/10yr evidence','Original free physical baseline unchanged; all-five goal remains'])
    write_new(r/'screen_plan.json',plan);verify(plan);print('PREPARED4NEW reference-only innerfits')
def scores(path,family,truth,q90):
    obs=[];pred=[];seen=set()
    with path.open() as f:
        for z in csv.DictReader(f):
            x=Decimal(z['x']);assert x.is_finite() and x==x.to_integral_value();x=int(x);assert 4343<x<=6551 and x in truth and x not in seen and z['split']=='validation' and z['approach']==family;seen.add(x);y=float(z['observed']);p=float(z['predicted']);assert y==truth[x] and math.isfinite(p) and p>=0;obs.append(y);pred.append(p)
    assert seen==set(truth);m=metrics(obs,pred,q90);m['r_squared']=statistics.correlation(obs,pred)**2 if statistics.pstdev(pred)>0 else None;return m
def launch(a):
    r=a.root;p=json.loads((r/'screen_plan.json').read_text());verify(p);data=support(r);v=sorted(data['train'].values());t=.9*(len(v)-1);i=int(t);q90=v[i]+(v[i+1]-v[i])*(t-i);write_new(r/'launch_claim.json',{'plan_sha256':digest(r/'screen_plan.json'),'fits':4,'no_retries':True});(r/'fits').mkdir(exist_ok=False);done=[];env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='',MALLOC_ARENA_MAX='2')
    try:
        for j in p['jobs']:
            verify(p);fit=r/'fits'/j['name'];fit.mkdir();write_new(fit/'launch_claim.json',{'config_sha256':digest(j['config']),'charged_fit':1});print('START',j['name'],flush=True);receipt=bounded_fit([p['binary'],j['batch'],str(fit/'bundles')],fit,env,LIMITS);bundle=fit/'bundles'/j['name'];history=list(csv.DictReader((bundle/'training_history.csv').open()));losses=[float(z['validation_loss']) for z in history];assert len(history)==50 and all(math.isfinite(x) for x in losses) and [i for i,z in enumerate(history) if z['selected_checkpoint']=='1']==[min(range(50),key=lambda i:losses[i])]
            with (fit/'fresh_reload.log').open('x') as log:subprocess.run([p['verifier'],str(bundle),str(fit/'validation_predictions.csv')],stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=1800)
            m=scores(fit/'validation_predictions.csv',j['family'],data['validation'],q90);scores(bundle/'predictions.csv',j['family'],data['validation'],q90);assert directory_bytes(fit)<LIMITS['artifact_bytes_per_fit'];receipt.update(score=m,sha256={str(f.relative_to(fit)):digest(f) for f in fit.rglob('*') if f.is_file()});write_new(fit/'completion.json',receipt);done.append(dict(name=j['name'],family=j['family'],reference=j['reference'],score=m));print('VERIFIED',j['name'],json.dumps(m),flush=True)
        decisions=[];g=p['gates']
        for family in FAMILIES:
            baseline=next(x['score'] for x in done if x['family']==family and x['reference']=='legacy_reference_v1');candidate=next(x['score'] for x in done if x['family']==family and x['reference']=='reliability_anchor_v1');checks={'nse':candidate['nse']>=baseline['nse']+g['nse_gain'],'r_squared':candidate['r_squared'] is not None and baseline['r_squared'] is not None and candidate['r_squared']>=baseline['r_squared']+g['r_squared_gain'],'mae':candidate['mae']<=baseline['mae']*g['mae_max_ratio'],'high_flow':candidate['high_flow_rmse']<=baseline['high_flow_rmse']*g['high_flow_max_ratio'],'bias':abs(candidate['pbias_percent'])<=abs(baseline['pbias_percent'])+g['absolute_pbias_increase_points']};decisions.append(dict(family=family,checks=checks,qualified=all(checks.values())))
        write_new(r/'screen_completion.json',{'completed':done,'decisions':decisions,'plan_sha256':digest(r/'screen_plan.json'),'outer_validation_rows':0,'test_rows':0,'no_automatic_expansion':True})
    except BaseException as e:write_new(r/'screen_failure.json',{'error':repr(e),'completed':done,'no_retry':True});raise
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--launch',action='store_true')
    for n in ['prior','binary','verifier','probe','preflight']:ap.add_argument('--'+n,type=Path)
    a=ap.parse_args();launch(a) if a.launch else prepare(a)
