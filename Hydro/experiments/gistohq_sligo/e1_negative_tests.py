#!/usr/bin/env python3
"""E1 step 1 negative tests: every tampered input must make the replay tool stop (exit != 0) with the expected error. Only COPIES are tampered.
  e1_negative_tests.py REPLAY_BINARY E1_DIR SCRATCH_DIR EVIDENCE.json
Quick tests tamper the declaration or the extension inputs; replay-level tests tamper a COPY of one bundle (archived predictions modified / row missing /
row duplicated / non-finite) with the bundle's artifact manifest patched so the unchanged loader's own hash check passes and the tool's replay checks are exercised."""
import copy,hashlib,json,shutil,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tree(d):
    t={}
    for p in sorted(Path(d).rglob('*')):
        if p.is_file():t[p.relative_to(d).as_posix()]=sha(p)
    return t
def digest(t):return hashlib.sha256(''.join(f'{k}:{v}\n' for k,v in sorted(t.items())).encode()).hexdigest()
BIN,E1,SCR,EVID=Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4])
SCR.mkdir(parents=True,exist_ok=True)
NAME='m2018_train2015_ffn_causal_forecast_s42'
DECL=json.loads((E1/'declarations'/f'{NAME}.json').read_text());BUNDLE=Path(DECL['bundle']['path']);SLICED=Path(DECL['extension']['native_manifest_path']).parent;RAIN=Path(DECL['extension']['rain_csv_path'])
OTHER=json.loads((E1/'declarations/m2018_train2015_lstm_hydrofusion_s42.json').read_text())
def run(tag,decl,bundle=BUNDLE,pre_existing_report=False):
    d=SCR/tag;d.mkdir(exist_ok=True);dp=d/'declaration.json';dp.write_text(json.dumps(decl,indent=1));rp=d/'report.json'
    if pre_existing_report:rp.write_text('{}')
    elif rp.exists():rp.unlink()
    r=subprocess.run([str(BIN),str(bundle),str(dp),str(rp)],capture_output=True,text=True,timeout=1800)
    return r.returncode,(r.stderr+r.stdout).strip().splitlines()[-1] if (r.stderr+r.stdout).strip() else '',rp.exists() and rp.stat().st_size>2
def mod(f):
    d=copy.deepcopy(DECL);f(d);return d
def tampered_sliced(tag,edit):
    """copy of the sliced package with `edit(intervals_text, manifest_dict)`; returns a declaration whose hashes match the tampered files exactly."""
    out=SCR/f'pkg_{tag}';
    if out.exists():shutil.rmtree(out)
    shutil.copytree(SLICED,out);csv=(out/'intervals.csv').read_text();m=json.loads((out/'native_input_manifest.json').read_text())
    csv2,m2=edit(csv,m);(out/'intervals.csv').write_text(csv2);m2['interval_csv_sha256']=sha(out/'intervals.csv');(out/'native_input_manifest.json').write_text(json.dumps(m2,indent=2)+'\n')
    return mod(lambda d:d['extension'].update(native_manifest_path=str(out/'native_input_manifest.json'),native_manifest_sha256=sha(out/'native_input_manifest.json'),interval_csv_sha256=sha(out/'intervals.csv')))
def bundle_copy(tag,edit):
    out=SCR/f'bundle_{tag}'
    if out.exists():shutil.rmtree(out)
    shutil.copytree(BUNDLE,out);edit(out)
    lines=(out/'artifact_manifest.csv').read_text().splitlines();new=[]
    for l in lines:   # keep the unchanged loader's own manifest check satisfied for the tampered file so the TOOL's replay checks are what is exercised
        p=l.split(',')
        if len(p)==3 and p[0]!='file' and (out/p[0]).is_file():l=f'{p[0]},{(out/p[0]).stat().st_size},{sha(out/p[0])}'
        new.append(l)
    (out/'artifact_manifest.csv').write_text('\n'.join(new)+'\n')
    t=tree(out);d=mod(lambda d:d['bundle'].update(bundle_tree_digest=digest(t),config_sha256=sha(out/'experiment_config.json'),checkpoint_sha256=sha(next((out/'models').iterdir()))))
    return out,d
def _rows(b):
    L=(b/'predictions.csv').read_text().splitlines();return L[0],[l.split(',') for l in L[1:]]
def _write(b,head,rows):
    for i,r in enumerate(rows):r[1]=str(i)   # contiguous index, as the unchanged loader requires
    (b/'predictions.csv').write_text(head+'\n'+'\n'.join(','.join(r) for r in rows)+'\n')
def edit_pred(b):   # prediction changed by 1 % with the residual recomputed (internally consistent) -> only the replay comparison can catch it
    h,R=_rows(b);r=R[500];newp=float(r[5])*1.01;r[5]=repr(newp);r[6]=repr(newp-float(r[4]));_write(b,h,R)
def edit_missing(b):   # one archived row removed, indices renumbered -> a replay identity is missing from the archive
    h,R=_rows(b);del R[500];_write(b,h,R)
def edit_dup(b):   # one archived row duplicated, indices renumbered -> duplicate identity in the archive
    h,R=_rows(b);R.insert(501,list(R[500]));_write(b,h,R)
SEED43=BUNDLE.parents[2]/'m2018_train2015_ffn_causal_forecast_s43'/'bundles'/'m2018_train2015_ffn_causal_forecast_s43'/'models'/'ffn_causal_forecast.pt'
def edit_swap(b):   # frozen weights replaced by another seed's, with EVERY binding patched (models.csv, metadata, artifact manifest) so the unchanged loader accepts the bundle
    old=sha(b/'models'/'ffn_causal_forecast.pt');shutil.copy2(SEED43,b/'models'/'ffn_causal_forecast.pt');new=sha(b/'models'/'ffn_causal_forecast.pt');size=(b/'models'/'ffn_causal_forecast.pt').stat().st_size
    for f in ('models.csv','hydrofusion_metadata.txt'):(b/f).write_text((b/f).read_text().replace(old,new))
    t=(b/'models.csv').read_text().splitlines();q=t[1].split(',');q[3]=str(size);t[1]=','.join(q);(b/'models.csv').write_text('\n'.join(t)+'\n')
def edit_nan(b):
    L=(b/'predictions.csv').read_text().splitlines();p=L[501].split(',');p[5]='nan';L[501]=','.join(p);(b/'predictions.csv').write_text('\n'.join(L)+'\n')
def rain_flip(tag):   # the tool binds the provenance file that sits next to the rain file, so the tampered rain file gets its own directory + the real provenance
    dd=SCR/f'rain_{tag}';dd.mkdir(exist_ok=True);out=dd/'preissue_rain.csv';shutil.copy2(RAIN.parent/'preissue_rain_provenance.json',dd/'preissue_rain_provenance.json')
    b=bytearray(RAIN.read_bytes());b[900]^=1;out.write_bytes(bytes(b));return mod(lambda d:d['extension'].update(rain_csv_path=str(out)))
def csvcell(csv,m):
    L=csv.split('\n');p=L[20000].split(',');p[1]=p[1]+'1';L[20000]=','.join(p);return '\n'.join(L),m
def manifield(csv,m):m['catchment_area_m2']=m['catchment_area_m2']+1.0;return csv,m
def provnonhash(csv,m):m['derivation']['station_binding']['station_id']='00000000';return csv,m
def petprefix(csv,m):m['daily_pet'][3]['reference_et_mm_day']+=0.1;return csv,m
def pet_remove_extra(csv,m):m['daily_pet']=m['daily_pet'][:-1];return csv,m
QUICK=[
 ('T01_wrong_checkpoint_hash',lambda:mod(lambda d:d['bundle'].update(checkpoint_sha256='0'*64)),'Checkpoint hash differs'),
 ('T02_wrong_config_hash',lambda:mod(lambda d:d['bundle'].update(config_sha256='1'*64)),'Config hash differs'),
 ('T03_wrong_bundle_tree_digest',lambda:mod(lambda d:d['bundle'].update(bundle_tree_digest='2'*64)),'Bundle tree digest differs'),
 ('T04_boundary_widened_to_35064',lambda:mod(lambda d:d['boundary'].update(max_evaluated_target_x=35064)),'original evaluation boundary'),
 ('T05_beyond_boundary_flag_true',lambda:mod(lambda d:d['boundary'].update(beyond_boundary_evaluation=True)),'original evaluation boundary'),
 ('T06_wrong_new_source_id',lambda:mod(lambda d:d['permitted_source_id_mapping'].update(new='sha256:'+'a'*64)),'source_id'),
 ('T07_wrong_old_source_id',lambda:mod(lambda d:d['permitted_source_id_mapping'].update(old='sha256:'+'b'*64)),'source_id'),
 ('T08_allowlist_widened_row_count',lambda:mod(lambda d:d['permitted_manifest_differences'].append('row_count')),"outside the tool's allow-list"),
 ('T09_interval_value_tampered',lambda:tampered_sliced('cell',csvcell),'Interval field differs'),
 ('T10_manifest_field_tampered',lambda:tampered_sliced('field',manifield),'Unpermitted manifest difference'),
 ('T11_provenance_nonhash_tampered',lambda:tampered_sliced('prov',provnonhash),'Non-hash provenance difference'),
 ('T12_daily_pet_prefix_tampered',lambda:tampered_sliced('pet',petprefix),'daily_pet prefix differs'),
 ('T13_daily_pet_extra_count_wrong',lambda:mod(lambda d:d.update(permitted_daily_pet_extension_records=2)),'daily_pet extension record count'),
 ('T14_daily_pet_extra_removed',lambda:tampered_sliced('petrm',pet_remove_extra),'daily_pet extension record count'),
 ('T15_rain_prefix_byte_flipped',lambda:rain_flip('x'),'Byte-prefix identity failed'),
 ('T16_bad_declaration_schema',lambda:mod(lambda d:d.update(schema='nope')),'Unsupported declaration schema'),
 ('T17_declaration_for_other_bundle',lambda:copy.deepcopy(OTHER),'approach mismatch'),
]
def main():
    results=[]
    for tag,mk,frag in QUICK:
        code,msg,reportwritten=run(tag,mk());results.append(dict(test=tag,expected_fragment=frag,exit_code=code,message=msg,report_written=reportwritten,stopped_as_required=code!=0 and frag in msg and not reportwritten))
    code,msg,rw=run('T18_existing_report_refused',copy.deepcopy(DECL),pre_existing_report=True);results.append(dict(test='T18_existing_report_refused',expected_fragment='Refusing existing report',exit_code=code,message=msg,report_written=False,stopped_as_required=code!=0 and 'Refusing existing report' in msg))
    slow=[('T19_archived_prediction_tampered_loader_layer',edit_pred,'Inference metrics do not match'),('T20_archived_row_missing_loader_layer',edit_missing,'Inference metrics do not match'),('T21_archived_row_duplicated_loader_layer',edit_dup,'Inference metrics do not match'),('T22_archived_prediction_nan_loader_layer',edit_nan,'Invalid scaler predicted'),('T23_frozen_weights_swapped_replay_layer',edit_swap,'Prediction mismatch at target x=')]
    def one(t):
        tag,ed,frag=t;b,d=bundle_copy(tag,ed);code,msg,rw=run(tag,d,bundle=b);return dict(test=tag,expected_fragment=frag,exit_code=code,message=msg,report_written=rw,stopped_as_required=code!=0 and not rw and frag in msg,
            matched_expected_fragment=frag in msg,note='T19-T22: stopped by the UNCHANGED loader (metrics/index/finite checks) before the tool replays; T23 reaches the tool replay comparison with every binding consistent' )
    with ThreadPoolExecutor(4) as ex:results+=list(ex.map(one,slow))
    summary=dict(schema='E1NegativeTestEvidence-v1',tool_sha256=sha(BIN),tests=results,all_stopped_as_required=all(r['stopped_as_required'] for r in results),count=len(results))
    EVID.write_text(json.dumps(summary,indent=1)+'\n')
    for r in results:print(('OK   ' if r['stopped_as_required'] else 'FAIL ')+r['test'].ljust(38)+'| '+r['message'][:110])
    print('ALL STOPPED AS REQUIRED' if summary['all_stopped_as_required'] else 'SOME TESTS DID NOT STOP AS REQUIRED')
if __name__=='__main__':main()
