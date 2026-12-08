#!/usr/bin/env python3
"""E1 step 1: write the machine-readable bundle/extension manifest (FULL SHA-256 of every file) and one extension declaration per bundle.
Read-only on every input. Writes only NEW files under OUTDIR. The declarations are bindings, not trust: the replay tool re-verifies every claim.
  make_e1_declarations.py STAGE_FITS_DIR SLICED_PACKAGE_DIR EXTENDED_INPUTS_DIR OUTDIR
Bundle selection: the 13 train2015 bundles (4 neural families x seeds 42/43/44 + the physical comparator seed 42)."""
import hashlib,json,sys
from pathlib import Path
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tree(d):
    t={}
    for p in sorted(Path(d).rglob('*')):
        assert not p.is_symlink(),p
        if p.is_file():t[p.relative_to(d).as_posix()]=sha(p)
    return t
def digest(t):return hashlib.sha256(''.join(f'{k}:{v}\n' for k,v in sorted(t.items())).encode()).hexdigest()
FAMILIES=['ffn_causal_forecast','ffn_physical_forecast','lstm_hydrofusion','lstm_physical_forecast']
MAY_DIFFER=['interval_csv_sha256','parent_manifest_sha256','parent_csv_sha256','policy_sha256','radar_receipt_sha256','source_id','derivation','historical_producer_fields','daily_pet']
def main():
    fits,sliced,ext,out=[Path(a).resolve() for a in sys.argv[1:5]];out.mkdir(parents=True,exist_ok=False);(out/'declarations').mkdir()
    em=json.loads((sliced/'native_input_manifest.json').read_text());rain=ext/'preissue_rain.csv';prov=ext/'preissue_rain_provenance.json'
    jobs=[(f,s) for f in FAMILIES for s in (42,43,44)]+[('pinn_causal_forecast',42)]
    manifest=dict(schema='HydroFusionE1BundleManifest-v1',note='Full SHA-256 of every file. Computed read-only. Bundle trees must be byte-identical before and after any E1 run.',
        extension_inputs=dict(sliced_native_manifest=str(sliced/'native_input_manifest.json'),sliced_native_manifest_sha256=sha(sliced/'native_input_manifest.json'),sliced_intervals_sha256=sha(sliced/'intervals.csv'),
            extended_rain_csv=str(rain),extended_rain_csv_sha256=sha(rain),extended_rain_provenance_sha256=sha(prov),
            extended_full_intervals_sha256=sha(ext/'main_end77014/intervals.csv'),extended_full_native_manifest_sha256=sha(ext/'main_end77014/native_input_manifest.json'),
            sliced_from_parent_manifest_sha256=em['parent_manifest_sha256'],slicer_sha256=em['slicer_sha256'],sliced_cutoff_x=em['target_cutoff_x']),bundles=[])
    for fam,seed in jobs:
        name=f'm2018_train2015_{fam}_s{seed}';b=fits/name/'bundles'/name;assert b.is_dir(),b
        cfg=json.loads((b/'experiment_config.json').read_text());bm=json.loads((b/'native_input_manifest.json').read_text());t=tree(b);models=sorted((b/'models').iterdir());assert len(models)==1
        assert cfg['train_end_x']==8760 and cfg['validation_end_x']==35063 and cfg['test_end_x']==35064 and cfg['hydrofusion_development_only']
        assert sha(b/'native_input_manifest.json')==cfg['hydrofusion_native_manifest_sha256']
        decl=dict(schema='HydroFusionEvalExtensionDeclaration-v1',approach=fam,
            bundle=dict(path=str(b),train_end_x=cfg['train_end_x'],validation_end_x=cfg['validation_end_x'],test_end_x=cfg['test_end_x'],checkpoint_sha256=sha(models[0]),config_sha256=sha(b/'experiment_config.json'),
                        native_manifest_sha256=sha(b/'native_input_manifest.json'),bundle_tree_digest=digest(t)),
            extension=dict(native_manifest_path=str(sliced/'native_input_manifest.json'),native_manifest_sha256=sha(sliced/'native_input_manifest.json'),interval_csv_sha256=sha(sliced/'intervals.csv'),
                           rain_csv_path=str(rain),rain_csv_sha256=sha(rain),rain_provenance_sha256=sha(prov)),
            permitted_source_id_mapping=dict(old=bm['source_id'],new=em['source_id']),permitted_manifest_differences=MAY_DIFFER,permitted_daily_pet_extension_records=len(em['daily_pet'])-len(bm['daily_pet']),
            boundary=dict(max_evaluated_target_x=cfg['validation_end_x'],beyond_boundary_evaluation=False))
        (out/'declarations'/f'{name}.json').write_text(json.dumps(decl,indent=1)+'\n')
        manifest['bundles'].append(dict(name=name,approach=fam,seed=seed,path=str(b),file_count=len(t),tree_digest=digest(t),checkpoint_sha256=decl['bundle']['checkpoint_sha256'],files=t))
    (out/'e1_bundle_manifest.json').write_text(json.dumps(manifest,indent=1)+'\n');print('wrote',len(jobs),'declarations;',sum(b['file_count'] for b in manifest['bundles']),'files hashed')
if __name__=='__main__':main()
