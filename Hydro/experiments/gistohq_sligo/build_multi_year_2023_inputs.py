#!/usr/bin/env python3
"""Assemble the 2019-2023-10-14 evaluation inputs after the 2019-2023 MRMS pre-issue extension is audited.

Combines the audited 2015-2018 pre-issue rain file (targets 1..35063, byte-identical prefix) with the audited extension
sidecar (targets 35064..77015), writes the combined CSV + provenance, TRAIN-only rain prefixes, the two native-v3 slices
(radar1_candidate = main stream, aorc24_control = 24 h background stream) and the v4 dual-stream binder manifest.
Weather/metadata only; the slicer copies lines whose target is <= cutoff and reads only timestamps beyond it. No fitting.

  build_multi_year_2023_inputs.py EXTENSION_ROOT OUTPUT_DIR [--cutoff 77015] [--prefix N ...]
"""
import argparse,csv,hashlib,json
from pathlib import Path
from prepare_hydrofusion_search_slice import prepare as slice_native

BASE=Path('/home/arash/Dropbox/HydroPINN paper')
OLD=BASE/'data/hydrofusion_multi_year_2018_inputs_20261201_b'
MATCHED=BASE/'data/hydrofusion_radar_matched_2015_2023_20261201'
HEADER=['target_x','origin_x','valid_seconds','issue_seconds','release_proxy_seconds','coverage','rate_mm_h','usable','status']
SEAL=77016
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read_rows(path):
 with Path(path).open(newline='') as f:
  r=csv.reader(f);assert next(r)==HEADER;return [row for row in r]

def main():
 p=argparse.ArgumentParser();p.add_argument('extension',type=Path,help='audited dir containing independent_audit/ (from audit_mrms_2019_2023_parts.py)');p.add_argument('output',type=Path);p.add_argument('--cutoff',type=int,default=77015);p.add_argument('--prefix',type=int,action='append',default=[]);p.add_argument('--smoke',action='store_true',help='dry run on a PARTIAL extension root (scratch only; relaxes the completeness asserts)');a=p.parse_args()
 assert 35064<a.cutoff<SEAL
 ext=a.extension.resolve(strict=True);review=json.loads((ext/'independent_audit/review.json').read_text())
 assert review['status']=='EXTENSION_AUDITED_NATIVE_INTEGRATION_PENDING' and (a.smoke or review['hours']==review['last_target']-35063) and review['observations']==0 and review['new_fits']==0
 side=ext/'independent_audit/weather_rate_sidecar_2019_2023.csv';assert sha(side)==review['sidecar_sha256']
 old=read_rows(OLD/'preissue_rain.csv');new=read_rows(side)
 assert [int(r[0]) for r in old]==list(range(1,35064)) and [int(r[0]) for r in new]==list(range(35064,35064+len(new))) and (a.smoke or len(new)==review['last_target']-35063)
 for r in old+new:assert int(r[1])==int(r[0])-1 and len(r)==9
 out=a.output;out.mkdir(parents=True,exist_ok=False);combined=out/'preissue_rain.csv';assert a.cutoff<=35063+len(new);rows=[r for r in old+new if int(r[0])<=a.cutoff]
 with combined.open('x',newline='') as f:
  w=csv.writer(f,lineterminator='\r\n');w.writerow(HEADER);w.writerows(rows)
 assert combined.read_bytes().startswith((OLD/'preissue_rain.csv').read_bytes()),'old rows were re-serialized'
 usable=sum(int(r[7]) for r in rows)
 prov=dict(schema='HydroFusionPreissueRainProvenance-v1',weather_sha256=sha(combined),parent_old_weather_sha256=sha(OLD/'preissue_rain.csv'),parent_old_provenance_sha256=sha(OLD/'preissue_rain_provenance.json'),
  extension_review_sha256=sha(ext/'independent_audit/review.json'),extension_sidecar_sha256=review['sidecar_sha256'],extension_plan_sha256=review['plan_sha256'],
  targets=f'1..{a.cutoff} contiguous',usable_rows=usable,extension_hours=review['hours'],extension_usable=review['usable'],release_basis='archive_http_last_modified',historical_delivery_proven=False,
  old_native_input_modified=False,note='1..35063 rows are the byte-identical audited originals (2015-2018); 35064..cutoff rows from the audited 2019-2023-10-14 extension; basin geometry unchanged')
 (out/'preissue_rain_provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
 for n in a.prefix:
  with (out/f'preissue_rain_prefix_{n}.csv').open('x',newline='') as f:
   w=csv.writer(f,lineterminator='\r\n');w.writerow(HEADER);w.writerows(rows[:n])
 slice_native(MATCHED/'radar1_candidate/native_input_manifest.json',out/f'main_end{a.cutoff}',a.cutoff)
 slice_native(MATCHED/'aorc24_control/native_input_manifest.json',out/f'background_end{a.cutoff}',a.cutoff)
 # v4 binder: the two components must agree in every column except precipitation (and its validity mask).
 m_rows=list(csv.DictReader((out/f'main_end{a.cutoff}/intervals.csv').open()));b_rows=list(csv.DictReader((out/f'background_end{a.cutoff}/intervals.csv').open()))
 assert len(m_rows)==len(b_rows)==a.cutoff
 skip={'p_mm_h','rainfall_valid','common_origin_forcing_available'}
 assert all(x[k]==y[k] for x,y in zip(m_rows,b_rows) for k in x if k not in skip)
 mm=json.loads((out/f'main_end{a.cutoff}/native_input_manifest.json').read_text());bm=json.loads((out/f'background_end{a.cutoff}/native_input_manifest.json').read_text())
 assert mm['daily_pet']==bm['daily_pet']
 v4=out/f'native_v4_eval2023_end{a.cutoff}';(v4/'main').mkdir(parents=True);(v4/'background').mkdir()
 for src,dst in [(f'main_end{a.cutoff}','main'),(f'background_end{a.cutoff}','background')]:
  for name in ('intervals.csv','native_input_manifest.json'):(v4/dst/name).write_bytes((out/src/name).read_bytes())
 manifest=dict(schema='HydroFusionPreparedNative-v4',execution_scope='train_validation_only',row_count=a.cutoff,end_interval_x_exclusive=a.cutoff,
  components=dict(main=dict(manifest='main/native_input_manifest.json',sha256=sha(v4/'main/native_input_manifest.json')),background=dict(manifest='background/native_input_manifest.json',sha256=sha(v4/'background/native_input_manifest.json'))),
  background_stream=dict(product='AORC_hourly',delay_hours=24,pet_identical_to_main=True,verification='all non-precipitation columns and daily PET identical between the two components (checked by the builder)'),
  note=f'Component packages are unmodified slices (cutoff {a.cutoff}) of the verified radar-matched v3 parents; this manifest only binds them.')
 (v4/'native_input_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps(dict(combined_sha256=sha(combined),rows=len(rows),usable=usable,v4_manifest_sha256=sha(v4/'native_input_manifest.json')),indent=2))
if __name__=='__main__':main()
