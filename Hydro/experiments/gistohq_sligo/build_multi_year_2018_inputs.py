#!/usr/bin/env python3
"""Assemble the 2018-evaluation inputs after the 2018 MRMS pre-issue extension is audited.

Combines the existing audited 2015-2017 pre-issue rain sidecar (targets 1..26303) with the audited 2018
extension sidecar (targets 26304..35063), writes the combined CSV + provenance JSON, rain prefixes for
TRAIN-only calibration, and native-package slices (existing slicer, unchanged). Weather/metadata only here:
the slicer copies lines whose target is <= cutoff and reads only timestamps beyond it. No fitting.

  build_multi_year_2018_inputs.py EXTENSION_ROOT OUTPUT_DIR
"""
import argparse,csv,hashlib,json
from pathlib import Path
from prepare_hydrofusion_search_slice import prepare as slice_native

BASE=Path('/home/arash/Dropbox/HydroPINN paper')
OLD_RAIN=BASE/'data/hydrofusion_preissue_native_input_20261124/preissue_rain.csv'
OLD_PROV=BASE/'data/hydrofusion_preissue_native_input_20261124/preissue_rain_provenance.json'
NATIVE=BASE/'data/hydrofusion_radar_matched_2015_2018_20261122/radar1_candidate/native_input_manifest.json'
HEADER=['target_x','origin_x','valid_seconds','issue_seconds','release_proxy_seconds','coverage','rate_mm_h','usable','status']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read_rows(path):
 with Path(path).open(newline='') as f:
  r=csv.reader(f);assert next(r)==HEADER;return [row for row in r]

def main():
 p=argparse.ArgumentParser();p.add_argument('extension',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 ext=a.extension.resolve(strict=True);review=json.loads((ext/'independent_audit/review.json').read_text())
 assert review['status']=='EXTENSION_AUDITED_NATIVE_INTEGRATION_PENDING' and review['hours']==8760 and review['observations']==0 and review['new_fits']==0
 side=ext/'independent_audit/weather_rate_sidecar_2018.csv';assert sha(side)==review['sidecar_sha256']
 old=read_rows(OLD_RAIN);new=read_rows(side)
 assert [int(r[0]) for r in old]==list(range(1,26304)) and [int(r[0]) for r in new]==list(range(26304,35064))
 for r in old+new:assert int(r[1])==int(r[0])-1 and len(r)==9
 out=a.output;out.mkdir(parents=True,exist_ok=False);combined=out/'preissue_rain.csv'
 with combined.open('x',newline='') as f:
  w=csv.writer(f,lineterminator='\r\n');w.writerow(HEADER);w.writerows(old+new)
 # the combined file must begin with the exact bytes of the old file (no re-serialization drift)
 oldbytes=OLD_RAIN.read_bytes();assert combined.read_bytes().startswith(oldbytes),'old rows were re-serialized; check CSV line endings'
 usable=sum(int(r[7]) for r in old+new)
 prov=dict(schema='HydroFusionPreissueRainProvenance-v1',weather_sha256=sha(combined),parent_old_weather_sha256=sha(OLD_RAIN),parent_old_provenance_sha256=sha(OLD_PROV),
  extension_review_sha256=sha(ext/'independent_audit/review.json'),extension_sidecar_sha256=review['sidecar_sha256'],extension_plan_sha256=review['plan_sha256'],
  targets='1..35063 contiguous',usable_rows=usable,extension_hours=review['hours'],extension_usable=review['usable'],release_basis='archive_http_last_modified',historical_delivery_proven=False,
  old_native_input_modified=False,note='2015-2017 rows are the byte-identical audited originals; 2018 rows from the audited extension; basin geometry unchanged')
 (out/'preissue_rain_provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
 # TRAIN-only rain prefixes (header + rows 1..N) for the physical calibrator
 for n in (17544,26304):
  with (out/f'preissue_rain_prefix_{n}.csv').open('x',newline='') as f:
   w=csv.writer(f,lineterminator='\r\n');w.writerow(HEADER);w.writerows((old+new)[:n])
 slice_native(NATIVE,out/'native_eval2018_end35063',35063)
 print(json.dumps(dict(combined_sha256=sha(combined),provenance_sha256=sha(out/'preissue_rain_provenance.json'),rows=len(old+new),usable=usable),indent=2))
if __name__=='__main__':main()
