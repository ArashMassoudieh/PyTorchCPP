#!/usr/bin/env python3
"""Independent audit of the 2019-2023 MRMS pre-issue extraction, which ran in two roots:
part A (extension root, targets 35064..36875, stopped by the operator because of server rate limiting) and
part B (continuation root, targets 36876..77015). Audits targets 35064..LAST (LAST<=77015) from the immutable per-hour
records and raw bytes (record validity, raw sha256, GRIB prefix geometry for usable hours), then writes the weather-rate
sidecar CSV + review.json into a NEW directory for build_multi_year_2023_inputs.py. Reads no observations; fits nothing.

  audit_mrms_2019_2023_parts.py OUTPUT_DIR LAST_TARGET
"""
import collections,csv,hashlib,json,sys
from pathlib import Path
import extract_mrms_preissue_2019_2023_continuation as C   # patches E/V identity guards on import (same as the extraction)
E,V=C.E,C.V
BASE=Path('/home/arash/Dropbox/HydroPINN paper/data')
PARTS=[dict(name='A',root=BASE/'mrms_preissue_rate_2019_2023_extension_20261201',lo=35064,hi=36875),
       dict(name='B',root=BASE/'mrms_preissue_rate_2019_2023_continuation_20261201',lo=36876,hi=77015)]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 out=Path(sys.argv[1]);last=int(sys.argv[2]);assert 35064<=last<=77015
 rows=[];counts=collections.Counter();sources={};raw_bytes=0;usable=0;plans={}
 for part in PARTS:
  root=part['root'];plan=json.loads((root/'plan.json').read_text());claim=json.loads((root/'launch_claim.json').read_text())
  assert claim['plan_sha256']==sha(root/'plan.json') and not (root/'failure.json').exists() and not plan.get('preflight');plans[part['name']]=claim['plan_sha256']
  if (root/'completion.json').exists():assert json.loads((root/'completion.json').read_text())['plan_sha256']==claim['plan_sha256']
  for x in range(part['lo'],min(part['hi'],last)+1):
   f=root/'records'/f'{x:05d}.json';row=json.loads(f.read_text());V.check_record(row);assert row['target_x']==x;sources[str(f)]=sha(f)
   if 'compressed_sha256' in row:
    raw=root/'raw'/Path(row['url']).name;assert sha(raw)==row['compressed_sha256'];sources[str(raw)]=row['compressed_sha256'];raw_bytes+=raw.stat().st_size
    if row['usable']:
     with raw.open('rb') as stream:geometry=E.validated_prefix(stream.read(32768))
     for k,v in geometry.items():assert abs(v-row['grid'][k])<1e-9
   rows.append(row);counts[row.get('reason',row['status'])]+=1;usable+=int(row['usable'])
 assert [r['target_x'] for r in rows]==list(range(35064,last+1))
 d=out/'independent_audit';d.mkdir(parents=True,exist_ok=False)
 with (d/'weather_rate_sidecar_2019_2023.csv').open('x') as s:
  w=csv.writer(s);w.writerow(['target_x','origin_x','valid_seconds','issue_seconds','release_proxy_seconds','coverage','rate_mm_h','usable','status'])
  for r in rows:w.writerow([r['target_x'],r['target_x']-1,r['valid_seconds'],r['issue_seconds'],r.get('release_proxy_seconds',''),r.get('coverage',''),r['rate_mm_h'] if r['usable'] else '',int(r['usable']),r['status']])
 rep=dict(status='EXTENSION_AUDITED_NATIVE_INTEGRATION_PENDING',hours=len(rows),last_target=last,first_target=35064,usable=usable,unusable=len(rows)-usable,raw_bytes_hashed=raw_bytes,rejections=dict(counts),plan_sha256=plans,
  sidecar_sha256=sha(d/'weather_rate_sidecar_2019_2023.csv'),observations=0,new_fits=0,note='Part A stopped by operator at 36875 (server rate limiting); part B continuation covers the rest. Missing files appear as REQUEST_FAILED (HTTP 404) and are unusable, never filled.')
 (d/'source_hashes.json').write_text(json.dumps(sources,indent=2)+'\n');(d/'review.json').write_text(json.dumps(rep,indent=2)+'\n');print(json.dumps(rep,indent=2))
if __name__=='__main__':main()
