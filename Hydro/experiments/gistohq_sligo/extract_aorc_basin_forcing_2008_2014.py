#!/usr/bin/env python3
"""Basin-only AORC rain + gridMET reference ET for 2008-10-01 .. 2014-12-31, via the GIStoOHQ gauge-forcing acquirer (unchanged).

Older AORC years (2008-2014) publish the missing-value sentinel as `missing_value` (-32767, same as the later `_FillValue`) in the
.zmetadata APCP_surface attrs; the acquirer only reads `_FillValue`. This wrapper adds `_FillValue=missing_value` to the metadata the
acquirer sees (raw cached bytes and their hashes are untouched). Weather only; no discharge, no model. Resume-safe.
  extract_aorc_basin_forcing_2008_2014.py PREP_DIR OUTPUT_DIR   (PREP_DIR holds gauge_site_spec.yaml + gauge_basin.geojson)
"""
import json,sys
from pathlib import Path
sys.path.insert(0,'/mnt/3rd900/Projects/GIStoOHQ')
from ohqbuilder.watershed_data import basin_forcing as bf
orig=bf.RawCache.get
def get(self,url,*a,**k):
 raw=orig(self,url,*a,**k)
 if url.endswith('.zmetadata'):
  m=json.loads(raw);attrs=m['metadata'].get('APCP_surface/.zattrs')
  if attrs is not None and '_FillValue' not in attrs and 'missing_value' in attrs:attrs['_FillValue']=attrs['missing_value'];raw=json.dumps(m).encode()
 return raw
bf.RawCache.get=get
prep=Path(sys.argv[1]);out=Path(sys.argv[2])
print(bf.acquire_basin_forcing(str(prep/'gauge_site_spec.yaml'),str(prep/'gauge_basin.geojson'),str(out),resume=out.exists(),max_download_mb=250,station_id='01650800',progress=lambda m,**k:print(m,flush=True)))
