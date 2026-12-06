"""Bounded basin-only public weather extraction; no discharge or model outputs.
Caches immutable per-shard basin values with hashes; resume validates hashes.
"""
from pathlib import Path
import csv,hashlib,json,datetime,os
import numpy as np
import zarr
AUDIT=Path('/home/arash/Dropbox/HydroPINN paper/audits/hydrofusion_causal_storm_inputs_20261120')
OUT=Path('/home/arash/Dropbox/HydroPINN paper/data/hydrofusion_radar_basin_2019_2023_20261201');OUT.mkdir(exist_ok=True)
SEAL_ROWS=77016 # native rows x>=77016 are sealed; this extension stops at interval index 77015
BASE='https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/dynamical/noaa-mrms-conus-analysis-hourly/v0.3.0.zarr/'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
wpath=AUDIT/'zarr_basin_weights.json';weights=json.loads(wpath.read_text())
ii=np.array([v['latitude_index'] for v in weights]);jj=np.array([v['longitude_index'] for v in weights]);ww=np.array([v['weight_m2'] for v in weights])
assert len(ww)==32 and np.all(ww>0)
g=zarr.open_group(BASE,mode='r');times=np.asarray(g['time'][:]);arr=g['precipitation_radar_only_surface']
assert arr.attrs['units']=='kg m-2 s-1'
# Rows are intervals with native index 35064..77015 (start 2019-01-01 00Z through 2023-10-14 23Z); valid-end epoch = 1420070400+3600*(index+1).
start=1420070400+3600*(35064+1);end=1420070400+3600*SEAL_ROWS
assert end==1697328000 # 2023-10-15T00:00Z, the sealed boundary: no interval ends after it
ids=np.flatnonzero((times>=start)&(times<=end));assert len(ids)==SEAL_ROWS-35064
assert np.array_equal(times[ids],np.arange(start,end+1,3600))
plan=dict(source=BASE,variable='precipitation_radar_only_surface',first_valid_end_epoch=start,last_valid_end_epoch=end,rows=len(ids),first_native_index=35064,last_native_index=SEAL_ROWS-1,weights_sha256=sha(wpath),units='mm h-1',conversion=3600,coverage_threshold=.75,release_policy='assumed_fixed_hourly_delay_1h_not_historical_operational_certification')
planpath=OUT/'plan.json'
if planpath.exists():assert json.loads(planpath.read_text())==plan
else:planpath.write_text(json.dumps(plan,indent=2)+'\n')
receipts=[];blocks=[]
for shard in range(int(ids[0])//648,int(ids[-1])//648+1):
 lo=max(int(ids[0]),shard*648);hi=min(int(ids[-1])+1,(shard+1)*648)
 p=OUT/f'basin_cells_{lo}_{hi}.npz';rp=p.with_suffix('.json')
 if p.exists():
  rec=json.loads(rp.read_text());assert rec['sha256']==sha(p)
 else:
  a=np.asarray(arr[lo:hi,int(ii.min()):int(ii.max())+1,int(jj.min()):int(jj.max())+1])
  v=a[:,ii-ii.min(),jj-jj.min()].astype(np.float64)*3600
  assert v.shape==(hi-lo,len(ww))
  # Negative values are missing, never interpreted as dry zero.
  v[~np.isfinite(v)|(v<0)]=np.nan
  tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,valid_end_epoch=times[lo:hi],mm_h=v);os.replace(tmp,p)
  rec=dict(first_index=lo,last_index_exclusive=hi,rows=hi-lo,sha256=sha(p),bytes=p.stat().st_size)
  rp.write_text(json.dumps(rec,indent=2)+'\n')
 with np.load(p) as z:
  assert np.array_equal(z['valid_end_epoch'],times[lo:hi]);v=z['mm_h'];assert v.shape==(hi-lo,len(ww));blocks.append((times[lo:hi].copy(),v.copy()))
 receipts.append(rec);print(f'{len(receipts)} shard {lo}:{hi} saved/verified',flush=True)
rows=[]
for tt,v in blocks:
 valid=np.isfinite(v)&(v>=0);coverage=(valid*ww).sum(axis=1)/ww.sum();den=(valid*ww).sum(axis=1);num=(np.where(valid,v,0)*ww).sum(axis=1)
 means=np.divide(num,den,out=np.full(len(tt),np.nan),where=den>0)
 for t,c,m in zip(tt,coverage,means):rows.append([int(t)-3600,int(t),float(c),int(c>=.75),float(m) if c>=.75 else ''])
p=OUT/'basin_rainfall.csv'
with p.open('w',newline='') as f:
 writer=csv.writer(f);writer.writerow(['interval_start_epoch','valid_end_epoch','spatial_coverage','rainfall_valid','p_mm_h']);writer.writerows(rows)
summary={}
for year in range(2019,2024):
 rr=[r for r in rows if datetime.datetime.fromtimestamp(r[0],datetime.timezone.utc).year==year];summary[str(year)]=dict(rows=len(rr),valid_hours=sum(r[3] for r in rr),missing_hours=sum(not r[3] for r in rr))
receipt=dict(plan=plan,shards=receipts,annual_coverage=summary,csv_sha256=sha(p),script_sha256=sha(Path(__file__)),status='EXTRACTED_NOT_RESEARCH_INPUT_ACCEPTED')
(OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(summary),flush=True)
