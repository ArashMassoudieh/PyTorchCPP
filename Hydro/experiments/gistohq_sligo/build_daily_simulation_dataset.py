#!/usr/bin/env python3
"""Daily rain->discharge dataset for the daily/monthly simulation study (weather + discharge up to the seal only).

Day = local standard day (UTC-5, 05:00Z..05:00Z), the convention closest to USGS daily values. Rain = sum of 24 hourly AORC mm.
Q (mm/h, runoff depth rate over 16.7375 km2): 2008-10-01..2014-12-31 from USGS daily means (ft3/s; flag kept), 2015-01-01.. from
the native hourly package (mean of 24 valid hourly values). Observed Q is read only for x<77016 (seal); last day kept ends before 2023-10-15T00Z.
  build_daily_simulation_dataset.py OUTPUT.csv
"""
import sys,numpy as np,pandas as pd
from pathlib import Path
D=Path('/home/arash/Dropbox/HydroPINN paper/data');AREA=16737500.0;SEAL_EPOCH=1420070400+3600*77016
FT3=0.028316846592;CONV=3600/AREA*1000 # m3/s -> mm/h
rain=pd.concat([pd.read_csv(D/'hydrofusion_gauge_forcing_2008_2014_20261203/rainfall.csv'),pd.read_csv(D/'hydrofusion_gauge_forcing_2015_2023_20261201/gistohq_forcing/rainfall.csv')]).rename(columns={'interval_start_epoch_seconds':'t'})
assert rain.valid.all() and (np.diff(rain.t)==3600).all()
iv=pd.read_csv(D/'hydrofusion_native_v2_2015_2023_20261201/intervals.csv');iv=iv[iv.epoch_seconds<SEAL_EPOCH]
hq=iv[iv.discharge_valid==1].set_index('epoch_seconds').q_m3_s*CONV
day=lambda t:((t-5*3600)//86400)
r=rain.assign(day=day(rain.t));rd=r.groupby('day').agg(rain_mm=('rain_mm','sum'),hours=('t','size'))
rd=rd[rd.hours==24].drop(columns='hours')
q=pd.DataFrame({'q':hq});q['day']=day(q.index.values);g=q.groupby('day').q.agg(['mean','size']);g=g[g['size']==24]['mean'].rename('q_mm_h').to_frame();g['q_source']='hourly_native_2015_2023';g['q_flag']='A'
dv=pd.read_csv(D/'usgs_01650800_daily_2008_2014_20261203/dv_00060_2008-10-01_2014-12-31.rdb',sep='\t',comment='#');dv.columns=['agency','site','date','cfs','flag'];dv=dv[dv.date.str.match(r'\d{4}-\d\d-\d\d$')].copy()
dv['day']=(pd.to_datetime(dv.date,format='%Y-%m-%d').astype('int64')//10**9+5*3600)//86400 # local-standard day label of its 05:00Z start
dv=dv.set_index('day');dv=pd.DataFrame({'q_mm_h':dv.cfs.astype(float)*FT3*CONV,'q_source':'usgs_dv_2008_2014','q_flag':dv.flag})
out=rd.join(pd.concat([dv,g]),how='left');out.index=pd.to_datetime(out.index*86400+5*3600,unit='s',utc=True);out.index.name='day_start_utc'
assert out.index.is_monotonic_increasing and out.index[-1]+pd.Timedelta(days=1)<=pd.Timestamp(SEAL_EPOCH,unit='s',tz='UTC')
out.to_csv(sys.argv[1],float_format='%.9g');print(len(out),'days',out.q_mm_h.notna().sum(),'with Q',out.index[0],out.index[-1]);print(out.q_source.value_counts(dropna=False).to_dict())
