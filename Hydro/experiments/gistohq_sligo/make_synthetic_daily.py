#!/usr/bin/env python3
"""SYNTHETIC daily test data in the exact format of daily.csv (day_start_utc,rain_mm,q_mm_h,q_source,q_flag). Known two-reservoir truth, no real discharge.
Every Q row is tagged q_source=synthetic. Covers 2008-10-01..2023-10-14 so the frozen development windows apply unchanged.  make_synthetic_daily.py NEW_OUT.csv [SEED]"""
import sys,numpy as np,pandas as pd
from pathlib import Path
out=Path(sys.argv[1]);assert not out.exists();seed=int(sys.argv[2]) if len(sys.argv)>2 else 7
rng=np.random.default_rng(seed);idx=pd.date_range('2008-10-01 05:00:00+00:00','2023-10-14 05:00:00+00:00',freq='D');n=len(idx);doy=idx.dayofyear.values
pwet=.28+.08*np.sin(2*np.pi*(doy-120)/365.25);wet=rng.random(n)<pwet;rain=np.where(wet,rng.gamma(.7,8.,n),0.).round(4)
et=np.clip(1.1+1.0*np.cos(2*np.pi*(doy-200)/365.25),0,None);S=60.;F=0.;G=2.;q=np.zeros(n)
for t in range(n):
    qi=.10*rain[t];S+=rain[t]-qi;R=min(S,rain[t]*(S/200.)**1.5);S-=R;S-=min(S,et[t]*S/200.);F+=R;fq=.55*F;F-=fq;G+=.01*S;gq=.04*G;G-=gq;q[t]=qi+fq+gq
qh=q/24.;qs=pd.Series(qh);miss=rng.random(n)<.02;miss[2200:2240]=True;qs[miss]=np.nan
pd.DataFrame({'day_start_utc':idx.astype(str),'rain_mm':rain,'q_mm_h':qs.values,'q_source':'synthetic','q_flag':''}).to_csv(out,index=False,float_format='%.10g')
print('wrote',out,n,'days;',int(miss.sum()),'missing Q')
