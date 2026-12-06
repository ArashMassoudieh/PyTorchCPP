#!/usr/bin/env python3
"""Rain-only exponential-kernel linear reference for the daily simulation study (development split only unless --confirm).
  daily_simulation_reference.py DAILY.csv [--confirm]"""
import sys,numpy as np,pandas as pd
TAUS=[.5,1,2,4,8,16,32,64,128];SPIN=128
def kernels(p):
 out=[]
 for tau in TAUS:
  a=np.exp(-1/tau);s=np.zeros(len(p));acc=0.
  for i,x in enumerate(p):acc=a*acc+(1-a)*x;s[i]=acc
  out.append(s)
 return np.array(out).T
def design(rain,doy,season,square):
 K=kernels(rain);cols=[K]
 if square:cols.append(K[:,:4]**2)
 if season:w=2*np.pi*doy/365.25;cols.append(np.column_stack([np.sin(w),np.cos(w)]))
 return np.column_stack(cols)
def nse(o,p):return 1-((o-p)**2).sum()/((o-o.mean())**2).sum()
def metrics(o,p):return dict(NSE=nse(o,p),R2=np.corrcoef(o,p)[0,1]**2,PBIAS=100*(p.sum()-o.sum())/o.sum(),n=len(o))
def windows(confirm):return ('2018-12-31','2019-01-01','2021-12-31') if confirm else ('2014-12-31','2015-01-01','2018-12-31')
def reference(d,confirm,season=True,square=True):
 """Fit on Q-valid days <= fit_end (after spin-up); return (prediction for every day, fit mask, score mask)."""
 fit_end,score,score_end=windows(confirm);rain=d.rain_mm.values;doy=d.index.dayofyear.values;q=d.q_mm_h.values;lab=np.array([str(t)[:10] for t in d.index])
 fit=(lab<=fit_end)&(np.arange(len(d))>=SPIN)&np.isfinite(q);sc=(lab>=score)&(lab<=score_end)&np.isfinite(q)
 X=design(rain,doy,season,square);mu=X[fit].mean(0);sd=X[fit].std(0);Z=np.column_stack([(X-mu)/sd,np.ones(len(X))])
 A=Z[fit];reg=1e-3*np.eye(A.shape[1]);reg[-1,-1]=0;w=np.linalg.solve(A.T@A+reg*len(A),A.T@q[fit]);return np.clip(Z@w,0,None),fit,sc
def monthly(idx,o,p,need=25):
 m=pd.DataFrame(dict(o=o,p=p),index=idx).resample('MS').agg(['mean','count']);ok=m[('o','count')]>=need
 return metrics(m[('o','mean')][ok].values,m[('p','mean')][ok].values)
if __name__=='__main__':
 d=pd.read_csv(sys.argv[1],index_col=0,parse_dates=True);confirm='--confirm' in sys.argv;q=d.q_mm_h.values;idx=d.index.tz_convert(None)
 for season in (False,True):
  for square in (False,True):
   p,fit,sc=reference(d,confirm,season,square);m=metrics(q[sc],p[sc]);mm=monthly(idx[sc],q[sc],p[sc])
   print(f"season={season!s:5} square={square!s:5} daily NSE {m['NSE']:.3f} R2 {m['R2']:.3f} PB {m['PBIAS']:+.1f}% n={m['n']} | monthly NSE {mm['NSE']:.3f} PB {mm['PBIAS']:+.1f}% n={mm['n']}")
