#!/usr/bin/env python3
"""Score daily-simulation trainer outputs: per family 3-seed ensemble vs the frozen linear reference (+0.05 NSE rule), daily + monthly.
  daily_simulation_score.py STAGE(dev|confirm) DAILY.csv PRED_DIR   (files PRED_DIR/{ffn,lstm}_s{seed}.csv)"""
import sys,numpy as np,pandas as pd
from pathlib import Path
from daily_simulation_reference import reference,metrics,monthly
stage,daily,pdir=sys.argv[1],sys.argv[2],Path(sys.argv[3]);confirm=stage=='confirm'
d=pd.read_csv(daily,index_col=0,parse_dates=True);d.index=pd.DatetimeIndex([str(t)[:10] for t in d.index]);p,fit,sc=reference(d,confirm)
ref=pd.Series(p[sc],index=d.index[sc]);obs=d.q_mm_h[sc]
def line(name,o,pr):
 m=metrics(o.values,pr.values);mm=monthly(o.index,o.values,pr.values);return dict(model=name,**{f'daily_{k}':v for k,v in m.items() if k!='n'},n=m['n'],monthly_NSE=mm['NSE'],monthly_PB=mm['PBIAS'])
rows=[line('reference_linear',obs,ref)];base=rows[0]['daily_NSE']
for fam in ('ffn','lstm'):
 ps=[]
 for f in sorted(pdir.glob(f'{fam}_s*.csv')):
  x=pd.read_csv(f,index_col=0);x.index=pd.DatetimeIndex(x.index);assert (x.observed.values==obs.reindex(x.index).values).all();ps.append(x.predicted);rows.append(line(f.stem,x.observed,x.predicted))
 if ps:e=pd.concat(ps,axis=1).mean(axis=1);rows.append(line(fam+'_ensemble',obs.reindex(e.index),e))
r=pd.DataFrame(rows);r['dNSE_vs_ref']=r.daily_NSE-base;print(r.round(3).to_string(index=False));print('informative rule (ensemble >= ref+0.05):',{x.model:bool(x.dNSE_vs_ref>=0.05) for x in r.itertuples() if x.model.endswith('ensemble')})
