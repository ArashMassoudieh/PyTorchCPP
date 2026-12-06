#!/usr/bin/env python3
"""Score the AORC-rain re-run vs the closed radar-rain full stage on the identical common rows (intersection of all closed fits, x>52608 -> 19,998 rows),
equal-seed arithmetic-mean ensembles; also AORC on all its own rows from x=52609.   score_aorc_rain.py ROOT"""
import csv,glob,json,sys
import numpy as np
from pathlib import Path
root=Path(sys.argv[1]);CL=Path('/home/arash/Dropbox/HydroPINN paper/results/hydrofusion_multi_year_2023_full_20261204/fits')
FAM=['ffn_causal_forecast','lstm_hydrofusion','ffn_physical_forecast','lstm_physical_forecast','pinn_causal_forecast'];ARMS=['train2015_2018','train2015_2020']
def load(p):return {int(r['x']):(float(r['observed']),float(r['predicted'])) for r in csv.DictReader(open(p))}
def met(o,p):
 o=np.asarray(o);p=np.asarray(p);return dict(nse=1-((p-o)**2).sum()/((o-o.mean())**2).sum(),r2=np.corrcoef(o,p)[0,1]**2,pbias=100*(p.sum()-o.sum())/o.sum())
closed={f:load(f) and None for f in []}
allc=[load(f) for f in glob.glob(str(CL/'*/validation_predictions.csv'))];common=sorted(set.intersection(*[set(k for k in d if k>52608) for d in allc]));print('common rows',len(common))
out={}
print('%-24s %-15s | radar NSE   R2   PB   | AORC NSE   R2   PB   | dNSE  per-seed AORC | AORC all-rows NSE (n)'%('family','arm'))
for fam in FAM:
 for arm in ARMS:
  seeds=(42,) if fam=='pinn_causal_forecast' else (42,43,44)
  old=[load(CL/f'm2023full_{arm}_{fam}_s{s}'/'validation_predictions.csv') for s in seeds];new=[load(root/'fits'/f'aorc_{arm}_{fam}_s{s}'/'validation_predictions.csv') for s in seeds]
  obs=[old[0][x][0] for x in common];assert all(abs(d[x][0]-o)<1e-12 for d in old+new for x,o in zip(common,obs))
  ens=lambda runs,xs:np.mean([[d[x][1] for x in xs] for d in runs],0)
  c=met(obs,ens(old,common));n=met(obs,ens(new,common));ps=[met(obs,[d[x][1] for x in common])['nse'] for d in new]
  xa=sorted(set.intersection(*[set(k for k in d if k>52608) for d in new]));na=met([new[0][x][0] for x in xa],ens(new,xa))
  out[f'{fam}|{arm}']=dict(radar=c,aorc=n,aorc_seeds=ps,aorc_allrows=dict(n=len(xa),**na))
  print('%-24s %-15s | %.3f %.3f %+5.1f | %.3f %.3f %+5.1f | %+.3f %s | %.3f (%d)'%(fam,arm,c['nse'],c['r2'],c['pbias'],n['nse'],n['r2'],n['pbias'],n['nse']-c['nse'],' '.join('%.3f'%s for s in ps),na['nse'],len(xa)))
(root/'score.json').write_text(json.dumps(out,indent=1,default=float))
