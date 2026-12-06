#!/usr/bin/env python3
"""Score d2 (depth-screen winners, 3 seeds x 2 arms) against the closed full-stage fits on the identical common rows
(x 52609..77014 = 2021-01-01 .. 2023-10-14), equal-seed arithmetic-mean ensembles. Writes d2/score.json and prints a table.
  score_depth_screen.py D2_DIR"""
import csv,json,sys
import numpy as np
from pathlib import Path
d2=Path(sys.argv[1]);CL=Path('/home/arash/Dropbox/HydroPINN paper/results/hydrofusion_multi_year_2023_full_20261204/fits')
FAM=['ffn_causal_forecast','lstm_hydrofusion','ffn_physical_forecast','lstm_physical_forecast'];ARMS=['train2015_2018','train2015_2020']
def load(p):
 d={}
 for r in csv.DictReader(open(p)):d[int(r['x'])]=(float(r['observed']),float(r['predicted']))
 return d
def met(o,p):
 o=np.asarray(o);p=np.asarray(p);return dict(nse=1-((p-o)**2).sum()/((o-o.mean())**2).sum(),r2=np.corrcoef(o,p)[0,1]**2,pbias=100*(p.sum()-o.sum())/o.sum())
out={};lo,hi=52609,77014
for fam in FAM:
 for arm in ARMS:
  new=[load(d2/'fits'/f'dp2_{arm}_{fam}_s{s}'/'validation_predictions.csv') for s in (42,43,44)]
  old=[load(CL/f'm2023full_{arm}_{fam}_s{s}'/'validation_predictions.csv') for s in (42,43,44)]
  xs=sorted(set.intersection(*[set(k for k in d if lo<=k<=hi) for d in new+old]));rec={'n_rows':len(xs)}
  obs=[new[0][x][0] for x in xs];assert all(abs(d[x][0]-o)<1e-12 for d in new+old for x,o in zip(xs,obs))
  for tag,runs in (('closed',old),('depth',new)):
   P=np.array([[d[x][1] for x in xs] for d in runs]);rec[tag]=dict(ensemble=met(obs,P.mean(0)),seeds=[met(obs,p)['nse'] for p in P])
   if tag=='closed':
    full=sorted(set.intersection(*[set(k for k in d if lo<=k<=hi) for d in old]));Pf=np.array([[d[x][1] for x in full] for d in old]);rec['closed_full_rows']=dict(n_rows=len(full),ensemble=met([old[0][x][0] for x in full],Pf.mean(0)))
  out[f'{fam}|{arm}']=rec
(d2/'score.json').write_text(json.dumps(out,indent=1,default=float))
print('%-24s %-15s    n | closed NSE  R2   PB   | depth NSE   R2   PB   | dNSE  seeds(depth) | closed on its full rows (NSE)'%('family','arm'))
for k,v in out.items():
 f,a=k.split('|');c=v['closed']['ensemble'];d=v['depth']['ensemble']
 print('%-24s %-15s %5d | %.3f %.3f %+5.1f | %.3f %.3f %+5.1f | %+.3f %s | %.3f (n=%d)'%(f,a,v['n_rows'],c['nse'],c['r2'],c['pbias'],d['nse'],d['r2'],d['pbias'],d['nse']-c['nse'],' '.join('%.3f'%s for s in v['depth']['seeds']),v['closed_full_rows']['ensemble']['nse'],v['closed_full_rows']['n_rows']))
