#!/usr/bin/env python3
"""d1 selection: per family the candidate with the lowest mean (over seeds) minimum 2019 validation loss wins; epochs = rounded mean argmin epoch (>=10).
Uses validation-loss curves only (2019); 2019 NSE is printed for information and never used for selection.
  select_depth_screen.py D1_DIR"""
import json,statistics,sys
from pathlib import Path
d1=Path(sys.argv[1]);res=json.loads((d1/'results.json').read_text());assert not res['failed'] and len(res['results'])==64
spec=json.loads((d1/'spec.json').read_text());win={};table={}
for fam in spec['candidates']:
 rows=[r for r in res['results'] if r['family']==fam];by={}
 for r in rows:by.setdefault(r['cand_index'],[]).append(r)
 summ=[]
 for i,rs in sorted(by.items()):
  assert len(rs)==2
  summ.append(dict(cand_index=i,cand=rs[0]['cand'],min_val=statistics.mean(r['min_val_loss'] for r in rs),argmin=statistics.mean(r['argmin_epoch'] for r in rs),
                   final_val=statistics.mean(r['final_val_loss'] for r in rs),nse2019=statistics.mean(r['score']['nse'] for r in rs),wall=statistics.mean(r['wall'] for r in rs)))
 table[fam]=summ;w=min(summ,key=lambda s:s['min_val'])
 win[fam]=dict(cand=w['cand'],cand_index=w['cand_index'],epochs=max(10,round(w['argmin'])),min_val=w['min_val'])
 print(fam)
 for s in summ:print('  c%d %-55s minval %.4f argmin %5.1f final %.4f nse2019 %.3f %s'%(s['cand_index'],s['cand'],s['min_val'],s['argmin'],s['final_val'],s['nse2019'],'<== WINNER' if s['cand_index']==w['cand_index'] else ''))
(d1/'selection.json').write_text(json.dumps(dict(winners=win,table=table),indent=1));print(json.dumps(win,indent=1))
