#!/usr/bin/env python3
"""Independent TRAIN probe support/hash/score review; no fitting."""
import argparse,csv,json,math
from pathlib import Path
from verify_one_year_inner_reliability import integer,metrics,sha
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args();plan=json.loads((a.root/'plan.json').read_text());reported=json.loads((a.root/'completion.json').read_text());assert plan['fits']==reported['fits']==0
for name,h in plan['pins'].items():assert sha(name)==h
results=[]
for z in reported['results']:
 path=a.root/(z['parameters']+'.csv');assert sha(path)==z['raw_sha'];rows=list(csv.DictReader(path.open()));old={};new={};errors=[];previous=-1
 for r in rows:
  x=integer(r['target_x']);assert previous<x<=4343;previous=x;y=float(r['observed']);before=float(r['legacy_physical']);after=float(r['rate_ledger']);assert all(math.isfinite(v) and v>=0 for v in [y,before,after]);assert integer(r['segment_age'])>=23;old[x]=(y,before);new[x]=(y,after);errors.append(abs(float(r['water_balance_error'])))
 assert len(old)==2131;ys=sorted(v[0] for v in old.values());t=.9*(len(ys)-1);i=int(t);q90=ys[i]+(ys[i+1]-ys[i])*(t-i);before=metrics(old,q90);after=metrics(new,q90)
 for key,value in before.items():assert math.isclose(value,z['old'][key],rel_tol=1e-12,abs_tol=1e-12)
 for key,value in after.items():assert math.isclose(value,z['candidate'][key],rel_tol=1e-12,abs_tol=1e-12)
 assert max(errors)<1e-8;results.append(dict(parameters=z['parameters'],before=before,after=after,max_water_balance_error=max(errors)))
with a.output.open('x') as f:json.dump(dict(status='INDEPENDENT_TRAIN_PROBE_REVIEW_PASS',results=results,fits=0,validation_rows=0,interpretation='Both inherited parameter sets degrade; reject untuned candidate, not proof that separately calibrated forcing-ledger model cannot work',reviewer_source_sha=sha(__file__)),f,indent=2,allow_nan=False)
print('PASS independent TRAIN probe review')
