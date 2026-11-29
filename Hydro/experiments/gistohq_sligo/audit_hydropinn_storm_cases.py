#!/usr/bin/env python3
"""Retrospective event/forcing diagnosis only; realized target-hour rain is NOT a model input."""
import argparse,csv,json,statistics,math,datetime,hashlib
from pathlib import Path
from verify_one_year_inner_reliability import integer,raw
p=argparse.ArgumentParser();p.add_argument('campaign',type=Path);p.add_argument('diagnostics',type=Path);p.add_argument('new_output',type=Path);a=p.parse_args();a.new_output.mkdir(exist_ok=False);plan=json.loads((a.campaign/'screen_plan.json').read_text());diagnosis=json.loads(a.diagnostics.read_text());q90=next(z['training_q90'] for z in diagnosis['campaigns'] if z['root']==str(a.campaign));truth={integer(z['target_x']):float(z['observed']) for z in csv.DictReader((a.campaign/'support.csv').open()) if z['split']=='validation'};assert all(6551<x<=8759 for x in truth);groups=[]
for x in sorted(x for x in truth if truth[x]>q90):
 if not groups or x-groups[-1][-1]>6:groups.append([])
 groups[-1].append(x)
iso=lambda x:datetime.datetime.fromtimestamp(1420070400+x*3600,datetime.timezone.utc).isoformat();families=[]
for fam in sorted({j['family'] for j in plan['jobs']}):
 ps=[raw(a.campaign/'fits'/j['name']/'validation_predictions.csv',fam,truth) for j in plan['jobs'] if j['family']==fam];pred={x:statistics.mean(z[x][1] for z in ps) for x in truth};total=math.fsum((pred[x]-y)**2 for x,y in truth.items());events=[]
 for g in groups:events.append(dict(start_utc=iso(g[0]),end_utc=iso(g[-1]),scored_high_hours=len(g),observed_peak=max(truth[x] for x in g),predicted_peak_within_high_observed_hours=max(pred[x] for x in g),sse_fraction_of_all_scored_hours=math.fsum((pred[x]-truth[x])**2 for x in g)/total))
 families.append(dict(family=fam,events=sorted(events,key=lambda e:-e['sse_fraction_of_all_scored_hours'])[:5]))
c=json.loads(Path(plan['jobs'][0]['config']).read_text());manifest=json.loads(Path(c['hydrofusion_native_manifest_path']).read_text());assert manifest['end_interval_x_exclusive']==8759;rates={integer(z['target_x']):z for z in csv.DictReader(Path(c['hydrofusion_preissue_rain_path']).open())};storm=[]
for z in csv.DictReader((Path(c['hydrofusion_native_manifest_path']).parent/'intervals.csv').open()):
 x,rem=divmod(integer(z['epoch_seconds'])-1420070400,3600);x+=1;assert rem==0 and 0<x<=8759
 if 6764<=x<=6780:storm.append(dict(target_x=x,target_time_utc=iso(x),observed_runoff_mm_h=float(z['q_m3_s'])*3600000/manifest['catchment_area_m2'],realized_target_hour_precip_mm=float(z['p_mm_h']),available_preissue_snapshot_rate_mm_h=rates[x]['rate_mm_h'],rate_usable=rates[x]['usable']))
report=dict(method='Observed above TRAINq90 scoredhours clustered if <=6h apart; incomplete event characterization, no training threshold tuning',families=families,october_storm=storm,warning='Realized target-hour rainfall is future-information diagnostic, NEVER a deployable input or correction',source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());(a.new_output/'storm_diagnostics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
