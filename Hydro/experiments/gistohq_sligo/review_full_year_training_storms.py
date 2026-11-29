#!/usr/bin/env python3
"""Read-only TRAIN storm/context diagnosis, no model fitting or evaluation-period tuning."""
import csv,json,math,statistics,argparse,hashlib,datetime
from pathlib import Path
from verify_one_year_inner_reliability import integer
p=argparse.ArgumentParser();p.add_argument('csv',type=Path);p.add_argument('new_json',type=Path);a=p.parse_args();assert not a.new_json.exists();rows={}
for z in csv.DictReader(a.csv.open()):
 x=integer(z['target_x']);assert 1<=x<=8760 and x not in rows
 v={k:float(z[k]) for k in z if k!='target_x'};assert all(math.isfinite(t) and t>=0 for t in v.values());rows[x]=v
assert len(rows)==6112
ys=sorted(z['observed'] for z in rows.values());t=.9*(len(ys)-1);i=int(t);q90=ys[i]+(ys[i+1]-ys[i])*(t-i);mean=statistics.mean(ys);sst=math.fsum((y-mean)**2 for y in ys)
metric=lambda name:dict(nse=1-math.fsum((z[name]-z['observed'])**2 for z in rows.values())/sst,pbias_percent=100*math.fsum(z[name]-z['observed'] for z in rows.values())/math.fsum(ys))
events=[]
for x in sorted(x for x,z in rows.items() if z['observed']>q90):
 if not events or x-events[-1][-1]>6:events.append([])
 events[-1].append(x)
profiles=[]
for g in events:
 peak=max(g,key=lambda x:rows[x]['observed']);r=rows[peak];profiles.append(dict(start_x=g[0],end_x=g[-1],peak_x=peak,peak_mm_h=r['observed'],origin_q_mm_h=r['origin_q'],snapshot_rate_mm_h=r['available_snapshot_rate'],available_hourly_rain_mm_h=r['available_hourly_rain'],rain_age_hours=r['rain_age_hours'],segment_age_hours=r['segment_age_hours'],physical_next=r['next_physical'],rise_ratio=r['observed']/max(r['origin_q'],1e-9),peak_time_utc=datetime.datetime.fromtimestamp(1420070400+peak*3600,datetime.timezone.utc).isoformat()))
profiles.sort(key=lambda z:-z['peak_mm_h']);summary=dict(scope='Full2015TRAIN only; all selectedevent/thresholddecisions useTRAIN',rows=len(rows),q90_training_only=q90,physical_default=metric('next_physical'),persistence=metric('origin_q'),above_q90_hours=sum(z['observed']>q90 for z in rows.values()),event_groups=len(events),peak_available_snapshot_zero=sum(e['snapshot_rate_mm_h']==0 for e in profiles),peak_old_hourly_rain_zero=sum(e['available_hourly_rain_mm_h']==0 for e in profiles),peak_segment_age_lt24=sum(e['segment_age_hours']<24 for e in profiles),profiles=profiles,source_sha=hashlib.sha256(a.csv.read_bytes()).hexdigest(),script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_fits=0)
a.new_json.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='profiles'},indent=2));print('TOP6',json.dumps(profiles[:6],indent=2))
