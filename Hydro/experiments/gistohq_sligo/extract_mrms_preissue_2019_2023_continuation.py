#!/usr/bin/env python3
"""Weather-only extension of the verified MRMS pre-issue rain extraction from 2019-01-01 through 2023-10-14 (last target x=77015; x>=77016 is sealed). CONTINUATION: the first run was stopped by the operator at target 36875 because of server rate limiting; this root fetches first_target..77015 with faster pacing recovery.

Targets x=35064..77015 (see identity(); target x has origin x-1 and rate valid at origin-10min). Reuses
extract_mrms_preissue_verified.launch UNCHANGED (same prefix-range request, GRIB validation, basin weights,
coverage >= 0.75, release-proxy causality checks, no retries, no zero fill) by replacing only its
development-range guards. No Q or model training dependency; the observed-Q seal x>=77016 stays far above
every target here. Prepared/launched as separate immutable roots; pinned prior sources are not edited.

  prepare:  extract_mrms_preissue_2019_2023_continuation.py prepare ROOT [--preflight]
  launch:   extract_mrms_preissue_2019_2023_continuation.py launch ROOT
  audit:    extract_mrms_preissue_2019_2023_continuation.py audit ROOT
"""
import argparse,collections,csv,datetime as dt,gzip,hashlib,json,re,shutil,sys,time,urllib.error,urllib.request
from pathlib import Path
import extract_mrms_preissue_verified as E
import time as _time

# Courtesy pacing and 429 back-off only. The unthrottled preflight got HTTP 429 and a 429 on a directory listing would
# wrongly mark a whole day as absent. >=0.8 s between any two requests (the clean 2018 run averaged 0.86 s/request);
# an HTTP 429 (request refused, no data served) is re-asked after 30,60,120,240,480 s. Any other failure is still final
# and recorded; no value is ever imputed.
MIN_INTERVAL=1.0;BACKOFF=(30,60,120,240,480);_state=dict(interval=1.0,clean=0);RECOVER_AFTER=25;CAP=3.0
_orig_urlopen=urllib.request.urlopen;_last=[0.0];rate_limit_waits=[]
def _paced_urlopen(*a,**k):
 # Adaptive: each 429 widens the spacing by 50% (cap 3 s); 25 clean requests narrow it by 10% (floor 0.8 s).
 for attempt in range(len(BACKOFF)+1):
  wait=_last[0]+_state['interval']-_time.monotonic()
  if wait>0:_time.sleep(wait)
  _last[0]=_time.monotonic()
  try:
   r=_orig_urlopen(*a,**k);_state['clean']+=1
   if _state['clean']>=RECOVER_AFTER:_state['clean']=0;_state['interval']=max(0.8,_state['interval']*0.9)
   return r
  except urllib.error.HTTPError as e:
   if e.code!=429 or attempt==len(BACKOFF):raise
   _state['clean']=0;_state['interval']=min(CAP,_state['interval']*1.5);rate_limit_waits.append(BACKOFF[attempt]);_time.sleep(BACKOFF[attempt])
urllib.request.urlopen=_paced_urlopen
import verify_mrms_weather_records as V

LO,HI=35064,77015
SEAL_X=77016
HERE=Path(__file__).resolve().parent
EPOCH=E.EPOCH
BASIN=Path('/home/arash/Dropbox/HydroPINN paper/data/mrms_preissue_rate_development_20261123_screened/provenance/basin.geojson')
PATTERN=re.compile(r'href="(PrecipRate_00\.00_(\d{8})-(\d{6})\.grib2\.gz)"')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def identity(job):
 x=job['target_x']
 if type(x) is not int or not LO<=x<=HI or x>=SEAL_X:raise ValueError('Target outside 2019_2023 extension scope')
 origin=EPOCH+dt.timedelta(hours=x-1);valid=origin-dt.timedelta(minutes=10)
 if Path(job['url']).name!=f'PrecipRate_00.00_{valid:%Y%m%d-%H%M%S}.grib2.gz':raise ValueError('URL/valid/origin/target identity mismatch')
 return valid,origin

def job_url(x):
 valid=EPOCH+dt.timedelta(hours=x-1)-dt.timedelta(minutes=10)
 return f'https://mtarchive.geol.iastate.edu/{valid:%Y/%m/%d}/mrms/ncep/PrecipRate/PrecipRate_00.00_{valid:%Y%m%d-%H%M%S}.grib2.gz'

def verify(plan):
 if plan['schema']!='WeatherOnlyPreissueBasinExtension2019_2023Continuation-v1':raise ValueError('Unknown extension schema')
 pre=plan.get('preflight',False)
 want=dict(compressed_bytes=64000000 if pre else 45000000000,per_response_bytes=5000000,decompressed_bytes=200000000,wall_seconds=900 if pre else 259200,workers=1)
 if plan['limits']!=want:raise ValueError('Extraction bounds changed')
 for p,h in plan['pins'].items():
  if sha(p)!=h:raise ValueError('Pinned source changed: '+p)
 targets=set()
 for j in plan['jobs']:
  identity(j)
  if j['target_x'] in targets:raise ValueError('Duplicate hour')
  targets.add(j['target_x'])
 if pre:
  if not 1<=len(targets)<=8:raise ValueError('Preflight limited to a few hours')
 elif targets!=set(range(plan['first_target'],HI+1)):raise ValueError('Incomplete declared 2019_2023 inventory')

E.identity=identity;E.verify=verify;V.identity=identity

def listing(day,root):
 url=f'https://mtarchive.geol.iastate.edu/{day:%Y/%m/%d}/mrms/ncep/PrecipRate/';cached=root/'listings'/f'{day:%Y%m%d}.html.gz'
 if cached.exists():return gzip.decompress(cached.read_bytes()).decode('utf-8'),'reused'
 try:
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'HydroPINN bounded weather archive inventory'}),timeout=30) as response:data=response.read(5000001)
 except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError) as e:return None,repr(e)
 if len(data)>5000000:raise RuntimeError('Listing byte limit')
 cached.write_bytes(gzip.compress(data,mtime=0));return data.decode('utf-8'),'fetched'

def available_names(html,day):
 names=set()
 for name,date,stamp in PATTERN.findall(html):
  if date!=day.strftime('%Y%m%d'):raise ValueError('Directory contains wrong-date data')
  valid=dt.datetime.strptime(date+stamp,'%Y%m%d%H%M%S').replace(tzinfo=dt.timezone.utc)
  if valid.minute==50 and not valid.second:names.add(name)
 return names

def prepare(a):
 global LO
 first=a.first_target
 root=a.root.absolute();root.mkdir(parents=True,exist_ok=False);(root/'provenance').mkdir();(root/'listings').mkdir();(root/'cached').mkdir()
 targets=list(range(first,HI+1))
 if a.preflight:targets=targets[:3]
 days=sorted({(EPOCH+dt.timedelta(hours=x-1)-dt.timedelta(minutes=10)).date() for x in targets});present={};failed=[]
 if not a.no_listing:
  for day in days:
   html,how=listing(day,root)
   if html is None:failed.append((day.isoformat(),how));present[day]=set();continue
   present[day]=available_names(html,day)
 jobs=[]
 for x in targets:
  j=dict(target_x=x,url=job_url(x));valid,_=identity(j);j['available']=True if a.no_listing else Path(j['url']).name in present[valid.date()];jobs.append(j)
 (root/'cache.json').write_text('{}\n')
 sources=[Path(E.__file__),HERE/'mrms_preissue_geometry.py',Path('/mnt/3rd900/Projects/GIStoOHQ/ohqbuilder/watershed_data/mrms.py'),BASIN,Path(__file__),HERE/'verify_mrms_weather_records.py']
 for p in sources:shutil.copy2(p,root/'provenance'/p.name)
 pins={str(p):sha(p) for p in sources};pins.update({str(p):sha(p) for p in (root/'provenance').iterdir()});pins.update({str(p):sha(p) for p in (root/'listings').iterdir()});pins[str(root/'cache.json')]=sha(root/'cache.json')
 plan=dict(first_target=first,schema='WeatherOnlyPreissueBasinExtension2019_2023Continuation-v1',preflight=bool(a.preflight),jobs=jobs,pins=pins,
  limits=dict(compressed_bytes=64000000 if a.preflight else 45000000000,per_response_bytes=5000000,decompressed_bytes=200000000,wall_seconds=900 if a.preflight else 259200,workers=1),
  basin=str(BASIN),cache=str(root/'cache.json'),no_retries=True,observations=0,new_fits=0,release_basis='archive_http_last_modified',historical_delivery_proven=False,prior_records={},prior_bytes=0,
  authorization='User chat 2026-12-01: Yes, go ahead; then Download to Dropbox (2019-01-01 through 2023-10-14 MRMS pre-issue extraction, raw files in Dropbox)',failed_listing_days=failed,inventory='none: day listings took about 1 min each under server throttling, so every hour is requested directly; a missing file returns HTTP 404 and is recorded as REQUEST_FAILED (unusable, never filled)' if a.no_listing else 'daily directory listings')
 (root/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');verify(plan)
 print('PREPARED',len(jobs),'hours;',sum(j['available'] for j in jobs),'listed available;',len(failed),'failed listing days; no launch')

def launch(a):E.launch(a.root)

def audit(a):
 root=a.root.resolve(strict=True);plan=json.loads((root/'plan.json').read_text());claim=json.loads((root/'launch_claim.json').read_text());done=json.loads((root/'completion.json').read_text())
 assert claim['plan_sha256']==done['plan_sha256']==sha(root/'plan.json') and not (root/'failure.json').exists() and not plan.get('preflight')
 rows=[];counts=collections.Counter();sources={};raw_bytes=0;usable=0
 for x in range(LO,HI+1):
  f=root/'records'/f'{x:05d}.json';row=json.loads(f.read_text());V.check_record(row);assert row['target_x']==x;sources[str(f)]=sha(f)
  if 'compressed_sha256' in row:
   raw=root/'raw'/Path(row['url']).name;assert sha(raw)==row['compressed_sha256'];sources[str(raw)]=row['compressed_sha256'];raw_bytes+=raw.stat().st_size
   if row['usable']:
    with raw.open('rb') as stream:geometry=E.validated_prefix(stream.read(32768))
    for k,v in geometry.items():assert abs(v-row['grid'][k])<1e-9
  rows.append(row);counts[row.get('reason',row['status'])]+=1;usable+=int(row['usable'])
 assert usable==done['usable_hours'] and done['hours']==HI-LO+1
 out=root/'independent_audit';out.mkdir(exist_ok=False)
 with (out/'weather_rate_sidecar_2019_2023.csv').open('x') as s:
  w=csv.writer(s);w.writerow(['target_x','origin_x','valid_seconds','issue_seconds','release_proxy_seconds','coverage','rate_mm_h','usable','status'])
  for r in rows:w.writerow([r['target_x'],r['target_x']-1,r['valid_seconds'],r['issue_seconds'],r.get('release_proxy_seconds',''),r.get('coverage',''),r['rate_mm_h'] if r['usable'] else '',int(r['usable']),r['status']])
 rep=dict(status='EXTENSION_AUDITED_NATIVE_INTEGRATION_PENDING',hours=len(rows),usable=usable,unusable=len(rows)-usable,raw_bytes_hashed=raw_bytes,rejections=dict(counts),plan_sha256=claim['plan_sha256'],sidecar_sha256=sha(out/'weather_rate_sidecar_2019_2023.csv'),observations=0,new_fits=0)
 (out/'source_hashes.json').write_text(json.dumps(sources,indent=2)+'\n');(out/'review.json').write_text(json.dumps(rep,indent=2)+'\n');print(json.dumps(rep,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
 for name,fn in [('prepare',prepare),('launch',launch),('audit',audit)]:
  s=sub.add_parser(name);s.add_argument('root',type=Path);s.set_defaults(fn=fn)
  if name=='prepare':s.add_argument('--preflight',action='store_true');s.add_argument('--no-listing',action='store_true');s.add_argument('--first-target',type=int,default=LO)
 a=p.parse_args();a.fn(a)
