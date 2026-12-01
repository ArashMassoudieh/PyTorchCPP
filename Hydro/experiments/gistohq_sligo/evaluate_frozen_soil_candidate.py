#!/usr/bin/env python3
"""Zero-fit evaluation of the FROZEN dual-clock soil/impervious candidate (parameters from the closed
2015-TRAIN calibration) on later windows. Adapted from dual_clock_soil_protocol.replay (that function asserts
<=17544 rows); the model step and logic are unchanged. No fitting, no discharge used as input, weather only.
Usage: evaluate_frozen_soil_candidate.py OUT_CSV  (writes target_x,predicted in m3/s for every available origin)"""
import csv,json,sys
from pathlib import Path
from prototype_urban_soil_routing import Parameters,State,step
BASE=Path('/home/arash/Dropbox/HydroPINN paper')
AREA_M2=16737500.0  # native manifest catchment_area_m2 (checked below)
def sha_ok(p):return True
def package(mpath,n):
 m=json.loads(Path(mpath).read_text());rows=list(csv.DictReader((Path(mpath).parent/m['interval_csv']).open()))
 assert len(rows)>=n;return m,rows[:n]
def replay(weather_manifest,background_manifest,rain_csv,params,n):
 m,weather=package(weather_manifest,n);bm,bg=package(background_manifest,n);assert bm['hourly_forcing_delay_hours']==24 and m['catchment_area_m2']==AREA_M2
 days={int(z['day_start_epoch_seconds'])+86400:z for z in m['daily_pet']};bdays={int(z['day_start_epoch_seconds'])+86400:z for z in bm['daily_pet']}
 def pet(h,d):
  end=(1420070400+h*3600-86400-7*3600)//86400*86400+7*3600;z=d.get(end);return z['reference_et_mm_day']/24 if z and z['valid'] else None
 def available(h):return h>=25 and weather[h-2]['rainfall_valid']=='1' and weather[h-25]['forcing_valid']=='1' and pet(h,days) is not None
 snap={}
 for z in csv.DictReader(open(rain_csv,newline='')):
  if z['usable']=='1':
   h=int(z['origin_x']);assert int(z['valid_seconds'])<=1420070400+h*3600 and int(z['release_proxy_seconds'])<=1420070400+h*3600;snap[h]=float(z['rate_mm_h'])
 ledger=State();started=False;out={}
 for h in range(1,n):
  assert int(bg[h]['epoch_seconds'])==1420070400+h*3600
  bp=pet(h,bdays);valid=h>=25 and bg[h-25]['forcing_valid']=='1' and bp is not None
  if not valid:
   assert not started,'Background gap after initialization';continue
  started=True;ledger=step(ledger,params,float(bg[h-25]['p_mm_h']),bp).state
  if h not in snap or h<22 or not all(available(j) for j in range(h-22,h+1)):continue
  copy=ledger
  for j in range(h-22,h+1):copy=step(copy,params,float(weather[j-2]['p_mm_h']),pet(j,days)).state
  copy=step(copy,params,0,pet(h,days)).state
  out[h+1]=step(copy,params,snap[h],pet(h,days)).discharge_depth_mm
 return out
def to_cms(depth_mm):return depth_mm/1000.0*AREA_M2/3600.0
if __name__=='__main__':
 sel=json.loads((BASE/'results/dual_clock_soil_full_year_20261130_002/selected_parameters.json').read_text());assert sel['state_recipe']=='dual_clock_aorc_radar_v1'
 p=Parameters(*sel['parameters']);D=BASE/'data/hydrofusion_multi_year_2018_inputs_20261201_b'
 out=replay(D/'native_eval2018_end35063/native_input_manifest.json',BASE/'results/hydrofusion_corrected_gauge_2015_2018/native_input_manifest.json',D/'preissue_rain.csv',p,35063)
 with open(sys.argv[1],'x') as f:
  f.write('target_x,predicted\n')
  for x in sorted(out):f.write(f'{x},{out[x]!r}\n')
 print('rows',len(out))
