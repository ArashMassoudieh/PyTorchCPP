#!/usr/bin/env python3
"""Zero-fit evaluation of the FROZEN single-clock (reset-at-gaps) urban soil candidate on later windows.
Adapted from verify_urban_soil_calibration_v2.replay (asserts manifest end in [8760,17544]); logic unchanged.
Weather only; no fitting. Output: target_x,predicted in mm/h."""
import csv,json,sys
from pathlib import Path
from prototype_asof_soil_routing import AsOfSoilRouting,ReleasedRain,RateSnapshot
from prototype_urban_soil_routing import Parameters,State
BASE=Path('/home/arash/Dropbox/HydroPINN paper')
def replay(manifest,rain_csv,parameters):
 m=json.loads(Path(manifest).read_text());weather=[]
 for i,z in enumerate(csv.DictReader((Path(manifest).parent/m['interval_csv']).open())):
  assert int(z['epoch_seconds'])==1420070400+i*3600;weather.append((float(z['p_mm_h']),z['rainfall_valid']=='1',z['forcing_valid']=='1'))
 assert len(weather)==m['end_interval_x_exclusive']
 days={int(z['day_start_epoch_seconds'])+86400:z for z in m['daily_pet']};snap={}
 for z in csv.DictReader(open(rain_csv,newline='')):
  if z['usable']=='1':snap[int(z['origin_x'])]=RateSnapshot(int(z['valid_seconds'])-1420070400,int(z['release_proxy_seconds'])-1420070400,float(z['rate_mm_h']))
 model=None;pred={}
 for origin in range(1,len(weather)):
  rain,met=origin-2,origin-25;end=(1420070400+origin*3600-86400-7*3600)//86400*86400+7*3600;petrow=days.get(end)
  if not(rain>=0 and met>=0 and weather[rain][1] and weather[met][2] and petrow and petrow['valid']):model=None;continue
  if model is None:model=AsOfSoilRouting(parameters,initial_state=State(),initial_state_basis='Explicit empty model segment restart')
  pet=petrow['reference_et_mm_day']/24;release=(end+86400-1420070400)//3600
  model.commit(ReleasedRain(origin-1,origin,weather[rain][0],pet,release),issue_hour=origin)
  if origin in snap:pred[origin+1]=model.forecast(origin_hour=origin,pet_demand_estimate_mm=pet,pet_estimate_release_hour=release,snapshot=snap[origin]).next_discharge_depth_mm
 return pred
if __name__=='__main__':
 sel=json.loads((BASE/'results/urban_soil_static_full_year_20261130/selected_parameters.json').read_text());p=Parameters(*sel['parameters']);D=BASE/'data/hydrofusion_multi_year_2018_inputs_20261201_b'
 out=replay(D/'native_eval2018_end35063/native_input_manifest.json',D/'preissue_rain.csv',p)
 with open(sys.argv[1],'x') as f:
  f.write('target_x,predicted\n')
  for x in sorted(out):f.write(f'{x},{out[x]!r}\n')
 print('rows',len(out))
