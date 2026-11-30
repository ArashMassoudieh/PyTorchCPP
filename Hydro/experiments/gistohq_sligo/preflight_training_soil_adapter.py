#!/usr/bin/env python3
"""Fixed-parameter weather-only wiring check; no Q parsing, scoring or fitting."""
import argparse
import csv
import json
import math
from pathlib import Path
from audit_full_year_rain_contract import sha
from prototype_asof_soil_routing import AsOfSoilRouting, ReleasedRain, RateSnapshot
from prototype_urban_soil_routing import Parameters, State


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train_package',type=Path)
    parser.add_argument('accepted_context',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    manifest=a.train_package/'native/native_input_manifest.json'
    m=json.loads(manifest.read_text())
    assert m['row_count']==m['end_interval_x_exclusive']==8760
    assert (m['rainfall_delay_hours'],m['rainfall_release_delay_hours'],
            m['hourly_forcing_delay_hours'],m['daily_pet_delay_hours'])==(1,1,24,24)
    assert m['daily_pet_utc_start_hour']==7
    native=manifest.parent/m['interval_csv'];assert sha(native)==m['interval_csv_sha256']
    epoch=1420070400; weather=[]
    for i,z in enumerate(csv.DictReader(native.open())):
        assert i<8760 and int(z['epoch_seconds'])==epoch+i*3600
        # Deliberately do not retain or parse Q or target masks.
        weather.append(dict(rain=float(z['p_mm_h']),rain_valid=z['rainfall_valid']=='1',
                            met_valid=z['forcing_valid']=='1'))
    assert len(weather)==8760
    daily={}
    for z in m['daily_pet']:
        end=int(z['day_start_epoch_seconds'])+86400
        assert end not in daily
        daily[end]=z
    snapshot_path=a.train_package/'weather/preissue_rain.csv';snapshot={}
    for z in csv.DictReader(snapshot_path.open()):
        target,origin=int(z['target_x']),int(z['origin_x'])
        assert 1<=target<=8760 and target==origin+1
        if z['usable']=='1':
            snapshot[origin]=RateSnapshot(int(z['valid_seconds'])-epoch,
                int(z['release_proxy_seconds'])-epoch,float(z['rate_mm_h']))
    accepted={}
    for z in csv.DictReader(a.accepted_context.open()):
        target=int(z['target_x']);assert 0<target<=8760 and target not in accepted
        accepted[target]=float(z['available_hourly_rain'])
    assert len(accepted)==6112
    # Fixed numerical example: these are not selected/fitted basin coefficients.
    parameters=Parameters(.3,50.,120.,.5,72.)
    outputs=[];model=None;segments=0;max_residual=0.
    for origin in range(1,8760):
        rain_index,met_index=origin-2,origin-25
        available_before=epoch+origin*3600-86400
        day_end=(available_before-7*3600)//86400*86400+7*3600
        pet_record=daily.get(day_end)
        good=(rain_index>=0 and met_index>=0 and weather[rain_index]['rain_valid']
              and weather[met_index]['met_valid'] and pet_record is not None and pet_record['valid'])
        if not good:
            model=None # Next valid segment gets an explicitly labeled model restart.
            continue
        if model is None:
            model=AsOfSoilRouting(parameters,initial_state=State(),
                initial_state_basis='explicit empty model restart, same segment convention as baseline; not observed storage')
            segments+=1
        pet=float(pet_record['reference_et_mm_day'])/24.
        pet_release=(day_end+86400-epoch)//3600
        assert pet_release<=origin
        result=model.commit(ReleasedRain(origin-1,origin,weather[rain_index]['rain'],pet,pet_release),issue_hour=origin)
        max_residual=max(max_residual,abs(result.ledger_residual_mm))
        target=origin+1
        if target not in accepted:continue
        assert math.isclose(weather[rain_index]['rain'],accepted[target],rel_tol=1e-14,abs_tol=1e-14)
        assert origin in snapshot
        saved=model.state
        forecast=model.forecast(origin_hour=origin,pet_demand_estimate_mm=pet,
            pet_estimate_release_hour=pet_release,snapshot=snapshot[origin])
        assert model.state==saved and forecast.unknown_rain_gap_hours==1
        outputs.append(dict(target_x=target,rain_valid_end_x=origin-1,
            rain_release_x=origin,pet_estimate_release_x=pet_release,
            available_hourly_rain=weather[rain_index]['rain'],pet_demand_estimate_mm=pet,
            origin_soil_mm=forecast.origin_state.soil_mm,origin_fast_mm=forecast.origin_state.fast_mm,
            origin_slow_mm=forecast.origin_state.slow_mm,
            next_discharge_depth_mm=forecast.next_discharge_depth_mm))
    assert {z['target_x'] for z in outputs}==accepted.keys()
    a.output.mkdir(exist_ok=False)
    with (a.output/'features.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(outputs[0]));writer.writeheader();writer.writerows(outputs)
    sources=[manifest,native,snapshot_path,a.accepted_context,Path(__file__),
        Path(__file__).with_name('prototype_asof_soil_routing.py'),
        Path(__file__).with_name('prototype_urban_soil_routing.py'),a.output/'features.csv']
    report=dict(status='TRAIN_WEATHER_ASOF_WIRING_PASS_NOT_SKILL',rows=len(outputs),
        segments=segments,max_commit_water_ledger_residual_mm=max_residual,
        fixed_parameters=parameters.__dict__,q_values_parsed=0,new_fits=0,
        production_integrated=False,reference_only_forecast_assumptions='One unknown recent hour dry; future snapshot rate held one hour. No improvement claim.',
        accepted_baseline_rain_and_support_match=True,hashes={str(p):sha(p) for p in sources})
    (a.output/'review.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
