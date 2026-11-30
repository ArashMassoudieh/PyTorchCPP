#!/usr/bin/env python3
"""TRAIN-only committed water budget of a completed candidate; no new fit."""
import argparse
import csv
import json
from pathlib import Path
from prototype_urban_soil_routing import Parameters,State,step
from run_urban_soil_calibration import sha,save

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('new_output',type=Path);a=p.parse_args()
    plan=json.loads((a.root/'plan.json').read_text());config=json.loads(Path(plan['train_config']).read_text())
    manifest=Path(config['hydrofusion_native_manifest_path']);m=json.loads(manifest.read_text())
    assert m['row_count']==m['end_interval_x_exclusive']==8760
    native=manifest.parent/m['interval_csv'];assert sha(native)==plan['pins'][str(native)]
    selected=a.root/'selected_parameters.json';done=json.loads((a.root/'completion.json').read_text());assert sha(selected)==done['hashes']['selected_parameters.json']
    params=Parameters(*json.loads(selected.read_text())['parameters'])
    w=[(float(z['p_mm_h']),z['rainfall_valid']=='1',z['forcing_valid']=='1') for z in csv.DictReader(native.open())]
    assert len(w)==8760;days={int(z['day_start_epoch_seconds'])+86400:z for z in m['daily_pet']}
    state=None;rain=et=q=lost=0.;resets=[];segments=0;causes={}
    for h in range(1,8760):
        ri,mi=h-2,h-25;end=(1420070400+h*3600-86400-7*3600)//86400*86400+7*3600;pet=days.get(end)
        good=ri>=0 and mi>=0 and w[ri][1] and w[mi][2] and pet and pet['valid']
        if not good:
            if state is not None:
                lost+=state.total();cause='missing_rain' if ri>=0 and not w[ri][1] else 'missing_met_or_pet'
                causes[cause]=causes.get(cause,0)+1
                resets.append(dict(origin_hour=h,discarded_soil_mm=state.soil_mm,
                    discarded_routing_mm=state.fast_mm+state.slow_mm,cause=cause))
            state=None;continue
        if state is None:state=State();segments+=1
        rain+=w[ri][0];z=step(state,params,w[ri][0],pet['reference_et_mm_day']/24)
        state=z.state;et+=z.actual_et_depth_mm;q+=z.discharge_depth_mm
    final=state.total() if state else 0.;residual=rain-et-q-lost-final;assert abs(residual)<1e-7
    report=dict(scope='Selected candidate TRAIN-only committed waterledger; excludes overlapping uncommitted forecast copies',
        rain_committed_mm=rain,actual_et_mm=et,committed_routed_outflow_mm=q,
        discarded_storage_at_gap_resets_mm=lost,final_storage_mm=final,ledger_residual_mm=residual,
        segments=segments,reset_causes=causes,discarded_fraction_of_committed_rain=lost/rain,
        largest_resets=sorted(resets,key=lambda z:z['discarded_soil_mm']+z['discarded_routing_mm'],reverse=True)[:10],
        interpretation='Explicit empty model restarts discard simulated stored water. '
            'Per-step closure does not establish continuous-catchment-state closure; no proof of a forecast remedy.',
        new_fits=0,q_values_parsed=0,source_sha=sha(Path(__file__)))
    save(a.new_output,report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
