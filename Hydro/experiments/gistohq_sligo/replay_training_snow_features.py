#!/usr/bin/env python3
"""Unfitted TRAIN weather feature replay; no discharge or optimizer."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from audit_full_year_rain_contract import sha
from prototype_causal_snow_features import Day, SnowFeatures


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('train_package',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    manifest=a.train_package/'native/native_input_manifest.json'
    m=json.loads(manifest.read_text())
    assert m['row_count']==m['end_interval_x_exclusive']==8760
    assert m['hourly_forcing_delay_hours']==24
    assert m['rainfall_release_delay_hours']==1
    path=manifest.parent/m['interval_csv']
    assert sha(path)==m['interval_csv_sha256']
    days={}
    for index,row in enumerate(csv.DictReader(path.open())):
        assert index<8760 and int(row['epoch_seconds'])==1420070400+index*3600
        pair=None
        if row['forcing_valid']=='1' and row['rainfall_valid']=='1':
            pair=float(row['p_mm_h']),float(row['t_c'])
            assert math.isfinite(pair[0]) and pair[0]>=0 and math.isfinite(pair[1])
        days.setdefault(index//24,[]).append(pair)
    assert index==8759 and len(days)==365
    features=[]; model=SnowFeatures(); complete=0; longest=run=0
    for day,values in sorted(days.items()):
        assert len(values)==24
        valid=all(v is not None for v in values)
        complete+=valid
        run=run+1 if valid else 0;longest=max(longest,run)
        end=(day+1)*24
        # Full UTC-day precipitation depth and mean of co-valid hourly T.
        # This aggregation convention is explicit, not claimed identical to Daymet.
        forcing=Day(day*24,end+1,end+24,
            math.fsum(v[0] for v in values) if valid else None,
            statistics.mean(v[1] for v in values) if valid else None)
        if end+24>8760:
            continue # Last training day's temperature is not yet released in TRAIN.
        z=model.advance(forcing,issue_hour=end+24)
        features.append(z.__dict__)
    a.output.mkdir(exist_ok=False)
    with (a.output/'daily_features.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(features[0]));writer.writeheader();writer.writerows(features)
    prototype=Path(__file__).with_name('prototype_causal_snow_features.py')
    report=dict(status='UNFITTED_CAUSAL_TRAIN_FEATURE_REPLAY_COMPLETE',new_fits=0,
        q_values_parsed=0,input_days=365,complete_weather_days=complete,
        longest_complete_daily_run=longest,days_released_within_TRAIN=len(features),
        known_swe_days=sum(v['swe_mm'] is not None for v in features),
        gs30_available_days=sum(v['gs30_mm'] is not None for v in features),
        gs120_available_days=sum(v['gs120_mm'] is not None for v in features),
        initialization='unknown initial SWE; missing weather permanently invalidates SWE until explicit state reinitialization',
        release='Each completedUTCday waits for last temperature release at valid_end+24hours',
        definition='Daily UTC precip sum / mean of co-valid hourly temperature; prescribed DDF4, percentage-normalized published partition; uncalibrated proxy, not observed snow.',
        no_skill_claim=True,production_accepted=False,
        hashes={str(f):sha(f) for f in [manifest,path,prototype,Path(__file__),a.output/'daily_features.csv']})
    (a.output/'review.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
