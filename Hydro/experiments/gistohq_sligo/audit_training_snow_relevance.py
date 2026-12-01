#!/usr/bin/env python3
"""Weather-only TRAIN screen, not a snow estimate, feature selection or fitting."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from audit_full_year_rain_contract import sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('train_package', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    manifest = a.train_package/'native/native_input_manifest.json'
    m = json.loads(manifest.read_text())
    assert m['row_count'] == m['end_interval_x_exclusive'] == 8760
    assert m['first_interval_x'] == 0
    path = manifest.parent/m['interval_csv']
    assert sha(path) == m['interval_csv_sha256']
    months = {}
    total = paired = cold = near_freezing = 0
    wet_cold_runs = []
    current = []
    previous = None
    for row in csv.DictReader(path.open()):
        epoch = int(row['epoch_seconds'])
        assert epoch == 1420070400+total*3600
        total += 1
        # No discharge column is parsed or used, even for event selection.
        if row['forcing_valid'] != '1' or row['rainfall_valid'] != '1':
            if current:
                wet_cold_runs.append(current); current = []
            previous = None
            continue
        rain, temp = float(row['p_mm_h']), float(row['t_c'])
        assert math.isfinite(rain) and rain >= 0 and math.isfinite(temp)
        paired += 1
        cold += temp <= 0
        near_freezing += -1 <= temp <= 2
        key = datetime.fromtimestamp(epoch, timezone.utc).strftime('%Y-%m')
        s = months.setdefault(key, dict(paired_hours=0, cold_hours=0,
            wet_cold_hours=0, precip_mm=0., precip_at_or_below_zero_mm=0.,
            precip_near_freezing_mm=0.))
        s['paired_hours'] += 1
        s['cold_hours'] += temp <= 0
        s['precip_mm'] += rain
        if temp <= 0:
            s['precip_at_or_below_zero_mm'] += rain
        if -1 <= temp <= 2:
            s['precip_near_freezing_mm'] += rain
        if rain > 0 and temp <= 0:
            s['wet_cold_hours'] += 1
            if previous != epoch-3600 and current:
                wet_cold_runs.append(current); current = []
            current.append(dict(epoch=epoch, rain_mm=rain))
            previous = epoch
        else:
            if current:
                wet_cold_runs.append(current); current = []
            previous = None
    if current:
        wet_cold_runs.append(current)
    assert total == 8760
    summed = {k: sum(s[k] for s in months.values()) for k in
        ['wet_cold_hours', 'precip_mm', 'precip_at_or_below_zero_mm', 'precip_near_freezing_mm']}
    report = dict(schema='TRAINWeatherSnowRelevanceScreen-v1', new_fits=0,
        q_values_parsed=0, calendar_hours=total, paired_valid_hours=paired,
        cold_hours=cold, near_freezing_hours=near_freezing, totals=summed,
        months=months, wet_cold_runs=len(wet_cold_runs),
        wet_cold_largest_runs=sorted([dict(start_utc=datetime.fromtimestamp(z[0]['epoch'], timezone.utc).isoformat(),
            hours=len(z), precipitation_mm=sum(v['rain_mm'] for v in z))
            for z in wet_cold_runs], key=lambda z:z['precipitation_mm'], reverse=True)[:5],
        simultaneous_valid_time_pairs=True,
        common_asof_release_delay_hours=max(m['hourly_forcing_delay_hours'],m['rainfall_release_delay_hours']),
        current_feature_valid_time_mismatch_hours=m['hourly_forcing_delay_hours']-m['rainfall_delay_hours'],
        interpretation='Cold coincident precipitation is a plausibility screen only, not observed snowfall, '
            'snow fraction, SWE, melt contribution or a prediction-skill result. These valid-time pairs '
            'would be available jointly only after the slower temperature release assumption.',
        limitations=['No snow or SWE observations; rain product may have winter precipitation biases.',
            'Temperature is retained coarse provider-point covariate, not verified basin snow-phase temperature.',
            'Missing weather remains missing; unknown initial snowpack and pre2015 spinup unresolved.',
            'No snow-storage accumulation/melt or future-day extrema were constructed.'],
        hashes={str(f):sha(f) for f in (manifest,path,Path(__file__))})
    a.output.mkdir(exist_ok=False)
    (a.output/'review.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['months','hashes']},indent=2))


if __name__ == '__main__':
    main()
