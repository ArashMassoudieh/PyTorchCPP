#!/usr/bin/env python3
"""TRAIN-only source contract audit, no observations parsed and no fitting."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('train_package', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    manifest = a.train_package/'native/native_input_manifest.json'
    m = json.loads(manifest.read_text())
    assert m['end_interval_x_exclusive'] == m['row_count'] == 8760
    assert m['rainfall_product'] == 'MRMS_RadarOnly_QPE_01H'
    assert m['rainfall_delay_hours'] == m['rainfall_release_delay_hours'] == 1
    native = manifest.parent/m['interval_csv']
    assert sha(native) == m['interval_csv_sha256']
    # Read only weather columns; there is no Q conversion or score calculation.
    count = valid = 0
    for row in csv.DictReader(native.open()):
        assert int(row['epoch_seconds']) == 1420070400+count*3600
        if row['rainfall_valid'] == '1':
            rain = float(row['p_mm_h'])
            assert math.isfinite(rain) and rain >= 0
            valid += 1
        count += 1
    assert count == 8760
    weather = a.train_package/'weather/preissue_rain.csv'
    usable = 0
    release_lags = []
    for count, row in enumerate(csv.DictReader(weather.open()), 1):
        target, origin = int(row['target_x']), int(row['origin_x'])
        assert target == count and origin == target-1 and target <= 8760
        issue = 1420070400+origin*3600
        assert int(row['issue_seconds']) == issue
        assert int(row['valid_seconds']) == issue-600
        if row['usable'] == '1':
            rate, coverage = float(row['rate_mm_h']), float(row['coverage'])
            release = int(row['release_proxy_seconds'])
            assert math.isfinite(rate) and rate >= 0 and .75 <= coverage <= 1.000000000001
            assert issue-600 <= release <= issue
            release_lags.append(release-(issue-600))
            usable += 1
        else:
            assert row['usable'] == '0' and row['rate_mm_h'] == ''
    assert count == 8760
    report = dict(schema='FullYearTRAINRainContract-v1', new_fits=0, q_values_parsed=0,
        native_rain_valid_intervals=valid, snapshot_usable=usable,
        native_hour_depth=dict(units='mm over exactly one hour',
            interval_at_origin='[origin-2h, origin-1h)',
            release_at='origin under assumed1h release',
            operational_delivery_proven=False),
        snapshot=dict(units='instantaneous mm/h', valid_at='origin-10min',
            archive_proxy_lag_seconds_range=[min(release_lags), max(release_lags)],
            accumulated_depth_observed=False, operational_delivery_proven=False),
        state_path=dict(committed_to='origin-1h',
            projection_to_origin='one hour with unknown rainfall explicitly assumed zero',
            forecast='latest instantaneous rate held constant over next hour; assumption only',
            snapshot_changes_committed_state=False),
        conclusion='Available hourly depths and instantaneous rates are distinct. '
            'One missing recent hour of rain is assumed dry during state projection. '
            'This identifies a state/forcing hypothesis, not its contribution to error.',
        next_gate='Validate causal sub-hourly accumulated rainfall with release provenance '
            'before claiming a recent observed-depth input. No backward fill from a single '
            'snapshot, future realized rain, or missing-to-zero conversion.',
        hashes={str(f): sha(f) for f in (manifest, native, weather, Path(__file__))})
    a.output.mkdir(exist_ok=False)
    (a.output/'review.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
