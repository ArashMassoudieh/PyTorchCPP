#!/usr/bin/env python3
"""TRAIN-only cached-weather feasibility of explicit dual-clock state; no fitting."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from run_urban_soil_calibration import BASE,sha,save

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('new_output',type=Path);a=p.parse_args()
    aorc=BASE/'results/hydrofusion_corrected_gauge_2015_2018'
    radar=BASE/'data/hydrofusion_full_year_training_2015_20261129/native'
    am=json.loads((aorc/'native_input_manifest.json').read_text());rm=json.loads((radar/'native_input_manifest.json').read_text())
    assert am['hourly_forcing_delay_hours']==24 and rm['rainfall_delay_hours']==rm['rainfall_release_delay_hours']==1
    assert am['catchment_area_m2']==rm['catchment_area_m2']==16737500
    # Pin complete parent files, but inspect only first2015weather records, never Q.
    assert sha(aorc/am['interval_csv'])==am['interval_csv_sha256']
    assert sha(radar/rm['interval_csv'])==rm['interval_csv_sha256']
    def weather(path):
        rows=[]
        with path.open() as f:
            for i,z in enumerate(itertools.islice(csv.DictReader(f),8760)):
                assert int(z['epoch_seconds'])==1420070400+i*3600
                valid=z.get('rainfall_valid',z['forcing_valid'])=='1'
                rain=float(z['p_mm_h']);assert not valid or math.isfinite(rain) and rain>=0
                rows.append((valid,rain))
        assert len(rows)==8760;return rows
    aw=weather(aorc/am['interval_csv']);rw=weather(radar/rm['interval_csv'])
    assert all(v for v,_ in aw)
    gaps=[]
    for i,(valid,_) in enumerate(rw):
        if not valid:
            if not gaps or i!=gaps[-1][-1]+1:gaps.append([])
            gaps[-1].append(i)
    context=BASE/'audits/full_year_training_recovery_20261129/train_storm_context.csv'
    accepted=[]
    for z in csv.DictReader(context.open()):
        target=int(z['target_x']);assert 1<target<=8760
        accepted.append(target)
    assert len(accepted)==len(set(accepted))==6112
    supported=[]
    for target in accepted:
        origin=target-1
        # Background state endsorigin-24h, using [origin-25h,origin-24h).
        # Replayed radar intervals endorigin-23h,...,origin-1h (23hourdepths).
        indices=range(origin-24,origin-1)
        if origin>=25 and aw[origin-25][0] and all(rw[i][0] for i in indices):
            supported.append(target)
    assert set(supported)==set(accepted)
    report=dict(schema='DualClockCachedWeatherTRAINFeasibility-v1',new_fits=0,new_acquisition=0,q_values_parsed=0,
        calendar_hours=8760,aorc_valid_hours=sum(v for v,_ in aw),
        radar_missing_hours=sum(map(len,gaps)),radar_missing_runs=len(gaps),longest_radar_gap_hours=max(map(len,gaps)),
        cached_aorc_valid_on_radar_gaps=sum(aw[i][0] for g in gaps for i in g),
        accepted_TRAIN_rows=len(accepted),dual_clock_rain_support_rows=len(supported),
        background_clock='AORC completedhour released under frozen24hdelay; continuous backgroundstate, no radar-gap reset',
        recent_clock='Copy backgroundstate endingorigin-24h, replay23releasedradarhourdepths toorigin-1h, then explicit unknown1hgap and forecast policy',
        not_a_fallback='Distinct declared multi-source state recipe; does not replace old inputs or claim isolated timing benefit. No unavailable rain is filled.',
        pending=['Independent as-of implementation/export/reload/causality and PET/state-time checks',
            'Explicit initial-state/warmup assumption and source binding',
            'Prospective finite calibration comparison; no skill claim from coverage alone'],
        scope='Only2015weather and acceptedTRAINidentities. Reused2016 and10yr inputs not inspected by this audit.',
        hashes={str(p):sha(p) for p in [aorc/'native_input_manifest.json',aorc/am['interval_csv'],
            radar/'native_input_manifest.json',radar/rm['interval_csv'],context,Path(__file__)]})
    save(a.new_output,report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
