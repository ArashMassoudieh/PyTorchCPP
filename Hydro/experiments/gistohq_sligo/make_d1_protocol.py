#!/usr/bin/env python3
"""Writes the frozen D1 execution protocol (JSON) with FULL SHA-256 pins. Reads files, computes hashes, writes one NEW file; runs nothing else.
  make_d1_protocol.py NEW_PROTOCOL.json DAILY.csv STORED_DEV.json STORED_CONFIRM.json [--synthetic]"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
a=[x for x in sys.argv[1:] if not x.startswith('--')];synthetic='--synthetic' in sys.argv;out=Path(a[0]);assert not out.exists()
ANALYSIS=Path('/home/arash/Dropbox/HydroPINN paper/analysis_20261206');HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ANALYSIS));sys.path.insert(0,str(HERE));import daily_hybrid as H
import pandas as pd
d=pd.read_csv(a[1],index_col=0,parse_dates=True);lab=np.array([str(t)[:10] for t in d.index]);ok=(lab>='2015-01-01')&(lab<='2015-12-31')&(np.arange(len(d))>=128)&np.isfinite(d.q_mm_h.values)
NP,GENS=54,160;per=NP+GENS*NP
P=dict(schema='DailyFitLengthProtocol-v1',status='FROZEN-NOT-EXECUTED' if not synthetic else 'SYNTHETIC-SELFTEST-PROTOCOL',
 purpose='Daily fit-length comparison: 1 year vs approximately 6.25 years vs approximately 10.25 years, same evaluation windows, stored calibrations reused. Not an exact ten-year comparison.',
 script_sha256=sha(HERE/'daily_hybrid_fitlength.py'),
 pins={'daily_csv':dict(path=str(Path(a[1]).resolve()),sha256=sha(a[1])),'daily_hybrid_py':dict(path=str(ANALYSIS/'daily_hybrid.py'),sha256=sha(ANALYSIS/'daily_hybrid.py')),
       'daily_reference_py':dict(path=str(HERE/'daily_simulation_reference.py'),sha256=sha(HERE/'daily_simulation_reference.py')),
       'stored_dev':dict(path=str(Path(a[2]).resolve()),sha256=sha(a[2])),'stored_confirm':dict(path=str(Path(a[3]).resolve()),sha256=sha(a[3]))},
 fit_windows=dict(one_year=dict(start='2015-01-01',end='2015-12-31',label='1 year (calendar 2015)',calibrations='NEW: 3 DE runs'),
                  dev_6y=dict(start='2008-10-01',end='2014-12-31',label='October 2008-2014, approximately 6.25 years',calibrations='STORED (daily_hybrid_dev.json); ridge replay only'),
                  confirm_10y=dict(start='2008-10-01',end='2018-12-31',label='October 2008-2018, approximately 10.25 years',calibrations='STORED (daily_hybrid_confirm.json); ridge replay only')),
 evaluation_windows={'2019_2023_10_14':['2019-01-01','2023-10-14'],'2019_2021':['2019-01-01','2021-12-31']},
 one_year_expected_valid_days=int(ok.sum()),spin_up_days=128,models=['reference (kernels+squares+harmonics, ridge 1e-3)','physics-only (9-parameter water balance)','hybrid H2 (reference + q_phys, saturation, fast, slow)'],
 de=dict(bounds=H.BOUNDS.tolist(),param_names=H.NAMES,seeds=H.SEEDS,population=NP,generations=GENS,mutation_F=0.7,crossover_CR=0.8,strategy='rand/1/bin, greedy replacement, clip to bounds',
         objective='1 - NSE(q_mm_day_fit) + 0.5 * |sum(sim)-sum(obs)| / sum(obs)   (frozen daily_hybrid.objective; fit days only)',objective_calls_per_seed=per,objective_call_cap_total=per*3,
         note='calls per seed = population + generations*population = 54 + 160*54; any other count stops the run'),
 rule=dict(primary_window='2019_2023_10_14',min_dNSE=0.03,text='Longer fit is better only if (approximately 10.25-year fit) minus (1-year fit) dNSE >= +0.03 for the hybrid H2 with DE seed 0 AND the paired month-block bootstrap (2000 resamples, seed 0) 5th percentile > 0 on 2019-01-01..2023-10-14, and all three DE seeds agree; otherwise NOT SUPPORTED (or UNSTABLE if seeds disagree). PBIAS +/-2 is reported, not expected.'),
 replay_acceptance='Before any new calibration, the stored dev (fit <=2014, score 2015-2018) and confirm (fit <=2018, score 2019-21 and 2019-23) results are replayed from the stored parameters and must reproduce the stored NSE, PBIAS and n to 1e-9 for the reference, physics-only and H2 of every stored seed.',
 limits=dict(wall_seconds_total=3600,address_space_bytes_per_worker=8*1024**3,worker_processes=3,gpu=False,network=False,writes='one new JSON output only',expected_wall_seconds_real_data='about 180-240'),
 stopping_rules=['any pinned file hash differs','script differs from the pinned script','daily csv is not the pinned input','execute mode on synthetic data / selftest mode on real data','replay of stored results does not reproduce them to 1e-9',
   'one-year window valid-day count differs from the pinned count','objective-call count differs from 8694 per seed / 26082 total','non-finite objective, parameter or prediction','wall-time cap exceeded','output file already exists',
   'no retries, no re-runs with other seeds, no widening of bounds, no recalibration of stored windows, no variant search'])
out.write_text(json.dumps(P,indent=1)+'\n');print('wrote',out,'| one-year valid days',int(ok.sum()),'| script',P['script_sha256'][:12])
