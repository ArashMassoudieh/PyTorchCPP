#!/usr/bin/env python3
"""Writes the frozen D2 development-stage protocol (JSON) with FULL SHA-256 pins. Reads files, writes one NEW file; runs nothing else.
  make_d2_protocol.py NEW_PROTOCOL.json DAILY.csv PHYSICS.txt STORED_DEV.json TRAINER VERIFIER VALIDATE_CSV [--status STATUS]"""
import hashlib,json,sys
from pathlib import Path
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
a=[x for x in sys.argv[1:] if not x.startswith('--')];out=Path(a[0]);assert not out.exists();status='FROZEN-NOT-EXECUTED'
if '--status' in sys.argv:status=sys.argv[sys.argv.index('--status')+1]
a=[x for x in a if x!=status]
HERE=Path(__file__).resolve().parent
P=dict(schema='DailyHybridDevStageProtocol-v1',status=status,purpose='Daily neural-physics hybrid, DEVELOPMENT stage only: fit Oct 2008..2014-12-31, score 2015-01-01..2018-12-31. Confirmation is closed.',
 script_sha256=sha(HERE/'d2_dev_stage_runner.py'),
 pins={'daily_csv':dict(path=str(Path(a[1]).resolve()),sha256=sha(a[1])),'physics_file':dict(path=str(Path(a[2]).resolve()),sha256=sha(a[2])),'stored_dev':dict(path=str(Path(a[3]).resolve()),sha256=sha(a[3])),
       'trainer':dict(path=str(Path(a[4]).resolve()),sha256=sha(a[4])),'verifier':dict(path=str(Path(a[5]).resolve()),sha256=sha(a[5])),'validate_csv':dict(path=str(Path(a[6]).resolve()),sha256=sha(a[6]))},
 jobs=[dict(family=f,seed=s) for f in ('ffn','lstm') for s in (42,43,44)],
 limits=dict(per_fit_wall_seconds=1800,stage_wall_seconds=12600,resident_bytes_per_child=4*1024**3,address_space_bytes_per_child=16*1024**3,artifact_bytes_per_fit=5_000_000,threads=1,retries=0,gpu=False,network=False,
             note='per_fit_wall_seconds is ONE deadline shared by training and reload verification. resident_bytes_per_child (4 GiB, as proposed) is enforced by sampling the child RSS every 20 ms and killing its process group; address_space_bytes_per_child is a separate virtual-memory ceiling. Expected real-data cost about 15 minutes in total.'),
 rule=dict(min_gain_nse=0.05,text='FROZEN, unchanged: a daily neural model advances only if its 3-seed ensemble beats the frozen linear reference by >= +0.05 NSE on 2015-2018 (bar = reference NSE + 0.05, reference NSE read from the stored dev result). The physics-kernel hybrid H2 NSE is reported, never used as the bar. Otherwise stop; confirmation stays closed; no retry, no extra epochs.'),
 stopping_rules=['job table differs from the six frozen jobs (ffn,lstm x 42,43,44 in order)','any seed not a strict integer in {42,43,44}','any pinned file hash differs / runner differs from the pinned runner','daily csv fails the strict reader gate','execute mode on synthetic data / selftest mode on real data',
   'stage claim already exists (permanent)','fit claim already exists (permanent)','trainer error, per-fit wall limit, address-space limit, artifact cap, verifier FAIL, stage wall limit: the stage stops immediately; remaining fits are NOT run','no retries, no seed substitution, no re-runs'])
out.write_text(json.dumps(P,indent=1)+'\n');print('wrote',out)
