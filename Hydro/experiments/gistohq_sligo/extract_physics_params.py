#!/usr/bin/env python3
"""Writes the strict key=value physics-parameter file used by the D2 trainer from a stored calibration JSON (daily_hybrid_dev.json layout).
Takes the seed-0 development (fit_end 2014-12-31) calibration, verifies all nine parameters are finite and inside the frozen DE bounds, and records the
FULL SHA-256 of the source JSON. Reads one file, writes one NEW file; performs no calibration.   extract_physics_params.py SOURCE.json NEW_OUT.txt"""
import hashlib,json,math,sys
from pathlib import Path
BOUNDS=dict(imperv=(0,.35),C=(30,600),g=(.3,4),e0=(0,2.5),e1=(0,2.5),phi=(150,230),kf=(.05,.95),kp=(.002,.15),ks=(.002,.15))
src,out=Path(sys.argv[1]),Path(sys.argv[2]);assert not out.exists(),'refusing existing output'
d=json.loads(src.read_text());assert d['fit_end']=='2014-12-31','development fit window required';cal=[c for c in d['calibration'] if c['seed']==0];assert len(cal)==1
p=cal[0]['params'];assert set(p)==set(BOUNDS),sorted(p)
for k,(lo,hi) in BOUNDS.items():assert math.isfinite(p[k]) and lo<=p[k]<=hi,(k,p[k])
out.write_text('schema=DailyHybridPhysicsParams-v1\nsource_sha256='+hashlib.sha256(src.read_bytes()).hexdigest()+'\nfit_end=2014-12-31\n'+''.join(f'{k}={float(p[k])!r}\n' for k in BOUNDS))
print('wrote',out)
