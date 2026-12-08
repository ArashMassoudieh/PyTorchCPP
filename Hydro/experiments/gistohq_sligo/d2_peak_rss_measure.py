#!/usr/bin/env python3
"""Measures the PEAK resident memory of the real D2 binaries on SYNTHETIC data (informational; one run each, no tuning): trainer (ffn, lstm) and the reload verifier on the produced bundles.
  d2_peak_rss_measure.py BIN_DIR SYNTH.csv SYNTH_PHYSICS.txt SCRATCH EVIDENCE.json"""
import json,resource,subprocess,sys,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
BIN,CSV,PHYS,SCR,EVID=[Path(a) for a in sys.argv[1:6]];SCR.mkdir(parents=True,exist_ok=True)
def measure(cmd):   # each in its own python so ru_maxrss of children is for exactly this process tree
    code="import resource,subprocess,sys,json;r=subprocess.run(sys.argv[1:],capture_output=True,text=True);print(json.dumps(dict(rc=r.returncode,maxrss_kb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,last=(r.stdout+r.stderr).strip().splitlines()[-1:])))"
    r=subprocess.run(['python3','-c',code,*[str(c) for c in cmd]],capture_output=True,text=True);return json.loads(r.stdout)
def trainer(fam):
    out=SCR/f'rss_{fam}'
    if out.exists():shutil.rmtree(out)
    m=measure([BIN/'daily_hybrid_trainer',fam,42,'dev',CSV,PHYS,out]);return fam,out,m
with ThreadPoolExecutor(2) as ex:t=list(ex.map(trainer,('ffn','lstm')))
res=dict(schema='D2PeakRssMeasurement-v1',synthetic_only=True,note='informational; resident cap in the protocol is 4 GiB',trainers={},verifiers={})
for fam,out,m in t:
    res['trainers'][fam]=dict(rc=m['rc'],peak_rss_mib=round(m['maxrss_kb']/1024,1))
    rp=SCR/f'rss_{fam}_verify.txt'
    if rp.exists():rp.unlink()
    v=measure([BIN/'daily_hybrid_reload_verifier',out,CSV,PHYS,rp]);res['verifiers'][fam]=dict(rc=v['rc'],peak_rss_mib=round(v['maxrss_kb']/1024,1),result=v['last'])
res['max_peak_mib']=max([x['peak_rss_mib'] for x in res['trainers'].values()]+[x['peak_rss_mib'] for x in res['verifiers'].values()]);res['fraction_of_4GiB_cap']=round(res['max_peak_mib']/4096,3)
EVID.write_text(json.dumps(res,indent=1)+'\n');print(json.dumps(res,indent=1))
