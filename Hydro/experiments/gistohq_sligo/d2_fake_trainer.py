#!/usr/bin/env python3
"""TEST-ONLY stand-in for daily_hybrid_trainer (never used for a real run). Behaviour per job from the JSON file named by $FAKE_BEHAVIOR; a behaviour is tokens joined by '+':
 ok | fail | sleep:S (training delay) | oom (allocate 900 MB untouched) | rss:MB (grow resident memory) | big:N (extra artifact bytes) | badverify | vsleep:S (verifier delay) | vrss:MB (verifier grows resident memory).
Logs each invocation to $FAKE_LOG."""
import json,os,sys,time
from pathlib import Path
fam,seed,stage,daily,phys,out=sys.argv[1:7];tag=f'{fam}_s{seed}'
beh=json.loads(Path(os.environ['FAKE_BEHAVIOR']).read_text()) if os.environ.get('FAKE_BEHAVIOR') else {};toks=beh.get(tag,'ok').split('+')
with open(os.environ['FAKE_LOG'],'a') as f:f.write(f'{tag} OMP={os.environ.get("OMP_NUM_THREADS")}\n')
def grow(mb):
    chunks=[]
    for _ in range(mb//50):
        c=bytearray(50*1024*1024)
        for i in range(0,len(c),4096):c[i]=1
        chunks.append(c);time.sleep(0.03)
    time.sleep(0.4);return chunks
for t in toks:
    if t=='fail':print('simulated trainer failure');sys.exit(3)
    if t.startswith('sleep:'):time.sleep(float(t.split(':')[1]))
    if t=='oom':x=bytearray(900*1024*1024);x[-1]=1
    if t.startswith('rss:'):keep=grow(int(t.split(':')[1]))
d=Path(out);d.mkdir();dates=[f'2015-01-{i:02d}' for i in range(1,21)];off={'ffn':0.01,'lstm':-0.01}[fam]*(int(seed)-41)
(d/'predictions.csv').write_text('date,observed,predicted\n'+''.join(f'{t},{0.1+0.01*i},{0.1+0.01*i+off}\n' for i,t in enumerate(dates)))
(d/'manifest.csv').write_text('file,size_bytes,sha256\n');(d/'weights.pt').write_bytes(b'x'*100)
for t in toks:
    if t.startswith('big:'):(d/'big.bin').write_bytes(b'0'*int(t.split(':')[1]))
    if t=='badverify':(d/'BAD').write_text('x')
    if t.startswith('vsleep:'):(d/'VSLEEP').write_text(t.split(':')[1])
    if t.startswith('vrss:'):(d/'VRSS').write_text(t.split(':')[1])
