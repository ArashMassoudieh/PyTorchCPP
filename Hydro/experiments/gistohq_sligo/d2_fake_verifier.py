#!/usr/bin/env python3
"""TEST-ONLY stand-in for daily_hybrid_reload_verifier."""
import sys
from pathlib import Path
d=Path(sys.argv[1])
import time
if (d/'VSLEEP').exists():time.sleep(float((d/'VSLEEP').read_text()))
if (d/'VRSS').exists():
    chunks=[]
    for _ in range(int((d/'VRSS').read_text())//50):
        c=bytearray(50*1024*1024)
        for i in range(0,len(c),4096):c[i]=1
        chunks.append(c);time.sleep(0.03)
    time.sleep(0.4)
if (d/'BAD').exists():print('FAIL simulated verifier failure');sys.exit(1)
Path(sys.argv[4]).write_text('PASS\n');print('PASS fake');
