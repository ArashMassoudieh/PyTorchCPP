#!/usr/bin/env python3
"""TEST-ONLY harness for the D1 correction-round regressions. Runs daily_hybrid_fitlength.py unchanged (via runpy) after patching ONLY the frozen helper module it imports:
  --h-stub-de          replace the 3 long DE calibrations by an instant stand-in that still calls the (counting) objective exactly 54+160*54 times on tiny arrays
  --h-slow-ridge S     sleep S seconds inside ridge_predict (makes the replay/scoring stages slow)
  --h-slow-boot S      sleep S seconds inside the bootstrap (makes the scoring stage slow)
  --h-fail-boot        raise inside the bootstrap (failure during scoring)
Everything after '--' is the command line of daily_hybrid_fitlength.py. Never used for a real run."""
import runpy,sys,time
from pathlib import Path
import numpy as np
argv=sys.argv[1:];k=argv.index('--');opts,script_args=argv[:k],argv[k+1:]
SCRIPT=Path(__file__).resolve().parent/'daily_hybrid_fitlength.py'
sys.path.insert(0,'/home/arash/Dropbox/HydroPINN paper/analysis_20261206');sys.path.insert(0,str(SCRIPT.parent))
import daily_hybrid as H
def opt(name):return opts[opts.index(name)+1] if name in opts else None
if '--h-stub-de' in opts:
    def stub_de(args):
        seed=args[0];mid=[(lo+hi)/2 for lo,hi in H.BOUNDS.tolist()];r=np.array([0,5,0,0,2,0,0,0,1,0.]);dy=np.arange(1,11);qq=r*.3+.1+np.arange(10)*.01;ff=np.ones(10,bool)
        for _ in range(54+160*54):H.objective(mid,r,dy,qq,ff)
        return seed,mid,0.5
    H.de=stub_de
if opt('--h-slow-ridge'):
    _r=H.ridge_predict;S=float(opt('--h-slow-ridge'))
    def slow_ridge(*a,**k):time.sleep(S);return _r(*a,**k)
    H.ridge_predict=slow_ridge
if opt('--h-slow-boot'):
    S2=float(opt('--h-slow-boot'))
    def slow_boot(*a,**k):time.sleep(S2)
    H.boot=slow_boot
if '--h-fail-boot' in opts:
    def bad_boot(*a,**k):raise RuntimeError('injected failure in scoring')
    H.boot=bad_boot
sys.argv=[str(SCRIPT)]+script_args
runpy.run_path(str(SCRIPT),run_name='__main__')
