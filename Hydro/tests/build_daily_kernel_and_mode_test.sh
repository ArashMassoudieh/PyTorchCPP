#!/usr/bin/env bash
# Rebuilds the Python reference dumps and runs the C++ cross-check. Usage: build_daily_kernel_and_mode_test.sh DAILY.csv SCRATCH_DIR
set -euo pipefail
daily="${1:?daily.csv}";out="${2:?scratch dir}";here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)";mkdir -p "$out"
python3 - "$daily" "$out" "$here/../experiments/gistohq_sligo" <<'PY'
import sys,pandas as pd;sys.path.insert(0,sys.argv[3]);from daily_simulation_reference import reference
d=pd.read_csv(sys.argv[1],index_col=0,parse_dates=True)
for confirm,name in ((False,'ref_dev.csv'),(True,'ref_confirm.csv')):
    p,fit,sc=reference(d,confirm,True,True);pd.DataFrame({'pred':p,'fit':fit.astype(int),'score':sc.astype(int)}).to_csv(f'{sys.argv[2]}/{name}',index=False,float_format='%.12g')
PY
g++ -O2 -std=c++17 -Wall -Wextra "$here/test_daily_kernel_and_mode.cpp" -o "$out/test_daily_kernel_and_mode"
"$out/test_daily_kernel_and_mode" "$daily" "$out/ref_dev.csv" "$out/ref_confirm.csv"
