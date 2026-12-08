#!/usr/bin/env bash
# Builds development-only checkpoint fixtures; no optimizer or calibration.
set -euo pipefail
out="${1:?new scratch directory}"; test ! -e "$out"; mkdir -p "$out"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)";libtorch="${LIBTORCH_PATH:-/mnt/3rd900/Projects/libtorch}"
"${CXX:-g++}" -O2 -std=c++17 -Wall -Wextra -fPIC -fopenmp -D_GLIBCXX_USE_CXX11_ABI=1 -I"$libtorch/include" -I"$libtorch/include/torch/csrc/api/include" \
 "$here/test_daily_checkpoint.cpp" -L"$libtorch/lib" -Wl,-rpath,"$libtorch/lib" -ltorch -ltorch_cpu -lc10 -lpthread -o "$out/test_daily_checkpoint"
"$out/test_daily_checkpoint" "$out/fixtures"
if [[ $# -gt 1 ]]; then python3 "$here/test_daily_checkpoint_reload.py" "$2" "$out/fixtures"; fi
