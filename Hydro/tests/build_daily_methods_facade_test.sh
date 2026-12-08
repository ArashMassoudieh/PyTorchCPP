#!/usr/bin/env bash
# Builds and runs the facade test. Usage: build_daily_methods_facade_test.sh SCRATCH_DIR [DAILY.csv]
set -euo pipefail
out="${1:?scratch dir}";shift||true;here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)";libtorch="${LIBTORCH_PATH:-/mnt/3rd900/Projects/libtorch}";mkdir -p "$out"
"${CXX:-g++}" -O2 -std=c++17 -w -fPIC -fopenmp -D_GLIBCXX_USE_CXX11_ABI=1 -I"$libtorch/include" -I"$libtorch/include/torch/csrc/api/include" \
  "$here/test_daily_methods_facade.cpp" "$here/../models/daily_methods_facade.cpp" -L"$libtorch/lib" -Wl,-rpath,"$libtorch/lib" -ltorch -ltorch_cpu -lc10 -lpthread -o "$out/test_daily_methods_facade"
"$out/test_daily_methods_facade" "$@"
