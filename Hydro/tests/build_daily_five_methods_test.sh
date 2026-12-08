#!/usr/bin/env bash
# Builds and runs the daily five-method test. Usage: build_daily_five_methods_test.sh SCRATCH_DIR [DAILY.csv FROZEN_FFN_S42_DEV_PREDICTIONS.csv]
set -euo pipefail
out="${1:?scratch dir}";shift||true;here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)";libtorch="${LIBTORCH_PATH:-/mnt/3rd900/Projects/libtorch}";mkdir -p "$out"
"${CXX:-g++}" -O2 -std=c++17 -Wall -Wextra -fPIC -fopenmp -D_GLIBCXX_USE_CXX11_ABI=1 -I"$libtorch/include" -I"$libtorch/include/torch/csrc/api/include" \
  "$here/test_daily_five_methods.cpp" -L"$libtorch/lib" -Wl,-rpath,"$libtorch/lib" -ltorch -ltorch_cpu -lc10 -lpthread -o "$out/test_daily_five_methods"
"$out/test_daily_five_methods" "$@"
