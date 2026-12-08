#!/usr/bin/env bash
# Builds and runs the daily non-finite-input regression test. Usage: build_daily_nonfinite_input_test.sh SCRATCH_DIR
set -euo pipefail
out="${1:?scratch dir}";here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)";L="${LIBTORCH_PATH:-/mnt/3rd900/Projects/libtorch}";mkdir -p "$out"
"${CXX:-g++}" -O2 -std=c++17 -w -fPIC -fopenmp -D_GLIBCXX_USE_CXX11_ABI=1 -I"$L/include" -I"$L/include/torch/csrc/api/include" "$here/test_daily_nonfinite_input.cpp" -L"$L/lib" -Wl,-rpath,"$L/lib" -ltorch -ltorch_cpu -lc10 -lpthread -o "$out/test_daily_nonfinite_input"
"$out/test_daily_nonfinite_input"
