#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
output="${1:?Pass new output path}"
[[ ! -e "$output" ]] || exit 2
libtorch="${LIBTORCH_PATH:-/mnt/3rd900/Projects/libtorch}"
g++ -O2 -std=c++17 -fopenmp -D_GLIBCXX_USE_CXX11_ABI=1 -I"$repo" -I"$libtorch/include" -I"$libtorch/include/torch/csrc/api/include" "$repo/Hydro/experiments/gistohq_sligo/test_forecast_hidden_dropout.cpp" -L"$libtorch/lib" -Wl,-rpath,"$libtorch/lib" -ltorch -ltorch_cpu -lc10 -o "$output"
