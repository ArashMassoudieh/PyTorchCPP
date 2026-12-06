#!/usr/bin/env bash
set -euo pipefail
libtorch="${LIBTORCH_PATH:-/mnt/3rd900/Projects/libtorch}";output="${1:?Pass NEW binary path}"
[[ ! -e "$output" ]] || { echo 'Refusing existing binary' >&2; exit 2; }
"${CXX:-g++}" -O2 -std=c++17 -fPIC -fopenmp -D_GLIBCXX_USE_CXX11_ABI=1 -I"$libtorch/include" -I"$libtorch/include/torch/csrc/api/include" \
 "$(dirname "${BASH_SOURCE[0]}")/daily_simulation_trainer.cpp" -L"$libtorch/lib" -Wl,-rpath,"$libtorch/lib" -ltorch -ltorch_cpu -lc10 -lpthread -o "$output"
