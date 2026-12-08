#!/usr/bin/env bash
# Builds the daily five-method command-line driver into a NEW path (refuses to overwrite). Usage: build_daily_methods_cli.sh NEW_BINARY
set -euo pipefail
out="${1:?new binary path}";[[ ! -e "$out" ]]||{ echo 'Refusing existing binary' >&2;exit 2; }
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)";libtorch="${LIBTORCH_PATH:-/mnt/3rd900/Projects/libtorch}"
"${CXX:-g++}" -O2 -std=c++17 -fPIC -fopenmp -D_GLIBCXX_USE_CXX11_ABI=1 -I"$libtorch/include" -I"$libtorch/include/torch/csrc/api/include" \
  "$here/../daily_methods_cli.cpp" -L"$libtorch/lib" -Wl,-rpath,"$libtorch/lib" -ltorch -ltorch_cpu -lc10 -lpthread -o "$out"
