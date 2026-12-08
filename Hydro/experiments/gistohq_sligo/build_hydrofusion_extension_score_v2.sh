#!/usr/bin/env bash
# Builds the E1 step-2 scoring tool (new binary path required; refuses to overwrite). Same toolchain as build_forecast_native_verifier_1thread.sh.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
libtorch="${LIBTORCH_PATH:-/mnt/3rd900/Projects/libtorch}"
output="${1:?Pass NEW binary path}"
[[ ! -e "$output" ]] || { echo 'Refusing existing binary' >&2; exit 2; }
"${CXX:-g++}" -O2 -std=c++17 -fPIC -fopenmp -D_GLIBCXX_USE_CXX11_ABI=1 \
 -I"$repo" -I"$libtorch/include" -I"$libtorch/include/torch/csrc/api/include" \
 -I/usr/include/x86_64-linux-gnu/qt5 -I/usr/include/x86_64-linux-gnu/qt5/QtCore \
 "$repo/Hydro/experiments/gistohq_sligo/hydrofusion_extension_score_v2.cpp" \
 "$repo/Hydro/evaluation/artifact_loader.cpp" "$repo/Hydro/evaluation/experiment_loader.cpp" \
 "$repo/Hydro/dataset/hydro_checksum.cpp" \
 -L"$libtorch/lib" -Wl,-rpath,"$libtorch/lib" -ltorch -ltorch_cpu -lc10 -lcrypto -lpthread -lQt5Core -o "$output"
