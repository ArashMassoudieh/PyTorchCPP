#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
libtorch="${LIBTORCH_PATH:-/mnt/3rd900/Projects/libtorch}"
output="${1:?Pass NEW output binary path}"
if [[ -e "$output" ]]; then echo 'Refusing existing binary' >&2; exit 2; fi
# Reload has no train-wrapper/legacy-model linkage. Keep the real artifact loader
# and config/checksum implementation, without recompiling unused trainers.
"${CXX:-g++}" -O2 -std=c++17 -fPIC -fopenmp -D_GLIBCXX_USE_CXX11_ABI=1 \
 -I"$repo" -I"$libtorch/include" -I"$libtorch/include/torch/csrc/api/include" \
 "$repo/Hydro/experiments/gistohq_sligo/test_hf_q2_synthetic_managed_bundle_reload.cpp" \
 "$repo/Hydro/evaluation/artifact_loader.cpp" "$repo/Hydro/evaluation/experiment_loader.cpp" \
 "$repo/Hydro/dataset/hydro_checksum.cpp" \
 -L"$libtorch/lib" -Wl,-rpath,"$libtorch/lib" -ltorch -ltorch_cpu -lc10 -lcrypto -lpthread -o "$output"
