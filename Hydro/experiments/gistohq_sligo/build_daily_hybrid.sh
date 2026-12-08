#!/usr/bin/env bash
# Builds the D2 trainer, reload verifier and probe into a NEW directory (refuses to overwrite). Usage: build_daily_hybrid.sh NEW_BIN_DIR
set -euo pipefail
libtorch="${LIBTORCH_PATH:-/mnt/3rd900/Projects/libtorch}"; out="${1:?Pass NEW directory}"; here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ ! -e "$out" ]] || { echo 'Refusing existing directory' >&2; exit 2; }; mkdir -p "$out"
for name in daily_hybrid_trainer daily_hybrid_reload_verifier daily_hybrid_probe daily_hybrid_validate_csv daily_hybrid_prep_dump; do
 "${CXX:-g++}" -O2 -std=c++17 -Wall -Wextra -fPIC -fopenmp -D_GLIBCXX_USE_CXX11_ABI=1 -I"$libtorch/include" -I"$libtorch/include/torch/csrc/api/include" \
  "$here/$name.cpp" -L"$libtorch/lib" -Wl,-rpath,"$libtorch/lib" -ltorch -ltorch_cpu -lc10 -lcrypto -lpthread -o "$out/$name" &
done; wait
