#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
output="${1:?Pass NEW binary path}"
[[ ! -e "$output" ]] || { echo 'Refusing existing binary' >&2; exit 2; }
g++ -O2 -std=c++17 -fPIC -I"$repo" -I/usr/include/x86_64-linux-gnu/qt5 -I/usr/include/x86_64-linux-gnu/qt5/QtCore \
 "$repo/Hydro/experiments/gistohq_sligo/test_hydrofusion_soil_feature.cpp" "$repo/Hydro/dataset/hydro_checksum.cpp" -lQt5Core -lcrypto -o "$output"
