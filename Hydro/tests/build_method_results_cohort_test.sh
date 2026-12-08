#!/usr/bin/env bash
set -euo pipefail
out="${1:?new binary path}"; test ! -e "$out"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Qt compilation only; no libtorch or model fitting.
read -r -a qtflags <<< "$(pkg-config --cflags --libs Qt5Widgets)"
"${CXX:-g++}" -std=c++17 -fPIC -Wall -Wextra "$here/method_results_cohort_test.cpp" "$here/../method_results_dialog.cpp" "${qtflags[@]}" -o "$out"
QT_QPA_PLATFORM=offscreen "$out"
