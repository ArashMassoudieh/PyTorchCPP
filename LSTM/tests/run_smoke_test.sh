#!/usr/bin/env bash
set -euo pipefail
build_dir="${1:?usage: run_smoke_test.sh COMPLETED_LSTM_BUILD_DIR}"
build_dir="$(cd "$build_dir" && pwd)"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
libtorch="${LIBTORCH_PATH:?set LIBTORCH_PATH}"
"${CXX:-g++}" -O1 -std=c++17 -fPIC -DQT_NO_KEYWORDS -D_GLIBCXX_USE_CXX11_ABI="${TORCH_CXX11_ABI:-1}" \
  -I"$libtorch/include" -I"$libtorch/include/torch/csrc/api/include" \
  $(pkg-config --cflags Qt5Core) "$here/preprocessing_training_smoke.cpp" \
  "$build_dir/ModelTrainer.o" "$build_dir/LSTMModel.o" "$build_dir/DataPreprocessor.o" \
  "$build_dir/EarlyStopping.o" "$build_dir/TimeSeriesDataset.o" "$build_dir/moc_ModelTrainer.o" \
  -L"$libtorch/lib" -Wl,-rpath,"$libtorch/lib" -ltorch -ltorch_cpu -lc10 -lpthread \
  $(pkg-config --libs Qt5Core) -o "$build_dir/preprocessing_training_smoke"
"$build_dir/preprocessing_training_smoke"
