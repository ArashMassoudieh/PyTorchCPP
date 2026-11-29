#!/usr/bin/env bash
# Builds test_hydrofusion_controlled_residual_learning -- Task 2's controlled
# synthetic residual-learning test against the real HydroFusionForecastWrapper.
# Dependency list reused from build_hydrofusion_batch_bundle_reload_check.sh in
# this same directory (same transitive hydrofusion_*/dataset/models universe);
# a few files pulled in there (inference_runner.cpp/artifact_loader.cpp/
# experiment_exporter.cpp/experiment_loader.cpp/shared_scale_inference.cpp)
# aren't needed by this test but are kept linked-but-unused rather than risk
# guessing the trim wrong.
#
# Usage: Hydro/experiments/gistohq_sligo/build_test_hydrofusion_controlled_residual_learning.sh [output_path]
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
libtorch="${LIBTORCH_PATH:-/mnt/3rd900/Projects/libtorch}"
output="${1:-/tmp/test_hydrofusion_controlled_residual_learning}"

python3 "$repo_root/Hydro/generate_reduced_reservoir_supervised_wrappers.py"
for f in "$repo_root/Hydro/generated/ffn_wrapper_reduced_reservoir.cpp" \
         "$repo_root/Hydro/generated/lstmnetworkwrapper_reduced_reservoir.cpp"; do
  if [ ! -f "$f" ]; then
    echo "Generator ran but did not produce $f" >&2
    exit 2
  fi
done

"${CXX:-g++}" -pipe -fopenmp -D_GLIBCXX_USE_CXX11_ABI=1 -O2 -std=gnu++1z -D_REENTRANT -fPIC \
  -DTORCH_SUPPORT -D_arma -DARMA_USE_OPENMP \
  -I"$repo_root" -I"$libtorch/include/torch/csrc/api/include" -I"$libtorch/include" \
  -I"$repo_root/Utilities" -I"$repo_root/Hydro" -I"$repo_root/Hydro/dataset" \
  -I"$repo_root/Hydro/models" -I"$repo_root/Hydro/physics" \
  -I/usr/include/x86_64-linux-gnu/qt5 -I/usr/include/x86_64-linux-gnu/qt5/QtCore \
  "$repo_root/Hydro/experiments/gistohq_sligo/test_hydrofusion_controlled_residual_learning.cpp" \
  "$repo_root/Hydro/models/hydrofusion_forecast_wrapper.cpp" \
  "$repo_root/Hydro/evaluation/inference_runner.cpp" \
  "$repo_root/Hydro/evaluation/shared_scale_inference.cpp" \
  "$repo_root/Hydro/evaluation/experiment_loader.cpp" \
  "$repo_root/Hydro/evaluation/experiment_exporter.cpp" \
  "$repo_root/Hydro/evaluation/artifact_loader.cpp" \
  "$repo_root/Hydro/dataset/ddrr_loader.cpp" \
  "$repo_root/Hydro/dataset/gistohq_hourly_harmonizer.cpp" \
  "$repo_root/Hydro/dataset/gistohq_package_adapter.cpp" \
  "$repo_root/Hydro/dataset/gistohq_model_rows.cpp" \
  "$repo_root/Hydro/dataset/gistohq_temporal_csv.cpp" \
  "$repo_root/Hydro/dataset/hydro_checksum.cpp" \
  "$repo_root/Hydro/dataset/hydro_dataset_contract.cpp" \
  "$repo_root/Hydro/dataset/lag_builder.cpp" \
  "$repo_root/Hydro/dataset/sequence_builder.cpp" \
  "$repo_root/Hydro/models/lstm_wrapper.cpp" \
  "$repo_root/Hydro/models/lstm_pinn_wrapper.cpp" \
  "$repo_root/Hydro/models/pinn_wrapper.cpp" \
  "$repo_root/Hydro/models/ffn_pinn_wrapper.cpp" \
  "$repo_root/Hydro/generated/ffn_wrapper_reduced_reservoir.cpp" \
  "$repo_root/Hydro/generated/lstmnetworkwrapper_reduced_reservoir.cpp" \
  "$repo_root/Hydro/physics/physics_config.cpp" \
  "$repo_root/Hydro/physics/rr_physics.cpp" \
  "$repo_root/neuralnetworkwrapper.cpp" "$repo_root/neuralnetworkfactory.cpp" "$repo_root/hyperparameters.cpp" \
  "$repo_root/Utilities/Distribution.cpp" "$repo_root/Utilities/Matrix.cpp" "$repo_root/Utilities/Matrix_arma.cpp" \
  "$repo_root/Utilities/Matrix_arma_sp.cpp" "$repo_root/Utilities/QuickSort.cpp" "$repo_root/Utilities/Utilities.cpp" \
  "$repo_root/Utilities/Vector.cpp" "$repo_root/Utilities/Vector_arma.cpp" \
  -L"$libtorch/lib" -ltorch -ltorch_cpu -lc10 -lgomp -larmadillo -lcrypto -lpthread \
  -L/usr/lib/x86_64-linux-gnu -lQt5Core \
  -Wl,-rpath,"$libtorch/lib" \
  -o "$output"

echo "Built: $output"
