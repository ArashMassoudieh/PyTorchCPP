# ============================================================
# HydroPINN.pro
# Separate Qt GUI project for hydrology / physics-informed ML.
# This keeps the existing GUI app/project files untouched.
# ============================================================

QT += core gui widgets charts

CONFIG += c++17 console
CONFIG -= app_bundle
TEMPLATE = app
TARGET = HydroPINN

# =========================
# Host profile
# =========================
# Pick ONE profile, or pass one from qmake:
#   qmake HydroPINN.pro CONFIG+=PowerEdge
# =========================
isEmpty(HOST_PROFILE) {
    CONFIG += Jason
    DEFINES += Jason
}

contains(CONFIG, Jason) { DEFINES += Jason }
contains(CONFIG, Behzad) { DEFINES += Behzad }
contains(CONFIG, PowerEdge) { DEFINES += PowerEdge }
contains(CONFIG, Arash) { DEFINES += Arash }
contains(CONFIG, SligoCreek) { DEFINES += SligoCreek }

DEFINES += DEBUG_ TORCH_SUPPORT _arma ARMA_USE_OPENMP QT_NO_KEYWORDS

# Embed the source revision used by this binary. __DATE__/__TIME__ are captured
# by Hydro/build_identity.h during compilation.
GIT_COMMIT = $$system(git -C $$system_quote($$PWD) rev-parse --short HEAD 2>/dev/null)
isEmpty(GIT_COMMIT) { GIT_COMMIT = unknown }
DEFINES += HYDRO_GIT_COMMIT=\"$$GIT_COMMIT\"
message("HydroPINN build commit=$$GIT_COMMIT")

isEmpty(LIBTORCH_PATH) {
    contains(DEFINES, Jason) { LIBTORCH_PATH = /usr/local/libtorch }
    contains(DEFINES, Arash) { LIBTORCH_PATH = /usr/local/libtorch }
    contains(DEFINES, PowerEdge) { LIBTORCH_PATH = /mnt/3rd900/Projects/libtorch }
    contains(DEFINES, Behzad) { LIBTORCH_PATH = /mnt/3rd900/Projects/libtorch }
}

!exists($$LIBTORCH_PATH/include/torch/csrc/api/include/torch/torch.h) {
    exists(/mnt/3rd900/Projects/libtorch/include/torch/csrc/api/include/torch/torch.h) {
        LIBTORCH_PATH = /mnt/3rd900/Projects/libtorch
    } else: exists(/usr/local/libtorch/include/torch/csrc/api/include/torch/torch.h) {
        LIBTORCH_PATH = /usr/local/libtorch
    } else: exists(/opt/libtorch/include/torch/csrc/api/include/torch/torch.h) {
        LIBTORCH_PATH = /opt/libtorch
    }
}

!exists($$LIBTORCH_PATH/include/torch/csrc/api/include/torch/torch.h) {
    error("LibTorch not found. Run qmake with LIBTORCH_PATH=/path/to/libtorch or install it in /mnt/3rd900/Projects/libtorch, /usr/local/libtorch, or /opt/libtorch.")
}

message("Using LIBTORCH_PATH=$$LIBTORCH_PATH")

INCLUDEPATH += \
    $$LIBTORCH_PATH/include/torch/csrc/api/include \
    $$LIBTORCH_PATH/include \
    . Utilities Hydro Hydro/dataset Hydro/models Hydro/physics

LIBS += -L$$LIBTORCH_PATH/lib -ltorch -ltorch_cpu -lc10
LIBS += -lgomp -lpthread -larmadillo -lcrypto
QMAKE_CXXFLAGS += -fopenmp
QMAKE_LFLAGS += -fopenmp

isEmpty(TORCH_CXX11_ABI) { TORCH_CXX11_ABI = 1 }
QMAKE_CXXFLAGS += -D_GLIBCXX_USE_CXX11_ABI=$$TORCH_CXX11_ABI
message("Using TORCH_CXX11_ABI=$$TORCH_CXX11_ABI")

unix:!macx { QMAKE_LFLAGS += -Wl,-rpath,$$LIBTORCH_PATH/lib }
CONFIG(release, debug|release) { QMAKE_CXXFLAGS += -O3 } else { QMAKE_CXXFLAGS += -O0 -g }

GISTOHQ_PINN_WINDOW = $$PWD/Hydro/generated/hydropinnwindow_gistohq_pinn.cpp
GISTOHQ_PINN_GENERATOR = $$PWD/Hydro/generate_gistohq_pinn_window.py
system(python3 $$system_quote($$GISTOHQ_PINN_GENERATOR))
!exists($$GISTOHQ_PINN_WINDOW) {
    error("Failed to generate GIStoOHQ PINN-enabled HydroPINN window source.")
}

REDUCED_RESERVOIR_GENERATOR = $$PWD/Hydro/generate_reduced_reservoir_supervised_wrappers.py
GENERATED_FFN_WRAPPER = $$PWD/Hydro/generated/ffn_wrapper_reduced_reservoir.cpp
GENERATED_LSTM_NETWORK_WRAPPER = $$PWD/Hydro/generated/lstmnetworkwrapper_reduced_reservoir.cpp
system(python3 $$system_quote($$REDUCED_RESERVOIR_GENERATOR))
!exists($$GENERATED_FFN_WRAPPER) { error("Failed to generate reduced-reservoir FFN wrapper.") }
!exists($$GENERATED_LSTM_NETWORK_WRAPPER) { error("Failed to generate reduced-reservoir LSTM wrapper.") }

SOURCES += \
    Hydro/main_hydropinn.cpp \
    $$GISTOHQ_PINN_WINDOW \
    Hydro/input_output_plot.cpp \
    Hydro/sweep_manager.cpp \
    Hydro/quick_sweep.cpp \
    Hydro/full_tuning_pipeline.cpp \
    Hydro/goal_batch_actions.cpp \
    Hydro/forecast_dialog.cpp \
    Hydro/method_results_dialog.cpp \
    Hydro/models/daily_methods_facade.cpp \
    Hydro/prediction_mode_actions.cpp \
    Hydro/prediction_mode_dialog.cpp \
    Hydro/ui_cleanup.cpp \
    Hydro/batch_results_summary.cpp \
    Hydro/batch_results_auto_view.cpp \
    Hydro/build_identity_ui.cpp \
    neuralnetworkwrapper.cpp \
    neuralnetworkfactory.cpp \
    hyperparameters.cpp \
    Utilities/Distribution.cpp \
    Utilities/Matrix.cpp \
    Utilities/Matrix_arma.cpp \
    Utilities/Matrix_arma_sp.cpp \
    Utilities/QuickSort.cpp \
    Utilities/Utilities.cpp \
    Utilities/Vector.cpp \
    Utilities/Vector_arma.cpp \
    Hydro/dataset/ddrr_loader.cpp \
    Hydro/dataset/gistohq_hourly_harmonizer.cpp \
    Hydro/dataset/gistohq_package_adapter.cpp \
    Hydro/dataset/gistohq_model_rows.cpp \
    Hydro/dataset/gistohq_temporal_csv.cpp \
    Hydro/dataset/hydro_checksum.cpp \
    Hydro/dataset/hydro_dataset_contract.cpp \
    Hydro/dataset/lag_builder.cpp \
    Hydro/dataset/sequence_builder.cpp \
    Hydro/evaluation/experiment_exporter.cpp \
    Hydro/evaluation/experiment_loader.cpp \
    Hydro/evaluation/artifact_loader.cpp \
    Hydro/evaluation/inference_runner.cpp \
    Hydro/evaluation/shared_scale_inference.cpp \
    Hydro/models/pinn_wrapper.cpp \
    Hydro/physics/physics_config.cpp \
    Hydro/physics/rr_physics.cpp \
    $$GENERATED_FFN_WRAPPER \
    Hydro/models/ffn_pinn_wrapper.cpp \
    Hydro/models/lstm_wrapper.cpp \
    Hydro/models/lstm_pinn_wrapper.cpp \
    $$GENERATED_LSTM_NETWORK_WRAPPER

HEADERS += \
    Hydro/forecast_dialog.h \
    Hydro/models/hourly_package_check.h \
    Hydro/method_results_dialog.h \
    Hydro/models/method_ranking.h \
    Hydro/models/method_comparison_cohort.h \
    Hydro/models/daily_csv_check.h \
    Hydro/prediction_mode_dialog.h \
    Hydro/models/prediction_mode.h \
    Hydro/models/daily_kernel_model.h \
    Hydro/models/daily_five_methods.h \
    Hydro/models/daily_methods_facade.h \
    Hydro/models/daily_simulation_run.h \
    neuralnetworkwrapper.h neuralnetworkfactory.h commontypes.h Normalization.h TestHyperParameters.h \
    ga.h ga.hpp hyperparameters.h individual.h \
    Utilities/TimeSeries.h Utilities/TimeSeries.hpp Utilities/TimeSeriesSet.h Utilities/TimeSeriesSet.hpp \
    Utilities/Distribution.h Utilities/Matrix.h Utilities/Matrix_arma.h Utilities/Matrix_arma_sp.h \
    Utilities/QuickSort.h Utilities/Utilities.h Utilities/Vector.h Utilities/Vector_arma.h \
    Hydro/hydropinnwindow.h Hydro/batch_results_summary.h Hydro/build_identity.h \
    Hydro/dataset/ddrr_loader.h Hydro/dataset/gistohq_hourly_harmonizer.h \
    Hydro/dataset/gistohq_package_adapter.h Hydro/dataset/gistohq_model_rows.h \
    Hydro/dataset/gistohq_tensor_builder.h Hydro/dataset/gistohq_temporal_csv.h \
    Hydro/dataset/hydro_checksum.h Hydro/dataset/hydro_dataset_contract.h \
    Hydro/dataset/hydro_package_directory.h Hydro/dataset/hydro_units.h Hydro/dataset/forecast_alignment.h \
    Hydro/dataset/hydro_tensor_builder.h Hydro/dataset/csv_tensor_builder.h Hydro/dataset/reservoir_physics_tensor_builder.h \
    Hydro/dataset/lag_builder.h Hydro/dataset/lagged_tensor_builder.h \
    Hydro/dataset/sequence_builder.h Hydro/dataset/chronological_split.h Hydro/dataset/tensor_scaler.h \
    Hydro/evaluation/hydro_metrics.h Hydro/evaluation/experiment_exporter.h Hydro/evaluation/experiment_loader.h \
    Hydro/evaluation/artifact_loader.h Hydro/evaluation/inference_runner.h Hydro/evaluation/model_checkpoint.h \
    Hydro/evaluation/shared_scale_inference.h \
    Hydro/physics/physics_config.h Hydro/physics/rr_physics.h \
    Hydro/models/hydro_run_types.h Hydro/models/hydro_lstm_module.h \
    Hydro/models/physics_batch.h Hydro/models/reservoir_routing_tensor.h \
    Hydro/models/ffn_wrapper.h Hydro/models/ffn_pinn_wrapper.h Hydro/models/ffn_reservoir_pinn_wrapper.h Hydro/models/ffn_two_reservoir_pinn_wrapper.h Hydro/models/pinn_wrapper.h \
    Hydro/models/lstm_wrapper.h Hydro/models/lstm_pinn_wrapper.h Hydro/models/lstmnetworkwrapper.h

qnx: target.path = /tmp/$${TARGET}/bin
else: unix:!android: target.path = /opt/$${TARGET}/bin
!isEmpty(target.path): INSTALLS += target
