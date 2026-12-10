# Legacy training example: reuse the complete supported Qt/LibTorch build setup.
# Building this executable does not run its training workload.
include(NeuroForge.pro)
TARGET = torch_qt_test
SOURCES -= main.cpp
SOURCES += main_TimeSeries_Training.cpp
