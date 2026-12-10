QT += core gui widgets charts
CONFIG += c++17 console
CONFIG -= app_bundle
TEMPLATE = app
TARGET = LSTMTimeSeriesPredictor
DEFINES += QT_NO_KEYWORDS
isEmpty(LIBTORCH_PATH) { LIBTORCH_PATH = $$(LIBTORCH_PATH) }
isEmpty(LIBTORCH_PATH) { LIBTORCH_PATH = /usr/local/libtorch }
!exists($$LIBTORCH_PATH/include/torch/csrc/api/include/torch/torch.h) {
    error("Set LIBTORCH_PATH to a compatible LibTorch distribution.")
}
INCLUDEPATH += $$LIBTORCH_PATH/include $$LIBTORCH_PATH/include/torch/csrc/api/include
LIBS += -L$$LIBTORCH_PATH/lib -ltorch -ltorch_cpu -lc10 -lpthread
unix:!macx { QMAKE_LFLAGS += -Wl,-rpath,$$LIBTORCH_PATH/lib }
isEmpty(TORCH_CXX11_ABI) { TORCH_CXX11_ABI = 1 }
QMAKE_CXXFLAGS += -D_GLIBCXX_USE_CXX11_ABI=$$TORCH_CXX11_ABI
SOURCES += main.cpp MainWindow.cpp ModelTrainer.cpp LSTMModel.cpp DataPreprocessor.cpp EarlyStopping.cpp ResultsPlotter.cpp TimeSeriesDataset.cpp
HEADERS += MainWindow.h ModelTrainer.h LSTMModel.h DataPreprocessor.h EarlyStopping.h ResultsPlotter.h TimeSeriesDataset.h
