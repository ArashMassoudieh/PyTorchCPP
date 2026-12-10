/**
 * @file DataPreprocessor.cpp
 * @brief Implementation of data preprocessing functionality
 */

#include "DataPreprocessor.h"
#include <QFile>
#include <QTextStream>
#include <QStringList>
#include <QDebug>
#include <algorithm>
#include <random>

namespace lstm_predictor {

DataPreprocessor::DataPreprocessor(int seqLength, double testSize)
    : seqLength_(seqLength), testSize_(testSize) {
    TORCH_CHECK(seqLength > 0, "Sequence length must be positive");
    TORCH_CHECK(testSize > 0.0 && testSize < 1.0, "Test size must be between 0 and 1");
}

ProcessedData DataPreprocessor::loadAndPreprocess(const QString& filePath, bool randomSplit) {
    qDebug() << "Loading data from:" << filePath;
    
    // Read CSV file
    torch::Tensor data = readCSV(filePath);
    qDebug() << "Data shape:" << QString::fromStdString(c10::str(data.sizes()));
    
    // Build chronological raw windows before fitting any preprocessing statistics.
    auto [XSeq, ySeq] = createSequences(data);
    qDebug() << "Sequence shapes - X:" << QString::fromStdString(c10::str(XSeq.sizes())) << "y:" << QString::fromStdString(c10::str(ySeq.sizes()));
    
    // Split into train and test
    int64_t numSamples = XSeq.size(0);
    int64_t numTest = static_cast<int64_t>(numSamples * testSize_);
    int64_t numTrain = numSamples - numTest;
    TORCH_CHECK(numTrain > 0 && numTest > 0, "Both training and testing need samples");
    
    torch::Tensor XTrain, XTest, yTrain, yTest;
    std::vector<int> trainTestMask(numSamples);
    
    if (randomSplit) {
        qDebug() << "Using RANDOM split";
        
        // Create indices and shuffle them
        std::vector<int64_t> indices(numSamples);
        std::iota(indices.begin(), indices.end(), 0);
        
        std::random_device rd;
        std::mt19937 gen(42);  // Fixed seed for reproducibility
        std::shuffle(indices.begin(), indices.end(), gen);
        
        // Split indices
        std::vector<int64_t> trainIndices(indices.begin(), indices.begin() + numTrain);
        std::vector<int64_t> testIndices(indices.begin() + numTrain, indices.end());
        
        // Create tensors from indices
        auto trainIdxTensor = torch::tensor(trainIndices);
        auto testIdxTensor = torch::tensor(testIndices);
        
        // Index into data
        XTrain = XSeq.index_select(0, trainIdxTensor);
        yTrain = ySeq.index_select(0, trainIdxTensor);
        XTest = XSeq.index_select(0, testIdxTensor);
        yTest = ySeq.index_select(0, testIdxTensor);
        
        // Create mask
        for (int64_t idx : trainIndices) {
            trainTestMask[idx] = 0;  // Training
        }
        for (int64_t idx : testIndices) {
            trainTestMask[idx] = 1;  // Testing
        }
    } else {
        qDebug() << "Using SEQUENTIAL split";
        
        // Sequential split: first numTrain for training, rest for testing
        XTrain = XSeq.narrow(0, 0, numTrain);
        yTrain = ySeq.narrow(0, 0, numTrain);
        XTest = XSeq.narrow(0, numTrain, numTest);
        yTest = ySeq.narrow(0, numTrain, numTest);
        
        // Create mask
        for (int64_t i = 0; i < numTrain; ++i) {
            trainTestMask[i] = 0;  // Training
        }
        for (int64_t i = numTrain; i < numSamples; ++i) {
            trainTestMask[i] = 1;  // Testing
        }
    }
    
    // Fit scalers only on selected training windows/targets, never evaluation values.
    auto meanX = XTrain.mean(std::vector<int64_t>{0, 1});
    auto stdX = XTrain.std(std::vector<int64_t>{0, 1}, false);
    stdX = torch::where(stdX < 1e-8, torch::ones_like(stdX), stdX);
    auto meanY = yTrain.mean();
    auto stdY = yTrain.std(false);
    stdY = torch::where(stdY < 1e-8, torch::ones_like(stdY), stdY);
    XTrain = (XTrain - meanX) / stdX;
    XTest = (XTest - meanX) / stdX;
    XSeq = (XSeq - meanX) / stdX;
    yTrain = (yTrain - meanY) / stdY;
    yTest = (yTest - meanY) / stdY;
    ySeq = (ySeq - meanY) / stdY;
    TORCH_CHECK(torch::isfinite(XSeq).all().item<bool>() && torch::isfinite(ySeq).all().item<bool>(), "Nonfinite normalized data");

    qDebug() << "Training samples:" << numTrain;
    qDebug() << "Testing samples:" << numTest;
    
    // Create ProcessedData structure
    ProcessedData processed;
    processed.XTrain = XTrain;
    processed.yTrain = yTrain;
    processed.XTest = XTest;
    processed.yTest = yTest;
    processed.XAll = XSeq;
    processed.yAll = ySeq;
    processed.trainTestMask = trainTestMask;
    processed.meanX = meanX;
    processed.stdX = stdX;
    processed.meanY = meanY;
    processed.stdY = stdY;
    
    return processed;
}

torch::Tensor DataPreprocessor::readCSV(const QString& filePath) {
    QFile file(filePath);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        throw std::runtime_error("Cannot open file: " + filePath.toStdString());
    }
    
    QTextStream in(&file);
    std::vector<std::vector<double>> dataVec;
    
    // Skip header line
    if (!in.atEnd()) {
        in.readLine();
    }
    
    int lineNumber = 1;
    // Read data lines
    while (!in.atEnd()) {
        QString line = in.readLine();
        ++lineNumber;
        if (line.trimmed().isEmpty()) continue;
        QStringList fields = line.split(',');
        
        std::vector<double> row;
        for (const QString& field : fields) {
            bool ok;
            double value = field.trimmed().toDouble(&ok);
            if (!ok || !std::isfinite(value)) throw std::runtime_error("Invalid numeric CSV field at line " + std::to_string(lineNumber));
            row.push_back(value);
        }
        
        if (row.size()<2 || (!dataVec.empty() && row.size()!=dataVec.front().size()))
            throw std::runtime_error("CSV must have consistent feature and target columns");
        dataVec.push_back(row);
    }
    
    file.close();
    
    // Convert to tensor
    if (dataVec.empty()) throw std::runtime_error("CSV has no numeric rows");
    int64_t numRows = dataVec.size();
    int64_t numCols = dataVec[0].size();
    
    std::vector<double> flatData;
    flatData.reserve(numRows * numCols);
    for (const auto& row : dataVec) {
        flatData.insert(flatData.end(), row.begin(), row.end());
    }
    
    auto options = torch::TensorOptions().dtype(torch::kFloat64);
    auto tensor = torch::from_blob(flatData.data(), {numRows, numCols}, options).to(torch::kFloat32);
    TORCH_CHECK(torch::isfinite(tensor).all().item<bool>(), "CSV values overflow float32");
    return tensor;
}

std::pair<torch::Tensor, torch::Tensor> 
DataPreprocessor::createSequences(const torch::Tensor& data) {
    TORCH_CHECK(data.size(0) > seqLength_, "CSV is shorter than the sequence window");
    int64_t numSamples = data.size(0) - seqLength_;
    int64_t numFeatures = data.size(1) - 1;  // Exclude target column
    
    // Pre-allocate tensors
    auto X = torch::zeros({numSamples, seqLength_, numFeatures});
    auto y = torch::zeros({numSamples});
    
    for (int64_t i = 0; i < numSamples; ++i) {
        // Input: sequence of features (all columns except last)
        X[i] = data.index({torch::indexing::Slice(i, i + seqLength_),
                           torch::indexing::Slice(torch::indexing::None, -1)});
        
        // Target: last column at position i + seqLength
        y[i] = data[i + seqLength_][-1];
    }
    
    return {X, y};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> 
DataPreprocessor::normalize(const torch::Tensor& data) {
    // Compute mean and std along dimension 0 (across samples)
    auto mean = data.mean(0, true);
    auto std = data.std(0, true);
    
    // Prevent division by zero
    std = torch::where(std < 1e-8, torch::ones_like(std), std);
    
    // Normalize: (x - mean) / std
    auto normalized = (data - mean) / std;
    
    return {normalized, mean, std};
}

torch::Tensor DataPreprocessor::denormalize(const torch::Tensor& normalizedY,
                                            const torch::Tensor& meanY,
                                            const torch::Tensor& stdY) {
    // Denormalize: x = normalized * std + mean
    return normalizedY * stdY + meanY;
}

} // namespace lstm_predictor
