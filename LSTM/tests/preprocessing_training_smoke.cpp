#include "../DataPreprocessor.h"
#include "../ModelTrainer.h"
#include <QCoreApplication>
#include <QTemporaryDir>
#include <QFile>
#include <QTextStream>
#include <iostream>
#include <cmath>
int main(int argc,char**argv){
 QCoreApplication app(argc,argv);torch::set_num_threads(1);torch::manual_seed(42);QTemporaryDir dir;
 auto write=[&](const QString&name,bool future){QFile f(dir.filePath(name));if(!f.open(QIODevice::WriteOnly))throw std::runtime_error("fixture");QTextStream s(&f);s<<"feature,target\n";for(int i=0;i<40;++i)s<<(i+(future&&i>=33?10000:0))<<","<<(2*i+1+(future&&i>=33?10000:0))<<"\n";return f.fileName();};
 lstm_predictor::DataPreprocessor prep(3,.2);auto a=prep.loadAndPreprocess(write("valid.csv",false));auto b=prep.loadAndPreprocess(write("changed.csv",true));
 auto check=[](bool ok,const char*m){if(!ok)throw std::runtime_error(m);};
 check(a.XTrain.size(0)==30&&a.XTest.size(0)==7,"chronological support");
 check(std::abs(a.meanX.item<double>()-15.5)<1e-6&&std::abs(a.meanY.item<double>()-36.)<1e-6,"training-only means");
 check(torch::equal(a.XTrain,b.XTrain)&&torch::equal(a.yTrain,b.yTrain)&&torch::equal(a.meanY,b.meanY)&&torch::equal(a.stdY,b.stdY),"future perturbation changed TRAIN");
 check(!torch::equal(a.yTest,b.yTest),"future perturbation control");
 auto raw=lstm_predictor::DataPreprocessor::denormalize(a.yTrain,a.meanY,a.stdY);check(std::abs(raw[0].item<double>()-7.)<1e-5,"CSV dtype/normalization roundtrip");
 for(const QString&text:{QString("x,y\n"),QString("x,y\n1,2\n3\n"),QString("x,y\n1,nan\n"),QString("x,y\n1,1e300\n"),QString("x,y\n1,junk\n")}){QFile f(dir.filePath("bad.csv"));f.open(QIODevice::WriteOnly);f.write(text.toUtf8());f.close();bool refused=false;try{prep.loadAndPreprocess(f.fileName());}catch(const std::exception&){refused=true;}check(refused,"invalid CSV accepted");}
 lstm_predictor::LSTMModel model(1,4,1,1,0.0);auto before=model->parameters().front().clone().detach();lstm_predictor::ModelTrainer trainer(model,torch::kCPU);
 lstm_predictor::TimeSeriesDataset train(a.XTrain,a.yTrain),val(a.XTest,a.yTest);auto history=trainer.train(train,val,2,29,.01,0.,3);
 check(history.trainLosses.size()==2&&std::isfinite(history.trainLosses.back()),"singleton-batch training failed");check(!torch::equal(before,model->parameters().front()),"parameters unchanged");auto pred=trainer.predict(a.XAll);check(pred.size(0)==37&&pred.size(1)==1&&torch::isfinite(pred).all().item<bool>(),"prediction shape/finiteness");
 std::cout<<"PASS: strict CSV, numeric conversion, TRAIN-only preprocessing, causality, singleton batches, parameter change and prediction\n";
}
