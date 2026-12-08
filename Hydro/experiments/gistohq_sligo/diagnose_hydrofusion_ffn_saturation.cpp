// No-fit diagnostic on verified development bundles. Saturation is a measured
// mechanism hypothesis, not proof of why skill differs or a promotion criterion.
#include "../../evaluation/hydrofusion_forecast_inference.h"
#include "hydrofusion_prepared_native_package.h"
#include <iostream>
#include <iomanip>
#include <numeric>
int main(int argc,char**argv){try{
 using namespace hydrofusion;
 if(argc!=3||std::filesystem::exists(argv[2]))throw std::invalid_argument("Pass development FFN bundle and NEW diagnostic CSV.");
 torch::set_num_threads(1);torch::NoGradGuard guard;
 auto artifacts=HydroArtifactLoader().loadForInference(argv[1]);const auto& c=artifacts.experiment.config;
 if(!c.hydrofusion_development_only||!forecastRecipeV4(c)||c.hydrofusion_ffn_activation!="tanh"||artifacts.models.size()!=1)throw std::invalid_argument("Verified v4 tanh development bundle required.");
 const auto approach=artifacts.models.begin()->first;
 if(isRecurrentForecast(approach)||approach=="pinn_causal_forecast")throw std::invalid_argument("FFN required.");
 HydroFusionForecastInference check(artifacts,argv[1],approach);(void)check;
 auto rows=loadPreparedNativePackage((std::filesystem::path(argv[1])/"native_input_manifest.json").string(),c.hydrofusion_native_manifest_sha256,c.validation_end_x);
 auto data=prepareHydroFusionSequenceData(rows,forecastTargetMode(c),{c.train_end_x,c.validation_end_x,c.test_end_x},c.lstm_sequence_length,true);
 auto contexts=causalPhysicalOriginContexts(rows,forecastPhysics(c));addForecastContext(data.train,contexts,c,data.qRef);addForecastContext(data.validation,contexts,c,data.qRef);
 std::string raw(artifacts.models.begin()->second.bytes.begin(),artifacts.models.begin()->second.bytes.end());std::istringstream input(raw);
 torch::serialize::InputArchive archive,weights;archive.load_from(input);archive.read("weights",weights);
 auto offsets=parseForecastHistory(c.hydrofusion_history_hours,c.lstm_sequence_length);ForecastNet net(false,forecastHidden(c),false,25,offsets);net->load(weights);net->eval();
 TensorScaler xs;xs.importState(artifacts.scalers.at(approach).input);auto parameters=net->ffn->named_parameters();
 auto hidden=[&](const DatasetSplit& split){auto x=xs.transform(split.x);std::vector<torch::Tensor> selected;
  for(auto h:offsets)selected.push_back(x.select(1,x.size(1)-1-h));
  auto a=torch::matmul(torch::cat(selected,1),parameters["0.weight"].t())+parameters["0.bias"];
  auto manual=torch::matmul(torch::tanh(a),parameters["2.weight"].t())+parameters["2.bias"];
  if(!torch::isfinite(a).all().item<bool>()||!torch::allclose(manual,net->forward(x),1e-5,1e-6))throw std::runtime_error("Hidden-layer diagnostic does not reproduce real network.");
  return a;};
 auto train=hidden(data.train),validation=hidden(data.validation);
 auto observed=data.train.observedTargetQ;std::sort(observed.begin(),observed.end());const double pos=(observed.size()-1)*.9;const size_t lo=static_cast<size_t>(pos);
 const double q90=observed[lo]+(observed[std::min(lo+1,observed.size()-1)]-observed[lo])*(pos-lo);
 std::vector<int64_t> high,peak;for(size_t i=0;i<data.validation.observedTargetQ.size();++i)if(data.validation.observedTargetQ[i]>=q90)high.push_back(i);
 peak.resize(data.validation.observedTargetQ.size());std::iota(peak.begin(),peak.end(),0);std::sort(peak.begin(),peak.end(),[&](auto a,auto b){return data.validation.observedTargetQ[a]>data.validation.observedTargetQ[b];});peak.resize(std::min<size_t>(10,peak.size()));
 std::ofstream out(argv[2]);out<<std::setprecision(17)<<"group,rows,hidden_units,abs_pre_activation_gt3_fraction,mean_abs_pre_activation,max_abs_pre_activation\n";
 auto write=[&](const char* name,const torch::Tensor& a){out<<name<<','<<a.size(0)<<','<<a.size(1)<<','<<(a.abs()>3).to(torch::kFloat64).mean().item<double>()<<','<<a.abs().mean().item<double>()<<','<<a.abs().max().item<double>()<<'\n';};
 write("train",train);write("validation",validation);if(!high.empty())write("validation_high_flow",validation.index_select(0,torch::tensor(high,torch::kInt64)));write("validation_top10_observed",validation.index_select(0,torch::tensor(peak,torch::kInt64)));
 out.close();if(!out)throw std::runtime_error("Cannot write saturation diagnostic.");std::cout<<"PASS no-fit hidden diagnostic; manual forward parity checked; test rows=0\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
