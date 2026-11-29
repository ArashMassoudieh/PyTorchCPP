#include "../../models/hydrofusion_forecast_core.h"
#include <iostream>
int main(){using namespace hydrofusion;torch::set_num_threads(2);int checks=0;auto require=[&](bool b){if(!b)throw std::runtime_error("dropout check");++checks;};
 for(bool recurrent:{false,true}){
  torch::manual_seed(42);ForecastNet baseline(recurrent,16,false,26,std::vector<int64_t>{0,1,3},0.);
  torch::manual_seed(42);ForecastNet candidate(recurrent,16,false,26,std::vector<int64_t>{0,1,3},.2);
  auto a=baseline->parameters(),b=candidate->parameters();require(a.size()==b.size());for(size_t i=0;i<a.size();++i)require(torch::equal(a[i],b[i]));
  auto x=torch::randn({64,24,26});baseline->eval();candidate->eval();auto expected=baseline->forward(x);require(torch::equal(expected,candidate->forward(x)));require(torch::equal(candidate->forward(x),candidate->forward(x)));
  candidate->train();auto first=candidate->forward(x),second=candidate->forward(x);require(!torch::equal(first,second));require(!torch::equal(first,expected));auto before=candidate->parameters()[0].detach().clone();torch::optim::SGD opt(candidate->parameters(),torch::optim::SGDOptions(.01));opt.zero_grad();first.square().mean().backward();for(auto& p:candidate->parameters())require(p.grad().defined()&&torch::isfinite(p.grad()).all().item<bool>());opt.step();require(!torch::equal(before,candidate->parameters()[0]));
  torch::serialize::OutputArchive out;candidate->save(out);std::ostringstream bytes;out.save_to(bytes);torch::serialize::InputArchive in;std::istringstream input(bytes.str());in.load_from(input);ForecastNet reloaded(recurrent,16,false,26,std::vector<int64_t>{0,1,3},.2);reloaded->load(in);candidate->eval();reloaded->eval();require(torch::equal(candidate->forward(x),reloaded->forward(x)));
 }
 HydroRunConfig c;c.hidden_layers_csv="16";c.hydrofusion_hidden_dropout=.2;auto zero=c;zero.hydrofusion_hidden_dropout=0.;require(forecastCheckpointFormat(c)=="hydrofusion-forecast-v10");require(!torch::equal(recipeTensor(c,"ffn_physical_forecast"),recipeTensor(zero,"ffn_physical_forecast")));auto recipe02=recipeTensor(c,"ffn_physical_forecast");c.hydrofusion_hidden_dropout=.3;require(!torch::equal(recipeTensor(c,"ffn_physical_forecast"),recipe02));
 for(double p:{-.1,1.,std::numeric_limits<double>::quiet_NaN()}){bool rejected=false;try{ForecastNet net(false,16,false,26,std::vector<int64_t>{0},p);}catch(const std::exception&){rejected=true;}require(rejected);}
 std::cout<<"PASS "<<checks<<" actualTorch hidden-dropout checks\n";
}
