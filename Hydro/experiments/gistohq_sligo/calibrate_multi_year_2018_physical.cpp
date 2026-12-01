// One deterministic bounded coordinate-descent fit on strictly TRAIN-only inputs.
// No validation loader/score, no observation assimilation or new physical model.
#include "hydrofusion_prepared_native_package.h"
#include "hydrofusion_preissue_rain.h"
#include "../../evaluation/experiment_loader.h"
#include <array>
#include <iomanip>
#include <iostream>
int main(int argc,char**argv){try{
 using namespace hydrofusion;
 if(argc!=7||std::filesystem::exists(argv[5]))throw std::invalid_argument("Pass config,TRAINmanifest,TRAINweather,TRAINsupport,NEWoutput,expectedTrainRows");
 auto c=HydroExperimentLoader().loadConfig(argv[1]).config;
 const int64_t trainEnd=c.train_end_x;const size_t expectedRows=std::stoull(argv[6]);if((trainEnd!=8760&&trainEnd!=17544&&trainEnd!=26304)||!c.hydrofusion_development_only)throw std::invalid_argument("Expected frozen 2015, 2015-2016 or 2015-2017 TRAIN cutoff");
 const auto rows=loadPreparedNativePackage(argv[2],sha256File(argv[2]),trainEnd);std::ifstream weather(argv[3]);auto rain=parsePreissueRain(weather,trainEnd);
 std::ifstream support(argv[4]);std::string line;std::getline(support,line);if(line!="target_x,observed")throw std::invalid_argument("TRAIN support schema");
 std::map<int64_t,double> truth;int64_t previous=-1;
 while(std::getline(support,line)){auto comma=line.find(',');if(comma==std::string::npos||line.find(',',comma+1)!=std::string::npos)throw std::invalid_argument("TRAIN fields");auto x=rainInteger(line.substr(0,comma));if(x<=previous||x<1||x>trainEnd)throw std::invalid_argument("NonTRAIN support before values");previous=x;truth.emplace(x,rainNumber(line.substr(comma+1)));}
 if(truth.size()!=expectedRows)throw std::invalid_argument("TRAIN exact support");
 size_t calls=0;auto objective=[&](const std::array<double,4>& v){++calls;auto contexts=preissueRainContexts(rows,{std::exp(v[0]),std::exp(v[1]),v[2],std::exp(v[3])},rain,true);long double sum=0;for(const auto& item:truth){double error=contexts.at(item.first-1).next_hour_mean-item.second;sum+=error*error;}double value=static_cast<double>(sum);if(!std::isfinite(value))throw std::runtime_error("Nonfinite objective");return value;};
 const std::array<double,4> lower{std::log(.01),std::log(.001),.05,std::log(.05)},upper{std::log(2.),std::log(1.),.95,std::log(2.)};
 std::array<double,4> best{std::log(c.storage_coeff),std::log(c.lambda_decay),c.runoff_coeff,std::log(c.forcing_gain)},step{.7,.7,.15,.5};
 for(int i=0;i<4;++i)if(best[i]<lower[i]||best[i]>upper[i])throw std::invalid_argument("Initial params outside frozen bounds");
 double initial=objective(best),score=initial;
 for(int iteration=0;iteration<40;++iteration){bool improved=false;for(int dimension=0;dimension<4;++dimension){auto chosen=best;double chosenScore=score;for(double direction:{-1.,1.}){auto candidate=best;candidate[dimension]=std::max(lower[dimension],std::min(upper[dimension],candidate[dimension]+direction*step[dimension]));double value=objective(candidate);if(value<chosenScore){chosen=candidate;chosenScore=value;}}if(chosenScore<score){best=chosen;score=chosenScore;improved=true;}}if(!improved)for(auto& delta:step)delta*=.5;}
 if(calls!=321||score>initial)throw std::runtime_error("Finite optimizer contract");
 std::ofstream out(argv[5]);out<<std::setprecision(17)<<"{\"schema\":\"MultiYearTrainPhysicalCoordinateFit-v1\",\"train_end_x\":"<<trainEnd<<",\"train_rows\":"<<expectedRows<<",\"objective_calls\":"<<calls<<",\"initial_sse\":"<<initial<<",\"selected_sse\":"<<score<<",\"storage_coeff\":"<<std::exp(best[0])<<",\"lambda_decay\":"<<std::exp(best[1])<<",\"runoff_coeff\":"<<best[2]<<",\"forcing_gain\":"<<std::exp(best[3])<<"}\n";out.close();if(!out)throw std::runtime_error("write failure");std::cout<<"PASS TRAIN-only calibration calls="<<calls<<" SSE="<<initial<<"->"<<score<<'\n';
 }catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
