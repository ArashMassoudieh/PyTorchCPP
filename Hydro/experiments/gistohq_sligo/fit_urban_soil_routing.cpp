// Distinct bounded TRAIN-only calibration; native loader and support are reused.
#include "urban_soil_routing_core.h"
#include "hydrofusion_prepared_native_package.h"
#include "hydrofusion_preissue_rain.h"
#include "hydrofusion_sequence_builder.h"
#include "../../evaluation/experiment_loader.h"
#include <array>
#include <iostream>
#include <iomanip>
using namespace hydrofusion;
struct Dataset {std::vector<HourlyRow> rows,background;std::vector<ForecastSequence> seq;std::map<int64_t,PreissueRain> rain;};
Dataset load(const char*config,bool train,const char*background=nullptr){
 auto c=HydroExperimentLoader().loadConfig(config).config;
 if(!c.hydrofusion_development_only||c.train_end_x!=8760||c.validation_end_x!=17544)throw std::invalid_argument("Frozen full-year cuts");
 Dataset d;d.rows=loadPreparedNativePackage(c.hydrofusion_native_manifest_path,c.hydrofusion_native_manifest_sha256,train?8760:17544);
 if(sha256File(c.hydrofusion_preissue_rain_path)!=c.hydrofusion_preissue_rain_sha256)throw std::invalid_argument("Rain hash");
 std::ifstream f(c.hydrofusion_preissue_rain_path);d.rain=parsePreissueRain(f,train?8760:17544);
 if(background){auto b=HydroExperimentLoader().loadConfig(background).config;d.background=loadPreparedNativePackage(b.hydrofusion_native_manifest_path,b.hydrofusion_native_manifest_sha256,train?8760:17544);if(d.background.size()!=d.rows.size())throw std::runtime_error("Background support");}
 auto seq=buildForecastSequences(d.rows,{8760,17544,26304},24);
 for(const auto&s:seq)if((train?s.split==SplitPartition::Train:s.split==SplitPartition::Validation)&&preissueRainHistoryAvailable(d.rain,s.origin_x,24))d.seq.push_back(s);
 if(d.seq.size()!=(train?6112:6944))throw std::runtime_error("Support mismatch");return d;
}
std::map<int64_t,double> predictions(const Dataset&d,const urban_soil::Parameters&p){
 urban_soil::State ledger;int64_t previous=-2,previousValid=-2;std::map<int64_t,double> out;
 urban_soil::State backgroundLedger;bool backgroundStarted=false;
 for(size_t index=0;index<d.rows.size();++index){const auto&r=d.rows[index];
  if(!d.background.empty()){
   const auto&b=d.background[index];const int64_t origin=static_cast<int64_t>(r.x);
   if(b.x!=r.x||b.rainfall_valid_end_x!=origin-24||b.rainfall_release_x>origin)throw std::runtime_error("Background24h source clock");
   if(!b.all_forcings_valid){if(backgroundStarted)throw std::runtime_error("Missing continuous background forcing");continue;}
   backgroundStarted=true;backgroundLedger=urban_soil::step(backgroundLedger,p,b.precipitation_mm_per_hour,b.pet_mm_per_hour).state;
   if(!r.all_forcings_valid||index<22)continue;
   auto copy=backgroundLedger;bool complete=true;
   for(size_t k=index-22;k<=index;++k){const auto&recent=d.rows[k];
    if(!recent.all_forcings_valid){complete=false;break;}
    if(recent.rainfall_valid_end_x!=b.rainfall_valid_end_x+static_cast<int64_t>(k-(index-22))+1||recent.rainfall_release_x>origin)throw std::runtime_error("Recent clock overlap/future");
    copy=urban_soil::step(copy,p,recent.precipitation_mm_per_hour,recent.pet_mm_per_hour).state;
   }
   auto it=d.rain.find(origin);if(complete&&it!=d.rain.end()){
    copy=urban_soil::step(copy,p,0,r.pet_mm_per_hour).state;
    out.emplace(origin,urban_soil::step(copy,p,it->second.rate,r.pet_mm_per_hour).discharge);
   }continue;
  }
  if(!r.all_forcings_valid){ledger={};previous=previousValid=-2;continue;}
  const int64_t origin=static_cast<int64_t>(r.x),valid=r.rainfall_valid_end_x;
  if(r.rainfall_release_x>origin||valid>origin||origin-valid>168)throw std::runtime_error("As-of domain");
  if(origin==previous+1&&valid!=previousValid+1)throw std::runtime_error("Forcing chronology");
  if(origin!=previous+1)ledger={};
  ledger=urban_soil::step(ledger,p,r.precipitation_mm_per_hour,r.pet_mm_per_hour).state;
  auto forecast=ledger;for(int64_t h=valid;h<origin;++h)forecast=urban_soil::step(forecast,p,0,r.pet_mm_per_hour).state;
  auto it=d.rain.find(origin);
  if(it!=d.rain.end())out.emplace(origin,urban_soil::step(forecast,p,it->second.rate,r.pet_mm_per_hour).discharge);
  previous=origin;previousValid=valid;
 }
 return out;
}
double sse(const Dataset&d,const urban_soil::Parameters&p){auto pred=predictions(d,p);double sum=0;for(const auto&s:d.seq){double e=s.observed_target_q-pred.at(s.origin_x);sum+=e*e;}if(!std::isfinite(sum))throw std::runtime_error("Nonfinite objective");return sum;}
urban_soil::Parameters decode(const std::array<double,5>&u){
 const std::array<double,5>lo{.01,1,6,.05,6},hi{.99,300,1440,12,1440};std::array<double,5>x;
 for(size_t i=0;i<5;++i)x[i]=std::clamp(i==0?lo[i]+u[i]*(hi[i]-lo[i]):std::exp(std::log(lo[i])+u[i]*std::log(hi[i]/lo[i])),lo[i],hi[i]);
 return{x[0],x[1],x[2],x[3],x[4]};
}
void params(std::ostream&o,const urban_soil::Parameters&p){o<<"["<<p.fraction<<","<<p.capacity<<","<<p.percolation_tau<<","<<p.fast_tau<<","<<p.slow_tau<<"]";}
urban_soil::Parameters readParams(const char*path,bool dual){std::ifstream f(path);std::string bytes((std::istreambuf_iterator<char>(f)),{});auto doc=QJsonDocument::fromJson(QByteArray::fromStdString(bytes));auto object=doc.object();if(object["schema"].toString()!="UrbanSoilStaticFit-v1")throw std::invalid_argument("Parameter format");auto recipe=object["state_recipe"].toString();if(dual?recipe!="dual_clock_aorc_radar_v1":(!recipe.isEmpty()&&recipe!="radar_reset_v1"))throw std::invalid_argument("State recipe binding");auto a=object["parameters"].toArray();if(a.size()!=5)throw std::invalid_argument("Parameters schema");urban_soil::Parameters p{a[0].toDouble(-1),a[1].toDouble(-1),a[2].toDouble(-1),a[3].toDouble(-1),a[4].toDouble(-1)};urban_soil::validate(p);return p;}
void exportRows(const Dataset&d,const urban_soil::Parameters&p,const char*path){if(std::filesystem::exists(path))throw std::runtime_error("Output exists");auto pred=predictions(d,p);std::ofstream f(path);f<<"target_x,observed,predicted\n"<<std::setprecision(17);for(const auto&s:d.seq)f<<s.target_x<<','<<s.observed_target_q<<','<<pred.at(s.origin_x)<<'\n';f.close();if(!f)throw std::runtime_error("Export");}
int main(int argc,char**argv){try{
 if(argc!=5&&argc!=6)throw std::invalid_argument("mode config params_or_fitjson new_predictioncsv [backgroundconfig]");std::string mode=argv[1];if(mode!="fit"&&mode!="fixed"&&mode!="fixed_evaluation"&&mode!="evaluate"&&mode!="reload")throw std::invalid_argument("Mode");
 const bool train=mode!="evaluate"&&mode!="fixed_evaluation";auto d=load(argv[2],train,argc==6?argv[5]:nullptr);urban_soil::Parameters p;
 if(mode=="fit"){
  if(std::filesystem::exists(argv[3])||std::filesystem::exists(argv[4]))throw std::runtime_error("Frozen outputs exist");
  const std::array<double,5>lo{.01,1,6,.05,6},hi{.99,300,1440,12,1440},initial{.3,50,120,.5,72};std::array<double,5>u;
  for(size_t i=0;i<5;++i)u[i]=i==0?(initial[i]-lo[i])/(hi[i]-lo[i]):std::log(initial[i]/lo[i])/std::log(hi[i]/lo[i]);
  double best=sse(d,decode(u)),initialSSE=best,delta=.2;int calls=1;
  for(int sweep=0;sweep<32;++sweep){bool improved=false;
   for(size_t i=0;i<5;++i){auto base=u,bestU=u;double local=best;
    for(double direction:{-1.,1.}){auto candidate=base;candidate[i]=std::clamp(base[i]+direction*delta,0.,1.);double value=sse(d,decode(candidate));++calls;if(value<local){local=value;bestU=candidate;}}
    if(local<best){improved=true;best=local;u=bestU;}
   }if(!improved)delta*=.7;
  }
  if(calls!=321)throw std::runtime_error("Call cap");p=decode(u);std::ofstream f(argv[3]);f<<std::setprecision(17)<<"{\"schema\":\"UrbanSoilStaticFit-v1\",\"state_recipe\":\""<<(argc==6?"dual_clock_aorc_radar_v1":"radar_reset_v1")<<"\",\"calls\":321,\"sweeps\":32,\"rows\":6112,\"initial_sse\":"<<initialSSE<<",\"selected_sse\":"<<best<<",\"parameters\":";params(f,p);f<<"}\n";f.close();if(!f)throw std::runtime_error("Fit export");
 }else if(mode=="evaluate"||mode=="reload")p=readParams(argv[3],argc==6);
 // fixed uses the predeclared numerical fixture only; params argument is unused.
 exportRows(d,p,argv[4]);std::cout<<"PASS "<<mode<<" rows="<<d.seq.size()<<" parameters=";params(std::cout,p);std::cout<<'\n';
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
