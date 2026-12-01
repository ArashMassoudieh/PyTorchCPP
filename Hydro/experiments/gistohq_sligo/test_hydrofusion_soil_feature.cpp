// Torch-free parity/causality tests for hydrofusion_soil_feature.h against the verified Python replay.
// Usage: test_hydrofusion_soil_feature MAIN_MANIFEST BACKGROUND_MANIFEST RAIN_CSV PY_PREDICTIONS_CSV
#include "hydrofusion_prepared_native_package.h"
#include "hydrofusion_preissue_rain.h"
#include "hydrofusion_soil_feature.h"
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
using namespace hydrofusion;
static void check(bool ok,const char* what){if(!ok){std::cerr<<"FAIL "<<what<<'\n';std::exit(1);}}
int main(int argc,char** argv){try{
 check(argc==5,"args");
 const int64_t maxX=35063;
 auto rows=loadPreparedNativePackage(argv[1],sha256File(argv[1]),maxX);
 auto bg=loadPreparedNativePackage(argv[2],sha256File(argv[2]),maxX);
 check(rows.size()==bg.size()&&rows.size()>1000,"stream sizes");
 for(size_t i=0;i<rows.size();++i){
  check(rows[i].x==bg[i].x,"x alignment");
  check(std::fabs(rows[i].pet_mm_per_hour-bg[i].pet_mm_per_hour)<=1e-15||(!rows[i].all_forcings_valid&&!bg[i].all_forcings_valid),"pet equality");
  rows[i].background_precipitation_mm_per_hour=bg[i].precipitation_mm_per_hour;
  rows[i].background_forcings_valid=bg[i].all_forcings_valid;
  rows[i].background_rainfall_valid_end_x=bg[i].rainfall_valid_end_x;
 }
 std::ifstream rf(argv[3]);auto rain=parsePreissueRain(rf,maxX);
 const auto p=soilFeatureParameters();
 const auto features=dualClockSoilFeatures(rows,rain,p);
 // 1) parity with the Python replay (target_x = origin+1, mm/h)
 std::ifstream py(argv[4]);std::string line;std::getline(py,line);check(line=="target_x,predicted","py header");
 size_t compared=0;double maxDiff=0;std::map<int64_t,double> python;
 while(std::getline(py,line)){const auto c=line.find(',');python.emplace(std::stoll(line.substr(0,c)),std::stod(line.substr(c+1)));}
 check(python.size()==features.size(),"same availability set size");
 for(const auto& f:features){const auto it=python.find(f.first+1);check(it!=python.end(),"python has origin");maxDiff=std::max(maxDiff,std::fabs(it->second-f.second.q_total));++compared;}
 std::cout<<"parity origins="<<compared<<" max_abs_diff_mm_h="<<maxDiff<<'\n';check(maxDiff<1e-9,"python parity");
 // 2) component identity: step-with-components equals urban_soil::step discharge
 urban_soil::State a,b;double d=0;
 for(int i=0;i<2000;++i){const double rainv=(i%37==0)?25.0:(i%5==0?0.4:0.0),pet=0.03;
  auto r1=urban_soil::step(a,p,rainv,pet);auto r2=soilStepWithComponents(b,p,rainv,pet);a=r1.state;b=r2.state;
  d=std::max({d,std::fabs(r1.discharge-r2.q_total),std::fabs(a.soil-b.soil),std::fabs(a.fast-b.fast),std::fabs(a.slow-b.slow)});
  check(std::fabs(r2.q_fast+r2.q_slow-r2.q_total)<1e-15,"component sum");}
 std::cout<<"component identity max_diff="<<d<<'\n';check(d<1e-12,"component identity");
 // 3) causality: truncating rows after origin T leaves every feature up to T unchanged; perturbing later rows too
 const size_t cut=rows.size()/2;std::vector<HourlyRow> prefix(rows.begin(),rows.begin()+cut);
 std::map<int64_t,PreissueRain> rainPrefix;for(const auto& r:rain)if(r.first<=static_cast<int64_t>(prefix.back().x))rainPrefix.insert(r);
 const auto fp=dualClockSoilFeatures(prefix,rainPrefix,p);size_t same=0;
 for(const auto& f:fp){const auto it=features.find(f.first);check(it!=features.end(),"prefix origin exists");
  check(it->second.q_total==f.second.q_total&&it->second.q_fast==f.second.q_fast&&it->second.soil_fraction==f.second.soil_fraction&&it->second.fast_store==f.second.fast_store,"prefix features identical");++same;}
 auto perturbed=rows;for(size_t i=cut;i<perturbed.size();++i){perturbed[i].precipitation_mm_per_hour*=10;perturbed[i].background_precipitation_mm_per_hour*=10;}
 const auto fq=dualClockSoilFeatures(perturbed,rain,p);size_t unchanged=0,changed=0;
 for(const auto& f:features){const auto it=fq.find(f.first);if(it==fq.end())continue;
  if(f.first<static_cast<int64_t>(rows[cut].x)){check(it->second.q_total==f.second.q_total,"future perturbation changed an earlier feature");++unchanged;}else if(it->second.q_total!=f.second.q_total)++changed;}
 std::cout<<"causality prefix_features="<<same<<" earlier_unchanged_under_future_perturbation="<<unchanged<<" later_changed="<<changed<<'\n';
 check(unchanged>1000&&changed>0,"causality counts");
 // 4) missing snapshot yields no feature (no zero fill): remove the snapshots of the first 50 origins that HAVE features
 auto thin=rain;std::vector<int64_t> dropped;for(const auto& f:features){if(dropped.size()>=50)break;dropped.push_back(f.first);}
 for(auto origin:dropped)check(thin.erase(origin)==1,"snapshot existed");
 const auto ft=dualClockSoilFeatures(rows,thin,p);check(ft.size()==features.size()-dropped.size(),"exactly the dropped origins lose features");
 for(auto origin:dropped)check(ft.find(origin)==ft.end(),"dropped origin has no feature");
 for(const auto& f:ft)check(features.at(f.first).q_total==f.second.q_total,"remaining features unchanged");
 // 5) channel scaling guard
 check(soilFeatureChannels(features.begin()->second,0.0187).size()==4,"channel count");
 bool threw=false;try{soilFeatureChannels(features.begin()->second,0.0);}catch(const std::invalid_argument&){threw=true;}check(threw,"qref guard");
 std::cout<<"PASS hydrofusion_soil_feature\n";return 0;
}catch(const std::exception& e){std::cerr<<"FAIL exception "<<e.what()<<'\n';return 1;}}
