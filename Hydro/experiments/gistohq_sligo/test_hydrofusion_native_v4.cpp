// Torch-free tests for the v4 dual-stream loader. Usage: test_hydrofusion_native_v4 V4_MANIFEST RAIN_CSV PY_PREDICTIONS_CSV SCRATCH_DIR
#include "hydrofusion_prepared_native_package_v4.h"
#include "hydrofusion_preissue_rain.h"
#include "hydrofusion_soil_feature.h"
#include <fstream>
#include <iostream>
namespace fs=std::filesystem;using namespace hydrofusion;
static void check(bool ok,const char* what){if(!ok){std::cerr<<"FAIL "<<what<<'\n';std::exit(1);}}
template<class F> static void expectThrow(F f,const char* what){bool threw=false;try{f();}catch(const std::exception&){threw=true;}check(threw,what);}
int main(int argc,char** argv){try{
 check(argc==5,"args");const std::string manifest=argv[1];const int64_t maxX=35063;
 check(preparedNativeManifestIsDualStream(manifest),"detects v4");
 const auto rows=loadPreparedNativeForForecast(manifest,sha256File(manifest),maxX,true);
 check(rows.size()==35063,"row count");
 size_t withBackground=0;for(const auto& r:rows){check(r.background_rainfall_valid_end_x==static_cast<int64_t>(r.x)-24,"bg clock");if(r.background_forcings_valid)++withBackground;}
 std::cout<<"rows="<<rows.size()<<" rows_with_background="<<withBackground<<'\n';check(withBackground>30000,"background populated");
 // end-to-end: features from the v4-loaded rows match the verified Python replay
 std::ifstream rf(argv[2]);auto rain=parsePreissueRain(rf,maxX);auto features=dualClockSoilFeatures(rows,rain,soilFeatureParameters());
 std::ifstream py(argv[3]);std::string line;std::getline(py,line);std::map<int64_t,double> python;
 while(std::getline(py,line)){const auto c=line.find(',');python.emplace(std::stoll(line.substr(0,c)),std::stod(line.substr(c+1)));}
 check(python.size()==features.size(),"availability set");double maxDiff=0;for(const auto& f:features)maxDiff=std::max(maxDiff,std::fabs(python.at(f.first+1)-f.second.q_total));
 std::cout<<"end-to-end max_abs_diff_mm_h="<<maxDiff<<" origins="<<features.size()<<'\n';check(maxDiff<1e-9,"end-to-end parity");
 // legacy dispatch: a v3 manifest loads exactly as before and is rejected when background is required
 const auto v3=fs::path(manifest).parent_path()/"main/native_input_manifest.json";
 auto legacy=loadPreparedNativePackage(v3.string(),sha256File(v3.string()),maxX);auto viaDispatch=loadPreparedNativeForForecast(v3.string(),sha256File(v3.string()),maxX,false);
 check(legacy.size()==viaDispatch.size(),"legacy size");for(size_t i=0;i<legacy.size();++i)check(legacy[i].precipitation_mm_per_hour==viaDispatch[i].precipitation_mm_per_hour&&legacy[i].x==viaDispatch[i].x&&!viaDispatch[i].background_forcings_valid,"legacy rows identical, no background");
 expectThrow([&]{loadPreparedNativeForForecast(v3.string(),sha256File(v3.string()),maxX,true);},"v3 rejected when background required");
 expectThrow([&]{loadPreparedNativeForForecast(manifest,std::string(64,'0'),maxX,true);},"wrong v4 digest rejected");
 // corruption cases on a scratch copy
 const fs::path scratch=argv[4];fs::remove_all(scratch);fs::copy(fs::path(manifest).parent_path(),scratch,fs::copy_options::recursive);
 auto rewrite=[&](const std::string& from,const std::string& to){std::ifstream in(scratch/"native_input_manifest.json");std::string t((std::istreambuf_iterator<char>(in)),{});in.close();
   const auto p=t.find(from);check(p!=std::string::npos,"pattern present");t.replace(p,from.size(),to);std::ofstream out(scratch/"native_input_manifest.json");out<<t;};
 const std::string original=[&]{std::ifstream in(scratch/"native_input_manifest.json");return std::string((std::istreambuf_iterator<char>(in)),{});}();
 auto restore=[&]{std::ofstream out(scratch/"native_input_manifest.json");out<<original;};
 rewrite("\"delay_hours\": 24","\"delay_hours\": 1");expectThrow([&]{loadPreparedNativeForForecast((scratch/"native_input_manifest.json").string(),sha256File((scratch/"native_input_manifest.json").string()),maxX,true);},"delay relabel rejected");restore();
 rewrite("\"AORC_hourly\"","\"MRMS_RadarOnly_QPE_01H\"");expectThrow([&]{loadPreparedNativeForForecast((scratch/"native_input_manifest.json").string(),sha256File((scratch/"native_input_manifest.json").string()),maxX,true);},"product relabel rejected");restore();
 { // tampered component intervals: hash mismatch in the component loader
   std::ofstream tamper(scratch/"background/intervals.csv",std::ios::app);tamper<<"x\n";tamper.close();
   expectThrow([&]{loadPreparedNativeForForecast((scratch/"native_input_manifest.json").string(),sha256File((scratch/"native_input_manifest.json").string()),maxX,true);},"tampered component rejected");}
 std::cout<<"PASS hydrofusion_native_v4\n";return 0;
}catch(const std::exception& e){std::cerr<<"FAIL exception "<<e.what()<<'\n';return 1;}}
