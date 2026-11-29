#include "hydrofusion_prepared_native_package.h"
#include "hydrofusion_preissue_rain.h"
#include "hydrofusion_sequence_builder.h"
#include "../../evaluation/experiment_loader.h"
#include <iostream>
#include <iomanip>
int main(int argc,char**argv){try{using namespace hydrofusion;
 if(argc!=3||std::filesystem::exists(argv[2]))throw std::invalid_argument("Pass TRAINconfig NEWoutput");
 const auto c=HydroExperimentLoader().loadConfig(argv[1]).config;
 if(c.train_end_x!=8760||!c.hydrofusion_development_only)throw std::invalid_argument("Full2015TRAIN only");
 const auto rows=loadPreparedNativePackage(c.hydrofusion_native_manifest_path,c.hydrofusion_native_manifest_sha256,8760);std::ifstream w(c.hydrofusion_preissue_rain_path);if(sha256File(c.hydrofusion_preissue_rain_path)!=c.hydrofusion_preissue_rain_sha256)throw std::invalid_argument("Weather hash");auto rain=parsePreissueRain(w,8760);
 const auto seq=buildForecastSequences(rows,{8760,17544,26304},24);auto contexts=preissueRainContexts(rows,{c.storage_coeff,c.lambda_decay,c.runoff_coeff,c.forcing_gain},rain,true);HourlyIndex index(rows);std::ofstream out(argv[2]);out<<"target_x,observed,origin_q,available_hourly_rain,available_snapshot_rate,rain_age_hours,segment_age_hours,fast_storage,slow_storage,current_physical,next_physical\n"<<std::setprecision(17);size_t n=0;
 for(const auto&s:seq){if(s.split!=SplitPartition::Train||s.target_x>8760)throw std::runtime_error("NonTRAIN sequence");if(!preissueRainHistoryAvailable(rain,s.origin_x,24))continue;const auto&r=rows.at(*index.rowForHour(s.origin_x));const auto&p=contexts.at(s.origin_x);out<<s.target_x<<','<<s.observed_target_q<<','<<r.observed_runoff_mm_per_hour<<','<<r.precipitation_mm_per_hour<<','<<rain.at(s.origin_x).rate<<','<<s.origin_x-r.rainfall_valid_end_x<<','<<p.segment_age_hours<<','<<p.ledger_at_origin.fastStorage<<','<<p.ledger_at_origin.slowStorage<<','<<p.current_hour_mean<<','<<p.next_hour_mean<<'\n';++n;}
 out.close();if(!out||n<5000)throw std::runtime_error("Output/support");std::cout<<"PASS full2015TRAIN rows="<<n<<" nofits no2016Qreads\n";
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
