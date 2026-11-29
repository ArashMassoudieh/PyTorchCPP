// TRAIN-only fixed-state component diagnosis. No training/parameter selection.
#include "hydrofusion_prepared_native_package.h"
#include "hydrofusion_preissue_rain.h"
#include "hydrofusion_two_observation_state.h"
#include "../../evaluation/experiment_loader.h"
#include <iostream>
#include <iomanip>
int main(int argc,char**argv){try{
 using namespace hydrofusion;
 if(argc!=6||std::filesystem::exists(argv[5]))throw std::invalid_argument("Pass config,croppedTRAINmanifest,weather,verifiedTRAINCSV,NEWoutput");
 const auto c=HydroExperimentLoader().loadConfig(argv[1]).config;
 if(c.train_end_x!=6551||c.pinn_physics_profile!="causal_valid_time_dry_v3"||c.hydrofusion_preissue_rain_recipe!="rate_hold_v1")throw std::invalid_argument("Only frozen first-year TRAIN recipe");
 const CausalPhysicsParams params{c.storage_coeff,c.lambda_decay,c.runoff_coeff,c.forcing_gain};
 const auto rows=loadPreparedNativePackage(argv[2],sha256File(argv[2]),6551);std::ifstream w(argv[3]);const auto rain=parsePreissueRain(w,6551);
 const auto dry=causalPhysicalOriginContexts(rows,params),held=preissueRainContexts(rows,params,rain,true);
 std::map<int64_t,const HourlyRow*> index;for(const auto&r:rows)index.emplace(static_cast<int64_t>(r.x),&r);
 std::ifstream input(argv[4]);std::string line;std::getline(input,line);
 if(line!="target_x,observed,reference,predicted,origin_q,preissue_rate")throw std::invalid_argument("Unexpected TRAIN schema");
 std::ofstream output(argv[5]);output<<"target_x,observed,origin_q,current_physical,dry_next,held_next,anchored_next,rain_contribution,available_rate,pet_at_origin,segment_age_hours,two_observation_next,analysis_water,analysis_observation_sse\n"<<std::setprecision(17);int64_t previous=-1;size_t count=0;
 while(std::getline(input,line)){
  std::istringstream stream(line);std::vector<std::string> f;std::string token;while(std::getline(stream,token,','))f.push_back(token);
  if(f.size()!=6)throw std::invalid_argument("Malformed TRAIN record");const auto target=rainInteger(f[0]);
  if(target<=previous||target>6551||target>=kSealStartX)throw std::invalid_argument("NonTRAIN identity before value parsing");previous=target;
  const auto origin=target-1;const auto& row=*index.at(origin);const auto& a=dry.at(origin);const auto& b=held.at(origin);const auto& rate=rain.at(origin);
  const double observed=rainNumber(f[1]),priorPred=rainNumber(f[3]),originQ=rainNumber(f[4]);
  if(originQ!=row.observed_runoff_mm_per_hour||std::abs(priorPred-b.next_hour_mean)>1e-12)throw std::runtime_error("Fixed physical TRAIN reproduction mismatch");
  const double contribution=b.next_hour_mean-a.next_hour_mean;
  const double expected=reservoirHourOutflow(0,params.fraction*params.gain*std::max(0.,rate.rate-row.pet_mm_per_hour),params.fast)+reservoirHourOutflow(0,(1-params.fraction)*params.gain*std::max(0.,rate.rate-row.pet_mm_per_hour),params.slow);
  if(contribution < -1e-12||std::abs(contribution-expected)>1e-12)throw std::runtime_error("Rain component identity mismatch");
  output<<target<<','<<observed<<','<<originQ<<','<<a.current_hour_mean<<','<<a.next_hour_mean<<','<<b.next_hour_mean<<','<<dischargeAnchoredPhysicalReference(originQ,b)<<','<<contribution<<','<<rate.rate<<','<<row.pet_mm_per_hour<<','<<a.segment_age_hours;const auto analysis=twoObservationStateAnalysis(row,*index.at(origin-1),rate,params);output<<','<<analysis.nextMean<<','<<analysis.analysisWater<<','<<analysis.observationSse<<'\n';++count;
 }
 output.close();if(!output||count!=4178)throw std::runtime_error("TRAIN support/write failure");std::cout<<"PASS fixedstate TRAINcomponents rows="<<count<<" neuralfits=0 parameterfits=0\n";
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
