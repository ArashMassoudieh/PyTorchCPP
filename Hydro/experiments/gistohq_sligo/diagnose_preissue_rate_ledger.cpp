#include "hydrofusion_prepared_native_package.h"
#include "hydrofusion_preissue_rate_ledger.h"
#include "../../evaluation/experiment_loader.h"
#include <iomanip>
#include <iostream>
int main(int argc,char**argv){try{using namespace hydrofusion;
 if(argc!=6||std::filesystem::exists(argv[5]))throw std::invalid_argument("config TRAINmanifest TRAINweather TRAINsupport NEWcsv");auto c=HydroExperimentLoader().loadConfig(argv[1]).config;if(c.train_end_x!=4343||!c.hydrofusion_development_only)throw std::invalid_argument("TRAIN cutoff");
 auto rows=loadPreparedNativePackage(argv[2],sha256File(argv[2]),4343);std::ifstream w(argv[3]);auto rain=parsePreissueRain(w,4343);CausalPhysicsParams p{c.storage_coeff,c.lambda_decay,c.runoff_coeff,c.forcing_gain};auto old=preissueRainContexts(rows,p,rain,true);auto candidate=causalPreissueRateLedger(rows,p,rain);
 std::ifstream support(argv[4]);std::string line;std::getline(support,line);if(line!="target_x,observed")throw std::invalid_argument("TRAIN schema");std::ofstream output(argv[5]);output<<"target_x,observed,legacy_physical,rate_ledger,segment_age,water_balance_error\n"<<std::setprecision(17);size_t n=0;int64_t previous=-1;
 while(std::getline(support,line)){auto comma=line.find(',');if(comma==std::string::npos||line.find(',',comma+1)!=std::string::npos)throw std::invalid_argument("TRAIN fields");auto x=rainInteger(line.substr(0,comma));if(x<=previous||x>4343||x<1)throw std::invalid_argument("NonTRAIN identity before Q");previous=x;const double y=rainNumber(line.substr(comma+1));const auto& forecast=candidate.at(x-1);const auto& s=forecast.projected;double error=s.inputVolume-s.outflowVolume-s.fastStorage-s.slowStorage;if(std::abs(error)>1e-8*std::max(1.,s.inputVolume))throw std::runtime_error("Water balance");output<<x<<','<<y<<','<<old.at(x-1).next_hour_mean<<','<<forecast.next<<','<<forecast.segment_age<<','<<error<<'\n';++n;}
 output.close();if(n!=2131||!output)throw std::runtime_error("TRAIN support/write");std::cout<<"PASS TRAIN-only rows="<<n<<" nofits noQassimilation\n";
 }catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
