#include "hydrofusion_preissue_rate_ledger.h"
#include <iostream>
#include <functional>
using namespace hydrofusion;
int main(){int checks=0;auto require=[&](bool ok){if(!ok)throw std::runtime_error("check failed");++checks;};auto reject=[&](std::function<void()> f){bool failed=false;try{f();}catch(const std::exception&){failed=true;}require(failed);};
 std::vector<HourlyRow> rows;std::map<int64_t,PreissueRain> rain;
 for(int64_t x=0;x<10;++x){HourlyRow r;r.x=x;r.all_forcings_valid=true;r.pet_mm_per_hour=.1;rows.push_back(r);auto issue=kRainEpochSeconds+x*3600;rain.emplace(x,PreissueRain{x,issue-600,issue-500,1.,1.});}
 CausalPhysicsParams p{.2,.05,.7,1.};auto out=causalPreissueRateLedger(rows,p,rain);ReservoirLedger expected;double first=stepCausalReservoirHourMean(expected,.9,p);require(std::abs(out.at(0).next-first)<1e-12);require(std::abs(out.at(1).current-first)<1e-12);
 for(const auto& z:out){const auto&s=z.second.projected;require(std::abs(s.inputVolume-s.outflowVolume-s.fastStorage-s.slowStorage)<1e-10);}
 auto changed=rain;changed.at(8).rate=1000;auto future=causalPreissueRateLedger(rows,p,changed);require(future.at(7).next==out.at(7).next);
 auto missing=rain;missing.erase(4);auto gap=causalPreissueRateLedger(rows,p,missing);require(gap.count(4)==0&&gap.at(5).segment_age==0&&gap.at(5).committed.inputVolume==0);
 auto bad=rain;bad.at(3).release=kRainEpochSeconds+3*3600+1;reject([&]{causalPreissueRateLedger(rows,p,bad);});bad=rain;bad.at(3).rate=std::numeric_limits<double>::quiet_NaN();reject([&]{causalPreissueRateLedger(rows,p,bad);});auto sealed=rows;sealed.back().x=kSealStartX-1;reject([&]{causalPreissueRateLedger(sealed,p,rain);});
 auto mutated=rows;for(auto& r:mutated){r.observed_runoff_mm_per_hour=std::numeric_limits<double>::quiet_NaN();r.discharge_valid=false;}auto independent=causalPreissueRateLedger(mutated,p,rain);require(independent.at(9).next==out.at(9).next);
 std::cout<<"PASS "<<checks<<" causal rate-ledger checks (including water closure, Q independence, future availability, gaps)\n";
}
