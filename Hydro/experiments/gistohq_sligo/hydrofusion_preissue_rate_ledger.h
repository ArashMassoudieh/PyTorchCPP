#pragma once
#include "hydrofusion_preissue_rain.h"
namespace hydrofusion {
// Development hypothesis: commit prior-issue rate-hold forcing, never origin Q.
// Instantaneous rates are persistence assumptions, NOT measured hourly totals.
struct PreissueLedgerForecast {double current=0,next=0;ReservoirLedger committed,projected;int64_t origin=0,segment_age=0,valid_seconds=0,release_seconds=0;};
inline std::map<int64_t,PreissueLedgerForecast> causalPreissueRateLedger(
 const std::vector<HourlyRow>& rows,const CausalPhysicsParams& params,const std::map<int64_t,PreissueRain>& rain){
 validateCausalPhysics(params);HourlyIndex checked(rows);(void)checked;
 for(const auto& row:rows)if(row.x>=kSealStartX-1)throw std::invalid_argument("Rate ledger requires presealed origins/targets");
 for(const auto& item:rain){const auto& v=item.second;const auto issue=kRainEpochSeconds+item.first*3600;
  if(item.first<0||item.first>=kSealStartX-1||v.origin!=item.first||v.valid!=issue-600||v.release<v.valid||v.release>issue)throw std::invalid_argument("Rate ledger availability identity");
  if(!std::isfinite(v.rate)||v.rate<0||!std::isfinite(v.coverage)||v.coverage<.75||v.coverage>1.000000000001)throw std::invalid_argument("Rate ledger value domain");}
 std::map<int64_t,PreissueLedgerForecast> out;ReservoirLedger state;int64_t previous=-2,start=-2;double priorRate=0,priorPet=0;
 for(const auto& row:rows){const auto x=static_cast<int64_t>(row.x);auto found=rain.find(x);
  if(!row.all_forcings_valid||found==rain.end()){state={};previous=-2;continue;}
  if(!std::isfinite(row.pet_mm_per_hour)||row.pet_mm_per_hour<0)throw std::invalid_argument("Rate ledger PET domain");
  double current=0;
  if(x!=previous+1){state={};start=x;}else current=stepCausalReservoirHourMean(state,std::max(0.,priorRate-priorPet),params);
  auto forecast=state;const double next=stepCausalReservoirHourMean(forecast,std::max(0.,found->second.rate-row.pet_mm_per_hour),params);
  out.emplace(x,PreissueLedgerForecast{current,next,state,forecast,x,x-start,found->second.valid,found->second.release});
  previous=x;priorRate=found->second.rate;priorPet=row.pet_mm_per_hour;
 }
 return out;
}
}
