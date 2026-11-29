#pragma once
#include "hydrofusion_discharge_state_forecast.h"
namespace hydrofusion {
// Candidate reference-only treatment. No change to neural input channels,
// physical context state, scaler recipe or default forecasting behavior.
// Only the requested causal origin Q/PET and already-released rain are read.
inline std::vector<double> observedStateReferences(
    const std::vector<HourlyRow>& rows,const std::map<int64_t,PreissueRain>& rain,
    const std::vector<int64_t>& origins,const CausalPhysicsParams& params) {
    validateCausalPhysics(params);
    HourlyIndex checked(rows);(void)checked;
    std::map<int64_t,const HourlyRow*> byOrigin;
    for(const auto& row:rows){
        if(row.x>=kSealStartX-1)throw std::invalid_argument("Reference input requires presealed origins/targets.");
        byOrigin.emplace(static_cast<int64_t>(row.x),&row);
    }
    std::set<int64_t> unique;
    // Validate requested support before touching any Q/PET/rain values.
    for(auto origin:origins){
        if(origin<0||origin>=kSealStartX-1||!unique.insert(origin).second||
           byOrigin.count(origin)!=1||rain.count(origin)!=1)
            throw std::invalid_argument("Observed-state reference support missing/duplicated/outside seal.");
    }
    if(origins.empty())throw std::invalid_argument("Empty observed-state reference support.");
    std::vector<double> result;result.reserve(origins.size());
    for(auto origin:origins)result.push_back(dischargeStateForecast(*byOrigin.at(origin),rain.at(origin),params).mean);
    return result;
}
} // namespace hydrofusion
