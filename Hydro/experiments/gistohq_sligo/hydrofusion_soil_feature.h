#pragma once
// Forecast v12 (persistence_with_soil_feature_v1): causal dual-clock soil/impervious features.
// Torch-free. The ledger logic is the verified native dual-clock candidate
// (fit_urban_soil_routing.cpp predictions(), bit-matched to the Python replay) with the five
// parameters FROZEN here, plus per-step components needed as network inputs.
// Causality: every value used at origin h comes from rows <= h and the rain snapshot of origin h.
// Unknown state stays unknown: a row/step whose inputs are missing yields NO feature (never a zero fill).
#include "hydrofusion_feature_builder.h"
#include "hydrofusion_preissue_rain.h"
#include "urban_soil_routing_core.h"
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

namespace hydrofusion {

// Frozen closed 2015 TRAIN calibration of the dual-clock candidate
// (results/dual_clock_soil_full_year_20261130_002/selected_parameters.json,
// sha256 recorded in soilFeatureSchema()). Never re-fit inside this recipe.
inline urban_soil::Parameters soilFeatureParameters(){
    return {0.17228157503076,61.77930144506244,919.1986380800543,2.3015891507309694,6.0};
}

struct SoilStepComponents {
    urban_soil::State state;
    double q_total=0,q_fast=0,q_slow=0,soil_fraction=0,fast_store=0;
};

// Same arithmetic as urban_soil::step, additionally exposing the two release components.
inline SoilStepComponents soilStepWithComponents(urban_soil::State s,const urban_soil::Parameters& p,double rain,double pet){
    urban_soil::validate(p);
    for(double x:{s.soil,s.fast,s.slow,rain,pet})urban_soil::nonnegative(x);
    if(s.soil>p.capacity)throw std::invalid_argument("Soil capacity");
    const double direct=p.fraction*rain,pervious=rain-direct,infiltration=std::min(pervious,p.capacity-s.soil);
    s.soil+=infiltration;const double et=std::min(s.soil,(1-p.fraction)*pet);s.soil-=et;
    const double perc=s.soil*(-std::expm1(-1/p.percolation_tau));s.soil-=perc;
    s.fast+=direct+pervious-infiltration;s.slow+=perc;urban_soil::nonnegative(s.fast);urban_soil::nonnegative(s.slow);
    const double qf=s.fast*(-std::expm1(-1/p.fast_tau)),qs=s.slow*(-std::expm1(-1/p.slow_tau));s.fast-=qf;s.slow-=qs;
    SoilStepComponents out;out.state=s;out.q_fast=qf;out.q_slow=qs;out.q_total=qf+qs;out.soil_fraction=s.soil/p.capacity;out.fast_store=s.fast;
    return out;
}

struct SoilFeatures {double q_total=0,q_fast=0,soil_fraction=0,fast_store=0;};

// rows must be contiguous native origins (x increasing by exactly 1). rain maps origin_x -> usable pre-issue snapshot.
// Returns features keyed by ORIGIN hour (forecast target is origin+1). Origins that cannot be computed are omitted.
inline std::map<int64_t,SoilFeatures> dualClockSoilFeatures(const std::vector<HourlyRow>& rows,
    const std::map<int64_t,PreissueRain>& rain,const urban_soil::Parameters& p){
    std::map<int64_t,SoilFeatures> out;
    urban_soil::State background;bool started=false;
    for(size_t index=0;index<rows.size();++index){
        const auto& r=rows[index];const int64_t origin=static_cast<int64_t>(r.x);
        if(index>0&&origin!=static_cast<int64_t>(rows[index-1].x)+1)throw std::invalid_argument("Soil feature rows must be contiguous.");
        if(r.background_rainfall_valid_end_x!=origin-24)throw std::invalid_argument("Background stream clock mismatch.");
        if(!r.background_forcings_valid){
            if(started)throw std::runtime_error("Missing continuous background forcing after initialization.");
            continue;
        }
        started=true;
        background=soilStepWithComponents(background,p,r.background_precipitation_mm_per_hour,r.pet_mm_per_hour).state;
        if(!r.all_forcings_valid||index<22)continue;
        auto copy=background;bool complete=true;
        for(size_t k=index-22;k<=index;++k){
            const auto& recent=rows[k];
            if(!recent.all_forcings_valid){complete=false;break;}
            if(recent.rainfall_valid_end_x!=r.background_rainfall_valid_end_x+static_cast<int64_t>(k-(index-22))+1||recent.rainfall_release_x>origin)
                throw std::runtime_error("Recent clock overlap/future.");
            copy=soilStepWithComponents(copy,p,recent.precipitation_mm_per_hour,recent.pet_mm_per_hour).state;
        }
        const auto found=rain.find(origin);
        if(!complete||found==rain.end())continue;
        copy=soilStepWithComponents(copy,p,0,r.pet_mm_per_hour).state;
        const auto result=soilStepWithComponents(copy,p,found->second.rate,r.pet_mm_per_hour);
        out.emplace(origin,SoilFeatures{result.q_total,result.q_fast,result.soil_fraction,result.fast_store});
    }
    return out;
}

inline std::string soilFeatureSchema(){
    const auto p=soilFeatureParameters();
    return "schema=hydrofusion_soil_feature_v1\nrecipe=persistence_with_soil_feature_v1\nmodel=urban_soil_routing_dual_clock_aorc_radar_v1\n"
           "parameters=impervious_fraction,soil_capacity_mm,percolation_tau_h,fast_tau_h,slow_tau_h\nfrozen_source=dual_clock_soil_full_year_20261130_002_selected_parameters_2015_TRAIN\n"
           "channels=log1p(q_total/qref),log1p(q_fast/qref),soil_fraction,log1p(fast_store_mm)\nunits_runoff=mm_per_hour\n"
           "background=continuous_AORC_24h_delay_never_reset\nrecent=23_released_radar_hours_on_issue_copy\nforecast_hour_rate=issue_minus_10min_held\n"
           "unknown_recent_or_snapshot=no_feature_no_zero_fill\nfrozen_parameters_decimal="+std::to_string(p.fraction)+","+std::to_string(p.capacity)+","+
           std::to_string(p.percolation_tau)+","+std::to_string(p.fast_tau)+","+std::to_string(p.slow_tau)+"\n";
}

inline std::vector<double> soilFeatureChannels(const SoilFeatures& f,double qref){
    if(!std::isfinite(qref)||qref<=0)throw std::invalid_argument("Soil feature q_ref must be positive.");
    return {std::log1p(f.q_total/qref),std::log1p(f.q_fast/qref),f.soil_fraction,std::log1p(f.fast_store)};
}

} // namespace hydrofusion
