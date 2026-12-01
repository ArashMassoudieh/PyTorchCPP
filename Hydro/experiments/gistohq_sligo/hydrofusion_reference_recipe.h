#pragma once
#include "hydrofusion_observed_state_reference.h"
#include "hydrofusion_reliability_reference.h"
#include "hydrofusion_soil_feature.h"
#include <string>
namespace hydrofusion {
inline bool observedStateReferenceRecipe(const std::string& recipe){
    if(recipe=="legacy_reference_v1"||recipe=="reliability_anchor_v1"||recipe=="persistence_with_physics_context_v1"||recipe=="persistence_with_soil_feature_v1")return false;
    if(recipe=="observed_state_trainselected_v1")return true;
    throw std::invalid_argument("Unknown forecast reference recipe.");
}
inline void validateReferenceRecipe(const std::string& recipe,const std::string& approach,
    const std::string& context,const std::string& rain,bool developmentOnly){
    observedStateReferenceRecipe(recipe); // reject unknown names
    if(recipe=="legacy_reference_v1")return;
    if((approach!="ffn_physical_forecast"&&approach!="lstm_physical_forecast")||
       (context!="anchored25" && !(recipe=="reliability_anchor_v1"&&context=="zero25"))||rain!="rate_hold_v1"||!developmentOnly)
        throw std::invalid_argument("Observed-state reference requires physical neural family, anchored context and development-only bound held rain.");
}
inline CausalPhysicsParams observedStateReferenceParameters(){
    // Frozen prior TRAIN-only 27-shape selection, not optimized on validation.
    // This reference recipe does NOT change existing physical-context inputs.
    return {.1,.05,.7,1.};
}
inline std::string observedStateReferenceSchema(){
    return "schema=hydrofusion_reference_v1\nrecipe=observed_state_trainselected_v1\n"
           "fast_rate_per_hour=0.1\nslow_rate_per_hour=0.05\nfast_fraction=0.7\nrain_gain=1\n"
           "origin_discharge_latency=idealized_zero\nstate_reset=each_forecast_origin\n"
           "physical_context_inputs=unchanged\nno_continuous_water_budget_claim=true\n"
           "selection_source=hydrofusion_discharge_state_screen_20261124_TRAIN_only\nselection_sha256=36026c1011af6c49925ebc113074edcea41bb35157149b10f5c7fdd4e374fc33\n";
}
inline std::string referenceRecipeSchema(const std::string& recipe){
    if(recipe=="observed_state_trainselected_v1")return observedStateReferenceSchema();
    if(recipe=="reliability_anchor_v1")return "schema=hydrofusion_reference_v2\nrecipe=reliability_anchor_v1\nweight=(qref+min(origin_q,current_physical))/(qref+max(origin_q,current_physical))\nreference=max(0,origin_q+weight*(next_physical-current_physical))\nqref=training_only_positive_target_median\norigin_discharge_latency=idealized_zero\nphysical_context_inputs=unchanged\nno_continuous_water_budget_claim=true\n";
    if(recipe=="persistence_with_physics_context_v1")return "schema=hydrofusion_reference_v3\nrecipe=persistence_with_physics_context_v1\nmethod_variant=physics_feature_hybrid\nreference=exact_origin_discharge\nphysical_context_inputs=anchored25_unchanged\nqref=training_only_positive_target_median\norigin_discharge_latency=idealized_zero\nno_continuous_water_budget_claim=true\n";
    if(recipe=="persistence_with_soil_feature_v1")return "schema=hydrofusion_reference_v4\nrecipe=persistence_with_soil_feature_v1\nmethod_variant=soil_feature_hybrid\nreference=exact_origin_discharge\nphysical_context_inputs=anchored25_unchanged\n"+soilFeatureSchema();
    throw std::invalid_argument("Reference schema requires an explicit nonlegacy recipe.");
}
} // namespace hydrofusion
