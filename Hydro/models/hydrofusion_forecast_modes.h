#pragma once
#include <string>
#include "hydro_run_types.h"
namespace hydrofusion {
inline bool isExtendedForecast(const std::string& name){return name=="ffn_causal_forecast"||name=="lstm_hydrofusion"||name=="pinn_causal_forecast"||name=="ffn_physical_forecast"||name=="lstm_physical_forecast";}
inline bool isPhysicalForecast(const std::string& name){return isExtendedForecast(name)&&name!="lstm_hydrofusion"&&name!="ffn_causal_forecast";}
inline bool isRecurrentForecast(const std::string& name){return name=="lstm_hydrofusion"||name=="lstm_physical_forecast";}
inline bool forecastRecipeV12(const HydroRunConfig& c){return c.hydrofusion_reference_recipe=="persistence_with_soil_feature_v1";}
inline bool forecastRecipeV11(const HydroRunConfig& c){return c.hydrofusion_reference_recipe=="persistence_with_physics_context_v1";}
inline bool forecastRecipeV10(const HydroRunConfig& c){return c.hydrofusion_hidden_dropout!=0.;}
inline bool forecastRecipeV9(const HydroRunConfig& c){return c.hydrofusion_reference_recipe=="reliability_anchor_v1";}
inline bool forecastRecipeV8(const HydroRunConfig& c){return c.optimizer=="adamw";}
inline bool forecastRecipeV7(const HydroRunConfig& c){return c.hydrofusion_objective=="shared_log_flow_mse_v3";}
inline bool forecastUsesFlowObjective(const HydroRunConfig& c){return c.hydrofusion_objective=="log_flow_mse_v2"||forecastRecipeV7(c);}
inline bool forecastRecipeV6(const HydroRunConfig& c){return c.hydrofusion_reference_recipe!="legacy_reference_v1";}
inline bool forecastRecipeV5(const HydroRunConfig& c){return c.hydrofusion_preissue_rain_recipe!="disabled";}
inline int forecastChannels(const HydroRunConfig& c){return (c.hydrofusion_context_recipe!="legacy20"?25:20)+(forecastRecipeV5(c)?1:0)+(forecastRecipeV12(c)?4:0);}
inline bool forecastRecipeV4(const HydroRunConfig& c){return c.hydrofusion_context_recipe!="legacy20";}
inline bool forecastRecipeV2(const HydroRunConfig& c){return c.pinn_physics_profile=="causal_two_reservoir_mean_v2"||c.hydrofusion_objective!="log_mse_v1"||c.hydrofusion_ffn_activation!="tanh";}
inline bool forecastRecipeV3(const HydroRunConfig& c){return c.pinn_physics_profile=="causal_valid_time_dry_v3";}
inline std::string forecastCheckpointFormat(const HydroRunConfig& c){return forecastRecipeV12(c)?"hydrofusion-forecast-v12":forecastRecipeV11(c)?"hydrofusion-forecast-v11":forecastRecipeV10(c)?"hydrofusion-forecast-v10":forecastRecipeV9(c)?"hydrofusion-forecast-v9":forecastRecipeV8(c)?"hydrofusion-forecast-v8":forecastRecipeV7(c)?"hydrofusion-forecast-v7":forecastRecipeV6(c)?"hydrofusion-forecast-v6":forecastRecipeV5(c)?"hydrofusion-forecast-v5":forecastRecipeV4(c)?"hydrofusion-forecast-v4":forecastRecipeV3(c)?"hydrofusion-forecast-v3":forecastRecipeV2(c)?"hydrofusion-forecast-v2":"hydrofusion-forecast-v1";}
}
