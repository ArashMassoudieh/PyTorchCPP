#include "../../models/hydrofusion_forecast_core.h"
#include <iostream>
int main(){using namespace hydrofusion;torch::set_num_threads(2);int checks=0;auto require=[&](bool b){if(!b)throw std::runtime_error("physics-feature tensor check");++checks;};
 HydroRunConfig c;c.hidden_layers_csv="32";c.hydrofusion_reference_recipe="persistence_with_physics_context_v1";c.hydrofusion_context_recipe="anchored25";c.hydrofusion_preissue_rain_recipe="rate_hold_v1";c.hydrofusion_development_only=true;c.hydrofusion_objective="shared_log_flow_mse_v3";c.optimizer="adamw";c.weight_decay=0.;
 c.pinn_physics_profile="causal_valid_time_dry_v3";c.hydrofusion_preissue_rain_path="fabricated-unused";c.hydrofusion_preissue_rain_sha256=std::string(64,'a');c.hydrofusion_preissue_rain_provenance_sha256=std::string(64,'b');
 DatasetSplit split;split.originQ=torch::tensor({.123456789123,1.23456789123},torch::kFloat64).reshape({2,1});
 for(const auto& family:{"ffn_physical_forecast","lstm_physical_forecast"}){
 auto ref=selectedForecastReference(split,{}, {}, {},c,family,{},.5);require(torch::equal(ref,split.originQ));require(ref.scalar_type()==torch::kFloat64);require(ref.data_ptr()!=split.originQ.data_ptr());
 auto legacy=c;legacy.hydrofusion_reference_recipe="legacy_reference_v1";auto base=recipeTensor(legacy,family);auto recipe=recipeTensor(c,family);require(recipe.size(0)==base.size(0)+2);require(torch::equal(recipe.slice(0,0,base.size(0)),base));require(recipe[-2].item<double>()==13.&&recipe[-1].item<double>()==1.);require(forecastCheckpointFormat(c)=="hydrofusion-forecast-v11");}
 split.originQ[0][0]=std::numeric_limits<double>::quiet_NaN();bool rejected=false;try{selectedForecastReference(split,{},{},{},c,"ffn_physical_forecast",{},.5);}catch(const std::invalid_argument&){rejected=true;}require(rejected);
 std::cout<<"PASS "<<checks<<" actualTorch reference/recipe checks\n";
}
