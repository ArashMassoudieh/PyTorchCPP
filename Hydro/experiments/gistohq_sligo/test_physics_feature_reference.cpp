#include "hydrofusion_reference_recipe.h"
#include <iostream>
int main(){using namespace hydrofusion;int checks=0;auto test=[&](bool v){if(!v)throw std::runtime_error("physics feature contract");++checks;};
 const std::string recipe="persistence_with_physics_context_v1";
 for(const auto& family:{"ffn_physical_forecast","lstm_physical_forecast"}){validateReferenceRecipe(recipe,family,"anchored25","rate_hold_v1",true);++checks;}
 test(!observedStateReferenceRecipe(recipe));test(referenceRecipeSchema(recipe).find("reference=exact_origin_discharge")!=std::string::npos);
 for(int i=0;i<4;++i){bool rejected=false;try{validateReferenceRecipe(recipe,i==0?"pinn_causal_forecast":"ffn_physical_forecast",i==1?"zero25":"anchored25",i==2?"disabled":"rate_hold_v1",i!=3);}catch(const std::invalid_argument&){rejected=true;}test(rejected);}
 std::cout<<"PASS "<<checks<<" physics-feature contract checks\n";
}
