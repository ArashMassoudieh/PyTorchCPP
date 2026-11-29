#include "hydrofusion_reference_recipe.h"
#include "hydrofusion_synthetic_fixture.h"
#include <iostream>
using namespace hydrofusion;
int main(){
 int n=0;auto check=[&](bool b){if(!b)throw std::runtime_error("Reference check failed");++n;};
 auto reject=[&](auto f){bool b=false;try{f();}catch(const std::exception&){b=true;}check(b);};
 auto rows=buildSyntheticFixture(99);const int64_t o=70,issue=kRainEpochSeconds+o*3600;
 std::map<int64_t,PreissueRain> rain{{o,{o,issue-600,issue-500,.5,1.}}};
 CausalPhysicsParams p{.1,.05,.7,1.};
 auto value=observedStateReferences(rows,rain,{o},p);check(value.size()==1);
 check(value[0]==dischargeStateForecast(rows[o],rain.at(o),p).mean);
 auto future=rows;for(auto& r:future)if(r.x>o){r.observed_runoff_mm_per_hour*=100;r.pet_mm_per_hour*=100;r.precipitation_mm_per_hour*=100;}
 check(observedStateReferences(future,rain,{o},p)==value);
 future=rows;future[o].observed_runoff_mm_per_hour*=2;check(observedStateReferences(future,rain,{o},p)[0]>value[0]);
 reject([&]{observedStateReferences(rows,rain,{o,o},p);});
 reject([&]{observedStateReferences(rows,rain,{o+1},p);});
 reject([&]{observedStateReferences(rows,rain,{},p);});
 auto late=rain;late[o].release=issue+1;reject([&]{observedStateReferences(rows,late,{o},p);});
 future=rows;future[o].observed_runoff_mm_per_hour=std::numeric_limits<double>::quiet_NaN();reject([&]{observedStateReferences(future,rain,{o},p);});
 future=rows;future.back().x=kSealStartX;reject([&]{observedStateReferences(future,rain,{o},p);});
 reject([&]{observedStateReferences(rows,rain,{kSealStartX-1},p);});
 check(!observedStateReferenceRecipe("legacy_reference_v1"));
 check(observedStateReferenceRecipe("observed_state_trainselected_v1"));
 reject([&]{observedStateReferenceRecipe("unknown");});
 validateReferenceRecipe("observed_state_trainselected_v1","ffn_physical_forecast","anchored25","rate_hold_v1",true);++n;
 reject([&]{validateReferenceRecipe("observed_state_trainselected_v1","ffn_causal_forecast","anchored25","rate_hold_v1",true);});
 reject([&]{validateReferenceRecipe("observed_state_trainselected_v1","ffn_physical_forecast","anchored25","rate_hold_v1",false);});
 reject([&]{validateReferenceRecipe("observed_state_trainselected_v1","ffn_physical_forecast","anchored25","zero_channel_v1",true);});
 std::cout<<"PASS "<<n<<" reference-only candidate checks\n";
}
