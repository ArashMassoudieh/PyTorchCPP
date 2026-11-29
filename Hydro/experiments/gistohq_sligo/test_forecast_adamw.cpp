#include "../../models/hydrofusion_forecast_core.h"
#include <torch/optim/adamw.h>
#include <iostream>
using namespace hydrofusion;
int main(){int n=0;auto check=[&](bool ok){if(!ok)throw std::runtime_error("AdamW assertion failed");++n;};
 HydroRunConfig original;original.hidden_layers_csv="16";const auto oldRecipe=recipeTensor(original,"ffn_physical_forecast");check(forecastCheckpointFormat(original)=="hydrofusion-forecast-v1");
 auto c=original;c.optimizer="adamw";c.weight_decay=.1;const auto regularized=recipeTensor(c,"ffn_physical_forecast");
 check(forecastCheckpointFormat(c)=="hydrofusion-forecast-v8");check(torch::equal(oldRecipe,regularized.slice(0,0,oldRecipe.numel())));check(regularized[-1].item<double>()==.1);
 auto changed=c;changed.weight_decay=.2;check(!torch::equal(recipeTensor(changed,"ffn_physical_forecast"),regularized));check(torch::equal(recipeTensor(original,"ffn_physical_forecast"),oldRecipe));
 for(double bad:{-1.,std::numeric_limits<double>::quiet_NaN(),std::numeric_limits<double>::infinity()}){auto invalid=c;invalid.weight_decay=bad;bool rejected=false;try{recipeTensor(invalid,"ffn_physical_forecast");}catch(const std::invalid_argument&){rejected=true;}check(rejected);}
 for(double decay:{0.,.1}){auto p=torch::ones({1},torch::TensorOptions().dtype(torch::kFloat64).requires_grad(true));torch::optim::AdamW optimizer({p},torch::optim::AdamWOptions(.01).weight_decay(decay));(p*0).sum().backward();optimizer.step();check(std::abs(p.item<double>()-(1.-.01*decay))<1e-14);}
 std::cout<<"PASS "<<n<<" AdamW decay and recipe checks\n";
}
