#include "../../models/hydrofusion_forecast_core.h"
#include <iostream>
using namespace hydrofusion;
TensorScaler scaler(double scale){HydroScalerState s;s.method="standardize";s.shape={1,1};s.offset={0};s.scale={scale};TensorScaler result;result.importState(s);return result;}
double loss(const std::string& objective,double scale,double reference=1.){
 HydroRunConfig c;c.hydrofusion_objective=objective;c.hydrofusion_target_mode="log_residual";
 const double y=2.,prediction=2.1,qref=1.;
 auto ys=scaler(scale);auto p=torch::tensor({{(std::log1p(prediction)-std::log1p(reference))/scale}},torch::kFloat64);
 auto t=torch::tensor({{(std::log1p(y)-std::log1p(reference))/scale}},torch::kFloat64);
 return forecastObjective(c,p,t,ys,torch::tensor({{reference}},torch::kFloat64),torch::tensor({{y}},torch::kFloat64),qref,.3,.6).item<double>();
}
int main(){int n=0;auto check=[&](bool x){if(!x)throw std::runtime_error("Objective assertion failed");++n;};
 const double a=loss("shared_log_flow_mse_v3",.5),b=loss("shared_log_flow_mse_v3",2.);
 check(std::isfinite(a)&&a>0);check(std::abs(a-b)<1e-12);
 check(std::abs(a-loss("shared_log_flow_mse_v3",.5,.2))<1e-12);
 check(std::abs(loss("log_flow_mse_v2",.5)-loss("log_flow_mse_v2",2.))>1e-4);
 bool rejected=false;try{HydroRunConfig c;c.hydrofusion_objective="shared_log_flow_mse_v3";auto ys=scaler(1.);auto x=torch::ones({1,1},torch::kFloat64);forecastObjective(c,x,x,ys,x,x,1.,1.);}catch(const std::invalid_argument&){rejected=true;}check(rejected);
 for(double delta:{.2,-5.}){
  HydroRunConfig c;c.hydrofusion_objective="shared_log_flow_mse_v3";c.hydrofusion_target_mode="log_residual";auto ys=scaler(1.);
  auto predicted=torch::tensor({{delta}},torch::TensorOptions().dtype(torch::kFloat64).requires_grad(true));
  const double required=std::log(3.)-std::log(2.);auto target=torch::tensor({{required}},torch::kFloat64);
  auto objective=forecastObjective(c,predicted,target,ys,torch::tensor({{1.}},torch::kFloat64),torch::tensor({{2.}},torch::kFloat64),1.,.3,.6);objective.backward();
  const double raw=2.*std::exp(delta)-1.;const double expected=(delta-required)/(.6*.6)+(raw>=0?(raw-2.)*(raw+1.)/(.3*.3):0.);
  check(std::isfinite(predicted.grad().item<double>())&&std::abs(predicted.grad().item<double>()-expected)<1e-10);
 }
 std::cout<<"PASS "<<n<<" actual shared-log objective checks\n";
}
