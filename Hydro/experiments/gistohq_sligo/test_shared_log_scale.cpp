#include "hydrofusion_shared_log_scale.h"
#include <iostream>
using namespace hydrofusion;
int main(){int count=0;auto check=[&](bool x){if(!x)throw std::runtime_error("Shared scale test failed");++count;};auto rejects=[&](auto f){bool x=false;try{f();}catch(const std::exception&){x=true;}check(x);};
 const std::vector<int64_t> origins{30,31,32},targets{31,32,33};SplitCutoffs c{100,200,250};
 const double scale=sharedTrainingLogDischargeScale(origins,targets,{0.,1.,3.},c,1.);
 check(std::abs(scale-std::log(2.)*std::sqrt(2./3.))<1e-15);
 check(sharedTrainingLogDischargeScale(origins,targets,{1.,1.,1.},c,1.)==1.);
 rejects([&]{sharedTrainingLogDischargeScale(origins,{31,31,33},{0.,1.,3.},c,1.);});
 rejects([&]{sharedTrainingLogDischargeScale({198,199,200},{199,200,201},{0.,1.,3.},c,1.);});
 rejects([&]{sharedTrainingLogDischargeScale({77015},{77016},{std::numeric_limits<double>::quiet_NaN()},c,1.);});
 rejects([&]{sharedTrainingLogDischargeScale(origins,targets,{0.,-1.,3.},c,1.);});
 rejects([&]{sharedTrainingLogDischargeScale(origins,targets,{0.,1.,std::numeric_limits<double>::infinity()},c,1.);});
 rejects([&]{sharedTrainingLogDischargeScale(origins,targets,{0.,1.,3.},c,0.);});
 rejects([&]{sharedTrainingLogDischargeScale(origins,targets,{0.,1.},c,1.);});
 rejects([&]{sharedTrainingLogDischargeScale({}, {},{},c,1.);});
 std::cout<<"PASS "<<count<<" shared TRAIN log-scale checks\n";
}
