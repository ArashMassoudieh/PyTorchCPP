#include "urban_soil_routing_core.h"
#include <cassert>
#include <limits>
#include <random>
#include <iostream>
int main(){
 using namespace urban_soil;Parameters p;State s;double input=0,out=0;
 std::mt19937 gen(42);std::uniform_real_distribution<double> uniform(0.,1.);
 for(int i=0;i<10000;++i){double rain=uniform(gen)<.15?uniform(gen)*40:0,pet=uniform(gen)*.2;auto r=step(s,p,rain,pet);s=r.state;input+=rain;out+=r.discharge+r.et;assert(s.soil>=0&&s.soil<=p.capacity&&s.fast>=0&&s.slow>=0);}
 assert(std::abs(input-out-s.soil-s.fast-s.slow)<1e-7);
 auto dry=step({},p,0,10);assert(dry.discharge==0&&dry.et==0);
 auto pulse=step({},Parameters{1,50,120,1,72},10,100);assert(std::abs(pulse.discharge-10*(-std::expm1(-1)))<1e-12);
 for(double bad:{-1.,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}){bool rejected=false;try{step({},p,bad,0);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);}
 bool rejected=false;try{step({51,0,0},p,0,0);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 std::cout<<"PASS 10000 water-ledger steps plus dry/pulse/domain checks\n";
}
