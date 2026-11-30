#pragma once
// Research prototype only: five static parameters, explicit water ledger.
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace urban_soil {
struct Parameters {double fraction=.3,capacity=50,percolation_tau=120,fast_tau=.5,slow_tau=72;};
struct State {double soil=0,fast=0,slow=0;};
struct Result {State state;double discharge=0,et=0,residual=0;};
inline void nonnegative(double x){if(!std::isfinite(x)||x<0)throw std::invalid_argument("Nonfinite/negative water");}
inline void validate(const Parameters&p){
 if(!std::isfinite(p.fraction)||p.fraction<0||p.fraction>1)throw std::invalid_argument("Impervious fraction");
 for(double x:{p.capacity,p.percolation_tau,p.fast_tau,p.slow_tau})if(!std::isfinite(x)||x<=0)throw std::invalid_argument("Positive parameter required");
}
inline Result step(State s,const Parameters&p,double rain,double pet){
 validate(p);for(double x:{s.soil,s.fast,s.slow,rain,pet})nonnegative(x);
 if(s.soil>p.capacity)throw std::invalid_argument("Soil capacity");
 const double before=s.soil+s.fast+s.slow,total=before+rain;nonnegative(total);
 const double direct=p.fraction*rain,pervious=rain-direct,infiltration=std::min(pervious,p.capacity-s.soil);
 s.soil+=infiltration;double et=std::min(s.soil,(1-p.fraction)*pet);s.soil-=et;
 const double perc=s.soil*(-std::expm1(-1/p.percolation_tau));s.soil-=perc;
 s.fast+=direct+pervious-infiltration;s.slow+=perc;nonnegative(s.fast);nonnegative(s.slow);
 const double qf=s.fast*(-std::expm1(-1/p.fast_tau)),qs=s.slow*(-std::expm1(-1/p.slow_tau));s.fast-=qf;s.slow-=qs;
 const double q=qf+qs,residual=before+rain-et-q-s.soil-s.fast-s.slow;
 if(!std::isfinite(residual)||std::abs(residual)>2e-12*std::max(1.,total))throw std::runtime_error("Water ledger");
 return {s,q,et,residual};
}
}
