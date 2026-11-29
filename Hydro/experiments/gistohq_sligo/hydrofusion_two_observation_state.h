#pragma once
#include "hydrofusion_preissue_rain.h"
namespace hydrofusion {
// EXPERIMENTAL analysis variant, NOT the original free-running baseline.
// Infer two nonnegative stores at origin-2 from two already-observed hourly
// mean flows. The older rain hour is released native rainfall; the latest
// incomplete-rain hour uses the rate available ten minutes before origin.
// This is an explicit analysis-water reset, not continuous budget closure.
struct TwoObservationAnalysis {double nextMean=0,analysisWater=0,observationSse=0;ReservoirLedger ledger;};
inline TwoObservationAnalysis twoObservationStateAnalysis(const HourlyRow& row,const HourlyRow& previousRow,
 const PreissueRain& rain,const CausalPhysicsParams& p){
 validateCausalPhysics(p);
 const double previousObservedQ=previousRow.observed_runoff_mm_per_hour;
 if(!std::isfinite(row.x)||row.x<2||row.x!=std::floor(row.x)||row.x>=kSealStartX-1||!row.discharge_valid||!row.all_forcings_valid||row.rainfall_valid_end_x!=row.x-1||row.rainfall_release_x<row.rainfall_valid_end_x||row.rainfall_release_x>row.x||!std::isfinite(previousRow.x)||previousRow.x!=row.x-1||!previousRow.discharge_valid||!std::isfinite(row.observed_runoff_mm_per_hour)||row.observed_runoff_mm_per_hour<0||!std::isfinite(previousObservedQ)||previousObservedQ<0||!std::isfinite(row.precipitation_mm_per_hour)||row.precipitation_mm_per_hour<0||!std::isfinite(row.pet_mm_per_hour)||row.pet_mm_per_hour<0)throw std::invalid_argument("Invalid two-observation causal analysis input");
 const auto issue=kRainEpochSeconds+static_cast<int64_t>(row.x)*3600;
 if(rain.origin!=row.x||rain.valid!=issue-600||rain.release<rain.valid||rain.release>issue||!std::isfinite(rain.rate)||rain.rate<0||!std::isfinite(rain.coverage)||rain.coverage<.75||rain.coverage>1.000000000001)throw std::invalid_argument("Unavailable two-observation analysis rain");
 const double r1=std::max(0.,row.precipitation_mm_per_hour-row.pet_mm_per_hour),r2=std::max(0.,rain.rate-row.pet_mm_per_hour);
 const double a=-std::expm1(-p.fast),b=-std::expm1(-p.slow),c=std::exp(-p.fast)*a,d=std::exp(-p.slow)*b,det=a*d-b*c;
 if(!std::isfinite(det)||std::abs(det)<1e-12)throw std::invalid_argument("Unidentifiable two-store observation system");
 ReservoirLedger zero;const double q1=stepCausalReservoirHourMean(zero,r1,p),q2=stepCausalReservoirHourMean(zero,r2,p);
 const double y1=previousObservedQ-q1,y2=row.observed_runoff_mm_per_hour-q2;
 double best=std::numeric_limits<double>::infinity(),fast=0,slow=0;
 auto consider=[&](double f,double s){if(!std::isfinite(f)||!std::isfinite(s)||f<0||s<0)return;const double e1=a*f+b*s-y1,e2=c*f+d*s-y2,error=e1*e1+e2*e2;if(!std::isfinite(error))throw std::overflow_error("Analysis state objective overflow");if(error<best){best=error;fast=f;slow=s;}};
 consider(0,0);consider(std::max(0.,(a*y1+c*y2)/(a*a+c*c)),0);consider(0,std::max(0.,(b*y1+d*y2)/(b*b+d*d)));consider((y1*d-b*y2)/det,(a*y2-c*y1)/det);
 TwoObservationAnalysis out;out.analysisWater=fast+slow;if(!std::isfinite(out.analysisWater))throw std::overflow_error("Analysis initial water overflow");out.ledger.fastStorage=fast;out.ledger.slowStorage=slow;out.ledger.inputVolume=out.analysisWater;stepCausalReservoirHourMean(out.ledger,r1,p);stepCausalReservoirHourMean(out.ledger,r2,p);out.observationSse=best;out.nextMean=stepCausalReservoirHourMean(out.ledger,r2,p);return out;
}
}
