#pragma once
#include "hydrofusion_context_recipe.h"
namespace hydrofusion {
// New causal-reference hypothesis, not a fitted gate or state assimilation.
// Downweight the physical increment when its current-hour flow disagrees with
// the already-observed origin-hour flow. qref MUST be frozen from TRAIN only.
// No target observation or future forcing is an argument to this function.
struct ReliabilityReference {double value=0,weight=0;};
inline ReliabilityReference reliabilityAnchoredReference(double originQ,double qref,const CausalPhysicalOriginContext& c){
 validateQRef(qref);
 if(!std::isfinite(originQ)||originQ<0||c.origin_x<0||c.origin_x>=kSealStartX-1||c.rainfall_valid_end_x<0||c.rainfall_valid_end_x>c.rainfall_release_x||c.rainfall_release_x>c.origin_x||c.origin_x-c.rainfall_valid_end_x>168||c.segment_age_hours<0||c.segment_age_hours>c.origin_x||!std::isfinite(c.current_hour_mean)||c.current_hour_mean<0||!std::isfinite(c.next_hour_mean)||c.next_hour_mean<0)throw std::invalid_argument("Invalid reliability reference input");
 // Ratio form equals exp(-abs(log1p(Qorigin/qref)-log1p(Qmodel/qref))).
 // Normalize the sums to prevent inf/inf for finite but enormous inputs.
 const double scale=std::max(qref,std::max(originQ,c.current_hour_mean));
 const double w=(qref/scale+std::min(originQ,c.current_hour_mean)/scale)/(qref/scale+std::max(originQ,c.current_hour_mean)/scale);
 const double raw=originQ+w*(c.next_hour_mean-c.current_hour_mean);
 if(!std::isfinite(w)||w<0||w>1||!std::isfinite(raw))throw std::overflow_error("Reliability reference overflow");
 return {std::max(0.,raw),w};
}
}
