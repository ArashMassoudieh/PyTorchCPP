#pragma once
#include "hydrofusion_log_residual.h"
namespace hydrofusion {
// Candidate objective normalizer: depends ONLY on eligible TRAIN observed Q,
// q_ref and declared support, never on physical reference or validation values.
// Numerical target scaling may remain arm-specific; loss normalization need not.
inline double sharedTrainingLogDischargeScale(const std::vector<int64_t>& origins,
    const std::vector<int64_t>& targets,const std::vector<double>& observed,
    const SplitCutoffs& cutoffs,double qref,int64_t history=24){
    validateSplitCutoffs(cutoffs);validateQRef(qref);
    if(history<2||history>168||origins.size()!=targets.size()||targets.size()!=observed.size()||targets.empty())
        throw std::invalid_argument("Invalid shared log-scale support.");
    int64_t previous=-1;
    for(size_t i=0;i<targets.size();++i){
        const auto x=targets[i],o=origins[i];
        if(o<history-1||o>=kSealStartX-1||x<0||x>=kSealStartX||x!=o+1||x<=previous)
            throw std::invalid_argument("Invalid shared log-scale identity.");
        const auto split=assignSampleSplit(o-history+1,x,cutoffs);
        if(!split||*split!=SplitPartition::Train)throw std::invalid_argument("Shared log scale requires TRAIN-only support.");
        previous=x;
    }
    double mean=0.,m2=0.;size_t n=0;
    for(double q:observed){
        const double z=zTransform(q,qref);++n;
        const double delta=z-mean;mean+=delta/static_cast<double>(n);m2+=delta*(z-mean);
    }
    const double scale=std::sqrt(std::max(0.,m2/static_cast<double>(n)));
    if(!std::isfinite(scale))throw std::overflow_error("Shared log-scale overflow.");
    return scale<1e-12?1.:scale;
}
} // namespace hydrofusion
