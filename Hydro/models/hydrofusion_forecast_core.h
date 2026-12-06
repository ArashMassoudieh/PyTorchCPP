#pragma once
#include "hydro_run_types.h"
#include "../experiments/gistohq_sligo/hydrofusion_shared_log_scale.h"
#include <limits>
#include "../experiments/gistohq_sligo/hydrofusion_reference_recipe.h"
#include "../experiments/gistohq_sligo/hydrofusion_soil_feature.h"
#include "hydrofusion_checkpoint_policy.h"
#include "hydrofusion_training_order.h"
#include "hydrofusion_forecast_modes.h"
#include "hydrofusion_preissue_rain_runtime.h"
#include "hydro_lstm_module.h"
#include "../experiments/gistohq_sligo/hydrofusion_sequence_assembly.h"
#include "../experiments/gistohq_sligo/hydrofusion_causal_physics.h"
#include "../dataset/tensor_scaler.h"
#include <sstream>
#include "../experiments/gistohq_sligo/hydrofusion_context_recipe.h"

namespace hydrofusion {
inline int forecastHidden(const HydroRunConfig& c){
    size_t used=0;int hidden=std::stoi(c.hidden_layers_csv,&used);
    if(used!=c.hidden_layers_csv.size()||hidden<1||hidden>256)throw std::invalid_argument("Forecast prototype requires one hidden width in [1,256].");
    return hidden;
}
// Multi-layer forecast networks (depth 2..4): hidden_layers_csv="w1,w2,...". A single width is the legacy network and every
// legacy call/recipe is unchanged. Deeper networks are allowed only for development-only neural rain recipes (validateForecastConfig).
inline std::vector<int> forecastWidths(const HydroRunConfig& c){
    std::vector<int> widths;std::istringstream in(c.hidden_layers_csv);std::string token;
    while(std::getline(in,token,',')){
        size_t used=0;int w=0;
        try{w=std::stoi(token,&used);}catch(...){throw std::invalid_argument("Forecast hidden widths must be integers.");}
        if(used!=token.size()||w<1||w>256)throw std::invalid_argument("Forecast hidden width must be in [1,256].");
        widths.push_back(w);
    }
    if(widths.empty()||widths.size()>4||c.hidden_layers_csv.back()==',')throw std::invalid_argument("Forecast prototype supports 1 to 4 hidden layers.");
    return widths;
}
inline CausalPhysicsParams forecastPhysics(const HydroRunConfig& c){return {c.storage_coeff,c.lambda_decay,c.runoff_coeff,c.forcing_gain};}
inline std::map<int64_t,double> forecastPhysicalSeries(const std::vector<HourlyRow>& rows,const HydroRunConfig& c){
    if(c.pinn_physics_profile=="causal_two_reservoir_v1")return causalPhysicalForecasts(rows,forecastPhysics(c));
    if(c.pinn_physics_profile=="causal_two_reservoir_mean_v2")return causalPhysicalHourlyMeans(rows,forecastPhysics(c));
    if(c.pinn_physics_profile=="causal_valid_time_dry_v3")return causalPhysicalValidTimeDryForecasts(rows,forecastPhysics(c));
    throw std::invalid_argument("Unknown causal physical profile.");
}
inline TargetMode forecastTargetMode(const HydroRunConfig& c){
    if(c.hydrofusion_target_mode=="log_residual")return TargetMode::LogResidual;
    if(c.hydrofusion_target_mode=="direct_log_q")return TargetMode::DirectLogQ;
    throw std::invalid_argument("Unknown forecast target mode.");
}
inline void validateForecastConfig(const HydroRunConfig& c,const std::string& name){
    if(!std::isfinite(c.hydrofusion_hidden_dropout)||c.hydrofusion_hidden_dropout<0||c.hydrofusion_hidden_dropout>.8)throw std::invalid_argument("Invalid forecast hidden dropout.");
    if(forecastRecipeV10(c)&&(!c.hydrofusion_development_only||!forecastRecipeV5(c)||name=="pinn_causal_forecast"))throw std::invalid_argument("Hidden dropout requires development-only neural rain recipe.");
    validateForecastCheckpointPolicy(c.hydrofusion_checkpoint_selection);
    if(c.shuffle_training&&(name=="pinn_causal_forecast"||c.random_seed<0))throw std::invalid_argument("Seeded window order requires a neural forecast and nonnegative seed.");
    if(name=="pinn_causal_forecast"&&c.hydrofusion_checkpoint_selection!="best_validation_v1")throw std::invalid_argument("Fixed checkpoint selection requires a neural forecast.");
    const bool native=!c.hydrofusion_native_manifest_path.empty() && c.hydrofusion_native_manifest_sha256.size()==64;
    if(!isExtendedForecast(name)||c.use_hydro_package||c.use_csv_data||
       (c.hydrofusion_synthetic_verification==native) ||
       (!native && (!c.hydrofusion_native_manifest_path.empty()||!c.hydrofusion_native_manifest_sha256.empty())))
        throw std::invalid_argument("Extended forecasts require explicit synthetic verification OR a pinned prepared native manifest, and reject legacy package/CSV training.");
    validateSplitCutoffs({c.train_end_x,c.validation_end_x,c.test_end_x});forecastTargetMode(c);
    validateReferenceRecipe(c.hydrofusion_reference_recipe,name,c.hydrofusion_context_recipe,c.hydrofusion_preissue_rain_recipe,c.hydrofusion_development_only);
    if(forecastRecipeV12(c)&&(c.hydrofusion_synthetic_verification||c.hydrofusion_context_recipe!="anchored25"))throw std::invalid_argument("Soil-feature recipe requires a pinned native v4 package and anchored25 context.");
    const bool context=forecastRecipeV4(c);validateRainConfig(c);
    if(!std::isfinite(c.weight_decay)||c.weight_decay<0)throw std::invalid_argument("Invalid forecast weight decay.");
    if(forecastRecipeV8(c)&&(!forecastRecipeV5(c)||!c.hydrofusion_development_only||name=="pinn_causal_forecast"))throw std::invalid_argument("AdamW forecast requires development-only neural rain recipe.");
    if(forecastRecipeV7(c)&&(!forecastRecipeV5(c)||!c.hydrofusion_development_only||name=="pinn_causal_forecast"))throw std::invalid_argument("Shared-log objective requires a development-only neural rain recipe.");
    if(c.hydrofusion_development_only&&!context&&!forecastRecipeV5(c))throw std::invalid_argument("Development-only scope requires explicit v4 recipe.");
    if(context){
        if(!validContextRecipe(c.hydrofusion_context_recipe)||name=="pinn_causal_forecast"||!forecastRecipeV3(c)||c.hydrofusion_target_mode!="log_residual")throw std::invalid_argument("Context recipes require neural valid-time physical profile and log-residual target.");
        validateCausalPhysics(forecastPhysics(c));
        if(c.pinn_initial_flow!=0||c.physics_dt!=1)throw std::invalid_argument("Physical context uses zero initial flow and hourly dt.");
        parseForecastHistory(c.hydrofusion_history_hours,c.lstm_sequence_length);
        if(isRecurrentForecast(name)&&c.hydrofusion_history_hours!="0")throw std::invalid_argument("LSTM uses sequence length, not FFN sparse history.");
    }else if(c.hydrofusion_history_hours!="0")throw std::invalid_argument("History selection requires explicit v4 context recipe.");
    if(c.use_time_lagged_ffn||c.input_lags_csv!="1")throw std::invalid_argument("Legacy FFN lag settings do not apply to forecast recipes; use hydrofusion_history_hours.");
    if((!context&&c.lstm_sequence_length!=24)||c.activation!="tanh"||c.normalization!="standardize"||(c.optimizer!="adam"&&!forecastRecipeV8(c))||
       (!forecastRecipeV8(c)&&c.weight_decay!=0)||c.physics_weight!=0||c.epochs<1||c.batch_size<1||!std::isfinite(c.learning_rate)||c.learning_rate<=0)
        throw std::invalid_argument("Forecast prototype requires 24 steps, tanh, standardize, Adam and positive training settings.");
    {const auto widths=forecastWidths(c);
     if(widths.size()>1&&(!c.hydrofusion_development_only||!forecastRecipeV5(c)||name=="pinn_causal_forecast"||(isRecurrentForecast(name)&&std::any_of(widths.begin(),widths.end(),[&](int w){return w!=widths.front();}))))
        throw std::invalid_argument("Multi-layer forecast requires a development-only neural rain recipe; stacked LSTM layers need equal widths.");}
    if(c.hydrofusion_objective!="log_mse_v1"&&!forecastUsesFlowObjective(c))throw std::invalid_argument("Unknown forecast objective.");
    if(c.hydrofusion_ffn_activation!="tanh"&&c.hydrofusion_ffn_activation!="silu")throw std::invalid_argument("Unknown forecast FFN activation.");
    if((isRecurrentForecast(name)||name=="pinn_causal_forecast")&&c.hydrofusion_ffn_activation!="tanh")throw std::invalid_argument("SiLU option requires a forecast FFN.");
    if(name=="pinn_causal_forecast"&&c.hydrofusion_objective!="log_mse_v1")throw std::invalid_argument("Physical-only reference has no learned objective.");
    if(!context&&!forecastRecipeV5(c)&&!isPhysicalForecast(name)&&(c.pinn_physics_profile=="causal_two_reservoir_mean_v2"||forecastRecipeV3(c)))throw std::invalid_argument("Hourly-mean profile requires a physical forecast.");
    if(c.data_weight!=1||c.lstm_bias_weight!=0||c.shared_scale_volume_weight!=0||c.lstm_bias_weight_adaptive||
       c.physical_error_weight!=0||c.high_flow_loss_weight!=0||c.lstm_dropout!=0||
       c.use_mrms_spatial_cv_feature||c.multiscale_daily_history_days!=0||c.multiscale_matched_control||c.pinn_flow_exponent!=0)
        throw std::invalid_argument("Forecast recipe does not support extra objectives, nonlinear routing, dropout, MRMS CV or multiscale branches.");
    if(isPhysicalForecast(name)){
        validateCausalPhysics(forecastPhysics(c));
        if((c.pinn_physics_profile!="causal_two_reservoir_v1"&&c.pinn_physics_profile!="causal_two_reservoir_mean_v2"&&!forecastRecipeV3(c))||c.pinn_initial_flow!=0||c.physics_dt!=1||c.hydrofusion_target_mode!="log_residual")
            throw std::invalid_argument("Physical forecast requires an explicit versioned causal profile, zero initial flow, hourly dt and log_residual correction.");
    }
}
struct ForecastNetImpl:torch::nn::Module {
    bool recurrent;bool siluActivation;bool deep=false;double hiddenDropout;int channels;std::vector<int64_t> history;HydroLSTM lstm{nullptr};torch::nn::Sequential ffn;
    ForecastNetImpl(bool sequence,int hidden,bool silu=false,int width=20,std::vector<int64_t> offsets={0},double dropout=0.):ForecastNetImpl(sequence,std::vector<int>{hidden},silu,width,std::move(offsets),dropout){}
    ForecastNetImpl(bool sequence,const std::vector<int>& widths,bool silu,int width,std::vector<int64_t> offsets,double dropout):recurrent(sequence),siluActivation(silu),hiddenDropout(dropout),channels(width),history(std::move(offsets)){
        if(widths.empty()||widths.size()>4)throw std::invalid_argument("Invalid forecast depth.");
        const int hidden=widths.front();deep=widths.size()>1;
        if(!std::isfinite(dropout)||dropout<0||dropout>.8)throw std::invalid_argument("Invalid hidden dropout probability.");
        if((width!=20&&width!=21&&width!=25&&width!=26&&width!=30)||history.empty())throw std::invalid_argument("Invalid forecast network layout.");
        if(sequence&&silu)throw std::invalid_argument("FFN activation cannot change LSTM semantics.");
        if(sequence){
            if(deep){for(int w:widths)if(w!=hidden)throw std::invalid_argument("Stacked LSTM layers need equal widths.");lstm=HydroLSTM(width,hidden,1,static_cast<int64_t>(widths.size()),dropout);}
            else lstm=HydroLSTM(width,hidden,1,1);
            register_module("lstm",lstm);
        }
        else if(deep){
            // Depth screen (user-approved 2026-12-05): Linear-act-[dropout] blocks, then a linear head.
            int in=width*static_cast<int>(history.size());
            for(int w:widths){
                ffn->push_back(torch::nn::Linear(in,w));
                if(silu)ffn->push_back(torch::nn::SiLU());else ffn->push_back(torch::nn::Tanh());
                if(dropout>0)ffn->push_back(torch::nn::Dropout(dropout));
                in=w;
            }
            ffn->push_back(torch::nn::Linear(in,1));
            register_module("ffn",ffn);
        }
        else{
            if(silu)ffn=torch::nn::Sequential(torch::nn::Linear(width*static_cast<int>(history.size()),hidden),torch::nn::SiLU(),torch::nn::Linear(hidden,1));
            else ffn=torch::nn::Sequential(torch::nn::Linear(width*static_cast<int>(history.size()),hidden),torch::nn::Tanh(),torch::nn::Linear(hidden,1));
            register_module("ffn",ffn);
        }
    }
    torch::Tensor forwardFfn(const torch::Tensor& x){
        if(hiddenDropout==0||deep)return ffn->forward(x);
        auto hidden=ffn->at<torch::nn::LinearImpl>(0).forward(x);
        hidden=siluActivation?torch::silu(hidden):torch::tanh(hidden);
        return ffn->at<torch::nn::LinearImpl>(2).forward(torch::dropout(hidden,hiddenDropout,is_training()));
    }
    torch::Tensor forward(const torch::Tensor& x){
        if(x.dim()!=3||x.size(2)!=channels)throw std::invalid_argument("Forecast feature shape mismatch.");
        if(recurrent){
            if(hiddenDropout==0)return lstm->forward(x);
            auto output=std::get<0>(lstm->lstm->forward(x));
            return lstm->fc->forward(torch::dropout(output.select(1,output.size(1)-1),hiddenDropout,is_training()));
        }
        if(history.size()==1&&history[0]==0)return forwardFfn(x.select(1,x.size(1)-1));
        std::vector<torch::Tensor> values;
        for(auto h:history){if(h<0||h>=x.size(1))throw std::invalid_argument("Incomplete FFN history.");values.push_back(x.select(1,x.size(1)-1-h));}
        return forwardFfn(torch::cat(values,1));
    }
};
TORCH_MODULE(ForecastNet);
inline torch::Tensor forecastReference(const DatasetSplit& split,const std::map<int64_t,double>& physics,bool physical){
    if(!physical)return split.originQ;
    std::vector<double> q;for(auto x:split.originX){auto found=physics.find(x);if(found==physics.end())throw std::invalid_argument("Physical context missing.");q.push_back(found->second);}
    return torch::tensor(q,torch::kFloat64).reshape({-1,1});
}
inline void addForecastContext(DatasetSplit& split,const std::map<int64_t,CausalPhysicalOriginContext>& contexts,
    const HydroRunConfig& c,double qref){
    if(!forecastRecipeV4(c))return;
    if(split.x.dim()!=3||split.x.size(2)!=20||split.x.size(0)!=static_cast<int64_t>(split.originX.size()))throw std::invalid_argument("Context assembly shape mismatch.");
    std::vector<double> added;
    for(size_t n=0;n<split.originX.size();++n)for(int64_t t=0;t<split.x.size(1);++t){
        const auto h=split.originX[n]-split.x.size(1)+1+t;const auto found=contexts.find(h);
        if(found==contexts.end()||found->second.origin_x!=h)throw std::invalid_argument("Missing physical context identity.");
        auto fields=physicalContextChannels(split.x[n][t][0].item<double>(),qref,found->second,c.hydrofusion_context_recipe);
        added.insert(added.end(),fields.begin(),fields.end());
    }
    auto extra=torch::tensor(added,torch::kFloat64).to(torch::kFloat32).reshape({split.x.size(0),split.x.size(1),5});
    if(!torch::isfinite(extra).all().item<bool>())throw std::overflow_error("Context feature float32 overflow.");
    split.x=torch::cat({split.x,extra},2);
}
inline void addPreissueRainChannel(DatasetSplit& split,const HydroRunConfig& c,const std::map<int64_t,PreissueRain>& rain){
    if(!forecastRecipeV5(c))return;
    if(split.x.dim()!=3||split.x.size(2)!=forecastChannels(c)-1-(forecastRecipeV12(c)?4:0))throw std::invalid_argument("Preissue rain tensor layout mismatch.");
    std::vector<double> values;
    for(auto origin:split.originX)for(int64_t h=origin-split.x.size(1)+1;h<=origin;++h){
        const auto found=rain.find(h);if(found==rain.end())throw std::invalid_argument("Missing preissue rain history.");values.push_back(rainHold(c)?found->second.rate:0.);
    }
    auto channel=torch::tensor(values,torch::kFloat64).to(torch::kFloat32).reshape({split.x.size(0),split.x.size(1),1});
    if(!torch::isfinite(channel).all().item<bool>())throw std::overflow_error("Rain channel float32 overflow.");split.x=torch::cat({split.x,channel},2);
}
inline std::map<int64_t,SoilFeatures> forecastSoilFeatures(const std::vector<HourlyRow>& rows,const std::map<int64_t,PreissueRain>& rain,const HydroRunConfig& c){
    if(!forecastRecipeV12(c))return {};
    return dualClockSoilFeatures(rows,rain,soilFeatureParameters());
}
// Targets whose full history window has soil features; unknown state is never zero-filled.
inline std::set<int64_t> soilEligibleTargets(const std::map<int64_t,SoilFeatures>& features,int64_t length){
    std::set<int64_t> targets;
    for(const auto& row:features){bool all=true;for(int64_t k=0;k<length;++k)if(!features.count(row.first-k)){all=false;break;}if(all)targets.insert(row.first+1);}
    return targets;
}
inline std::set<int64_t> forecastTargetMask(const HydroRunConfig& c,const std::map<int64_t,PreissueRain>& rain,const std::map<int64_t,SoilFeatures>& soil){
    auto mask=rainEligibleTargets(c,rain);
    if(!forecastRecipeV12(c))return mask;
    const auto soilTargets=soilEligibleTargets(soil,c.lstm_sequence_length);std::set<int64_t> both;
    for(auto x:mask)if(soilTargets.count(x))both.insert(x);
    return both;
}
inline void addSoilChannels(DatasetSplit& split,const std::map<int64_t,SoilFeatures>& features,const HydroRunConfig& c,double qref){
    if(!forecastRecipeV12(c))return;
    if(split.x.dim()!=3||split.x.size(2)!=forecastChannels(c)-4||split.x.size(0)!=static_cast<int64_t>(split.originX.size()))throw std::invalid_argument("Soil feature tensor layout mismatch.");
    std::vector<double> values;
    for(auto origin:split.originX)for(int64_t h=origin-split.x.size(1)+1;h<=origin;++h){
        const auto found=features.find(h);if(found==features.end())throw std::invalid_argument("Missing soil feature history.");
        const auto channels=soilFeatureChannels(found->second,qref);values.insert(values.end(),channels.begin(),channels.end());
    }
    auto extra=torch::tensor(values,torch::kFloat64).to(torch::kFloat32).reshape({split.x.size(0),split.x.size(1),4});
    if(!torch::isfinite(extra).all().item<bool>())throw std::overflow_error("Soil feature float32 overflow.");
    split.x=torch::cat({split.x,extra},2);
}
inline torch::Tensor contextReferences(const DatasetSplit& split,const std::map<int64_t,CausalPhysicalOriginContext>& contexts,const HydroRunConfig& c){
    std::vector<double> values;auto origin=split.originQ.contiguous();
    for(size_t i=0;i<split.originX.size();++i)values.push_back(contextReference(origin.data_ptr<double>()[i],contexts.at(split.originX[i]),c.hydrofusion_context_recipe));
    return torch::tensor(values,torch::kFloat64).reshape({-1,1});
}
inline torch::Tensor selectedForecastReference(const DatasetSplit& split,const std::vector<HourlyRow>& rows,
    const std::map<int64_t,CausalPhysicalOriginContext>& contexts,const std::map<int64_t,double>& physics,
    const HydroRunConfig& c,const std::string& approach,const std::map<int64_t,PreissueRain>& rain,double qref=std::numeric_limits<double>::quiet_NaN()){
    if(forecastRecipeV11(c)||forecastRecipeV12(c)){
        if(!torch::isfinite(split.originQ).all().item<bool>()||(split.originQ<0).any().item<bool>())throw std::invalid_argument("Invalid physics-feature origin discharge.");
        return split.originQ.clone();
    }
    if(forecastRecipeV9(c)){
        std::vector<double> values;auto origin=split.originQ.contiguous();
        for(size_t i=0;i<split.originX.size();++i)values.push_back(reliabilityAnchoredReference(origin.data_ptr<double>()[i],qref,contexts.at(split.originX[i])).value);
        return torch::tensor(values,torch::kFloat64).reshape({-1,1});
    }
    if(forecastRecipeV6(c))return torch::tensor(observedStateReferences(rows,rain,split.originX,observedStateReferenceParameters()),torch::kFloat64).reshape({-1,1});
    return forecastRecipeV4(c)?contextReferences(split,contexts,c):forecastReference(split,physics,isPhysicalForecast(approach));
}
inline torch::Tensor forecastTargets(const DatasetSplit& split,TargetMode mode,double qref,const torch::Tensor& reference){
    std::vector<double> values;auto refs=reference.contiguous();
    for(size_t i=0;i<split.observedTargetQ.size();++i)values.push_back(computeTrainingTarget(mode,refs.data_ptr<double>()[i],split.observedTargetQ[i],qref));
    auto tensor=torch::tensor(values,torch::kFloat64).to(torch::kFloat32).reshape({-1,1});
    if(!torch::isfinite(tensor).all().item<bool>())throw std::overflow_error("Forecast targets overflow float32.");
    return tensor;
}
inline std::vector<double> forecastReconstruct(TargetMode mode,const torch::Tensor& transformed,const torch::Tensor& reference,double qref){return reconstructHydroFusionColumn(mode,transformed,reference,qref);}
// Train-only standard deviation (same fixed constant-series fallback as the
// target scaler). Never accept validation/test observations for normalization.
inline double forecastFlowScale(const DatasetSplit& train,const SplitCutoffs& cutoffs,int64_t length=24){
    validateSplitCutoffs(cutoffs);
    if(length<2||length>168)throw std::invalid_argument("Invalid flow-scale sequence length.");
    if(train.targetX.size()!=train.observedTargetQ.size()||train.originX.size()!=train.targetX.size())throw std::invalid_argument("Training flow scale identities missing.");
    int64_t previous=-1;
    for(size_t i=0;i<train.targetX.size();++i){
        const auto x=train.targetX[i],origin=train.originX[i];
        if(origin<length-1||origin>=kSealStartX-1||x<0||x>=kSealStartX||x!=origin+1||x<=previous)throw std::invalid_argument("Invalid training scale identity.");
        const auto partition=assignSampleSplit(origin-length+1,x,cutoffs);
        if(!partition||*partition!=SplitPartition::Train)throw std::invalid_argument("Flow normalization must use training only.");
        previous=x;
    }
    if(train.observedTargetQ.empty())throw std::invalid_argument("Training discharge required.");
    for(double q:train.observedTargetQ)if(!std::isfinite(q)||q<0)throw std::invalid_argument("Invalid training discharge.");
    const double scale=torch::tensor(train.observedTargetQ,torch::kFloat64).std(false).item<double>();
    if(!std::isfinite(scale))throw std::runtime_error("Nonfinite training flow scale.");
    return scale<1e-12?1.:scale;
}
inline torch::Tensor forecastObjective(const HydroRunConfig& c,const torch::Tensor& predictedStandardized,
    const torch::Tensor& targetStandardized,const TensorScaler& ys,const torch::Tensor& reference,
    const torch::Tensor& observed,double qref,double trainingScale,double commonLogScale=std::numeric_limits<double>::quiet_NaN()){
    // Exact old computation for every default/v1 run.
    auto logLoss=torch::mse_loss(predictedStandardized,targetStandardized);
    if(c.hydrofusion_objective=="log_mse_v1")return logLoss;
    if(!forecastUsesFlowObjective(c)||!std::isfinite(trainingScale)||trainingScale<=0)throw std::invalid_argument("Invalid flow-aware objective/scale.");
    validateQRef(qref);
    if(predictedStandardized.dim()!=2||predictedStandardized.size(1)!=1||predictedStandardized.sizes()!=targetStandardized.sizes()||
       predictedStandardized.sizes()!=reference.sizes()||reference.sizes()!=observed.sizes()||observed.numel()==0||
       !torch::isfinite(observed).all().item<bool>()||!torch::isfinite(reference).all().item<bool>()||
       !torch::isfinite(predictedStandardized).all().item<bool>()||!torch::isfinite(targetStandardized).all().item<bool>()||
       (observed<0).any().item<bool>()||(reference<0).any().item<bool>())throw std::invalid_argument("Invalid flow-aware loss tensors.");
    if(forecastRecipeV7(c)){
        if(!std::isfinite(commonLogScale)||commonLogScale<=0)throw std::invalid_argument("Missing TRAIN-only shared log scale.");
        const auto state=ys.exportState();
        if(state.scale.size()!=1||!std::isfinite(state.scale[0])||state.scale[0]<=0)throw std::invalid_argument("Scalar target scale required.");
        const auto error=(predictedStandardized.to(torch::kFloat64)-targetStandardized.to(torch::kFloat64))*(state.scale[0]/commonLogScale);
        logLoss=error.square().mean();
    }
    auto z=ys.inverseTransform(predictedStandardized).to(torch::kFloat64);
    if(forecastTargetMode(c)==TargetMode::LogResidual)z=z+torch::log1p(reference.to(torch::kFloat64)/qref);
    auto flow=torch::clamp_min(torch::expm1(z)*qref,0.);
    if(!torch::isfinite(flow).all().item<bool>())throw std::overflow_error("Flow-aware loss reconstruction overflow.");
    auto error=(flow-observed.to(torch::kFloat64))/trainingScale;
    // Fixed dimensionless 50:50 mix. Physical MSE includes mean-bias squared;
    // there is no fitted coefficient, test-based rescale or objective grid.
    return .5*logLoss.to(torch::kFloat64)+.5*error.square().mean();
}
inline torch::Tensor recipeTensor(const HydroRunConfig& c,const std::string& name){
    if(const auto widths=forecastWidths(c);widths.size()>1){
        auto old=c;old.hidden_layers_csv=std::to_string(widths.front());
        std::vector<double> tail{15.,static_cast<double>(widths.size())};for(int w:widths)tail.push_back(static_cast<double>(w));
        return torch::cat({recipeTensor(old,name),torch::tensor(tail,torch::kFloat64)});
    }
    if(forecastRecipeV12(c)){
        validateReferenceRecipe(c.hydrofusion_reference_recipe,name,c.hydrofusion_context_recipe,c.hydrofusion_preissue_rain_recipe,c.hydrofusion_development_only);
        auto old=c;old.hydrofusion_reference_recipe="persistence_with_physics_context_v1";
        std::vector<double> tail{14.,1.,static_cast<double>(forecastChannels(c))};
        for(char value:soilFeatureSchema())tail.push_back(static_cast<unsigned char>(value));
        return torch::cat({recipeTensor(old,name),torch::tensor(tail,torch::kFloat64)});
    }
    if(forecastRecipeV11(c)){
        validateReferenceRecipe(c.hydrofusion_reference_recipe,name,c.hydrofusion_context_recipe,c.hydrofusion_preissue_rain_recipe,c.hydrofusion_development_only);
        auto old=c;old.hydrofusion_reference_recipe="legacy_reference_v1";
        return torch::cat({recipeTensor(old,name),torch::tensor({13.,1.},torch::kFloat64)});
    }
    if(forecastRecipeV10(c)){
        if(!std::isfinite(c.hydrofusion_hidden_dropout)||c.hydrofusion_hidden_dropout<0||c.hydrofusion_hidden_dropout>.8)throw std::invalid_argument("Invalid dropout recipe.");
        auto old=c;old.hydrofusion_hidden_dropout=0.;
        return torch::cat({recipeTensor(old,name),torch::tensor({12.,1.,c.hydrofusion_hidden_dropout},torch::kFloat64)});
    }
    if(forecastRecipeV9(c)){
        validateReferenceRecipe(c.hydrofusion_reference_recipe,name,c.hydrofusion_context_recipe,c.hydrofusion_preissue_rain_recipe,c.hydrofusion_development_only);
        auto old=c;old.hydrofusion_reference_recipe="legacy_reference_v1";
        return torch::cat({recipeTensor(old,name),torch::tensor({11.,1.},torch::kFloat64)});
    }
    if(forecastRecipeV8(c)){
        if(!std::isfinite(c.weight_decay)||c.weight_decay<0)throw std::invalid_argument("Invalid AdamW recipe decay.");
        auto old=c;old.optimizer="adam";old.weight_decay=0.;
        return torch::cat({recipeTensor(old,name),torch::tensor({10.,1.,c.weight_decay},torch::kFloat64)});
    }
    if(forecastRecipeV7(c)){
        auto old=c;old.hydrofusion_objective="log_flow_mse_v2";
        return torch::cat({recipeTensor(old,name),torch::tensor({9.,1.},torch::kFloat64)});
    }
    if(forecastRecipeV6(c)){
        validateReferenceRecipe(c.hydrofusion_reference_recipe,name,c.hydrofusion_context_recipe,c.hydrofusion_preissue_rain_recipe,c.hydrofusion_development_only);
        auto old=c;old.hydrofusion_reference_recipe="legacy_reference_v1";
        return torch::cat({recipeTensor(old,name),torch::tensor({8.,1.,.1,.05,.7,1.},torch::kFloat64)});
    }
    validateForecastCheckpointPolicy(c.hydrofusion_checkpoint_selection);
    if(c.shuffle_training){
        if(name=="pinn_causal_forecast"||c.random_seed<0)throw std::invalid_argument("Invalid seeded window recipe.");
        auto chronological=c;chronological.shuffle_training=false;
        // Versioned training-order/seed binding; disabled legacy recipe unchanged.
        return torch::cat({recipeTensor(chronological,name),torch::tensor({7.,1.,static_cast<double>(c.random_seed)},torch::kFloat64)});
    }
    if(c.hydrofusion_checkpoint_selection=="fixed_last_epoch_v1"){
        auto legacy=c;legacy.hydrofusion_checkpoint_selection="best_validation_v1";
        // Additive training-policy binding, input recipe/old checkpoints unchanged.
        return torch::cat({recipeTensor(legacy,name),torch::tensor({6.,1.},torch::kFloat64)});
    }
    if(forecastRecipeV5(c)){
        validateRainConfig(c);auto old=c;old.hydrofusion_preissue_rain_recipe="disabled";old.hydrofusion_preissue_rain_path.clear();old.hydrofusion_preissue_rain_sha256.clear();old.hydrofusion_preissue_rain_provenance_sha256.clear();
        auto base=recipeTensor(old,name);base[0]=5.;std::vector<double> bind{static_cast<double>(rainHold(c)),static_cast<double>(forecastChannels(c)),600.,.75,static_cast<double>(c.hydrofusion_development_only)};
        for(char value:c.hydrofusion_preissue_rain_sha256+c.hydrofusion_preissue_rain_provenance_sha256)bind.push_back(static_cast<unsigned char>(value));
        return torch::cat({base,torch::tensor(bind,torch::kFloat64)});
    }
    auto legacy=torch::tensor({1.0,static_cast<double>(isRecurrentForecast(name)),static_cast<double>(isPhysicalForecast(name)),
        static_cast<double>(name=="pinn_causal_forecast"),static_cast<double>(forecastHidden(c)),24.0,
        static_cast<double>(forecastTargetMode(c)==TargetMode::LogResidual),c.storage_coeff,c.lambda_decay,c.runoff_coeff,c.forcing_gain,c.pinn_initial_flow,c.physics_dt},torch::kFloat64);
    if(forecastRecipeV4(c)){
        legacy[0]=4.;legacy[5]=c.lstm_sequence_length;
        auto offsets=parseForecastHistory(c.hydrofusion_history_hours,c.lstm_sequence_length);
        std::vector<double> extra{3.,static_cast<double>(c.hydrofusion_objective=="log_flow_mse_v2"),static_cast<double>(c.hydrofusion_ffn_activation=="silu"),25.,
            c.hydrofusion_context_recipe=="zero25"?0.:c.hydrofusion_context_recipe=="absolute25"?1.:2.,static_cast<double>(offsets.size()),static_cast<double>(c.hydrofusion_development_only)};
        for(auto h:offsets)extra.push_back(static_cast<double>(h));
        return torch::cat({legacy,torch::tensor(extra,torch::kFloat64)});
    }
    if(forecastRecipeV3(c)){
        legacy[0]=3.;
        // Profile fixes valid-time integration, dry-gap policy and hourly mean.
        return torch::cat({legacy,torch::tensor({3.,static_cast<double>(c.hydrofusion_objective=="log_flow_mse_v2"),static_cast<double>(c.hydrofusion_ffn_activation=="silu")},torch::kFloat64)});
    }
    if(!forecastRecipeV2(c))return legacy;
    legacy[0]=2.;
    return torch::cat({legacy,torch::tensor({static_cast<double>(c.pinn_physics_profile=="causal_two_reservoir_mean_v2"),
        static_cast<double>(c.hydrofusion_objective=="log_flow_mse_v2"),static_cast<double>(c.hydrofusion_ffn_activation=="silu")},torch::kFloat64)});
}
} // namespace hydrofusion
