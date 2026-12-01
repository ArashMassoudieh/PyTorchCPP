#include "../../evaluation/hydrofusion_forecast_inference.h"
#include "hydrofusion_prepared_native_package.h"
#include "hydrofusion_prepared_native_package_v4.h"
#include <iostream>
#include <iomanip>
// Saved-checkpoint TRAIN-only mechanism extraction for all five families.
// No optimizer or new prediction on validation/test; production archive/scaler guards retained.
int main(int argc,char** argv){try{
    using namespace hydrofusion;
    if(argc!=3)throw std::invalid_argument("Pass managed bundle and NEW TRAIN CSV.");
    const std::string directory=argv[1];
    if(std::filesystem::exists(argv[2]))throw std::invalid_argument("Refusing existing TRAIN output.");
    torch::set_num_threads(2);
    auto artifacts=HydroArtifactLoader().loadForInference(directory);
    if(artifacts.models.size()!=1)throw std::runtime_error("One forecast model required.");
    const auto approach=artifacts.models.begin()->first;
    if(!isExtendedForecast(approach))throw std::runtime_error("Unsupported forecast family.");
    HydroFusionForecastInference predictor(artifacts,directory,approach);
    const auto& c=artifacts.experiment.config;
    const auto rows=loadPreparedNativeForForecast((std::filesystem::path(directory)/"native_input_manifest.json").string(),c.hydrofusion_native_manifest_sha256,c.hydrofusion_development_only?c.validation_end_x:kSealStartX-1,hydrofusion::forecastRecipeV12(c));
    const auto rain=loadBoundPreissueRain(c,std::filesystem::path(directory)/"preissue_rain.csv");const auto soil=forecastSoilFeatures(rows,rain,c);const auto targetMask=forecastTargetMask(c,rain,soil);
    auto data=prepareHydroFusionSequenceData(rows,forecastTargetMode(c),{c.train_end_x,c.validation_end_x,c.test_end_x},c.lstm_sequence_length,c.hydrofusion_development_only,forecastRecipeV5(c)?&targetMask:nullptr);
    std::map<int64_t,CausalPhysicalOriginContext> contexts;
    if(forecastRecipeV4(c)||forecastRecipeV5(c)){
        contexts=forecastRecipeV5(c)?preissueRainContexts(rows,forecastPhysics(c),rain,rainHold(c)):causalPhysicalOriginContexts(rows,forecastPhysics(c));
        addForecastContext(data.train,contexts,c,data.qRef);addForecastContext(data.validation,contexts,c,data.qRef);
        if(!c.hydrofusion_development_only)addForecastContext(data.test,contexts,c,data.qRef);
    }
    if(forecastRecipeV5(c)){addPreissueRainChannel(data.train,c,rain);addPreissueRainChannel(data.validation,c,rain);}
    if(forecastRecipeV12(c)){addSoilChannels(data.train,soil,c,data.qRef);addSoilChannels(data.validation,soil,c,data.qRef);}
    auto metadata=reloadHydroFusionMetadata((std::filesystem::path(directory)/"hydrofusion_metadata.txt").string());
    const bool physicalOnly=approach=="pinn_causal_forecast";
    if((physicalOnly?1.0:data.qRef)!=metadata.qRef)throw std::runtime_error("Training-only q_ref identity mismatch.");
    const auto& model=artifacts.models.at(approach);std::string raw(model.bytes.begin(),model.bytes.end());std::istringstream bytes(raw);
    torch::serialize::InputArchive archive,weights;archive.load_from(bytes);
    ForecastNet net{nullptr};
    if(!physicalOnly){archive.read("weights",weights);net=ForecastNet(isRecurrentForecast(approach),forecastHidden(c),c.hydrofusion_ffn_activation=="silu",forecastChannels(c),parseForecastHistory(c.hydrofusion_history_hours,c.lstm_sequence_length),c.hydrofusion_hidden_dropout);net->load(weights);net->eval();}
    TensorScaler xs,ys;
    if(!physicalOnly){xs.importState(artifacts.scalers.at(approach).input);ys.importState(artifacts.scalers.at(approach).target);}
    std::map<int64_t,double> physics;
    if(isPhysicalForecast(approach)){physics=forecastPhysicalSeries(rows,c);if(forecastRecipeV5(c)){physics.clear();for(const auto& row:contexts)physics.emplace(row.first,row.second.next_hour_mean);}}
    // Recompute transform statistics from the eligible TRAIN tensors only;
    // archive integrity alone cannot prove how a scaler was fitted.
    if(!physicalOnly){
        TensorScaler expectedX,expectedY;
        expectedX.fit(data.train.x,"standardize");
        const auto reference=selectedForecastReference(data.train,rows,contexts,physics,c,approach,rain,data.qRef);
        expectedY.fit(forecastTargets(data.train,forecastTargetMode(c),metadata.qRef,reference),"standardize");
        auto same=[](const HydroScalerState& a,const HydroScalerState& b){return a.method==b.method && a.shape==b.shape && a.offset==b.offset && a.scale==b.scale;};
        if(!same(expectedX.exportState(),artifacts.scalers.at(approach).input) || !same(expectedY.exportState(),artifacts.scalers.at(approach).target))
            throw std::runtime_error("Archived scalers differ from training-only eligible support.");
        if(forecastUsesFlowObjective(c)){
            torch::Tensor scale;archive.read("training_flow_scale",scale);
            if(scale.scalar_type()!=torch::kFloat64 || scale.numel()!=1 || scale.item<double>()!=forecastFlowScale(data.train,{c.train_end_x,c.validation_end_x,c.test_end_x},c.lstm_sequence_length))
                throw std::runtime_error("Archived flow scale differs from training-only eligible support.");
        }
    }
    if(forecastRecipeV7(c)){
        torch::Tensor recorded;archive.read("training_log_scale",recorded);
        const double expected=sharedTrainingLogDischargeScale(data.train.originX,data.train.targetX,data.train.observedTargetQ,{c.train_end_x,c.validation_end_x,c.test_end_x},metadata.qRef,c.lstm_sequence_length);
        if(recorded.scalar_type()!=torch::kFloat64||recorded.numel()!=1||!std::isfinite(recorded.item<double>())||std::abs(recorded.item<double>()-expected)>1e-12)throw std::runtime_error("Shared log scale differs from TRAIN-only support.");
    }
    torch::NoGradGuard guard;
    const auto& split=data.train;
    const auto reference=selectedForecastReference(split,rows,contexts,physics,c,approach,rain,data.qRef).contiguous();
    std::vector<double> predictions;
    if(physicalOnly)predictions.assign(reference.data_ptr<double>(),reference.data_ptr<double>()+reference.numel());
    else predictions=forecastReconstruct(forecastTargetMode(c),ys.inverseTransform(net->forward(xs.transform(split.x))),reference,metadata.qRef);
    if(predictions.size()!=split.targetX.size())throw std::runtime_error("TRAIN prediction support mismatch");
    std::ofstream output(argv[2]);if(!output)throw std::runtime_error("Cannot create new output");
    output<<"target_x,observed,reference,predicted,origin_q,preissue_rate\n"<<std::setprecision(17);
    for(size_t i=0;i<predictions.size();++i){
        if(split.targetX[i]>c.train_end_x||split.targetX[i]>=kSealStartX||split.originX[i]+1!=split.targetX[i])throw std::runtime_error("Non-TRAIN identity");
        const double y=split.observedTargetQ[i],r=reference.data_ptr<double>()[i],p=predictions[i];
        if(!std::isfinite(y)||y<0||!std::isfinite(r)||r<0||!std::isfinite(p)||p<0)throw std::runtime_error("Nonfinite TRAIN value");
        const auto row=std::find_if(rows.begin(),rows.end(),[&](const HourlyRow& h){return h.x==split.originX[i];});
        if(row==rows.end())throw std::runtime_error("Missing origin");
        output<<split.targetX[i]<<','<<y<<','<<r<<','<<p<<','<<row->observed_runoff_mm_per_hour<<',';
        const auto w=rain.find(split.originX[i]);if(w!=rain.end())output<<w->second.rate;
        output<<'\n';
    }
    output.close();if(!output)throw std::runtime_error("TRAIN write failed");
    std::cout<<"PASS TRAIN rows="<<predictions.size()<<" validation_predictions=0 fits=0\n";
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
