#pragma once
// HydroPINN daily-simulation mode with the paper's five methods: physical baseline, FFN, FFN hybrid, LSTM, LSTM hybrid (plus the fast kernel reference).
// Qt-free; needs libtorch. Rain only (no observed discharge input) => a simulation, not a forecast.
//   physical baseline : nine-parameter daily water balance (impervious fraction, production store with seasonal ET, fast + slow reservoirs),
//                       calibrated on the fit window only by seeded differential evolution (NP 54, 160 generations, F 0.7, CR 0.8; objective 1-NSE + 0.5|PBIAS|).
//   FFN / LSTM        : the closed daily recipe (width 32, SiLU, Adam 2e-3, wd 1e-4, batch 128, FFN 600 / LSTM 150 epochs, last checkpoint, one thread); inputs are
//                       the 15 standardized rain features (FFN) or the last 90 days of [rain, sin, cos] (LSTM); target = standardized Q.
//   FFN / LSTM hybrid : residual-correction hybrid. The calibrated baseline stays fixed; the SAME inputs as the plain network; the network learns the standardized
//                       residual Q_obs - Q_baseline (scaler from the fit window only); prediction = max(0, Q_baseline + sigma_r * output + mu_r).
// Units: the daily table holds q in mm/h; the water balance works in mm/day (divide by 24 for mm/h).
#include "daily_simulation_run.h"
#include <torch/torch.h>
#include <array>
#include <climits>
#include <cstdint>
#include <random>
#include <filesystem>
#include <set>
namespace hydro_daily {
enum class DailyMethod{PhysicalBaseline,Ffn,FfnHybrid,Lstm,LstmHybrid,KernelReference};
inline const char* methodName(DailyMethod m){switch(m){case DailyMethod::PhysicalBaseline:return "Physical baseline";case DailyMethod::Ffn:return "FFN";case DailyMethod::FfnHybrid:return "FFN hybrid";
    case DailyMethod::Lstm:return "LSTM";case DailyMethod::LstmHybrid:return "LSTM hybrid";default:return "Kernel reference";}}
inline bool methodIsNeural(DailyMethod m){return m==DailyMethod::Ffn||m==DailyMethod::FfnHybrid||m==DailyMethod::Lstm||m==DailyMethod::LstmHybrid;}
inline bool methodIsHybrid(DailyMethod m){return m==DailyMethod::FfnHybrid||m==DailyMethod::LstmHybrid;}
inline bool methodIsRecurrent(DailyMethod m){return m==DailyMethod::Lstm||m==DailyMethod::LstmHybrid;}
inline bool methodUsesBaseline(DailyMethod m){return m==DailyMethod::PhysicalBaseline||methodIsHybrid(m);}

// ---------------- daily physical baseline ----------------
using WaterBalanceParams=std::array<double,9>;   // imperv, C, g, e0, e1, phi, kf, kp, ks
inline const WaterBalanceParams& waterBalanceLower(){static const WaterBalanceParams v{0,30,.3,0,0,150,.05,.002,.002};return v;}
inline const WaterBalanceParams& waterBalanceUpper(){static const WaterBalanceParams v{.35,600,4,2.5,2.5,230,.95,.15,.15};return v;}
// Returns discharge in mm/day for every day. Initial state S = 0.5 C, F = G = 0.
inline std::vector<double> simulateWaterBalance(const WaterBalanceParams& p,const std::vector<double>& rain,const std::vector<int>& doy){
    const double i=p[0],C=p[1],g=p[2],e0=p[3],e1=p[4],phi=p[5],kf=p[6],kp=p[7],ks=p[8],cs=2*M_PI/365.25;
    double S=.5*C,F=0,G=0;std::vector<double> q(rain.size());
    for(size_t t=0;t<rain.size();++t){
        const double P=rain[t],qi=i*P,Pp=P-qi;double R=Pp*std::pow(S/C,g);S+=Pp-R;if(S>C){R+=S-C;S=C;}
        double et=e0+e1*std::cos(cs*(doy[t]-phi));if(et<0)et=0;et=std::min(et*S/C,S);S-=et;
        const double L=kp*S;S-=L;F+=R;const double fq=kf*F;F-=fq;G+=L;const double gq=ks*G;G-=gq;q[t]=qi+fq+gq;
    }
    return q;
}
inline double waterBalanceObjective(const WaterBalanceParams& p,const std::vector<double>& rain,const std::vector<int>& doy,const std::vector<double>& q24,const std::vector<size_t>& rows){
    const auto sim=simulateWaterBalance(p,rain,doy);double so=0,ss=0;for(auto r:rows){so+=q24[r];ss+=sim[r];}const double mo=so/rows.size();double sse=0,sst=0;
    for(auto r:rows){sse+=(q24[r]-sim[r])*(q24[r]-sim[r]);sst+=(q24[r]-mo)*(q24[r]-mo);}
    return sse/sst+.5*std::fabs(ss-so)/so;   // (1 - NSE) + 0.5 * |PBIAS| as a fraction
}
// Seeded differential evolution on the fit rows only. objectiveCalls (optional) reports the number of objective evaluations (54 + 160*54 = 8694).
inline WaterBalanceParams calibrateWaterBalance(const std::vector<double>& rain,const std::vector<int>& doy,const std::vector<double>& qMmH,const std::vector<bool>& fitMask,int seed,size_t* objectiveCalls=nullptr){
    std::vector<size_t> rows;std::vector<double> q24(qMmH.size(),0.);
    for(size_t i=0;i<qMmH.size();++i){if(std::isfinite(qMmH[i]))q24[i]=qMmH[i]*24;if(i>=kSpinUpDays&&fitMask[i]&&std::isfinite(qMmH[i]))rows.push_back(i);}
    if(rows.size()<800)throw std::invalid_argument("Fit period needs at least 800 days with observed flow.");
    const auto& lo=waterBalanceLower();const auto& hi=waterBalanceUpper();constexpr int NP=54,D=9,GEN=160;std::mt19937_64 rng(static_cast<uint64_t>(seed));std::uniform_real_distribution<double> U(0,1);
    std::vector<WaterBalanceParams> pop(NP);std::vector<double> fv(NP);size_t calls=0;
    for(int k=0;k<NP;++k){for(int d=0;d<D;++d)pop[k][d]=lo[d]+U(rng)*(hi[d]-lo[d]);fv[k]=waterBalanceObjective(pop[k],rain,doy,q24,rows);++calls;}
    for(int gen=0;gen<GEN;++gen)for(int k=0;k<NP;++k){
        int a,b,c;do a=static_cast<int>(rng()%NP);while(a==k);do b=static_cast<int>(rng()%NP);while(b==k||b==a);do c=static_cast<int>(rng()%NP);while(c==k||c==a||c==b);
        WaterBalanceParams tr=pop[k];const int forced=static_cast<int>(rng()%D);
        for(int d=0;d<D;++d){const double m=std::min(hi[d],std::max(lo[d],pop[a][d]+.7*(pop[b][d]-pop[c][d])));if(U(rng)<.8||d==forced)tr[d]=m;}
        const double ft=waterBalanceObjective(tr,rain,doy,q24,rows);++calls;if(ft<=fv[k]){pop[k]=tr;fv[k]=ft;}
    }
    if(objectiveCalls)*objectiveCalls=calls;
    int best=0;for(int k=1;k<NP;++k)if(fv[k]<fv[best])best=k;return pop[best];
}

// ---------------- neural networks (recipe of the closed daily trainer) ----------------
constexpr int kDailyWidth=32,kDailyBatch=128,kDailyFfnEpochs=600,kDailyLstmEpochs=150,kDailySequence=90;
constexpr double kDailyLearningRate=2e-3,kDailyWeightDecay=1e-4;
struct DailyNet:torch::nn::Module{
    bool lstm;torch::nn::Sequential ffn{nullptr};torch::nn::LSTM rnn{nullptr};torch::nn::Linear head{nullptr};
    DailyNet(bool l,int in):lstm(l){
        if(!l)ffn=register_module("ffn",torch::nn::Sequential(torch::nn::Linear(in,kDailyWidth),torch::nn::SiLU(),torch::nn::Linear(kDailyWidth,kDailyWidth),torch::nn::SiLU(),torch::nn::Linear(kDailyWidth,1)));
        else{rnn=register_module("rnn",torch::nn::LSTM(torch::nn::LSTMOptions(in,kDailyWidth).batch_first(true)));head=register_module("head",torch::nn::Linear(kDailyWidth,1));}
    }
    torch::Tensor forward(const torch::Tensor& x){if(!lstm)return ffn->forward(x).squeeze(-1);auto o=std::get<0>(rnn->forward(x));return head->forward(o.select(1,o.size(1)-1)).squeeze(-1);}
};
// Raw values must be checked BEFORE nonnegative reconstruction; std::max(0, NaN) is zero.
inline double reconstructDailyPrediction(double raw,double baseline,double mean,double scale){
    if(!std::isfinite(raw)||!std::isfinite(baseline)||baseline<0||!std::isfinite(mean)||!std::isfinite(scale)||scale<=0)
        throw std::runtime_error("Nonfinite/invalid daily reconstruction input");
    const double value=baseline+raw*scale+mean;
    if(!std::isfinite(value))throw std::runtime_error("Nonfinite daily reconstruction");
    return std::max(0.,value);
}
inline void checkDailyWeights(const DailyNet& net){
    for(const auto& v:net.parameters())if(!torch::isfinite(v).all().item<bool>())throw std::runtime_error("Nonfinite daily model parameter");
    for(const auto& v:net.buffers())if(!torch::isfinite(v).all().item<bool>())throw std::runtime_error("Nonfinite daily model buffer");
}
struct DailyNetworkScalers {std::vector<double> mean,sd;double rainMean=0,rainSd=1,targetMean=0,targetSd=1;};
struct DailyNetworkBinding {bool lstm=false,residual=false;int seed=42,fitEndYear=2018,epochs=0;WaterBalanceParams physics{};};
inline void validateDailyScalers(const DailyNetworkScalers& s){
    if(s.mean.size()!=15||s.sd.size()!=15)throw std::runtime_error("Invalid daily scaler dimensions");
    for(double v:s.mean)if(!std::isfinite(v))throw std::runtime_error("Nonfinite daily feature mean");
    for(double v:s.sd)if(!std::isfinite(v)||v<=0)throw std::runtime_error("Invalid daily feature scale");
    if(!std::isfinite(s.rainMean)||!std::isfinite(s.targetMean)||!std::isfinite(s.rainSd)||s.rainSd<=0||!std::isfinite(s.targetSd)||s.targetSd<=0)
        throw std::runtime_error("Invalid daily target/rain scalers");
}
inline void saveDailyNetworkBundle(const std::string& path,DailyNet& net,const DailyNetworkScalers& s,const DailyNetworkBinding& b){
    validateDailyScalers(s);checkDailyWeights(net);
    if(std::filesystem::exists(path))throw std::runtime_error("Refusing existing daily checkpoint");
    if(b.seed<0||b.epochs<=0||net.lstm!=b.lstm)throw std::runtime_error("Invalid daily checkpoint binding");
    if(b.residual)for(size_t i=0;i<9;++i)if(!std::isfinite(b.physics[i])||b.physics[i]<waterBalanceLower()[i]||b.physics[i]>waterBalanceUpper()[i])throw std::runtime_error("Invalid daily checkpoint physics");
    torch::serialize::OutputArchive archive,weights;net.save(weights);archive.write("network",weights);
    archive.write("metadata",torch::tensor(std::vector<int64_t>{1,b.lstm,b.residual,b.seed,b.fitEndYear,b.epochs,kDailyWidth,kDailySequence,kSpinUpDays},torch::kInt64));
    std::vector<double> values=s.mean;values.insert(values.end(),s.sd.begin(),s.sd.end());values.insert(values.end(),{s.rainMean,s.rainSd,s.targetMean,s.targetSd});
    archive.write("scalers",torch::tensor(values,torch::kFloat64));archive.write("physics",torch::tensor(std::vector<double>(b.physics.begin(),b.physics.end()),torch::kFloat64));
    // Units/recipe are schema-bound: mm/h targets; 15 rain features; unscaled seasonal LSTM channels;
    // population TRAIN scales; residual = observed minus fixed daily baseline; last checkpoint.
    archive.save_to(path);
}
struct LoadedDailyNetwork {std::shared_ptr<DailyNet> net;DailyNetworkScalers scalers;DailyNetworkBinding binding;};
inline LoadedDailyNetwork loadDailyNetworkBundle(const std::string& path){
    torch::serialize::InputArchive a;a.load_from(path,torch::kCPU);
    const auto keys=a.keys();if(std::set<std::string>(keys.begin(),keys.end())!=std::set<std::string>{"network","metadata","scalers","physics"})throw std::runtime_error("Unknown daily checkpoint schema keys");
    torch::Tensor meta,sc,ph;a.read("metadata",meta);a.read("scalers",sc);a.read("physics",ph);
    if(meta.scalar_type()!=torch::kInt64||meta.sizes()!=torch::IntArrayRef({9})||sc.scalar_type()!=torch::kFloat64||sc.sizes()!=torch::IntArrayRef({34})||ph.scalar_type()!=torch::kFloat64||ph.sizes()!=torch::IntArrayRef({9}))throw std::runtime_error("Invalid daily checkpoint tensor schema");
    const auto m=meta.accessor<int64_t,1>();
    if(m[0]!=1||(m[1]!=0&&m[1]!=1)||(m[2]!=0&&m[2]!=1)||m[3]<0||m[3]>INT_MAX||m[4]<1||m[4]>9999||m[5]<=0||m[5]>INT_MAX||m[6]!=kDailyWidth||m[7]!=kDailySequence||m[8]!=kSpinUpDays)throw std::runtime_error("Unsupported daily checkpoint recipe");
    LoadedDailyNetwork out;out.binding.lstm=m[1];out.binding.residual=m[2];out.binding.seed=m[3];out.binding.fitEndYear=m[4];out.binding.epochs=m[5];
    auto values=sc.contiguous();const double* v=values.data_ptr<double>();out.scalers.mean.assign(v,v+15);out.scalers.sd.assign(v+15,v+30);out.scalers.rainMean=v[30];out.scalers.rainSd=v[31];out.scalers.targetMean=v[32];out.scalers.targetSd=v[33];validateDailyScalers(out.scalers);
    for(int i=0;i<9;++i){out.binding.physics[i]=ph[i].item<double>();if(!std::isfinite(out.binding.physics[i])||(out.binding.residual&&(out.binding.physics[i]<waterBalanceLower()[i]||out.binding.physics[i]>waterBalanceUpper()[i])))throw std::runtime_error("Invalid saved daily physics");}
    out.net=std::make_shared<DailyNet>(out.binding.lstm,out.binding.lstm?3:15);torch::serialize::InputArchive weights;a.read("network",weights);std::vector<std::vector<int64_t>> expectedShapes;for(const auto& p:out.net->parameters())expectedShapes.push_back(p.sizes().vec());
    out.net->load(weights);const auto loaded=out.net->parameters();if(loaded.size()!=expectedShapes.size())throw std::runtime_error("Invalid daily parameter count");
    for(size_t i=0;i<loaded.size();++i){
        if(loaded[i].scalar_type()!=torch::kFloat32||loaded[i].sizes().vec()!=expectedShapes[i])throw std::runtime_error("Invalid daily parameter dtype/shape");
    }
    checkDailyWeights(*out.net);out.net->eval();return out;
}
inline std::vector<double> predictDailyNetworkBundle(const std::string& path,const std::vector<double>& rain,const std::vector<int>& doy){
    auto b=loadDailyNetworkBundle(path);if(rain.size()!=doy.size()||rain.size()<=kSpinUpDays)throw std::runtime_error("Invalid daily prediction history");
    for(double r:rain)if(!std::isfinite(r)||r<0)throw std::runtime_error("Invalid daily prediction rain");
    const auto X=designMatrix(rain,doy);std::vector<double> base(rain.size(),0.);
    if(b.binding.residual){base=simulateWaterBalance(b.binding.physics,rain,doy);for(auto& v:base)v/=24.;}
    const auto& s=b.scalers;std::vector<double> out(rain.size(),NAN);torch::NoGradGuard guard;
    for(size_t first=kSpinUpDays;first<rain.size();first+=512){size_t n=std::min<size_t>(512,rain.size()-first);auto x=b.binding.lstm?torch::zeros({(int64_t)n,kDailySequence,3}):torch::zeros({(int64_t)n,15});float* dst=x.data_ptr<float>();
        for(size_t j=0;j<n;++j){size_t i=first+j;if(!b.binding.lstm){for(int k=0;k<15;++k)*dst++=static_cast<float>((X[i][k]-s.mean[k])/s.sd[k]);}
            else for(int t=0;t<kDailySequence;++t){size_t k=i-kDailySequence+1+t;*dst++=static_cast<float>((rain[k]-s.rainMean)/s.rainSd);*dst++=static_cast<float>(X[k][13]);*dst++=static_cast<float>(X[k][14]);}}
        if(!torch::isfinite(x).all().item<bool>())throw std::runtime_error("Nonfinite daily inference features");
        auto p=b.net->forward(x);if(!torch::isfinite(p).all().item<bool>())throw std::runtime_error("Nonfinite daily raw predictions");
        for(size_t j=0;j<n;++j)out[first+j]=reconstructDailyPrediction(p[j].item<float>(),base[first+j],s.targetMean,s.targetSd);
    }return out;
}
// Trains one network (plain or residual hybrid) and returns its prediction (mm/h) for EVERY day. baselineMmH is used only when residual is true.
// `epochsOverride` > 0 shortens training (tests only).
inline std::vector<double> trainDailyNetwork(bool lstm,bool residual,int seed,const std::vector<double>& rain,const std::vector<int>& doy,const std::vector<double>& qMmH,
                                             const std::vector<bool>& fitMask,const std::vector<double>& baselineMmH,int epochsOverride=0,const std::string& exportPath="",const DailyNetworkBinding& binding=DailyNetworkBinding()){
    const int n=static_cast<int>(rain.size());if(residual&&static_cast<int>(baselineMmH.size())!=n)throw std::invalid_argument("baseline length mismatch");
    torch::set_num_threads(1);try{torch::set_num_interop_threads(1);}catch(const c10::Error&){}   // the inter-op pool can be configured only once per process
    torch::manual_seed(seed);
    const auto X=designMatrix(rain,doy);std::vector<int> fit;for(int i=kSpinUpDays;i<n;++i)if(fitMask[i]&&std::isfinite(qMmH[i]))fit.push_back(i);
    if(fit.size()<800)throw std::invalid_argument("Fit period needs at least 800 days with observed flow.");
    const int p=15;std::vector<double> mu(p,0.),sd(p,0.);
    for(int j=0;j<p;++j){for(int i:fit)mu[j]+=X[i][j];mu[j]/=fit.size();for(int i:fit)sd[j]+=std::pow(X[i][j]-mu[j],2);sd[j]=std::max(std::sqrt(sd[j]/fit.size()),1e-9);}
    double rm=0,rs=0;for(int i:fit)rm+=rain[i];rm/=fit.size();for(int i:fit)rs+=std::pow(rain[i]-rm,2);rs=std::max(std::sqrt(rs/fit.size()),1e-9);
    auto target=[&](int i){return qMmH[i]-(residual?baselineMmH[i]:0.);};
    double qm=0,qs=0;for(int i:fit)qm+=target(i);qm/=fit.size();for(int i:fit)qs+=std::pow(target(i)-qm,2);qs=std::sqrt(qs/fit.size());if(!(qs>0))throw std::runtime_error("Degenerate target scale");
    const int F=lstm?3:p,seq=kDailySequence,per=lstm?seq*F:p;
    auto sample=[&](int i,float* dst){
        if(!lstm){for(int j=0;j<p;++j)dst[j]=static_cast<float>((X[i][j]-mu[j])/sd[j]);return;}
        for(int t=0;t<seq;++t){const int k=i-seq+1+t;dst[t*3]=static_cast<float>((rain[k]-rm)/rs);dst[t*3+1]=static_cast<float>(X[k][13]);dst[t*3+2]=static_cast<float>(X[k][14]);}
    };
    auto build=[&](const std::vector<int>& idx){torch::Tensor x=lstm?torch::zeros({(int64_t)idx.size(),seq,F}):torch::zeros({(int64_t)idx.size(),p});float* d=x.data_ptr<float>();for(size_t r=0;r<idx.size();++r)sample(idx[r],d+r*per);return x;};
    const auto xf=build(fit);torch::Tensor yf=torch::zeros({(int64_t)fit.size()});for(size_t r=0;r<fit.size();++r)yf[r]=static_cast<float>((target(fit[r])-qm)/qs);
    if(!torch::isfinite(xf).all().item<bool>()||!torch::isfinite(yf).all().item<bool>())throw std::runtime_error("Nonfinite training tensors");
    DailyNet net(lstm,F);torch::optim::Adam opt(net.parameters(),torch::optim::AdamOptions(kDailyLearningRate).weight_decay(kDailyWeightDecay));
    const int epochs=epochsOverride>0?epochsOverride:(lstm?kDailyLstmEpochs:kDailyFfnEpochs);net.train();
    for(int e=0;e<epochs;++e){auto perm=torch::randperm(fit.size());
        for(size_t s=0;s<fit.size();s+=kDailyBatch){auto id=perm.slice(0,s,std::min<size_t>(s+kDailyBatch,fit.size()));auto x=xf.index_select(0,id),y=yf.index_select(0,id);
            opt.zero_grad();auto loss=torch::mse_loss(net.forward(x),y);if(!std::isfinite(loss.item<double>()))throw std::runtime_error("Nonfinite training loss");loss.backward();opt.step();}}
    checkDailyWeights(net);
    if(!exportPath.empty()){auto b=binding;b.lstm=lstm;b.residual=residual;b.seed=seed;b.epochs=epochs;saveDailyNetworkBundle(exportPath,net,DailyNetworkScalers{mu,sd,rm,rs,qm,qs},b);}
    net.eval();torch::NoGradGuard g;std::vector<double> out(n,std::nan(""));
    std::vector<int> all;for(int i=kSpinUpDays;i<n;++i)all.push_back(i);
    for(size_t s=0;s<all.size();s+=512){std::vector<int> chunk(all.begin()+s,all.begin()+std::min(all.size(),s+512));const auto features=build(chunk);if(!torch::isfinite(features).all().item<bool>())throw std::runtime_error("Nonfinite daily inference features");   // saturating LSTM gates can turn an infinite input into a finite output
        auto pred=net.forward(features);if(!torch::isfinite(pred).all().item<bool>())throw std::runtime_error("Nonfinite daily raw predictions");
        for(size_t r=0;r<chunk.size();++r){const double v=reconstructDailyPrediction(pred[r].item<float>(),residual?baselineMmH[chunk[r]]:0.,qm,qs);out[chunk[r]]=v;}}
    return out;
}

// ---------------- driver ----------------
struct FiveMethodOptions{std::vector<int> seeds{42,43,44};int calibrationSeed=0;int epochsOverride=0;std::string checkpointDirectory;};
struct FiveMethodRun{DailyRun run;std::string description;WaterBalanceParams parameters{};bool haveParameters=false;std::vector<std::vector<double>> perSeed;};
// Fits strictly on years <= fitEndYear and scores years scoreStartYear..scoreEndYear (> fitEndYear) on days with observed flow; neural methods are the mean of the seeds.
inline FiveMethodRun runDailyMethod(const DailyTable& t,DailyMethod method,int fitEndYear,int scoreStartYear,int scoreEndYear,const FiveMethodOptions& opt=FiveMethodOptions()){
    if(!(fitEndYear<scoreStartYear&&scoreStartYear<=scoreEndYear))throw std::invalid_argument("Scoring years must come strictly after the fit years.");
    if(method==DailyMethod::KernelReference){FiveMethodRun r;r.run=runDaily(t,fitEndYear,scoreStartYear,scoreEndYear);r.description="Kernel reference";return r;}
    std::vector<bool> fit(t.rain.size());for(size_t i=0;i<fit.size();++i)fit[i]=t.year[i]<=fitEndYear;
    FiveMethodRun r;std::vector<double> base;
    if(methodUsesBaseline(method)){r.parameters=calibrateWaterBalance(t.rain,t.doy,t.q,fit,opt.calibrationSeed);r.haveParameters=true;const auto s=simulateWaterBalance(r.parameters,t.rain,t.doy);base.resize(s.size());for(size_t i=0;i<s.size();++i)base[i]=s[i]/24.;}
    std::vector<double> pred;
    if(method==DailyMethod::PhysicalBaseline)pred=base;
    else{pred.assign(t.rain.size(),0.);const bool lstm=methodIsRecurrent(method),res=methodIsHybrid(method);
        if(opt.seeds.empty())throw std::invalid_argument("At least one seed is required");
        if(!opt.checkpointDirectory.empty()){if(!std::filesystem::create_directories(opt.checkpointDirectory))throw std::runtime_error("Refusing existing daily checkpoint directory");}
        DailyNetworkBinding binding;binding.fitEndYear=fitEndYear;binding.physics=r.parameters;
        for(int seed:opt.seeds){const auto exportPath=opt.checkpointDirectory.empty()?std::string():opt.checkpointDirectory+"/seed"+std::to_string(seed)+".pt";auto one=trainDailyNetwork(lstm,res,seed,t.rain,t.doy,t.q,fit,base,opt.epochsOverride,exportPath,binding);for(size_t i=0;i<pred.size();++i)pred[i]+=one[i]/opt.seeds.size();r.perSeed.push_back(std::move(one));}}
    r.run.prediction=pred;std::vector<double> o,p;std::map<int,std::pair<std::vector<double>,std::vector<double>>> by;
    for(size_t i=0;i<t.rain.size();++i)if(t.year[i]>=scoreStartYear&&t.year[i]<=scoreEndYear&&std::isfinite(t.q[i])){o.push_back(t.q[i]);p.push_back(pred[i]);by[t.year[i]].first.push_back(t.q[i]);by[t.year[i]].second.push_back(pred[i]);}
    if(o.empty())throw std::invalid_argument("No observed flow in the scoring years.");
    r.run.overall=scoreSeries(o,p);std::vector<double> pb;for(auto& kv:by){r.run.perYear[kv.first]=scoreSeries(kv.second.first,kv.second.second);pb.push_back(r.run.perYear[kv.first].pbias);}
    if(pb.size()>1){double mu=0;for(double v:pb)mu+=v;mu/=pb.size();double ss=0;for(double v:pb)ss+=(v-mu)*(v-mu);r.run.perYearPbiasStd=std::sqrt(ss/pb.size());}
    r.description=std::string(methodName(method))+(methodIsNeural(method)?" (mean of "+std::to_string(opt.seeds.size())+" seeds)":"");return r;
}
}
