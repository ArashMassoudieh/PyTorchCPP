// Development-only checkpoint fixtures. No optimizer, research data or calibration.
#include "../models/daily_five_methods.h"
#include <iomanip>
#include <iostream>
using namespace hydro_daily;
static int checks=0;
#define REQUIRE(x) do{++checks;if(!(x))throw std::runtime_error(#x);}while(0)
template<class F>void rejects(F f){bool bad=false;try{f();}catch(const std::exception&){bad=true;}REQUIRE(bad);}
static void corrupt(const std::string& path,DailyNet& net,const DailyNetworkScalers& s,const DailyNetworkBinding& b,int mode){
    torch::serialize::OutputArchive a,w;net.save(w);a.write("network",w);
    auto m=torch::tensor(std::vector<int64_t>{mode==1?99:1,b.lstm,b.residual,b.seed,b.fitEndYear,b.epochs,kDailyWidth,kDailySequence,kSpinUpDays},torch::kInt64);a.write("metadata",m);
    std::vector<double> v=s.mean;v.insert(v.end(),s.sd.begin(),s.sd.end());v.insert(v.end(),{s.rainMean,s.rainSd,s.targetMean,s.targetSd});if(mode==2)v[0]=NAN;if(mode==3)v[15]=0;
    a.write("scalers",torch::tensor(v,torch::kFloat64));auto physics=b.physics;if(mode==5)physics[0]=2;a.write("physics",torch::tensor(std::vector<double>(physics.begin(),physics.end()),torch::kFloat64));a.save_to(path);
}
int main(int argc,char**argv){try{
    if(argc!=2)return 2;
    std::filesystem::path root(argv[1]);if(!std::filesystem::create_directory(root))throw std::runtime_error("New fixture directory required");torch::set_num_threads(1);
    std::vector<double> rain(730);std::vector<int>doy(730);std::vector<std::string> dates;
    {std::ofstream f(root/"synthetic.csv");f<<"day_start_utc,rain_mm,q_mm_h,q_source,q_flag\n";for(int i=0;i<730;++i){const time_t t=946684800+86400LL*i;const auto tm=*gmtime(&t);char day[16];strftime(day,sizeof(day),"%Y-%m-%d",&tm);dates.push_back(day);rain[i]=(i%9)*.25;doy[i]=tm.tm_yday+1;f<<day<<" 05:00:00+00:00,"<<rain[i]<<",0.2,synthetic,A\n";}}
    DailyNetworkScalers scalers;scalers.mean=std::vector<double>(15,.1);scalers.sd=std::vector<double>(15,2.);scalers.rainMean=.3;scalers.rainSd=.7;scalers.targetMean=.2;scalers.targetSd=.1;
    for(bool recurrent:{false,true})for(bool residual:{false,true}){
        const auto tag=std::string(recurrent?"lstm":"ffn")+(residual?"_hybrid":"");const auto archive=(root/(tag+".pt")).string();torch::manual_seed(42);DailyNet net(recurrent,recurrent?3:15);net.eval();
        DailyNetworkBinding binding;binding.lstm=recurrent;binding.residual=residual;binding.epochs=1;binding.physics={.1,200.,1.2,.5,.3,180.,.4,.02,.01};
        saveDailyNetworkBundle(archive,net,scalers,binding);rejects([&]{saveDailyNetworkBundle(archive,net,scalers,binding);});auto prediction=predictDailyNetworkBundle(archive,rain,doy);
        const auto X=designMatrix(rain,doy);auto base=simulateWaterBalance(binding.physics,rain,doy);torch::NoGradGuard guard;std::ofstream expected(root/(tag+"_expected.csv"));expected<<std::setprecision(17)<<"date,predicted_mm_h\n";
        // Match the implementation's batch shape to avoid backend-dependent per-batch roundoff.
        for(size_t first=kSpinUpDays;first<rain.size();first+=512){const auto n=std::min<size_t>(512,rain.size()-first);auto x=recurrent?torch::zeros({(int64_t)n,90,3}):torch::zeros({(int64_t)n,15});float* dst=x.data_ptr<float>();
            for(size_t j=0;j<n;++j){auto i=first+j;if(!recurrent){for(int k=0;k<15;++k)*dst++=(X[i][k]-.1)/2.;}else for(int k=int(i)-89;k<=int(i);++k){*dst++=(rain[k]-.3)/.7;*dst++=X[k][13];*dst++=X[k][14];}}
            auto raw=net.forward(x);for(size_t j=0;j<n;++j){const size_t i=first+j;const double old=std::max(0.,(residual?base[i]/24:0.)+double(raw[j].item<float>())*.1+.2);REQUIRE(old==prediction[i]);expected<<dates[i]<<','<<prediction[i]<<'\n';}}
        auto future=rain;for(size_t i=501;i<future.size();++i)future[i]+=5.;auto changed=predictDailyNetworkBundle(archive,future,doy);for(size_t i=128;i<=500;++i)REQUIRE(changed[i]==prediction[i]);
        for(int mode:{1,2,3}){auto file=(root/(tag+"_bad"+std::to_string(mode)+".pt")).string();corrupt(file,net,scalers,binding,mode);rejects([&]{loadDailyNetworkBundle(file);});}
        if(residual){auto file=(root/(tag+"_badphysics.pt")).string();corrupt(file,net,scalers,binding,5);rejects([&]{loadDailyNetworkBundle(file);});}
        for(double invalid:{NAN,INFINITY,-INFINITY}){net.parameters()[0].fill_(invalid);rejects([&]{checkDailyWeights(net);});auto file=(root/(tag+"_badweights"+std::to_string(checks)+".pt")).string();corrupt(file,net,scalers,binding,0);rejects([&]{loadDailyNetworkBundle(file);});}
    }
    for(double invalid:{double(NAN),double(INFINITY),-double(INFINITY)})rejects([&]{reconstructDailyPrediction(invalid,0,.2,1);});
    rejects([&]{reconstructDailyPrediction(1e308,0,0,1e308);});REQUIRE(reconstructDailyPrediction(-2,0,1,1)==0);
    std::cout<<"PASS "<<checks<<" checkpoint/finite/causality checks; zero optimizer steps\n";
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
