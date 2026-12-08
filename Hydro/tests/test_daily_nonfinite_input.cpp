// Regression test: non-finite rain on a day AFTER the fit window must fail loudly for every daily neural family (FFN/LSTM x plain/residual),
// including +/-Inf in the LSTM, where saturating gates used to turn an infinite input into a finite (wrong) prediction. Synthetic data, 2-epoch fits.
#include "../models/daily_five_methods.h"
#include <iostream>
using namespace hydro_daily;
static int failures=0,checks=0;
#define CHECK(name,cond) do{++checks;if(!(cond)){std::cerr<<"FAIL "<<name<<"\n";++failures;}}while(0)
template<class F> static bool throwsWith(F f,const char* frag){try{f();}catch(const std::exception& e){return std::string(e.what()).find(frag)!=std::string::npos;}return false;}
int main(){
    const int n=2300;std::vector<double> rain(n),q(n),base(n);std::vector<int> doy(n),year(n);for(int t=0;t<n;++t){rain[t]=std::max(0.,8*std::sin(0.07*t)*std::sin(0.011*t)+3*std::sin(0.31*t));doy[t]=t%365+1;year[t]=2000+t/365;}
    const WaterBalanceParams P{0.1325,387.1,4.0,2.5,0.6877,230.0,0.7144,0.002,0.002};const auto sim=simulateWaterBalance(P,rain,doy);for(int i=0;i<n;++i){base[i]=sim[i]/24.;q[i]=base[i]*1.2+0.01;}
    std::vector<bool> fit(n);for(int i=0;i<n;++i)fit[i]=year[i]<=2004;
    for(int lstm=0;lstm<2;++lstm)for(int res=0;res<2;++res){
        const std::string tag=std::string(lstm?"LSTM":"FFN")+(res?" residual":" plain");
        CHECK(tag+" finite control",!throwsWith([&]{trainDailyNetwork(lstm,res,42,rain,doy,q,fit,base,2);},""));
        for(double bad:{std::numeric_limits<double>::quiet_NaN(),std::numeric_limits<double>::infinity(),-std::numeric_limits<double>::infinity()}){
            auto r2=rain;r2[2000]=bad;
            CHECK(tag+" non-finite rain after the fit window is rejected with the feature message",throwsWith([&]{trainDailyNetwork(lstm,res,42,r2,doy,q,fit,base,2);},"Nonfinite daily inference features"));
        }
    }
    std::cout<<(failures?"FAILED ":"ALL TESTS PASSED ")<<(checks-failures)<<"/"<<checks<<" checks\n";return failures?1:0;
}
