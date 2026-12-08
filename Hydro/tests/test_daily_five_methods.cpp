// Tests for the daily five-method mode (models/daily_five_methods.h).
//   test_daily_five_methods [DAILY.csv FROZEN_FFN_S42_DEV_PREDICTIONS.csv]
// Synthetic checks always run. The two real-file checks (frozen-trainer regression and a real-data smoke run) run only when the paths are given.
#include "../models/daily_five_methods.h"
#include <chrono>
#include <iostream>
using namespace hydro_daily;
static int failures=0,checks=0;
#define CHECK(c) do{++checks;if(!(c)){std::cerr<<"FAIL line "<<__LINE__<<": "#c"\n";++failures;}}while(0)
static void series(int n,std::vector<double>& rain,std::vector<int>& doy,std::vector<int>& year){
    rain.resize(n);doy.resize(n);year.resize(n);for(int t=0;t<n;++t){rain[t]=std::max(0.,8*std::sin(0.07*t)*std::sin(0.011*t)+3*std::sin(0.31*t));doy[t]=(t%365)+1;year[t]=2000+t/365;}
}
static bool sameSeries(const std::vector<double>& a,const std::vector<double>& b){if(a.size()!=b.size())return false;for(size_t i=0;i<a.size();++i){if(std::isnan(a[i])!=std::isnan(b[i]))return false;if(!std::isnan(a[i])&&a[i]!=b[i])return false;}return true;}   // spin-up days are NaN in both
static double nseOf(const std::vector<double>& o,const std::vector<double>& p,const std::vector<size_t>& rows){double m=0;for(auto r:rows)m+=o[r];m/=rows.size();double a=0,b=0;for(auto r:rows){a+=(o[r]-p[r])*(o[r]-p[r]);b+=(o[r]-m)*(o[r]-m);}return 1-a/b;}
int main(int argc,char** argv){
    const WaterBalanceParams P{0.13250693065723673,387.1186154769636,4.0,2.5,0.6876767656207444,230.0,0.714410703346211,0.002,0.002};
    std::vector<double> rain;std::vector<int> doy,year;series(3000,rain,doy,year);
    // 1. the C++ water balance equals the Python reference (analysis_20261206/daily_hybrid.sim) on a deterministic series
    {const auto q=simulateWaterBalance(P,rain,doy);double s=0;for(double v:q)s+=v;
     CHECK(std::fabs(s-1948.912846941635)<1e-8);CHECK(std::fabs(q[500]-0.23757973113893638)<1e-12);CHECK(std::fabs(q[1999]-0.3583617124000663)<1e-12);CHECK(std::fabs(q[2999]-1.2929045513857091)<1e-12);}
    // 2. calibration: exactly 54 + 160*54 objective calls, deterministic for a seed, and it recovers a known truth
    std::vector<double> truthMmH(3000);{const auto q=simulateWaterBalance(P,rain,doy);for(int i=0;i<3000;++i)truthMmH[i]=q[i]/24.;}
    std::vector<bool> fitMask(3000);for(int i=0;i<3000;++i)fitMask[i]=year[i]<=2005;
    size_t calls=0;const auto cal=calibrateWaterBalance(rain,doy,truthMmH,fitMask,0,&calls);CHECK(calls==8694);
    const auto cal2=calibrateWaterBalance(rain,doy,truthMmH,fitMask,0);CHECK(cal==cal2);
    {const auto q=simulateWaterBalance(cal,rain,doy);std::vector<double> q24(3000),qs(3000);std::vector<size_t> rows;for(int i=0;i<3000;++i){q24[i]=truthMmH[i]*24;qs[i]=q[i];if(i>=kSpinUpDays&&fitMask[i])rows.push_back(i);}
     CHECK(nseOf(q24,qs,rows)>0.97);for(int d=0;d<9;++d)CHECK(cal[d]>=waterBalanceLower()[d]&&cal[d]<=waterBalanceUpper()[d]);}
    // 3. neural methods on a synthetic truth that the baseline only approximately captures (misspecified baseline parameters)
    WaterBalanceParams Q=P;Q[1]=250;Q[6]=0.5;Q[0]=0.05;const auto truth=simulateWaterBalance(Q,rain,doy);std::vector<double> qObs(3000),baseMmH(3000);const auto bs=simulateWaterBalance(P,rain,doy);
    for(int i=0;i<3000;++i){qObs[i]=truth[i]/24.;baseMmH[i]=bs[i]/24.;}
    std::vector<bool> fit(3000);for(int i=0;i<3000;++i)fit[i]=year[i]<=2005;std::vector<size_t> score;for(int i=0;i<3000;++i)if(year[i]>2005&&i>=kSpinUpDays)score.push_back(i);
    for(int lstm=0;lstm<2;++lstm){
        const int ep=lstm?25:120;
        const auto plain=trainDailyNetwork(lstm,false,42,rain,doy,qObs,fit,{},ep);const auto hyb=trainDailyNetwork(lstm,true,42,rain,doy,qObs,fit,baseMmH,ep);
        const auto plainAgain=trainDailyNetwork(lstm,false,42,rain,doy,qObs,fit,{},ep);const double np=nseOf(qObs,plain,score),nh=nseOf(qObs,hyb,score),nb=nseOf(qObs,baseMmH,score);
        std::cout<<(lstm?"LSTM":"FFN ")<<" synthetic holdout NSE: baseline "<<nb<<"  plain "<<np<<"  residual hybrid "<<nh<<"\n";
        CHECK(sameSeries(plain,plainAgain));                       // deterministic for a seed
        CHECK(np>0.3);CHECK(nh>nb);                     // the correction improves a misspecified baseline
        for(size_t r:score){CHECK(plain[r]>=0&&hyb[r]>=0&&std::isfinite(plain[r])&&std::isfinite(hyb[r]));}
        // rain-only: changing observed discharge AFTER the fit window cannot change any prediction
        auto q2=qObs;for(int i=0;i<3000;++i)if(year[i]>2005)q2[i]=qObs[i]*3+1;
        const auto hyb2=trainDailyNetwork(lstm,true,42,rain,doy,q2,fit,baseMmH,ep);CHECK(sameSeries(hyb,hyb2));
    }
    // 4. driver: five methods through runDailyMethod on the synthetic table
    {DailyTable t;t.rain=rain;t.doy=doy;t.year=year;t.q=qObs;for(int i=0;i<3000;++i)t.date.push_back("2000-01-01");FiveMethodOptions o;o.seeds={42,43};o.epochsOverride=30;
     for(auto m:{DailyMethod::PhysicalBaseline,DailyMethod::Ffn,DailyMethod::FfnHybrid,DailyMethod::Lstm,DailyMethod::LstmHybrid}){
        const auto r=runDailyMethod(t,m,2005,2006,2008,o);std::cout<<r.description<<": NSE "<<r.run.overall.nse<<" PBIAS "<<r.run.overall.pbias<<" n="<<r.run.overall.n<<"\n";
        CHECK(std::isfinite(r.run.overall.nse)&&r.run.overall.n>700);CHECK(r.haveParameters==methodUsesBaseline(m));CHECK(!methodIsNeural(m)||r.perSeed.size()==2);}
     bool threw=false;try{runDailyMethod(t,DailyMethod::Ffn,2008,2006,2009,o);}catch(const std::invalid_argument&){threw=true;}CHECK(threw);   // scoring may not overlap the fit years
    }
    // 5. real files: regression against the closed trainer's saved predictions, and a real-data smoke run
    if(argc>=3){
        const auto t=loadDailyCsv(argv[1]);std::vector<bool> fd(t.rain.size());for(size_t i=0;i<fd.size();++i)fd[i]=t.year[i]<=2014;
        const auto p=trainDailyNetwork(false,false,42,t.rain,t.doy,t.q,fd,{});
        std::ifstream in(argv[2]);std::string line;std::getline(in,line);double maxd=0;size_t n=0;
        while(std::getline(in,line)){std::vector<std::string> f;std::stringstream s(line);std::string tok;while(std::getline(s,tok,','))f.push_back(tok);
            size_t k=0;for(;k<t.date.size();++k)if(t.date[k]==f[0])break;CHECK(k<t.date.size());if(k>=t.date.size())break;maxd=std::max(maxd,std::fabs(p[k]-std::stod(f[2])));++n;}
        std::cout<<"frozen FFN seed 42 (dev) regression: "<<n<<" days, max |difference| "<<maxd<<" mm/h\n";CHECK(n==1421);CHECK(maxd<1e-6);
    }
    std::cout<<(failures?"FAILED ":"ALL TESTS PASSED ")<<(checks-failures)<<"/"<<checks<<" checks\n";return failures?1:0;
}
