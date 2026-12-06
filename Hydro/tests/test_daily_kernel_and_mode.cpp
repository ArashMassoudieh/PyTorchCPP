// Cross-checks the C++ DailyKernelModel against predictions dumped from daily_simulation_reference.py and exercises mode selection.
//   test_daily_kernel_and_mode DAILY.csv REF_DEV.csv REF_CONFIRM.csv
#include "../models/daily_kernel_model.h"
#include "../models/prediction_mode.h"
#include "../models/daily_simulation_run.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
using namespace hydro_daily;using namespace hydro_mode;
static int failures=0;
#define CHECK(c) do{if(!(c)){std::cerr<<"FAIL line "<<__LINE__<<": "#c"\n";++failures;}}while(0)
struct Daily{std::vector<double> rain,q;std::vector<int> doy,year,month;};
static Daily loadDaily(const char* path){
    Daily d;std::ifstream in(path);std::string line;std::getline(in,line);
    while(std::getline(in,line)){
        std::vector<std::string> f;std::stringstream s(line);std::string t;while(std::getline(s,t,','))f.push_back(t);
        int y,m,dd;std::sscanf(f[0].c_str(),"%d-%d-%d",&y,&m,&dd);d.year.push_back(y);d.month.push_back(m);d.doy.push_back(dayOfYear(y,m,dd));
        d.rain.push_back(std::stod(f[1]));d.q.push_back(f.size()>2&&!f[2].empty()?std::stod(f[2]):std::nan(""));
    }
    return d;
}
static void compare(const Daily& d,const char* refPath,int fitEndYear,const char* label){
    std::ifstream in(refPath);std::string line;std::getline(in,line);std::vector<double> ref;std::vector<int> score;
    while(std::getline(in,line)){std::stringstream s(line);std::string a,b,c;std::getline(s,a,',');std::getline(s,b,',');std::getline(s,c,',');ref.push_back(std::stod(a));score.push_back(std::stoi(c));}
    CHECK(ref.size()==d.rain.size());
    std::vector<bool> fit(d.rain.size());for(size_t i=0;i<fit.size();++i)fit[i]=d.year[i]<=fitEndYear;
    DailyKernelModel m;m.fit(d.rain,d.doy,d.q,fit);const auto p=m.predict(d.rain,d.doy);
    double maxDiff=0;for(size_t i=0;i<p.size();++i)maxDiff=std::max(maxDiff,std::fabs(p[i]-ref[i]));
    double sse=0,sst=0,so=0,sp=0;size_t n=0;for(size_t i=0;i<p.size();++i)if(score[i]&&std::isfinite(d.q[i])){so+=d.q[i];sp+=p[i];++n;}
    const double mo=so/n;for(size_t i=0;i<p.size();++i)if(score[i]&&std::isfinite(d.q[i])){sse+=(p[i]-d.q[i])*(p[i]-d.q[i]);sst+=(d.q[i]-mo)*(d.q[i]-mo);}
    std::cout<<label<<": max|C++ - Python| = "<<maxDiff<<" mm/h, NSE "<<1-sse/sst<<", PBIAS "<<100*(sp-so)/so<<"% (n="<<n<<")\n";
    CHECK(maxDiff<1e-6);
}
int main(int argc,char** argv){
    if(argc!=4){std::cerr<<"usage: DAILY.csv REF_DEV.csv REF_CONFIRM.csv\n";return 2;}
    const auto d=loadDaily(argv[1]);compare(d,argv[2],2014,"dev (fit<=2014)");compare(d,argv[3],2018,"confirm (fit<=2018)");
    // end-to-end driver (same numbers as the frozen confirm window: fit<=2018, score 2019-2021)
    {const auto t=hydro_daily::loadDailyCsv(argv[1]);const auto r=hydro_daily::runDaily(t,2018,2019,2021);
     std::cout<<hydro_daily::formatReport(r,2018,2019,2021);
     CHECK(std::fabs(r.overall.nse-0.82608)<1e-4&&std::fabs(r.overall.pbias-6.14998)<1e-3&&r.overall.n==1045&&r.perYear.size()==3&&std::isfinite(r.perYearPbiasStd));
     bool bad=false;try{hydro_daily::runDaily(t,2018,2018,2021);}catch(const std::invalid_argument&){bad=true;}CHECK(bad);
     bad=false;try{hydro_daily::runDaily(t,2008,2009,2010);}catch(const std::invalid_argument&){bad=true;}CHECK(bad);}
    // mode selection
    auto s=selectMode({1.,true,{}});CHECK(s.mode==PredictionMode::HourlyForecast&&!s.overridden&&s.warning.empty());
    s=selectMode({1.,false,{}});CHECK(s.mode==PredictionMode::DailySimulation);
    s=selectMode({24.,true,{}});CHECK(s.mode==PredictionMode::DailySimulation);
    s=selectMode({720.,true,{}});CHECK(s.mode==PredictionMode::DailySimulation);
    s=selectMode({1.,true,PredictionMode::DailySimulation});CHECK(s.mode==PredictionMode::DailySimulation&&s.overridden&&!s.warning.empty());
    s=selectMode({1.,false,PredictionMode::HourlyForecast});CHECK(s.mode==PredictionMode::HourlyForecast&&s.overridden&&!s.warning.empty());
    s=selectMode({24.,false,PredictionMode::DailySimulation});CHECK(s.mode==PredictionMode::DailySimulation&&!s.overridden&&s.warning.empty());
    bool threw=false;try{selectMode({0.,true,{}});}catch(const std::invalid_argument&){threw=true;}CHECK(threw);
    std::cout<<(failures?"FAILED":"ALL TESTS PASSED")<<"\n";return failures?1:0;
}
