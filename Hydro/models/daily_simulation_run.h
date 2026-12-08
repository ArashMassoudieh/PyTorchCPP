#pragma once
// Qt-free driver for the daily simulation mode: load a daily CSV, fit strictly before the scoring years, score overall and per year.
// CSV schema: day_start_utc,rain_mm,q_mm_h[,...]   (q_mm_h empty on days without observed flow). Day = local standard day.
#include "daily_csv_check.h"
#include "daily_kernel_model.h"
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
namespace hydro_daily {
struct DailyTable{std::vector<double> rain,q;std::vector<int> doy,year;std::vector<std::string> date;};
struct Score{double nse=NAN,r2=NAN,pbias=NAN;size_t n=0;};
struct DailyRun{std::vector<double> prediction;Score overall;std::map<int,Score> perYear;double perYearPbiasStd=NAN;};
inline int dayOfYear(int y,int m,int d){static const int cum[]={0,31,59,90,120,151,181,212,243,273,304,334};const bool leap=(y%4==0&&y%100!=0)||y%400==0;return cum[m-1]+d+((leap&&m>2)?1:0);}
inline DailyTable loadDailyCsv(const std::string& path){
    const auto check=checkDailyCsv(path,kSpinUpDays+400);   // strict plain-language validation first (junk numbers, gaps, duplicates, negatives)
    if(!check.ok)throw std::runtime_error(check.problems.front());
    std::ifstream in(path);if(!in)throw std::runtime_error("Cannot open daily CSV: "+path);
    std::string line;std::getline(in,line);if(line.rfind("day_start_utc,rain_mm,q_mm_h",0)!=0)throw std::runtime_error("Daily CSV must start with day_start_utc,rain_mm,q_mm_h");
    DailyTable t;
    while(std::getline(in,line)){
        if(line.empty())continue;
        std::vector<std::string> f;std::stringstream s(line);std::string tok;while(std::getline(s,tok,','))f.push_back(tok);
        int y,m,d;if(f.size()<2||std::sscanf(f[0].c_str(),"%d-%d-%d",&y,&m,&d)!=3||m<1||m>12||d<1||d>31)throw std::runtime_error("Bad daily CSV row: "+line);
        const double rain=std::stod(f[1]);if(!std::isfinite(rain)||rain<0)throw std::runtime_error("Rain must be finite and non-negative: "+line);
        t.date.push_back(f[0].substr(0,10));t.year.push_back(y);t.doy.push_back(dayOfYear(y,m,d));t.rain.push_back(rain);t.q.push_back(f.size()>2&&!f[2].empty()?std::stod(f[2]):std::nan(""));
    }
    if(t.rain.size()<kSpinUpDays+400)throw std::runtime_error("Daily CSV too short");
    return t;
}
inline Score scoreSeries(const std::vector<double>& obs,const std::vector<double>& pred){
    Score s;double so=0,sp=0;for(size_t i=0;i<obs.size();++i){so+=obs[i];sp+=pred[i];}s.n=obs.size();if(!s.n)return s;
    const double mo=so/s.n,mp=sp/s.n;double sse=0,sst=0,spp=0,cov=0;
    for(size_t i=0;i<obs.size();++i){sse+=(pred[i]-obs[i])*(pred[i]-obs[i]);sst+=(obs[i]-mo)*(obs[i]-mo);spp+=(pred[i]-mp)*(pred[i]-mp);cov+=(obs[i]-mo)*(pred[i]-mp);}
    s.nse=sst>0?1-sse/sst:NAN;s.r2=(sst>0&&spp>0)?cov*cov/(sst*spp):NAN;s.pbias=so>0?100*(sp-so)/so:NAN;return s;
}
// Fits on days with year<=fitEndYear (after spin-up) and scores years scoreStartYear..scoreEndYear (> fitEndYear) on days with observed flow.
inline DailyRun runDaily(const DailyTable& t,int fitEndYear,int scoreStartYear,int scoreEndYear){
    if(!(fitEndYear<scoreStartYear&&scoreStartYear<=scoreEndYear))throw std::invalid_argument("Scoring years must come strictly after the fit years.");
    std::vector<bool> fit(t.rain.size());size_t nFit=0;
    for(size_t i=0;i<fit.size();++i){fit[i]=t.year[i]<=fitEndYear;if(fit[i]&&i>=kSpinUpDays&&std::isfinite(t.q[i]))++nFit;}
    if(nFit<800)throw std::invalid_argument("Fit period needs at least 800 days with observed flow.");
    DailyKernelModel m;m.fit(t.rain,t.doy,t.q,fit);DailyRun r;r.prediction=m.predict(t.rain,t.doy);
    std::vector<double> o,p;std::map<int,std::pair<std::vector<double>,std::vector<double>>> by;
    for(size_t i=0;i<t.rain.size();++i)if(t.year[i]>=scoreStartYear&&t.year[i]<=scoreEndYear&&std::isfinite(t.q[i])){o.push_back(t.q[i]);p.push_back(r.prediction[i]);by[t.year[i]].first.push_back(t.q[i]);by[t.year[i]].second.push_back(r.prediction[i]);}
    if(o.empty())throw std::invalid_argument("No observed flow in the scoring years.");
    r.overall=scoreSeries(o,p);std::vector<double> pb;for(auto& kv:by){r.perYear[kv.first]=scoreSeries(kv.second.first,kv.second.second);pb.push_back(r.perYear[kv.first].pbias);}
    if(pb.size()>1){double mu=0;for(double v:pb)mu+=v;mu/=pb.size();double ss=0;for(double v:pb)ss+=(v-mu)*(v-mu);r.perYearPbiasStd=std::sqrt(ss/pb.size());}
    return r;
}
inline std::string formatReport(const DailyRun& r,int fitEnd,int s0,int s1){
    char b[256];std::string out;std::snprintf(b,sizeof b,"Daily simulation (rain only). Fit through %d, scored %d-%d.\n",fitEnd,s0,s1);out+=b;
    std::snprintf(b,sizeof b,"Overall: NSE %.3f  R² %.3f  PBIAS %+.1f%%  (n=%zu days)\n",r.overall.nse,r.overall.r2,r.overall.pbias,r.overall.n);out+=b;
    for(const auto& kv:r.perYear){std::snprintf(b,sizeof b,"  %d: NSE %.3f  PBIAS %+.1f%%  (n=%zu)\n",kv.first,kv.second.nse,kv.second.pbias,kv.second.n);out+=b;}
    if(std::isfinite(r.perYearPbiasStd)){std::snprintf(b,sizeof b,"Year-to-year spread of volume bias: std %.1f points. In the development study it tracked the annual runoff ratio and could not be removed by recalibration; judge PBIAS over several years, not one.\n",r.perYearPbiasStd);out+=b;}
    return out;
}
}
