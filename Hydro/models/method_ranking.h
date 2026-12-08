#pragma once
// Plain-language ranking of the five forecast methods, computed from scores (never asserted): readable names, hybrid-vs-plain comparison per pair, tie detection, rating words.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>
namespace hydro_methods {
struct MethodScore{std::string approach;double nse=NAN,r2=NAN,pbias=NAN;int runs=1;};
struct RankedMethod{std::string approach,name,kind;double nse=NAN,r2=NAN,pbias=NAN;int runs=1,rank=0;bool tiedWithBest=false;};
struct Comparison{std::string family,pure,hybrid;double dNse=NAN;};
struct Summary{std::vector<RankedMethod> ranked;std::vector<Comparison> pairs;std::string headline,hybridLine,caution;};
inline std::string ratingWord(double nse){   // rated on the displayed 2-decimal value so "0.80" is never labelled below "very good"
    if(!std::isfinite(nse))return "not available";
    const double shown=std::round(nse*100)/100;return shown>=0.8?"very good":shown>=0.7?"good":shown>=0.5?"fair":"weak";
}
inline std::string friendlyName(const std::string& a){
    static const std::map<std::string,std::string> n={{"ffn_causal_forecast","Neural network (FFN)"},{"ffn_physical_forecast","Neural network + physics (FFN hybrid)"},{"lstm_hydrofusion","Recurrent network (LSTM)"},
        {"lstm_physical_forecast","Recurrent network + physics (LSTM hybrid)"},{"pinn_causal_forecast","Physics-only comparator"}};
    const auto it=n.find(a);return it==n.end()?a:it->second;
}
inline std::string kindOf(const std::string& a){return a=="ffn_physical_forecast"||a=="lstm_physical_forecast"?"hybrid":a=="pinn_causal_forecast"?"physics only":"plain neural network";}
inline std::string fmt(double v,int d){char b[32];std::snprintf(b,sizeof b,"%.*f",d,v);return b;}
inline std::string signedFmt(double v,int d){const double scale=std::pow(10.,d);if(std::round(v*scale)==0)return fmt(0.,d);char b[32];std::snprintf(b,sizeof b,"%+.*f",d,v);return b;}   // a difference that rounds to zero is shown as 0.00, never -0.00
// tieThreshold: a fixed NSE cutoff, not a statistical test; methods within it of the best are reported as "within 0.03 NSE of the best" and make no claim about uncertainty.
inline Summary summarize(const std::vector<MethodScore>& in,double tieThreshold=0.03){
    Summary s;for(const auto& m:in){RankedMethod r;r.approach=m.approach;r.name=friendlyName(m.approach);r.kind=kindOf(m.approach);r.nse=m.nse;r.r2=m.r2;r.pbias=m.pbias;r.runs=m.runs;s.ranked.push_back(r);}
    std::stable_sort(s.ranked.begin(),s.ranked.end(),[](const RankedMethod& a,const RankedMethod& b){const bool an=std::isfinite(a.nse),bn=std::isfinite(b.nse);if(an!=bn)return an;return an&&a.nse>b.nse;});
    for(size_t i=0;i<s.ranked.size();++i)s.ranked[i].rank=int(i)+1;
    if(s.ranked.empty()||!std::isfinite(s.ranked[0].nse)){s.headline="No usable scores were found.";return s;}
    const auto& best=s.ranked[0];std::vector<std::string> tied;
    for(size_t i=1;i<s.ranked.size();++i)if(std::isfinite(s.ranked[i].nse)&&best.nse-s.ranked[i].nse<tieThreshold){s.ranked[i].tiedWithBest=true;tied.push_back(s.ranked[i].name);}
    s.headline="Best: "+best.name+" — NSE "+fmt(best.nse,2)+" ("+ratingWord(best.nse)+").";
    if(!tied.empty()){s.headline+=" "+std::to_string(tied.size())+" other method"+(tied.size()>1?"s are":" is")+" within "+fmt(tieThreshold,2)+" NSE of it: ";for(size_t i=0;i<tied.size();++i)s.headline+=(i?", ":"")+tied[i];s.headline+=".";}
    std::map<std::string,const RankedMethod*> by;for(const auto& r:s.ranked)by[r.approach]=&r;
    for(const auto& p:std::vector<std::pair<std::string,std::pair<std::string,std::string>>>{{"FFN",{"ffn_causal_forecast","ffn_physical_forecast"}},{"LSTM",{"lstm_hydrofusion","lstm_physical_forecast"}}}){
        const auto a=by.find(p.second.first),b=by.find(p.second.second);
        if(a!=by.end()&&b!=by.end()&&std::isfinite(a->second->nse)&&std::isfinite(b->second->nse))s.pairs.push_back({p.first,p.second.first,p.second.second,b->second->nse-a->second->nse});
    }
    if(!s.pairs.empty()){
        int higher=0,clear=0;std::string parts;for(size_t i=0;i<s.pairs.size();++i){const auto& c=s.pairs[i];parts+=(i?", ":"")+c.family+" "+signedFmt(c.dNse,2);higher+=c.dNse>0;clear+=std::fabs(c.dNse)>=tieThreshold;}
        s.hybridLine="Physics-informed (hybrid) minus its plain network, in NSE: "+parts+" — the hybrid is higher in "+std::to_string(higher)+" of "+std::to_string(s.pairs.size())+" pairs. "+(best.kind=="hybrid"?"The top-ranked method is a hybrid.":"The top-ranked method is not a hybrid.");
        if(clear<int(s.pairs.size()))s.caution="Differences smaller than "+fmt(tieThreshold,2)+" NSE are not treated as a clear difference here (a fixed cutoff, not a statistical test), so for "+(clear==0?"every pair":"some pairs")+" there is no clear winner; judge hybrids over several runs and years, not one.";
    }
    return s;
}
}
