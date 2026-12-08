#include "../models/method_ranking.h"
#include <iostream>
using namespace hydro_methods;
static int fails=0,checks=0;
static void expect(const char* n,bool ok){++checks;if(!ok){std::cerr<<"FAIL: "<<n<<"\n";++fails;}}
static bool has(const std::string& s,const std::string& f){return s.find(f)!=std::string::npos;}
int main(){
    expect("rating thresholds on the displayed value",ratingWord(0.796)=="very good"&&ratingWord(0.794)=="good"&&ratingWord(0.62)=="fair"&&ratingWord(0.2)=="weak"&&ratingWord(NAN)=="not available");
    expect("friendly names + kinds",friendlyName("lstm_physical_forecast")=="Recurrent network + physics (LSTM hybrid)"&&kindOf("lstm_physical_forecast")=="hybrid"&&kindOf("ffn_causal_forecast")=="plain neural network"&&kindOf("pinn_causal_forecast")=="physics only"&&friendlyName("custom_model")=="custom_model");
    {   // the closed 4-year-arm numbers: hybrids first, LSTM hybrid best, LSTM close behind
        auto s=summarize({{"ffn_causal_forecast",.469},{"ffn_physical_forecast",.575},{"lstm_hydrofusion",.593},{"lstm_physical_forecast",.621},{"pinn_causal_forecast",.431}});
        expect("ranked by computed NSE",s.ranked[0].approach=="lstm_physical_forecast"&&s.ranked[1].approach=="lstm_hydrofusion"&&s.ranked[2].approach=="ffn_physical_forecast"&&s.ranked[4].approach=="pinn_causal_forecast"&&s.ranked[3].rank==4);
        expect("tie detection: LSTM (0.593) is within 0.03 of 0.621, FFN hybrid (0.575) is not",s.ranked[1].tiedWithBest&&!s.ranked[2].tiedWithBest);
        expect("headline names the best and the tie",has(s.headline,"Recurrent network + physics")&&has(s.headline,"0.62")&&has(s.headline,"fair")&&has(s.headline,"within 0.03 NSE of it"));
        expect("pairs: FFN +0.11, LSTM +0.03; hybrid higher in 2 of 2; top is a hybrid",s.pairs.size()==2&&has(s.hybridLine,"FFN +0.11")&&has(s.hybridLine,"LSTM +0.03")&&has(s.hybridLine,"2 of 2")&&has(s.hybridLine,"is a hybrid"));
        expect("caution appears when a difference is below the tie threshold (LSTM pair 0.028)",has(s.caution,"no clear winner"));
    }
    {   // a case where the plain network wins: the app must say so, not assume hybrids win
        auto s=summarize({{"ffn_causal_forecast",.70},{"ffn_physical_forecast",.62},{"lstm_hydrofusion",.66},{"lstm_physical_forecast",.50},{"pinn_causal_forecast",.30}});
        expect("plain network best -> says the top method is NOT a hybrid and hybrids lower in 0 of 2",has(s.hybridLine,"is not a hybrid")&&has(s.hybridLine,"0 of 2")&&has(s.hybridLine,"FFN -0.08"));
        expect("no caution when both differences are clear",s.caution.empty());
    }
    { auto s=summarize({{"ffn_causal_forecast",.5},{"ffn_physical_forecast",NAN}});expect("NaN ranks last; no pair when one score is missing",s.ranked.back().approach=="ffn_physical_forecast"&&s.pairs.empty()&&s.hybridLine.empty()); }
    { auto s=summarize({{"ffn_causal_forecast",.5840},{"ffn_physical_forecast",.5834},{"lstm_hydrofusion",.650},{"lstm_physical_forecast",.661}});expect("a difference that rounds to zero prints 0.00, not -0.00",has(s.hybridLine,"FFN 0.00")&&!has(s.hybridLine,"-0.00")&&has(s.hybridLine,"LSTM +0.01")); }
    { auto s=summarize({});expect("empty input handled",s.headline=="No usable scores were found."&&s.ranked.empty()); }
    { auto s=summarize({{"lstm_hydrofusion",.6}});expect("single method: no tie list, no hybrid line",!has(s.headline,"tied")&&s.hybridLine.empty()); }
    { auto s=summarize({{"ffn_causal_forecast",.6},{"lstm_hydrofusion",.6}});expect("equal scores keep input order and tie",s.ranked[0].approach=="ffn_causal_forecast"&&s.ranked[1].tiedWithBest); }
    std::cout<<(fails?"FAILED ":"ALL TESTS PASSED ")<<(checks-fails)<<"/"<<checks<<"\n";return fails?1:0;
}
