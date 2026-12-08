// Facade test (Qt-free): method list, labels, error handling, and one real fast run through the facade.
//   test_daily_methods_facade [DAILY.csv]
#include "../models/daily_methods_facade.h"
#include <cmath>
#include <iostream>
static int failures=0,checks=0;
#define CHECK(c) do{++checks;if(!(c)){std::cerr<<"FAIL line "<<__LINE__<<": "#c"\n";++failures;}}while(0)
int main(int argc,char** argv){
    using namespace hydro_daily_facade;
    CHECK(methodCount()==6);std::string all;for(int i=0;i<6;++i){CHECK(std::string(methodLabel(i)).size()>2&&std::string(methodTimeNote(i)).size()>2);all+=methodLabel(i);}
    CHECK(std::string(methodLabel(0))=="Physical baseline"&&std::string(methodLabel(1))=="FFN"&&std::string(methodLabel(2))=="FFN hybrid"&&std::string(methodLabel(3))=="LSTM"&&std::string(methodLabel(4))=="LSTM hybrid");
    bool threw=false;try{methodLabel(6);}catch(const std::invalid_argument&){threw=true;}CHECK(threw);
    threw=false;try{run("/nonexistent/daily.csv",0,2018,2019,2021);}catch(const std::exception&){threw=true;}CHECK(threw);
    if(argc>1){
        const auto k=run(argv[1],5,2018,2019,2023);CHECK(k.report.find("NSE 0.811")!=std::string::npos);CHECK(k.dates.size()==k.prediction.size());          // kernel reference, identical to the paper's earlier value
        const auto p=run(argv[1],0,2018,2019,2023);CHECK(p.report.find("Physical baseline")!=std::string::npos&&p.report.find("NSE 0.72")!=std::string::npos&&p.report.find("imperv=")!=std::string::npos);
        bool bad=false;try{run(argv[1],0,2019,2019,2020);}catch(const std::invalid_argument&){bad=true;}CHECK(bad);                                          // scoring may not overlap the fit years
        std::cout<<p.report;
    }
    std::cout<<(failures?"FAILED ":"ALL TESTS PASSED ")<<(checks-failures)<<"/"<<checks<<" checks\n";return failures?1:0;
}
