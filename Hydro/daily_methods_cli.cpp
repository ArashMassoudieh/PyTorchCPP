// Command-line driver for HydroPINN's daily-simulation mode with the five methods (Qt-free).
//   daily_methods_cli METHOD DAILY.csv FIT_END_YEAR SCORE_START_YEAR SCORE_END_YEAR OUT_DIR [CALIBRATION_SEED]
//   METHOD: physical | ffn | ffn_hybrid | lstm | lstm_hybrid | kernel
// Writes OUT_DIR/predictions.csv (date,observed_mm_h,predicted_mm_h[,seed42,seed43,seed44]), OUT_DIR/report.txt and, for methods that use the baseline, OUT_DIR/baseline_params.txt.
// Refuses an existing OUT_DIR. Fits strictly on years <= FIT_END_YEAR; rain only (no observed discharge input).
#include "models/daily_five_methods.h"
#include <filesystem>
#include <iomanip>
#include <iostream>
using namespace hydro_daily;
int main(int argc,char** argv){try{
    if(argc<7||argc>8)throw std::invalid_argument("Usage: daily_methods_cli METHOD DAILY.csv FIT_END_YEAR SCORE_START_YEAR SCORE_END_YEAR OUT_DIR [CALIBRATION_SEED]");
    const std::string name=argv[1];DailyMethod m;
    if(name=="physical")m=DailyMethod::PhysicalBaseline;else if(name=="ffn")m=DailyMethod::Ffn;else if(name=="ffn_hybrid")m=DailyMethod::FfnHybrid;else if(name=="lstm")m=DailyMethod::Lstm;
    else if(name=="lstm_hybrid")m=DailyMethod::LstmHybrid;else if(name=="kernel")m=DailyMethod::KernelReference;else throw std::invalid_argument("Unknown method "+name);
    const int fitEnd=std::stoi(argv[3]),s0=std::stoi(argv[4]),s1=std::stoi(argv[5]);const std::filesystem::path out=argv[6];
    if(std::filesystem::exists(out))throw std::invalid_argument("Refusing existing output directory");
    FiveMethodOptions opt;if(argc==8)opt.calibrationSeed=std::stoi(argv[7]);
    const auto t=loadDailyCsv(argv[2]);if(t.date.back()>="2023-10-15")throw std::runtime_error("Daily file reaches the reserved period");
    const auto r=runDailyMethod(t,m,fitEnd,s0,s1,opt);
    std::filesystem::create_directories(out);
    {std::ofstream f(out/"predictions.csv");f<<std::setprecision(17)<<"date,observed_mm_h,predicted_mm_h";for(size_t k=0;k<r.perSeed.size();++k)f<<",seed"<<opt.seeds[k];f<<"\n";
     for(size_t i=0;i<t.rain.size();++i)if(t.year[i]>=s0&&t.year[i]<=s1&&std::isfinite(t.q[i])){f<<t.date[i]<<','<<t.q[i]<<','<<r.run.prediction[i];for(const auto& s:r.perSeed)f<<','<<s[i];f<<"\n";}}
    {std::ofstream f(out/"report.txt");f<<r.description<<"\n"<<formatReport(r.run,fitEnd,s0,s1);}
    if(r.haveParameters){std::ofstream f(out/"baseline_params.txt");f<<std::setprecision(17);static const char* k[9]={"imperv","C","g","e0","e1","phi","kf","kp","ks"};for(int i=0;i<9;++i)f<<k[i]<<'='<<r.parameters[i]<<"\n";f<<"calibration_seed="<<opt.calibrationSeed<<"\nfit_end_year="<<fitEnd<<"\n";}
    std::cout<<r.description<<": NSE "<<r.run.overall.nse<<" R2 "<<r.run.overall.r2<<" PBIAS "<<r.run.overall.pbias<<" n="<<r.run.overall.n<<"\n";
}catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}}
