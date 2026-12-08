#include "daily_methods_facade.h"
#include "daily_five_methods.h"
#include <cstdio>
#include <mutex>
namespace hydro_daily_facade {
namespace {
const char* kLabels[6]={"Physical baseline","FFN","FFN hybrid","LSTM","LSTM hybrid","Kernel reference (fast; not one of the five)"};
const char* kNotes[6]={"about 10 seconds","about 1 minute (three seeds)","about 1 minute (three seeds)","about 10 minutes (three seeds)","about 10 minutes (three seeds)","a few seconds"};
hydro_daily::DailyMethod methodOf(int id){
    switch(id){case 0:return hydro_daily::DailyMethod::PhysicalBaseline;case 1:return hydro_daily::DailyMethod::Ffn;case 2:return hydro_daily::DailyMethod::FfnHybrid;
        case 3:return hydro_daily::DailyMethod::Lstm;case 4:return hydro_daily::DailyMethod::LstmHybrid;case 5:return hydro_daily::DailyMethod::KernelReference;}
    throw std::invalid_argument("Unknown daily method id");
}
}
int methodCount(){return 6;}
const char* methodLabel(int id){if(id<0||id>5)throw std::invalid_argument("Unknown daily method id");return kLabels[id];}
const char* methodTimeNote(int id){if(id<0||id>5)throw std::invalid_argument("Unknown daily method id");return kNotes[id];}
Result run(const std::string& csvPath,int methodId,int fitEndYear,int scoreStartYear,int scoreEndYear,const std::string& checkpointDirectory){
    static std::mutex runMutex;std::unique_lock<std::mutex> lock(runMutex,std::try_to_lock);if(!lock.owns_lock())throw std::runtime_error("Another daily simulation is running; wait for it to finish.");
    const auto table=hydro_daily::loadDailyCsv(csvPath);hydro_daily::FiveMethodOptions options;options.checkpointDirectory=checkpointDirectory;
    if(hydro_daily::methodIsNeural(methodOf(methodId))&&checkpointDirectory.empty())throw std::invalid_argument("Choose a new model output directory for neural daily simulation.");
    const auto r=hydro_daily::runDailyMethod(table,methodOf(methodId),fitEndYear,scoreStartYear,scoreEndYear,options);
    Result out;out.prediction=r.run.prediction;out.dates=table.date;out.report=r.description+"\n"+hydro_daily::formatReport(r.run,fitEndYear,scoreStartYear,scoreEndYear);
    if(r.haveParameters){static const char* k[9]={"imperv","C","g","e0","e1","phi","kf","kp","ks"};out.report+="Calibrated physical baseline (fit window only):";char b[64];
        for(int i=0;i<9;++i){std::snprintf(b,sizeof b," %s=%.4g",k[i],r.parameters[i]);out.report+=b;}out.report+="\n";}
    return out;
}
}
