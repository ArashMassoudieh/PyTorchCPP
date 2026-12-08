#pragma once
// Qt-free facade over the daily five-method mode (models/daily_five_methods.h) so GUI code never has to include libtorch directly.
// Method ids: 0 physical baseline, 1 FFN, 2 FFN hybrid, 3 LSTM, 4 LSTM hybrid, 5 kernel reference (fast; not one of the five).
#include <string>
#include <vector>
namespace hydro_daily_facade {
struct Result{std::vector<double> prediction;   // mm/h for every day of the CSV (NaN during the 128-day spin-up for neural methods)
              std::vector<std::string> dates;std::string report;};
int methodCount();
const char* methodLabel(int id);
const char* methodTimeNote(int id);   // rough run time on one core
// Fits strictly on years <= fitEndYear and scores years scoreStartYear..scoreEndYear on days with observed flow; throws std::exception on bad input.
Result run(const std::string& csvPath,int methodId,int fitEndYear,int scoreStartYear,int scoreEndYear,const std::string& checkpointDirectory="");
}
