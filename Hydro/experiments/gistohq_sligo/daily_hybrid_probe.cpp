// D2 cross-check probe: dumps the C++ reference features (15), the rain-only physics channels (4) and raw physics outputs per day, for comparison with
// analysis_20261206/daily_hybrid.py::sim and daily_simulation_reference.py::design on SYNTHETIC data.  daily_hybrid_probe PHYSICS_PARAMS.txt DAILY.csv NEW_OUT.csv
#include "daily_hybrid_common.h"
#include <filesystem>
using namespace dailyhyb;
int main(int argc, char** argv) { try {
    if (argc != 4) throw std::invalid_argument("Pass physics_params.txt daily.csv new_out.csv");
    if (std::filesystem::exists(argv[3])) throw std::invalid_argument("Refusing existing output");
    const auto days = loadDaily(argv[2]); const auto pf = readPhysicsFile(argv[1]); auto P = prepare(days, pf.p, false);
    std::ofstream o(argv[3]); o << std::setprecision(17) << "date"; for (int j = 0; j < 15; ++j) o << ",f" << j; o << ",phys_q_mm_day,phys_sat,phys_fast_mm_day,phys_slow_mm_day\n";
    for (size_t i = 0; i < days.size(); ++i) { o << days[i].date; for (int j = 0; j < 15; ++j) o << "," << P.feat[i][j]; o << "," << P.phys.q[i] << "," << P.phys.sat[i] << "," << P.phys.qf[i] << "," << P.phys.qg[i] << "\n"; }
    std::cout << "PROBE rows=" << days.size() << "\n";
} catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; } }
