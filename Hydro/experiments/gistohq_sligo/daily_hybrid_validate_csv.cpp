// D2 input gate: validates a daily CSV with the SAME strict reader the trainer/verifier/probe use (header, five fields, 05:00 UTC stamps, valid calendar, one day per row,
// strict numerics, no negative rain/discharge). Reads one file, writes nothing.   daily_hybrid_validate_csv DAILY.csv
#include "daily_hybrid_common.h"
using namespace dailyhyb;
int main(int argc, char** argv) { try {
    if (argc != 2) throw std::invalid_argument("Pass daily.csv");
    const auto days = loadDaily(argv[1]); size_t valid = 0; for (const auto& d : days) valid += d.valid;
    std::cout << "VALID rows=" << days.size() << " first=" << days.front().date << " last=" << days.back().date << " with_discharge=" << valid << " sha256=" << sha256File(argv[1]) << "\n";
} catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; } }
