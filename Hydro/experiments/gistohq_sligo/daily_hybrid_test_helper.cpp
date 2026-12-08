// TEST-ONLY helper for the D2 correction-round regressions (not part of the production build). Subcommands:
//   nan-weights FAMILY WEIGHTS_IN NEW_WEIGHTS_OUT MODE(all-nan|one-nan|inf)   write a weights archive with non-finite parameters
//   finite-selftest                                                           unit-test requireFiniteTensor / requireFiniteModule
#include "daily_hybrid_common.h"
using namespace dailyhyb;
static int checks = 0, failures = 0;
template <class F> static void mustThrow(const char* name, F f) { ++checks; try { f(); std::cerr << "FAIL (no throw): " << name << '\n'; ++failures; } catch (const std::exception&) {} }
int main(int argc, char** argv) { try {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "nan-weights" && argc == 6) {
        const bool lstm = std::string(argv[2]) == "lstm"; Net net(lstm, lstm ? static_cast<int>(kLstmChannels.size()) : static_cast<int>(kFfnChannels.size()));
        torch::serialize::InputArchive in; in.load_from(argv[3]); net.load(in); torch::NoGradGuard g; const std::string mode = argv[5]; bool first = true;
        for (auto& p : net.parameters()) {
            if (mode == "all-nan") p.fill_(std::numeric_limits<double>::quiet_NaN());
            else if (mode == "inf") p.fill_(std::numeric_limits<double>::infinity());
            else if (mode == "one-nan" && first) { p.view(-1)[0] = std::numeric_limits<double>::quiet_NaN(); first = false; }
        }
        torch::serialize::OutputArchive out; net.save(out); out.save_to(argv[4]); std::cout << "WROTE " << argv[4] << "\n"; return 0;
    }
    if (cmd == "finite-selftest") {
        const auto good = torch::ones({3}), nan = torch::tensor({1.f, std::numeric_limits<float>::quiet_NaN()}), inf = torch::tensor({1.f, std::numeric_limits<float>::infinity()});
        ++checks; requireFiniteTensor(good, "good");
        mustThrow("NaN tensor", [&] { requireFiniteTensor(nan, "x"); }); mustThrow("Inf tensor", [&] { requireFiniteTensor(inf, "x"); });
        Net net(false, static_cast<int>(kFfnChannels.size())); ++checks; requireFiniteModule(net, "fresh net");
        { torch::NoGradGuard g; net.parameters()[0].view(-1)[0] = std::numeric_limits<double>::quiet_NaN(); }
        mustThrow("NaN parameter", [&] { requireFiniteModule(net, "net"); });
        { torch::NoGradGuard g; net.parameters()[0].view(-1)[0] = 0.0; net.parameters()[1].view(-1)[0] = std::numeric_limits<double>::infinity(); }
        mustThrow("Inf parameter", [&] { requireFiniteModule(net, "net"); });
        // documents the original defect: std::max(0., NaN) == 0
        ++checks; if (std::max(0., std::numeric_limits<double>::quiet_NaN()) != 0.0) { std::cerr << "FAIL: expected std::max(0,NaN)==0\n"; ++failures; }
        std::cout << (failures ? "FAILED " : "ALL PASSED ") << (checks - failures) << "/" << checks << "\n"; return failures ? 1 : 0;
    }
    throw std::invalid_argument("usage: nan-weights|finite-selftest");
} catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; } }
