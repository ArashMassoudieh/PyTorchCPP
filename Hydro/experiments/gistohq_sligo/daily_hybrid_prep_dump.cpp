// D2 preparation dump (NO training): runs the exact preparation code the trainer and verifier use and writes, for one family, the TRAIN-only scalers, the fit/score sample dates and the
// float32 input/target tensors, so they can be cross-checked against an independent NumPy implementation.
//   daily_hybrid_prep_dump FAMILY(ffn|lstm) DAILY.csv PHYSICS_PARAMS.txt NEW_OUT_DIR
#include "daily_hybrid_common.h"
#include <filesystem>
using namespace dailyhyb;
static void dumpTensor(const std::string& path, const torch::Tensor& t) {
    const auto c = t.contiguous().to(torch::kFloat32); std::ofstream f(path, std::ios::binary); f.write(reinterpret_cast<const char*>(c.data_ptr<float>()), static_cast<std::streamsize>(c.numel() * sizeof(float)));
    f.close(); if (!f) throw std::runtime_error("Write failed " + path);
}
int main(int argc, char** argv) { try {
    if (argc != 5) throw std::invalid_argument("Pass family daily.csv physics_params.txt new_out_dir");
    const std::string family = argv[1], out = argv[4]; if (family != "ffn" && family != "lstm") throw std::invalid_argument("family must be ffn or lstm");
    if (std::filesystem::exists(out)) throw std::invalid_argument("Refusing existing output directory");
    const bool lstm = family == "lstm"; const auto days = loadDaily(argv[2]); const auto pf = readPhysicsFile(argv[3]); const auto P = prepare(days, pf.p, lstm);
    std::filesystem::create_directory(out);
    auto write = [&](const std::string& name, const std::string& text) { std::ofstream f(out + "/" + name, std::ios::binary); f << text; f.close(); if (!f) throw std::runtime_error("Write failed " + name); };
    write("scalers.csv", scalersCsv(P));
    std::ostringstream fit, score; for (int i : P.fit) fit << days[i].date << "\n"; for (int i : P.score) score << days[i].date << "\n"; write("fit_dates.txt", fit.str()); write("score_dates.txt", score.str());
    dumpTensor(out + "/xf.f32", P.xf); dumpTensor(out + "/xs.f32", P.xs); dumpTensor(out + "/yf.f32", P.yf);
    std::ostringstream sh; sh << "xf=" << P.xf.size(0) << (lstm ? "x90x7" : "x19") << "\nxs=" << P.xs.size(0) << (lstm ? "x90x7" : "x19") << "\nyf=" << P.yf.size(0) << "\nchannels=" << join(P.channels) << "\n"; write("shapes.txt", sh.str());
    std::cout << "DUMP family=" << family << " fit=" << P.fit.size() << " score=" << P.score.size() << " channels=" << P.channelsPerStep << "\n";
} catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; } }
