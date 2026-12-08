// D2: fresh-process, 1-thread reload verifier. Recomputes everything that was bound into the bundle from daily.csv and the physics file and requires
// exact agreement, then reloads the weights and reproduces the stored predictions. Never trains, never repairs.
//   daily_hybrid_reload_verifier BUNDLE_DIR DAILY.csv PHYSICS_PARAMS.txt NEW_REPORT.txt
#include "daily_hybrid_common.h"
#include <filesystem>
using namespace dailyhyb;
int main(int argc, char** argv) { try {
    if (argc != 5) throw std::invalid_argument("Pass bundle_dir daily.csv physics_params.txt new_report");
    const std::string dir = argv[1]; if (std::filesystem::exists(argv[4])) throw std::invalid_argument("Refusing existing report");
    torch::set_num_threads(1); torch::set_num_interop_threads(1);
    // 1. manifest: exactly the expected files, sizes and hashes
    std::istringstream mi(readAll(dir + "/manifest.csv")); std::string line; std::getline(mi, line); if (line != "file,size_bytes,sha256") throw std::runtime_error("Bad manifest header");
    std::set<std::string> listed; while (std::getline(mi, line)) { if (line.empty()) continue; std::vector<std::string> f; std::stringstream ss(line); std::string t; while (std::getline(ss, t, ',')) f.push_back(t);
        if (f.size() != 3 || !listed.insert(f[0]).second) throw std::runtime_error("Malformed/duplicate manifest row");
        const auto b = readAll(dir + "/" + f[0]);
        if (std::to_string(b.size()) != f[1] || sha256Bytes(b) != f[2]) throw std::runtime_error("Manifest hash/size mismatch for " + f[0]); }
    const std::set<std::string> expected = {"config.txt", "scalers.csv", "weights.pt", "predictions.csv", "training_history.csv", "physics_params.txt"};
    if (listed != expected) throw std::runtime_error("Manifest file set differs from the expected artifact set");
    size_t onDisk = 0; for (const auto& e : std::filesystem::directory_iterator(dir)) { ++onDisk; if (e.path().filename() != "manifest.csv" && !expected.count(e.path().filename().string())) throw std::runtime_error("Unexpected file in bundle"); }
    if (onDisk != expected.size() + 1) throw std::runtime_error("Bundle file count differs");
    // 2. identity of inputs
    const auto cfg = readKv(dir + "/config.txt"); const bool lstm = cfg.at("family") == "lstm"; if (!lstm && cfg.at("family") != "ffn") throw std::runtime_error("Unknown family");
    if (cfg.at("stage") != "dev" || cfg.at("confirmation") != "closed") throw std::runtime_error("Bundle is not a development-stage bundle");
    if (readAll(dir + "/physics_params.txt") != readAll(argv[3])) throw std::runtime_error("Provided physics file differs from the bundled copy");
    const auto dailySha = sha256File(argv[2]); const auto days = loadDaily(argv[2]); const auto pf = readPhysicsFile(argv[3]);
    auto P = prepare(days, pf.p, lstm);
    // 3. the full config (channel names/order/units, physics parameters and initial state, dates, recipe, hashes, counts) must equal the recomputed one EXACTLY
    if (readAll(dir + "/config.txt") != expectedConfig(cfg.at("family"), parseStrictSeed(cfg.at("seed"), "bundle seed"), dailySha, pf, P, lstm, P.fit.size(), P.score.size())) throw std::runtime_error("Config differs from the recomputed binding (channels/units/physics/dates/hashes/counts)");
    // 4. TRAIN-only scalers recomputed from the fit window must equal the archived ones exactly
    if (readAll(dir + "/scalers.csv") != scalersCsv(P)) throw std::runtime_error("Archived scalers differ from TRAIN-only scalers recomputed from daily.csv");
    // 5. reload weights in a fresh net and reproduce the stored predictions
    requireFiniteTensor(P.xs, "scoring inputs");
    Net net(lstm, P.channelsPerStep); torch::serialize::InputArchive archive; archive.load_from(dir + "/weights.pt"); net.load(archive);
    requireFiniteModule(net, "reloaded model");   // before any forward pass
    net.eval(); torch::NoGradGuard g; auto pred = net.forward(P.xs);
    requireFiniteTensor(pred, "raw model output (before clipping)");
    std::istringstream pi(readAll(dir + "/predictions.csv")); std::getline(pi, line); if (line != "date,observed,predicted") throw std::runtime_error("Bad predictions header");
    double maxAbs = 0; size_t rows = 0; std::set<std::string> dates;
    while (std::getline(pi, line)) { if (line.empty()) continue; std::vector<std::string> f; std::stringstream ss(line); std::string t; while (std::getline(ss, t, ',')) f.push_back(t); if (f.size() != 3) throw std::runtime_error("Bad prediction row");
        if (rows >= P.score.size()) throw std::runtime_error("More stored predictions than score days");
        const auto& d = days[P.score[rows]];
        if (f[0] != d.date || !dates.insert(f[0]).second) throw std::runtime_error("Prediction date identity mismatch/duplicate");
        const double observed = parseStrictDecimal(f[1], "stored observed value at " + f[0]);   // strict: no trailing junk, hex, nan/inf or whitespace
        if (observed != d.q) throw std::runtime_error("Observed value mismatch at " + f[0]);
        const double stored = parseStrictDecimal(f[2], "stored prediction at " + f[0]);
        if (stored < 0) throw std::runtime_error("Negative stored prediction at " + f[0]);
        const double re = std::max(0., static_cast<double>(pred[rows].item<float>()) * P.qs + P.qm);
        if (!std::isfinite(stored) || !std::isfinite(re)) throw std::runtime_error("Nonfinite prediction");
        maxAbs = std::max(maxAbs, std::abs(stored - re));
        ++rows;
    }
    if (rows != P.score.size()) throw std::runtime_error("Stored prediction count differs from score days");
    if (maxAbs > 1e-6) throw std::runtime_error("Reloaded predictions differ from stored: max_abs=" + num(maxAbs));
    std::ofstream r(argv[4]); r << "PASS\nfamily=" << cfg.at("family") << "\nseed=" << cfg.at("seed") << "\nchannels=" << P.channelsPerStep << "\nfit_days=" << P.fit.size() << "\nscore_days=" << rows << "\nmax_abs_reload_diff=" << num(maxAbs)
      << "\nbundle_manifest_sha256=" << sha256File(dir + "/manifest.csv") << "\ndaily_csv_sha256=" << dailySha << "\nphysics_file_sha256=" << pf.sha256 << "\n"; r.close();
    std::cout << "PASS family=" << cfg.at("family") << " rows=" << rows << " max_abs_reload_diff=" << num(maxAbs) << "\n";
} catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; } }
