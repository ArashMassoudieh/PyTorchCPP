// D2: daily NEURAL-PHYSICS hybrid trainer, DEVELOPMENT STAGE ONLY (fit Oct 2008-2014, score 2015-2018). Confirmation is closed and refused.
//   daily_hybrid_trainer FAMILY(ffn|lstm) SEED STAGE(dev) DAILY.csv PHYSICS_PARAMS.txt NEW_BUNDLE_DIR
// Recipe is the closed daily trainer's, unchanged (Adam lr 2e-3, wd 1e-4, batch 128, FFN 600 / LSTM 150 epochs, width 32, last checkpoint, 1 thread);
// only the input channels gain the four rain-only physics outputs. No observed discharge enters any input channel.
#include "daily_hybrid_common.h"
#include <filesystem>
using namespace dailyhyb;
int main(int argc, char** argv) { try {
    if (argc != 7) throw std::invalid_argument("Pass family seed stage daily.csv physics_params.txt new_bundle_dir");
    const std::string family = argv[1], stage = argv[3], dailyPath = argv[4], physPath = argv[5], out = argv[6];
    const int seed = parseStrictSeed(argv[2], "seed"); requireFrozenSeed(seed);
    if (family != "ffn" && family != "lstm") throw std::invalid_argument("family must be ffn or lstm");
    if (stage != "dev") throw std::invalid_argument("Only the development stage exists; confirmation is closed");
    if (std::filesystem::exists(out)) throw std::invalid_argument("Refusing existing bundle directory");
    const bool lstm = family == "lstm"; torch::set_num_threads(1); torch::set_num_interop_threads(1); torch::manual_seed(seed);
    const auto days = loadDaily(dailyPath); const auto pf = readPhysicsFile(physPath); const auto dailySha = sha256File(dailyPath);
    auto P = prepare(days, pf.p, lstm); requireFiniteTensor(P.xf, "training inputs"); requireFiniteTensor(P.xs, "scoring inputs"); requireFiniteTensor(P.yf, "training targets");
    Net net(lstm, P.channelsPerStep); torch::optim::Adam opt(net.parameters(), torch::optim::AdamOptions(kLr).weight_decay(kWeightDecay));
    const int epochs = lstm ? kLstmEpochs : kFfnEpochs; std::ostringstream history; history << "epoch,train_loss_std\n" << std::setprecision(17); net.train();
    for (int e = 0; e < epochs; ++e) {
        auto perm = torch::randperm(P.fit.size()); double tot = 0; int cnt = 0;
        for (size_t s = 0; s < P.fit.size(); s += kBatch) { auto id = perm.slice(0, s, std::min<size_t>(s + kBatch, P.fit.size())); auto x = P.xf.index_select(0, id), y = P.yf.index_select(0, id);
            opt.zero_grad(); auto loss = torch::mse_loss(net.forward(x), y); if (!std::isfinite(loss.item<double>())) throw std::runtime_error("Nonfinite training loss"); loss.backward(); opt.step(); tot += loss.item<double>() * id.size(0); cnt += id.size(0); }
        history << (e + 1) << "," << tot / cnt << "\n";
    }
    requireFiniteModule(net, "trained model"); net.eval(); torch::NoGradGuard g; auto pred = net.forward(P.xs); requireFiniteTensor(pred, "raw model output (before clipping)");
    std::filesystem::create_directory(out);
    std::ostringstream predictions; predictions << "date,observed,predicted\n" << std::setprecision(17);
    for (size_t r = 0; r < P.score.size(); ++r) { const double v = std::max(0., static_cast<double>(pred[r].item<float>()) * P.qs + P.qm); if (!std::isfinite(v)) throw std::runtime_error("Nonfinite prediction"); predictions << days[P.score[r]].date << "," << days[P.score[r]].q << "," << v << "\n"; }
    auto write = [&](const std::string& name, const std::string& text) { std::ofstream f(out + "/" + name, std::ios::binary); f << text; f.close(); if (!f) throw std::runtime_error("Write failed " + name); };
    torch::serialize::OutputArchive archive; net.save(archive); archive.save_to(out + "/weights.pt");
    write("config.txt", expectedConfig(family, seed, dailySha, pf, P, lstm, P.fit.size(), P.score.size())); write("scalers.csv", scalersCsv(P)); write("training_history.csv", history.str());
    write("predictions.csv", predictions.str()); write("physics_params.txt", readAll(physPath));
    write("manifest.csv", manifestCsv(out, {"config.txt", "scalers.csv", "weights.pt", "predictions.csv", "training_history.csv", "physics_params.txt"}));
    std::cout << "DONE family=" << family << " seed=" << seed << " channels=" << P.channelsPerStep << " fit_days=" << P.fit.size() << " score_days=" << P.score.size() << "\n";
} catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; } }
