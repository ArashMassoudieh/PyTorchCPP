// HF-Q2 (CLAUDE_HF_Q2_FROZEN_ONE_FIXTURE_PLAN_20261128.md), program 2 of 2:
// a genuinely SEPARATE process invocation from program 1 -- no shared memory,
// reloads only the on-disk managed bundle. Confirms:
//  (a) reload-parity: HydroFusionForecastInference::predictAt reproduces the
//      training-time exported predictions exactly;
//  (b) causal negative control: perturbing synthetic rows strictly AFTER
//      each origin does not change predictAt's output for that origin --
//      stronger than passive truncation, since it demonstrates by actual
//      execution (not just by reading the code) that post-origin rows are
//      never read;
//  (c) parameter-change: the reloaded TRAINED network's parameters differ
//      from the bundle's saved ACTUAL initial (pre-optimizer) parameters,
//      both read from bundle artifacts -- no fresh re-initialization
//      anywhere in this comparison.
//
// Build: see build_test_hf_q2_synthetic_managed_bundle.sh
// Run:   NOT executed as part of this change -- compiled only, per the task
// file's "implement and compile without fitting" instruction.

#include "hydrofusion_controlled_fixtures.h"
#include "../../evaluation/hydrofusion_forecast_inference.h"
#include "../../evaluation/artifact_loader.h"
#include "../../models/hydrofusion_forecast_core.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <set>
#include <limits>

using namespace hydrofusion;
namespace fs = std::filesystem;

namespace {

// Must match test_hf_q2_synthetic_managed_bundle_train.cpp's fixtureBConfig()
// exactly -- this is the plan's frozen one fixture, not a free parameter.
HydroRunConfig fixtureBConfig() {
    HydroRunConfig c;
    c.hydrofusion_synthetic_verification = true;
    c.hydrofusion_development_only = false;
    c.hydrofusion_context_recipe = "legacy20";
    c.hydrofusion_preissue_rain_recipe = "disabled";
    c.hydrofusion_target_mode = "log_residual";
    c.hydrofusion_objective = "log_mse_v1";
    c.pinn_physics_profile = "causal_two_reservoir_v1";
    c.pinn_initial_flow = 0;
    c.physics_dt = 1;
    c.train_end_x = 150;
    c.validation_end_x = 220;
    c.test_end_x = 280;
    c.hidden_layers_csv = "16";
    c.activation = "tanh";
    c.epochs = 150;
    c.batch_size = 16;
    c.learning_rate = 0.01;
    c.optimizer = "adam";
    c.normalization = "standardize";
    c.physics_weight = 0;
    c.random_seed = 42;
    c.lstm_sequence_length = 24;
    c.hydrofusion_synthetic_fixture_variant = "fixture_b_known_correction";
    c.hydrofusion_capture_initial_checkpoint = true;
    return c;
}

struct DeclaredRow {
    int64_t originX;
    int64_t targetX;
    double yPred;
};

std::vector<DeclaredRow> loadDeclaredRows(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Could not open declared-predictions CSV: " + path.string());
    std::string header;
    std::getline(in, header);
    if (header != "origin_x,target_x,y_pred") throw std::runtime_error("Unexpected declared-predictions header.");
    std::vector<DeclaredRow> rows;
    std::set<int64_t> identities;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream ls(line);
        std::string originTok, targetTok, predTok;
        std::getline(ls, originTok, ',');
        std::getline(ls, targetTok, ',');
        std::getline(ls, predTok, ',');
        std::string extra;
        if (std::getline(ls, extra, ',') || line.back() == ',') throw std::runtime_error("Extra CSV field.");
        std::size_t a=0,b=0,c=0;
        const auto origin=std::stoll(originTok,&a), target=std::stoll(targetTok,&b);
        const double pred=std::stod(predTok,&c);
        if(a!=originTok.size() || b!=targetTok.size() || c!=predTok.size() ||
           origin<220 || target>280 || target!=origin+1 || !std::isfinite(pred) || pred<0 ||
           !identities.insert(target).second) throw std::runtime_error("Invalid declared identity/value.");
        rows.push_back({origin,target,pred});
    }
    if (rows.empty()) throw std::runtime_error("No declared rows found.");
    return rows;
}

// Reads the raw model checkpoint bytes straight from the bundle's own
// models.csv (via the real, public HydroArtifactLoader::loadModels), and
// constructs a ForecastNet from the embedded "weights" sub-archive -- the
// same decode HydroFusionForecastInference performs internally, done here
// independently (not via its private net_) specifically so this program can
// compare it against the separately-saved initial checkpoint.
ForecastNet decodeTrainedNet(const HydroRunConfig& c, const std::string& approach,
                              const std::map<std::string, HydroModelArtifact>& models) {
    const auto it = models.find(approach);
    if (it == models.end()) throw std::runtime_error("Missing model artifact for approach: " + approach);
    std::string bytes(it->second.bytes.begin(), it->second.bytes.end());
    std::istringstream input(bytes);
    torch::serialize::InputArchive checkpoint;
    checkpoint.load_from(input);
    torch::serialize::InputArchive weights;
    checkpoint.read("weights", weights);
    ForecastNet net(isRecurrentForecast(approach), forecastHidden(c), c.hydrofusion_ffn_activation == "silu",
                     forecastChannels(c), parseForecastHistory(c.hydrofusion_history_hours, c.lstm_sequence_length));
    net->load(weights);
    net->eval();
    return net;
}

ForecastNet decodeInitialNet(const HydroRunConfig& c, const std::string& approach, const fs::path& bundleDir) {
    const fs::path initialPath = bundleDir / "hydrofusion_initial_checkpoint.bin";
    std::ifstream in(initialPath, std::ios::binary);
    if (!in) throw std::runtime_error("Missing hydrofusion_initial_checkpoint.bin sidecar.");
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::istringstream input(bytes);
    torch::serialize::InputArchive initial;
    initial.load_from(input);
    ForecastNet net(isRecurrentForecast(approach), forecastHidden(c), c.hydrofusion_ffn_activation == "silu",
                     forecastChannels(c), parseForecastHistory(c.hydrofusion_history_hours, c.lstm_sequence_length));
    net->load(initial);
    net->eval();
    return net;
}

double maxAbsParamDifference(const ForecastNet& a, const ForecastNet& b) {
    const auto pa = a->parameters();
    const auto pb = b->parameters();
    if (pa.size() != pb.size()) throw std::runtime_error("Parameter-count mismatch between initial and trained nets.");
    double maxDiff = 0.0;
    for (std::size_t i = 0; i < pa.size(); ++i) {
        if (!torch::isfinite(pa[i]).all().item<bool>() || !torch::isfinite(pb[i]).all().item<bool>())
            throw std::runtime_error("Nonfinite parameter tensor.");
        const auto diff = (pa[i] - pb[i]).abs().max().item<double>();
        maxDiff = std::max(maxDiff, diff);
    }
    return maxDiff;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) throw std::runtime_error("Pass immutable bundle output root.");
    const std::string outputRoot = argv[1];
    const std::string experimentId = "fixture_b_ffn_capture";
    const std::string approach = "ffn_physical_forecast";
    const fs::path bundleDir = fs::path(outputRoot) / experimentId;

    int failures = 0;

    // Fresh-process, bundle-only load -- no access to program 1's memory.
    const auto artifacts = HydroArtifactLoader().loadForInference(bundleDir.string());
    HydroFusionForecastInference inference(artifacts, bundleDir.string(), approach);

    const HydroRunConfig c = fixtureBConfig();
    // Deterministic reconstruction (buildSyntheticFixture is a pure function
    // of hour index; no RNG, no dependency on the training seed) -- safe to
    // rebuild independently in this separate process.
    const auto fixture = buildControlledFixture(ControlledFixture::KnownInputCorrection, c);
    const auto declared = loadDeclaredRows(bundleDir / "hf_q2_declared_test_predictions.csv");

    std::printf("[hf_q2_reload] declared rows: %zu\n", declared.size());

    // (a) Reload-parity.
    double maxParityError = 0.0;
    double maxNormalizedError = 0.0;
    for (const auto& row : declared) {
        std::vector<HourlyRow> supplied(fixture.rows.begin(), fixture.rows.begin() + row.originX + 1);
        const double predicted = inference.predictAt(supplied, row.originX);
        if (!std::isfinite(predicted)) throw std::runtime_error("Nonfinite reload prediction.");
        const double tolerance=8.0*std::numeric_limits<float>::epsilon()*(1.0+std::fabs(row.yPred));
        maxNormalizedError=std::max(maxNormalizedError,std::fabs(predicted-row.yPred)/tolerance);
        maxParityError = std::max(maxParityError, std::fabs(predicted - row.yPred));
    }
    const bool parityPass = maxNormalizedError <= 1.0;
    std::printf("%s reload-parity: max_abs_error=%.3e (float32 tolerance: 8*epsilon*(1+abs(expected)))\n", parityPass ? "PASS" : "FAIL",
                maxParityError);
    if (!parityPass) ++failures;

    // (b) Causal negative control: perturb rows strictly AFTER origin and
    // confirm predictAt returns the IDENTICAL prediction for that origin.
    double maxControlDelta = 0.0;
    for (const auto& row : declared) {
        std::vector<HourlyRow> supplied(fixture.rows.begin(), fixture.rows.begin() + row.originX + 1);
        // Extend with perturbed rows AFTER origin, taken from the same
        // fixture but with precipitation/discharge multiplied by 10.
        for (std::size_t h = static_cast<std::size_t>(row.originX) + 1;
             h < fixture.rows.size() && static_cast<int64_t>(h) <= row.originX + 5; ++h) {
            HourlyRow perturbed = fixture.rows.at(h);
            perturbed.precipitation_mm_per_hour *= 10.0;
            perturbed.observed_runoff_mm_per_hour *= 10.0;
            supplied.push_back(perturbed);
        }
        const double baseline = inference.predictAt(
            std::vector<HourlyRow>(fixture.rows.begin(), fixture.rows.begin() + row.originX + 1), row.originX);
        const double withPerturbedFuture = inference.predictAt(supplied, row.originX);
        if (!std::isfinite(baseline) || !std::isfinite(withPerturbedFuture)) throw std::runtime_error("Nonfinite causal prediction.");
        maxControlDelta = std::max(maxControlDelta, std::fabs(withPerturbedFuture - baseline));
    }
    const bool controlPass = maxControlDelta == 0.0;
    std::printf("%s causal-negative-control: max_abs_delta=%.3e (must be exactly 0)\n",
                controlPass ? "PASS" : "FAIL", maxControlDelta);
    if (!controlPass) ++failures;

    // (c) Parameter-change: reloaded trained parameters vs. saved actual
    // initial parameters, both decoded from real bundle artifacts.
    const auto trainedNet = decodeTrainedNet(c, approach, artifacts.models);
    const auto initialNet = decodeInitialNet(c, approach, bundleDir);
    const double maxParamDiff = maxAbsParamDifference(initialNet, trainedNet);
    const bool paramChangePass = maxParamDiff > 1e-6;
    std::printf("%s parameter-change: max_abs_diff(initial, trained)=%.6f (threshold >1e-6)\n",
                paramChangePass ? "PASS" : "FAIL", maxParamDiff);
    if (!paramChangePass) ++failures;

    std::printf("\n=== %s (%d failing check(s) of 3) ===\n", failures == 0 ? "ALL PASS" : "FAILURES PRESENT",
                failures);
    return failures == 0 ? 0 : 1;
}
