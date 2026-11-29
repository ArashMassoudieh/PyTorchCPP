// HF-Q2 (CLAUDE_HF_Q2_FROZEN_ONE_FIXTURE_PLAN_20261128.md), program 1 of 2:
// train the frozen one-fixture-B FFN config via the REAL
// HydroFusionForecastWrapper::train, with the new opt-in
// hydrofusion_capture_initial_checkpoint flag set, then export the result as
// a real managed bundle via the REAL HydroExperimentExporter, write the
// HydroFusion metadata/origin-target-map sidecars the same way
// hydro_batch_runner.cpp's exportHydroFusionSidecarForBatchJob does (that
// function is file-scope there, so its logic is replicated here against the
// same library calls, not reimplemented independently), and save the
// captured ACTUAL pre-optimizer initial parameters as an additional
// registered sidecar file for program 2 to compare against.
//
// Build: see build_test_hf_q2_synthetic_managed_bundle.sh
// Run:   NOT executed as part of this change -- compiled only, per the task
// file's "implement and compile without fitting" instruction.

#include "hydrofusion_controlled_fixtures.h"
#include "hydrofusion_metadata_sidecar.h"
#include "../../models/hydrofusion_forecast_wrapper.h"
#include "../../evaluation/experiment_exporter.h"
#include "../../dataset/hydro_checksum.h"

#include <cstdio>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hydrofusion;
namespace fs = std::filesystem;

namespace {

HydroRunConfig fixtureBConfig() {
    // Identical to Task 2's already-accepted fixture B FFN config
    // (test_hydrofusion_controlled_residual_learning.cpp's baseConfig() +
    // fixture_b_known_correction variant), plus the one new opt-in capture
    // flag. No other field changed.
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

// Registers one extra file into the bundle's artifact_manifest.csv via the
// same read-whole-file/append/atomic-rename pattern
// exportHydroFusionSidecarForBatchJob uses in hydro_batch_runner.cpp, so
// HydroArtifactLoader::validateBundleManifest (which rejects any unlisted
// file) accepts it.
void registerManifestEntry(const fs::path& bundleDir, const fs::path& addedFile) {
    const auto manifestPath = bundleDir / "artifact_manifest.csv";
    std::ifstream previous(manifestPath, std::ios::binary);
    if (!previous) throw std::runtime_error("Missing managed bundle manifest.");
    const std::string oldManifest((std::istreambuf_iterator<char>(previous)), std::istreambuf_iterator<char>());
    const auto pending = bundleDir / "artifact_manifest.pending";
    {
        std::ofstream next(pending, std::ios::binary);
        next << oldManifest;
        next << addedFile.filename().generic_string() << ',' << fs::file_size(addedFile) << ','
             << sha256File(addedFile.string()) << '\n';
        next.close();
        if (!next) throw std::runtime_error("Could not register sidecar file in manifest.");
    }
    fs::rename(pending, manifestPath);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) throw std::runtime_error("Pass a NEW immutable output root.");
    const std::string outputRoot = argv[1];
    const std::string experimentId = "fixture_b_ffn_capture";
    const std::string approach = "ffn_physical_forecast";

    if (fs::exists(outputRoot)) throw std::runtime_error("Refusing existing output root.");
    fs::create_directories(outputRoot);

    const HydroRunConfig c = fixtureBConfig();
    HydroRunResult result = HydroFusionForecastWrapper().train(c, approach);

    if (result.training_loss_history.empty() || !std::isfinite(result.training_loss_history.front()) ||
        !std::isfinite(result.final_loss) || result.training_loss_history.front() <= 0 ||
        result.final_loss >= 0.1 * result.training_loss_history.front())
        throw std::runtime_error("Finite learning-loss reduction gate failed.");
    for (double q : result.y_pred) if (!std::isfinite(q) || q < 0)
        throw std::runtime_error("Nonfinite/negative exported prediction.");
    if (result.hydrofusion_initial_checkpoint.empty())
        throw std::runtime_error("hydrofusion_capture_initial_checkpoint produced no captured bytes.");

    std::map<std::string, HydroRunResult> results{{approach, result}};
    HydroExperimentExporter().exportRun(outputRoot, experimentId, c, results);

    const fs::path bundleDir = fs::path(outputRoot) / experimentId;

    // Replicate exportHydroFusionSidecarForBatchJob's logic (legacy20 case:
    // no v4 context schema, no v5 preissue-rain sidecars, no native-manifest
    // copy, since hydrofusion_synthetic_verification=true).
    const std::string modelSha256 = readModelSha256FromModelsCsv(bundleDir, approach);
    const std::string scalersSha256 = sha256File((bundleDir / "scalers.csv").string());

    HydroFusionMetadata metadata;
    metadata.mode = TargetMode::LogResidual;
    metadata.qRef = result.hydrofusion_q_ref;
    metadata.cutoffs = SplitCutoffs{result.hydrofusion_train_end_x, result.hydrofusion_validation_end_x,
                                     result.hydrofusion_test_end_x};
    metadata.modelSha256 = modelSha256;
    metadata.scalersSha256 = scalersSha256;

    const fs::path metadataPath = bundleDir / "hydrofusion_metadata.txt";
    exportHydroFusionMetadata(metadata, metadataPath.string());
    registerManifestEntry(bundleDir, metadataPath);

    std::vector<int64_t> targetX;
    targetX.reserve(result.x.size());
    for (const double value : result.x) targetX.push_back(static_cast<int64_t>(value));
    const fs::path mapPath = bundleDir / "hydrofusion_origin_target_map.csv";
    writeOriginTargetMapCsv(mapPath, result.hydrofusion_test_origin_x, targetX, metadata.horizonHours);
    registerManifestEntry(bundleDir, mapPath);

    // HF-Q2's new artifact: the ACTUAL captured pre-optimizer initial
    // parameters from this same run (not a reconstruction), for program 2 to
    // compare against the reloaded trained parameters.
    const fs::path initialPath = bundleDir / "hydrofusion_initial_checkpoint.bin";
    {
        std::ofstream out(initialPath, std::ios::binary);
        out.write(reinterpret_cast<const char*>(result.hydrofusion_initial_checkpoint.data()),
                  static_cast<std::streamsize>(result.hydrofusion_initial_checkpoint.size()));
        if (!out) throw std::runtime_error("Could not write hydrofusion_initial_checkpoint.bin.");
    }
    registerManifestEntry(bundleDir, initialPath);

    // Declared rows for program 2's reload-parity and causal-negative-control
    // checks: every test-split row, with origin recorded alongside.
    const fs::path predictionsCheckPath = bundleDir / "hf_q2_declared_test_predictions.csv";
    {
        std::ofstream out(predictionsCheckPath);
        out << "origin_x,target_x,y_pred\n";
        for (std::size_t i = 0; i < result.x.size(); ++i) {
            if (result.split.at(i) != "test") continue;
            out << result.hydrofusion_test_origin_x.at(i) << ',' << static_cast<int64_t>(result.x.at(i)) << ','
                << std::setprecision(17) << result.y_pred.at(i) << '\n';
        }
    }
    registerManifestEntry(bundleDir, predictionsCheckPath);

    std::printf("[hf_q2_train] bundle written: %s\n", bundleDir.string().c_str());
    std::printf("[hf_q2_train] captured initial-checkpoint bytes: %zu\n",
                 result.hydrofusion_initial_checkpoint.size());
    std::printf("[hf_q2_train] final model_checkpoint bytes: %zu\n", result.model_checkpoint.size());
    std::printf("[hf_q2_train] test rows exported for program 2: see %s\n", predictionsCheckPath.string().c_str());
    return 0;
}
