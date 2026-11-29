// Task 2 (CLAUDE_TASK2_FROZEN_PLAN_20261125.md): controlled synthetic
// residual-learning tests against the REAL production HydroFusionForecastWrapper
// (ffn_physical_forecast/lstm_physical_forecast), using fabricated data where
// the true required correction is known exactly (hydrofusion_controlled_fixtures.h).
// Real gradient-based training, real loss, real checkpoint export bytes --
// no hand-rolled toy model. Pass/fail thresholds were frozen in the plan doc
// BEFORE this file was run and are not adjusted here regardless of outcome.
//
// Build: see build_test_hydrofusion_controlled_residual_learning.sh
// Run:   ./test_hydrofusion_controlled_residual_learning

#include "hydrofusion_controlled_fixtures.h"
#include "../../models/hydrofusion_forecast_wrapper.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <numeric>
#include <string>
#include <vector>

using namespace hydrofusion;

namespace {

HydroRunConfig baseConfig() {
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
    // Config-correctness fix: physics_weight defaults to 0.2 (used by other,
    // unrelated PINN-family modes), but validateForecastConfig requires it to
    // be exactly 0 for the forecast family (hydrofusion_forecast_core.h:52).
    c.physics_weight = 0;
    c.random_seed = 42;
    // Config-correctness fix (not a change to the frozen plan): with the
    // legacy20 (non-v4-context) recipe, validateForecastConfig requires
    // lstm_sequence_length==24 regardless of approach -- confirmed by reading
    // hydrofusion_forecast_core.h:52 ("(!context&&c.lstm_sequence_length!=24)").
    c.lstm_sequence_length = 24;
    return c;
}

struct TestRowView {
    int64_t targetX;
    double yPred;
    double yTrue;
};

std::vector<TestRowView> testRows(const HydroRunResult& result) {
    std::vector<TestRowView> out;
    for (std::size_t i = 0; i < result.x.size(); ++i) {
        if (result.split.at(i) != "test") continue;
        out.push_back({static_cast<int64_t>(result.x.at(i)), result.y_pred.at(i), result.y_true.at(i)});
    }
    if (out.empty()) throw std::runtime_error("No test rows in result.");
    return out;
}

double pearsonR(const std::vector<double>& a, const std::vector<double>& b) {
    const double n = static_cast<double>(a.size());
    const double meanA = std::accumulate(a.begin(), a.end(), 0.0) / n;
    const double meanB = std::accumulate(b.begin(), b.end(), 0.0) / n;
    double cov = 0, varA = 0, varB = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        cov += (a[i] - meanA) * (b[i] - meanB);
        varA += (a[i] - meanA) * (a[i] - meanA);
        varB += (b[i] - meanB) * (b[i] - meanB);
    }
    if (varA <= 0 || varB <= 0) return 0.0;
    return cov / std::sqrt(varA * varB);
}

struct RunOutcome {
    std::string label;
    bool pass = false;
    std::string detail;
};

RunOutcome runFixtureA(const std::string& approach) {
    HydroRunConfig c = baseConfig();
    c.hydrofusion_synthetic_fixture_variant = "fixture_a_zero_correction";
    HydroRunResult result = HydroFusionForecastWrapper().train(c, approach);
    auto rows = testRows(result);
    double maxErr = 0, sumErr = 0;
    std::vector<double> errs;
    for (const auto& r : rows) {
        const double e = std::fabs(r.yPred - r.yTrue);
        errs.push_back(e);
        maxErr = std::max(maxErr, e);
        sumErr += e;
    }
    std::sort(errs.begin(), errs.end());
    const double median = errs.at(errs.size() / 2);
    const bool pass = maxErr < 0.01 && median < 0.003;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "n=%zu max_err=%.6f median_err=%.6f mean_err=%.6f initial_loss=%.6f final_loss=%.6f",
                  rows.size(), maxErr, median, sumErr / rows.size(),
                  result.training_loss_history.empty() ? -1.0 : result.training_loss_history.front(), result.final_loss);
    return {approach + "/fixtureA", pass, buf};
}

RunOutcome runFixtureB(const std::string& approach) {
    HydroRunConfig c = baseConfig();
    c.hydrofusion_synthetic_fixture_variant = "fixture_b_known_correction";
    auto fixture = buildControlledFixture(ControlledFixture::KnownInputCorrection, c);
    HydroRunResult result = HydroFusionForecastWrapper().train(c, approach);
    auto rows = testRows(result);
    std::vector<double> learned, truth;
    double sumAbsErr = 0, sumAbsTrue = 0;
    for (const auto& r : rows) {
        // Production reference is physics[originX], not physics[targetX]
        // (forecastReference indexes by split.originX) -- must match that
        // exactly or "learned correction" is contaminated by the baseline's
        // own one-step evolution between origin and target.
        const int64_t originX = r.targetX - 1;
        const double baselineAtOrigin = fixture.baseline.at(originX);
        const double precip = fixture.rows.at(static_cast<std::size_t>(originX)).precipitation_mm_per_hour;
        const double learnedCorrection = r.yPred - baselineAtOrigin;
        const double trueCorrection = 0.4 * precip;
        learned.push_back(learnedCorrection);
        truth.push_back(trueCorrection);
        sumAbsErr += std::fabs(r.yPred - r.yTrue);
        sumAbsTrue += std::fabs(trueCorrection);
    }
    const double r = pearsonR(learned, truth);
    const double meanAbsErr = sumAbsErr / rows.size();
    const double meanAbsTrue = sumAbsTrue / rows.size();
    const bool pass = r > 0.8 && meanAbsErr < 0.25 * meanAbsTrue;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "n=%zu pearson_r=%.4f mean_abs_err=%.6f mean_abs_true_correction=%.6f ratio=%.4f",
                  rows.size(), r, meanAbsErr, meanAbsTrue, meanAbsErr / meanAbsTrue);
    return {approach + "/fixtureB", pass, buf};
}

RunOutcome runFixtureC(const std::string& approach) {
    HydroRunConfig c = baseConfig();
    c.hydrofusion_synthetic_fixture_variant = "fixture_c_highflow_underprediction";
    auto fixture = buildControlledFixture(ControlledFixture::HighFlowUnderprediction, c);
    HydroRunResult result = HydroFusionForecastWrapper().train(c, approach);
    auto rows = testRows(result);

    // Same origin-vs-target correction as fixtureB: the production reference
    // for a sample is physics[originX], not physics[targetX].
    std::vector<double> baselines;
    for (const auto& r : rows) baselines.push_back(fixture.baseline.at(r.targetX - 1));
    std::vector<double> sortedBaselines = baselines;
    std::sort(sortedBaselines.begin(), sortedBaselines.end());
    const double q75 = sortedBaselines.at(static_cast<std::size_t>(0.75 * (sortedBaselines.size() - 1)));

    double sumLearned = 0, sumRequired = 0;
    int highFlowCount = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (baselines[i] < q75) continue;
        const double learnedCorrection = rows[i].yPred - baselines[i];
        const double requiredCorrection = 0.5 * std::max(0.0, baselines[i] - fixture.highFlowThreshold);
        sumLearned += learnedCorrection;
        sumRequired += requiredCorrection;
        ++highFlowCount;
    }
    const double meanLearned = sumLearned / highFlowCount;
    const double meanRequired = sumRequired / highFlowCount;
    const bool pass = meanLearned > 0 && (meanRequired > 0 ? (meanLearned / meanRequired >= 0.5) : true);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "n_high_flow=%d mean_learned_correction=%.6f mean_required_correction=%.6f coverage=%.4f",
                  highFlowCount, meanLearned, meanRequired, meanRequired > 0 ? meanLearned / meanRequired : -1.0);
    return {approach + "/fixtureC", pass, buf};
}

// Plain-network control (run 7): descriptive only, not a pass/fail gate.
RunOutcome runFixtureCControl(const std::string& approach) {
    HydroRunConfig c = baseConfig();
    c.hydrofusion_synthetic_fixture_variant = "fixture_c_highflow_underprediction";
    HydroRunResult result = HydroFusionForecastWrapper().train(c, approach);
    auto rows = testRows(result);
    double sumAbsErr = 0;
    for (const auto& r : rows) sumAbsErr += std::fabs(r.yPred - r.yTrue);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "n=%zu mean_abs_err=%.6f (descriptive control, not gated)", rows.size(),
                  sumAbsErr / rows.size());
    return {approach + "/fixtureC_control", true, buf};
}

// Exit-code logic extracted so its failing branch can be exercised directly
// (HF-Q2: "a successful rerun does not test a failing exit path" -- every
// real run below has passed so far, which only proves this returns 0 when
// nothing failed, not that it would return nonzero if something did).
int exitCodeFor(const std::vector<RunOutcome>& outcomes) {
    for (const auto& o : outcomes)
        if (!o.pass) return 1;
    return 0;
}

}  // namespace

int main() {
    // Self-test of the exit-code gate itself, BEFORE the real runs: a
    // fabricated all-pass vector must yield 0, a fabricated vector with one
    // failure must yield 1. Exercises the failing branch directly rather
    // than relying on every real fixture happening to pass.
    if (exitCodeFor({{"synthetic", true, "ok"}}) != 0) {
        std::fprintf(stderr, "Exit-code self-test failed: all-pass case did not yield 0.\n");
        return 2;
    }
    if (exitCodeFor({{"synthetic", true, "ok"}, {"synthetic2", false, "deliberate failure for self-test"}}) != 1) {
        std::fprintf(stderr, "Exit-code self-test failed: a failing case did not yield 1.\n");
        return 2;
    }

    std::vector<RunOutcome> outcomes;
    outcomes.push_back(runFixtureA("ffn_physical_forecast"));
    outcomes.push_back(runFixtureA("lstm_physical_forecast"));
    outcomes.push_back(runFixtureB("ffn_physical_forecast"));
    outcomes.push_back(runFixtureB("lstm_physical_forecast"));
    outcomes.push_back(runFixtureC("ffn_physical_forecast"));
    outcomes.push_back(runFixtureC("lstm_physical_forecast"));
    outcomes.push_back(runFixtureCControl("ffn_causal_forecast"));

    int pass = 0, fail = 0;
    for (const auto& o : outcomes) {
        std::printf("%s: %s -- %s\n", o.pass ? "PASS" : "FAIL", o.label.c_str(), o.detail.c_str());
        if (o.pass) ++pass; else ++fail;
    }
    std::printf("\n=== %d passed, %d failed (of %zu gated+descriptive runs) ===\n", pass, fail, outcomes.size());
    return exitCodeFor(outcomes);
}
