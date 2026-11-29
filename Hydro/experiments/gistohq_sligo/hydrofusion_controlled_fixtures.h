#pragma once

// Task 2 (CLAUDE_TASK2_FROZEN_PLAN_20261125.md): three controlled synthetic
// residual-learning fixtures for HydroFusionForecastWrapper, where the true
// required correction is known EXACTLY by construction rather than
// approximated. Reuses buildSyntheticFixture()'s forcing series unchanged
// (same precipitation/temperature pattern), then overwrites
// observed_runoff_mm_per_hour using the REAL production physics function
// (forecastPhysicalSeries), so "truth = baseline + known_correction" holds
// exactly. forecastPhysicalSeries is driven only by precipitation/PET
// (confirmed by reading hydrofusion_causal_physics.h's stepCausalReservoirs/
// causalPhysicalForecasts -- neither reads observed_runoff_mm_per_hour), so
// overwriting the discharge column after computing the baseline introduces
// no circularity.

#include "hydrofusion_synthetic_fixture.h"
#include "../../models/hydrofusion_forecast_core.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

namespace hydrofusion {

enum class ControlledFixture { ZeroCorrection, KnownInputCorrection, HighFlowUnderprediction };

// Frozen correction formulas -- see CLAUDE_TASK2_FROZEN_PLAN_20261125.md.
// `threshold` is only used by HighFlowUnderprediction (median of the
// fixture's own baseline series); pass 0.0 for the other two variants.
inline double controlledFixtureCorrection(ControlledFixture which, double baseline, double precipitation,
                                           double highFlowThreshold) {
    switch (which) {
        case ControlledFixture::ZeroCorrection:
            return 0.0;
        case ControlledFixture::KnownInputCorrection:
            return 0.4 * precipitation;
        case ControlledFixture::HighFlowUnderprediction:
            return 0.5 * std::max(0.0, baseline - highFlowThreshold);
    }
    throw std::invalid_argument("Unknown controlled fixture.");
}

struct ControlledFixtureData {
    std::vector<HourlyRow> rows;
    std::map<int64_t, double> baseline;   // forecastPhysicalSeries(rows, c), i.e. physics[x]
    double highFlowThreshold = 0.0;       // median(baseline); meaningful only for HighFlowUnderprediction
};

inline ControlledFixtureData buildControlledFixture(ControlledFixture which, const HydroRunConfig& c) {
    ControlledFixtureData data;
    data.rows = buildSyntheticFixture(299);
    data.baseline = forecastPhysicalSeries(data.rows, c);
    if (data.baseline.empty()) {
        throw std::runtime_error("buildControlledFixture: physics baseline produced no rows.");
    }

    if (which == ControlledFixture::HighFlowUnderprediction) {
        std::vector<double> values;
        values.reserve(data.baseline.size());
        for (const auto& kv : data.baseline) values.push_back(kv.second);
        std::sort(values.begin(), values.end());
        data.highFlowThreshold = values[values.size() / 2];
    }

    // The production reference for a sample with origin hour `o` and target
    // hour `o+1` is physics[o] (forecastReference indexes by split.originX,
    // not targetX -- see hydrofusion_forecast_core.h's forecastReference).
    // So the correction must be injected at TARGET hour o+1 using baseline
    // AND precipitation evaluated at ORIGIN hour o, not at the target hour
    // itself -- otherwise "required correction" would be contaminated by the
    // baseline's own one-step evolution between origin and target, which has
    // nothing to do with the fixture's intended known-correction signal.
    // Row 0 has no origin and is never used as a training/eval target; its
    // observed_runoff_mm_per_hour is left at buildSyntheticFixture's default
    // (still used only as an input-feature lag source, never as a label).
    for (std::size_t i = 0; i + 1 < data.rows.size(); ++i) {
        const int64_t originHour = static_cast<int64_t>(data.rows[i].x);
        const auto it = data.baseline.find(originHour);
        if (it == data.baseline.end()) {
            throw std::runtime_error("buildControlledFixture: missing baseline for origin hour " +
                                      std::to_string(originHour));
        }
        const double baselineAtOrigin = it->second;
        const double correction = controlledFixtureCorrection(which, baselineAtOrigin,
                                                                data.rows[i].precipitation_mm_per_hour,
                                                                data.highFlowThreshold);
        data.rows[i + 1].observed_runoff_mm_per_hour = baselineAtOrigin + correction;
    }
    return data;
}

// Dispatcher used by HydroFusionForecastWrapper::train's row-sourcing line.
// "default" (the pre-existing value of hydrofusion_synthetic_fixture_variant)
// reproduces the exact prior call -- buildSyntheticFixture(maxHour) -- so
// every caller that doesn't set this new field is byte-for-byte unaffected.
inline std::vector<HourlyRow> selectForecastSyntheticRows(const HydroRunConfig& c, int64_t maxHour) {
    const std::string& variant = c.hydrofusion_synthetic_fixture_variant;
    if (variant == "default" || variant.empty()) return buildSyntheticFixture(maxHour);
    if (variant == "fixture_a_zero_correction") return buildControlledFixture(ControlledFixture::ZeroCorrection, c).rows;
    if (variant == "fixture_b_known_correction") return buildControlledFixture(ControlledFixture::KnownInputCorrection, c).rows;
    if (variant == "fixture_c_highflow_underprediction")
        return buildControlledFixture(ControlledFixture::HighFlowUnderprediction, c).rows;
    throw std::invalid_argument("Unknown hydrofusion_synthetic_fixture_variant: " + variant);
}

}  // namespace hydrofusion
