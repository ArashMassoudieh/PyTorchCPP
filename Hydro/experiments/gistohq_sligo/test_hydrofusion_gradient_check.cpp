// HF-Q3 regression evidence: proves validateGradientCheck (used by
// extract_hydrofusion_train_residual_decomposition.cpp's gradient check)
// actually REJECTS each failure case it claims to guard against, not just
// that it stays silent on a healthy case. A successful run of the real
// extractor on all 4 bundles never exercised these failure branches --
// that only proves the gate didn't fire, not that it would fire if it
// needed to. Torch-free, builds in under a second (same convention as
// test_hydrofusion_log_residual.cpp).
//
// Build: c++ -std=c++17 -Wall -Wextra -Werror test_hydrofusion_gradient_check.cpp -o test_hydrofusion_gradient_check
// Run:   ./test_hydrofusion_gradient_check
#include "hydrofusion_gradient_check.h"

#include <cassert>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>

using hydrofusion::validateGradientCheck;

namespace {
bool threw(const std::function<void()>& f) {
    try {
        f();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}
}  // namespace

int main() {
    // Healthy case: must NOT throw.
    assert(!threw([] { validateGradientCheck(4, 2.5, 0.3, false); }));

    // Zero gradient tensors (e.g. a physics-only / no-network path misused).
    assert(threw([] { validateGradientCheck(0, 2.5, 0.3, false); }));

    // Non-finite gradient flagged.
    assert(threw([] { validateGradientCheck(4, 2.5, 0.3, true); }));

    // Non-finite loss.
    assert(threw([] { validateGradientCheck(4, 2.5, std::numeric_limits<double>::quiet_NaN(), false); }));

    // Non-positive loss (zero or negative).
    assert(threw([] { validateGradientCheck(4, 2.5, 0.0, false); }));
    assert(threw([] { validateGradientCheck(4, 2.5, -0.1, false); }));

    // The case the original (pre-correction) gate would have MISSED:
    // gradTensors>0, loss finite and positive, every gradient individually
    // finite -- but the aggregate norm is exactly zero (vanished gradient).
    assert(threw([] { validateGradientCheck(4, 0.0, 0.3, false); }));

    // The case the round-1 positive-norm fix ITSELF missed, found by an
    // independent reviewer fuzzing this function directly: aggregate
    // squared norm overflowed to infinity. std::sqrt(inf)>0 is true in
    // C++, so a bare positivity check alone accepts this.
    assert(threw([] { validateGradientCheck(4, std::numeric_limits<double>::infinity(), 0.3, false); }));

    // Same failure family, NaN aggregate norm (e.g. from a 0*inf product
    // somewhere upstream) must also be rejected, not just +inf.
    assert(threw([] { validateGradientCheck(4, std::numeric_limits<double>::quiet_NaN(), 0.3, false); }));

    std::cout << "ALL GRADIENT-CHECK FAILURE-PATH TESTS PASSED\n";
    return 0;
}
