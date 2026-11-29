#pragma once

// HF-Q3 correction (round 2 of 2 so far): the gradient-failure gate used by
// extract_hydrofusion_train_residual_decomposition.cpp, extracted into a
// standalone, independently-testable function.
//
// Round 1 fixed: gradTensors>0 and per-tensor finiteness both still pass if
// every gradient is exactly zero (a degenerate/vanished-gradient
// checkpoint) -- added a positive-aggregate-norm check.
//
// Round 2 fixes a bug in THAT fix, found by an independent reviewer fuzzing
// this function directly (not found by me first): `std::sqrt(infinity) > 0`
// evaluates true in C++, so an aggregate gradNormSq that overflowed to
// infinity (e.g. several large-but-individually-finite per-tensor norms
// squared and summed) would pass the "positive norm" check even though it
// is not a finite, meaningful gradient magnitude. Per-tensor finiteness
// checks (anyGradNonFinite) do not catch this, because each INDIVIDUAL
// norm can be finite while their sum of squares overflows. Fixed by
// requiring the aggregate norm to be finite AND positive, not just positive.
//
// See test_hydrofusion_gradient_check.cpp for the regression evidence that
// every one of these failure modes is actually rejected, not just that the
// gate stays silent when everything is fine.

#include <cmath>
#include <stdexcept>

namespace hydrofusion {

inline void validateGradientCheck(int gradTensors, double gradNormSq, double lossValue, bool anyGradNonFinite) {
    if (gradTensors == 0) throw std::runtime_error("Gradient check failed: no parameters received a gradient.");
    if (anyGradNonFinite) throw std::runtime_error("Gradient check failed: non-finite gradient at frozen checkpoint.");
    if (!(lossValue > 0) || !std::isfinite(lossValue))
        throw std::runtime_error("Gradient check failed: frozen-checkpoint objective is non-finite or non-positive.");
    if (!std::isfinite(gradNormSq))
        throw std::runtime_error("Gradient check failed: aggregate squared gradient norm overflowed to non-finite.");
    const double norm = std::sqrt(gradNormSq);
    if (!(std::isfinite(norm) && norm > 0))
        throw std::runtime_error("Gradient check failed: aggregate gradient norm is zero or non-finite.");
}

}  // namespace hydrofusion
