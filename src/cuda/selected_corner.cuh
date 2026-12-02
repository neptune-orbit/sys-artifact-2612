// ============================================================================
// selected_corner.cuh — Directed Binary64 Sign-Selected Two-Candidate Step
//
// Precomputes directed-rounding decay factors for [g_L, g_R] once per interval
// and selects the minimizing/maximizing gain endpoint at each frame from the
// signs of (x_t - lo) and (x_t - hi) (§5.3 Table 3 / §5.6 Table 7b–c).
// ============================================================================
#pragma once
#include "common.cuh"

struct SelectedCorner {
    double left, right, lo_left, lo_right, hi_left, hi_right;

    __device__ SelectedCorner(double l, double r) : left(l), right(r) {
        lo_left  = __dmul_rd(1.0 - FP64_EPS, __dsub_rd(1.0, l));
        lo_right = __dmul_rd(1.0 - FP64_EPS, __dsub_rd(1.0, r));
        hi_left  = __dmul_ru(1.0 + FP64_EPS, __dsub_ru(1.0, l));
        hi_right = __dmul_ru(1.0 + FP64_EPS, __dsub_ru(1.0, r));
    }

    __device__ __forceinline__ void advance(double x, double& lo, double& hi) const {
        const bool lower_left = x >= lo;
        const bool upper_right = x > hi;
        const double lower = __fma_rd(lower_left ? left : right, x,
            __dmul_rd(lower_left ? lo_left : lo_right, lo));
        const double upper = __fma_ru(upper_right ? right : left, x,
            __dmul_ru(upper_right ? hi_right : hi_left, hi));
        lo = fmax(0.0, lower);
        hi = upper;
    }
};
