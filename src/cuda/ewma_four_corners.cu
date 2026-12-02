// ============================================================================
// ewma_four_corners.cu — Four-Candidate Corner Interval Probes (Table 3a)
//
// Coarse and M-way refinement interval kernels evaluating all four combinations
// of parameter endpoints {g_L, g_R} and state bounds {L_t, U_t} (§5.3, Table 3a).
// Paired with the shared leaf and RLE workspace in `paper/evidence/table3_workspace.py`.
// ============================================================================

#include "common.cuh"

struct Ewma1dNode {
    int b;
    int k;
    int lo;
    int hi;
};

extern "C" __global__ void ewma_1d_corner_coarse_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    int G,
    const double* __restrict__ thresholds,
    int B,
    int stride,
    int num_tiles,
    Ewma1dNode* __restrict__ active_nodes,
    int* __restrict__ active_count,
    int active_cap,
    RleSegment* __restrict__ seg_buf,
    int* __restrict__ seg_count,
    int seg_cap,
    int count_steps,
    unsigned long long* __restrict__ step_counter
) {
    const int job = blockIdx.x * blockDim.x + threadIdx.x;
    if (job >= B * num_tiles) {
        return;
    }
    const int b = job / num_tiles;
    const int tile = job % num_tiles;
    const int lo = tile * stride;
    const int hi = min(lo + stride, G);

    const double g_L = gains[lo];
    const double g_R = gains[hi - 1];
    const double aL_lo = fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, __dsub_rd(1.0, g_L)));
    const double aR_lo = fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, __dsub_rd(1.0, g_R)));
    const double aL_hi = __dmul_ru(1.0 + 2.0 * FP64_EPS, __dsub_ru(1.0, g_L));
    const double aR_hi = __dmul_ru(1.0 + 2.0 * FP64_EPS, __dsub_ru(1.0, g_R));
    const double gL_lo = fmax(0.0, __dmul_rd(1.0 - FP64_EPS, g_L));
    const double gR_lo = fmax(0.0, __dmul_rd(1.0 - FP64_EPS, g_R));
    const double gL_hi = __dmul_ru(1.0 + FP64_EPS, g_L);
    const double gR_hi = __dmul_ru(1.0 + FP64_EPS, g_R);

    const double* xb = x + (long long)b * T;
    const double h0 = thresholds[4 * b + 0];
    const double h1 = thresholds[4 * b + 1];
    const double h2 = thresholds[4 * b + 2];
    const double h3 = thresholds[4 * b + 3];

    double L = 0.0;
    double U = 0.0;
    int live = 0xF;
    int resolved[4] = {-1, -1, -1, -1};
    bool all_finite = true;
    int steps = 0;

    for (int t = 0; t < T && live != 0; ++t) {
        const double xt = xb[t];
        const double lo_L = fmax(0.0, __dsub_rd(__fma_rd(gL_lo, xt, __dmul_rd(aL_lo, L)), 0x1p-1071));
        const double lo_R = fmax(0.0, __dsub_rd(__fma_rd(gR_lo, xt, __dmul_rd(aR_lo, L)), 0x1p-1071));
        const double hi_L = __dadd_ru(__fma_ru(gL_hi, xt, __dmul_ru(aL_hi, U)), 0x1p-1071);
        const double hi_R = __dadd_ru(__fma_ru(gR_hi, xt, __dmul_ru(aR_hi, U)), 0x1p-1071);
        L = fmin(lo_L, lo_R);
        U = fmax(hi_L, hi_R);
        ++steps;
        if (!(isfinite(L) && isfinite(U))) {
            all_finite = false;
            break;
        }
        if ((live & 1) && U > h0) { if (L > h0) resolved[0] = t; live ^= 1; }
        if ((live & 2) && U > h1) { if (L > h1) resolved[1] = t; live ^= 2; }
        if ((live & 4) && U > h2) { if (L > h2) resolved[2] = t; live ^= 4; }
        if ((live & 8) && U > h3) { if (L > h3) resolved[3] = t; live ^= 8; }
    }

    if (all_finite) {
        for (int k = 0; k < 4; ++k) {
            if (live & (1 << k)) {
                resolved[k] = T;
            }
        }
    }

    for (int k = 0; k < 4; ++k) {
        if (resolved[k] >= 0) {
            emit_rle_segment(b * 4 + k, lo, hi, resolved[k], seg_buf, seg_count, seg_cap);
        } else {
            const int pos = atomicAdd(active_count, 1);
            if (pos < active_cap) {
                active_nodes[pos] = Ewma1dNode{b, k, lo, hi};
            }
        }
    }

    if (count_steps) {
        atomicAdd(step_counter, (unsigned long long)steps);
    }
}

extern "C" __global__ void ewma_1d_corner_refine_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    const double* __restrict__ thresholds,
    const Ewma1dNode* __restrict__ parents,
    const int* __restrict__ parent_count_ptr,
    int fanout,
    int child_step,
    Ewma1dNode* __restrict__ next_nodes,
    int* __restrict__ next_count,
    int next_cap,
    RleSegment* __restrict__ seg_buf,
    int* __restrict__ seg_count,
    int seg_cap,
    int count_steps,
    unsigned long long* __restrict__ step_counter
) {
    const int n_parents = *parent_count_ptr;
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_parents * fanout) {
        return;
    }
    const Ewma1dNode par = parents[q / fanout];
    const int sub = q % fanout;
    const int lo = par.lo + sub * child_step;
    if (lo >= par.hi) {
        return;
    }
    const int hi = min(par.hi, lo + child_step);

    const double g_L = gains[lo];
    const double g_R = gains[hi - 1];
    const double aL_lo = fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, __dsub_rd(1.0, g_L)));
    const double aR_lo = fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, __dsub_rd(1.0, g_R)));
    const double aL_hi = __dmul_ru(1.0 + 2.0 * FP64_EPS, __dsub_ru(1.0, g_L));
    const double aR_hi = __dmul_ru(1.0 + 2.0 * FP64_EPS, __dsub_ru(1.0, g_R));
    const double gL_lo = fmax(0.0, __dmul_rd(1.0 - FP64_EPS, g_L));
    const double gR_lo = fmax(0.0, __dmul_rd(1.0 - FP64_EPS, g_R));
    const double gL_hi = __dmul_ru(1.0 + FP64_EPS, g_L);
    const double gR_hi = __dmul_ru(1.0 + FP64_EPS, g_R);

    const double* xb = x + (long long)par.b * T;
    const double hk = thresholds[4 * par.b + par.k];

    double L = 0.0;
    double U = 0.0;
    int ans = -1;
    bool stayed_below = true;
    int steps = 0;

    for (int t = 0; t < T; ++t) {
        const double xt = xb[t];
        const double lo_L = fmax(0.0, __dsub_rd(__fma_rd(gL_lo, xt, __dmul_rd(aL_lo, L)), 0x1p-1071));
        const double lo_R = fmax(0.0, __dsub_rd(__fma_rd(gR_lo, xt, __dmul_rd(aR_lo, L)), 0x1p-1071));
        const double hi_L = __dadd_ru(__fma_ru(gL_hi, xt, __dmul_ru(aL_hi, U)), 0x1p-1071);
        const double hi_R = __dadd_ru(__fma_ru(gR_hi, xt, __dmul_ru(aR_hi, U)), 0x1p-1071);
        L = fmin(lo_L, lo_R);
        U = fmax(hi_L, hi_R);
        ++steps;
        if (!(isfinite(L) && isfinite(U))) {
            stayed_below = false;
            break;
        }
        if (U > hk) {
            if (L > hk) {
                ans = t;
            }
            stayed_below = false;
            break;
        }
    }
    if (stayed_below) {
        ans = T;
    }

    if (ans >= 0) {
        emit_rle_segment(par.b * 4 + par.k, lo, hi, ans, seg_buf, seg_count, seg_cap);
    } else {
        const int pos = atomicAdd(next_count, 1);
        if (pos < next_cap) {
            next_nodes[pos] = Ewma1dNode{par.b, par.k, lo, hi};
        }
    }

    if (count_steps) {
        atomicAdd(step_counter, (unsigned long long)steps);
    }
}
