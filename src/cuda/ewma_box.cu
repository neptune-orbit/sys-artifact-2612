// ============================================================================
// ewma_box.cu — Standard Box Interval Arithmetic Probes for EWMA (Table 3a)
//
// Coarse and M-way refinement interval kernels propagating [L_t, U_t] with
// independent parameter and state intervals (§5.3, Table 3a `1D-Box`).
// Paired with the shared sequential FMA leaf and RLE workspace in
// paper/evidence/table3_workspace.py and paper/evidence/common_leaf.cu.
// ============================================================================

#include "common.cuh"

struct Ewma1dNode {
    int b;
    int k;
    int lo;
    int hi;
};

// ----------------------------------------------------------------------------
// 1. Plain 1D Box Lower/Upper Interval Method (ewma_1d_box)
// ----------------------------------------------------------------------------

extern "C" __global__ void ewma_1d_box_coarse_fp64(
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
    const double a_lo = __dsub_rd(1.0, g_R);
    const double a_hi = __dsub_ru(1.0, g_L);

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
        L = __fma_rd(g_L, xt, __dmul_rd(a_lo, L));
        U = __fma_ru(g_R, xt, __dmul_ru(a_hi, U));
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

extern "C" __global__ void ewma_1d_box_refine_fp64(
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
    const double a_lo = __dsub_rd(1.0, g_R);
    const double a_hi = __dsub_ru(1.0, g_L);
    const double* xb = x + (long long)par.b * T;
    const double hk = thresholds[4 * par.b + par.k];

    double L = 0.0;
    double U = 0.0;
    int ans = -1;
    bool stayed_below = true;
    int steps = 0;

    for (int t = 0; t < T; ++t) {
        const double xt = xb[t];
        L = __fma_rd(g_L, xt, __dmul_rd(a_lo, L));
        U = __fma_ru(g_R, xt, __dmul_ru(a_hi, U));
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
