// ============================================================================
// shortcut_controls.cu — Unsound Shortcut Controls (Table 5, §5.5)
//
// Negative controls demonstrating exactness failures when required conditions
// of the certified divide-and-conquer pipeline are omitted:
//   1. ewma_neg_classify_coarse_norefine: copies coarse left endpoints without
//      recursive refinement on unresolved intervals.
//   2. zscore_neg_endpoint_merge_fp64:    applies endpoint equality directly
//      to non-monotone EWMA-Z.
//   3. zscore_neg_norefine_fp64:          copies coarse EWMA-Z left endpoints
//      without refinement.
// ============================================================================

#include "common.cuh"

// No-refinement EWMA coarse classifier: copies left endpoint on EVERY tile without subdividing!
extern "C" __global__ void ewma_neg_classify_coarse_norefine(
    int B, int G, int stride, int num_tiles,
    const EndpointResult* __restrict__ endpoints,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= B * num_tiles * 4) return;
    const int b = q / (num_tiles * 4);
    const int tile = (q / 4) % num_tiles;
    const int k = q % 4;
    const int lo = tile * stride;
    const int hi = min(lo + stride, G);
    const int ep_base = 4 * (b * (num_tiles + 1) + tile) + k;
    emit_rle_segment(b * 4 + k, lo, hi, endpoints[ep_base].frame, seg_buf, seg_count, seg_cap);
}

// Unguarded Z-Score endpoint equality merge: merges [lo, hi) whenever tau(g_lo) == tau(g_hi) (unsound for non-monotone Z-Score!).
extern "C" __global__ void zscore_neg_endpoint_merge_fp64(
    const double* __restrict__ x, int T, const double* __restrict__ gains, int G,
    const double* __restrict__ z_thresholds, int bin_stride, double sigma_floor,
    int sample_seed, int monitor_from, int* __restrict__ dense_out
) {
    const int bin_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_bins = (G + bin_stride - 1) / bin_stride;
    if (bin_id >= num_bins) return;
    const int lo = bin_id * bin_stride;
    const int hi = min(G, lo + bin_stride);

    double mu0 = 0.0, m20 = 0.0;
    int start_frame = 0;
    if (sample_seed != 0) {
        double sx = 0.0, sxx = 0.0;
        for (int i = 0; i < monitor_from; ++i) { sx += x[i]; sxx = fma(x[i], x[i], sxx); }
        mu0 = sx / (double)monitor_from; m20 = sxx / (double)monitor_from; start_frame = monitor_from;
    } else {
        mu0 = x[0]; m20 = __dmul_rn(x[0], x[0]); start_frame = 0;
    }

    auto eval_one = [&](double g, int out4[4]) {
        const double a = 1.0 - g;
        double mu = mu0, m2 = m20;
        int live = 0xF;
        for (int k = 0; k < 4; ++k) out4[k] = 3 * T;
        for (int t = start_frame; t < T && live != 0; ++t) {
            const double xt = x[t], xx = __dmul_rn(xt, xt);
            mu = fma(g, xt, __dmul_rn(a, mu));
            m2 = fma(g, xx, __dmul_rn(a, m2));
            if (t < monitor_from) continue;
            const double var = fmax(sigma_floor, m2 - __dmul_rn(mu, mu));
            const double d = xt - mu;
            const double d2 = __dmul_rn(d, d);
            for (int k = 0; k < 4; ++k) {
                const double z2 = __dmul_rn(z_thresholds[k], z_thresholds[k]);
                if ((live & (1 << k)) && d2 > __dmul_rn(z2, var)) {
                    out4[k] = 3 * t + 1;
                    live ^= (1 << k);
                }
            }
        }
    };

    int fL[4], fR[4];
    eval_one(gains[lo], fL);
    eval_one(gains[hi - 1], fR);
    int unmerged = 0;
    for (int k = 0; k < 4; ++k) {
        if (fL[k] == fR[k]) {
            for (int i = lo; i < hi; ++i) dense_out[4LL * i + k] = fL[k];
        } else {
            unmerged |= (1 << k);
        }
    }
    if (unmerged != 0) {
        for (int i = lo; i < hi; ++i) {
            int fi[4];
            eval_one(gains[i], fi);
            for (int k = 0; k < 4; ++k) {
                if (unmerged & (1 << k)) dense_out[4LL * i + k] = fi[k];
            }
        }
    }
}

// No-refinement Z-Score coarse left-endpoint copy (no subdivision / no leaf eval!).
extern "C" __global__ void zscore_neg_norefine_fp64(
    const double* __restrict__ x, int T, const double* __restrict__ gains, int G,
    const double* __restrict__ z_thresholds, int bin_stride, double sigma_floor,
    int sample_seed, int monitor_from, int* __restrict__ dense_out
) {
    const int bin_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_bins = (G + bin_stride - 1) / bin_stride;
    if (bin_id >= num_bins) return;
    const int lo = bin_id * bin_stride;
    const int hi = min(G, lo + bin_stride);

    double mu0 = 0.0, m20 = 0.0;
    int start_frame = 0;
    if (sample_seed != 0) {
        double sx = 0.0, sxx = 0.0;
        for (int i = 0; i < monitor_from; ++i) { sx += x[i]; sxx = fma(x[i], x[i], sxx); }
        mu0 = sx / (double)monitor_from; m20 = sxx / (double)monitor_from; start_frame = monitor_from;
    } else {
        mu0 = x[0]; m20 = __dmul_rn(x[0], x[0]); start_frame = 0;
    }

    const double g = gains[lo];
    const double a = 1.0 - g;
    double mu = mu0, m2 = m20;
    int live = 0xF;
    int fL[4] = {3 * T, 3 * T, 3 * T, 3 * T};
    for (int t = start_frame; t < T && live != 0; ++t) {
        const double xt = x[t], xx = __dmul_rn(xt, xt);
        mu = fma(g, xt, __dmul_rn(a, mu));
        m2 = fma(g, xx, __dmul_rn(a, m2));
        if (t < monitor_from) continue;
        const double var = fmax(sigma_floor, m2 - __dmul_rn(mu, mu));
        const double d = xt - mu;
        const double d2 = __dmul_rn(d, d);
        for (int k = 0; k < 4; ++k) {
            const double z2 = __dmul_rn(z_thresholds[k], z_thresholds[k]);
            if ((live & (1 << k)) && d2 > __dmul_rn(z2, var)) {
                fL[k] = 3 * t + 1;
                live ^= (1 << k);
            }
        }
    }
    for (int i = lo; i < hi; ++i) {
        for (int k = 0; k < 4; ++k) dense_out[4LL * i + k] = fL[k];
    }
}
