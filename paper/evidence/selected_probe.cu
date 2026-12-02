// ============================================================================
// selected_probe.cu — Single-Stream Sign-Selected EWMA-Z Probes (Table 7c)
//
// Propagates mean and second-moment intervals via `SelectedCorner` (§3.3,
// Table 7c) while sharing initialization, Eq. (12) analytic pruning,
// variance-floor predicate, and M-way refinement queues with `zscore_baselines.cu`.
// ============================================================================
#include "zscore_baselines.cu"
#include "selected_corner.cuh"

extern "C" __global__ void zscore_level1_selected_serial_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    int G,
    const double* __restrict__ z_thresholds,
    int bin_stride,
    double max_x,
    double sigma_floor,
    int sample_seed,
    int monitor_from,
    ZNode* __restrict__ unres_nodes,
    int* __restrict__ unres_count,
    int unres_cap,
    RleSegment* __restrict__ seg_buf,
    int* __restrict__ seg_count,
    int seg_cap,
    unsigned long long* __restrict__ stats
) {
    const int bin_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_bins = (G + bin_stride - 1) / bin_stride;
    if (bin_id >= num_bins) return;

    const int lo = bin_id * bin_stride;
    const int hi = min(G, lo + bin_stride);
    const double g_lo = gains[lo];
    const double g_hi = gains[hi - 1];

    int live = 0;
    for (int k = 0; k < 4; ++k) {
        bool finite = true;
        const bool never = zscore_analytic_never_crosses(g_lo, z_thresholds[k], sigma_floor, T, max_x, &finite);
        if (!finite) {
            const int idx = atomicAdd(unres_count, 1);
            if (idx < unres_cap) unres_nodes[idx] = ZNode{lo, hi, k};
            if (stats != nullptr) atomicAdd(&stats[2], 1ULL);
        } else if (never) {
            emit_rle_segment(k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap);
            if (stats != nullptr) atomicAdd(&stats[0], 1ULL);
        } else {
            live |= (1 << k);
        }
    }
    if (live == 0) return;

    const SelectedCorner bounds(g_lo, g_hi);

    double mu0 = 0.0, m20 = 0.0;
    int start_frame = 0;
    zscore_init_moments(x, sample_seed, monitor_from, mu0, m20, start_frame);

    double mu_lo = mu0, mu_hi = mu0, m2_lo = m20, m2_hi = m20;
    int lp[4] = {T, T, T, T};
    int lc[4] = {0, 0, 0, 0};
    int active = live;

    if (!(isfinite(bounds.lo_left) && isfinite(bounds.lo_right) &&
          isfinite(bounds.hi_left) && isfinite(bounds.hi_right) &&
          g_lo >= 0.0 && isfinite(mu_lo) && isfinite(m2_lo) && isfinite(sigma_floor))) {
        for (int k = 0; k < 4; ++k) {
            if (active & (1 << k)) { lp[k] = start_frame; lc[k] = 0; }
        }
        active = 0;
    }

    int visited = 0;
    for (int t = start_frame; t < T && active != 0; ++t) {
        ++visited;
        const double xt = x[t];
        const double xx = __dmul_rn(xt, xt);
        bounds.advance(xt, mu_lo, mu_hi);
        bounds.advance(xx, m2_lo, m2_hi);
        if (!(isfinite(mu_lo) && isfinite(mu_hi) && isfinite(m2_lo) && isfinite(m2_hi))) {
            for (int k = 0; k < 4; ++k) {
                if (active & (1 << k)) { lp[k] = t; lc[k] = 0; }
            }
            active = 0;
            break;
        }
        if (t < monitor_from) continue;
        for (int k = 0; k < 4; ++k) {
            if (!(active & (1 << k))) continue;
            bool pos = false, cer = false;
            zscore_box_predicate_fp64(xt, mu_lo, mu_hi, m2_lo, m2_hi, z_thresholds[k], sigma_floor, pos, cer);
            if (pos) {
                lp[k] = t;
                lc[k] = cer ? 1 : 0;
                active ^= (1 << k);
            }
        }
    }
    if (stats != nullptr && visited > 0) {
        atomicAdd(&stats[4], static_cast<unsigned long long>(visited));
    }

    for (int k = 0; k < 4; ++k) {
        if (!(live & (1 << k))) continue;
        if (lp[k] == T) {
            emit_rle_segment(k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap);
            if (stats != nullptr) atomicAdd(&stats[1], 1ULL);
        } else if (lc[k] != 0) {
            emit_rle_segment(k, lo, hi, 3 * lp[k] + 1, seg_buf, seg_count, seg_cap);
            if (stats != nullptr) atomicAdd(&stats[1], 1ULL);
        } else {
            const int idx = atomicAdd(unres_count, 1);
            if (idx < unres_cap) unres_nodes[idx] = ZNode{lo, hi, k};
            if (stats != nullptr) atomicAdd(&stats[2], 1ULL);
        }
    }
}

extern "C" __global__ void zscore_subdivide_selected_serial_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    int G,
    const double* __restrict__ z_thresholds,
    double max_x,
    double sigma_floor,
    int sample_seed,
    int monitor_from,
    const ZNode* __restrict__ in_nodes,
    int num_in,
    int split,
    ZNode* __restrict__ out_nodes,
    int* __restrict__ out_count,
    int out_cap,
    RleSegment* __restrict__ seg_buf,
    int* __restrict__ seg_count,
    int seg_cap,
    unsigned long long* __restrict__ stats
) {
    const int job = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_in * split;
    if (job >= total) return;

    const ZNode par = in_nodes[job / split];
    const int sub = job % split;
    const int width = par.hi - par.lo;
    const int sub_w = (width + split - 1) / split;
    const int lo = par.lo + sub * sub_w;
    const int hi = min(par.hi, lo + sub_w);
    if (lo >= hi) return;

    const double g_lo = gains[lo];
    const double g_hi = gains[hi - 1];
    const double zt = z_thresholds[par.k];
    bool an_fin = true;
    const bool an_never = zscore_analytic_never_crosses(g_lo, zt, sigma_floor, T, max_x, &an_fin);
    if (!an_fin) {
        const int idx = atomicAdd(out_count, 1);
        if (idx < out_cap) out_nodes[idx] = ZNode{lo, hi, par.k};
        return;
    }
    if (an_never) {
        emit_rle_segment(par.k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap);
        if (stats != nullptr) atomicAdd(&stats[3], 1ULL);
        return;
    }

    const SelectedCorner bounds(g_lo, g_hi);

    double mu0 = 0.0, m20 = 0.0;
    int start_frame = 0;
    zscore_init_moments(x, sample_seed, monitor_from, mu0, m20, start_frame);

    if (!(isfinite(bounds.lo_left) && isfinite(bounds.lo_right) &&
          isfinite(bounds.hi_left) && isfinite(bounds.hi_right) &&
          g_lo >= 0.0 && isfinite(mu0) && isfinite(m20) && isfinite(sigma_floor))) {
        const int idx = atomicAdd(out_count, 1);
        if (idx < out_cap) out_nodes[idx] = ZNode{lo, hi, par.k};
        return;
    }

    double mu_lo = mu0, mu_hi = mu0, m2_lo = m20, m2_hi = m20;
    int visited = 0;
    for (int t = start_frame; t < T; ++t) {
        ++visited;
        const double xt = x[t];
        const double xx = __dmul_rn(xt, xt);
        bounds.advance(xt, mu_lo, mu_hi);
        bounds.advance(xx, m2_lo, m2_hi);
        if (!(isfinite(mu_lo) && isfinite(mu_hi) && isfinite(m2_lo) && isfinite(m2_hi))) {
            if (stats != nullptr) atomicAdd(&stats[4], static_cast<unsigned long long>(visited));
            const int idx = atomicAdd(out_count, 1);
            if (idx < out_cap) out_nodes[idx] = ZNode{lo, hi, par.k};
            return;
        }
        if (t < monitor_from) continue;
        bool pos = false, cer = false;
        zscore_box_predicate_fp64(xt, mu_lo, mu_hi, m2_lo, m2_hi, zt, sigma_floor, pos, cer);
        if (pos) {
            if (stats != nullptr) atomicAdd(&stats[4], static_cast<unsigned long long>(visited));
            if (cer) {
                emit_rle_segment(par.k, lo, hi, 3 * t + 1, seg_buf, seg_count, seg_cap);
                if (stats != nullptr) atomicAdd(&stats[3], 1ULL);
            } else {
                const int idx = atomicAdd(out_count, 1);
                if (idx < out_cap) out_nodes[idx] = ZNode{lo, hi, par.k};
            }
            return;
        }
    }
    if (stats != nullptr) {
        atomicAdd(&stats[4], static_cast<unsigned long long>(visited));
        atomicAdd(&stats[3], 1ULL);
    }
    emit_rle_segment(par.k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap);
}
