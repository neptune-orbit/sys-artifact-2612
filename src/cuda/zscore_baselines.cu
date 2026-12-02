// ============================================================================
// zscore_baselines.cu — Single-Stream Binary64 EWMA-Z Baselines & Interval Plans
//
// Single-stream EWMA-Z plans sharing the IEEE-754 binary64 FMA contract (§2.5),
// the closed-form never-crossing filter (§3.3, Eq. 12), and maximal
// RLE output (Table 7a, §5.6):
//   1. ZA_fp64:         Closed-form filter + sequential FMA early-exit scan.
//   2. ZE_fp64:         Shared 256-frame input Zone Map + sequential FMA scan.
//   3. ZG_serial_fp64:  Parameter-axis midpoint + radial envelope (`ZG-Ser`).
//   4. BoxIA & CornerIA: Standard box (`BoxIA-Ser`, `BoxIA-TP32`) and four-corner
//                       (`CornerIA-Ser`) moment enclosures (§3.3, Table 7a).
// ============================================================================

#include "zscore_shared.cu"

struct ZCandidate {
    int gid;
    int live_mask;
};

// ----------------------------------------------------------------------------
// 1. ZA_fp64 — Analytic O(1) Filter + Sequential FMA FP64 Early Exit
// ----------------------------------------------------------------------------

extern "C" __global__ void zscore_baseline_analytic_serial_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    int G,
    const double* __restrict__ z_thresholds,
    double max_x,
    double sigma_floor,
    int sample_seed,
    int monitor_from,
    int* __restrict__ dense_out
) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= G) {
        return;
    }

    const double g = gains[gid];
    const double a = 1.0 - g;
    int live = 0;
    int ans[4] = {3 * T, 3 * T, 3 * T, 3 * T};
    double z2[4];

    for (int k = 0; k < 4; ++k) {
        z2[k] = __dmul_rn(z_thresholds[k], z_thresholds[k]);
        if (!zscore_analytic_never_crosses(g, z_thresholds[k], sigma_floor, T, max_x)) {
            live |= (1 << k);
        }
    }

    if (live != 0) {
        double mu = 0.0;
        double m2 = 0.0;
        int start_frame = 0;
        zscore_init_moments(x, sample_seed, monitor_from, mu, m2, start_frame);

        for (int t = start_frame; t < T && live != 0; ++t) {
            const double xt = x[t];
            const double xx = __dmul_rn(xt, xt);
            mu = fma(g, xt, __dmul_rn(a, mu));
            m2 = fma(g, xx, __dmul_rn(a, m2));
            if (t < monitor_from) {
                continue;
            }
            const double var = fmax(sigma_floor, m2 - __dmul_rn(mu, mu));
            const double diff = xt - mu;
            const double diff2 = __dmul_rn(diff, diff);
            for (int k = 0; k < 4; ++k) {
                if ((live & (1 << k)) && diff2 > __dmul_rn(z2[k], var)) {
                    ans[k] = 3 * t + 1;
                    live ^= (1 << k);
                }
            }
        }
    }

    const long long base = 4LL * gid;
    for (int k = 0; k < 4; ++k) {
        dense_out[base + k] = ans[k];
    }
}

// ----------------------------------------------------------------------------
// 2. ZE_fp64 — Shared 256-Frame Pure-FP64 Block Summary Zone Map + Serial FMA FP64
// ----------------------------------------------------------------------------

// Helper: outward power bracket for true base (1 - g) over n frames.
__device__ __forceinline__ void zscore_block_gain_power_fp64(
    double g,
    int n,
    double& a_lo_out,
    double& a_hi_out
) {
    double tmp = 0.0;
    fast_pow_bracket_fp64(__dsub_rd(1.0, g), n, a_lo_out, tmp);
    fast_pow_bracket_fp64(__dsub_ru(1.0, g), n, tmp, a_hi_out);
}

// Helper: outward block-horizon rounding pad RU(8 * eps * min(n, RU(1/g)) * RU(1 + S)).
__device__ __forceinline__ double zscore_block_pad_ru64(double g, int n, double S) {
    if (!(n >= 1 && g > 0.0 && g < 1.0 && S >= 0.0 && isfinite(g) && isfinite(S))) {
        return __longlong_as_double(0x7ff8000000000000LL);
    }
    const double h = (g <= 0x1p-15) ? (double)n : fmin((double)n, __ddiv_ru(1.0, g));
    return __dmul_ru(__dmul_ru(0x1p-49, h), __dadd_ru(1.0, S));
}

extern "C" __global__ void build_zscore_block_summaries_fp64(
    const double* __restrict__ x,
    int T,
    int block_len,
    int num_blocks,
    double* __restrict__ bmin_x,
    double* __restrict__ bmax_x,
    double* __restrict__ bmin_xx,
    double* __restrict__ bmax_xx
) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= num_blocks) {
        return;
    }
    const int t0 = m * block_len;
    const int t1 = min(T, t0 + block_len);
    double lo_x = x[t0];
    double hi_x = lo_x;
    double lo_xx = __dmul_rn(lo_x, lo_x);
    double hi_xx = lo_xx;
    bool ok = isfinite(lo_x) && isfinite(lo_xx);
    for (int t = t0 + 1; t < t1; ++t) {
        const double xt = x[t];
        const double xx = __dmul_rn(xt, xt);
        if (!(isfinite(xt) && isfinite(xx))) {
            ok = false;
        }
        lo_x = fmin(lo_x, xt);
        hi_x = fmax(hi_x, xt);
        lo_xx = fmin(lo_xx, xx);
        hi_xx = fmax(hi_xx, xx);
    }
    if (!ok) {
        const double qnan = __longlong_as_double(0x7ff8000000000000LL);
        bmin_x[m] = qnan;
        bmax_x[m] = qnan;
        bmin_xx[m] = qnan;
        bmax_xx[m] = qnan;
        return;
    }
    bmin_x[m] = lo_x;
    bmax_x[m] = hi_x;
    bmin_xx[m] = lo_xx;
    bmax_xx[m] = hi_xx;
}

extern "C" __global__ void zscore_zonemap_filter_fp64(
    const double* __restrict__ x,
    const double* __restrict__ bmin_x,
    const double* __restrict__ bmax_x,
    const double* __restrict__ bmin_xx,
    const double* __restrict__ bmax_xx,
    int T,
    int block_len,
    int num_blocks,
    const double* __restrict__ gains,
    int G,
    const double* __restrict__ z_thresholds,
    double max_x,
    double sigma_floor,
    int sample_seed,
    int monitor_from,
    int* __restrict__ dense_out,
    ZCandidate* __restrict__ cand_queue,
    int* __restrict__ cand_count,
    int max_cands
) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= G) {
        return;
    }

    const double g = gains[gid];
    int live = 0;
    int unresolved_mask = 0;
    int ans[4] = {3 * T, 3 * T, 3 * T, 3 * T};
    for (int k = 0; k < 4; ++k) {
        bool finite = true;
        const bool never = zscore_analytic_never_crosses(g, z_thresholds[k], sigma_floor, T, max_x, &finite);
        if (!finite) {
            unresolved_mask |= (1 << k);
        } else if (!never) {
            live |= (1 << k);
        }
    }

    if (live != 0) {
        double mu0 = 0.0;
        double m20 = 0.0;
        int start_frame = 0;
        zscore_init_moments(x, sample_seed, monitor_from, mu0, m20, start_frame);

        double aB_lo = 0.0;
        double aB_hi = 0.0;
        zscore_block_gain_power_fp64(g, block_len, aB_lo, aB_hi);

        double mu_lb = mu0;
        double mu_ub = mu0;
        double m2_lb = m20;
        double m2_ub = m20;
        const double max_x2 = __dmul_ru(max_x, max_x);
        const double step_pad_m = zscore_block_pad_ru64(g, block_len, max_x);
        const double step_pad_v = zscore_block_pad_ru64(g, block_len, max_x2);

        const int first_blk = start_frame / block_len;
        for (int m = first_blk; m < num_blocks && live != 0; ++m) {
            const int t0 = max(start_frame, m * block_len);
            const int t1 = min(T, (m + 1) * block_len);
            const int len = t1 - t0;
            if (len <= 0) {
                continue;
            }

            const double lx = bmin_x[m];
            const double hx = bmax_x[m];
            const double lxx = bmin_xx[m];
            const double hxx = bmax_xx[m];
            const double pad_m = (len == block_len) ? step_pad_m : zscore_block_pad_ru64(g, len, max_x);
            const double pad_v = (len == block_len) ? step_pad_v : zscore_block_pad_ru64(g, len, max_x2);

            const double blk_mu_lo = __dsub_rd(fmin(mu_lb, lx), pad_m);
            const double blk_mu_hi = __dadd_ru(fmax(mu_ub, hx), pad_m);
            const double blk_m2_lo = __dsub_rd(fmin(m2_lb, lxx), pad_v);

            const double dl = __dsub_rd(lx, blk_mu_hi);
            const double dh = __dsub_ru(hx, blk_mu_lo);
            const double max_res = fmax(-dl, dh);
            const double max_absmu = fmax(fabs(blk_mu_lo), fabs(blk_mu_hi));
            const double raw_var_lb = __dsub_rd(blk_m2_lo, __dmul_ru(max_absmu, max_absmu));
            const double blk_var_lb = fmax(sigma_floor, raw_var_lb);
            const double res2_ub = __dmul_ru(max_res, max_res);

            const bool blk_ok = isfinite(lx) && isfinite(hx) && isfinite(lxx) && isfinite(hxx) &&
                                isfinite(mu_lb) && isfinite(mu_ub) && isfinite(m2_lb) && isfinite(m2_ub) &&
                                isfinite(pad_m) && isfinite(pad_v) &&
                                isfinite(blk_mu_lo) && isfinite(blk_mu_hi) && isfinite(blk_m2_lo) &&
                                isfinite(dl) && isfinite(dh) && isfinite(max_res) && isfinite(res2_ub) &&
                                isfinite(raw_var_lb) && isfinite(blk_var_lb) && isfinite(sigma_floor);
            if (!blk_ok) {
                unresolved_mask |= live;
                live = 0;
                break;
            }

            int suspect = 0;
            if (t1 > monitor_from) {
                for (int k = 0; k < 4; ++k) {
                    if (live & (1 << k)) {
                        const double z2_lb = __dmul_rd(z_thresholds[k], z_thresholds[k]);
                        const double rhs_lb = __dmul_rd(z2_lb, blk_var_lb);
                        if (!(isfinite(z2_lb) && isfinite(rhs_lb)) || res2_ub >= rhs_lb) {
                            suspect |= (1 << k);
                        }
                    }
                }
            }

            if (suspect != 0) {
                unresolved_mask |= suspect;
                live ^= suspect;
            }
            if (live == 0) {
                break;
            }

            double al_lo = aB_lo;
            double al_hi = aB_hi;
            if (len != block_len) {
                zscore_block_gain_power_fp64(g, len, al_lo, al_hi);
            }
            const double om_l = fmax(0.0, __dsub_rd(1.0, al_hi));
            const double om_u = __dsub_ru(1.0, al_lo);

            const double mu_lb_raw = __dsub_rd(__dadd_rd(__dmul_rd(al_lo, mu_lb), __dmul_rd(om_l, lx)), pad_m);
            const double m2_lb_raw = __dsub_rd(__dadd_rd(__dmul_rd(al_lo, m2_lb), __dmul_rd(om_l, lxx)), pad_v);
            mu_ub = __dadd_ru(__dadd_ru(__dmul_ru(al_hi, mu_ub), __dmul_ru(om_u, hx)), pad_m);
            m2_ub = __dadd_ru(__dadd_ru(__dmul_ru(al_hi, m2_ub), __dmul_ru(om_u, hxx)), pad_v);
            if (!(isfinite(al_lo) && isfinite(al_hi) && isfinite(mu_lb_raw) && isfinite(m2_lb_raw) &&
                  isfinite(mu_ub) && isfinite(m2_ub))) {
                unresolved_mask |= live;
                live = 0;
                break;
            }
            mu_lb = fmax(0.0, mu_lb_raw);
            m2_lb = fmax(0.0, m2_lb_raw);
        }
    }

    const long long base = 4LL * gid;
    for (int k = 0; k < 4; ++k) {
        dense_out[base + k] = ans[k];
    }
    if (unresolved_mask != 0) {
        const int pos = atomicAdd(cand_count, 1);
        if (pos < max_cands) {
            cand_queue[pos] = ZCandidate{gid, unresolved_mask};
        }
    }
}

extern "C" __global__ void zscore_zonemap_verify_serial_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    const double* __restrict__ z_thresholds,
    double sigma_floor,
    int sample_seed,
    int monitor_from,
    const ZCandidate* __restrict__ cand_queue,
    const int* __restrict__ cand_count_ptr,
    int* __restrict__ dense_out
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_cands = *cand_count_ptr;
    if (idx >= n_cands) {
        return;
    }

    const ZCandidate job = cand_queue[idx];
    const double g = gains[job.gid];
    const double a = 1.0 - g;
    double mu = 0.0;
    double m2 = 0.0;
    int start_frame = 0;
    zscore_init_moments(x, sample_seed, monitor_from, mu, m2, start_frame);

    double z2[4];
    for (int k = 0; k < 4; ++k) {
        z2[k] = __dmul_rn(z_thresholds[k], z_thresholds[k]);
    }

    int live = job.live_mask;
    int ans[4] = {3 * T, 3 * T, 3 * T, 3 * T};

    for (int t = start_frame; t < T && live != 0; ++t) {
        const double xt = x[t];
        const double xx = __dmul_rn(xt, xt);
        mu = fma(g, xt, __dmul_rn(a, mu));
        m2 = fma(g, xx, __dmul_rn(a, m2));
        if (t < monitor_from) {
            continue;
        }
        const double var = fmax(sigma_floor, m2 - __dmul_rn(mu, mu));
        const double diff = xt - mu;
        const double diff2 = __dmul_rn(diff, diff);
        for (int k = 0; k < 4; ++k) {
            if ((live & (1 << k)) && diff2 > __dmul_rn(z2[k], var)) {
                ans[k] = 3 * t + 1;
                live ^= (1 << k);
            }
        }
    }

    const long long base = 4LL * job.gid;
    for (int k = 0; k < 4; ++k) {
        if (job.live_mask & (1 << k)) {
            dense_out[base + k] = ans[k];
        }
    }
}

// ----------------------------------------------------------------------------
// 3. ZG_serial_fp64 — Parameter-Axis Midpoint + Radial Envelope (ZG-Ser, Table 7)
// ----------------------------------------------------------------------------

extern "C" __global__ void zscore_level1_serial_fp64(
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

    const double c = 0.5 * (g_lo + g_hi);
    const double a_c = 1.0 - c;
    const double w = fmax(__dsub_ru(c, g_lo), __dsub_ru(g_hi, c));
    const double cw = __dadd_ru(c, w);
    const double au = __dmul_ru(1.0 + 8.0 * FP64_EPS, __dsub_ru(1.0, g_lo));

    double mu = 0.0, m2 = 0.0;
    int start_frame = 0;
    zscore_init_moments(x, sample_seed, monitor_from, mu, m2, start_frame);

    double em = 0.0, ev = 0.0;
    int lp[4] = {T, T, T, T};
    int lc[4] = {0, 0, 0, 0};
    int active = live;

    if (!(isfinite(c) && isfinite(w) && isfinite(au) && isfinite(mu) && isfinite(m2))) {
        for (int k = 0; k < 4; ++k) {
            if (active & (1 << k)) { lp[k] = start_frame; lc[k] = 0; }
        }
        active = 0;
    }

    int visited_steps = 0;
    for (int t = start_frame; t < T && active != 0; ++t) {
        ++visited_steps;
        const double xt = x[t];
        const double xx = __dmul_rn(xt, xt);
        zscore_step_error_ru64(xt, xx, mu, m2, cw, w, au, em, ev);
        mu = fma(c, xt, __dmul_rn(a_c, mu));
        m2 = fma(c, xx, __dmul_rn(a_c, m2));
        if (!(isfinite(mu) && isfinite(m2) && isfinite(em) && isfinite(ev))) {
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
            zbound_directed_fp64(xt, mu, m2, em, ev, z_thresholds[k], sigma_floor, pos, cer);
            if (pos) {
                lp[k] = t;
                lc[k] = cer ? 1 : 0;
                active ^= (1 << k);
            }
        }
    }
    if (stats != nullptr && visited_steps > 0) {
        atomicAdd(&stats[4], static_cast<unsigned long long>(visited_steps));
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

extern "C" __global__ void zscore_subdivide_serial_fp64(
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

    const double c = 0.5 * (g_lo + g_hi);
    const double a_c = 1.0 - c;
    const double w = fmax(__dsub_ru(c, g_lo), __dsub_ru(g_hi, c));
    const double cw = __dadd_ru(c, w);
    const double au = __dmul_ru(1.0 + 8.0 * FP64_EPS, __dsub_ru(1.0, g_lo));

    double mu = 0.0, m2 = 0.0;
    int start_frame = 0;
    zscore_init_moments(x, sample_seed, monitor_from, mu, m2, start_frame);

    if (!(isfinite(c) && isfinite(w) && isfinite(au) && isfinite(mu) && isfinite(m2))) {
        const int idx = atomicAdd(out_count, 1);
        if (idx < out_cap) out_nodes[idx] = ZNode{lo, hi, par.k};
        return;
    }

    double em = 0.0, ev = 0.0;
    int visited = 0;
    for (int t = start_frame; t < T; ++t) {
        ++visited;
        const double xt = x[t];
        const double xx = __dmul_rn(xt, xt);
        zscore_step_error_ru64(xt, xx, mu, m2, cw, w, au, em, ev);
        mu = fma(c, xt, __dmul_rn(a_c, mu));
        m2 = fma(c, xx, __dmul_rn(a_c, m2));
        if (!(isfinite(mu) && isfinite(m2) && isfinite(em) && isfinite(ev))) {
            if (stats != nullptr) atomicAdd(&stats[4], static_cast<unsigned long long>(visited));
            const int idx = atomicAdd(out_count, 1);
            if (idx < out_cap) out_nodes[idx] = ZNode{lo, hi, par.k};
            return;
        }
        if (t < monitor_from) continue;
        bool pos = false, cer = false;
        zbound_directed_fp64(xt, mu, m2, em, ev, zt, sigma_floor, pos, cer);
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

// ----------------------------------------------------------------------------
// 4. Moment-Interval Baselines: BoxIA (Serial & TP32) and CornerIA (Serial)
// ----------------------------------------------------------------------------

__device__ __forceinline__ double fast_pow_rd64(double a, int n) {
    double res = 1.0;
    double base = a;
    int e = n;
    while (e > 0) {
        if (e & 1) res = __dmul_rd(res, base);
        e >>= 1;
        if (e > 0) base = __dmul_rd(base, base);
    }
    return res;
}

__device__ __forceinline__ void warp_affine_scan2_rd64(
    double& a_val, double& y1_val, double& y2_val, int lane
) {
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const double prev_a = __shfl_up_sync(0xffffffffu, a_val, offset);
        const double prev_y1 = __shfl_up_sync(0xffffffffu, y1_val, offset);
        const double prev_y2 = __shfl_up_sync(0xffffffffu, y2_val, offset);
        if (lane >= offset) {
            y1_val = __fma_rd(a_val, prev_y1, y1_val);
            y2_val = __fma_rd(a_val, prev_y2, y2_val);
            a_val = __dmul_rd(a_val, prev_a);
        }
    }
}

__device__ __forceinline__ void zscore_box_predicate_fp64(
    double xt,
    double mu_lo,
    double mu_hi,
    double m2_lo,
    double m2_hi,
    double z_thresh,
    double sigma_floor,
    bool& possible_out,
    bool& certain_out
) {
    const double dl = __dsub_rd(xt, mu_hi);
    const double dh = __dsub_ru(xt, mu_lo);
    const double d_lo = fmax(0.0, fmax(dl, -dh));
    const double d_hi = fmax(-dl, dh);
    const double d2_lb = __dmul_rd(d_lo, d_lo);
    const double d2_ub = __dmul_ru(d_hi, d_hi);

    const double amu_lo = fmax(0.0, fmax(mu_lo, -mu_hi));
    const double amu_hi = fmax(-mu_lo, mu_hi);
    const double raw_v_lb = __dsub_rd(m2_lo, __dmul_ru(amu_hi, amu_hi));
    const double raw_v_ub = __dsub_ru(m2_hi, __dmul_rd(amu_lo, amu_lo));
    const double v_lb = fmax(sigma_floor, raw_v_lb);
    const double v_ub = fmax(sigma_floor, raw_v_ub);

    const double z2_lb = __dmul_rd(z_thresh, z_thresh);
    const double z2_ub = __dmul_ru(z_thresh, z_thresh);
    const double rhs_lb = __dmul_rd(z2_lb, v_lb);
    const double rhs_ub = __dmul_ru(z2_ub, v_ub);

    const bool ok = isfinite(xt) && isfinite(mu_lo) && isfinite(mu_hi) &&
                    isfinite(m2_lo) && isfinite(m2_hi) &&
                    isfinite(dl) && isfinite(dh) && isfinite(d2_lb) && isfinite(d2_ub) &&
                    isfinite(raw_v_lb) && isfinite(raw_v_ub) &&
                    isfinite(sigma_floor) && isfinite(v_lb) && isfinite(v_ub) &&
                    isfinite(z_thresh) && isfinite(z2_lb) && isfinite(z2_ub) &&
                    isfinite(rhs_lb) && isfinite(rhs_ub);
    if (!ok) {
        possible_out = true;
        certain_out = false;
        return;
    }
    possible_out = (d2_ub >= rhs_lb);
    certain_out = (d2_lb > rhs_ub);
}

extern "C" __global__ void zscore_level1_boxia_fp64(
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
    const double a_lo = __dsub_rd(1.0, g_hi);
    const double a_hi = __dsub_ru(1.0, g_lo);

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

    double mu0 = 0.0, m20 = 0.0;
    int start_frame = 0;
    zscore_init_moments(x, sample_seed, monitor_from, mu0, m20, start_frame);

    double mu_lo = mu0, mu_hi = mu0, m2_lo = m20, m2_hi = m20;
    int lp[4] = {T, T, T, T};
    int lc[4] = {0, 0, 0, 0};
    int active = live;

    if (!(isfinite(a_lo) && isfinite(a_hi) && isfinite(g_lo) && isfinite(g_hi) &&
          a_lo >= 0.0 && g_lo >= 0.0 && isfinite(mu_lo) && isfinite(m2_lo) && isfinite(sigma_floor))) {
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
        mu_lo = __dadd_rd(__dmul_rd(a_lo, mu_lo), __dmul_rd(g_lo, xt));
        mu_hi = __dadd_ru(__dmul_ru(a_hi, mu_hi), __dmul_ru(g_hi, xt));
        m2_lo = __dadd_rd(__dmul_rd(a_lo, m2_lo), __dmul_rd(g_lo, xx));
        m2_hi = __dadd_ru(__dmul_ru(a_hi, m2_hi), __dmul_ru(g_hi, xx));
        if (!(isfinite(xt) && isfinite(xx) && isfinite(mu_lo) && isfinite(mu_hi) &&
              isfinite(m2_lo) && isfinite(m2_hi))) {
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

extern "C" __global__ void zscore_subdivide_boxia_serial_fp64(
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

    const double a_lo = __dsub_rd(1.0, g_hi);
    const double a_hi = __dsub_ru(1.0, g_lo);
    double mu0 = 0.0, m20 = 0.0;
    int start_frame = 0;
    zscore_init_moments(x, sample_seed, monitor_from, mu0, m20, start_frame);

    if (!(isfinite(a_lo) && isfinite(a_hi) && isfinite(g_lo) && isfinite(g_hi) &&
          a_lo >= 0.0 && g_lo >= 0.0 && isfinite(mu0) && isfinite(m20) && isfinite(sigma_floor))) {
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
        mu_lo = __dadd_rd(__dmul_rd(a_lo, mu_lo), __dmul_rd(g_lo, xt));
        mu_hi = __dadd_ru(__dmul_ru(a_hi, mu_hi), __dmul_ru(g_hi, xt));
        m2_lo = __dadd_rd(__dmul_rd(a_lo, m2_lo), __dmul_rd(g_lo, xx));
        m2_hi = __dadd_ru(__dmul_ru(a_hi, m2_hi), __dmul_ru(g_hi, xx));
        if (!(isfinite(xt) && isfinite(xx) && isfinite(mu_lo) && isfinite(mu_hi) &&
              isfinite(m2_lo) && isfinite(m2_hi))) {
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

// All-Layer BoxIA-TP32 Level-1: 32-lane directed-rounding RD/RU segmented prefix scan
// on nonnegative inputs + chunk skip + exact step-by-step RD/RU replay (zero replay to t=0).
extern "C" __global__ void zscore_level1_boxia_tp32_fp64(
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
    const int bin_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int num_bins = (G + bin_stride - 1) / bin_stride;
    if (bin_id >= num_bins) return;

    const int lo = bin_id * bin_stride;
    const int hi = min(G, lo + bin_stride);
    const double g_lo = gains[lo];
    const double g_hi = gains[hi - 1];

    int active_k_mask = 0;
    for (int k = 0; k < 4; ++k) {
        bool finite = true;
        const bool never = zscore_analytic_never_crosses(g_lo, z_thresholds[k], sigma_floor, T, max_x, &finite);
        if (!finite) {
            if (lane == 0) {
                const int pos = atomicAdd(unres_count, 1);
                if (pos < unres_cap) unres_nodes[pos] = ZNode{lo, hi, k};
                if (stats != nullptr) atomicAdd(&stats[2], 1ULL);
            }
        } else if (never) {
            if (lane == 0) {
                emit_rle_segment(k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap);
                if (stats != nullptr) atomicAdd(&stats[0], 1ULL);
            }
        } else {
            active_k_mask |= (1 << k);
        }
    }
    if (active_k_mask == 0) return;

    double mu0 = 0.0, m20 = 0.0;
    int start_frame = 0;
    zscore_init_moments(x, sample_seed, monitor_from, mu0, m20, start_frame);

    const double a_lo = __dsub_rd(1.0, g_hi);
    const double a_hi = __dsub_ru(1.0, g_lo);
    // Conservative Pass-1 segmented scan slopes covering native RN step + FMA rounding.
    const double a_lo_p1 = fmax(0.0, __dmul_rd(1.0 - 4.0 * FP64_EPS, a_lo));
    const double g_lo_p1 = fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, g_lo));
    const double a_hi_p1 = __dmul_ru(1.0 + 4.0 * FP64_EPS, a_hi);
    const double g_hi_p1 = __dmul_ru(1.0 + 2.0 * FP64_EPS, g_hi);

    if (!(isfinite(a_lo) && isfinite(a_hi) && isfinite(a_lo_p1) && isfinite(a_hi_p1) &&
          isfinite(g_lo_p1) && isfinite(g_hi_p1) && a_lo >= 0.0 && g_lo >= 0.0 &&
          isfinite(mu0) && isfinite(m20) && isfinite(sigma_floor))) {
        if (lane == 0) {
            for (int k = 0; k < 4; ++k) {
                if (!(active_k_mask & (1 << k))) continue;
                const int pos = atomicAdd(unres_count, 1);
                if (pos < unres_cap) unres_nodes[pos] = ZNode{lo, hi, k};
                if (stats != nullptr) atomicAdd(&stats[2], 1ULL);
            }
        }
        return;
    }

    const int T_span = T - start_frame;
    const int chunk = max(1, (T_span + 31) >> 5);
    const int t_lo = start_frame + lane * chunk;
    const int t_hi = min(T, t_lo + chunk);
    const int len = max(0, t_hi - t_lo);

    // Pass 1: Zero-entry RD lower and RU upper local states + directed warp affine scans.
    double mul_loc = (lane == 0) ? mu0 : 0.0;
    double m2l_loc = (lane == 0) ? m20 : 0.0;
    double muh_loc = (lane == 0) ? mu0 : 0.0;
    double m2h_loc = (lane == 0) ? m20 : 0.0;
    bool p1_ok = true;
    for (int t = t_lo; t < t_hi; ++t) {
        const double xt = x[t];
        const double xx = __dmul_rn(xt, xt);
        mul_loc = fmax(0.0, __dsub_rd(__dadd_rd(__dmul_rd(a_lo_p1, mul_loc), __dmul_rd(g_lo_p1, xt)), 0x1p-1071));
        m2l_loc = fmax(0.0, __dsub_rd(__dadd_rd(__dmul_rd(a_lo_p1, m2l_loc), __dmul_rd(g_lo_p1, xx)), 0x1p-1071));
        muh_loc = __dadd_ru(__dadd_ru(__dmul_ru(a_hi_p1, muh_loc), __dmul_ru(g_hi_p1, xt)), 0x1p-1071);
        m2h_loc = __dadd_ru(__dadd_ru(__dmul_ru(a_hi_p1, m2h_loc), __dmul_ru(g_hi_p1, xx)), 0x1p-1071);
        if (!(isfinite(xt) && isfinite(xx))) p1_ok = false;
    }
    double al_scan = fast_pow_rd64(a_lo_p1, len);
    double sl_mu = mul_loc, sl_m2 = m2l_loc;
    warp_affine_scan2_rd64(al_scan, sl_mu, sl_m2, lane);
    const double prev_mul = __shfl_up_sync(0xffffffffu, sl_mu, 1);
    const double prev_m2l = __shfl_up_sync(0xffffffffu, sl_m2, 1);
    const double mul_entry = (lane == 0) ? mu0 : fmax(0.0, __dsub_rd(prev_mul, __dmul_ru(0x1p-1071, double(t_lo - start_frame))));
    const double m2l_entry = (lane == 0) ? m20 : fmax(0.0, __dsub_rd(prev_m2l, __dmul_ru(0x1p-1071, double(t_lo - start_frame))));

    double ah_scan = fast_pow_ru64(a_hi_p1, len);
    double sh_mu = muh_loc, sh_m2 = m2h_loc;
    warp_affine_scan2_ru64(ah_scan, sh_mu, sh_m2, lane);
    const double prev_muh = __shfl_up_sync(0xffffffffu, sh_mu, 1);
    const double prev_m2h = __shfl_up_sync(0xffffffffu, sh_m2, 1);
    const double muh_entry = (lane == 0) ? mu0 : prev_muh;
    const double m2h_entry = (lane == 0) ? m20 : prev_m2h;

    p1_ok = p1_ok && isfinite(mul_entry) && isfinite(m2l_entry) && isfinite(muh_entry) && isfinite(m2h_entry);
    if (__any_sync(0xffffffffu, !p1_ok)) {
        if (stats != nullptr) {
            unsigned int lane_fr = static_cast<unsigned int>(len);
            for (int off = 16; off > 0; off >>= 1) lane_fr += __shfl_down_sync(0xffffffffu, lane_fr, off);
            if (lane == 0) atomicAdd(&stats[4], static_cast<unsigned long long>(lane_fr));
        }
        if (lane == 0) {
            for (int k = 0; k < 4; ++k) {
                if (!(active_k_mask & (1 << k))) continue;
                const int pos = atomicAdd(unres_count, 1);
                if (pos < unres_cap) unres_nodes[pos] = ZNode{lo, hi, k};
                if (stats != nullptr) atomicAdd(&stats[2], 1ULL);
            }
        }
        return;
    }

    // Pass 2: Step-by-step exact RD/RU BoxIA replay inside each chunk from guaranteed entries.
    double mu_lo = mul_entry, mu_hi = muh_entry, m2_lo = m2l_entry, m2_hi = m2h_entry;
    int lp[4] = {T, T, T, T};
    int lc[4] = {0, 0, 0, 0};
    int live_k = active_k_mask;
    int p2_steps = 0;
    for (int t = t_lo; t < t_hi && live_k != 0; ++t) {
        ++p2_steps;
        const double xt = x[t];
        const double xx = __dmul_rn(xt, xt);
        mu_lo = __dadd_rd(__dmul_rd(a_lo, mu_lo), __dmul_rd(g_lo, xt));
        mu_hi = __dadd_ru(__dmul_ru(a_hi, mu_hi), __dmul_ru(g_hi, xt));
        m2_lo = __dadd_rd(__dmul_rd(a_lo, m2_lo), __dmul_rd(g_lo, xx));
        m2_hi = __dadd_ru(__dmul_ru(a_hi, m2_hi), __dmul_ru(g_hi, xx));
        if (!(isfinite(xt) && isfinite(xx) && isfinite(mu_lo) && isfinite(mu_hi) &&
              isfinite(m2_lo) && isfinite(m2_hi))) {
            for (int k = 0; k < 4; ++k) {
                if (live_k & (1 << k)) { lp[k] = t; lc[k] = 0; }
            }
            live_k = 0;
            break;
        }
        if (t < monitor_from) continue;
        for (int k = 0; k < 4; ++k) {
            if (!(live_k & (1 << k))) continue;
            bool pos = false, cer = false;
            zscore_box_predicate_fp64(xt, mu_lo, mu_hi, m2_lo, m2_hi, z_thresholds[k], sigma_floor, pos, cer);
            if (pos) {
                lp[k] = t;
                lc[k] = cer ? 1 : 0;
                live_k ^= (1 << k);
            }
        }
    }

    if (stats != nullptr) {
        unsigned int lane_fr = static_cast<unsigned int>(len + p2_steps);
        for (int off = 16; off > 0; off >>= 1) lane_fr += __shfl_down_sync(0xffffffffu, lane_fr, off);
        if (lane == 0) atomicAdd(&stats[4], static_cast<unsigned long long>(lane_fr));
    }

    for (int k = 0; k < 4; ++k) {
        if (!(active_k_mask & (1 << k))) continue;
        const unsigned mask = __ballot_sync(0xffffffffu, lp[k] < T);
        int res_ans = -1;
        if (mask == 0) {
            res_ans = 3 * T;
        } else {
            const int first_lane = __ffs(mask) - 1;
            const int first_t = __shfl_sync(0xffffffffu, lp[k], first_lane);
            const int is_res = __shfl_sync(0xffffffffu, lc[k], first_lane);
            if (is_res != 0) res_ans = 3 * first_t + 1;
        }
        if (lane == 0) {
            if (res_ans >= 0) {
                emit_rle_segment(k, lo, hi, res_ans, seg_buf, seg_count, seg_cap);
                if (stats != nullptr) atomicAdd(&stats[1], 1ULL);
            } else {
                const int pos = atomicAdd(unres_count, 1);
                if (pos < unres_cap) unres_nodes[pos] = ZNode{lo, hi, k};
                if (stats != nullptr) atomicAdd(&stats[2], 1ULL);
            }
        }
    }
}

extern "C" __global__ void zscore_subdivide_boxia_tp32_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    const double* __restrict__ z_thresholds,
    int fanout,
    double max_x,
    double sigma_floor,
    int sample_seed,
    int monitor_from,
    const ZNode* __restrict__ in_nodes,
    const int* __restrict__ in_count_ptr,
    ZNode* __restrict__ out_nodes,
    int* __restrict__ out_count,
    int out_cap,
    RleSegment* __restrict__ seg_buf,
    int* __restrict__ seg_count,
    int seg_cap,
    unsigned long long* __restrict__ stats
) {
    const int n_in = *in_count_ptr;
    const int total = n_in * fanout;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ double s_mu0, s_m20;
    __shared__ int s_sf;
    if (threadIdx.x == 0) {
        double m0 = 0.0, v0 = 0.0;
        int sf0 = 0;
        zscore_init_moments(x, sample_seed, monitor_from, m0, v0, sf0);
        s_mu0 = m0; s_m20 = v0; s_sf = sf0;
    }
    __syncthreads();

    const int start_frame = s_sf;
    const int T_span = T - start_frame;
    const int chunk = max(1, (T_span + 31) >> 5);
    const int t_lo = start_frame + lane * chunk;
    const int t_hi = min(T, t_lo + chunk);
    const int len = max(0, t_hi - t_lo);

    for (int tid = warp_id; tid < total; tid += num_warps) {
        const ZNode par = in_nodes[tid / fanout];
        const int m = tid % fanout;
        const int span = par.hi - par.lo;
        const int step = (span + fanout - 1) / fanout;
        const int lo = par.lo + m * step;
        const int hi = min(par.hi, lo + step);
        if (lo >= hi) continue;

        const double g_lo = gains[lo];
        const double g_hi = gains[hi - 1];
        const double z_val = z_thresholds[par.k];
        bool an_fin = true;
        const bool an_never = zscore_analytic_never_crosses(g_lo, z_val, sigma_floor, T, max_x, &an_fin);
        if (!an_fin) {
            if (lane == 0) {
                const int pos = atomicAdd(out_count, 1);
                if (pos < out_cap) out_nodes[pos] = ZNode{lo, hi, par.k};
            }
            continue;
        }
        if (an_never) {
            if (lane == 0) {
                emit_rle_segment(par.k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap);
                if (stats != nullptr) atomicAdd(&stats[3], 1ULL);
            }
            continue;
        }

        const double a_lo = __dsub_rd(1.0, g_hi);
        const double a_hi = __dsub_ru(1.0, g_lo);
        const double a_lo_p1 = fmax(0.0, __dmul_rd(1.0 - 4.0 * FP64_EPS, a_lo));
        const double g_lo_p1 = fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, g_lo));
        const double a_hi_p1 = __dmul_ru(1.0 + 4.0 * FP64_EPS, a_hi);
        const double g_hi_p1 = __dmul_ru(1.0 + 2.0 * FP64_EPS, g_hi);
        if (!(isfinite(a_lo) && isfinite(a_hi) && isfinite(a_lo_p1) && isfinite(a_hi_p1) &&
              isfinite(g_lo_p1) && isfinite(g_hi_p1) && a_lo >= 0.0 && g_lo >= 0.0 &&
              isfinite(s_mu0) && isfinite(s_m20) && isfinite(sigma_floor))) {
            if (lane == 0) {
                const int pos = atomicAdd(out_count, 1);
                if (pos < out_cap) out_nodes[pos] = ZNode{lo, hi, par.k};
            }
            continue;
        }

        double mul_loc = (lane == 0) ? s_mu0 : 0.0;
        double m2l_loc = (lane == 0) ? s_m20 : 0.0;
        double muh_loc = (lane == 0) ? s_mu0 : 0.0;
        double m2h_loc = (lane == 0) ? s_m20 : 0.0;
        bool p1_ok = true;
        for (int t = t_lo; t < t_hi; ++t) {
            const double xt = x[t];
            const double xx = __dmul_rn(xt, xt);
            mul_loc = fmax(0.0, __dsub_rd(__dadd_rd(__dmul_rd(a_lo_p1, mul_loc), __dmul_rd(g_lo_p1, xt)), 0x1p-1071));
            m2l_loc = fmax(0.0, __dsub_rd(__dadd_rd(__dmul_rd(a_lo_p1, m2l_loc), __dmul_rd(g_lo_p1, xx)), 0x1p-1071));
            muh_loc = __dadd_ru(__dadd_ru(__dmul_ru(a_hi_p1, muh_loc), __dmul_ru(g_hi_p1, xt)), 0x1p-1071);
            m2h_loc = __dadd_ru(__dadd_ru(__dmul_ru(a_hi_p1, m2h_loc), __dmul_ru(g_hi_p1, xx)), 0x1p-1071);
            if (!(isfinite(xt) && isfinite(xx))) p1_ok = false;
        }
        double al_scan = fast_pow_rd64(a_lo_p1, len);
        double sl_mu = mul_loc, sl_m2 = m2l_loc;
        warp_affine_scan2_rd64(al_scan, sl_mu, sl_m2, lane);
        const double prev_mul = __shfl_up_sync(0xffffffffu, sl_mu, 1);
        const double prev_m2l = __shfl_up_sync(0xffffffffu, sl_m2, 1);
        const double mul_entry = (lane == 0) ? s_mu0 : fmax(0.0, __dsub_rd(prev_mul, __dmul_ru(0x1p-1071, double(t_lo - start_frame))));
        const double m2l_entry = (lane == 0) ? s_m20 : fmax(0.0, __dsub_rd(prev_m2l, __dmul_ru(0x1p-1071, double(t_lo - start_frame))));

        double ah_scan = fast_pow_ru64(a_hi_p1, len);
        double sh_mu = muh_loc, sh_m2 = m2h_loc;
        warp_affine_scan2_ru64(ah_scan, sh_mu, sh_m2, lane);
        const double prev_muh = __shfl_up_sync(0xffffffffu, sh_mu, 1);
        const double prev_m2h = __shfl_up_sync(0xffffffffu, sh_m2, 1);
        const double muh_entry = (lane == 0) ? s_mu0 : prev_muh;
        const double m2h_entry = (lane == 0) ? s_m20 : prev_m2h;

        p1_ok = p1_ok && isfinite(mul_entry) && isfinite(m2l_entry) && isfinite(muh_entry) && isfinite(m2h_entry);
        if (__any_sync(0xffffffffu, !p1_ok)) {
            if (stats != nullptr) {
                unsigned int lane_fr = static_cast<unsigned int>(len);
                for (int off = 16; off > 0; off >>= 1) lane_fr += __shfl_down_sync(0xffffffffu, lane_fr, off);
                if (lane == 0) atomicAdd(&stats[4], static_cast<unsigned long long>(lane_fr));
            }
            if (lane == 0) {
                const int pos = atomicAdd(out_count, 1);
                if (pos < out_cap) out_nodes[pos] = ZNode{lo, hi, par.k};
            }
            continue;
        }

        double mu_lo = mul_entry, mu_hi = muh_entry, m2_lo = m2l_entry, m2_hi = m2h_entry;
        int lp = T;
        int lc = 0;
        int p2_steps = 0;
        for (int t = t_lo; t < t_hi; ++t) {
            ++p2_steps;
            const double xt = x[t];
            const double xx = __dmul_rn(xt, xt);
            mu_lo = __dadd_rd(__dmul_rd(a_lo, mu_lo), __dmul_rd(g_lo, xt));
            mu_hi = __dadd_ru(__dmul_ru(a_hi, mu_hi), __dmul_ru(g_hi, xt));
            m2_lo = __dadd_rd(__dmul_rd(a_lo, m2_lo), __dmul_rd(g_lo, xx));
            m2_hi = __dadd_ru(__dmul_ru(a_hi, m2_hi), __dmul_ru(g_hi, xx));
            if (!(isfinite(xt) && isfinite(xx) && isfinite(mu_lo) && isfinite(mu_hi) &&
                  isfinite(m2_lo) && isfinite(m2_hi))) {
                lp = t; lc = 0; break;
            }
            if (t < monitor_from) continue;
            bool pos = false, cer = false;
            zscore_box_predicate_fp64(xt, mu_lo, mu_hi, m2_lo, m2_hi, z_val, sigma_floor, pos, cer);
            if (pos) {
                lp = t; lc = cer ? 1 : 0; break;
            }
        }
        if (stats != nullptr) {
            unsigned int lane_fr = static_cast<unsigned int>(len + p2_steps);
            for (int off = 16; off > 0; off >>= 1) lane_fr += __shfl_down_sync(0xffffffffu, lane_fr, off);
            if (lane == 0) atomicAdd(&stats[4], static_cast<unsigned long long>(lane_fr));
        }

        const unsigned mask = __ballot_sync(0xffffffffu, lp < T);
        int res_ans = -1;
        if (mask == 0) {
            res_ans = 3 * T;
        } else {
            const int first_lane = __ffs(mask) - 1;
            const int first_t = __shfl_sync(0xffffffffu, lp, first_lane);
            const int is_res = __shfl_sync(0xffffffffu, lc, first_lane);
            if (is_res != 0) res_ans = 3 * first_t + 1;
        }
        if (lane == 0) {
            if (res_ans >= 0) {
                emit_rle_segment(par.k, lo, hi, res_ans, seg_buf, seg_count, seg_cap);
                if (stats != nullptr) atomicAdd(&stats[3], 1ULL);
            } else {
                const int pos = atomicAdd(out_count, 1);
                if (pos < out_cap) out_nodes[pos] = ZNode{lo, hi, par.k};
            }
        }
    }
}

// Four-Corner Bi-Affine Envelope step helper (covers RN(1-g) 1-ULP base rounding via
// a_hi(g*) = RU((1+2*eps)*RU(1-g*)), a_lo(g*) = RD((1-2*eps)*RD(1-g*)),
// g_hi(g*) = RU((1+eps)*g*), g_lo(g*) = RD((1-eps)*g*), plus 0x1p-1071 subnormal floor).
__device__ __forceinline__ bool zscore_corner_step_fp64(
    double s_t,
    double g_lo_L, double g_lo_R,
    double g_hi_L, double g_hi_R,
    double a_lo_L, double a_lo_R,
    double a_hi_L, double a_hi_R,
    double& m_lo,
    double& m_hi
) {
    const double l_L = fmax(0.0, __dsub_rd(__fma_rd(a_lo_L, m_lo, __dmul_rd(g_lo_L, s_t)), 0x1p-1071));
    const double l_R = fmax(0.0, __dsub_rd(__fma_rd(a_lo_R, m_lo, __dmul_rd(g_lo_R, s_t)), 0x1p-1071));
    const double u_L = __dadd_ru(__fma_ru(a_hi_L, m_hi, __dmul_ru(g_hi_L, s_t)), 0x1p-1071);
    const double u_R = __dadd_ru(__fma_ru(a_hi_R, m_hi, __dmul_ru(g_hi_R, s_t)), 0x1p-1071);
    if (!(isfinite(s_t) && isfinite(l_L) && isfinite(l_R) && isfinite(u_L) && isfinite(u_R))) {
        return false;
    }
    m_lo = fmin(l_L, l_R);
    m_hi = fmax(u_L, u_R);
    return true;
}

extern "C" __global__ void zscore_level1_corner_serial_fp64(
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

    const double g_lo_L = fmax(0.0, __dmul_rd(1.0 - FP64_EPS, g_lo));
    const double g_lo_R = fmax(0.0, __dmul_rd(1.0 - FP64_EPS, g_hi));
    const double g_hi_L = __dmul_ru(1.0 + FP64_EPS, g_lo);
    const double g_hi_R = __dmul_ru(1.0 + FP64_EPS, g_hi);
    const double a_lo_L = fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, __dsub_rd(1.0, g_lo)));
    const double a_lo_R = fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, __dsub_rd(1.0, g_hi)));
    const double a_hi_L = __dmul_ru(1.0 + 2.0 * FP64_EPS, __dsub_ru(1.0, g_lo));
    const double a_hi_R = __dmul_ru(1.0 + 2.0 * FP64_EPS, __dsub_ru(1.0, g_hi));

    double mu0 = 0.0, m20 = 0.0;
    int start_frame = 0;
    zscore_init_moments(x, sample_seed, monitor_from, mu0, m20, start_frame);

    double mu_lo = mu0, mu_hi = mu0, m2_lo = m20, m2_hi = m20;
    int lp[4] = {T, T, T, T};
    int lc[4] = {0, 0, 0, 0};
    int active = live;

    if (!(isfinite(g_lo_L) && isfinite(g_lo_R) && isfinite(g_hi_L) && isfinite(g_hi_R) &&
          isfinite(a_lo_L) && isfinite(a_lo_R) && isfinite(a_hi_L) && isfinite(a_hi_R) &&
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
        const bool ok_m = zscore_corner_step_fp64(xt, g_lo_L, g_lo_R, g_hi_L, g_hi_R, a_lo_L, a_lo_R, a_hi_L, a_hi_R, mu_lo, mu_hi);
        const bool ok_v = zscore_corner_step_fp64(xx, g_lo_L, g_lo_R, g_hi_L, g_hi_R, a_lo_L, a_lo_R, a_hi_L, a_hi_R, m2_lo, m2_hi);
        if (!(ok_m && ok_v)) {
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

extern "C" __global__ void zscore_subdivide_corner_serial_fp64(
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

    const double g_lo_L = fmax(0.0, __dmul_rd(1.0 - FP64_EPS, g_lo));
    const double g_lo_R = fmax(0.0, __dmul_rd(1.0 - FP64_EPS, g_hi));
    const double g_hi_L = __dmul_ru(1.0 + FP64_EPS, g_lo);
    const double g_hi_R = __dmul_ru(1.0 + FP64_EPS, g_hi);
    const double a_lo_L = fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, __dsub_rd(1.0, g_lo)));
    const double a_lo_R = fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, __dsub_rd(1.0, g_hi)));
    const double a_hi_L = __dmul_ru(1.0 + 2.0 * FP64_EPS, __dsub_ru(1.0, g_lo));
    const double a_hi_R = __dmul_ru(1.0 + 2.0 * FP64_EPS, __dsub_ru(1.0, g_hi));

    double mu0 = 0.0, m20 = 0.0;
    int start_frame = 0;
    zscore_init_moments(x, sample_seed, monitor_from, mu0, m20, start_frame);

    if (!(isfinite(g_lo_L) && isfinite(g_lo_R) && isfinite(g_hi_L) && isfinite(g_hi_R) &&
          isfinite(a_lo_L) && isfinite(a_lo_R) && isfinite(a_hi_L) && isfinite(a_hi_R) &&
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
        const bool ok_m = zscore_corner_step_fp64(xt, g_lo_L, g_lo_R, g_hi_L, g_hi_R, a_lo_L, a_lo_R, a_hi_L, a_hi_R, mu_lo, mu_hi);
        const bool ok_v = zscore_corner_step_fp64(xx, g_lo_L, g_lo_R, g_hi_L, g_hi_R, a_lo_L, a_lo_R, a_hi_L, a_hi_R, m2_lo, m2_hi);
        if (!(ok_m && ok_v)) {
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
