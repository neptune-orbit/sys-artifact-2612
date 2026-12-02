// ============================================================================
// zscore_shared.cu — Pure FP64 Z-Score Recursive RLE Tree (ZG_fp64)
//
// Architectural properties:
//   - 100% IEEE-754 binary64 from Level 1 through leaves.
//   - Level 1 shares one center-moment + error-envelope warp pass across all 4
//     thresholds (z = 2, 3, 4, 5), combining:
//       (1) Exact O(1) analytic never-crossing certificate,
//       (2) Cross-lane register seam jump J_i = RU(|z_i - m_{i+1}|) merged into
//           D_i before upward-rounded affine prefix scan,
//       (3) Cancellation-safe outward directed-rounding comparator `zbound_fp64`.
//   - Multi-level M-way subdivision splits only unresolved bins.
//   - Surviving leaf bins evaluate EVERY grid index i in [lo, hi) ONCE with exact
//     sequential FMA FP64 (`zscore_first_passage_seq_fma64`).
//   - Emits directly to compressed maximal RLE (`ZG-TP32`, §3.3, §4.1–§4.2, Table 7).
// ============================================================================

#include "common.cuh"

struct ZNode {
    int lo;
    int hi;
    int k;
};

// Reference Z-Score initialization (cold first-sample seed or 64-frame sample mean/m2).
__device__ __forceinline__ void zscore_init_moments(
    const double* __restrict__ x,
    int sample_seed,
    int monitor_from,
    double& mu0,
    double& m20,
    int& start_frame
) {
    if (sample_seed != 0) {
        double sum_x = 0.0;
        double sum_xx = 0.0;
        for (int i = 0; i < monitor_from; ++i) {
            sum_x += x[i];
            sum_xx = fma(x[i], x[i], sum_xx);
        }
        mu0 = sum_x / (double)monitor_from;
        m20 = sum_xx / (double)monitor_from;
        start_frame = monitor_from;
    } else {
        mu0 = x[0];
        m20 = __dmul_rn(x[0], x[0]);
        start_frame = 0;
    }
}

// Exact sequential FMA FP64 Z-Score first-passage query for one (g, z) pair.
// Encodes crossing at frame t as (3 * t + 1) and no crossing as (3 * T).
__device__ __forceinline__ int zscore_first_passage_seq_fma64(
    const double* __restrict__ x,
    int T,
    double g,
    double z_thresh,
    double sigma_floor,
    double mu0,
    double m20,
    int start_frame,
    int monitor_from
) {
    const double a = 1.0 - g;
    const double z2 = __dmul_rn(z_thresh, z_thresh);
    double mu = mu0;
    double m2 = m20;

    for (int t = start_frame; t < T; ++t) {
        const double xt = x[t];
        const double xx = __dmul_rn(xt, xt);
        mu = fma(g, xt, __dmul_rn(a, mu));
        m2 = fma(g, xx, __dmul_rn(a, m2));
        if (t < monitor_from) {
            continue;
        }
        const double var = fmax(sigma_floor, m2 - __dmul_rn(mu, mu));
        const double diff = xt - mu;
        if (__dmul_rn(diff, diff) > __dmul_rn(z2, var)) {
            return 3 * t + 1;
        }
    }
    return 3 * T;
}

// Exact O(1) analytic never-crossing bound for nonnegative streams:
//   For every g >= g_lo, when (z^2 - (1 - g_lo)/g_lo) * sf > E_analytic * (2 + Q + z^2),
//   no frame can ever satisfy (x_t - mu_t)^2 > z^2 * max(sf, m2_t - mu_t^2).
// Uses strict IEEE-754 hardware outward directed rounding (LHS rounded down,
// RHS rounded up) with domain and finiteness checks.
__device__ __forceinline__ bool zscore_analytic_never_crosses(
    double g_lo,
    double z_thresh,
    double sigma_floor,
    int T,
    double max_x,
    bool* finite = nullptr
) {
    if (!(g_lo > 0.0 && g_lo < 1.0 && sigma_floor > 0.0 && z_thresh > 0.0 && max_x >= 0.0 &&
          T >= 1 && T <= 32768 &&
          isfinite(g_lo) && isfinite(z_thresh) && isfinite(sigma_floor) && isfinite(max_x))) {
        if (finite != nullptr) *finite = false;
        return false;
    }
    const double one_m_g_ub = __dsub_ru(1.0, g_lo);
    const double q_ub = __ddiv_ru(one_m_g_ub, g_lo);
    const double z2_lb = __dmul_rd(z_thresh, z_thresh);
    const double z2_ub = __dmul_ru(z_thresh, z_thresh);
    if (!(isfinite(one_m_g_ub) && isfinite(q_ub) && isfinite(z2_lb) && isfinite(z2_ub))) {
        if (finite != nullptr) *finite = false;
        return false;
    }
    if (z2_lb <= q_ub) {
        if (finite != nullptr) *finite = true;
        return false;
    }
    const double lhs_lb = __dmul_rd(__dsub_rd(z2_lb, q_ub), sigma_floor);
    const double one_p_r_ub = __dadd_ru(1.0, max_x);
    const double r2_ub = __dmul_ru(one_p_r_ub, one_p_r_ub);
    const double e_ub = __dmul_ru(__dmul_ru(0x1p-45, (double)(T + 1)), r2_ub);
    const double factor_ub = __dadd_ru(__dadd_ru(2.0, q_ub), z2_ub);
    const double rhs_ub = __dmul_ru(e_ub, factor_ub);
    const bool ok = isfinite(lhs_lb) && isfinite(one_p_r_ub) && isfinite(r2_ub) &&
                    isfinite(e_ub) && isfinite(factor_ub) && isfinite(rhs_ub);
    if (finite != nullptr) *finite = ok;
    return ok && (lhs_lb > rhs_ub);
}

// Outward directed-rounding binary64 interval Z-Score predicate comparator.
// Sound for ALL native trajectories satisfying |mu_nat - mu| <= em and |m2_nat - m2| <= ev.
// Uses signed difference intervals [dl, dh] and guards non-finite intermediates/bounds.
// Two-stage evaluation: fast-rejects safe frames without keeping upper-bound registers live.
__device__ __forceinline__ void zbound_directed_fp64(
    double x,
    double mu,
    double m2,
    double em,
    double ev,
    double z_thresh,
    double sigma_floor,
    bool& possible_out,
    bool& certain_out
) {
    const double mu_lo = __dsub_rd(mu, em);
    const double mu_hi = __dadd_ru(mu, em);
    const double dl = __dsub_rd(x, mu_hi);
    const double dh = __dsub_ru(x, mu_lo);
    const double abs_d_lb = fmax(0.0, fmax(dl, -dh));
    const double abs_d_ub = fmax(-dl, dh);

    const double d2_ub = __dmul_ru(abs_d_ub, abs_d_ub);
    const double d2_lb = __dmul_rd(abs_d_lb, abs_d_lb);

    const double abs_mu_lb = fmax(0.0, fmax(mu_lo, -mu_hi));
    const double abs_mu_ub = fmax(-mu_lo, mu_hi);
    const double mu2_ub = __dmul_ru(abs_mu_ub, abs_mu_ub);
    const double mu2_lb = __dmul_rd(abs_mu_lb, abs_mu_lb);

    const double raw_v_lb = __dsub_rd(__dsub_rd(m2, ev), mu2_ub);
    const double raw_v_ub = __dsub_ru(__dadd_ru(m2, ev), mu2_lb);
    const double v_lb = fmax(sigma_floor, raw_v_lb);
    const double v_ub = fmax(sigma_floor, raw_v_ub);

    const double z2_lb = __dmul_rd(z_thresh, z_thresh);
    const double z2_ub = __dmul_ru(z_thresh, z_thresh);
    const double rhs_lb = __dmul_rd(z2_lb, v_lb);
    const double rhs_ub = __dmul_ru(z2_ub, v_ub);

    const bool ok = isfinite(x) && isfinite(mu) && isfinite(m2) && isfinite(em) && isfinite(ev) &&
                    isfinite(mu_lo) && isfinite(mu_hi) && isfinite(dl) && isfinite(dh) &&
                    isfinite(d2_lb) && isfinite(d2_ub) && isfinite(mu2_lb) && isfinite(mu2_ub) &&
                    isfinite(raw_v_lb) && isfinite(raw_v_ub) && isfinite(sigma_floor) &&
                    isfinite(v_lb) && isfinite(v_ub) && isfinite(z_thresh) &&
                    isfinite(z2_lb) && isfinite(z2_ub) && isfinite(rhs_lb) && isfinite(rhs_ub);
    if (!ok) {
        possible_out = true;
        certain_out = false;
        return;
    }
    possible_out = (d2_ub >= rhs_lb);
    certain_out = (d2_lb > rhs_ub);
}

// Exact upward-rounded |a - b| in ONE FP64 subtraction without NaN swallowing:
// if either operand is NaN, (a >= b) is false so one operand of __dsub_ru is NaN -> returns NaN.
__device__ __forceinline__ double abs_diff_ru64(double a, double b) {
    const bool ge = (a >= b);
    return __dsub_ru(ge ? a : b, ge ? b : a);
}

// Helper: compute exact directed-rounding local per-step rounding budget for
// center trajectory vs any native trajectory g in [g_lo, g_hi], including 8q subnormal floor.
__device__ __forceinline__ void zscore_step_error_ru64(
    double x,
    double xx,
    double mu,
    double m2,
    double cw,
    double w,
    double au,
    double& em,
    double& ev
) {
    // Upper bound on |x - mu| and |x^2 - m2| in 1 FP64 sub each, without NaN swallowing.
    const double dx_ub = abs_diff_ru64(x, mu);
    const double dxx_ub = abs_diff_ru64(xx, m2);

    // Per-step native + nominal FP64 rounding discrepancy + 8q (0x1p-1071) subnormal floor.
    const double pm = __fma_ru(16.0 * FP64_EPS, __dadd_ru(fabs(mu), __dmul_ru(cw, fabs(x))), 0x1p-1071);
    const double pv = __fma_ru(16.0 * FP64_EPS, __dadd_ru(fabs(m2), __dmul_ru(cw, fabs(xx))), 0x1p-1071);

    em = __dadd_ru(__fma_ru(au, em, __dmul_ru(w, dx_ub)), pm);
    ev = __dadd_ru(__fma_ru(au, ev, __dmul_ru(w, dxx_ub)), pv);
}

// ----------------------------------------------------------------------------
// Level 1: Coarse Pure-FP64 Bin Evaluation (Shares Pass 1 & 2 Across All 4 z!)
// Stats counters:
//   stats[0] = (bin, k) pairs pruned in O(1) analytically
//   stats[1] = (bin, k) pairs resolved by Level-1 two-moment envelope
//   stats[2] = (bin, k) pairs emitted to Level-2 subdivision
// ----------------------------------------------------------------------------

extern "C" __global__ void zscore_level1_coarse_fp64(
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
    if (bin_id >= num_bins) {
        return;
    }

    const int lo = bin_id * bin_stride;
    const int hi = min(G, lo + bin_stride);
    const double g_lo = gains[lo];
    const double g_hi = gains[hi - 1];

    // Check O(1) analytic never-crossing bound for all 4 thresholds first.
    int active_k_mask = 0;
    for (int k = 0; k < 4; ++k) {
        bool finite = true;
        const bool never = zscore_analytic_never_crosses(g_lo, z_thresholds[k], sigma_floor, T, max_x, &finite);
        if (!finite) {
            if (lane == 0) {
                const int pos = atomicAdd(unres_count, 1);
                if (pos < unres_cap) {
                    unres_nodes[pos] = ZNode{lo, hi, k};
                }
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
    if (active_k_mask == 0) {
        return;
    }

    const double c = 0.5 * (g_lo + g_hi);
    const double a_c = 1.0 - c;
    const double w = fmax(__dsub_ru(c, g_lo), __dsub_ru(g_hi, c));
    const double au = __dmul_ru(1.0 + 8.0 * FP64_EPS, __dsub_ru(1.0, g_lo));

    double mu0 = 0.0;
    double m20 = 0.0;
    int start_frame = 0;
    zscore_init_moments(x, sample_seed, monitor_from, mu0, m20, start_frame);

    if (!(isfinite(c) && isfinite(w) && isfinite(au) && isfinite(mu0) && isfinite(m20))) {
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

    // Pass 1: Zero-entry local center moments (mu, m2) + 32-lane RN64 affine scan.
    double mu_loc = (lane == 0) ? mu0 : 0.0;
    double m2_loc = (lane == 0) ? m20 : 0.0;
    for (int t = t_lo; t < t_hi; ++t) {
        const double xt = x[t];
        const double xx = __dmul_rn(xt, xt);
        mu_loc = fma(c, xt, __dmul_rn(a_c, mu_loc));
        m2_loc = fma(c, xx, __dmul_rn(a_c, m2_loc));
    }
    double a_scan = fast_pow_rn64(a_c, len);
    double s_mu = mu_loc;
    double s_m2 = m2_loc;
    warp_affine_scan2_rn64(a_scan, s_mu, s_m2, lane);
    const double prev_mu = __shfl_up_sync(0xffffffffu, s_mu, 1);
    const double prev_m2 = __shfl_up_sync(0xffffffffu, s_m2, 1);
    const double mu_entry = (lane == 0) ? mu0 : prev_mu;
    const double m2_entry = (lane == 0) ? m20 : prev_m2;

    // Pass 2: Replay chunk from (mu_entry, m2_entry), accumulate local error radii
    // (em_loc, ev_loc) with upward directed rounding, and record chunk extrema.
    double mu = mu_entry;
    double m2 = m2_entry;
    double em_loc = 0.0;
    double ev_loc = 0.0;
    double max_d_eloc = 0.0;
    double min_m2_eloc = 0x1.fffffffffffffp+1023;
    double max_absmu_eloc = 0.0;
    bool observed = false;

    const double cw_p2 = __dadd_ru(c, w);
    for (int t = t_lo; t < t_hi; ++t) {
        const double xt = x[t];
        const double xx = __dmul_rn(xt, xt);
        zscore_step_error_ru64(xt, xx, mu, m2, cw_p2, w, au, em_loc, ev_loc);
        mu = fma(c, xt, __dmul_rn(a_c, mu));
        m2 = fma(c, xx, __dmul_rn(a_c, m2));
        if (t >= monitor_from) {
            const double dx_ub = abs_diff_ru64(xt, mu);
            max_d_eloc = fmax(max_d_eloc, __dadd_ru(dx_ub, em_loc));
            min_m2_eloc = fmin(min_m2_eloc, __dsub_rd(m2, ev_loc));
            max_absmu_eloc = fmax(max_absmu_eloc, __dadd_ru(fabs(mu), em_loc));
            observed = true;
        }
    }

    // Cross-lane register seam jump J_i = RU(|z_i - m_{i+1}|) merged into D_i
    // BEFORE upward-rounded affine error scan.
    const double next_mu = __shfl_down_sync(0xffffffffu, mu_entry, 1);
    const double next_m2 = __shfl_down_sync(0xffffffffu, m2_entry, 1);
    if (lane < 31 && t_hi < T) {
        em_loc = __dadd_ru(em_loc, abs_diff_ru64(mu, next_mu));
        ev_loc = __dadd_ru(ev_loc, abs_diff_ru64(m2, next_m2));
    }

    const double au_pow = fast_pow_ru64(au, len);
    const double infl = fmax(1.0, au_pow);
    double au_scan = au_pow;
    double s_em = em_loc;
    double s_ev = ev_loc;
    warp_affine_scan2_ru64(au_scan, s_em, s_ev, lane);
    const double prev_em = __shfl_up_sync(0xffffffffu, s_em, 1);
    const double prev_ev = __shfl_up_sync(0xffffffffu, s_ev, 1);
    const double em_entry = (lane == 0) ? 0.0 : prev_em;
    const double ev_entry = (lane == 0) ? 0.0 : prev_ev;

    const bool pass2_lane_ok = isfinite(mu_entry) && isfinite(m2_entry) &&
                               isfinite(mu) && isfinite(m2) &&
                               isfinite(em_loc) && isfinite(ev_loc) &&
                               isfinite(au_pow) && isfinite(em_entry) && isfinite(ev_entry) &&
                               (!observed || (isfinite(max_d_eloc) && isfinite(min_m2_eloc) && isfinite(max_absmu_eloc)));
    if (__any_sync(0xffffffffu, !pass2_lane_ok)) {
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

    // Conservative chunk-skip bound across all active thresholds (inflating entry radii by infl).
    const double em_infl = __dmul_ru(infl, em_entry);
    const double ev_infl = __dmul_ru(infl, ev_entry);
    const double big_ub = __dadd_ru(max_d_eloc, em_infl);
    const double mu_ub = __dadd_ru(max_absmu_eloc, em_infl);
    const double raw_vl_lb = __dsub_rd(__dsub_rd(min_m2_eloc, ev_infl), __dmul_ru(mu_ub, mu_ub));
    const double vl_lb = fmax(sigma_floor, raw_vl_lb);
    const double big2_ub = __dmul_ru(big_ub, big_ub);
    const bool skip_bounds_ok = isfinite(em_infl) && isfinite(ev_infl) &&
                                isfinite(big_ub) && isfinite(mu_ub) &&
                                isfinite(raw_vl_lb) && isfinite(vl_lb) && isfinite(big2_ub);

    int chunk_need_mask = 0;
    int bad_k_mask = 0;
    if (observed) {
        if (!skip_bounds_ok) {
            bad_k_mask = active_k_mask;
        } else {
            for (int k = 0; k < 4; ++k) {
                if (active_k_mask & (1 << k)) {
                    const double z2_lb = __dmul_rd(z_thresholds[k], z_thresholds[k]);
                    const double rhs_lb = __dmul_rd(z2_lb, vl_lb);
                    if (!(isfinite(z2_lb) && isfinite(rhs_lb))) {
                        bad_k_mask |= (1 << k);
                    } else if (big2_ub >= rhs_lb) {
                        chunk_need_mask |= (1 << k);
                    }
                }
            }
        }
    }

    int lp[4] = {T, T, T, T};
    int lc[4] = {0, 0, 0, 0};

    if (stats != nullptr && lane == 0) {
        atomicAdd(&stats[4], static_cast<unsigned long long>(2 * T_span));
    }

    // Pass 3: Replay only suspect chunks with exact outward-rounded zbound_directed_fp64.
    if (chunk_need_mask != 0) {
        const double cw_p3 = __dadd_ru(c, w);
        mu = mu_entry;
        m2 = m2_entry;
        double em = em_entry;
        double ev = ev_entry;
        int live_k = chunk_need_mask;

        int t = t_lo;
        for (; t < t_hi && live_k != 0; ++t) {
            const double xt = x[t];
            const double xx = __dmul_rn(xt, xt);
            zscore_step_error_ru64(xt, xx, mu, m2, cw_p3, w, au, em, ev);
            mu = fma(c, xt, __dmul_rn(a_c, mu));
            m2 = fma(c, xx, __dmul_rn(a_c, m2));
            if (t < monitor_from) {
                continue;
            }
            for (int k = 0; k < 4; ++k) {
                if (!(live_k & (1 << k))) {
                    continue;
                }
                bool possible = false;
                bool certain = false;
                zbound_directed_fp64(xt, mu, m2, em, ev, z_thresholds[k], sigma_floor, possible, certain);
                if (possible) {
                    lp[k] = t;
                    lc[k] = certain ? 1 : 0;
                    live_k ^= (1 << k);
                }
            }
        }
        if (stats != nullptr) {
            atomicAdd(&stats[4], static_cast<unsigned long long>(t - t_lo));
        }
    }

    // Reduce earliest possible crossing across 32 lanes for each active threshold.
    for (int k = 0; k < 4; ++k) {
        if (!(active_k_mask & (1 << k))) {
            continue;
        }
        int res_ans = -1;
        if (!__any_sync(0xffffffffu, (bad_k_mask & (1 << k)) != 0)) {
            const unsigned mask = __ballot_sync(0xffffffffu, lp[k] < T);
            if (mask == 0) {
                res_ans = 3 * T;
            } else {
                const int first_lane = __ffs(mask) - 1;
                const int first_t = __shfl_sync(0xffffffffu, lp[k], first_lane);
                const int is_res = __shfl_sync(0xffffffffu, lc[k], first_lane);
                if (is_res != 0) {
                    res_ans = 3 * first_t + 1;
                }
            }
        }

        if (lane == 0) {
            if (res_ans >= 0) {
                emit_rle_segment(k, lo, hi, res_ans, seg_buf, seg_count, seg_cap);
                if (stats != nullptr) atomicAdd(&stats[1], 1ULL);
            } else {
                const int pos = atomicAdd(unres_count, 1);
                if (pos < unres_cap) {
                    unres_nodes[pos] = ZNode{lo, hi, k};
                }
                if (stats != nullptr) atomicAdd(&stats[2], 1ULL);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Levels 2..d: Recursive M-Way Pure-FP64 Subdivision Kernel (with Seam Jump J_i)
// ----------------------------------------------------------------------------

extern "C" __global__ void zscore_subdivide_fp64(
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
    unsigned long long* __restrict__ cert_counter
) {
    const int n_in = *in_count_ptr;
    const int total = n_in * fanout;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ double s_mu0;
    __shared__ double s_m20;
    __shared__ int s_sf;
    if (threadIdx.x == 0) {
        double m0 = 0.0, v0 = 0.0;
        int sf0 = 0;
        zscore_init_moments(x, sample_seed, monitor_from, m0, v0, sf0);
        s_mu0 = m0;
        s_m20 = v0;
        s_sf = sf0;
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
        if (lo >= hi) {
            continue;
        }

        const double g_lo = gains[lo];
        const double g_hi = gains[hi - 1];
        const double z_val = z_thresholds[par.k];

        bool an_finite = true;
        const bool an_never = zscore_analytic_never_crosses(g_lo, z_val, sigma_floor, T, max_x, &an_finite);
        if (!an_finite) {
            if (lane == 0) {
                const int pos = atomicAdd(out_count, 1);
                if (pos < out_cap) out_nodes[pos] = ZNode{lo, hi, par.k};
            }
            continue;
        }
        if (an_never) {
            if (lane == 0) {
                emit_rle_segment(par.k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap);
                if (cert_counter != nullptr) atomicAdd(cert_counter, 1ULL);
            }
            continue;
        }

        const double c = 0.5 * (g_lo + g_hi);
        const double a_c = 1.0 - c;
        const double w = fmax(__dsub_ru(c, g_lo), __dsub_ru(g_hi, c));
        const double au = __dmul_ru(1.0 + 8.0 * FP64_EPS, __dsub_ru(1.0, g_lo));
        if (!(isfinite(c) && isfinite(w) && isfinite(au) && isfinite(s_mu0) && isfinite(s_m20))) {
            if (lane == 0) {
                const int pos = atomicAdd(out_count, 1);
                if (pos < out_cap) out_nodes[pos] = ZNode{lo, hi, par.k};
            }
            continue;
        }

        // Pass 1: Local center moments + warp affine scan.
        double mu_loc = (lane == 0) ? s_mu0 : 0.0;
        double m2_loc = (lane == 0) ? s_m20 : 0.0;
        for (int t = t_lo; t < t_hi; ++t) {
            const double xt = x[t];
            const double xx = __dmul_rn(xt, xt);
            mu_loc = fma(c, xt, __dmul_rn(a_c, mu_loc));
            m2_loc = fma(c, xx, __dmul_rn(a_c, m2_loc));
        }
        double a_scan = fast_pow_rn64(a_c, len);
        double s_mu = mu_loc;
        double s_m2 = m2_loc;
        warp_affine_scan2_rn64(a_scan, s_mu, s_m2, lane);
        const double prev_mu = __shfl_up_sync(0xffffffffu, s_mu, 1);
        const double prev_m2 = __shfl_up_sync(0xffffffffu, s_m2, 1);
        const double mu_entry = (lane == 0) ? s_mu0 : prev_mu;
        const double m2_entry = (lane == 0) ? s_m20 : prev_m2;

        // Pass 2: Local error radii + seam jump J_i + chunk skip.
        double mu = mu_entry;
        double m2 = m2_entry;
        double em_loc = 0.0;
        double ev_loc = 0.0;
        double max_d_eloc = 0.0;
        double min_m2_eloc = 0x1.fffffffffffffp+1023;
        double max_absmu_eloc = 0.0;
        bool observed = false;

        const double cw_p2 = __dadd_ru(c, w);
        for (int t = t_lo; t < t_hi; ++t) {
            const double xt = x[t];
            const double xx = __dmul_rn(xt, xt);
            zscore_step_error_ru64(xt, xx, mu, m2, cw_p2, w, au, em_loc, ev_loc);
            mu = fma(c, xt, __dmul_rn(a_c, mu));
            m2 = fma(c, xx, __dmul_rn(a_c, m2));
            if (t >= monitor_from) {
                const double dx_ub = abs_diff_ru64(xt, mu);
                max_d_eloc = fmax(max_d_eloc, __dadd_ru(dx_ub, em_loc));
                min_m2_eloc = fmin(min_m2_eloc, __dsub_rd(m2, ev_loc));
                max_absmu_eloc = fmax(max_absmu_eloc, __dadd_ru(fabs(mu), em_loc));
                observed = true;
            }
        }

        const double next_mu = __shfl_down_sync(0xffffffffu, mu_entry, 1);
        const double next_m2 = __shfl_down_sync(0xffffffffu, m2_entry, 1);
        if (lane < 31 && t_hi < T) {
            em_loc = __dadd_ru(em_loc, abs_diff_ru64(mu, next_mu));
            ev_loc = __dadd_ru(ev_loc, abs_diff_ru64(m2, next_m2));
        }

        const double au_pow = fast_pow_ru64(au, len);
        const double infl = fmax(1.0, au_pow);
        double au_scan = au_pow;
        double s_em = em_loc;
        double s_ev = ev_loc;
        warp_affine_scan2_ru64(au_scan, s_em, s_ev, lane);
        const double prev_em = __shfl_up_sync(0xffffffffu, s_em, 1);
        const double prev_ev = __shfl_up_sync(0xffffffffu, s_ev, 1);
        const double em_entry = (lane == 0) ? 0.0 : prev_em;
        const double ev_entry = (lane == 0) ? 0.0 : prev_ev;

        const bool pass2_lane_ok = isfinite(mu_entry) && isfinite(m2_entry) &&
                                   isfinite(mu) && isfinite(m2) &&
                                   isfinite(em_loc) && isfinite(ev_loc) &&
                                   isfinite(au_pow) && isfinite(em_entry) && isfinite(ev_entry) &&
                                   (!observed || (isfinite(max_d_eloc) && isfinite(min_m2_eloc) && isfinite(max_absmu_eloc)));
        if (__any_sync(0xffffffffu, !pass2_lane_ok)) {
            if (lane == 0) {
                const int pos = atomicAdd(out_count, 1);
                if (pos < out_cap) out_nodes[pos] = ZNode{lo, hi, par.k};
            }
            continue;
        }

        const double em_infl = __dmul_ru(infl, em_entry);
        const double ev_infl = __dmul_ru(infl, ev_entry);
        const double big_ub = __dadd_ru(max_d_eloc, em_infl);
        const double mu_ub = __dadd_ru(max_absmu_eloc, em_infl);
        const double raw_vl_lb = __dsub_rd(__dsub_rd(min_m2_eloc, ev_infl), __dmul_ru(mu_ub, mu_ub));
        const double vl_lb = fmax(sigma_floor, raw_vl_lb);
        const double big2_ub = __dmul_ru(big_ub, big_ub);
        const double z2_lb = __dmul_rd(z_val, z_val);
        const double rhs_lb = __dmul_rd(z2_lb, vl_lb);
        const bool skip_ok = isfinite(em_infl) && isfinite(ev_infl) &&
                             isfinite(big_ub) && isfinite(mu_ub) &&
                             isfinite(raw_vl_lb) && isfinite(vl_lb) && isfinite(big2_ub) &&
                             isfinite(z2_lb) && isfinite(rhs_lb);
        const bool lane_bad = observed && !skip_ok;
        const bool need_p3 = observed && skip_ok && (big2_ub >= rhs_lb);

        int lp = T;
        int lc = 0;
        int p3_steps = 0;
        if (need_p3) {
            const double cw_p3 = __dadd_ru(c, w);
            mu = mu_entry;
            m2 = m2_entry;
            double em = em_entry;
            double ev = ev_entry;
            for (int t = t_lo; t < t_hi; ++t) {
                ++p3_steps;
                const double xt = x[t];
                const double xx = __dmul_rn(xt, xt);
                zscore_step_error_ru64(xt, xx, mu, m2, cw_p3, w, au, em, ev);
                mu = fma(c, xt, __dmul_rn(a_c, mu));
                m2 = fma(c, xx, __dmul_rn(a_c, m2));
                if (t < monitor_from) {
                    continue;
                }
                bool possible = false;
                bool certain = false;
                zbound_directed_fp64(xt, mu, m2, em, ev, z_val, sigma_floor, possible, certain);
                if (possible) {
                    lp = t;
                    lc = certain ? 1 : 0;
                    break;
                }
            }
        }

        if (cert_counter != nullptr) {
            unsigned int lane_fr = static_cast<unsigned int>(2 * len + p3_steps);
            for (int off = 16; off > 0; off >>= 1) {
                lane_fr += __shfl_down_sync(0xffffffffu, lane_fr, off);
            }
            if (lane == 0) {
                atomicAdd(&cert_counter[1], static_cast<unsigned long long>(lane_fr));
            }
        }

        int res_ans = -1;
        if (!__any_sync(0xffffffffu, lane_bad)) {
            const unsigned mask = __ballot_sync(0xffffffffu, lp < T);
            if (mask == 0) {
                res_ans = 3 * T;
            } else {
                const int first_lane = __ffs(mask) - 1;
                const int first_t = __shfl_sync(0xffffffffu, lp, first_lane);
                const int is_res = __shfl_sync(0xffffffffu, lc, first_lane);
                if (is_res != 0) {
                    res_ans = 3 * first_t + 1;
                }
            }
        }

        if (lane == 0) {
            if (res_ans >= 0) {
                emit_rle_segment(par.k, lo, hi, res_ans, seg_buf, seg_count, seg_cap);
                if (cert_counter != nullptr) atomicAdd(cert_counter, 1ULL);
            } else {
                const int pos = atomicAdd(out_count, 1);
                if (pos < out_cap) {
                    out_nodes[pos] = ZNode{lo, hi, par.k};
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Leaf Evaluation — Exact Sequential FMA FP64
// Evaluates every surviving grid index i in [node.lo, node.hi) once.
// ----------------------------------------------------------------------------

extern "C" __global__ void zscore_eval_leaves_seq_fma64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    const double* __restrict__ z_thresholds,
    double sigma_floor,
    int sample_seed,
    int monitor_from,
    const ZNode* __restrict__ leaves,
    const int* __restrict__ leaf_count_ptr,
    int leaf_width,
    int* __restrict__ leaf_answers,
    unsigned long long* __restrict__ stats
) {
    const int n_leaves = *leaf_count_ptr;
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_leaves * leaf_width) {
        return;
    }

    const ZNode node = leaves[q / leaf_width];
    const int grid_idx = node.lo + (q % leaf_width);
    if (grid_idx >= node.hi) {
        return;
    }

    double mu0 = 0.0;
    double m20 = 0.0;
    int start_frame = 0;
    zscore_init_moments(x, sample_seed, monitor_from, mu0, m20, start_frame);

    const int ans = zscore_first_passage_seq_fma64(
        x, T, gains[grid_idx], z_thresholds[node.k], sigma_floor, mu0, m20, start_frame, monitor_from
    );
    leaf_answers[q] = ans;
    if (stats != nullptr) {
        const int end_t = (ans == 3 * T) ? (T - 1) : (ans / 3);
        const unsigned long long visited = static_cast<unsigned long long>(max(0, end_t - start_frame + 1));
        atomicAdd(&stats[4], visited);
        atomicAdd(&stats[5], 1ULL);
    }
}

extern "C" __global__ void zscore_emit_leaf_segments(
    const ZNode* __restrict__ leaves,
    const int* __restrict__ leaf_count_ptr,
    int leaf_width,
    const int* __restrict__ leaf_answers,
    RleSegment* __restrict__ seg_buf,
    int* __restrict__ seg_count,
    int seg_cap
) {
    const int leaf_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_leaves = *leaf_count_ptr;
    if (leaf_idx >= n_leaves) {
        return;
    }

    const ZNode node = leaves[leaf_idx];
    const int len = node.hi - node.lo;
    if (len <= 0) {
        return;
    }

    const int base = leaf_idx * leaf_width;
    int run_lo = node.lo;
    int run_val = leaf_answers[base];
    for (int offset = 1; offset < len; ++offset) {
        const int v = leaf_answers[base + offset];
        if (v != run_val) {
            emit_rle_segment(node.k, run_lo, node.lo + offset, run_val, seg_buf, seg_count, seg_cap);
            run_lo = node.lo + offset;
            run_val = v;
        }
    }
    emit_rle_segment(node.k, run_lo, node.hi, run_val, seg_buf, seg_count, seg_cap);
}

