// ============================================================================
// zscore_batched.cu — Multi-Stream Batched Binary64 EWMA-Z Kernels (Table 7a)
//
// Evaluates B independent streams in unified GPU queues under the IEEE-754
// binary64 FMA contract (§2.5, §3.3, §4.1–§4.2, §5.6 Table 7a) and emits directly
// to B * 4 maximal-RLE groups:
//   - Unpruned, ZA, and ZE (256-frame Zone Map) per-parameter baselines;
//   - ZG-Ser and ZG-TP32 midpoint + radial-envelope interval trees;
//   - BoxIA-Ser, BoxIA-TP32, CornerIA-Ser, and Selected-Ser enclosures.
// ============================================================================

#include "common.cuh"
#include "selected_corner.cuh"

struct ZNodeB {
    int b;
    int lo;
    int hi;
    int k;
};

extern "C" __global__ void zscore_batched_init_moments_fp64(
    const double* __restrict__ x_mat, int B, int T,
    int sample_seed, int monitor_from,
    double* __restrict__ mu0_arr, double* __restrict__ m20_arr
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const double* xb = x_mat + (long long)b * T;
    if (sample_seed != 0) {
        double sum_x = 0.0, sum_xx = 0.0;
        for (int i = 0; i < monitor_from; ++i) {
            sum_x += xb[i];
            sum_xx = fma(xb[i], xb[i], sum_xx);
        }
        mu0_arr[b] = sum_x / (double)monitor_from;
        m20_arr[b] = sum_xx / (double)monitor_from;
    } else {
        mu0_arr[b] = xb[0];
        m20_arr[b] = __dmul_rn(xb[0], xb[0]);
    }
}

__device__ __forceinline__ int zscore_first_passage_seq_fma64(
    const double* __restrict__ x, int T, double g, double z_thresh,
    double sigma_floor, double mu0, double m20, int start_frame, int monitor_from
) {
    const double a = 1.0 - g;
    const double z2 = __dmul_rn(z_thresh, z_thresh);
    double mu = mu0, m2 = m20;
    for (int t = start_frame; t < T; ++t) {
        const double xt = x[t];
        const double xx = __dmul_rn(xt, xt);
        mu = fma(g, xt, __dmul_rn(a, mu));
        m2 = fma(g, xx, __dmul_rn(a, m2));
        if (t < monitor_from) continue;
        const double var = fmax(sigma_floor, m2 - __dmul_rn(mu, mu));
        const double diff = xt - mu;
        if (__dmul_rn(diff, diff) > __dmul_rn(z2, var)) return 3 * t + 1;
    }
    return 3 * T;
}

__device__ __forceinline__ bool zscore_analytic_never_crosses(
    double g_lo, double z_thresh, double sigma_floor, int T, double max_x, bool* finite = nullptr
) {
    if (!(g_lo > 0.0 && g_lo < 1.0 && sigma_floor > 0.0 && z_thresh > 0.0 && max_x >= 0.0 &&
          T >= 1 && T <= 32768 && isfinite(g_lo) && isfinite(z_thresh) &&
          isfinite(sigma_floor) && isfinite(max_x))) {
        if (finite) *finite = false;
        return false;
    }
    const double one_m_g_ub = __dsub_ru(1.0, g_lo);
    const double q_ub = __ddiv_ru(one_m_g_ub, g_lo);
    const double z2_lb = __dmul_rd(z_thresh, z_thresh);
    const double z2_ub = __dmul_ru(z_thresh, z_thresh);
    if (!(isfinite(one_m_g_ub) && isfinite(q_ub) && isfinite(z2_lb) && isfinite(z2_ub))) {
        if (finite) *finite = false;
        return false;
    }
    if (z2_lb <= q_ub) {
        if (finite) *finite = true;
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
    if (finite) *finite = ok;
    return ok && (lhs_lb > rhs_ub);
}

__device__ __forceinline__ double abs_diff_ru64(double a, double b) {
    const bool ge = (a >= b);
    return __dsub_ru(ge ? a : b, ge ? b : a);
}

__device__ __forceinline__ void zscore_step_error_ru64(
    double x, double xx, double mu, double m2, double cw, double w, double au,
    double& em, double& ev
) {
    const double dx_ub = abs_diff_ru64(x, mu);
    const double dxx_ub = abs_diff_ru64(xx, m2);
    const double pm = __fma_ru(16.0 * FP64_EPS, __dadd_ru(fabs(mu), __dmul_ru(cw, fabs(x))), 0x1p-1071);
    const double pv = __fma_ru(16.0 * FP64_EPS, __dadd_ru(fabs(m2), __dmul_ru(cw, fabs(xx))), 0x1p-1071);
    em = __dadd_ru(__fma_ru(au, em, __dmul_ru(w, dx_ub)), pm);
    ev = __dadd_ru(__fma_ru(au, ev, __dmul_ru(w, dxx_ub)), pv);
}

__device__ __forceinline__ void zbound_directed_fp64(
    double x, double mu, double m2, double em, double ev, double z_thresh, double sigma_floor,
    bool& possible_out, bool& certain_out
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
    if (!ok) { possible_out = true; certain_out = false; return; }
    possible_out = (d2_ub >= rhs_lb);
    certain_out = (d2_lb > rhs_ub);
}

__device__ __forceinline__ double fast_pow_rd64(double base, int exp) {
    double res = 1.0, cur = base;
    int e = exp;
    while (e > 0) {
        if (e & 1) res = __dmul_rd(res, cur);
        cur = __dmul_rd(cur, cur);
        e >>= 1;
    }
    return res;
}

__device__ __forceinline__ void warp_affine_scan2_rd64(double& a, double& s1, double& s2, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const double pa = __shfl_up_sync(0xffffffffu, a, off);
        const double p1 = __shfl_up_sync(0xffffffffu, s1, off);
        const double p2 = __shfl_up_sync(0xffffffffu, s2, off);
        if (lane >= off) {
            s1 = __fma_rd(a, p1, s1);
            s2 = __fma_rd(a, p2, s2);
            a = __dmul_rd(a, pa);
        }
    }
}

__device__ __forceinline__ void zscore_box_predicate_fp64(
    double xt, double mu_lo, double mu_hi, double m2_lo, double m2_hi,
    double z_thresh, double sigma_floor, bool& possible, bool& certain
) {
    const double dl = __dsub_rd(xt, mu_hi);
    const double dh = __dsub_ru(xt, mu_lo);
    const double abs_d_lb = fmax(0.0, fmax(dl, -dh));
    const double abs_d_ub = fmax(-dl, dh);
    const double d2_lb = __dmul_rd(abs_d_lb, abs_d_lb);
    const double d2_ub = __dmul_ru(abs_d_ub, abs_d_ub);
    const double abs_mu_lb = fmax(0.0, fmax(mu_lo, -mu_hi));
    const double abs_mu_ub = fmax(-mu_lo, mu_hi);
    const double mu2_lb = __dmul_rd(abs_mu_lb, abs_mu_lb);
    const double mu2_ub = __dmul_ru(abs_mu_ub, abs_mu_ub);
    const double raw_v_lb = __dsub_rd(m2_lo, mu2_ub);
    const double raw_v_ub = __dsub_ru(m2_hi, mu2_lb);
    const double v_lb = fmax(sigma_floor, raw_v_lb);
    const double v_ub = fmax(sigma_floor, raw_v_ub);
    const double z2_lb = __dmul_rd(z_thresh, z_thresh);
    const double z2_ub = __dmul_ru(z_thresh, z_thresh);
    const double rhs_lb = __dmul_rd(z2_lb, v_lb);
    const double rhs_ub = __dmul_ru(z2_ub, v_ub);
    const bool ok = isfinite(xt) && isfinite(mu_lo) && isfinite(mu_hi) &&
                    isfinite(m2_lo) && isfinite(m2_hi) && isfinite(dl) && isfinite(dh) &&
                    isfinite(d2_lb) && isfinite(d2_ub) && isfinite(mu2_lb) && isfinite(mu2_ub) &&
                    isfinite(raw_v_lb) && isfinite(raw_v_ub) && isfinite(sigma_floor) &&
                    isfinite(v_lb) && isfinite(v_ub) && isfinite(z_thresh) &&
                    isfinite(z2_lb) && isfinite(z2_ub) && isfinite(rhs_lb) && isfinite(rhs_ub);
    if (!ok) { possible = true; certain = false; return; }
    possible = (d2_ub >= rhs_lb);
    certain = (d2_lb > rhs_ub);
}

// ----------------------------------------------------------------------------
// 0. Batched ZA baseline & ZE256 block-summary baseline
// ----------------------------------------------------------------------------
extern "C" __global__ void zscore_batched_ZA_fp64(
    const double* __restrict__ x_mat, int B, int T,
    const double* __restrict__ gains, int G,
    const double* __restrict__ z_thresholds,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    int* __restrict__ out_dense
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)B * G;
    if (tid >= total) return;
    const int b = (int)(tid / G);
    const int gid = (int)(tid % G);

    const double g = gains[gid];
    const double max_xb = max_x_arr[b];
    const double sf = sf_arr[b];
    int ans[4] = {3 * T, 3 * T, 3 * T, 3 * T};
    int live = 0;
    double z2[4];
    for (int k = 0; k < 4; ++k) {
        z2[k] = __dmul_rn(z_thresholds[k], z_thresholds[k]);
        if (!zscore_analytic_never_crosses(g, z_thresholds[k], sf, T, max_xb)) {
            live |= (1 << k);
        }
    }
    if (live != 0) {
        const double* xb = x_mat + (long long)b * T;
        const double a = 1.0 - g;
        double mu = mu0_arr[b], m2 = m20_arr[b];
        for (int t = start_frame; t < T && live != 0; ++t) {
            const double xt = xb[t], xx = __dmul_rn(xt, xt);
            mu = fma(g, xt, __dmul_rn(a, mu));
            m2 = fma(g, xx, __dmul_rn(a, m2));
            if (t < monitor_from) continue;
            const double var = fmax(sf, m2 - __dmul_rn(mu, mu));
            const double diff = xt - mu;
            const double d2 = __dmul_rn(diff, diff);
            for (int k = 0; k < 4; ++k) {
                if ((live & (1 << k)) && d2 > __dmul_rn(z2[k], var)) {
                    ans[k] = 3 * t + 1;
                    live ^= (1 << k);
                }
            }
        }
    }
    const long long base = tid * 4;
    out_dense[base + 0] = ans[0];
    out_dense[base + 1] = ans[1];
    out_dense[base + 2] = ans[2];
    out_dense[base + 3] = ans[3];
}

// Completely unpruned brute-force sequential FMA oracle (never calls zscore_analytic_never_crosses).
// Used solely to independently verify Eq. (12) analytic pruning has zero false negatives.
extern "C" __global__ void zscore_batched_unpruned_oracle_fp64(
    const double* __restrict__ x_mat, int B, int T,
    const double* __restrict__ gains, int G,
    const double* __restrict__ z_thresholds,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    int* __restrict__ out_dense
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)B * G;
    if (tid >= total) return;
    const int b = (int)(tid / G);
    const int gid = (int)(tid % G);

    const double g = gains[gid];
    const double a = 1.0 - g;
    const double sf = sf_arr[b];
    const double* xb = x_mat + (long long)b * T;
    double z2[4];
    for (int k = 0; k < 4; ++k) {
        z2[k] = __dmul_rn(z_thresholds[k], z_thresholds[k]);
    }
    int ans[4] = {3 * T, 3 * T, 3 * T, 3 * T};
    int live = 0xF;
    double mu = mu0_arr[b], m2 = m20_arr[b];
    for (int t = start_frame; t < T && live != 0; ++t) {
        const double xt = xb[t], xx = __dmul_rn(xt, xt);
        mu = fma(g, xt, __dmul_rn(a, mu));
        m2 = fma(g, xx, __dmul_rn(a, m2));
        if (t < monitor_from) continue;
        const double var = fmax(sf, m2 - __dmul_rn(mu, mu));
        const double diff = xt - mu;
        const double d2 = __dmul_rn(diff, diff);
        for (int k = 0; k < 4; ++k) {
            if ((live & (1 << k)) && d2 > __dmul_rn(z2[k], var)) {
                ans[k] = 3 * t + 1;
                live ^= (1 << k);
            }
        }
    }
    const long long base = tid * 4;
    out_dense[base + 0] = ans[0];
    out_dense[base + 1] = ans[1];
    out_dense[base + 2] = ans[2];
    out_dense[base + 3] = ans[3];
}

// Exact count of (b, gid, k) queries pruned by Eq. (12) analytic never-crosses check.
extern "C" __global__ void zscore_batched_count_eq12_pruned_fp64(
    int B, int T,
    const double* __restrict__ gains, int G,
    const double* __restrict__ z_thresholds,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ sf_arr,
    unsigned long long* __restrict__ pruned_per_k
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)B * G;
    if (tid >= total) return;
    const int b = (int)(tid / G);
    const int gid = (int)(tid % G);
    const double g = gains[gid];
    const double max_xb = max_x_arr[b];
    const double sf = sf_arr[b];
    for (int k = 0; k < 4; ++k) {
        if (zscore_analytic_never_crosses(g, z_thresholds[k], sf, T, max_xb)) {
            atomicAdd(&pruned_per_k[k], 1ULL);
        }
    }
}

extern "C" __global__ void zscore_batched_build_blocks_fp64(
    const double* __restrict__ x_mat, int B, int T, int block_len, int num_blocks,
    double* __restrict__ xmin_out, double* __restrict__ xmax_out,
    double* __restrict__ x2min_out, double* __restrict__ x2max_out
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * num_blocks) return;
    const int b = idx / num_blocks;
    const int blk = idx % num_blocks;
    const int t0 = blk * block_len;
    const int t1 = min(T, t0 + block_len);
    const double* xb = x_mat + (long long)b * T;
    double lo = xb[t0], hi = xb[t0];
    double x2lo = __dmul_rn(lo, lo), x2hi = x2lo;
    for (int t = t0 + 1; t < t1; ++t) {
        const double v = xb[t];
        const double v2 = __dmul_rn(v, v);
        lo = fmin(lo, v); hi = fmax(hi, v);
        x2lo = fmin(x2lo, v2); x2hi = fmax(x2hi, v2);
    }
    xmin_out[idx] = lo; xmax_out[idx] = hi;
    x2min_out[idx] = x2lo; x2max_out[idx] = x2hi;
}

extern "C" __global__ void zscore_batched_ZE_fp64(
    const double* __restrict__ x_mat, int B, int T,
    const double* __restrict__ xmin_b, const double* __restrict__ xmax_b,
    const double* __restrict__ x2min_b, const double* __restrict__ x2max_b,
    int block_len, int num_blocks,
    const double* __restrict__ gains, int G,
    const double* __restrict__ z_thresholds,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    int* __restrict__ out_dense
) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)B * G) return;
    const int b = (int)(tid / G);
    const int gid = (int)(tid % G);
    const double g = gains[gid];
    const double a = 1.0 - g;
    const double max_xb = max_x_arr[b];
    const double sf = sf_arr[b];
    int ans[4] = {3 * T, 3 * T, 3 * T, 3 * T};
    int live = 0;
    double z2[4], z2_lb[4];
    for (int k = 0; k < 4; ++k) {
        z2[k] = __dmul_rn(z_thresholds[k], z_thresholds[k]);
        z2_lb[k] = __dmul_rd(z_thresholds[k], z_thresholds[k]);
        if (!zscore_analytic_never_crosses(g, z_thresholds[k], sf, T, max_xb)) live |= (1 << k);
    }
    if (live != 0) {
        const double* xb = x_mat + (long long)b * T;
        const int boff = b * num_blocks;
        const double a_lo = __dsub_rd(1.0, g), a_hi = __dsub_ru(1.0, g);
        const double one_p_r = __dadd_ru(1.0, max_xb);
        const double one_p_r2 = __dadd_ru(1.0, __dmul_ru(max_xb, max_xb));
        const double inv_g_ub = __ddiv_ru(1.0, g);
        double mu_lo = mu0_arr[b], mu_hi = mu0_arr[b];
        double m2_lo = m20_arr[b], m2_hi = m20_arr[b];
        bool exact_known = true;
        double mu_ex = mu0_arr[b], m2_ex = m20_arr[b];

        for (int blk = 0; blk < num_blocks && live != 0; ++blk) {
            const int t0 = blk * block_len;
            const int t1 = min(T, t0 + block_len);
            if (t1 <= start_frame) continue;
            const int eff_t0 = max(t0, start_frame);
            const int n = t1 - eff_t0;

            bool can_skip = false;
            double next_mulo = 0.0, next_muhi = 0.0, next_m2lo = 0.0, next_m2hi = 0.0;
            if (eff_t0 == t0 && t0 >= monitor_from) {
                const double xlo = xmin_b[boff + blk], xhi = xmax_b[boff + blk];
                const double s2lo = x2min_b[boff + blk], s2hi = x2max_b[boff + blk];
                const double H_n = fmin((double)n, inv_g_ub);
                const double pm = __dmul_ru(__dmul_ru(8.0 * FP64_EPS, H_n), one_p_r);
                const double pv = __dmul_ru(__dmul_ru(8.0 * FP64_EPS, H_n), one_p_r2);
                const double w_mulo = fmax(0.0, __dsub_rd(fmin(mu_lo, xlo), pm));
                const double w_muhi = __dadd_ru(fmax(mu_hi, xhi), pm);
                const double w_m2lo = fmax(0.0, __dsub_rd(fmin(m2_lo, s2lo), pv));
                const double dl = __dsub_rd(xlo, w_muhi);
                const double dh = __dsub_ru(xhi, w_mulo);
                const double d_ub = fmax(-dl, dh);
                const double d2_ub = __dmul_ru(d_ub, d_ub);
                const double mu2_ub = __dmul_ru(w_muhi, w_muhi);
                const double raw_vl = __dsub_rd(w_m2lo, mu2_ub);
                const double vl = fmax(sf, raw_vl);

                bool safe_all = isfinite(d2_ub) && isfinite(raw_vl) && isfinite(vl);
                if (safe_all) {
                    for (int k = 0; k < 4; ++k) if (live & (1 << k)) {
                        const double rhs_lb = __dmul_rd(z2_lb[k], vl);
                        if (!isfinite(rhs_lb) || d2_ub >= rhs_lb) { safe_all = false; break; }
                    }
                }
                if (safe_all) {
                    const double ap_lo = fast_pow_rd64(a_lo, n);
                    const double ap_hi = fast_pow_ru64(a_hi, n);
                    const double c_lo = fmax(0.0, __dsub_rd(1.0, ap_hi));
                    const double c_hi = __dsub_ru(1.0, ap_lo);
                    next_mulo = fmax(0.0, __dsub_rd(__dadd_rd(__dmul_rd(ap_lo, mu_lo), __dmul_rd(c_lo, xlo)), pm));
                    next_muhi = __dadd_ru(__dadd_ru(__dmul_ru(ap_hi, mu_hi), __dmul_ru(c_hi, xhi)), pm);
                    next_m2lo = fmax(0.0, __dsub_rd(__dadd_rd(__dmul_rd(ap_lo, m2_lo), __dmul_rd(c_lo, s2lo)), pv));
                    next_m2hi = __dadd_ru(__dadd_ru(__dmul_ru(ap_hi, m2_hi), __dmul_ru(c_hi, s2hi)), pv);
                    if (isfinite(next_mulo) && isfinite(next_muhi) && isfinite(next_m2lo) && isfinite(next_m2hi)) {
                        can_skip = true;
                    }
                }
            }

            if (can_skip) {
                mu_lo = next_mulo; mu_hi = next_muhi;
                m2_lo = next_m2lo; m2_hi = next_m2hi;
                exact_known = false;
            } else {
                if (!exact_known) {
                    // Exact replay from start_frame up to eff_t0 is needed only on first unskipped block after a skip
                    mu_ex = mu0_arr[b]; m2_ex = m20_arr[b];
                    for (int t = start_frame; t < eff_t0; ++t) {
                        const double xt = xb[t], xx = __dmul_rn(xt, xt);
                        mu_ex = fma(g, xt, __dmul_rn(a, mu_ex));
                        m2_ex = fma(g, xx, __dmul_rn(a, m2_ex));
                    }
                    exact_known = true;
                }
                for (int t = eff_t0; t < t1 && live != 0; ++t) {
                    const double xt = xb[t], xx = __dmul_rn(xt, xt);
                    mu_ex = fma(g, xt, __dmul_rn(a, mu_ex));
                    m2_ex = fma(g, xx, __dmul_rn(a, m2_ex));
                    if (t < monitor_from) continue;
                    const double var = fmax(sf, m2_ex - __dmul_rn(mu_ex, mu_ex));
                    const double diff = xt - mu_ex;
                    const double d2 = __dmul_rn(diff, diff);
                    for (int k = 0; k < 4; ++k) {
                        if ((live & (1 << k)) && d2 > __dmul_rn(z2[k], var)) {
                            ans[k] = 3 * t + 1;
                            live ^= (1 << k);
                        }
                    }
                }
                mu_lo = mu_ex; mu_hi = mu_ex;
                m2_lo = m2_ex; m2_hi = m2_ex;
            }
        }
    }
    const long long base = tid * 4;
    out_dense[base + 0] = ans[0];
    out_dense[base + 1] = ans[1];
    out_dense[base + 2] = ans[2];
    out_dense[base + 3] = ans[3];
}

// ----------------------------------------------------------------------------
// 1. Batched ZG Level-1 Serial & TP32
// ----------------------------------------------------------------------------
extern "C" __global__ void zscore_batched_l1_zg_serial_fp64(
    const double* __restrict__ x_mat, int B, int T,
    const double* __restrict__ gains, int G,
    const double* __restrict__ z_thresholds, int bin_stride,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    ZNodeB* __restrict__ unres_nodes, int* __restrict__ unres_count, int unres_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    const int num_bins = (G + bin_stride - 1) / bin_stride;
    const int job = blockIdx.x * blockDim.x + threadIdx.x;
    if (job >= B * num_bins) return;
    const int b = job / num_bins;
    const int bin_id = job % num_bins;
    const int lo = bin_id * bin_stride;
    const int hi = min(G, lo + bin_stride);
    const double g_lo = gains[lo], g_hi = gains[hi - 1];
    const double max_xb = max_x_arr[b], sf = sf_arr[b];

    int active = 0;
    for (int k = 0; k < 4; ++k) {
        bool fin = true;
        const bool never = zscore_analytic_never_crosses(g_lo, z_thresholds[k], sf, T, max_xb, &fin);
        if (!fin) {
            const int pos = atomicAdd(unres_count, 1);
            if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k};
        } else if (never) {
            emit_rle_segment(b * 4 + k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap);
        } else {
            active |= (1 << k);
        }
    }
    if (active == 0) return;

    const double c = 0.5 * (g_lo + g_hi), a_c = 1.0 - c;
    const double w = fmax(__dsub_ru(c, g_lo), __dsub_ru(g_hi, c));
    const double au = __dmul_ru(1.0 + 8.0 * FP64_EPS, __dsub_ru(1.0, g_lo));
    const double cw = __dadd_ru(c, w);
    double mu = mu0_arr[b], m2 = m20_arr[b];
    if (!(isfinite(c) && isfinite(w) && isfinite(au) && isfinite(mu) && isfinite(m2))) {
        for (int k = 0; k < 4; ++k) if (active & (1 << k)) {
            const int pos = atomicAdd(unres_count, 1);
            if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k};
        }
        return;
    }

    const double* xb = x_mat + (long long)b * T;
    double em = 0.0, ev = 0.0;
    int res[4] = {3 * T, 3 * T, 3 * T, 3 * T};
    int live = active;
    for (int t = start_frame; t < T && live != 0; ++t) {
        const double xt = xb[t], xx = __dmul_rn(xt, xt);
        zscore_step_error_ru64(xt, xx, mu, m2, cw, w, au, em, ev);
        mu = fma(c, xt, __dmul_rn(a_c, mu));
        m2 = fma(c, xx, __dmul_rn(a_c, m2));
        if (!(isfinite(mu) && isfinite(m2) && isfinite(em) && isfinite(ev))) {
            for (int k = 0; k < 4; ++k) if (live & (1 << k)) res[k] = -1;
            break;
        }
        if (t < monitor_from) continue;
        for (int k = 0; k < 4; ++k) {
            if (!(live & (1 << k))) continue;
            bool poss = false, cert = false;
            zbound_directed_fp64(xt, mu, m2, em, ev, z_thresholds[k], sf, poss, cert);
            if (poss) { res[k] = cert ? (3 * t + 1) : -1; live ^= (1 << k); }
        }
    }
    for (int k = 0; k < 4; ++k) {
        if (!(active & (1 << k))) continue;
        if (res[k] >= 0) emit_rle_segment(b * 4 + k, lo, hi, res[k], seg_buf, seg_count, seg_cap);
        else { const int pos = atomicAdd(unres_count, 1); if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k}; }
    }
}

extern "C" __global__ void zscore_batched_l1_zg_tp32_fp64(
    const double* __restrict__ x_mat, int B, int T,
    const double* __restrict__ gains, int G,
    const double* __restrict__ z_thresholds, int bin_stride,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    ZNodeB* __restrict__ unres_nodes, int* __restrict__ unres_count, int unres_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    const int num_bins = (G + bin_stride - 1) / bin_stride;
    const int job = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (job >= B * num_bins) return;
    const int b = job / num_bins;
    const int bin_id = job % num_bins;
    const int lo = bin_id * bin_stride;
    const int hi = min(G, lo + bin_stride);
    const double g_lo = gains[lo], g_hi = gains[hi - 1];
    const double max_xb = max_x_arr[b], sf = sf_arr[b];

    int active = 0;
    for (int k = 0; k < 4; ++k) {
        bool fin = true;
        const bool never = zscore_analytic_never_crosses(g_lo, z_thresholds[k], sf, T, max_xb, &fin);
        if (!fin) {
            if (lane == 0) { const int pos = atomicAdd(unres_count, 1); if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k}; }
        } else if (never) {
            if (lane == 0) emit_rle_segment(b * 4 + k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap);
        } else {
            active |= (1 << k);
        }
    }
    if (active == 0) return;

    const double c = 0.5 * (g_lo + g_hi), a_c = 1.0 - c;
    const double w = fmax(__dsub_ru(c, g_lo), __dsub_ru(g_hi, c));
    const double au = __dmul_ru(1.0 + 8.0 * FP64_EPS, __dsub_ru(1.0, g_lo));
    const double mu0 = mu0_arr[b], m20 = m20_arr[b];
    if (!(isfinite(c) && isfinite(w) && isfinite(au) && isfinite(mu0) && isfinite(m20))) {
        if (lane == 0) for (int k = 0; k < 4; ++k) if (active & (1 << k)) {
            const int pos = atomicAdd(unres_count, 1);
            if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k};
        }
        return;
    }

    const double* xb = x_mat + (long long)b * T;
    const int T_span = T - start_frame;
    const int chunk = max(1, (T_span + 31) >> 5);
    const int t_lo = start_frame + lane * chunk;
    const int t_hi = min(T, t_lo + chunk);
    const int len = max(0, t_hi - t_lo);

    double mu_loc = (lane == 0) ? mu0 : 0.0, m2_loc = (lane == 0) ? m20 : 0.0;
    for (int t = t_lo; t < t_hi; ++t) {
        const double xt = xb[t], xx = __dmul_rn(xt, xt);
        mu_loc = fma(c, xt, __dmul_rn(a_c, mu_loc));
        m2_loc = fma(c, xx, __dmul_rn(a_c, m2_loc));
    }
    double a_scan = fast_pow_rn64(a_c, len), s_mu = mu_loc, s_m2 = m2_loc;
    warp_affine_scan2_rn64(a_scan, s_mu, s_m2, lane);
    const double prev_mu = __shfl_up_sync(0xffffffffu, s_mu, 1);
    const double prev_m2 = __shfl_up_sync(0xffffffffu, s_m2, 1);
    const double mu_entry = (lane == 0) ? mu0 : prev_mu;
    const double m2_entry = (lane == 0) ? m20 : prev_m2;

    double mu = mu_entry, m2 = m2_entry, em_loc = 0.0, ev_loc = 0.0;
    double max_d_eloc = 0.0, min_m2_eloc = 0x1.fffffffffffffp+1023, max_absmu_eloc = 0.0;
    bool observed = false;
    const double cw = __dadd_ru(c, w);
    for (int t = t_lo; t < t_hi; ++t) {
        const double xt = xb[t], xx = __dmul_rn(xt, xt);
        zscore_step_error_ru64(xt, xx, mu, m2, cw, w, au, em_loc, ev_loc);
        mu = fma(c, xt, __dmul_rn(a_c, mu));
        m2 = fma(c, xx, __dmul_rn(a_c, m2));
        if (t >= monitor_from) {
            max_d_eloc = fmax(max_d_eloc, __dadd_ru(abs_diff_ru64(xt, mu), em_loc));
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
    double au_scan = au_pow, s_em = em_loc, s_ev = ev_loc;
    warp_affine_scan2_ru64(au_scan, s_em, s_ev, lane);
    const double prev_em = __shfl_up_sync(0xffffffffu, s_em, 1);
    const double prev_ev = __shfl_up_sync(0xffffffffu, s_ev, 1);
    const double em_entry = (lane == 0) ? 0.0 : prev_em;
    const double ev_entry = (lane == 0) ? 0.0 : prev_ev;

    const bool p2_ok = isfinite(mu_entry) && isfinite(m2_entry) && isfinite(mu) && isfinite(m2) &&
                       isfinite(em_loc) && isfinite(ev_loc) && isfinite(au_pow) &&
                       isfinite(em_entry) && isfinite(ev_entry) &&
                       (!observed || (isfinite(max_d_eloc) && isfinite(min_m2_eloc) && isfinite(max_absmu_eloc)));
    if (__any_sync(0xffffffffu, !p2_ok)) {
        if (lane == 0) for (int k = 0; k < 4; ++k) if (active & (1 << k)) {
            const int pos = atomicAdd(unres_count, 1);
            if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k};
        }
        return;
    }

    const double em_infl = __dmul_ru(infl, em_entry);
    const double ev_infl = __dmul_ru(infl, ev_entry);
    const double big_ub = __dadd_ru(max_d_eloc, em_infl);
    const double mu_ub = __dadd_ru(max_absmu_eloc, em_infl);
    const double raw_vl = __dsub_rd(__dsub_rd(min_m2_eloc, ev_infl), __dmul_ru(mu_ub, mu_ub));
    const double vl_lb = fmax(sf, raw_vl);
    const double big2_ub = __dmul_ru(big_ub, big_ub);
    const bool skip_ok = isfinite(em_infl) && isfinite(ev_infl) && isfinite(big_ub) &&
                         isfinite(mu_ub) && isfinite(raw_vl) && isfinite(vl_lb) && isfinite(big2_ub);

    int need = 0, bad = 0;
    if (observed) {
        if (!skip_ok) bad = active;
        else for (int k = 0; k < 4; ++k) if (active & (1 << k)) {
            const double z2_lb = __dmul_rd(z_thresholds[k], z_thresholds[k]);
            const double rhs_lb = __dmul_rd(z2_lb, vl_lb);
            if (!(isfinite(z2_lb) && isfinite(rhs_lb))) bad |= (1 << k);
            else if (big2_ub >= rhs_lb) need |= (1 << k);
        }
    }
    int lp[4] = {T, T, T, T}, lc[4] = {0, 0, 0, 0};
    if (need != 0) {
        mu = mu_entry; m2 = m2_entry;
        double em = em_entry, ev = ev_entry;
        int live = need;
        for (int t = t_lo; t < t_hi && live != 0; ++t) {
            const double xt = xb[t], xx = __dmul_rn(xt, xt);
            zscore_step_error_ru64(xt, xx, mu, m2, cw, w, au, em, ev);
            mu = fma(c, xt, __dmul_rn(a_c, mu));
            m2 = fma(c, xx, __dmul_rn(a_c, m2));
            if (t < monitor_from) continue;
            for (int k = 0; k < 4; ++k) if (live & (1 << k)) {
                bool poss = false, cert = false;
                zbound_directed_fp64(xt, mu, m2, em, ev, z_thresholds[k], sf, poss, cert);
                if (poss) { lp[k] = t; lc[k] = cert ? 1 : 0; live ^= (1 << k); }
            }
        }
    }
    for (int k = 0; k < 4; ++k) {
        if (!(active & (1 << k))) continue;
        int ans = -1;
        if (!__any_sync(0xffffffffu, (bad & (1 << k)) != 0)) {
            const unsigned m = __ballot_sync(0xffffffffu, lp[k] < T);
            if (m == 0) ans = 3 * T;
            else {
                const int fl = __ffs(m) - 1;
                const int ft = __shfl_sync(0xffffffffu, lp[k], fl);
                const int okc = __shfl_sync(0xffffffffu, lc[k], fl);
                if (okc) ans = 3 * ft + 1;
            }
        }
        if (lane == 0) {
            if (ans >= 0) emit_rle_segment(b * 4 + k, lo, hi, ans, seg_buf, seg_count, seg_cap);
            else { const int pos = atomicAdd(unres_count, 1); if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k}; }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Batched ZG Subdivide Serial & TP32
// ----------------------------------------------------------------------------
extern "C" __global__ void zscore_batched_sub_zg_serial_fp64(
    const double* __restrict__ x_mat, int T,
    const double* __restrict__ gains,
    const double* __restrict__ z_thresholds, int fanout,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    const ZNodeB* __restrict__ in_nodes, const int* __restrict__ in_count_ptr,
    ZNodeB* __restrict__ out_nodes, int* __restrict__ out_count, int out_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    const int n_in = *in_count_ptr;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_in * fanout) return;
    const ZNodeB par = in_nodes[tid / fanout];
    const int m = tid % fanout;
    const int span = par.hi - par.lo;
    const int step = (span + fanout - 1) / fanout;
    const int lo = par.lo + m * step;
    if (lo >= par.hi) return;
    const int hi = min(par.hi, lo + step);
    const int b = par.b, k = par.k;
    const double g_lo = gains[lo], g_hi = gains[hi - 1];
    const double z_thr = z_thresholds[k], sf = sf_arr[b];

    bool fin = true;
    const bool never = zscore_analytic_never_crosses(g_lo, z_thr, sf, T, max_x_arr[b], &fin);
    if (!fin) { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; return; }
    if (never) { emit_rle_segment(b * 4 + k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap); return; }

    const double c = 0.5 * (g_lo + g_hi), a_c = 1.0 - c;
    const double w = fmax(__dsub_ru(c, g_lo), __dsub_ru(g_hi, c));
    const double au = __dmul_ru(1.0 + 8.0 * FP64_EPS, __dsub_ru(1.0, g_lo));
    const double cw = __dadd_ru(c, w);
    double mu = mu0_arr[b], m2 = m20_arr[b];
    if (!(isfinite(c) && isfinite(w) && isfinite(au) && isfinite(mu) && isfinite(m2))) {
        const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; return;
    }
    const double* xb = x_mat + (long long)b * T;
    double em = 0.0, ev = 0.0;
    int ans = 3 * T;
    for (int t = start_frame; t < T; ++t) {
        const double xt = xb[t], xx = __dmul_rn(xt, xt);
        zscore_step_error_ru64(xt, xx, mu, m2, cw, w, au, em, ev);
        mu = fma(c, xt, __dmul_rn(a_c, mu));
        m2 = fma(c, xx, __dmul_rn(a_c, m2));
        if (!(isfinite(mu) && isfinite(m2) && isfinite(em) && isfinite(ev))) { ans = -1; break; }
        if (t < monitor_from) continue;
        bool poss = false, cert = false;
        zbound_directed_fp64(xt, mu, m2, em, ev, z_thr, sf, poss, cert);
        if (poss) { ans = cert ? (3 * t + 1) : -1; break; }
    }
    if (ans >= 0) emit_rle_segment(b * 4 + k, lo, hi, ans, seg_buf, seg_count, seg_cap);
    else { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; }
}

extern "C" __global__ void zscore_batched_sub_zg_tp32_fp64(
    const double* __restrict__ x_mat, int T,
    const double* __restrict__ gains,
    const double* __restrict__ z_thresholds, int fanout,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    const ZNodeB* __restrict__ in_nodes, const int* __restrict__ in_count_ptr,
    ZNodeB* __restrict__ out_nodes, int* __restrict__ out_count, int out_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    const int n_in = *in_count_ptr;
    const int total = n_in * fanout;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    const int T_span = T - start_frame;
    const int chunk = max(1, (T_span + 31) >> 5);
    const int t_lo = start_frame + lane * chunk;
    const int t_hi = min(T, t_lo + chunk);
    const int len = max(0, t_hi - t_lo);

    for (int tid = warp_id; tid < total; tid += num_warps) {
        const ZNodeB par = in_nodes[tid / fanout];
        const int m = tid % fanout;
        const int span = par.hi - par.lo;
        const int step = (span + fanout - 1) / fanout;
        const int lo = par.lo + m * step;
        if (lo >= par.hi) continue;
        const int hi = min(par.hi, lo + step);
        const int b = par.b, k = par.k;
        const double g_lo = gains[lo], g_hi = gains[hi - 1];
        const double z_thr = z_thresholds[k], sf = sf_arr[b];

        bool fin = true;
        const bool never = zscore_analytic_never_crosses(g_lo, z_thr, sf, T, max_x_arr[b], &fin);
        if (!fin) { if (lane == 0) { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; } continue; }
        if (never) { if (lane == 0) emit_rle_segment(b * 4 + k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap); continue; }

        const double c = 0.5 * (g_lo + g_hi), a_c = 1.0 - c;
        const double w = fmax(__dsub_ru(c, g_lo), __dsub_ru(g_hi, c));
        const double au = __dmul_ru(1.0 + 8.0 * FP64_EPS, __dsub_ru(1.0, g_lo));
        const double mu0 = mu0_arr[b], m20 = m20_arr[b];
        if (!(isfinite(c) && isfinite(w) && isfinite(au) && isfinite(mu0) && isfinite(m20))) {
            if (lane == 0) { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; }
            continue;
        }
        const double* xb = x_mat + (long long)b * T;
        double mu_loc = (lane == 0) ? mu0 : 0.0, m2_loc = (lane == 0) ? m20 : 0.0;
        for (int t = t_lo; t < t_hi; ++t) {
            const double xt = xb[t], xx = __dmul_rn(xt, xt);
            mu_loc = fma(c, xt, __dmul_rn(a_c, mu_loc));
            m2_loc = fma(c, xx, __dmul_rn(a_c, m2_loc));
        }
        double a_scan = fast_pow_rn64(a_c, len), s_mu = mu_loc, s_m2 = m2_loc;
        warp_affine_scan2_rn64(a_scan, s_mu, s_m2, lane);
        const double prev_mu = __shfl_up_sync(0xffffffffu, s_mu, 1);
        const double prev_m2 = __shfl_up_sync(0xffffffffu, s_m2, 1);
        const double mu_entry = (lane == 0) ? mu0 : prev_mu;
        const double m2_entry = (lane == 0) ? m20 : prev_m2;

        double mu = mu_entry, m2 = m2_entry, em_loc = 0.0, ev_loc = 0.0;
        double max_d_eloc = 0.0, min_m2_eloc = 0x1.fffffffffffffp+1023, max_absmu_eloc = 0.0;
        bool observed = false;
        const double cw = __dadd_ru(c, w);
        for (int t = t_lo; t < t_hi; ++t) {
            const double xt = xb[t], xx = __dmul_rn(xt, xt);
            zscore_step_error_ru64(xt, xx, mu, m2, cw, w, au, em_loc, ev_loc);
            mu = fma(c, xt, __dmul_rn(a_c, mu));
            m2 = fma(c, xx, __dmul_rn(a_c, m2));
            if (t >= monitor_from) {
                max_d_eloc = fmax(max_d_eloc, __dadd_ru(abs_diff_ru64(xt, mu), em_loc));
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
        double au_scan = au_pow, s_em = em_loc, s_ev = ev_loc;
        warp_affine_scan2_ru64(au_scan, s_em, s_ev, lane);
        const double prev_em = __shfl_up_sync(0xffffffffu, s_em, 1);
        const double prev_ev = __shfl_up_sync(0xffffffffu, s_ev, 1);
        const double em_entry = (lane == 0) ? 0.0 : prev_em;
        const double ev_entry = (lane == 0) ? 0.0 : prev_ev;

        const bool p2_ok = isfinite(mu_entry) && isfinite(m2_entry) && isfinite(mu) && isfinite(m2) &&
                           isfinite(em_loc) && isfinite(ev_loc) && isfinite(au_pow) &&
                           isfinite(em_entry) && isfinite(ev_entry) &&
                           (!observed || (isfinite(max_d_eloc) && isfinite(min_m2_eloc) && isfinite(max_absmu_eloc)));
        if (__any_sync(0xffffffffu, !p2_ok)) {
            if (lane == 0) { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; }
            continue;
        }
        const double em_infl = __dmul_ru(infl, em_entry);
        const double ev_infl = __dmul_ru(infl, ev_entry);
        const double big_ub = __dadd_ru(max_d_eloc, em_infl);
        const double mu_ub = __dadd_ru(max_absmu_eloc, em_infl);
        const double raw_vl = __dsub_rd(__dsub_rd(min_m2_eloc, ev_infl), __dmul_ru(mu_ub, mu_ub));
        const double vl_lb = fmax(sf, raw_vl);
        const double big2_ub = __dmul_ru(big_ub, big_ub);
        const double z2_lb = __dmul_rd(z_thr, z_thr);
        const double rhs_lb = __dmul_rd(z2_lb, vl_lb);
        const bool skip_ok = isfinite(em_infl) && isfinite(ev_infl) && isfinite(big_ub) &&
                             isfinite(mu_ub) && isfinite(raw_vl) && isfinite(vl_lb) &&
                             isfinite(big2_ub) && isfinite(z2_lb) && isfinite(rhs_lb);
        const bool bad = observed && !skip_ok;
        const bool need = observed && skip_ok && (big2_ub >= rhs_lb);

        int lp = T, lc = 0;
        if (need) {
            mu = mu_entry; m2 = m2_entry;
            double em = em_entry, ev = ev_entry;
            for (int t = t_lo; t < t_hi; ++t) {
                const double xt = xb[t], xx = __dmul_rn(xt, xt);
                zscore_step_error_ru64(xt, xx, mu, m2, cw, w, au, em, ev);
                mu = fma(c, xt, __dmul_rn(a_c, mu));
                m2 = fma(c, xx, __dmul_rn(a_c, m2));
                if (t < monitor_from) continue;
                bool poss = false, cert = false;
                zbound_directed_fp64(xt, mu, m2, em, ev, z_thr, sf, poss, cert);
                if (poss) { lp = t; lc = cert ? 1 : 0; break; }
            }
        }
        int ans = -1;
        if (!__any_sync(0xffffffffu, bad)) {
            const unsigned mask = __ballot_sync(0xffffffffu, lp < T);
            if (mask == 0) ans = 3 * T;
            else {
                const int fl = __ffs(mask) - 1;
                const int ft = __shfl_sync(0xffffffffu, lp, fl);
                const int okc = __shfl_sync(0xffffffffu, lc, fl);
                if (okc) ans = 3 * ft + 1;
            }
        }
        if (lane == 0) {
            if (ans >= 0) emit_rle_segment(b * 4 + k, lo, hi, ans, seg_buf, seg_count, seg_cap);
            else { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; }
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Batched BoxIA Serial & TP32 (with the 8nq subnormal lower-entry allowance)
// ----------------------------------------------------------------------------
extern "C" __global__ void zscore_batched_l1_boxia_serial_fp64(
    const double* __restrict__ x_mat, int B, int T,
    const double* __restrict__ gains, int G,
    const double* __restrict__ z_thresholds, int bin_stride,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    ZNodeB* __restrict__ unres_nodes, int* __restrict__ unres_count, int unres_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    const int num_bins = (G + bin_stride - 1) / bin_stride;
    const int job = blockIdx.x * blockDim.x + threadIdx.x;
    if (job >= B * num_bins) return;
    const int b = job / num_bins;
    const int bin_id = job % num_bins;
    const int lo = bin_id * bin_stride;
    const int hi = min(G, lo + bin_stride);
    const double g_lo = gains[lo], g_hi = gains[hi - 1];
    const double sf = sf_arr[b];

    int active = 0;
    for (int k = 0; k < 4; ++k) {
        bool fin = true;
        const bool never = zscore_analytic_never_crosses(g_lo, z_thresholds[k], sf, T, max_x_arr[b], &fin);
        if (!fin) { const int pos = atomicAdd(unres_count, 1); if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k}; }
        else if (never) emit_rle_segment(b * 4 + k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap);
        else active |= (1 << k);
    }
    if (active == 0) return;

    const double a_lo = __dsub_rd(1.0, g_hi), a_hi = __dsub_ru(1.0, g_lo);
    double mu_lo = mu0_arr[b], mu_hi = mu0_arr[b], m2_lo = m20_arr[b], m2_hi = m20_arr[b];
    if (!(isfinite(a_lo) && isfinite(a_hi) && a_lo >= 0.0 && g_lo >= 0.0 && isfinite(mu_lo) && isfinite(m2_lo))) {
        for (int k = 0; k < 4; ++k) if (active & (1 << k)) {
            const int pos = atomicAdd(unres_count, 1); if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k};
        }
        return;
    }
    const double* xb = x_mat + (long long)b * T;
    int res[4] = {3 * T, 3 * T, 3 * T, 3 * T};
    int live = active;
    for (int t = start_frame; t < T && live != 0; ++t) {
        const double xt = xb[t], xx = __dmul_rn(xt, xt);
        mu_lo = fmax(0.0, __dadd_rd(__dmul_rd(a_lo, mu_lo), __dmul_rd(g_lo, xt)));
        mu_hi = __dadd_ru(__dmul_ru(a_hi, mu_hi), __dmul_ru(g_hi, xt));
        m2_lo = fmax(0.0, __dadd_rd(__dmul_rd(a_lo, m2_lo), __dmul_rd(g_lo, xx)));
        m2_hi = __dadd_ru(__dmul_ru(a_hi, m2_hi), __dmul_ru(g_hi, xx));
        if (!(isfinite(mu_lo) && isfinite(mu_hi) && isfinite(m2_lo) && isfinite(m2_hi))) {
            for (int k = 0; k < 4; ++k) if (live & (1 << k)) res[k] = -1;
            break;
        }
        if (t < monitor_from) continue;
        for (int k = 0; k < 4; ++k) if (live & (1 << k)) {
            bool poss = false, cert = false;
            zscore_box_predicate_fp64(xt, mu_lo, mu_hi, m2_lo, m2_hi, z_thresholds[k], sf, poss, cert);
            if (poss) { res[k] = cert ? (3 * t + 1) : -1; live ^= (1 << k); }
        }
    }
    for (int k = 0; k < 4; ++k) if (active & (1 << k)) {
        if (res[k] >= 0) emit_rle_segment(b * 4 + k, lo, hi, res[k], seg_buf, seg_count, seg_cap);
        else { const int pos = atomicAdd(unres_count, 1); if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k}; }
    }
}

extern "C" __global__ void zscore_batched_sub_boxia_serial_fp64(
    const double* __restrict__ x_mat, int T,
    const double* __restrict__ gains,
    const double* __restrict__ z_thresholds, int fanout,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    const ZNodeB* __restrict__ in_nodes, const int* __restrict__ in_count_ptr,
    ZNodeB* __restrict__ out_nodes, int* __restrict__ out_count, int out_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    const int n_in = *in_count_ptr;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_in * fanout) return;
    const ZNodeB par = in_nodes[tid / fanout];
    const int m = tid % fanout;
    const int span = par.hi - par.lo;
    const int step = (span + fanout - 1) / fanout;
    const int lo = par.lo + m * step;
    if (lo >= par.hi) return;
    const int hi = min(par.hi, lo + step);
    const int b = par.b, k = par.k;
    const double g_lo = gains[lo], g_hi = gains[hi - 1];
    const double z_thr = z_thresholds[k], sf = sf_arr[b];

    bool fin = true;
    const bool never = zscore_analytic_never_crosses(g_lo, z_thr, sf, T, max_x_arr[b], &fin);
    if (!fin) { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; return; }
    if (never) { emit_rle_segment(b * 4 + k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap); return; }

    const double a_lo = __dsub_rd(1.0, g_hi), a_hi = __dsub_ru(1.0, g_lo);
    double mu_lo = mu0_arr[b], mu_hi = mu0_arr[b], m2_lo = m20_arr[b], m2_hi = m20_arr[b];
    if (!(isfinite(a_lo) && isfinite(a_hi) && a_lo >= 0.0 && g_lo >= 0.0 && isfinite(mu_lo) && isfinite(m2_lo))) {
        const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; return;
    }
    const double* xb = x_mat + (long long)b * T;
    int ans = 3 * T;
    for (int t = start_frame; t < T; ++t) {
        const double xt = xb[t], xx = __dmul_rn(xt, xt);
        mu_lo = fmax(0.0, __dadd_rd(__dmul_rd(a_lo, mu_lo), __dmul_rd(g_lo, xt)));
        mu_hi = __dadd_ru(__dmul_ru(a_hi, mu_hi), __dmul_ru(g_hi, xt));
        m2_lo = fmax(0.0, __dadd_rd(__dmul_rd(a_lo, m2_lo), __dmul_rd(g_lo, xx)));
        m2_hi = __dadd_ru(__dmul_ru(a_hi, m2_hi), __dmul_ru(g_hi, xx));
        if (!(isfinite(mu_lo) && isfinite(mu_hi) && isfinite(m2_lo) && isfinite(m2_hi))) { ans = -1; break; }
        if (t < monitor_from) continue;
        bool poss = false, cert = false;
        zscore_box_predicate_fp64(xt, mu_lo, mu_hi, m2_lo, m2_hi, z_thr, sf, poss, cert);
        if (poss) { ans = cert ? (3 * t + 1) : -1; break; }
    }
    if (ans >= 0) emit_rle_segment(b * 4 + k, lo, hi, ans, seg_buf, seg_count, seg_cap);
    else { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; }
}

extern "C" __global__ void zscore_batched_l1_boxia_tp32_fp64(
    const double* __restrict__ x_mat, int B, int T,
    const double* __restrict__ gains, int G,
    const double* __restrict__ z_thresholds, int bin_stride,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    ZNodeB* __restrict__ unres_nodes, int* __restrict__ unres_count, int unres_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    const int num_bins = (G + bin_stride - 1) / bin_stride;
    const int job = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (job >= B * num_bins) return;
    const int b = job / num_bins;
    const int bin_id = job % num_bins;
    const int lo = bin_id * bin_stride;
    const int hi = min(G, lo + bin_stride);
    const double g_lo = gains[lo], g_hi = gains[hi - 1];
    const double sf = sf_arr[b];

    int active = 0;
    for (int k = 0; k < 4; ++k) {
        bool fin = true;
        const bool never = zscore_analytic_never_crosses(g_lo, z_thresholds[k], sf, T, max_x_arr[b], &fin);
        if (!fin) { if (lane == 0) { const int pos = atomicAdd(unres_count, 1); if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k}; } }
        else if (never) { if (lane == 0) emit_rle_segment(b * 4 + k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap); }
        else active |= (1 << k);
    }
    if (active == 0) return;

    const double a_lo = __dsub_rd(1.0, g_hi), a_hi = __dsub_ru(1.0, g_lo);
    const double a_lo_p1 = fmax(0.0, __dmul_rd(1.0 - 4.0 * FP64_EPS, a_lo));
    const double g_lo_p1 = fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, g_lo));
    const double a_hi_p1 = __dmul_ru(1.0 + 4.0 * FP64_EPS, a_hi);
    const double g_hi_p1 = __dmul_ru(1.0 + 2.0 * FP64_EPS, g_hi);
    const double mu0 = mu0_arr[b], m20 = m20_arr[b];
    if (!(isfinite(a_lo) && isfinite(a_hi) && isfinite(a_lo_p1) && isfinite(a_hi_p1) &&
          isfinite(g_lo_p1) && isfinite(g_hi_p1) && a_lo >= 0.0 && g_lo >= 0.0 &&
          isfinite(mu0) && isfinite(m20) && isfinite(sf))) {
        if (lane == 0) for (int k = 0; k < 4; ++k) if (active & (1 << k)) {
            const int pos = atomicAdd(unres_count, 1); if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k};
        }
        return;
    }

    const double* xb = x_mat + (long long)b * T;
    const int T_span = T - start_frame;
    const int chunk = max(1, (T_span + 31) >> 5);
    const int t_lo = start_frame + lane * chunk;
    const int t_hi = min(T, t_lo + chunk);
    const int len = max(0, t_hi - t_lo);

    double mul_loc = (lane == 0) ? mu0 : 0.0, m2l_loc = (lane == 0) ? m20 : 0.0;
    double muh_loc = (lane == 0) ? mu0 : 0.0, m2h_loc = (lane == 0) ? m20 : 0.0;
    bool p1_ok = true;
    for (int t = t_lo; t < t_hi; ++t) {
        const double xt = xb[t], xx = __dmul_rn(xt, xt);
        mul_loc = fmax(0.0, __dsub_rd(__dadd_rd(__dmul_rd(a_lo_p1, mul_loc), __dmul_rd(g_lo_p1, xt)), 0x1p-1071));
        m2l_loc = fmax(0.0, __dsub_rd(__dadd_rd(__dmul_rd(a_lo_p1, m2l_loc), __dmul_rd(g_lo_p1, xx)), 0x1p-1071));
        muh_loc = __dadd_ru(__dadd_ru(__dmul_ru(a_hi_p1, muh_loc), __dmul_ru(g_hi_p1, xt)), 0x1p-1071);
        m2h_loc = __dadd_ru(__dadd_ru(__dmul_ru(a_hi_p1, m2h_loc), __dmul_ru(g_hi_p1, xx)), 0x1p-1071);
        if (!(isfinite(xt) && isfinite(xx))) p1_ok = false;
    }
    double al_scan = fast_pow_rd64(a_lo_p1, len), sl_mu = mul_loc, sl_m2 = m2l_loc;
    warp_affine_scan2_rd64(al_scan, sl_mu, sl_m2, lane);
    const double prev_mul = __shfl_up_sync(0xffffffffu, sl_mu, 1);
    const double prev_m2l = __shfl_up_sync(0xffffffffu, sl_m2, 1);
    const double mul_entry = (lane == 0) ? mu0 : fmax(0.0, __dsub_rd(prev_mul, __dmul_ru(0x1p-1071, double(t_lo - start_frame))));
    const double m2l_entry = (lane == 0) ? m20 : fmax(0.0, __dsub_rd(prev_m2l, __dmul_ru(0x1p-1071, double(t_lo - start_frame))));

    double ah_scan = fast_pow_ru64(a_hi_p1, len), sh_mu = muh_loc, sh_m2 = m2h_loc;
    warp_affine_scan2_ru64(ah_scan, sh_mu, sh_m2, lane);
    const double prev_muh = __shfl_up_sync(0xffffffffu, sh_mu, 1);
    const double prev_m2h = __shfl_up_sync(0xffffffffu, sh_m2, 1);
    const double muh_entry = (lane == 0) ? mu0 : prev_muh;
    const double m2h_entry = (lane == 0) ? m20 : prev_m2h;

    p1_ok = p1_ok && isfinite(mul_entry) && isfinite(m2l_entry) && isfinite(muh_entry) && isfinite(m2h_entry);
    if (__any_sync(0xffffffffu, !p1_ok)) {
        if (lane == 0) for (int k = 0; k < 4; ++k) if (active & (1 << k)) {
            const int pos = atomicAdd(unres_count, 1); if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k};
        }
        return;
    }

    int lp[4] = {T, T, T, T}, lc[4] = {0, 0, 0, 0};
    int live = active;
    double mu_lo = mul_entry, m2_lo = m2l_entry, mu_hi = muh_entry, m2_hi = m2h_entry;
    for (int t = t_lo; t < t_hi && live != 0; ++t) {
        const double xt = xb[t], xx = __dmul_rn(xt, xt);
        mu_lo = fmax(0.0, __dadd_rd(__dmul_rd(a_lo, mu_lo), __dmul_rd(g_lo, xt)));
        m2_lo = fmax(0.0, __dadd_rd(__dmul_rd(a_lo, m2_lo), __dmul_rd(g_lo, xx)));
        mu_hi = __dadd_ru(__dmul_ru(a_hi, mu_hi), __dmul_ru(g_hi, xt));
        m2_hi = __dadd_ru(__dmul_ru(a_hi, m2_hi), __dmul_ru(g_hi, xx));
        if (t < monitor_from) continue;
        for (int k = 0; k < 4; ++k) if (live & (1 << k)) {
            bool poss = false, cert = false;
            zscore_box_predicate_fp64(xt, mu_lo, mu_hi, m2_lo, m2_hi, z_thresholds[k], sf, poss, cert);
            if (poss) { lp[k] = t; lc[k] = cert ? 1 : 0; live ^= (1 << k); }
        }
    }
    for (int k = 0; k < 4; ++k) if (active & (1 << k)) {
        int ans = -1;
        const unsigned m = __ballot_sync(0xffffffffu, lp[k] < T);
        if (m == 0) ans = 3 * T;
        else {
            const int fl = __ffs(m) - 1;
            const int ft = __shfl_sync(0xffffffffu, lp[k], fl);
            const int okc = __shfl_sync(0xffffffffu, lc[k], fl);
            if (okc) ans = 3 * ft + 1;
        }
        if (lane == 0) {
            if (ans >= 0) emit_rle_segment(b * 4 + k, lo, hi, ans, seg_buf, seg_count, seg_cap);
            else { const int pos = atomicAdd(unres_count, 1); if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k}; }
        }
    }
}

extern "C" __global__ void zscore_batched_sub_boxia_tp32_fp64(
    const double* __restrict__ x_mat, int T,
    const double* __restrict__ gains,
    const double* __restrict__ z_thresholds, int fanout,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    const ZNodeB* __restrict__ in_nodes, const int* __restrict__ in_count_ptr,
    ZNodeB* __restrict__ out_nodes, int* __restrict__ out_count, int out_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    const int n_in = *in_count_ptr;
    const int total = n_in * fanout;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    const int T_span = T - start_frame;
    const int chunk = max(1, (T_span + 31) >> 5);
    const int t_lo = start_frame + lane * chunk;
    const int t_hi = min(T, t_lo + chunk);
    const int len = max(0, t_hi - t_lo);

    for (int tid = warp_id; tid < total; tid += num_warps) {
        const ZNodeB par = in_nodes[tid / fanout];
        const int m = tid % fanout;
        const int span = par.hi - par.lo;
        const int step = (span + fanout - 1) / fanout;
        const int lo = par.lo + m * step;
        if (lo >= par.hi) continue;
        const int hi = min(par.hi, lo + step);
        const int b = par.b, k = par.k;
        const double g_lo = gains[lo], g_hi = gains[hi - 1];
        const double z_thr = z_thresholds[k], sf = sf_arr[b];

        bool fin = true;
        const bool never = zscore_analytic_never_crosses(g_lo, z_thr, sf, T, max_x_arr[b], &fin);
        if (!fin) { if (lane == 0) { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; } continue; }
        if (never) { if (lane == 0) emit_rle_segment(b * 4 + k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap); continue; }

        const double a_lo = __dsub_rd(1.0, g_hi), a_hi = __dsub_ru(1.0, g_lo);
        const double a_lo_p1 = fmax(0.0, __dmul_rd(1.0 - 4.0 * FP64_EPS, a_lo));
        const double g_lo_p1 = fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, g_lo));
        const double a_hi_p1 = __dmul_ru(1.0 + 4.0 * FP64_EPS, a_hi);
        const double g_hi_p1 = __dmul_ru(1.0 + 2.0 * FP64_EPS, g_hi);
        const double mu0 = mu0_arr[b], m20 = m20_arr[b];
        if (!(isfinite(a_lo) && isfinite(a_hi) && isfinite(a_lo_p1) && isfinite(a_hi_p1) &&
              isfinite(g_lo_p1) && isfinite(g_hi_p1) && a_lo >= 0.0 && g_lo >= 0.0 &&
              isfinite(mu0) && isfinite(m20) && isfinite(sf))) {
            if (lane == 0) { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; }
            continue;
        }
        const double* xb = x_mat + (long long)b * T;
        double mul_loc = (lane == 0) ? mu0 : 0.0, m2l_loc = (lane == 0) ? m20 : 0.0;
        double muh_loc = (lane == 0) ? mu0 : 0.0, m2h_loc = (lane == 0) ? m20 : 0.0;
        bool p1_ok = true;
        for (int t = t_lo; t < t_hi; ++t) {
            const double xt = xb[t], xx = __dmul_rn(xt, xt);
            mul_loc = fmax(0.0, __dsub_rd(__dadd_rd(__dmul_rd(a_lo_p1, mul_loc), __dmul_rd(g_lo_p1, xt)), 0x1p-1071));
            m2l_loc = fmax(0.0, __dsub_rd(__dadd_rd(__dmul_rd(a_lo_p1, m2l_loc), __dmul_rd(g_lo_p1, xx)), 0x1p-1071));
            muh_loc = __dadd_ru(__dadd_ru(__dmul_ru(a_hi_p1, muh_loc), __dmul_ru(g_hi_p1, xt)), 0x1p-1071);
            m2h_loc = __dadd_ru(__dadd_ru(__dmul_ru(a_hi_p1, m2h_loc), __dmul_ru(g_hi_p1, xx)), 0x1p-1071);
            if (!(isfinite(xt) && isfinite(xx))) p1_ok = false;
        }
        double al_scan = fast_pow_rd64(a_lo_p1, len), sl_mu = mul_loc, sl_m2 = m2l_loc;
        warp_affine_scan2_rd64(al_scan, sl_mu, sl_m2, lane);
        const double prev_mul = __shfl_up_sync(0xffffffffu, sl_mu, 1);
        const double prev_m2l = __shfl_up_sync(0xffffffffu, sl_m2, 1);
        const double mul_entry = (lane == 0) ? mu0 : fmax(0.0, __dsub_rd(prev_mul, __dmul_ru(0x1p-1071, double(t_lo - start_frame))));
        const double m2l_entry = (lane == 0) ? m20 : fmax(0.0, __dsub_rd(prev_m2l, __dmul_ru(0x1p-1071, double(t_lo - start_frame))));

        double ah_scan = fast_pow_ru64(a_hi_p1, len), sh_mu = muh_loc, sh_m2 = m2h_loc;
        warp_affine_scan2_ru64(ah_scan, sh_mu, sh_m2, lane);
        const double prev_muh = __shfl_up_sync(0xffffffffu, sh_mu, 1);
        const double prev_m2h = __shfl_up_sync(0xffffffffu, sh_m2, 1);
        const double muh_entry = (lane == 0) ? mu0 : prev_muh;
        const double m2h_entry = (lane == 0) ? m20 : prev_m2h;

        p1_ok = p1_ok && isfinite(mul_entry) && isfinite(m2l_entry) && isfinite(muh_entry) && isfinite(m2h_entry);
        if (__any_sync(0xffffffffu, !p1_ok)) {
            if (lane == 0) { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; }
            continue;
        }
        int lp = T, lc = 0;
        double mu_lo = mul_entry, m2_lo = m2l_entry, mu_hi = muh_entry, m2_hi = m2h_entry;
        for (int t = t_lo; t < t_hi; ++t) {
            const double xt = xb[t], xx = __dmul_rn(xt, xt);
            mu_lo = fmax(0.0, __dadd_rd(__dmul_rd(a_lo, mu_lo), __dmul_rd(g_lo, xt)));
            m2_lo = fmax(0.0, __dadd_rd(__dmul_rd(a_lo, m2_lo), __dmul_rd(g_lo, xx)));
            mu_hi = __dadd_ru(__dmul_ru(a_hi, mu_hi), __dmul_ru(g_hi, xt));
            m2_hi = __dadd_ru(__dmul_ru(a_hi, m2_hi), __dmul_ru(g_hi, xx));
            if (t < monitor_from) continue;
            bool poss = false, cert = false;
            zscore_box_predicate_fp64(xt, mu_lo, mu_hi, m2_lo, m2_hi, z_thr, sf, poss, cert);
            if (poss) { lp = t; lc = cert ? 1 : 0; break; }
        }
        int ans = -1;
        const unsigned mask = __ballot_sync(0xffffffffu, lp < T);
        if (mask == 0) ans = 3 * T;
        else {
            const int fl = __ffs(mask) - 1;
            const int ft = __shfl_sync(0xffffffffu, lp, fl);
            const int okc = __shfl_sync(0xffffffffu, lc, fl);
            if (okc) ans = 3 * ft + 1;
        }
        if (lane == 0) {
            if (ans >= 0) emit_rle_segment(b * 4 + k, lo, hi, ans, seg_buf, seg_count, seg_cap);
            else { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; }
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Batched CornerIA Serial (Four-Corner Bi-Affine with 1-ULP Base Compensation)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void corner_step_fp64(
    double s, double g_lo, double g_hi,
    double aL_lo, double aL_hi, double aR_lo, double aR_hi,
    double gL_lo, double gL_hi, double gR_lo, double gR_hi,
    double& m_lo, double& m_hi
) {
    const double lo_L = fmax(0.0, __dsub_rd(__dadd_rd(__dmul_rd(aL_lo, m_lo), __dmul_rd(gL_lo, s)), 0x1p-1071));
    const double lo_R = fmax(0.0, __dsub_rd(__dadd_rd(__dmul_rd(aR_lo, m_lo), __dmul_rd(gR_lo, s)), 0x1p-1071));
    const double hi_L = __dadd_ru(__dadd_ru(__dmul_ru(aL_hi, m_hi), __dmul_ru(gL_hi, s)), 0x1p-1071);
    const double hi_R = __dadd_ru(__dadd_ru(__dmul_ru(aR_hi, m_hi), __dmul_ru(gR_hi, s)), 0x1p-1071);
    m_lo = (s >= m_lo) ? lo_L : lo_R;
    m_hi = (s >= m_hi) ? hi_R : hi_L;
}

template<bool use_selected>
__device__ __forceinline__ void zscore_l1_corner_impl(
    const double* __restrict__ x_mat, int B, int T,
    const double* __restrict__ gains, int G,
    const double* __restrict__ z_thresholds, int bin_stride,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    ZNodeB* __restrict__ unres_nodes, int* __restrict__ unres_count, int unres_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    const int num_bins = (G + bin_stride - 1) / bin_stride;
    const int job = blockIdx.x * blockDim.x + threadIdx.x;
    if (job >= B * num_bins) return;
    const int b = job / num_bins;
    const int bin_id = job % num_bins;
    const int lo = bin_id * bin_stride;
    const int hi = min(G, lo + bin_stride);
    const double g_lo = gains[lo], g_hi = gains[hi - 1];
    const double sf = sf_arr[b];

    int active = 0;
    for (int k = 0; k < 4; ++k) {
        bool fin = true;
        const bool never = zscore_analytic_never_crosses(g_lo, z_thresholds[k], sf, T, max_x_arr[b], &fin);
        if (!fin) { const int pos = atomicAdd(unres_count, 1); if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k}; }
        else if (never) emit_rle_segment(b * 4 + k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap);
        else active |= (1 << k);
    }
    if (active == 0) return;

    const SelectedCorner narrow(g_lo, g_hi);
    const double aL_lo = use_selected ? narrow.lo_left : fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, __dsub_rd(1.0, g_lo)));
    const double aL_hi = use_selected ? narrow.hi_left : __dmul_ru(1.0 + 2.0 * FP64_EPS, __dsub_ru(1.0, g_lo));
    const double aR_lo = use_selected ? narrow.lo_right : fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, __dsub_rd(1.0, g_hi)));
    const double aR_hi = use_selected ? narrow.hi_right : __dmul_ru(1.0 + 2.0 * FP64_EPS, __dsub_ru(1.0, g_hi));
    const double gL_lo = fmax(0.0, __dmul_rd(1.0 - FP64_EPS, g_lo));
    const double gL_hi = __dmul_ru(1.0 + FP64_EPS, g_lo);
    const double gR_lo = fmax(0.0, __dmul_rd(1.0 - FP64_EPS, g_hi));
    const double gR_hi = __dmul_ru(1.0 + FP64_EPS, g_hi);
    double mu_lo = mu0_arr[b], mu_hi = mu0_arr[b], m2_lo = m20_arr[b], m2_hi = m20_arr[b];
    if (!(isfinite(aL_lo) && isfinite(aL_hi) && isfinite(aR_lo) && isfinite(aR_hi) && isfinite(mu_lo) && isfinite(m2_lo))) {
        for (int k = 0; k < 4; ++k) if (active & (1 << k)) {
            const int pos = atomicAdd(unres_count, 1); if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k};
        }
        return;
    }
    const double* xb = x_mat + (long long)b * T;
    int res[4] = {3 * T, 3 * T, 3 * T, 3 * T};
    int live = active;
    for (int t = start_frame; t < T && live != 0; ++t) {
        const double xt = xb[t], xx = __dmul_rn(xt, xt);
        if constexpr (use_selected) {
            narrow.advance(xt, mu_lo, mu_hi);
            narrow.advance(xx, m2_lo, m2_hi);
        } else {
            corner_step_fp64(xt, g_lo, g_hi, aL_lo, aL_hi, aR_lo, aR_hi, gL_lo, gL_hi, gR_lo, gR_hi, mu_lo, mu_hi);
            corner_step_fp64(xx, g_lo, g_hi, aL_lo, aL_hi, aR_lo, aR_hi, gL_lo, gL_hi, gR_lo, gR_hi, m2_lo, m2_hi);
        }
        if (!(isfinite(mu_lo) && isfinite(mu_hi) && isfinite(m2_lo) && isfinite(m2_hi))) {
            for (int k = 0; k < 4; ++k) if (live & (1 << k)) res[k] = -1;
            break;
        }
        if (t < monitor_from) continue;
        for (int k = 0; k < 4; ++k) if (live & (1 << k)) {
            bool poss = false, cert = false;
            zscore_box_predicate_fp64(xt, mu_lo, mu_hi, m2_lo, m2_hi, z_thresholds[k], sf, poss, cert);
            if (poss) { res[k] = cert ? (3 * t + 1) : -1; live ^= (1 << k); }
        }
    }
    for (int k = 0; k < 4; ++k) if (active & (1 << k)) {
        if (res[k] >= 0) emit_rle_segment(b * 4 + k, lo, hi, res[k], seg_buf, seg_count, seg_cap);
        else { const int pos = atomicAdd(unres_count, 1); if (pos < unres_cap) unres_nodes[pos] = ZNodeB{b, lo, hi, k}; }
    }
}

extern "C" __global__ void zscore_batched_l1_corner_serial_fp64(
    const double* __restrict__ x_mat, int B, int T,
    const double* __restrict__ gains, int G,
    const double* __restrict__ z_thresholds, int bin_stride,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    ZNodeB* __restrict__ unres_nodes, int* __restrict__ unres_count, int unres_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    zscore_l1_corner_impl<false>(x_mat, B, T, gains, G, z_thresholds, bin_stride, max_x_arr, mu0_arr, m20_arr, sf_arr, start_frame, monitor_from, unres_nodes, unres_count, unres_cap, seg_buf, seg_count, seg_cap);
}

extern "C" __global__ void zscore_batched_l1_selected_serial_fp64(
    const double* __restrict__ x_mat, int B, int T,
    const double* __restrict__ gains, int G,
    const double* __restrict__ z_thresholds, int bin_stride,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    ZNodeB* __restrict__ unres_nodes, int* __restrict__ unres_count, int unres_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    zscore_l1_corner_impl<true>(x_mat, B, T, gains, G, z_thresholds, bin_stride, max_x_arr, mu0_arr, m20_arr, sf_arr, start_frame, monitor_from, unres_nodes, unres_count, unres_cap, seg_buf, seg_count, seg_cap);
}

template<bool use_selected>
__device__ __forceinline__ void zscore_sub_corner_impl(
    const double* __restrict__ x_mat, int T,
    const double* __restrict__ gains,
    const double* __restrict__ z_thresholds, int fanout,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    const ZNodeB* __restrict__ in_nodes, const int* __restrict__ in_count_ptr,
    ZNodeB* __restrict__ out_nodes, int* __restrict__ out_count, int out_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    const int n_in = *in_count_ptr;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_in * fanout) return;
    const ZNodeB par = in_nodes[tid / fanout];
    const int m = tid % fanout;
    const int span = par.hi - par.lo;
    const int step = (span + fanout - 1) / fanout;
    const int lo = par.lo + m * step;
    if (lo >= par.hi) return;
    const int hi = min(par.hi, lo + step);
    const int b = par.b, k = par.k;
    const double g_lo = gains[lo], g_hi = gains[hi - 1];
    const double z_thr = z_thresholds[k], sf = sf_arr[b];

    bool fin = true;
    const bool never = zscore_analytic_never_crosses(g_lo, z_thr, sf, T, max_x_arr[b], &fin);
    if (!fin) { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; return; }
    if (never) { emit_rle_segment(b * 4 + k, lo, hi, 3 * T, seg_buf, seg_count, seg_cap); return; }

    const SelectedCorner narrow(g_lo, g_hi);
    const double aL_lo = use_selected ? narrow.lo_left : fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, __dsub_rd(1.0, g_lo)));
    const double aL_hi = use_selected ? narrow.hi_left : __dmul_ru(1.0 + 2.0 * FP64_EPS, __dsub_ru(1.0, g_lo));
    const double aR_lo = use_selected ? narrow.lo_right : fmax(0.0, __dmul_rd(1.0 - 2.0 * FP64_EPS, __dsub_rd(1.0, g_hi)));
    const double aR_hi = use_selected ? narrow.hi_right : __dmul_ru(1.0 + 2.0 * FP64_EPS, __dsub_ru(1.0, g_hi));
    const double gL_lo = fmax(0.0, __dmul_rd(1.0 - FP64_EPS, g_lo));
    const double gL_hi = __dmul_ru(1.0 + FP64_EPS, g_lo);
    const double gR_lo = fmax(0.0, __dmul_rd(1.0 - FP64_EPS, g_hi));
    const double gR_hi = __dmul_ru(1.0 + FP64_EPS, g_hi);
    double mu_lo = mu0_arr[b], mu_hi = mu0_arr[b], m2_lo = m20_arr[b], m2_hi = m20_arr[b];
    if (!(isfinite(aL_lo) && isfinite(aL_hi) && isfinite(aR_lo) && isfinite(aR_hi) && isfinite(mu_lo) && isfinite(m2_lo))) {
        const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; return;
    }
    const double* xb = x_mat + (long long)b * T;
    int ans = 3 * T;
    for (int t = start_frame; t < T; ++t) {
        const double xt = xb[t], xx = __dmul_rn(xt, xt);
        if constexpr (use_selected) {
            narrow.advance(xt, mu_lo, mu_hi);
            narrow.advance(xx, m2_lo, m2_hi);
        } else {
            corner_step_fp64(xt, g_lo, g_hi, aL_lo, aL_hi, aR_lo, aR_hi, gL_lo, gL_hi, gR_lo, gR_hi, mu_lo, mu_hi);
            corner_step_fp64(xx, g_lo, g_hi, aL_lo, aL_hi, aR_lo, aR_hi, gL_lo, gL_hi, gR_lo, gR_hi, m2_lo, m2_hi);
        }
        if (!(isfinite(mu_lo) && isfinite(mu_hi) && isfinite(m2_lo) && isfinite(m2_hi))) { ans = -1; break; }
        if (t < monitor_from) continue;
        bool poss = false, cert = false;
        zscore_box_predicate_fp64(xt, mu_lo, mu_hi, m2_lo, m2_hi, z_thr, sf, poss, cert);
        if (poss) { ans = cert ? (3 * t + 1) : -1; break; }
    }
    if (ans >= 0) emit_rle_segment(b * 4 + k, lo, hi, ans, seg_buf, seg_count, seg_cap);
    else { const int pos = atomicAdd(out_count, 1); if (pos < out_cap) out_nodes[pos] = ZNodeB{b, lo, hi, k}; }
}

extern "C" __global__ void zscore_batched_sub_corner_serial_fp64(
    const double* __restrict__ x_mat, int T,
    const double* __restrict__ gains,
    const double* __restrict__ z_thresholds, int fanout,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    const ZNodeB* __restrict__ in_nodes, const int* __restrict__ in_count_ptr,
    ZNodeB* __restrict__ out_nodes, int* __restrict__ out_count, int out_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    zscore_sub_corner_impl<false>(x_mat, T, gains, z_thresholds, fanout, max_x_arr, mu0_arr, m20_arr, sf_arr, start_frame, monitor_from, in_nodes, in_count_ptr, out_nodes, out_count, out_cap, seg_buf, seg_count, seg_cap);
}

extern "C" __global__ void zscore_batched_sub_selected_serial_fp64(
    const double* __restrict__ x_mat, int T,
    const double* __restrict__ gains,
    const double* __restrict__ z_thresholds, int fanout,
    const double* __restrict__ max_x_arr,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    const ZNodeB* __restrict__ in_nodes, const int* __restrict__ in_count_ptr,
    ZNodeB* __restrict__ out_nodes, int* __restrict__ out_count, int out_cap,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    zscore_sub_corner_impl<true>(x_mat, T, gains, z_thresholds, fanout, max_x_arr, mu0_arr, m20_arr, sf_arr, start_frame, monitor_from, in_nodes, in_count_ptr, out_nodes, out_count, out_cap, seg_buf, seg_count, seg_cap);
}

// ----------------------------------------------------------------------------
// 5. Batched Leaf Evaluation & Emission (unified across all B streams!)
// ----------------------------------------------------------------------------
extern "C" __global__ void zscore_batched_eval_leaves_fp64(
    const double* __restrict__ x_mat, int T,
    const double* __restrict__ gains,
    const double* __restrict__ z_thresholds,
    const double* __restrict__ mu0_arr,
    const double* __restrict__ m20_arr,
    const double* __restrict__ sf_arr,
    int start_frame, int monitor_from,
    const ZNodeB* __restrict__ leaf_nodes, const int* __restrict__ leaf_count_ptr,
    int leaf_width, int* __restrict__ leaf_ans
) {
    const int n_leaves = *leaf_count_ptr;
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)n_leaves * leaf_width) return;
    const int lid = (int)(tid / leaf_width);
    const int off = (int)(tid % leaf_width);
    const ZNodeB node = leaf_nodes[lid];
    const int gid = node.lo + off;
    if (gid >= node.hi) return;
    const double* xb = x_mat + (long long)node.b * T;
    leaf_ans[tid] = zscore_first_passage_seq_fma64(
        xb, T, gains[gid], z_thresholds[node.k], sf_arr[node.b],
        mu0_arr[node.b], m20_arr[node.b], start_frame, monitor_from
    );
}

extern "C" __global__ void zscore_batched_emit_leaves_fp64(
    const ZNodeB* __restrict__ leaf_nodes, const int* __restrict__ leaf_count_ptr,
    int leaf_width, const int* __restrict__ leaf_ans,
    RleSegment* __restrict__ seg_buf, int* __restrict__ seg_count, int seg_cap
) {
    const int n_leaves = *leaf_count_ptr;
    const int lid = blockIdx.x * blockDim.x + threadIdx.x;
    if (lid >= n_leaves) return;
    const ZNodeB node = leaf_nodes[lid];
    const int width = node.hi - node.lo;
    if (width <= 0) return;
    const long long base = (long long)lid * leaf_width;
    const int grp = node.b * 4 + node.k;
    int run_lo = node.lo;
    int run_val = leaf_ans[base];
    for (int off = 1; off < width; ++off) {
        const int v = leaf_ans[base + off];
        if (v != run_val) {
            emit_rle_segment(grp, run_lo, node.lo + off, run_val, seg_buf, seg_count, seg_cap);
            run_lo = node.lo + off;
            run_val = v;
        }
    }
    emit_rle_segment(grp, run_lo, node.hi, run_val, seg_buf, seg_count, seg_cap);
}
