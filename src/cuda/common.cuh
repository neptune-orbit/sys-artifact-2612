// ============================================================================
// common.cuh — Shared IEEE-754 binary64 primitives & RLE segment definitions
//
// Numerical contract:
//   All reference and leaf recurrences follow IEEE-754 binary64 fused multiply-add
//   (C = FMA), compiled with `--fmad=false` so only explicit `fma(...)` calls
//   fuse, while `a * y` is rounded once via `__dmul_rn(a, y)`.
//
// Pure binary64 design:
//   All interval bounds, recursive subdivisions, leaf trajectories, and
//   maximal-RLE merges operate strictly in IEEE-754 binary64 (`--fmad=false`).
// ============================================================================
#pragma once

// NVRTC provides IEEE-754 binary64 intrinsics (fma, fmax, fmin, fabs, __dmul_rn,
// __dadd_ru, etc.) natively without host libc headers.

static constexpr double FP64_EPS = 2.220446049250313e-16;  // 2^-52

// Endpoint evaluation summary for EWMA closed-interval certification.
// Stores raw pre-crossing peak and hit state value so interval certification
// always evaluates BOTH safety margins using the LEFT endpoint's gain `g_lo`
// (`delta_64(g_lo)`), matching Proposition 3.2 on arbitrary non-uniform grids.
// Layout: 24 bytes (6 x int32), 8-byte aligned with zero padding.
struct EndpointResult {
    double pre_peak;  // max_{0 <= t < frame} y_t (exact or conservative upper bound)
    double hit_val;   // y_{frame} when frame < T; unused when frame == T
    int frame;        // first crossing frame t in [0, T-1], or T if no crossing
    int is_tp;        // 1 if computed via TP128/TP32 scan, 0 if exact sequential FMA
};

// Half-open grid interval [lo, hi) for window `b` and threshold `k`.
// Closed certification uses grid endpoints `lo` and `min(hi, G - 1)`.
// Layout: 64 bytes (16 x int32), 8-byte aligned with zero padding.
struct IntervalCell {
    int b;
    int k;
    int lo;
    int hi;
    EndpointResult left;
    EndpointResult right;
};

// Emitted half-open constant-answer segment [lo, hi) with answer `frame`
// for group `group_id = b * H + k`.
struct RleSegment {
    unsigned long long sort_key;  // (uint64_t(group_id) << 32) | uint32_t(lo)
    int lo;
    int hi;
    int frame;
};

// Conservative FP64 rounding margin covering sequential and parallel-prefix
// rounding error relative to the exact real trajectory on [0, max_x] (§3.2, Eq. 11).
// Uses upward directed rounding; returns NaN if domain constraints are violated.
__device__ __forceinline__ double ewma_fp64_margin(int T, double g_lo, double max_x, bool is_time_parallel) {
    if (!(T >= 1 && T <= 32768 && g_lo > 0.0 && g_lo < 1.0 && isfinite(g_lo) && isfinite(max_x))) {
        return __longlong_as_double(0x7ff8000000000000LL);
    }
    const double horizon = (g_lo <= 0x1p-15) ? (double)T : fmin((double)T, __ddiv_ru(1.0, g_lo));
    const double coeff = is_time_parallel ? 0x1p-44 : 0x1p-46;  // 256*eps (TP) / 64*eps (serial)
    return __dmul_ru(__dmul_ru(coeff, horizon), __dadd_ru(1.0, max_x));
}

// Interval resolution check using the LEFT endpoint's gain `g_lo` for BOTH
// pre-crossing peak margin and crossing-value margin (Proposition 3.2).
// Rejects any invalid (-1) endpoint or non-finite bound/gap.
__device__ __forceinline__ bool is_interval_certified(
    const EndpointResult& left_ep,
    const EndpointResult& right_ep,
    int T,
    double g_lo,
    double hk,
    double max_x
) {
    if (left_ep.frame < 0 || left_ep.frame > T || left_ep.frame != right_ep.frame) {
        return false;
    }
    const bool any_tp = (left_ep.is_tp != 0) || (right_ep.is_tp != 0);
    const double margin_L = ewma_fp64_margin(T, g_lo, max_x, any_tp);
    if (!(isfinite(margin_L) && isfinite(hk) && isfinite(right_ep.pre_peak))) {
        return false;
    }
    // Empty prefix at t* == 0 has M_{-1} = -inf (Proposition 3.2): pre-crossing bound holds trivially.
    bool before_ok = (left_ep.frame == 0);
    if (!before_ok) {
        const double before_gap = __dsub_rd(hk, right_ep.pre_peak);
        before_ok = isfinite(before_gap) && (before_gap > margin_L);
    }
    bool after_ok = (left_ep.frame == T);
    if (!after_ok) {
        const double after_gap = __dsub_rd(left_ep.hit_val, hk);
        after_ok = isfinite(left_ep.hit_val) && isfinite(after_gap) && (after_gap > margin_L);
    }
    return before_ok && after_ok;
}

// Reference sequential FMA FP64 single-step EWMA update:
//   y_{t} = fma(g, x_t, RN64((1 - g) * y_{t-1}))
__device__ __forceinline__ double ewma_step_fma64(double g, double a, double x_t, double y_prev) {
    return fma(g, x_t, __dmul_rn(a, y_prev));
}

// Exact sequential FMA FP64 EWMA first-passage query for one (g, h) pair.
__device__ __forceinline__ int ewma_first_passage_seq_fma64(
    const double* __restrict__ x,
    int T,
    double g,
    double threshold
) {
    const double a = 1.0 - g;
    double y = 0.0;
    for (int t = 0; t < T; ++t) {
        y = ewma_step_fma64(g, a, x[t], y);
        if (y > threshold) {
            return t;
        }
    }
    return T;
}

// Binary exponentiation of `base^exp` in RN64 (used for affine prefix merges).
__device__ __forceinline__ double fast_pow_rn64(double base, int exp) {
    double result = 1.0;
    while (exp > 0) {
        if (exp & 1) {
            result = __dmul_rn(result, base);
        }
        base = __dmul_rn(base, base);
        exp >>= 1;
    }
    return result;
}

// Outward-rounded binary exponentiation bracket [lo_out, hi_out] enclosing `a^exp`
// for 0 <= a <= 1, with zero libm pow() assumptions.
__device__ __forceinline__ void fast_pow_bracket_fp64(
    double a,
    int exp,
    double& lo_out,
    double& hi_out
) {
    double r_lo = 1.0;
    double r_hi = 1.0;
    double b_lo = a;
    double b_hi = a;
    while (exp > 0) {
        if (exp & 1) {
            r_lo = __dmul_rd(r_lo, b_lo);
            r_hi = __dmul_ru(r_hi, b_hi);
        }
        b_lo = __dmul_rd(b_lo, b_lo);
        b_hi = __dmul_ru(b_hi, b_hi);
        exp >>= 1;
    }
    lo_out = r_lo;
    hi_out = r_hi;
}

// Upward-rounded binary exponentiation `a^exp` for 0 <= a <= 1.
__device__ __forceinline__ double fast_pow_ru64(double a, int exp) {
    double result = 1.0;
    double base = a;
    while (exp > 0) {
        if (exp & 1) {
            result = __dmul_ru(result, base);
        }
        base = __dmul_ru(base, base);
        exp >>= 1;
    }
    return result;
}

// Inclusive 32-lane Hillis-Steele affine scan in RN64:
//   (a_right, y_right) o (a_left, y_left) = (a_right * a_left, fma(a_right, y_left, y_right))
__device__ __forceinline__ void warp_affine_scan1_rn64(
    double& a_val,
    double& y_val,
    int lane
) {
    for (int offset = 1; offset < 32; offset <<= 1) {
        const double prev_a = __shfl_up_sync(0xffffffffu, a_val, offset);
        const double prev_y = __shfl_up_sync(0xffffffffu, y_val, offset);
        if (lane >= offset) {
            y_val = fma(a_val, prev_y, y_val);
            a_val = __dmul_rn(a_val, prev_a);
        }
    }
}

// Inclusive 32-lane affine scan for two coupled states (mu, m2) in RN64.
__device__ __forceinline__ void warp_affine_scan2_rn64(
    double& a_val,
    double& s1,
    double& s2,
    int lane
) {
    for (int offset = 1; offset < 32; offset <<= 1) {
        const double prev_a = __shfl_up_sync(0xffffffffu, a_val, offset);
        const double prev_s1 = __shfl_up_sync(0xffffffffu, s1, offset);
        const double prev_s2 = __shfl_up_sync(0xffffffffu, s2, offset);
        if (lane >= offset) {
            s1 = fma(a_val, prev_s1, s1);
            s2 = fma(a_val, prev_s2, s2);
            a_val = __dmul_rn(a_val, prev_a);
        }
    }
}

// Inclusive 32-lane affine scan for two nonnegative error bounds (em, ev) with
// upward directed rounding (__fma_ru / __dmul_ru).
__device__ __forceinline__ void warp_affine_scan2_ru64(
    double& a_val,
    double& e1,
    double& e2,
    int lane
) {
    for (int offset = 1; offset < 32; offset <<= 1) {
        const double prev_a = __shfl_up_sync(0xffffffffu, a_val, offset);
        const double prev_e1 = __shfl_up_sync(0xffffffffu, e1, offset);
        const double prev_e2 = __shfl_up_sync(0xffffffffu, e2, offset);
        if (lane >= offset) {
            e1 = __fma_ru(a_val, prev_e1, e1);
            e2 = __fma_ru(a_val, prev_e2, e2);
            a_val = __dmul_ru(a_val, prev_a);
        }
    }
}

// Helper: append one constant-answer segment [lo, hi) for group_id into the segment buffer.
__device__ __forceinline__ void emit_rle_segment(
    int group_id,
    int lo,
    int hi,
    int frame,
    RleSegment* __restrict__ seg_buf,
    int* __restrict__ seg_count,
    int seg_cap
) {
    if (lo >= hi) {
        return;
    }
    const int idx = atomicAdd(seg_count, 1);
    if (idx < seg_cap) {
        const unsigned long long key =
            ((unsigned long long)(unsigned int)group_id << 32) |
            (unsigned long long)(unsigned int)lo;
        seg_buf[idx] = RleSegment{key, lo, hi, frame};
    }
}

// Extract sort keys from RleSegment array for device-side argsort.
extern "C" __global__ void extract_segment_keys(
    const RleSegment* __restrict__ segs,
    int num_segs,
    unsigned long long* __restrict__ keys_out
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_segs) {
        keys_out[idx] = segs[idx].sort_key;
    }
}

// Fast parallel group-boundary finder + per-group maximal RLE merge for large segment counts
// (e.g., 64-window workloads with 50K-200K segments).
extern "C" __global__ void find_sorted_group_bounds(
    const RleSegment* __restrict__ segs,
    const long long* __restrict__ order,
    int num_segs,
    int num_groups,
    int* __restrict__ group_lo,
    int* __restrict__ group_hi
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_segs) {
        return;
    }
    const int grp = (int)(segs[order[idx]].sort_key >> 32);
    if (idx == 0) {
        group_lo[grp] = 0;
    } else {
        const int prev_grp = (int)(segs[order[idx - 1]].sort_key >> 32);
        if (prev_grp != grp) {
            group_hi[prev_grp] = idx;
            group_lo[grp] = idx;
        }
    }
    if (idx == num_segs - 1) {
        group_hi[grp] = num_segs;
    }
}

extern "C" __global__ void count_maximal_runs_per_group(
    const RleSegment* __restrict__ segs,
    const long long* __restrict__ order,
    const int* __restrict__ group_lo,
    const int* __restrict__ group_hi,
    int num_groups,
    int* __restrict__ group_run_counts
) {
    const int grp = blockIdx.x * blockDim.x + threadIdx.x;
    if (grp >= num_groups) {
        return;
    }
    const int lo = group_lo[grp];
    const int hi = group_hi[grp];
    if (lo >= hi) {
        group_run_counts[grp] = 0;
        return;
    }
    int count = 1;
    int prev_frame = segs[order[lo]].frame;
    for (int p = lo + 1; p < hi; ++p) {
        const int f = segs[order[p]].frame;
        if (f != prev_frame) {
            ++count;
            prev_frame = f;
        }
    }
    group_run_counts[grp] = count;
}

extern "C" __global__ void write_maximal_runs_per_group(
    const RleSegment* __restrict__ segs,
    const long long* __restrict__ order,
    const int* __restrict__ group_lo,
    const int* __restrict__ group_hi,
    const int* __restrict__ out_offsets,
    int num_groups,
    int* __restrict__ out_runs
) {
    const int grp = blockIdx.x * blockDim.x + threadIdx.x;
    if (grp >= num_groups) {
        return;
    }
    const int lo = group_lo[grp];
    const int hi = group_hi[grp];
    if (lo >= hi) {
        return;
    }
    int write_pos = out_offsets[grp];
    RleSegment cur = segs[order[lo]];
    for (int p = lo + 1; p < hi; ++p) {
        const RleSegment nxt = segs[order[p]];
        if (nxt.frame == cur.frame && nxt.lo == cur.hi) {
            cur.hi = nxt.hi;
        } else {
            out_runs[3 * write_pos + 0] = cur.lo;
            out_runs[3 * write_pos + 1] = cur.hi;
            out_runs[3 * write_pos + 2] = cur.frame;
            ++write_pos;
            cur = nxt;
        }
    }
    out_runs[3 * write_pos + 0] = cur.lo;
    out_runs[3 * write_pos + 1] = cur.hi;
    out_runs[3 * write_pos + 2] = cur.frame;
}

// Convert a dense (B, G, H) int32 answer array (row-major [b, i, k]) into maximal RLE segments.
extern "C" __global__ void dense_bgh_to_rle_starts(
    const int* __restrict__ dense,
    int B,
    int G,
    int H,
    unsigned long long* __restrict__ keys_out,
    int* __restrict__ frames_out,
    int* __restrict__ count_out,
    int cap
) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)B * G * H;
    if (idx >= total) {
        return;
    }
    const int k = (int)(idx % H);
    const long long bg = idx / H;
    const int i = (int)(bg % G);
    const int b = (int)(bg / G);
    const int val = dense[idx];
    if (i == 0 || val != dense[idx - H]) {
        const int pos = atomicAdd(count_out, 1);
        if (pos < cap) {
            const int grp = b * H + k;
            keys_out[pos] =
                ((unsigned long long)(unsigned int)grp << 32) |
                (unsigned long long)(unsigned int)i;
            frames_out[pos] = val;
        }
    }
}

extern "C" __global__ void build_rle_from_sorted_starts(
    const unsigned long long* __restrict__ keys,
    const int* __restrict__ frames,
    const long long* __restrict__ order,
    int num_starts,
    int G,
    int num_groups,
    int* __restrict__ out_runs,
    int* __restrict__ out_offsets
) {
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= num_starts) {
        return;
    }
    const unsigned long long key = keys[order[pos]];
    const int grp = (int)(key >> 32);
    const int lo = (int)(key & 0xffffffffULL);
    int hi = G;
    if (lo == 0) {
        out_offsets[grp] = pos;
    }
    if (pos + 1 < num_starts) {
        const unsigned long long next_key = keys[order[pos + 1]];
        if ((int)(next_key >> 32) == grp) {
            hi = (int)(next_key & 0xffffffffULL);
        }
    } else {
        out_offsets[num_groups] = num_starts;
    }
    out_runs[3 * pos + 0] = lo;
    out_runs[3 * pos + 1] = hi;
    out_runs[3 * pos + 2] = frames[order[pos]];
}
