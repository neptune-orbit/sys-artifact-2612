// ============================================================================
// ewma_shared.cu — Pure FP64 EWMA Parameter-Interval Sharing (C_fp64 & D_fp64)
//
// Provides two pure binary64 execution axes over the exact same divide-and-conquer
// interval tree:
//   1. C_fp64 (Parameter-Axis Serial):
//      Coarse endpoints, internal subdivision midpoints, and leaf grid points
//      all run sequential FMA FP64.
//   2. D_fp64 (Time-Parallel Interval Bounds + Sequential FMA FP64 Leaves):
//      Coarse endpoints (128 threads/trajectory) and internal subdivision
//      midpoints (32 threads/trajectory) use FP64 affine prefix scans ONLY to
//      certify conservative closed intervals [lo, hi] with strict margin
//      delta_{64,tp}. Uncertified intervals (including uncertified endpoints)
//      continue subdividing down to leaves, where EVERY surviving grid index
//      i in [lo, hi) is evaluated ONCE by exact sequential FMA FP64.
//
// Invariants guaranteed by construction:
//   - Pure IEEE-754 binary64 throughout all bounding, subdivision, and leaf stages.
//   - Every grid index i in [0, G) belongs to either a certified interval or
//     an evaluated sequential FMA FP64 leaf — never copied from an uncertified
//     time-parallel endpoint (eliminating the T = 1 counterexample by design).
// ============================================================================

#include "common.cuh"

// ----------------------------------------------------------------------------
// 1. Parameter-Axis Serial Endpoint Probing (C_fp64)
// ----------------------------------------------------------------------------

extern "C" __global__ void ewma_coarse_endpoints_serial_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    int G,
    const double* __restrict__ thresholds,
    int B,
    int stride,
    int num_tiles,
    const double* __restrict__ max_x_arr,
    EndpointResult* __restrict__ endpoints_out
) {
    const int job = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * (num_tiles + 1);
    if (job >= total) {
        return;
    }

    const int b = job / (num_tiles + 1);
    const int tile_idx = job % (num_tiles + 1);
    const int grid_idx = min(G - 1, tile_idx * stride);
    const double g = gains[grid_idx];
    const double a = 1.0 - g;

    const double* xb = x + (long long)b * T;
    const double h0 = thresholds[4 * b + 0];
    const double h1 = thresholds[4 * b + 1];
    const double h2 = thresholds[4 * b + 2];
    const double h3 = thresholds[4 * b + 3];

    EndpointResult ans[4];
    for (int k = 0; k < 4; ++k) {
        ans[k] = EndpointResult{0.0, 0.0, T, 0};
    }

    double y = 0.0;
    double peak = 0.0;
    int live_mask = 0xF;

    for (int t = 0; t < T && live_mask != 0; ++t) {
        y = ewma_step_fma64(g, a, xb[t], y);
        if (y > peak) {
            if ((live_mask & 1) && y > h0) {
                ans[0] = EndpointResult{peak, y, t, 0};
                live_mask ^= 1;
            }
            if ((live_mask & 2) && y > h1) {
                ans[1] = EndpointResult{peak, y, t, 0};
                live_mask ^= 2;
            }
            if ((live_mask & 4) && y > h2) {
                ans[2] = EndpointResult{peak, y, t, 0};
                live_mask ^= 4;
            }
            if ((live_mask & 8) && y > h3) {
                ans[3] = EndpointResult{peak, y, t, 0};
                live_mask ^= 8;
            }
            peak = y;
        }
    }

    if (live_mask & 1) ans[0].pre_peak = peak;
    if (live_mask & 2) ans[1].pre_peak = peak;
    if (live_mask & 4) ans[2].pre_peak = peak;
    if (live_mask & 8) ans[3].pre_peak = peak;

    for (int k = 0; k < 4; ++k) {
        endpoints_out[4 * job + k] = ans[k];
    }
}

// ----------------------------------------------------------------------------
// 2. Time-Parallel 128-Thread Coarse Endpoint Probing (D_fp64)
//    Used STRICTLY for conservative interval certification (never copied uncertified).
// ----------------------------------------------------------------------------

extern "C" __global__ void ewma_coarse_endpoints_tp128_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    int G,
    const double* __restrict__ thresholds,
    int B,
    int stride,
    int num_tiles,
    const double* __restrict__ max_x_arr,
    EndpointResult* __restrict__ endpoints_out
) {
    const int job = blockIdx.x;
    if (job >= B * (num_tiles + 1)) {
        return;
    }

    const int b = job / (num_tiles + 1);
    const int tile_idx = job % (num_tiles + 1);
    const int grid_idx = min(G - 1, tile_idx * stride);
    const int tid = threadIdx.x;  // 0..127

    const double g = gains[grid_idx];
    const double a = 1.0 - g;
    const double margin = ewma_fp64_margin(T, g, max_x_arr[b], /*is_time_parallel=*/true);
    const double* xb = x + (long long)b * T;

    const int chunk = (T + 127) >> 7;
    const int t_lo = tid * chunk;
    const int t_hi = min(T, t_lo + chunk);
    const int len = max(0, t_hi - t_lo);

    // Pass 1: zero-entry local recurrence and local peak.
    double y_loc = 0.0;
    double max_loc = 0.0;
    for (int t = t_lo; t < t_hi; ++t) {
        y_loc = ewma_step_fma64(g, a, xb[t], y_loc);
        if (y_loc > max_loc) {
            max_loc = y_loc;
        }
    }
    const double a_len = fast_pow_rn64(a, len);

    // Inclusive 128-thread affine scan in shared memory.
    __shared__ double sa[128];
    __shared__ double sy[128];
    sa[tid] = a_len;
    sy[tid] = y_loc;
    __syncthreads();

    for (int offset = 1; offset < 128; offset <<= 1) {
        double na = sa[tid];
        double ny = sy[tid];
        if (tid >= offset) {
            const double pa = sa[tid - offset];
            const double py = sy[tid - offset];
            ny = fma(na, py, ny);
            na = __dmul_rn(na, pa);
        }
        __syncthreads();
        sa[tid] = na;
        sy[tid] = ny;
        __syncthreads();
    }

    const double y_entry = (tid == 0) ? 0.0 : sy[tid - 1];
    // Convexity upper bound for the chunk peak: RU(y_entry + max_loc) >= max_{t in chunk} y_t.
    const double chunk_ub = __dadd_ru(y_entry, max_loc);

    const double h0 = thresholds[4 * b + 0];
    const double h1 = thresholds[4 * b + 1];
    const double h2 = thresholds[4 * b + 2];
    const double h3 = thresholds[4 * b + 3];
    const double h_min = fmin(fmin(h0, h1), fmin(h2, h3));
    const double padded_ub = __dadd_ru(chunk_ub, __dmul_ru(2.0, margin));
    const bool h_all_finite = isfinite(h0) && isfinite(h1) && isfinite(h2) && isfinite(h3);
    const bool skip_chunk = h_all_finite && isfinite(chunk_ub) && isfinite(margin) && isfinite(padded_ub) && (padded_ub < h_min);

    int hit[4] = {T, T, T, T};
    double pk_before[4] = {0.0, 0.0, 0.0, 0.0};
    double y_at_hit[4] = {0.0, 0.0, 0.0, 0.0};

    // Pass 2: replay only chunks not strictly excluded by RU(chunk_ub + 2*margin) < h_min.
    bool lane_ok = isfinite(y_loc) && isfinite(max_loc) && isfinite(y_entry) && isfinite(chunk_ub) && isfinite(margin) && h_all_finite;
    if (len > 0 && !skip_chunk) {
        double y = y_entry;
        double pk = 0.0;
        int live = 0xF;
        for (int t = t_lo; t < t_hi && live != 0; ++t) {
            y = ewma_step_fma64(g, a, xb[t], y);
            if (y > pk) {
                if ((live & 1) && y > h0) { hit[0] = t; pk_before[0] = pk; y_at_hit[0] = y; live ^= 1; }
                if ((live & 2) && y > h1) { hit[1] = t; pk_before[1] = pk; y_at_hit[1] = y; live ^= 2; }
                if ((live & 4) && y > h2) { hit[2] = t; pk_before[2] = pk; y_at_hit[2] = y; live ^= 4; }
                if ((live & 8) && y > h3) { hit[3] = t; pk_before[3] = pk; y_at_hit[3] = y; live ^= 8; }
                pk = y;
            }
        }
        if (!isfinite(y) || !isfinite(pk)) {
            lane_ok = false;
        }
        if (live & 1) pk_before[0] = pk;
        if (live & 2) pk_before[1] = pk;
        if (live & 4) pk_before[2] = pk;
        if (live & 8) pk_before[3] = pk;
    } else if (len > 0) {
        // Chunk safely below h_min - 2*margin; its conservative peak is chunk_ub.
        for (int k = 0; k < 4; ++k) {
            pk_before[k] = chunk_ub;
        }
    }

    // Reduce across 128 threads to find earliest hit and maximum peak prior to hit.
    __shared__ int s_hit[4][128];
    __shared__ double s_pk[4][128];
    __shared__ double s_yh[4][128];
    for (int k = 0; k < 4; ++k) {
        s_hit[k][tid] = hit[k];
        s_pk[k][tid] = pk_before[k];
        s_yh[k][tid] = y_at_hit[k];
    }
    const int any_bad = __syncthreads_or(!lane_ok);

    if (tid < 4) {
        const int k = tid;
        if (any_bad) {
            endpoints_out[4 * job + k] = EndpointResult{0.0, 0.0, -1, 1};
            return;
        }
        int best_t = T;
        int best_lane = 128;
        double best_yh = 0.0;
        for (int lane = 0; lane < 128; ++lane) {
            if (s_hit[k][lane] < best_t) {
                best_t = s_hit[k][lane];
                best_lane = lane;
                best_yh = s_yh[k][lane];
                break;  // Lanes are strictly ordered in time.
            }
        }
        double max_pk = 0.0;
        const int pk_limit = (best_lane < 128) ? (best_lane + 1) : 128;
        for (int lane = 0; lane < pk_limit; ++lane) {
            if (s_pk[k][lane] > max_pk) {
                max_pk = s_pk[k][lane];
            }
        }
        endpoints_out[4 * job + k] = EndpointResult{max_pk, best_yh, best_t, 1};
    }
}

// ----------------------------------------------------------------------------
// 3. Classify Coarse Half-Open Intervals [lo, hi) -> Certified RLE or Active Cell
// ----------------------------------------------------------------------------

extern "C" __global__ void ewma_classify_coarse_intervals(
    int B,
    int G,
    int T,
    int stride,
    int num_tiles,
    const double* __restrict__ gains,
    const double* __restrict__ thresholds,
    const double* __restrict__ max_x_arr,
    const EndpointResult* __restrict__ endpoints,
    IntervalCell* __restrict__ active_cells,
    int* __restrict__ active_count,
    int active_cap,
    RleSegment* __restrict__ seg_buf,
    int* __restrict__ seg_count,
    int seg_cap
) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= B * num_tiles * 4) {
        return;
    }

    const int b = q / (num_tiles * 4);
    const int tile = (q / 4) % num_tiles;
    const int k = q % 4;
    const int lo = tile * stride;
    const int hi = min(lo + stride, G);  // Half-open [lo, hi)

    const int ep_base = 4 * (b * (num_tiles + 1) + tile) + k;
    const EndpointResult left_ep = endpoints[ep_base];
    const EndpointResult right_ep = endpoints[ep_base + 4];

    if (is_interval_certified(left_ep, right_ep, T, gains[lo], thresholds[4 * b + k], max_x_arr[b])) {
        // Closed interval [lo, min(hi, G-1)] is certified under delta_64(g_lo) -> [lo, hi) is exact.
        emit_rle_segment(b * 4 + k, lo, hi, left_ep.frame, seg_buf, seg_count, seg_cap);
    } else {
        const int pos = atomicAdd(active_count, 1);
        if (pos < active_cap) {
            active_cells[pos] = IntervalCell{b, k, lo, hi, left_ep, right_ep};
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Internal Tree Subdivision — Parameter-Axis Serial (C_fp64)
// ----------------------------------------------------------------------------

extern "C" __global__ void ewma_subdivide_serial_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    int G,
    const double* __restrict__ thresholds,
    const double* __restrict__ max_x_arr,
    const IntervalCell* __restrict__ parents,
    const int* __restrict__ parent_count_ptr,
    int fanout,
    int child_step,
    EndpointResult* __restrict__ child_endpoints
) {
    const int n_parents = *parent_count_ptr;
    const int stride_ep = fanout + 1;
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_parents * stride_ep) {
        return;
    }

    const IntervalCell cell = parents[q / stride_ep];
    const int sub = q % stride_ep;
    const int closed_hi = min(cell.hi, G - 1);
    const int grid_idx = min(closed_hi, cell.lo + sub * child_step);

    if (sub == 0) {
        child_endpoints[q] = cell.left;
    } else if (grid_idx == closed_hi) {
        child_endpoints[q] = cell.right;
    } else {
        const double g = gains[grid_idx];
        const double hk = thresholds[4 * cell.b + cell.k];
        // Safe parent horizon cap (identical to ewma_subdivide_tp32_fp64):
        // if parent left endpoint clears hk by delta_64(g_lo), monotonicity guarantees
        // any g >= g_lo crosses no later than cell.left.frame.
        const double left_margin = ewma_fp64_margin(T, gains[cell.lo], max_x_arr[cell.b], cell.left.is_tp != 0);
        const double left_gap = __dsub_rd(cell.left.hit_val, hk);
        const bool left_after_ok = (cell.left.frame >= 0 && cell.left.frame < T) &&
                                   isfinite(left_margin) && isfinite(cell.left.hit_val) &&
                                   isfinite(hk) && isfinite(left_gap) && (left_gap > left_margin);
        const int T_eff = left_after_ok ? min(T, cell.left.frame + 1) : T;
        const double* xb = x + (long long)cell.b * T;
        const double a = 1.0 - g;
        double y = 0.0;
        double peak_before = 0.0;
        EndpointResult ep = EndpointResult{0.0, 0.0, -1, 0};
        bool hit = false;
        for (int t = 0; t < T_eff; ++t) {
            y = ewma_step_fma64(g, a, xb[t], y);
            if (y > hk) {
                ep = EndpointResult{peak_before, y, t, 0};
                hit = true;
                break;
            }
            if (y > peak_before) {
                peak_before = y;
            }
        }
        if (!hit && T_eff == T) {
            ep = EndpointResult{peak_before, 0.0, T, 0};
        }
        child_endpoints[q] = ep;
    }
}

// ----------------------------------------------------------------------------
// 5. Internal Tree Subdivision — Time-Parallel Warp Scan (D_fp64)
// ----------------------------------------------------------------------------

extern "C" __global__ void ewma_subdivide_tp32_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    int G,
    const double* __restrict__ thresholds,
    const double* __restrict__ max_x_arr,
    const IntervalCell* __restrict__ parents,
    const int* __restrict__ parent_count_ptr,
    int fanout,
    int child_step,
    EndpointResult* __restrict__ child_endpoints
) {
    const int n_parents = *parent_count_ptr;
    const int stride_ep = fanout + 1;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    for (int q = warp_id; q < n_parents * stride_ep; q += num_warps) {
        const IntervalCell cell = parents[q / stride_ep];
        const int sub = q % stride_ep;
        const int closed_hi = min(cell.hi, G - 1);
        const int grid_idx = min(closed_hi, cell.lo + sub * child_step);

        if (sub == 0) {
            if (lane == 0) child_endpoints[q] = cell.left;
            continue;
        }
        if (grid_idx == closed_hi) {
            if (lane == 0) child_endpoints[q] = cell.right;
            continue;
        }

        const double g = gains[grid_idx];
        const double a = 1.0 - g;
        const double hk = thresholds[4 * cell.b + cell.k];
        const double margin = ewma_fp64_margin(T, g, max_x_arr[cell.b], /*is_time_parallel=*/true);
        const double* xb = x + (long long)cell.b * T;

        // Safe horizon cap: if parent left endpoint clears threshold by delta_64(g_lo),
        // monotonicity guarantees any g >= g_lo crosses no later than cell.left.frame.
        const double left_margin = ewma_fp64_margin(T, gains[cell.lo], max_x_arr[cell.b], cell.left.is_tp != 0);
        const double left_gap = __dsub_rd(cell.left.hit_val, hk);
        const bool left_after_ok = (cell.left.frame >= 0 && cell.left.frame < T) &&
                                   isfinite(left_margin) && isfinite(cell.left.hit_val) &&
                                   isfinite(hk) && isfinite(left_gap) && (left_gap > left_margin);
        const int T_eff = left_after_ok ? min(T, cell.left.frame + 1) : T;
        const int chunk = max(1, (T_eff + 31) >> 5);
        const int t_lo = lane * chunk;
        const int t_hi = min(T_eff, t_lo + chunk);
        const int len = max(0, t_hi - t_lo);

        double y_loc = 0.0;
        double max_loc = 0.0;
        for (int t = t_lo; t < t_hi; ++t) {
            y_loc = ewma_step_fma64(g, a, xb[t], y_loc);
            if (y_loc > max_loc) {
                max_loc = y_loc;
            }
        }
        double a_scan = fast_pow_rn64(a, len);
        double y_scan = y_loc;
        warp_affine_scan1_rn64(a_scan, y_scan, lane);
        const double prev_y = __shfl_up_sync(0xffffffffu, y_scan, 1);
        const double y_entry = (lane == 0) ? 0.0 : prev_y;
        const double chunk_ub = __dadd_ru(y_entry, max_loc);
        const double padded_ub = __dadd_ru(chunk_ub, __dmul_ru(2.0, margin));
        const bool skip_chunk = isfinite(chunk_ub) && isfinite(margin) && isfinite(hk) && isfinite(padded_ub) && (padded_ub < hk);

        int local_hit = T;
        double local_pk = 0.0;
        double local_yh = 0.0;
        bool lane_ok = isfinite(y_loc) && isfinite(max_loc) && isfinite(y_entry) && isfinite(chunk_ub) && isfinite(margin) && isfinite(hk);

        if (len > 0 && !skip_chunk) {
            double y = y_entry;
            double pk = 0.0;
            for (int t = t_lo; t < t_hi; ++t) {
                y = ewma_step_fma64(g, a, xb[t], y);
                if (y > hk) {
                    local_hit = t;
                    local_pk = pk;
                    local_yh = y;
                    break;
                }
                if (y > pk) {
                    pk = y;
                }
            }
            if (!isfinite(y) || !isfinite(pk)) {
                lane_ok = false;
            }
            if (local_hit == T) {
                local_pk = pk;
            }
        } else if (len > 0) {
            local_pk = chunk_ub;
        }

        const unsigned hit_mask = __ballot_sync(0xffffffffu, local_hit < T);
        const bool warp_bad = (__any_sync(0xffffffffu, !lane_ok) != 0) || (hit_mask == 0 && T_eff < T);
        int best_t = T;
        int best_lane = 32;
        double best_yh = 0.0;
        if (hit_mask != 0) {
            best_lane = __ffs(hit_mask) - 1;
            best_t = __shfl_sync(0xffffffffu, local_hit, best_lane);
            best_yh = __shfl_sync(0xffffffffu, local_yh, best_lane);
        }

        double lane_pk = (lane <= best_lane) ? local_pk : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            lane_pk = fmax(lane_pk, __shfl_down_sync(0xffffffffu, lane_pk, offset));
        }
        if (lane == 0) {
            child_endpoints[q] = warp_bad ? EndpointResult{0.0, 0.0, -1, 1}
                                          : EndpointResult{lane_pk, best_yh, best_t, 1};
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Classify Subdivided Child Intervals -> Certified RLE or Next-Level Active Cell
// ----------------------------------------------------------------------------

extern "C" __global__ void ewma_classify_child_intervals(
    int G,
    int T,
    const double* __restrict__ gains,
    const double* __restrict__ thresholds,
    const double* __restrict__ max_x_arr,
    const IntervalCell* __restrict__ parents,
    const int* __restrict__ parent_count_ptr,
    const EndpointResult* __restrict__ child_endpoints,
    int fanout,
    int child_step,
    IntervalCell* __restrict__ next_cells,
    int* __restrict__ next_count,
    int next_cap,
    RleSegment* __restrict__ seg_buf,
    int* __restrict__ seg_count,
    int seg_cap
) {
    const int n_parents = *parent_count_ptr;
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_parents * fanout) {
        return;
    }

    const int p_idx = q / fanout;
    const int sub = q % fanout;
    const IntervalCell par = parents[p_idx];
    const int lo = par.lo + sub * child_step;
    const int hi = min(lo + child_step, par.hi);  // Half-open [lo, hi)
    if (lo >= hi) {
        return;
    }

    const int ep_base = p_idx * (fanout + 1) + sub;
    const EndpointResult left_ep = child_endpoints[ep_base];
    const EndpointResult right_ep = child_endpoints[ep_base + 1];

    if (is_interval_certified(left_ep, right_ep, T, gains[lo], thresholds[4 * par.b + par.k], max_x_arr[par.b])) {
        emit_rle_segment(par.b * 4 + par.k, lo, hi, left_ep.frame, seg_buf, seg_count, seg_cap);
    } else {
        const int pos = atomicAdd(next_count, 1);
        if (pos < next_cap) {
            next_cells[pos] = IntervalCell{par.b, par.k, lo, hi, left_ep, right_ep};
        }
    }
}

// ----------------------------------------------------------------------------
// 7. Exact Leaf Evaluation — Pure Sequential FMA FP64
//    Evaluates EVERY grid index i in [cell.lo, cell.hi) directly under C = FMA.
// ----------------------------------------------------------------------------

extern "C" __global__ void ewma_eval_leaves_seq_fma64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    const double* __restrict__ thresholds,
    const IntervalCell* __restrict__ leaves,
    const int* __restrict__ leaf_count_ptr,
    int leaf_width,
    int* __restrict__ leaf_answers
) {
    const int n_leaves = *leaf_count_ptr;
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_leaves * leaf_width) {
        return;
    }

    const IntervalCell cell = leaves[q / leaf_width];
    const int local_idx = q % leaf_width;
    const int grid_idx = cell.lo + local_idx;
    if (grid_idx >= cell.hi) {
        return;
    }

    leaf_answers[q] = ewma_first_passage_seq_fma64(
        x + (long long)cell.b * T,
        T,
        gains[grid_idx],
        thresholds[4 * cell.b + cell.k]
    );
}

// Emit compressed segments from each evaluated leaf [cell.lo, cell.hi).
extern "C" __global__ void ewma_emit_leaf_segments(
    const IntervalCell* __restrict__ leaves,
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

    const IntervalCell cell = leaves[leaf_idx];
    const int len = cell.hi - cell.lo;
    if (len <= 0) {
        return;
    }

    const int base = leaf_idx * leaf_width;
    const int grp = cell.b * 4 + cell.k;
    int run_lo = cell.lo;
    int run_frame = leaf_answers[base];

    for (int offset = 1; offset < len; ++offset) {
        const int f = leaf_answers[base + offset];
        if (f != run_frame) {
            emit_rle_segment(grp, run_lo, cell.lo + offset, run_frame, seg_buf, seg_count, seg_cap);
            run_lo = cell.lo + offset;
            run_frame = f;
        }
    }
    emit_rle_segment(grp, run_lo, cell.hi, run_frame, seg_buf, seg_count, seg_cap);
}

// Optional: materialize dense (B, G, H) output directly from sorted maximal RLE
// or directly from tree segments (for Table 6 paired Dense vs RLE benchmark).
extern "C" __global__ void ewma_fill_dense_from_segments(
    const RleSegment* __restrict__ segs,
    const int* __restrict__ seg_count_ptr,
    int G,
    int H,
    int* __restrict__ dense_out
) {
    const int seg_idx = blockIdx.x;
    const int n_segs = *seg_count_ptr;
    if (seg_idx >= n_segs) {
        return;
    }
    const RleSegment s = segs[seg_idx];
    const int grp = (int)(s.sort_key >> 32);
    const int b = grp / H;
    const int k = grp % H;
    const long long base = (long long)b * G * H + k;
    for (int i = s.lo + threadIdx.x; i < s.hi; i += blockDim.x) {
        dense_out[base + (long long)i * H] = s.frame;
    }
}

// Compute exact leaf frontier work W and span D for Figure 4(b) and §5.5–§5.7 (untimed diagnostic).
extern "C" __global__ void ewma_measure_leaf_work_span(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    const double* __restrict__ thresholds,
    const IntervalCell* __restrict__ leaves,
    const int* __restrict__ leaf_count_ptr,
    int leaf_width,
    unsigned long long* __restrict__ total_work_W,
    int* __restrict__ max_span_D,
    unsigned long long* __restrict__ total_leaf_jobs
) {
    const int n_leaves = *leaf_count_ptr;
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_leaves * leaf_width) {
        return;
    }
    const IntervalCell cell = leaves[q / leaf_width];
    const int grid_idx = cell.lo + (q % leaf_width);
    if (grid_idx >= cell.hi) {
        return;
    }
    const int frame = ewma_first_passage_seq_fma64(
        x + (long long)cell.b * T,
        T,
        gains[grid_idx],
        thresholds[4 * cell.b + cell.k]
    );
    const int visits = (frame < T) ? (frame + 1) : T;
    atomicAdd(total_work_W, (unsigned long long)visits);
    atomicMax(max_span_D, visits);
    atomicAdd(total_leaf_jobs, 1ULL);
}
