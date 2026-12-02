// ============================================================================
// ewma_capped.cu — Full-Horizon Execution-Axis Crossover Kernels (Figure 3c)
//
// Compares parameter-axis sequential binary64 FMA (1 thread/gain) against
// 32-lane warp time-parallel prefix scan (1 warp/gain) under an explicit
// resident-block cap (`benchmarks/crossover.py`, §5.4 Figure 3c).
// ============================================================================

#include "common.cuh"

extern "C" __global__ void sweep_capped_serial_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    int M,
    const double* __restrict__ thresholds,
    int* __restrict__ out_4m
) {
    const double h0 = thresholds[0], h1 = thresholds[1], h2 = thresholds[2], h3 = thresholds[3];
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < M; i += stride) {
        const double g = gains[i];
        const double a = 1.0 - g;
        double y = 0.0;
        int live = 0xF;
        int ans[4] = {T, T, T, T};
        for (int t = 0; t < T && live != 0; ++t) {
            y = fma(g, x[t], __dmul_rn(a, y));
            if ((live & 1) && y > h0) { ans[0] = t; live ^= 1; }
            if ((live & 2) && y > h1) { ans[1] = t; live ^= 2; }
            if ((live & 4) && y > h2) { ans[2] = t; live ^= 4; }
            if ((live & 8) && y > h3) { ans[3] = t; live ^= 8; }
        }
        out_4m[4 * i + 0] = ans[0];
        out_4m[4 * i + 1] = ans[1];
        out_4m[4 * i + 2] = ans[2];
        out_4m[4 * i + 3] = ans[3];
    }
}

extern "C" __global__ void sweep_capped_tp32_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    int M,
    const double* __restrict__ thresholds,
    int* __restrict__ out_4m
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int chunk = max(1, (T + 31) >> 5);
    const int t_lo = lane * chunk;
    const int t_hi = min(T, t_lo + chunk);
    const int len = max(0, t_hi - t_lo);
    const double h0 = thresholds[0], h1 = thresholds[1], h2 = thresholds[2], h3 = thresholds[3];

    for (int i = warp_id; i < M; i += total_warps) {
        const double g = gains[i];
        const double a = 1.0 - g;
        double y_loc = 0.0;
        for (int t = t_lo; t < t_hi; ++t) {
            y_loc = fma(g, x[t], __dmul_rn(a, y_loc));
        }

        double a_scan = fast_pow_rn64(a, len);
        double s_y = y_loc;
        warp_affine_scan1_rn64(a_scan, s_y, lane);
        const double prev_y = __shfl_up_sync(0xffffffffu, s_y, 1);
        double y = (lane == 0) ? 0.0 : prev_y;

        int hit[4] = {T, T, T, T};
        int live = 0xF;
        for (int t = t_lo; t < t_hi && live != 0; ++t) {
            y = fma(g, x[t], __dmul_rn(a, y));
            if ((live & 1) && y > h0) { hit[0] = t; live ^= 1; }
            if ((live & 2) && y > h1) { hit[1] = t; live ^= 2; }
            if ((live & 4) && y > h2) { hit[2] = t; live ^= 4; }
            if ((live & 8) && y > h3) { hit[3] = t; live ^= 8; }
        }
        for (int k = 0; k < 4; ++k) {
            int mh = hit[k];
            for (int off = 16; off > 0; off >>= 1) mh = min(mh, __shfl_xor_sync(0xffffffffu, mh, off));
            if (lane == 0) out_4m[4LL * i + k] = mh;
        }
    }
}
