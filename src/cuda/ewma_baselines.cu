// ============================================================================
// ewma_baselines.cu — Unshared Parameter-Axis Binary64 EWMA Baseline (Plan A)
//
// Evaluates one thread per (stream b, gain g) under the IEEE-754 binary64 FMA
// contract (§2.4, Eq. 3; §2.5, Eq. 5) with early exit once all four quantile thresholds
// have crossed, followed by device-side maximal-RLE compression in common.cuh.
// Used across Table 3, Table 4, Table 6, Figure 3, and Figure 4.
// ============================================================================

#include "common.cuh"

extern "C" __global__ void ewma_baseline_serial_fp64(
    const double* __restrict__ x,
    int T,
    const double* __restrict__ gains,
    int G,
    const double* __restrict__ thresholds,
    int B,
    int* __restrict__ dense_out
) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)B * G;
    if (id >= total) {
        return;
    }

    const int b = (int)(id / G);
    const int gid = (int)(id % G);
    const double g = gains[gid];
    const double a = 1.0 - g;
    const double* xb = x + (long long)b * T;

    const double h0 = thresholds[4 * b + 0];
    const double h1 = thresholds[4 * b + 1];
    const double h2 = thresholds[4 * b + 2];
    const double h3 = thresholds[4 * b + 3];

    double y = 0.0;
    int ans0 = T;
    int ans1 = T;
    int ans2 = T;
    int ans3 = T;
    int live = 0xF;

    for (int t = 0; t < T && live != 0; ++t) {
        y = ewma_step_fma64(g, a, xb[t], y);
        if ((live & 1) && y > h0) { ans0 = t; live ^= 1; }
        if ((live & 2) && y > h1) { ans1 = t; live ^= 2; }
        if ((live & 4) && y > h2) { ans2 = t; live ^= 4; }
        if ((live & 8) && y > h3) { ans3 = t; live ^= 8; }
    }

    const long long out_base = 4LL * id;
    dense_out[out_base + 0] = ans0;
    dense_out[out_base + 1] = ans1;
    dense_out[out_base + 2] = ans2;
    dense_out[out_base + 3] = ans3;
}
