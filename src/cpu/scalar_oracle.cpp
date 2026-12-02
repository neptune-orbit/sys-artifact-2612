// ============================================================================
// scalar_oracle.cpp — Pointwise Binary64 FMA Reference Implementation (§2)
//
// CMake target: paper_reference (built from src/cpu/CMakeLists.txt with
// -ffp-contract=off on GCC/Clang or /fp:precise on MSVC).
//
// Evaluates one-sided EWMA (§2.5, Eq. 5) and two-moment EWMA-Z (§2.5, Eq. 6–8)
// first-passage queries (§2.2, Eq. 1; §2.4, Eq. 3) via IEEE-754 binary64 FMA:
//   EWMA:    y  = std::fma(g, x[t], (1.0 - g) * y)
//   EWMA-Z:  mu = std::fma(g, x[t], (1.0 - g) * mu)
//            m2 = std::fma(g, x[t] * x[t], (1.0 - g) * m2)
// No SIMD intrinsics and no cross-parameter interval sharing.
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <omp.h>

#ifdef _MSC_VER
#define API_EXPORT extern "C" __declspec(dllexport)
#else
#define API_EXPORT extern "C"
#endif

API_EXPORT int ewma_scalar_fma64_oracle_runs(
    int B,
    const double* x,
    int T,
    const double* gains,
    int G,
    const double* thresholds,
    int* store,
    int cap,
    int* offsets,
    int num_threads
) {
    omp_set_num_threads(num_threads);
    int overflow = 0;

    for (int b = 0; b < B; ++b) {
        const double* xb = x + static_cast<size_t>(b) * T;
        const double hb[4] = {
            thresholds[4 * b + 0],
            thresholds[4 * b + 1],
            thresholds[4 * b + 2],
            thresholds[4 * b + 3],
        };
        std::vector<int> ans(static_cast<size_t>(G) * 4, T);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < G; ++i) {
            const double g = gains[i];
            const double a = 1.0 - g;
            double y = 0.0;
            int hit[4] = {T, T, T, T};
            int remaining = 4;

            for (int t = 0; t < T; ++t) {
                const double ay = a * y;
                y = std::fma(g, xb[t], ay);
                for (int k = 0; k < 4; ++k) {
                    if (hit[k] == T && y > hb[k]) {
                        hit[k] = t;
                        --remaining;
                    }
                }
                if (remaining == 0) {
                    break;
                }
            }
            for (int k = 0; k < 4; ++k) {
                ans[static_cast<size_t>(k) * G + i] = hit[k];
            }
        }

        int* dst = store + static_cast<size_t>(b) * cap * 3;
        int* off = offsets + static_cast<size_t>(b) * 5;
        int n = 0;
        for (int k = 0; k < 4; ++k) {
            off[k] = n;
            const int* col = ans.data() + static_cast<size_t>(k) * G;
            int run_start = 0;
            int cur_val = col[0];
            for (int i = 1; i < G; ++i) {
                if (col[i] != cur_val) {
                    if (n >= cap) {
                        overflow = 1;
                        break;
                    }
                    dst[3 * n + 0] = run_start;
                    dst[3 * n + 1] = i;
                    dst[3 * n + 2] = cur_val;
                    ++n;
                    run_start = i;
                    cur_val = col[i];
                }
            }
            if (n >= cap) {
                overflow = 1;
                break;
            }
            dst[3 * n + 0] = run_start;
            dst[3 * n + 1] = G;
            dst[3 * n + 2] = cur_val;
            ++n;
        }
        off[4] = n;
    }

    return overflow ? -1 : 0;
}

API_EXPORT int zscore_scalar_fma64_oracle_runs(
    const double* x,
    int T,
    const double* gains,
    int G,
    const double* z_thresholds,
    double sigma_floor,
    int sample_seed,
    int monitor_from,
    int* store,
    int cap,
    int* offsets,
    int num_threads
) {
    omp_set_num_threads(num_threads);

    double init_mu = x[0];
    double init_m2 = x[0] * x[0];
    int start_frame = 0;
    if (sample_seed != 0) {
        double sum_x = 0.0;
        double sum_xx = 0.0;
        for (int i = 0; i < monitor_from; ++i) {
            sum_x += x[i];
            sum_xx = std::fma(x[i], x[i], sum_xx);
        }
        init_mu = sum_x / static_cast<double>(monitor_from);
        init_m2 = sum_xx / static_cast<double>(monitor_from);
        start_frame = monitor_from;
    }

    const double z2[4] = {
        z_thresholds[0] * z_thresholds[0],
        z_thresholds[1] * z_thresholds[1],
        z_thresholds[2] * z_thresholds[2],
        z_thresholds[3] * z_thresholds[3],
    };

    std::vector<int> ans(static_cast<size_t>(G) * 4, 3 * T);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < G; ++i) {
        const double g = gains[i];
        const double a = 1.0 - g;
        double mu = init_mu;
        double m2 = init_m2;
        int hit[4] = {3 * T, 3 * T, 3 * T, 3 * T};
        int remaining = 4;

        for (int t = start_frame; t < T; ++t) {
            const double xt = x[t];
            const double xx = xt * xt;
            mu = std::fma(g, xt, a * mu);
            m2 = std::fma(g, xx, a * m2);
            if (t < monitor_from) {
                continue;
            }
            const double var = std::fmax(sigma_floor, m2 - mu * mu);
            const double diff = xt - mu;
            const double diff2 = diff * diff;
            for (int k = 0; k < 4; ++k) {
                if (hit[k] == 3 * T && diff2 > z2[k] * var) {
                    hit[k] = 3 * t + 1;
                    --remaining;
                }
            }
            if (remaining == 0) {
                break;
            }
        }
        for (int k = 0; k < 4; ++k) {
            ans[static_cast<size_t>(k) * G + i] = hit[k];
        }
    }

    int n = 0;
    for (int k = 0; k < 4; ++k) {
        offsets[k] = n;
        const int* col = ans.data() + static_cast<size_t>(k) * G;
        int run_start = 0;
        int cur_val = col[0];
        for (int i = 1; i < G; ++i) {
            if (col[i] != cur_val) {
                if (n >= cap) {
                    return -1;
                }
                store[3 * n + 0] = run_start;
                store[3 * n + 1] = i;
                store[3 * n + 2] = cur_val;
                ++n;
                run_start = i;
                cur_val = col[i];
            }
        }
        if (n >= cap) {
            return -1;
        }
        store[3 * n + 0] = run_start;
        store[3 * n + 1] = G;
        store[3 * n + 2] = cur_val;
        ++n;
    }
    offsets[4] = n;
    return 0;
}
