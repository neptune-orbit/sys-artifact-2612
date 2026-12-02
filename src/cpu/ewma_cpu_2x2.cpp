// ============================================================================
// ewma_cpu_2x2.cpp — Multi-Core CPU Binary64 EWMA Engines (Table 4: CPU-A, CPU-C)
//
// Both engines operate under IEEE-754 binary64 FMA (-ffp-contract=off on
// GCC/Clang, /fp:precise on MSVC) and emit compressed maximal-RLE output:
//   CPU-A (cpu_A_noshare_serial_runs):
//     Unshared parameter-axis 4-wide AVX2 FMA scan with early exit across all
//     four thresholds.
//   CPU-C (cpu_C_share_serial_runs):
//     Shared parameter-axis interval tree (Proposition 3.2) using 4-wide AVX2
//     FMA endpoint probes, 5-way interior subdivision, and exact sequential
//     FMA leaf evaluation.
// Non-x86 hosts (such as ARM64 / Apple Silicon) automatically compile the
// scalar std::fma fallback paths when __AVX2__ is not defined.
// ============================================================================

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <omp.h>

#ifdef _MSC_VER
#include <intrin.h>
#define API_EXPORT extern "C" __declspec(dllexport)
static inline int ctz32(int mask) {
    unsigned long idx = 0;
    _BitScanForward(&idx, static_cast<unsigned long>(mask));
    return static_cast<int>(idx);
}
#else
#define API_EXPORT extern "C"
static inline int ctz32(int mask) { return __builtin_ctz(mask); }
#endif

using std::max;
using std::min;
using std::vector;

struct CpuRunSeg {
    int lo;
    int hi;
    int frame;
};

struct CpuEndpoint {
    double pre_peak;
    double hit_val;
    int frame;
    bool is_tp;
};

static inline double cpu_ru(double v) {
    return std::isfinite(v) ? std::nextafter(v, INFINITY) : NAN;
}

static inline double cpu_rd(double v) {
    return std::isfinite(v) ? std::nextafter(v, -INFINITY) : NAN;
}

static inline double cpu_ewma_margin(int T, double g_lo, double max_x, bool is_tp) {
    if (!(T >= 1 && T <= 32768 && g_lo > 0.0 && g_lo < 1.0 && std::isfinite(g_lo) && std::isfinite(max_x))) {
        return NAN;
    }
    const double inv_g_ub = (g_lo <= 0x1p-15) ? static_cast<double>(T) : cpu_ru(1.0 / g_lo);
    const double horizon = min(static_cast<double>(T), inv_g_ub);
    const double coeff = is_tp ? 0x1p-44 : 0x1p-46;
    const double one_p_r = cpu_ru(1.0 + max_x);
    return cpu_ru(cpu_ru(coeff * horizon) * one_p_r);
}

static inline int cpu_first_seq_fma64(
    const double* x, int T, double g, double threshold
) {
    const double a = 1.0 - g;
    double y = 0.0;
    for (int t = 0; t < T; ++t) {
        y = std::fma(g, x[t], a * y);
        if (y > threshold) {
            return t;
        }
    }
    return T;
}

static inline CpuEndpoint cpu_probe_seq_fma64(
    const double* x, int T, double g, double threshold
) {
    const double a = 1.0 - g;
    double y = 0.0;
    double peak = 0.0;
    for (int t = 0; t < T; ++t) {
        y = std::fma(g, x[t], a * y);
        if (y > threshold) {
            return CpuEndpoint{peak, y, t, false};
        }
        if (y > peak) {
            peak = y;
        }
    }
    return CpuEndpoint{peak, 0.0, T, false};
}

// 4-wide AVX2 sequential FMA FP64 probe across 4 parameter gains and all 4
// thresholds in a SINGLE pass over x[0..T). Bit-for-bit identical to scalar
// cpu_probe_seq_fma64 under strict IEEE-754 binary64 FMA semantics.
static inline void cpu_probe_seq_fma64_avx4_all4(
    const double* x,
    int T,
    const double g4[4],
    int rem,
    const double* h,
    double max_x,
    CpuEndpoint out_ep[4][4]
) {
    (void)max_x;
#if defined(__AVX2__)
    alignas(32) double vg[4];
    alignas(32) double va[4];
    for (int l = 0; l < 4; ++l) {
        vg[l] = g4[l];
        va[l] = 1.0 - g4[l];
        for (int k = 0; k < 4; ++k) {
            out_ep[l][k] = CpuEndpoint{0.0, 0.0, T, false};
        }
    }

    const __m256d Gv = _mm256_load_pd(vg);
    const __m256d Av = _mm256_load_pd(va);
    const __m256d H0 = _mm256_set1_pd(h[0]);
    const __m256d H1 = _mm256_set1_pd(h[1]);
    const __m256d H2 = _mm256_set1_pd(h[2]);
    const __m256d H3 = _mm256_set1_pd(h[3]);

    __m256d Y = _mm256_setzero_pd();
    __m256d Peak = _mm256_setzero_pd();

    const int allm = (1 << rem) - 1;
    int m0 = allm, m1 = allm, m2 = allm, m3 = allm;

    for (int t = 0; t < T && (m0 | m1 | m2 | m3); ++t) {
        const __m256d X = _mm256_set1_pd(x[t]);
        Y = _mm256_fmadd_pd(Gv, X, _mm256_mul_pd(Av, Y));

        const int c0 = m0 ? (_mm256_movemask_pd(_mm256_cmp_pd(Y, H0, _CMP_GT_OQ)) & m0) : 0;
        const int c1 = m1 ? (_mm256_movemask_pd(_mm256_cmp_pd(Y, H1, _CMP_GT_OQ)) & m1) : 0;
        const int c2 = m2 ? (_mm256_movemask_pd(_mm256_cmp_pd(Y, H2, _CMP_GT_OQ)) & m2) : 0;
        const int c3 = m3 ? (_mm256_movemask_pd(_mm256_cmp_pd(Y, H3, _CMP_GT_OQ)) & m3) : 0;

        if (c0 | c1 | c2 | c3) {
            alignas(32) double yv[4];
            alignas(32) double pv[4];
            _mm256_store_pd(yv, Y);
            _mm256_store_pd(pv, Peak);

            auto record = [&](int c, int k) {
                while (c) {
                    const int l = ctz32(c);
                    out_ep[l][k] = CpuEndpoint{pv[l], yv[l], t, false};
                    c &= c - 1;
                }
            };
            if (c0) { m0 ^= c0; record(c0, 0); }
            if (c1) { m1 ^= c1; record(c1, 1); }
            if (c2) { m2 ^= c2; record(c2, 2); }
            if (c3) { m3 ^= c3; record(c3, 3); }
        }
        Peak = _mm256_max_pd(Peak, Y);
    }

    if (m0 | m1 | m2 | m3) {
        alignas(32) double pv[4];
        _mm256_store_pd(pv, Peak);
        const int rem_masks[4] = {m0, m1, m2, m3};
        for (int k = 0; k < 4; ++k) {
            int c = rem_masks[k];
            while (c) {
                const int l = ctz32(c);
                out_ep[l][k] = CpuEndpoint{pv[l], 0.0, T, false};
                c &= c - 1;
            }
        }
    }
#else
    for (int l = 0; l < rem; ++l) {
        const double g = g4[l];
        const double a = 1.0 - g;
        double y = 0.0;
        double peak = 0.0;
        int live = 0xF;
        for (int k = 0; k < 4; ++k) {
            out_ep[l][k] = CpuEndpoint{0.0, 0.0, T, false};
        }
        for (int t = 0; t < T && live != 0; ++t) {
            y = std::fma(g, x[t], a * y);
            for (int k = 0; k < 4; ++k) {
                if ((live & (1 << k)) && y > h[k]) {
                    out_ep[l][k] = CpuEndpoint{peak, y, t, false};
                    live ^= (1 << k);
                }
            }
            if (y > peak) peak = y;
        }
        for (int k = 0; k < 4; ++k) {
            if (live & (1 << k)) {
                out_ep[l][k] = CpuEndpoint{peak, 0.0, T, false};
            }
        }
    }
#endif
}

// 4-wide AVX2 sequential FMA FP64 probe across 4 interior split points for a
// single threshold (used by CPU-C 5-way interval refinement).
static inline void cpu_probe_seq_fma64_avx4_one(
    const double* x,
    int T,
    const double g4[4],
    double threshold,
    double max_x,
    CpuEndpoint out_ep[4]
) {
    (void)max_x;
#if defined(__AVX2__)
    alignas(32) double vg[4];
    alignas(32) double va[4];
    for (int l = 0; l < 4; ++l) {
        vg[l] = g4[l];
        va[l] = 1.0 - g4[l];
        out_ep[l] = CpuEndpoint{0.0, 0.0, T, false};
    }

    const __m256d Gv = _mm256_load_pd(vg);
    const __m256d Av = _mm256_load_pd(va);
    const __m256d H = _mm256_set1_pd(threshold);
    __m256d Y = _mm256_setzero_pd();
    __m256d Peak = _mm256_setzero_pd();

    int live = 0xF;
    for (int t = 0; t < T && live != 0; ++t) {
        const __m256d X = _mm256_set1_pd(x[t]);
        Y = _mm256_fmadd_pd(Gv, X, _mm256_mul_pd(Av, Y));
        int c = _mm256_movemask_pd(_mm256_cmp_pd(Y, H, _CMP_GT_OQ)) & live;
        if (c) {
            alignas(32) double yv[4];
            alignas(32) double pv[4];
            _mm256_store_pd(yv, Y);
            _mm256_store_pd(pv, Peak);
            live ^= c;
            while (c) {
                const int l = ctz32(c);
                out_ep[l] = CpuEndpoint{pv[l], yv[l], t, false};
                c &= c - 1;
            }
        }
        Peak = _mm256_max_pd(Peak, Y);
    }

    if (live) {
        alignas(32) double pv[4];
        _mm256_store_pd(pv, Peak);
        while (live) {
            const int l = ctz32(live);
            out_ep[l] = CpuEndpoint{pv[l], 0.0, T, false};
            live &= live - 1;
        }
    }
#else
    for (int l = 0; l < 4; ++l) {
        out_ep[l] = cpu_probe_seq_fma64(x, T, g4[l], threshold);
    }
#endif
}

// 4-wide AVX2 exact sequential FMA FP64 leaf evaluator for EVERY index in [lo, hi).
// Bit-for-bit identical to scalar cpu_first_seq_fma64 on every gain index.
static inline void cpu_eval_leaf_avx4_fma64(
    const double* x,
    int T,
    const double* gains,
    int G,
    int lo,
    int hi,
    double threshold,
    vector<CpuRunSeg>& out_segs
) {
#if defined(__AVX2__)
    const __m256d H = _mm256_set1_pd(threshold);
    int run_lo = lo;
    int run_val = -1;

    for (int gid = lo; gid < hi; gid += 4) {
        const int rem = min(4, hi - gid);
        alignas(32) double vg[4];
        alignas(32) double va[4];
        for (int l = 0; l < 4; ++l) {
            const double gv = gains[min(gid + l, G - 1)];
            vg[l] = gv;
            va[l] = 1.0 - gv;
        }
        const __m256d Gv = _mm256_load_pd(vg);
        const __m256d Av = _mm256_load_pd(va);
        __m256d Y = _mm256_setzero_pd();

        int ans[4] = {T, T, T, T};
        int live = (1 << rem) - 1;
        for (int t = 0; t < T && live != 0; ++t) {
            const __m256d X = _mm256_set1_pd(x[t]);
            Y = _mm256_fmadd_pd(Gv, X, _mm256_mul_pd(Av, Y));
            int c = _mm256_movemask_pd(_mm256_cmp_pd(Y, H, _CMP_GT_OQ)) & live;
            if (c) {
                live ^= c;
                while (c) {
                    const int l = ctz32(c);
                    ans[l] = t;
                    c &= c - 1;
                }
            }
        }

        for (int l = 0; l < rem; ++l) {
            const int idx = gid + l;
            if (ans[l] != run_val) {
                if (run_val >= 0) {
                    out_segs.push_back(CpuRunSeg{run_lo, idx, run_val});
                }
                run_lo = idx;
                run_val = ans[l];
            }
        }
    }
    if (run_val >= 0) {
        out_segs.push_back(CpuRunSeg{run_lo, hi, run_val});
    }
#else
    int run_lo = lo;
    int run_val = cpu_first_seq_fma64(x, T, gains[lo], threshold);
    for (int i = lo + 1; i < hi; ++i) {
        const int v = cpu_first_seq_fma64(x, T, gains[i], threshold);
        if (v != run_val) {
            out_segs.push_back(CpuRunSeg{run_lo, i, run_val});
            run_lo = i;
            run_val = v;
        }
    }
    out_segs.push_back(CpuRunSeg{run_lo, hi, run_val});
#endif
}

static inline void merge_segments_to_output(
    const vector<vector<CpuRunSeg>>& per_block,
    int num_blocks,
    int B,
    int cap,
    int* store,
    int* offsets
) {
    for (int b = 0; b < B; ++b) {
        int* runs = store + static_cast<size_t>(b) * 3 * cap;
        int* off = offsets + 5 * b;
        int n = 0;
        for (int k = 0; k < 4; ++k) {
            off[k] = n;
            for (int bi = 0; bi < num_blocks; ++bi) {
                const auto& vec = per_block[(static_cast<size_t>(b) * num_blocks + bi) * 4 + k];
                for (const auto& s : vec) {
                    if (n > off[k] && runs[3 * (n - 1) + 2] == s.frame && runs[3 * (n - 1) + 1] == s.lo) {
                        runs[3 * (n - 1) + 1] = s.hi;
                    } else {
                        runs[3 * n + 0] = s.lo;
                        runs[3 * n + 1] = s.hi;
                        runs[3 * n + 2] = s.frame;
                        ++n;
                    }
                }
            }
        }
        off[4] = n;
    }
}

static inline bool cpu_certified(
    const CpuEndpoint& l,
    const CpuEndpoint& r,
    int T,
    double g_lo,
    double threshold,
    double max_x
) {
    if (l.frame < 0 || l.frame > T || l.frame != r.frame) {
        return false;
    }
    const double margin_L = cpu_ewma_margin(T, g_lo, max_x, l.is_tp || r.is_tp);
    if (!(std::isfinite(margin_L) && std::isfinite(threshold) && std::isfinite(r.pre_peak))) {
        return false;
    }
    bool before_ok = (l.frame == 0);
    if (!before_ok) {
        const double before_gap = cpu_rd(threshold - r.pre_peak);
        before_ok = std::isfinite(before_gap) && (before_gap > margin_L);
    }
    bool after_ok = (l.frame == T);
    if (!after_ok) {
        const double after_gap = cpu_rd(l.hit_val - threshold);
        after_ok = std::isfinite(l.hit_val) && std::isfinite(after_gap) && (after_gap > margin_L);
    }
    return before_ok && after_ok;
}

// Recursive pure-FP64 interval solver for one tile [lo, hi) and threshold k.
static void cpu_solve_interval_rec(
    const double* x,
    int T,
    const double* gains,
    int G,
    double threshold,
    double max_x,
    int lo,
    int hi,
    const CpuEndpoint& left_ep,
    const CpuEndpoint& right_ep,
    int leaf_width,
    vector<CpuRunSeg>& out_segs
) {
    if (lo >= hi) {
        return;
    }
    if (cpu_certified(left_ep, right_ep, T, gains[lo], threshold, max_x)) {
        out_segs.push_back(CpuRunSeg{lo, hi, left_ep.frame});
        return;
    }
    if (hi - lo <= leaf_width) {
        // Exact leaf evaluation: 4-wide AVX2 sequential FMA FP64 on EVERY index in [lo, hi).
        cpu_eval_leaf_avx4_fma64(x, T, gains, G, lo, hi, threshold, out_segs);
        return;
    }

    // Parameter-axis CPU-C refinement: pack 4 interior split points into one
    // 4-wide AVX2 sequential FMA pass (5-way interval split per recursion step).
    const int len = hi - lo;
    if (len >= 5) {
        const int pts[6] = {
            lo,
            lo + len / 5,
            lo + (2 * len) / 5,
            lo + (3 * len) / 5,
            lo + (4 * len) / 5,
            hi,
        };
        const double g4[4] = {
            gains[pts[1]], gains[pts[2]], gains[pts[3]], gains[pts[4]]
        };
        CpuEndpoint mid_eps[4];
        cpu_probe_seq_fma64_avx4_one(x, T, g4, threshold, max_x, mid_eps);
        const CpuEndpoint all_eps[6] = {
            left_ep, mid_eps[0], mid_eps[1], mid_eps[2], mid_eps[3], right_ep
        };
        for (int s = 0; s < 5; ++s) {
            cpu_solve_interval_rec(
                x, T, gains, G, threshold, max_x, pts[s], pts[s + 1],
                all_eps[s], all_eps[s + 1], leaf_width, out_segs
            );
        }
        return;
    }

    const int mid = lo + len / 2;
    const CpuEndpoint mid_ep = cpu_probe_seq_fma64(x, T, gains[mid], threshold);
    cpu_solve_interval_rec(
        x, T, gains, G, threshold, max_x, lo, mid, left_ep, mid_ep, leaf_width, out_segs
    );
    cpu_solve_interval_rec(
        x, T, gains, G, threshold, max_x, mid, hi, mid_ep, right_ep, leaf_width, out_segs
    );
}

API_EXPORT int cpu_A_noshare_serial_runs(
    int B, const double* x, int T, const double* gains, int G,
    const double* thresholds, int* store, int cap, int* offsets
) {
    constexpr int BLOCK_G = 4096;
    const int num_blocks = (G + BLOCK_G - 1) / BLOCK_G;
    vector<vector<CpuRunSeg>> segs(static_cast<size_t>(B) * num_blocks * 4);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int job = 0; job < B * num_blocks; ++job) {
        const int b = job / num_blocks;
        const int bi = job % num_blocks;
        const int lo = bi * BLOCK_G;
        const int hi = min(G, lo + BLOCK_G);
        const double* xb = x + static_cast<size_t>(b) * T;
        const double* hb = thresholds + 4 * b;

        int cur_val[4] = {-1, -1, -1, -1};
        int cur_lo[4] = {lo, lo, lo, lo};

#if defined(__AVX2__)
        const __m256d H0 = _mm256_set1_pd(hb[0]);
        const __m256d H1 = _mm256_set1_pd(hb[1]);
        const __m256d H2 = _mm256_set1_pd(hb[2]);
        const __m256d H3 = _mm256_set1_pd(hb[3]);

        for (int gid = lo; gid < hi; gid += 4) {
            const int rem = min(4, hi - gid);
            alignas(32) double vg[4];
            alignas(32) double va[4];
            for (int l = 0; l < 4; ++l) {
                const double gv = gains[min(gid + l, G - 1)];
                vg[l] = gv;
                va[l] = 1.0 - gv;
            }
            const __m256d Gv = _mm256_load_pd(vg);
            const __m256d Av = _mm256_load_pd(va);
            __m256d Y = _mm256_setzero_pd();

            int ans[4][4];
            for (int l = 0; l < 4; ++l) {
                for (int k = 0; k < 4; ++k) {
                    ans[l][k] = T;
                }
            }
            const int allm = (1 << rem) - 1;
            int m0 = allm, m1 = allm, m2 = allm, m3 = allm;

            for (int t = 0; t < T && (m0 | m1 | m2 | m3); ++t) {
                const __m256d X = _mm256_set1_pd(xb[t]);
                Y = _mm256_fmadd_pd(Gv, X, _mm256_mul_pd(Av, Y));
                if (m0) {
                    int c = _mm256_movemask_pd(_mm256_cmp_pd(Y, H0, _CMP_GT_OQ)) & m0;
                    m0 ^= c;
                    while (c) { const int l = ctz32(c); ans[l][0] = t; c &= c - 1; }
                }
                if (m1) {
                    int c = _mm256_movemask_pd(_mm256_cmp_pd(Y, H1, _CMP_GT_OQ)) & m1;
                    m1 ^= c;
                    while (c) { const int l = ctz32(c); ans[l][1] = t; c &= c - 1; }
                }
                if (m2) {
                    int c = _mm256_movemask_pd(_mm256_cmp_pd(Y, H2, _CMP_GT_OQ)) & m2;
                    m2 ^= c;
                    while (c) { const int l = ctz32(c); ans[l][2] = t; c &= c - 1; }
                }
                if (m3) {
                    int c = _mm256_movemask_pd(_mm256_cmp_pd(Y, H3, _CMP_GT_OQ)) & m3;
                    m3 ^= c;
                    while (c) { const int l = ctz32(c); ans[l][3] = t; c &= c - 1; }
                }
            }

            for (int l = 0; l < rem; ++l) {
                const int idx = gid + l;
                for (int k = 0; k < 4; ++k) {
                    if (ans[l][k] != cur_val[k]) {
                        if (cur_val[k] >= 0) {
                            segs[static_cast<size_t>(job) * 4 + k].push_back(
                                CpuRunSeg{cur_lo[k], idx, cur_val[k]}
                            );
                        }
                        cur_lo[k] = idx;
                        cur_val[k] = ans[l][k];
                    }
                }
            }
        }
#else
        for (int gid = lo; gid < hi; ++gid) {
            const double g = gains[gid];
            const double a = 1.0 - g;
            double y = 0.0;
            int hit[4] = {T, T, T, T};
            int live = 0xF;
            for (int t = 0; t < T && live != 0; ++t) {
                y = std::fma(g, xb[t], a * y);
                for (int k = 0; k < 4; ++k) {
                    if ((live & (1 << k)) && y > hb[k]) {
                        hit[k] = t;
                        live ^= (1 << k);
                    }
                }
            }
            for (int k = 0; k < 4; ++k) {
                if (hit[k] != cur_val[k]) {
                    if (cur_val[k] >= 0) {
                        segs[static_cast<size_t>(job) * 4 + k].push_back(
                            CpuRunSeg{cur_lo[k], gid, cur_val[k]}
                        );
                    }
                    cur_lo[k] = gid;
                    cur_val[k] = hit[k];
                }
            }
        }
#endif
        for (int k = 0; k < 4; ++k) {
            if (cur_val[k] >= 0) {
                segs[static_cast<size_t>(job) * 4 + k].push_back(
                    CpuRunSeg{cur_lo[k], hi, cur_val[k]}
                );
            }
        }
    }

    merge_segments_to_output(segs, num_blocks, B, cap, store, offsets);
    return 0;
}

API_EXPORT int cpu_C_share_serial_runs(
    int B, const double* x, int T, const double* gains, int G,
    const double* thresholds, int stride, int leaf_width,
    int* store, int cap, int* offsets
) {
    const int num_tiles = (G + stride - 1) / stride;
    vector<double> max_x(B, 0.0);
    for (int b = 0; b < B; ++b) {
        const double* xb = x + static_cast<size_t>(b) * T;
        double mx = 0.0;
        for (int t = 0; t < T; ++t) mx = max(mx, xb[t]);
        max_x[b] = mx;
    }

    const int num_eps = num_tiles + 1;
    vector<CpuEndpoint> coarse_eps(static_cast<size_t>(B) * num_eps * 4);
    // Parameter-axis CPU-C coarse endpoints: group 4 adjacent coarse gains
    // into one 4-wide AVX2 vector and evaluate all 4 thresholds in ONE pass
    // over xb[0..T) — matching CPU-A's 4-wide AVX2 + single-pass symmetry.
    const int num_groups = (num_eps + 3) / 4;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int job = 0; job < B * num_groups; ++job) {
        const int b = job / num_groups;
        const int grp = job % num_groups;
        const int tj0 = grp * 4;
        const int rem = min(4, num_eps - tj0);
        const double* xb = x + static_cast<size_t>(b) * T;
        const double* hb = thresholds + 4 * b;

        double g4[4];
        for (int l = 0; l < 4; ++l) {
            const int tj = min(tj0 + l, num_tiles);
            const int gid = min(G - 1, tj * stride);
            g4[l] = gains[gid];
        }
        CpuEndpoint ep4x4[4][4];
        cpu_probe_seq_fma64_avx4_all4(xb, T, g4, rem, hb, max_x[b], ep4x4);
        for (int l = 0; l < rem; ++l) {
            const size_t dst_base = (static_cast<size_t>(b) * num_eps + (tj0 + l)) * 4;
            for (int k = 0; k < 4; ++k) {
                coarse_eps[dst_base + k] = ep4x4[l][k];
            }
        }
    }

    vector<vector<CpuRunSeg>> segs(static_cast<size_t>(B) * num_tiles * 4);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int job = 0; job < B * num_tiles * 4; ++job) {
        const int b = job / (num_tiles * 4);
        const int tile = (job / 4) % num_tiles;
        const int k = job % 4;
        const int lo = tile * stride;
        const int hi = min(G, lo + stride);
        const size_t ep_base = (static_cast<size_t>(b) * (num_tiles + 1) + tile) * 4 + k;
        cpu_solve_interval_rec(
            x + static_cast<size_t>(b) * T,
            T,
            gains,
            G,
            thresholds[4 * b + k],
            max_x[b],
            lo,
            hi,
            coarse_eps[ep_base],
            coarse_eps[ep_base + 4],
            leaf_width,
            segs[job]
        );
    }

    merge_segments_to_output(segs, num_tiles, B, cap, store, offsets);
    return 0;
}

// ============================================================================
