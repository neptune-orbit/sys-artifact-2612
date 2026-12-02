"""Untimed local reconstruction of Figure 4, including the actual time-parallel probe arithmetic."""

from pathlib import Path
import json
import argparse
import sys
from fractions import Fraction
import numpy as np
from numba import njit, prange

here = Path(__file__).resolve().parent
from study_paths import artifact_root, hourly_map

repo = artifact_root()
from endpoint_gaps import fma64, down_difference, margin, upward


@njit(fastmath=False)
def add_up(a, b):
    c = a + b
    v = c - a
    tail = (a - (c - v)) + (b - v)
    return np.nextafter(c, np.inf) if tail > 0 else c


@njit(fastmath=False)
def power(a, n):
    result = 1.0
    while n > 0:
        if n & 1:
            result *= a
        a *= a
        n >>= 1
    return result


@njit(fastmath=False)
def probe(x, gain, cap, lanes, threshold, minimum, pad, arr_a, arr_y, peaks):
    # Hillis-Steele affine scan in the same operand order as the CUDA kernels.
    decay = 1.0 - gain
    size = max(1, (cap + lanes - 1) // lanes)
    for lane in range(lanes):
        lo = lane * size
        hi = min(cap, lo + size)
        y = pk = 0.0
        for t in range(lo, hi):
            y = fma64(gain, x[t], decay * y)
            pk = max(pk, y)
        arr_a[lane] = power(decay, max(0, hi - lo))
        arr_y[lane], peaks[lane] = y, pk
    offset = 1
    while offset < lanes:
        for i in range(lanes - 1, offset - 1, -1):
            arr_y[i] = fma64(arr_a[i], arr_y[i - offset], arr_y[i])
            arr_a[i] = arr_a[i] * arr_a[i - offset]
        offset *= 2
    pre = 0.0
    for lane in range(lanes):
        lo, hi = lane * size, min(cap, (lane + 1) * size)
        if lo >= hi:
            break
        y = arr_y[lane - 1] if lane else 0.0
        bound = add_up(y, peaks[lane])
        if add_up(bound, 2.0 * pad) < minimum:
            pre = max(pre, bound)
        else:
            for t in range(lo, hi):
                y = fma64(gain, x[t], decay * y)
                if y > threshold:
                    return t, pre, y
                pre = max(pre, y)
    if cap < x.size:
        return -1, 0.0, 0.0
    return x.size, pre, 0.0


@njit(fastmath=False)
def visit(x, grid, base, h, hmin, tau):
    N, T = grid.size, x.size
    peakx = np.max(x)
    starts = np.arange(0, N, 1024, dtype=np.int64)
    f = np.empty(N, np.int64)
    pre, hit = np.empty(N), np.empty(N)
    aa, yy, pp = np.empty(128), np.empty(128), np.empty(128)
    # Logical cells, reported equal, equal but failed, unknown, unresolved,
    # reference-equal, leaf visits, covered slots with wrong accepted output.
    out = np.zeros((5, 8), np.int64)
    for offset in range(0, N + 1, 1024):
        i = min(N - 1, offset)
        f[i], pre[i], hit[i] = probe(x, grid[i], T, 128, h, hmin, margin(base[i], peakx), aa, yy, pp)
    for depth, w in enumerate((1024, 256, 64, 16, 4)):
        children = np.empty(4 * starts.size, np.int64)
        nc = 0
        for lo in starts:
            hi = min(lo + w, N - 1)
            pad = margin(base[lo], peakx)
            eq = f[lo] >= 0 and f[lo] == f[hi]
            eqref = tau[lo] == tau[hi]
            out[depth, 0] += 1
            out[depth, 1] += int(eq)
            out[depth, 3] += int(f[lo] < 0 or f[hi] < 0)
            out[depth, 5] += int(eqref)
            before = f[lo] == 0 or down_difference(h, pre[hi]) > pad
            after = f[lo] == T or down_difference(hit[lo], h) > pad
            if eq and before and after:
                for j in range(lo, hi + 1):
                    out[depth, 7] += int(tau[j] != f[lo])
                continue
            out[depth, 2] += int(eq)
            out[depth, 4] += 1
            if w == 4:
                for j in range(lo, min(N, lo + w)):
                    out[depth, 6] += min(T, tau[j] + 1)
            else:
                step = w // 4
                cap = f[lo] + 1 if 0 <= f[lo] < T and down_difference(hit[lo], h) > pad else T
                for j in range(4):
                    i = lo + j * step
                    children[nc] = i
                    nc += 1
                    if j:
                        f[i], pre[i], hit[i] = probe(
                            x, grid[i], cap, 32, h, h, margin(base[i], peakx), aa, yy, pp
                        )
        starts = children[:nc]
    return out


@njit(parallel=True, fastmath=False)
def compute(x, grid, base, th, r, off, repeated):
    groups = len(off) - 1
    counters = np.zeros((groups, 5, 8), np.int64)
    baselines = np.zeros(groups, np.int64)
    for j in prange(groups):
        b, k = j // 4, j % 4
        tau = np.empty(grid.size, np.int32)
        visits = 0
        for i in range(off[j], off[j + 1]):
            lo, hi, t = r[i]
            tau[lo:hi] = t
            visits += (hi - lo) * min(x.shape[1], t + 1)
        baselines[j] = visits
        counters[j] = visit(x[b], grid, base, th[b, k], th[b, k] if repeated else th[b, 0], tau)
    return counters, baselines


def main(destination):
    with np.load(repo / "data/cesnet26_1h_466x4096.npz") as a:
        x = a["bytes"]
    with np.load(hourly_map()) as d:
        r, off, arch = d["runs"], d["offsets"], d["gains"]
    data = json.loads((repo / "results/ewma_subnets.json").read_text())["datasets"][
        "1h_n_bytes_466x4096"
    ]
    mixed = data["frontier_width4"]
    rows = data["quantile_breakdown_N65536"]["rows"]
    th = np.ascontiguousarray(np.quantile(x, [0.5, 0.9, 0.99, 0.999], axis=1).T)
    from numba import get_num_threads, set_num_threads

    set_num_threads(min(get_num_threads(), 4))
    grid = arch
    bases = np.array([min(x.shape[1], upward(1 / Fraction(float(v)))) * 2.0**-44 for v in grid])
    published = []
    for repeated in (False, True):
        raw, baseline = compute(x, grid, bases, th, r, off, repeated)
        counts = raw.reshape(x.shape[0], 4, 5, 8).sum(axis=0)
        assert raw[:, :, -1].sum() == 0
        if not repeated:
            assert counts[:, :, 4].sum(axis=0).tolist() == mixed["level_cell_counts"]
            assert counts[:, 4, 6].sum() == mixed["W_frame_visits"]
            continue
        for i, row in enumerate(rows):
            total = int(baseline[i::4].sum())
            assert abs(total / (x.shape[0] * len(grid)) - row["mean_frames_visited"]) < 0.0051
            published.append(
                {
                    "quantile": row["quantile"],
                    "baseline_updates": total,
                    "root_equal_per_lane": int(counts[i, 0, 1]),
                    "root_equal_failed_per_lane": int(counts[i, 0, 2]),
                    "leaf_visits_per_lane": int(counts[i, -1, 6]),
                    "unresolved_leaves_per_lane": int(counts[i, -1, 4]),
                    "all_levels_margin_failures_per_lane": int(counts[i, :, 2].sum()),
                    "levels": counts[i].tolist(),
                    "A_ms_from_GPU_record": row["A_rle_ms"],
                    "D4_ms_from_GPU_record": row["D_fw4_ms"],
                }
            )
    result = {
        "accounting": "Untimed CPU replay, one logical threshold. Multiply leaf visits by four for the repeated lanes. GPU latency is from the recorded threshold sweep.",
        "widths": [1024, 256, 64, 16, 4],
        "level_columns": [
            "tested",
            "equal_endpoint_times",
            "equal_but_insufficient_gap",
            "unknown_endpoint",
            "unresolved",
            "equal_reference_times",
            "leaf_frame_visits",
            "incorrect_accepted_slots",
        ],
        "repeated_threshold": published,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("Replayed four thresholds, with complete accepted-region checks.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    main(ap.parse_args().output)
