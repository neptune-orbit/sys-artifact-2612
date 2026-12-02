"""Untimed CPU analysis of the parameter-axis interval decisions on hourly CESNET bytes.

Run with Python, NumPy and Numba. The input, gain bits, thresholds and output
reference are those of the matched-workspace experiment. This script reads
that experiment's files and writes a new JSON at the explicitly supplied path.
"""
import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from numba import njit, types
from numba.extending import intrinsic

from study_paths import HERE, artifact_root, hourly_map


@intrinsic
def fma64(context, a, b, c):
    if (a, b, c) != (types.float64,) * 3:
        return None

    def emit(ctx, builder, signature, operands):
        return builder.fma(*operands)

    return types.float64(a, b, c), emit


@njit(fastmath=False)
def replay_endpoints(x, gains, thresholds):
    batch, length = x.shape
    count = thresholds.shape[1]
    shape = (batch, count, len(gains))
    frame = np.full(shape, length, np.int32)
    pre = np.zeros(shape)
    hit = np.zeros(shape)
    for b in range(batch):
        for i, g in enumerate(gains):
            decay = 1.0 - g
            y = peak = 0.0
            k = 0
            for t in range(length):
                y = fma64(g, x[b, t], decay * y)
                if y > peak:
                    while k < count and y > thresholds[b, k]:
                        frame[b, k, i] = t
                        pre[b, k, i] = peak
                        hit[b, k, i] = y
                        k += 1
                    peak = y
                    if k == count:
                        break
            for j in range(k, count):
                pre[b, j, i] = peak
    return frame, pre, hit


@njit
def down_difference(a, b):
    # Error-free TwoSum of a and -b. Round down only when RN rounded up.
    z = a - b
    v = z - a
    rem = (a - (z - v)) + (-b - v)
    return np.nextafter(z, -np.inf) if rem < 0.0 else z


@njit
def margin(base, maximum):
    # 1 + maximum is exact for the integer bytes and their binary unit changes.
    h = 1.0 + maximum
    p = base * h
    return np.nextafter(p, np.inf) if fma64(base, h, -p) > 0.0 else p


@njit
def examine(b, k, lo, hi, endpoints, thresholds, prefix_max, bases):
    frames, pre, hit = endpoints
    n = len(b)
    tmax = prefix_max.shape[1]
    equal = np.zeros(n, np.bool_)
    resolved = np.zeros(n, np.bool_)
    limited = np.zeros(n, np.bool_)
    later_peak = np.zeros(n, np.bool_)
    gap = np.zeros(n)
    delta = np.zeros(n)
    for j in range(n):
        stream, lane, left, right = b[j], k[j], lo[j], hi[j]
        t = frames[stream, lane, left]
        if t != frames[stream, lane, right]:
            continue
        equal[j] = True
        h = thresholds[stream, lane]
        before = np.inf if t == 0 else down_difference(h, pre[stream, lane, right])
        after = np.inf if t == tmax else down_difference(hit[stream, lane, left], h)
        gap[j] = min(before, after)
        maximum = prefix_max[stream, -1]
        prefix = prefix_max[stream, min(t, tmax - 1)]
        later_peak[j] = t != tmax and prefix < maximum
        delta[j] = margin(bases[left], maximum)
        resolved[j] = gap[j] > delta[j]
        # Retain the same horizon H and change only R in the comparison.
        limited[j] = gap[j] > margin(bases[left], prefix)
    return equal, resolved, limited, later_peak, gap, delta


def upward(value):
    rounded = float(value)
    return np.nextafter(rounded, np.inf) if rounded < value else rounded


def distribution(values):
    if not len(values):
        return {}
    return dict(zip(("min", "p01", "p50", "p99", "max"),
                    np.quantile(values, [0, .01, .5, .99, 1]).tolist()))


def archived_frames(runs, offsets, positions, batch, count):
    out = np.empty((batch, count, len(positions)), np.int32)
    for b in range(batch):
        for k in range(count):
            j = b * count + k
            r = runs[offsets[j]:offsets[j + 1]]
            out[b, k] = r[np.searchsorted(r[:, 1], positions, side="right"), 2]
    return out


@njit
def new_probe_work(b, k, left, slots, child_slots, endpoints, thresholds, prefix, bases):
    # The two outer probes are inherited. New interior probes stop at their
    # first hit, or at the parent's justified horizon if that is shorter.
    frames, _, hit = endpoints
    tmax = prefix.shape[1]
    total = 0
    for row in range(len(b)):
        stream, lane, lo = b[row], k[row], left[row]
        left_t = frames[stream, lane, lo]
        cap = tmax
        if left_t < tmax:
            gap = down_difference(hit[stream, lane, lo], thresholds[stream, lane])
            if gap > margin(bases[lo], prefix[stream, -1]):
                cap = left_t + 1
        for i in range(lo + child_slots, lo + slots, child_slots):
            t = frames[stream, lane, i]
            if cap < tmax and t >= cap:
                raise ValueError("Parent horizon excluded the interior first hit")
            total += min(t + 1, cap)
    return total


def visit_tree(endpoints, thresholds, prefix, bases, widths, grid_size):
    frame = endpoints[0]
    batch, count, positions = frame.shape
    leaf = widths[-1]
    b, k, tile = np.indices((batch, count, grid_size // widths[0])).reshape(3, -1)
    lo = tile * (widths[0] // leaf)
    root_frames = frame[:, :, ::widths[0] // leaf].max(axis=1)
    probe_count = root_frames.size
    visits = int(np.minimum(prefix.shape[1], root_frames + 1).sum(dtype=np.int64))
    levels, frontiers = [], []
    for depth, width in enumerate(widths):
        slots = width // leaf
        hi = lo + slots  # final slot holds the gain at N-1, not N
        equal, ok, short, later, gap, delta = examine(
            b, k, lo, hi, endpoints, thresholds, prefix, bases)
        n_finite = equal & (frame[b, k, lo] < prefix.shape[1])
        unresolved = ~ok
        levels.append({
            "width": width, "tested_cells": len(b), "new_scalar_probes": probe_count,
            "scalar_probe_frame_visits": visits, "resolved": int(ok.sum()),
            "unresolved": int(unresolved.sum()), "equal_endpoint_frames": int(equal.sum()),
            "finite_common_frame": int(n_finite.sum()), "maximum_strictly_after_common_hit": int(later.sum()),
            "equal_frames_zero_gap": int(np.sum(equal & (gap == 0))),
            "equal_frames_positive_gap_at_most_margin": int(np.sum(equal & (gap > 0) & ~ok)),
            "changed_by_using_maximum_through_common_frame": int(np.sum(short != ok)),
            "gap_over_full_margin_on_equal_frames": distribution(gap[equal] / delta[equal]),
            "full_margin_on_equal_frames_in_input_units": distribution(delta[equal]),
            "by_threshold": [
                {"tested": int(np.sum(k == i)), "equal": int(np.sum((k == i) & equal)),
                 "resolved": int(np.sum((k == i) & ok))} for i in range(count)]})
        frontiers.append(np.sort(((b[unresolved] * count + k[unresolved]) * positions + lo[unresolved])))
        if depth + 1 < len(widths):
            child_slots = widths[depth + 1] // leaf
            fanout = slots // child_slots
            visits = int(new_probe_work(b[unresolved], k[unresolved], lo[unresolved], slots, child_slots,
                                        endpoints, thresholds, prefix, bases))
            probe_count = int(unresolved.sum()) * (fanout - 1)
            lo = (lo[unresolved, None] + child_slots * np.arange(fanout)).ravel()
            b = np.repeat(b[unresolved], fanout)
            k = np.repeat(k[unresolved], fanout)
    return levels, frontiers


def main(destination):
    path = artifact_root() / "data/cesnet26_1h_466x4096.npz"
    with np.load(path, allow_pickle=False) as data:
        raw = data["bytes"]
        entity_ids = data["entity_ids"]
    with np.load(hourly_map(), allow_pickle=False) as data:
        grid, runs, offsets = data["gains"], data["runs"], data["offsets"]
        np.testing.assert_array_equal(entity_ids, data["entity_ids"])
    paired = json.loads((HERE / "table3_measurements.json").read_text(encoding="utf8"))
    raw_config = paired["configuration"]
    config = {k:raw_config[k] for k in ("B","T","K","stride","fanout","leaf_width")}
    config["N"] = raw_config["G"]
    n, t, count = config["N"], config["T"], config["K"]
    widths = [config["stride"]]
    while widths[-1] > config["leaf_width"]:
        widths.append(max(config["leaf_width"], widths[-1] // config["fanout"]))
    assert raw.shape == (config["B"], t) and len(grid) == n
    assert np.isfinite(raw).all() and raw.min() >= 0 and raw.max() < 2 ** 50
    assert np.array_equal(raw, np.floor(raw))
    positions = np.minimum(np.arange(0, n + 1, widths[-1]), n - 1)
    sampled = grid[positions]
    # The 2^-46 factor is exact; compute the CUDA upward reciprocal independently.
    bases = np.array([min(t, upward(1 / Fraction(float(g)))) * 2.0 ** -46 for g in sampled])
    expected = archived_frames(runs, offsets, positions, len(raw), count)
    probs = [.50, .90, .99, .999]
    h_bytes = np.ascontiguousarray(np.quantile(raw, probs, axis=1).T)
    full_peaks = raw.max(axis=1)
    result = {"configuration": config, "gains_checked_per_stream": len(positions),
              "endpoint_frame_comparisons_per_unit": int(expected.size), "quantiles": probs,
              "peak_bytes_per_stream": distribution(full_peaks), "units": {}}
    for name, divisor in (("bytes", 1), ("KiB", 1024), ("MiB", 1048576)):
        x = np.ascontiguousarray(raw / divisor)
        thresholds = np.ascontiguousarray(np.quantile(x, probs, axis=1).T)
        np.testing.assert_array_equal(thresholds, h_bytes / divisor)
        prefix = np.maximum.accumulate(x, axis=1)
        ep = replay_endpoints(x, sampled, thresholds)
        np.testing.assert_array_equal(ep[0], expected)
        levels, cells = visit_tree(ep, thresholds, prefix, bases, widths, n)
        if name == "bytes":
            byte_cells = cells
            assert [len(c) for c in cells] == paired["work_counts"]["endpoints"]["unresolved_by_level"]
        different = [int(np.setxor1d(a, b, assume_unique=True).size) for a, b in zip(cells, byte_cells, strict=True)]
        factor = (divisor + full_peaks) / (1.0 + full_peaks)
        result["units"][name] = {
            "divisor": divisor, "endpoint_frame_mismatches_against_archived_bytes": 0,
            "unresolved_cell_symmetric_difference_from_bytes_by_level": different,
            "required_leaf_queries": len(cells[-1]) * widths[-1],
            "real_margin_in_bytes_relative_to_byte_formula": distribution(factor),
            "streams_with_margin_factor_above_two": int(np.sum(factor > 2)),
            "levels": levels}
        print(name, [(v["tested_cells"], v["unresolved"]) for v in levels], different, flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
