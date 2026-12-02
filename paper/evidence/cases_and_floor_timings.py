"""Reconstruct the displayed coarse-grid gap, five-frame example and EWMA-Z timings."""
import argparse
import json
import statistics
import struct
from fractions import Fraction
from pathlib import Path

import numpy as np

from study_paths import HERE, artifact_root, hourly_map


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def sensitivity_case():
    with np.load(hourly_map(), allow_pickle=False) as data:
        gains = data["gains"]
        idx = 4 * int(np.flatnonzero(data["entity_ids"] == "85")[0]) + 1
        runs = data["runs"][data["offsets"][idx]:data["offsets"][idx + 1]]
    n = 1024
    coarse = np.rint(np.linspace(0, len(gains) - 1, n)).astype(np.int64)
    frames = runs[np.searchsorted(runs[:, 1], coarse, side="right"), 2]
    middle = runs[runs[:, 2] == 1970]
    if len(middle) != 1 or 1970 in frames:
        raise ValueError("The cited hour must occupy one run and be absent from the coarse output")
    start, stop, hour = map(int, middle[0])
    j = int(np.searchsorted(coarse, start))
    lo, hi = map(int, coarse[j-1:j+1])
    assert lo < start < stop <= hi
    visible = []
    for a, b, f in runs[(runs[:, 1] > lo) & (runs[:, 0] <= hi)]:
        visible.append([max(lo, int(a)), min(hi, int(b) - 1), int(f)])
    cohort = read_json(HERE / "analysis.json")["one_finite_1024"]
    selected = next(r for r in cohort if r["subnet"] == "85" and r["lo"] == start)
    assert len(cohort) == 36 and selected["threshold_index"] == 1
    assert visible == [[lo, lo, 4096], [start, stop - 1, hour], [stop, hi, 1156]]
    z = read_json(HERE / "source_checks.json")["subnet_30_zscore_example"]
    early = next(s for s in z["true_interior_rle_slices"] if s["true_first_crossing_frame"] == 909)
    sampled = coarse[(coarse >= early["grid_lo"]) & (coarse < early["grid_hi_excl"])]
    deltas = [c["signed_hours_vs_finite"] for c in cohort]
    return {
        "subnet": "85", "quantile": .90, "grid_size": len(gains), "coarse_grid_size": n,
        "coarse_indices": [lo, hi], "coarse_gains": gains[[lo, hi]].tolist(),
        "coarse_frames": frames[j-1:j+1].tolist(), "no_alert": 4096,
        "runs_in_gap_inclusive_indices": visible, "missed_run_half_open": [start, stop],
        "missed_gain_endpoints": gains[[start, stop - 1]].tolist(), "missed_points": stop - start,
        "missed_hour": hour, "hours_later_than_finite_neighbor": hour - int(frames[j]),
        "one_finite_neighbor_cases": len(cohort), "median_hours": statistics.median(deltas),
        "p90_hours": float(np.quantile(deltas, .9)), "maximum_hours": max(deltas),
        "subnet_30_coarse_indices_within_early_run": sampled.tolist()}


def floor_timings():
    results = artifact_root() / "results"
    floor_file = "zscore_subnets.json"
    stream_file = "zscore_single_stream.json"
    floors = read_json(results / floor_file)["cesnet_zscore_floors"]
    streams = read_json(results / stream_file)["rows"]
    keys = [
        ("Unpruned FMA", "unpruned_oracle_fma", None),
        ("ZA", "ZA_rle", "ZA_fp64"), ("ZE256", "ZE256_rle", "ZE256_fp64"),
        ("BoxIA-Ser", "BoxIA_serial", "BoxIA_all_serial_rle"),
        ("BoxIA-TP32", "BoxIA_tp32", "BoxIA_all_tp32_rle"),
        ("CornerIA-Ser", "CornerIA_serial", "CornerIA_all_serial_rle"),
        ("ZG-Ser", "ZG_serial", "ZG_serial_rle"), ("ZG-TP32", "ZG_tp32", "ZG_tp32_rle")]
    cols = {}
    for name, case, floor in (
        ("hourly_fixed", "1h_n_bytes_466x4096", "fixed_1e_6"),
        ("hourly_relative", "1h_n_bytes_466x4096", "relative_0p02_mean_sq"),
        ("ten_min_fixed", "10m_n_bytes_460x4096", "fixed_1e_6")):
        run = floors[case]["per_floor_N65536"][floor]
        times = {}
        for label, multi, _ in keys:
            m = run["methods"][multi]
            if multi == "unpruned_oracle_fma":
                times[label] = m["total_ms"]  # one reference evaluation
            else:
                assert m["diffs_vs_unpruned_oracle"] == 0
                times[label] = m["timing"]["median_ms"]
        cols[name] = {
            "source": floor_file, "dataset": case, "floor": floor, "ms": times,
            "ZA_over_ZG_serial": times["ZA"] / times["ZG-Ser"],
            "excluded": run["eq12_analytic_pruning"]}
    for name in ("mawi", "power"):
        record, = [r for r in streams if r["source"] == name and r["G"] == 2**24]
        times = {}
        for label, _, single in keys:
            if single is None:
                times[label] = None
            else:
                method = record["methods"][single]
                times[label] = method.get("timing", method)["median_ms"]
        cols[name] = {"source": stream_file, "gains": record["G"], "ms": times}
    return cols


def five_frames():
    data = read_json(HERE / "analysis.json")["strict5"]
    x = list(map(float.fromhex, data["input"]))
    gains = list(map(float.fromhex, data["gains"]))
    h = float.fromhex(data["threshold"])
    binary = lambda value: struct.pack(">d", value).hex()
    first = []
    for gain in gains:
        a = 1.0 - gain
        y = 0.0
        times = []
        for t, sample in enumerate(x):
            carry = float(a * y)
            y = float(Fraction(gain) * Fraction(sample) + Fraction(carry))
            if y > h: times.append(t)
        first.append(times[0] if times else len(x))
    assert first == data["times"] == [5, 4, 5]
    return {"input_words": [binary(v) for v in x], "gain_words": [binary(v) for v in gains],
            "threshold_word": binary(h), "first_frames": first}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    data = {"figure1": sensitivity_case(), "table5": five_frames(), "table7": floor_timings()}
    if opts.output:
        opts.output.parent.mkdir(parents=True, exist_ok=True)
        opts.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    elif data != read_json(HERE / "cases_and_floor_timings.json"):
        raise ValueError("Stored examples or floor timings differ from their source records")
    c, f = data["figure1"], data["table7"]["hourly_fixed"]
    print(f"Subnet {c['subnet']}: {c['missed_points']} grid settings at hour {c['missed_hour']}. "
          f"Hourly fixed-floor ZA / ZG = {f['ZA_over_ZG_serial']:.2f}x.")
