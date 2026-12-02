"""Measure the Table 7(c) paired comparison on the 16,777,216-gain single-stream MAWI trace."""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from study_paths import artifact_root

ROOT = artifact_root()
os.environ.setdefault("CUPY_CACHE_DIR", str(ROOT / ".cupy_cache"))
sys.path.insert(0, str(ROOT / "src/py"))

import cupy as cp  # noqa: E402
from datasets import EXPECTED_GRID_SHA256, make_zscore_workload  # noqa: E402
from gpu_runners import ZScoreGpuEngine  # noqa: E402
from mawi_grid import load_mawi_grid  # noqa: E402
from selected_probe import install  # noqa: E402


def main(phase: Path, outfile: Path) -> None:
    """Interleave 10 AB/BA pairs between serial two-candidate and TP32 midpoint EWMA-Z."""
    phase.write_text("prepare_inputs", encoding="ascii")
    num_gains = 1 << 24
    host = make_zscore_workload("mawi", num_gains, data_dir=ROOT / "data")
    grid, digest = load_mawi_grid(ROOT)
    assert digest == EXPECTED_GRID_SHA256[num_gains]

    x, g, z = map(cp.asarray, (host["x"], grid, host["z_thresholds"]))
    horizon = host["T"]
    max_x = host["max_x"]
    sigma_floor = host["sigma_floor"]
    sample_seed = host["sample_seed"]
    start = host["monitor_from"]
    assert (horizon, start, sample_seed) == (9000, 64, True)
    assert list(host["z_thresholds"]) == [2.0, 3.0, 4.0, 5.0]

    engine = ZScoreGpuEngine()
    install(engine)
    args = (x, g, z, horizon, num_gains, max_x, sigma_floor, sample_seed, start)
    opts = {"num_coarse_bins": 16384, "splits": (8, 8)}
    modes = {"selected": ("serial", "corner"), "midpoint": ("tp32", "affine0")}

    phase.write_text("unpruned_sequential_reference", encoding="ascii")
    mu, m2, first = engine.compute_batched_seeds_gpu(x.reshape(1, -1), 1, horizon, sample_seed, start)
    ref = engine.run_batched_unpruned_oracle(
        x.reshape(1, -1), g, z, mu, m2, cp.asarray([sigma_floor]), 1, horizon, num_gains, first, start
    )
    runs, offsets = ref["runs"], ref["offsets"]
    assert len(runs) == 15 and len(offsets) == 5
    del ref, mu, m2
    cp.cuda.Stream.null.synchronize()

    def invoke(name: str) -> dict:
        axis, envelope = modes[name]
        cp.cuda.Stream.null.synchronize()
        start_time = time.perf_counter()
        result = engine.run_shared(*args, axis_mode=axis, envelope_mode=envelope, **opts)
        elapsed_ms = 1000.0 * (time.perf_counter() - start_time)
        assert np.array_equal(result["runs"], runs) and np.array_equal(result["offsets"], offsets)
        anatomy = result["pruning_anatomy"]
        assert anatomy["leaf_width"] == 16 and anatomy["num_coarse_bins_x4"] == 4 * 16384
        return {
            "host_ms": elapsed_ms,
            "stages_ms": result["stages_ms"],
            "level_counts": anatomy["level_unresolved_counts"],
            "leaf_width": anatomy["leaf_width"],
            "max_leaf_queries": anatomy["max_leaf_queries"],
            "all_kernel_frame_counter": anatomy["total_visited_frames"],
        }

    phase.write_text("warmup", encoding="ascii")
    for warmup_idx in range(2):
        order = ("selected", "midpoint") if warmup_idx == 0 else ("midpoint", "selected")
        for name in order:
            invoke(name)

    rows: list[dict] = []
    for pair_idx in range(10):
        order = ("selected", "midpoint") if pair_idx % 2 == 0 else ("midpoint", "selected")
        row: dict = {"order": list(order)}
        for name in order:
            phase.write_text(f"pair_{pair_idx + 1}_{name}", encoding="ascii")
            row[name] = invoke(name)
        rows.append(row)
        print(
            "pair",
            pair_idx + 1,
            *(f"{v} {row[v]['stages_ms']['total_ms']:.2f} ms" for v in modes),
            flush=True,
        )

    # Untimed diagnostic replay to record exact post-seed leaf frame visits per plan.
    phase.write_text("separate_leaf_counts", encoding="ascii")
    leaf_kernel = engine.k_leaf_eval
    work: dict[str, dict] = {}
    for name in modes:
        counters = cp.zeros(6, dtype=cp.uint64)
        node_batches: list[np.ndarray] = []

        def observe(grid_size, block_size, k_args):
            count = int(k_args[8].get()[0])
            node_batches.append(k_args[7][:count].get())
            return leaf_kernel(grid_size, block_size, (*k_args[:-1], counters))

        engine.k_leaf_eval = observe
        try:
            reported = invoke(name)
        finally:
            engine.k_leaf_eval = leaf_kernel

        nodes = np.concatenate(node_batches) if node_batches else np.empty((0, 3), np.int32)
        frames_sum = 0
        for lo, hi, k in nodes:
            selected_runs = runs[offsets[k] : offsets[k + 1]]
            lengths = np.maximum(
                0, np.minimum(hi, selected_runs[:, 1]) - np.maximum(lo, selected_runs[:, 0])
            )
            visited = np.maximum(0, np.minimum(horizon, selected_runs[:, 2] // 3 + 1) - start)
            frames_sum += int(np.dot(lengths.astype(np.int64), visited.astype(np.int64)))

        counted = counters.get()
        queries = int(np.sum(nodes[:, 1] - nodes[:, 0], dtype=np.int64))
        assert queries == int(counted[5]) and frames_sum == int(counted[4])
        assert len(nodes) == reported["level_counts"][-1]
        assert all(r[name]["level_counts"] == reported["level_counts"] for r in rows)
        work[name] = {
            "leaf_cells": len(nodes),
            "leaf_queries": queries,
            "leaf_frame_visits": frames_sum,
            "level_counts": reported["level_counts"],
        }

    event_series = {m: [r[m]["stages_ms"]["total_ms"] for r in rows] for m in modes}
    host_series = {m: [r[m]["host_ms"] for r in rows] for m in modes}
    med = statistics.median
    ratios = [a / b for a, b in zip(event_series["selected"], event_series["midpoint"], strict=True)]
    summary = {
        "event_ms": {m: med(xs) for m, xs in event_series.items()},
        "host_ms": {m: med(xs) for m, xs in host_series.items()},
        "selected_over_midpoint": med(event_series["selected"]) / med(event_series["midpoint"]),
        "paired_selected_over_midpoint": med(ratios),
        "paired_range": [min(ratios), max(ratios)],
        "paired_midpoint_over_selected": med([1.0 / x for x in ratios]),
        "midpoint_wins": sum(x > 1.0 for x in ratios),
        "selected_wins": sum(x < 1.0 for x in ratios),
    }
    payload = {
        "source": "MAWI wire-byte rate at 100 ms",
        "T": horizon,
        "G": num_gains,
        "K": 4,
        "bins": 16384,
        "stride": 1024,
        "splits": [8, 8],
        "leaf_width": 16,
        "sample_seed_frames": start,
        "thresholds": host["z_thresholds"].tolist(),
        "variance_floor": sigma_floor,
        "trace_max": max_x,
        "grid_sha256": digest,
        "trace_sha256": host["trace_sha256"],
        "reference": "unpruned sequential binary64 FMA",
        "reference_runs": runs.tolist(),
        "reference_offsets": offsets.tolist(),
        "methods": {
            "selected": "two sign-selected bounds per moment, serial",
            "midpoint": "center and radii, TP32",
        },
        "timing": (
            "Prepared resident input to full host RLE. CUDA event and outer host-clock "
            "recorded separately; setup, JIT, validation and diagnostic replay excluded from events."
        ),
        "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "cupy": cp.__version__,
        "output_differences": 0,
        "invalid_offsets": 0,
        "rounds": rows,
        "work": work,
        "summary": summary,
    }
    outfile.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")
    print("summary", summary, "work", work, flush=True)
    phase.write_text("complete", encoding="ascii")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
