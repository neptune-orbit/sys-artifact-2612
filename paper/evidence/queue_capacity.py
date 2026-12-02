"""Verify dynamic queue expansion and peak CuPy device memory on a final-frame spike (§5.1)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from study_paths import artifact_root

ART = artifact_root()
os.environ.setdefault("CUPY_CACHE_DIR", str(ART / ".cupy_cache"))
sys.path.insert(0, str(ART / "src/py"))

import cupy as cp  # noqa: E402
from gpu_runners import EwmaGpuEngine  # noqa: E402


def load_archived_grid() -> np.ndarray:
    with np.load(ART / "paper/figure_source/hourly_bytes_rle.npz", allow_pickle=False) as source:
        return source["gains"].copy()


def measure_queue_pressure(phase: Path) -> dict:
    """Run 4,095 zeros followed by 1 across 466 streams and observe dynamic queue doubling."""
    batch, horizon, num_gains, num_thresh = 466, 4096, 65536, 4
    stride, fanout, leaf_width = 1024, 4, 64
    thresholds = np.array([0.0, 2.0**-60, 2.0**-59, 2.0**-58])
    gains = load_archived_grid()
    assert len(gains) == num_gains and thresholds[-1] < gains.min()

    x = np.zeros((batch, horizon))
    x[:, -1] = 1.0
    h = np.ascontiguousarray(np.broadcast_to(thresholds, (batch, num_thresh)))
    mx = np.ones(batch)
    engine = EwmaGpuEngine()

    phase.write_text("warm_small", encoding="ascii")
    warm_args = tuple(cp.asarray(a) for a in (x[:1, -64:], gains[:256], h[:1], mx[:1]))
    engine.run_shared(
        *warm_args,
        1,
        64,
        256,
        axis_mode="serial",
        stride=64,
        fanout=4,
        leaf_width=16,
        cell_cap=64,
        seg_cap=2048,
    )
    del warm_args
    cp.cuda.Stream.null.synchronize()

    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    tracked = {"peak_live_bytes": 0, "peak_pool_bytes": 0, "large_allocations": []}

    def tracking_malloc(size: int):
        ptr = pool.malloc(size)
        used = pool.used_bytes()
        reserved = pool.total_bytes()
        tracked["peak_live_bytes"] = max(tracked["peak_live_bytes"], used)
        tracked["peak_pool_bytes"] = max(tracked["peak_pool_bytes"], reserved)
        if size >= 64 * 2**20:
            frame = sys._getframe(1)
            while frame and Path(frame.f_code.co_filename).name != "gpu_runners.py":
                frame = frame.f_back
            tracked["large_allocations"].append(
                {
                    "requested_bytes": int(size),
                    "live_bytes": used,
                    "reserved_bytes": reserved,
                    "location": None if not frame else [frame.f_code.co_name, frame.f_lineno],
                }
            )
        return ptr

    phase.write_text("standard_executor", encoding="ascii")
    with cp.cuda.using_allocator(tracking_malloc):
        start = time.perf_counter()
        dev = tuple(cp.asarray(a) for a in (x, gains, h, mx))
        out = engine.run_shared(
            *dev,
            batch,
            horizon,
            num_gains,
            axis_mode="serial",
            stride=stride,
            fanout=fanout,
            leaf_width=leaf_width,
            cell_cap=2**20,
            seg_cap=2**24,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

    phase.write_text("all_host_rows", encoding="ascii")
    expected = np.tile(np.array([0, num_gains, horizon - 1], np.int32), (batch * num_thresh, 1))
    assert np.array_equal(out["runs"], expected)
    assert np.array_equal(out["offsets"], np.arange(batch * num_thresh + 1))

    stages = out["axis_trace"]
    levels = [
        int(s["active_trajectories"]) // (fanout - 1)
        for s in stages
        if s["stage"].startswith("subdivide")
    ]
    levels.append(int(stages[-1]["active_trajectories"]) // leaf_width)
    assert levels == [119_296, 477_184, 1_908_736]
    new_cap = max(2 * (2**20), levels[-1])
    assert any(a["requested_bytes"] == new_cap * 16 * 4 for a in tracked["large_allocations"])

    return {
        "B": batch,
        "T": horizon,
        "G": num_gains,
        "K": num_thresh,
        "tiles": num_gains // stride,
        "fanout": fanout,
        "leaf_width": leaf_width,
        "thresholds_hex": [v.hex() for v in thresholds],
        "input": "4095 zeros then one in every stream",
        "initial_node_capacity": 2**20,
        "default_node_capacity_at_B": max(65536, batch * 4096),
        "observed_allocated_node_capacity": new_cap,
        "new_node_bytes": new_cap * 64,
        "initial_segment_capacity": 2**24,
        "actual_unresolved": levels,
        "returned_runs": len(out["runs"]),
        "offsets": len(out["offsets"]),
        "first_hit": horizon - 1,
        "native_expectation_differences": 0,
        "query_instances_at_leaves": levels[-1] * leaf_width,
        "allocation": tracked,
        "single_host_ms": elapsed_ms,
        "device_events_ms": out["stages_ms"],
        "timing_use": "Single diagnostic with allocator observation. Not a comparative latency estimate.",
    }


if __name__ == "__main__":
    phase_path, out_path = map(Path, sys.argv[1:])
    result = measure_queue_pressure(phase_path)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    phase_path.write_text("complete", encoding="ascii")
