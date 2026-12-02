"""Measure 256-gain host-to-host EWMA with common versus grid-sized workspaces (§5.3)."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np
from study_paths import artifact_root
from table3_workspace import B, K, T, EwmaGpuEngine, SharedWorkspace
from table3_measure import interval_kernels
from datasets import make_canonical_gains


def main(phase: Path, output: Path) -> None:
    """Interleave 12 blocks across common/sized workspaces for two-candidate and endpoint tests."""
    root = artifact_root()
    phase.write_text("prepare_256", encoding="ascii")
    with np.load(root / "data/cesnet26_1h_466x4096.npz", allow_pickle=False) as archive:
        x = np.ascontiguousarray(archive["bytes"])
    gains = make_canonical_gains(256)
    thresholds = np.ascontiguousarray(np.quantile(x, [0.5, 0.9, 0.99, 0.999], axis=1).T)
    host_inputs = (x, gains, thresholds, x.max(axis=1))

    engine = EwmaGpuEngine()
    selected, _, _ = interval_kernels()
    dev_inputs = tuple(cp.asarray(v) for v in host_inputs)
    ref = engine.run_baseline("A_fp64", *dev_inputs, B, T, 256, dense_output=False)
    ref_runs, ref_offsets = ref["runs"], ref["offsets"]
    del dev_inputs, ref

    workspace_bytes: dict[str, int] = {}

    def run_host_job(arm_name: str) -> dict[str, float]:
        policy, method = arm_name.split("/")
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        cp.cuda.Stream.null.synchronize()

        start = time.perf_counter()
        dev = tuple(cp.asarray(v) for v in host_inputs)
        ws = SharedWorkspace(
            engine,
            selected,
            256,
            64,
            16,
            workspace_plan=method if policy == "sized" else None,
        )
        cp.cuda.Stream.null.synchronize()
        ready = time.perf_counter()

        res = ws.run(method, dev)
        done = time.perf_counter()
        if not (np.array_equal(res["runs"], ref_runs) and np.array_equal(res["offsets"], ref_offsets)):
            raise ValueError("Host output differs from the sequential binary64 FMA reference.")
        workspace_bytes[arm_name] = ws.bytes
        return {
            "prepare_ms": (ready - start) * 1000.0,
            "compute_and_return_ms": (done - ready) * 1000.0,
            "total_ms": (done - start) * 1000.0,
        }

    arms = ("common/box", "common/endpoints", "sized/box", "sized/endpoints")
    phase.write_text("warmup_256", encoding="ascii")
    for name in arms:
        run_host_job(name)

    samples = {name: [] for name in arms}
    orders: list[list[str]] = []
    for block_idx in range(12):
        phase.write_text(f"paired_256_{block_idx + 1}", encoding="ascii")
        order = [arms[(pos + block_idx) % 4] for pos in (0, 1, 3, 2)]
        orders.append(order)
        for name in order:
            samples[name].append(run_host_job(name))

    medians = {name: statistics.median(row["total_ms"] for row in rows) for name, rows in samples.items()}
    result = {
        "B": B,
        "T": T,
        "G": 256,
        "K": K,
        "root_width": 64,
        "leaf_width": 16,
        "rounds": 12,
        "orders": orders,
        "samples": samples,
        "workspace_bytes": workspace_bytes,
        "median_ms": medians,
        "full_output_differences": 0,
        "runs": len(ref_runs),
        "offsets": len(ref_offsets),
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("Host medians", medians, "workspace bytes", workspace_bytes, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
