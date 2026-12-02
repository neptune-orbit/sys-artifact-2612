"""Measure Table 3(b) EWMA extensions and Table 7(b) serial two-moment bounds on GPU."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np
from study_paths import artifact_root, hourly_map
from table3_workspace import EwmaGpuEngine, SharedWorkspace
from table3_measure import interval_kernels
from gpu_runners import ZScoreGpuEngine
from datasets import make_canonical_gains

ROOT = artifact_root()

REPS = 10


def verify_against_reference(answer: dict, reference: tuple[np.ndarray, np.ndarray]) -> None:
    """Raise if packed host RLE runs or group offsets differ from the sequential FMA reference."""
    if not (
        np.array_equal(answer["runs"], reference[0])
        and np.array_equal(answer["offsets"], reference[1])
    ):
        raise RuntimeError("Complete host run table or offsets differ from the native reference.")


def run_interleaved_pairs(methods: tuple[str, str], execute, phase: Path, label: str) -> dict:
    """Warm each method once, then time `REPS` order-alternating AB/BA blocks."""
    for method in methods:
        execute(method)

    samples: dict[str, list[dict]] = {m: [] for m in methods}
    orders: list[tuple[str, str]] = []
    for pair_idx in range(REPS):
        phase.write_text(label, encoding="ascii")
        order = methods if pair_idx % 2 == 0 else methods[::-1]
        orders.append(order)
        for method in order:
            samples[method].append(execute(method))

    first_name, second_name = methods
    ratios = [
        x["total_ms"] / y["total_ms"]
        for x, y in zip(samples[first_name], samples[second_name], strict=True)
    ]
    medians = {m: statistics.median(v["total_ms"] for v in rows) for m, rows in samples.items()}
    return {
        "methods": methods,
        "orders": orders,
        "samples": samples,
        "medians_ms": medians,
        "ratio_first_over_second": medians[first_name] / medians[second_name],
        "paired_ratio_range": [min(ratios), max(ratios)],
        "second_faster_pairs": sum(r > 1.0 for r in ratios),
        "complete_output_differences": 0,
    }


def count_equal_frame_margin_failures(
    nodes: np.ndarray,
    gains: np.ndarray,
    thresholds: np.ndarray,
    max_x: np.ndarray,
    horizon: int,
) -> int:
    """Count unresolved endpoint intervals whose left and right endpoints hit at the same frame."""
    contiguous = np.ascontiguousarray(nodes)
    floats = contiguous.view(np.float64)
    left_frame, right_frame = contiguous[:, 8], contiguous[:, 14]
    equal_valid = (left_frame >= 0) & (left_frame <= horizon) & (left_frame == right_frame)
    if np.any(equal_valid):
        stream_idx = contiguous[equal_valid, 0]
        lane_idx = contiguous[equal_valid, 1]
        gain_idx = contiguous[equal_valid, 2]
        assert np.all((gains[gain_idx] > 0.0) & (gains[gain_idx] < 1.0))
        assert np.all(np.isfinite(max_x[stream_idx]))
        thresh = thresholds[stream_idx, lane_idx]
        peak = floats[equal_valid, 5]
        hit = floats[equal_valid, 3]
        assert np.all(np.isfinite(thresh)) and np.all(np.isfinite(peak))
        assert np.all(np.isfinite(thresh - peak))
        finite = left_frame[equal_valid] < horizon
        assert np.all(np.isfinite(hit[finite] - thresh[finite]))
    return int(equal_valid.sum())


def ewma_case(
    engine: EwmaGpuEngine,
    selected_kernel,
    host_x: np.ndarray,
    gain: np.ndarray,
    stride: int,
    leaf_width: int,
    phase: Path,
    key: str,
) -> dict:
    """Run one Table 3(b) condition (resident-input pair, work accounting, and host-job pair)."""
    batch, horizon = host_x.shape
    num_gains = len(gain)
    thresholds = np.ascontiguousarray(np.quantile(host_x, [0.5, 0.9, 0.99, 0.999], axis=1).T)
    max_x = np.ascontiguousarray(host_x.max(axis=1))
    host_tuple = (host_x, gain, thresholds, max_x)
    dev_tuple = tuple(cp.asarray(a) for a in host_tuple)

    base = engine.run_baseline("A_fp64", *dev_tuple, batch, horizon, num_gains, dense_output=False)
    reference = (base["runs"], base["offsets"])
    del base

    workspace = SharedWorkspace(engine, selected_kernel, num_gains, stride, leaf_width)
    methods = ("two_candidate", "endpoints")

    def run_resident(method: str) -> dict[str, float]:
        mode = "endpoints" if method == "endpoints" else "box"
        result = workspace.run(mode, dev_tuple)
        verify_against_reference(result, reference)
        return result["stages_ms"]

    phase.write_text(key + "_warm", encoding="ascii")
    resident_timings = run_interleaved_pairs(methods, run_resident, phase, key + "_resident")

    phase.write_text(key + "_counts", encoding="ascii")
    work_counts: dict[str, dict] = {}
    for method in methods:
        mode = "endpoints" if method == "endpoints" else "box"
        ans = workspace.run(mode, dev_tuple, examine=True, full_nodes=True)
        verify_against_reference(ans, reference)
        nodes = ans["nodes"]
        leaf = nodes[-1]
        spans = leaf[:, 3] - leaf[:, 2]
        assert np.all(spans == leaf_width)
        num_queries = len(leaf) * leaf_width
        frames = workspace.frames[:num_queries].reshape(-1, leaf_width)
        work_counts[method] = {
            "unresolved_by_level": [len(n) for n in nodes],
            "tested_by_level": [batch * 4 * (num_gains // stride)] + [4 * len(n) for n in nodes[:-1]],
            "leaf_cells": len(leaf),
            "constant_leaf_cells": int(cp.count_nonzero(cp.all(frames == frames[:, :1], axis=1)).item()),
            "leaf_frame_visits": int(cp.minimum(frames + 1, horizon).sum(dtype=cp.uint64).item()),
            "equal_frame_margin_failures_by_level": (
                [
                    count_equal_frame_margin_failures(n, gain, thresholds, max_x, horizon)
                    for n in nodes
                ]
                if method == "endpoints"
                else None
            ),
        }

    workspace_bytes = workspace.bytes
    del workspace, dev_tuple, frames

    def run_host_job(method: str) -> dict[str, float]:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        cp.cuda.Stream.null.synchronize()
        start = time.perf_counter()
        dev = tuple(cp.asarray(a) for a in host_tuple)
        ws = SharedWorkspace(engine, selected_kernel, num_gains, stride, leaf_width)
        cp.cuda.Stream.null.synchronize()
        prepared = time.perf_counter()
        mode = "endpoints" if method == "endpoints" else "box"
        res = ws.run(mode, dev)
        done = time.perf_counter()
        verify_against_reference(res, reference)
        return {
            "upload_and_workspace_ms": (prepared - start) * 1000.0,
            "compute_and_return_ms": (done - prepared) * 1000.0,
            "total_ms": (done - start) * 1000.0,
        }

    host_timings = run_interleaved_pairs(methods, run_host_job, phase, key + "_host")
    print(
        key,
        "resident",
        resident_timings["medians_ms"],
        "host",
        host_timings["medians_ms"],
        "counts",
        work_counts,
        flush=True,
    )
    return {
        "metric": key.split("_")[0],
        "B": batch,
        "T": horizon,
        "G": num_gains,
        "K": 4,
        "stride": stride,
        "fanout": 4,
        "leaf_width": leaf_width,
        "workspace_bytes": workspace_bytes,
        "input_bytes": sum(a.nbytes for a in host_tuple),
        "output_bytes": sum(a.nbytes for a in reference),
        "reference_runs": len(reference[0]),
        "reference_offsets": len(reference[1]),
        "resident": resident_timings,
        "host_with_fresh_workspace": host_timings,
        "work": work_counts,
    }


def score_case(engine: ZScoreGpuEngine, x: np.ndarray, gain: np.ndarray, phase: Path) -> dict:
    """Run the Table 7(b) paired comparison of serial two-candidate vs midpoint EWMA-Z bounds."""
    batch, horizon = x.shape
    num_gains = len(gain)
    xd, gd = map(cp.asarray, (x, gain))
    zd = cp.asarray([2.0, 3.0, 4.0, 5.0])
    md = cp.asarray(x.max(axis=1))
    sigma_floor = cp.full(batch, 1e-6, dtype=cp.float64)
    mu, m2, start = engine.compute_batched_seeds_gpu(xd, batch, horizon, True, 64)

    phase.write_text("z_native_reference", encoding="ascii")
    base = engine.run_batched_unpruned_oracle(
        xd, gd, zd, mu, m2, sigma_floor, batch, horizon, num_gains, start, 64
    )
    reference = (base["runs"], base["offsets"])
    del base

    methods = ("selected", "affine0")
    anatomy: dict[str, dict] = {}

    def run_method(method: str) -> dict[str, float]:
        result = engine.run_batched_shared(
            xd,
            gd,
            zd,
            md,
            mu,
            m2,
            sigma_floor,
            batch,
            horizon,
            num_gains,
            start,
            64,
            bin_stride=256,
            splits=(4, 4, 4),
            axis_mode="serial",
            envelope_mode=method,
        )
        verify_against_reference(result, reference)
        stats = result["pruning_anatomy"]
        if method in anatomy:
            assert stats == anatomy[method]
        anatomy[method] = stats
        return result["stages_ms"]

    timings = run_interleaved_pairs(methods, run_method, phase, "z_hourly_fixed")
    print("two moments", timings["medians_ms"], "levels", anatomy, flush=True)
    return {
        "metric": "bytes",
        "B": batch,
        "T": horizon,
        "G": num_gains,
        "K": 4,
        "warmup_frames": 64,
        "floor": 1e-6,
        "multipliers": [2, 3, 4, 5],
        "stride": 256,
        "splits": [4, 4, 4],
        "leaf_width": 4,
        "axis": "serial",
        "reference": "unpruned sequential binary64 FMA",
        "reference_runs": len(reference[0]),
        "reference_offsets": len(reference[1]),
        "output_bytes": sum(a.nbytes for a in reference),
        "timings": timings,
        "work": anatomy,
    }


def main(phase: Path, output: Path) -> None:
    phase.write_text("inputs_and_compile", encoding="ascii")
    with np.load(ROOT / "data/cesnet26_1h_466x4096.npz", allow_pickle=False) as archive:
        x = np.ascontiguousarray(archive["bytes"])
        packets = np.ascontiguousarray(archive["packets"])
    with np.load(hourly_map(), allow_pickle=False) as archive:
        gain = archive["gains"]
    small_grid = make_canonical_gains(256)

    ewma_engine = EwmaGpuEngine()
    selected, _, _ = interval_kernels()
    data = {
        "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "cupy": cp.__version__,
        "resident_boundary": "device-ready through complete host RLE",
        "ewma_host_boundary": "prepared host arrays through complete host RLE, including fresh workspace allocation",
        "ewma": {},
    }

    def save() -> None:
        output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")

    for key, mat, grid, stride, width in (
        ("bytes_256_16", x, small_grid, 64, 16),
        ("bytes_256_4", x, small_grid, 64, 4),
        ("packets_65536_64", packets, gain, 1024, 64),
    ):
        data["ewma"][key] = ewma_case(ewma_engine, selected, mat, grid, stride, width, phase, key)
        save()

    cp.get_default_memory_pool().free_all_blocks()
    phase.write_text("z_compile_and_check", encoding="ascii")
    z_engine = ZScoreGpuEngine()
    data["ewma_z"] = score_case(z_engine, x, gain, phase)
    save()
    phase.write_text("complete", encoding="ascii")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
