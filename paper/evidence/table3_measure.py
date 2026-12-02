"""Measure Table 3(a) paired GPU interval tests and §5.4 host-to-host A/D jobs."""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from study_paths import artifact_root

os.environ.setdefault("CUPY_CACHE_DIR", str(artifact_root() / ".cupy_cache"))

import cupy as cp  # noqa: E402
from table3_workspace import (  # noqa: E402
    B,
    G,
    K,
    STRIDE,
    T,
    TILES,
    W,
    EwmaGpuEngine,
    OrdinaryBox,
    SharedWorkspace,
)

ART = artifact_root()
METHODS = ("early_stop", "box", "four_corner", "two_candidate", "endpoints")
DEVICE = cp.cuda.Stream.null


def interval_kernels() -> tuple[SimpleNamespace, SimpleNamespace, cp.RawModule]:
    """Compile and return the two-candidate and four-candidate CUDA interval probe kernels."""
    cuda_dir = ART / "src/cuda"
    options = ("--fmad=false", "--std=c++17", "-I" + str(cuda_dir))
    selected_mod = cp.RawModule(
        code=(cuda_dir / "ewma_selected_corners.cu").read_text(encoding="utf8"),
        options=options,
    )
    four_mod = cp.RawModule(
        code=(cuda_dir / "ewma_four_corners.cu").read_text(encoding="utf8"),
        options=options,
    )

    def make_handles(module: cp.RawModule, prefix: str) -> SimpleNamespace:
        return SimpleNamespace(
            k_box_coarse=module.get_function(prefix + "_coarse_fp64"),
            k_box_refine=module.get_function(prefix + "_refine_fp64"),
        )

    return (
        make_handles(selected_mod, "ewma_1d_selected"),
        make_handles(four_mod, "ewma_1d_corner"),
        selected_mod,
    )


def numerical_cases(module: cp.RawModule) -> dict[str, int]:
    """Verify single-step binary64 FMA enclosure on boundary inputs (including subnormals)."""
    next_up = math.nextafter(0.25, 1.0)
    q = math.ulp(0.0)
    cases = np.array(
        [
            [0.25, 0.5, 0.0, 0.0, 1.0],
            [0.25, 0.5, 0.5, 0.5, 0.0],
            [0.25, 0.5, 0.125, 0.75, 0.5],
            [0.25, 0.5, 1.25, 1.25, 1.25],
            [0.25, 0.5, 2.0 * q, 4.0 * q, 0.0],
            [0.25, 0.5, 2.0 * q, 2.0 * q, 2.0 * q],
            [0.25, 0.5, 1.0, 1.0, math.nextafter(1.0, 0.0)],
        ],
        dtype=np.float64,
    )
    out = cp.empty((len(cases), 2), dtype=cp.float64)
    module.get_function("check_corner_steps")(
        (1,), (32,), (cp.asarray(cases), out, np.int32(len(cases)))
    )
    native_count = 0
    for (left_g, right_g, low, high, sample), (lower, upper) in zip(cases, out.get()):
        for gain in (
            left_g,
            next_up,
            left_g + 5.0 * 2.0**-54,
            0.5 * (left_g + right_g),
            math.nextafter(right_g, left_g),
            right_g,
        ):
            for state in (low, low + 0.5 * (high - low), high):
                carry = float((1.0 - gain) * state)
                native = float(
                    Fraction(float(gain)) * Fraction(float(sample)) + Fraction(carry)
                )
                if not lower <= native <= upper:
                    raise RuntimeError(
                        f"Native state outside selected range: {native}, {lower}, {upper}"
                    )
                native_count += 1
    return {"inputs": len(cases), "native_state_comparisons": native_count, "outside": 0}


def compare_times(first_rows: list[dict], second_rows: list[dict]) -> dict:
    """Compute ratio of medians and per-block paired speedup range."""
    first_ms = [r["total_ms"] for r in first_rows]
    second_ms = [r["total_ms"] for r in second_rows]
    ratios = [x / y for x, y in zip(first_ms, second_ms, strict=True)]
    return {
        "ratio_of_medians": statistics.median(first_ms) / statistics.median(second_ms),
        "paired_median": statistics.median(ratios),
        "paired_range": [min(ratios), max(ratios)],
        "second_faster": sum(r > 1.0 for r in ratios),
        "rounds": len(ratios),
        "paired_ratios": ratios,
    }


def main(phase: Path, output: Path) -> None:
    """Run 10 Williams-balanced device blocks for Table 3(a) followed by 10 A/D host pairs."""
    phase.write_text("inputs_and_compile", encoding="ascii")
    with np.load(ART / "data/cesnet26_1h_466x4096.npz", allow_pickle=False) as archive:
        x = np.ascontiguousarray(archive["bytes"])
    with np.load(ART / "paper/figure_source/hourly_bytes_rle.npz", allow_pickle=False) as archive:
        gains, ref, offsets = (
            np.ascontiguousarray(archive[k]) for k in ("gains", "runs", "offsets")
        )

    thresholds = np.ascontiguousarray(np.quantile(x, [0.5, 0.9, 0.99, 0.999], axis=1).T)
    maximum = np.ascontiguousarray(x.max(axis=1))
    host_inputs = (x, gains, thresholds, maximum)
    if x.shape != (B, T) or gains.shape != (G,) or thresholds.shape != (B, K):
        raise ValueError("Unexpected Table 3(a) input dimensions")

    def verify(result: dict) -> None:
        if not (np.array_equal(result["runs"], ref) and np.array_equal(result["offsets"], offsets)):
            raise RuntimeError("Complete output disagrees with the saved sequential map.")

    engine = EwmaGpuEngine()
    two, four, selected_module = interval_kernels()
    kernels = {"box": OrdinaryBox(engine), "two_candidate": two, "four_corner": four}
    step_checks = numerical_cases(selected_module)
    dev_args = tuple(cp.asarray(a) for a in host_inputs)
    work = SharedWorkspace(engine, two)
    DEVICE.synchronize()

    def execute(name: str, examine: bool = False) -> dict:
        if name == "early_stop":
            return engine.run_baseline("A_fp64", *dev_args, B, T, G, dense_output=False)
        if name == "endpoints":
            return work.run("endpoints", dev_args, examine=examine)
        # All three interval-arithmetic controls share the same 4-int32 node layout.
        work.ia = kernels[name]
        return work.run("box", dev_args, examine=examine)

    phase.write_text("device_warmup", encoding="ascii")
    for name in METHODS:
        verify(execute(name))

    samples: dict[str, list[dict]] = {name: [] for name in METHODS}
    # Odd-order Williams design: five cyclic rotations plus their reversals.
    pattern = (0, 1, 4, 2, 3)
    orders: list[list[str]] = []
    for block_idx in range(10):
        phase.write_text(f"device_pair_{block_idx + 1}", encoding="ascii")
        row = [METHODS[(j + block_idx // 2) % 5] for j in pattern]
        order = row if block_idx % 2 == 0 else row[::-1]
        orders.append(order)
        for name in order:
            result = execute(name)
            verify(result)
            samples[name].append(result["stages_ms"])
        print(f"matched device round {block_idx + 1}/10", flush=True)

    phase.write_text("leaf_counts_and_verification", encoding="ascii")
    counts: dict[str, dict] = {}
    for name in METHODS[1:]:
        result = execute(name, examine=True)
        verify(result)
        levels = result["nodes"]
        leaf = levels[-1]
        assert np.all(leaf[:, 3] - leaf[:, 2] == W)
        point_count = len(leaf) * W
        frames = work.frames[:point_count].reshape(-1, W)
        common = cp.all(frames == frames[:, :1], axis=1)
        counts[name] = {
            "tested_interval_threshold_cells_by_level": [
                B * K * TILES,
                4 * len(levels[0]),
                4 * len(levels[1]),
            ],
            "unresolved_by_level": [len(v) for v in levels],
            "constant_answer_leaf_cells": int(cp.count_nonzero(common).item()),
            "leaf_query_instances": point_count,
            "leaf_frame_visits": int(cp.minimum(frames + 1, T).sum(dtype=cp.uint64).item()),
        }

    medians_summary = {
        k: round(statistics.median(r["total_ms"] for r in v), 3) for k, v in samples.items()
    }
    print("device medians (ms):", medians_summary, flush=True)
    print("leaf counts:", counts, flush=True)

    paired = {
        "early_stop_over_endpoints": compare_times(samples["early_stop"], samples["endpoints"]),
        "two_candidate_over_endpoints": compare_times(
            samples["two_candidate"], samples["endpoints"]
        ),
    }
    dev_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    data = {
        "device": dev_name,
        "driver_api": cp.cuda.runtime.driverGetVersion(),
        "runtime_api": cp.cuda.runtime.runtimeGetVersion(),
        "cupy": cp.__version__,
        "configuration": {
            "B": B,
            "T": T,
            "G": G,
            "K": K,
            "stride": STRIDE,
            "fanout": 4,
            "leaf_width": W,
            "quantiles": [0.5, 0.9, 0.99, 0.999],
            "fp": "binary64 --fmad=false",
            "device_input": "resident",
            "workspace_bytes": work.bytes,
            "input_bytes": sum(a.nbytes for a in host_inputs),
        },
        "runs": len(ref),
        "offsets": len(offsets),
        "result_bytes": ref.nbytes + offsets.nbytes,
        "complete_map_differences": 0,
        "step_checks": step_checks,
        "orders": orders,
        "device_samples": samples,
        "device_paired_ratios": paired,
        "work_counts": counts,
    }
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")

    # Release resident device buffers before timing independent host-to-host jobs.
    del dev_args, work, frames, common

    def run_host_job(name: str) -> dict[str, float]:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        DEVICE.synchronize()
        start = time.perf_counter()
        xd, hd, md, gd = (cp.asarray(a) for a in (x, thresholds, maximum, gains))
        DEVICE.synchronize()
        uploaded = time.perf_counter()
        if name == "early_stop":
            result = engine.run_baseline("A_fp64", xd, gd, hd, md, B, T, G, dense_output=False)
        else:
            result = engine.run_shared(
                xd, gd, hd, md, B, T, G, axis_mode="time_parallel", stride=STRIDE, fanout=4, leaf_width=4
            )
        finish = time.perf_counter()
        verify(result)
        return {
            "upload_ms": 1000.0 * (uploaded - start),
            "compute_to_host_ms": 1000.0 * (finish - uploaded),
            "total_ms": 1000.0 * (finish - start),
        }

    phase.write_text("host_warmup", encoding="ascii")
    host_methods = ("early_stop", "time_parallel")
    for name in host_methods:
        run_host_job(name)

    host_samples: dict[str, list[dict]] = {k: [] for k in host_methods}
    host_orders: list[list[str]] = []
    for pair_idx in range(10):
        phase.write_text(f"host_pair_{pair_idx + 1}", encoding="ascii")
        order = host_methods if pair_idx % 2 == 0 else host_methods[::-1]
        host_orders.append(list(order))
        for name in order:
            host_samples[name].append(run_host_job(name))
        print(f"interleaved host round {pair_idx + 1}/10", flush=True)

    data["host_job"] = {
        "start": "prepared CPU arrays and no retained device input",
        "end": "complete CPU RLE and offsets",
        "shared_leaf_width": 4,
        "allocator": "release free device and pinned blocks before each job",
        "orders": host_orders,
        "samples": host_samples,
        "A_over_D": compare_times(host_samples["early_stop"], host_samples["time_parallel"]),
        "complete_map_differences": 0,
    }
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    phase.write_text("complete", encoding="ascii")
    host_medians = {
        k: round(statistics.median(r["total_ms"] for r in v), 3) for k, v in host_samples.items()
    }
    print("host medians (ms):", host_medians, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
