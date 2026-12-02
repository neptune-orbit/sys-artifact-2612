"""Untimed replay of Table 3(a) unresolved interval sets and probe frame visits."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from table3_measure import (
    ART,
    B,
    G,
    K,
    STRIDE,
    T,
    EwmaGpuEngine,
    OrdinaryBox,
    SharedWorkspace,
    cp,
    interval_kernels,
    np,
)


def install_counted_endpoints(engine: EwmaGpuEngine) -> None:
    """Instrument the serial endpoint probes with an atomic frame-visit counter."""
    path = ART / "src/cuda/ewma_shared.cu"
    source = path.read_text(encoding="utf8")

    def instrument_kernel(name: str, output_arg: str, step_stmt: str, final_stmt: str) -> str:
        start = source.index('extern "C" __global__ void ' + name + "(")
        fragment = source[start : source.index("\n}\n", start) + 3]
        signature = "EndpointResult* __restrict__ " + output_arg
        assert fragment.count(signature) == fragment.count(step_stmt) == fragment.count(final_stmt) == 1
        fragment = fragment.replace(signature, signature + ", unsigned long long* visits")
        fragment = fragment.replace(") {", ") {\n    unsigned int actual_steps = 0;", 1)
        fragment = fragment.replace(step_stmt, "++actual_steps;\n        " + step_stmt)
        return fragment.replace(
            final_stmt,
            "atomicAdd(visits, (unsigned long long)actual_steps);\n    " + final_stmt,
        )

    raw_code = instrument_kernel(
        "ewma_coarse_endpoints_serial_fp64",
        "endpoints_out",
        "y = ewma_step_fma64(g, a, xb[t], y);",
        "if (live_mask & 1) ans[0].pre_peak",
    )
    raw_code += instrument_kernel(
        "ewma_subdivide_serial_fp64",
        "child_endpoints",
        "y = ewma_step_fma64(g, a, xb[t], y);",
        "child_endpoints[q] = ep;",
    )
    module = cp.RawModule(
        code='#include "common.cuh"\n' + raw_code,
        options=("--fmad=false", "--std=c++17", "-I" + str(path.parent)),
    )
    engine.k_coarse_ser = module.get_function("ewma_coarse_endpoints_serial_fp64")
    engine.k_sub_ser = module.get_function("ewma_subdivide_serial_fp64")


def count_wrapper(kernel, counters: list[int], endpoints: bool = False):
    """Wrap a CUDA kernel launch so each level appends its exact frame-visit count."""

    def invoke(grid, block, args):
        counter = cp.zeros(1, dtype=cp.uint64)
        call = (*args, counter) if endpoints else (*args[:-2], np.int32(1), counter)
        kernel(grid, block, call)
        counters.append(int(counter.item()))

    return invoke


def cell_keys(nodes: np.ndarray) -> np.ndarray:
    """Encode aligned (stream, threshold_lane, left_gain_index) cells as unique sorted int64 keys."""
    return np.sort((nodes[:, 0].astype(np.int64) * K + nodes[:, 1]) * G + nodes[:, 2])


def main(phase: Path, out: Path) -> None:
    """Record probe frame visits and unresolved cell-set intersections across all three levels."""
    phase.write_text("count_compile", encoding="ascii")
    with np.load(ART / "data/cesnet26_1h_466x4096.npz", allow_pickle=False) as archive:
        x = np.ascontiguousarray(archive["bytes"])
    with np.load(ART / "paper/figure_source/hourly_bytes_rle.npz", allow_pickle=False) as archive:
        gains, ref, off = archive["gains"], archive["runs"], archive["offsets"]

    thresholds = np.ascontiguousarray(np.quantile(x, [0.5, 0.9, 0.99, 0.999], axis=1).T)
    dev_args = tuple(cp.asarray(a) for a in (x, gains, thresholds, x.max(axis=1)))

    engine = EwmaGpuEngine()
    two, four, _ = interval_kernels()
    kernels = {"box": OrdinaryBox(engine), "four_corner": four, "two_candidate": two}
    work = SharedWorkspace(engine, two)
    install_counted_endpoints(engine)

    visits: dict[str, list[int]] = {}
    cells: dict[str, list[np.ndarray]] = {}
    for name in (*kernels, "endpoints"):
        phase.write_text("untimed_" + name, encoding="ascii")
        level_counts: list[int] = []
        if name == "endpoints":
            engine.k_coarse_ser = count_wrapper(engine.k_coarse_ser, level_counts, endpoints=True)
            engine.k_sub_ser = count_wrapper(engine.k_sub_ser, level_counts, endpoints=True)
            res = work.run(name, dev_args, examine=True)
        else:
            arm = kernels[name]
            work.ia = SimpleNamespace(
                k_box_coarse=count_wrapper(arm.k_box_coarse, level_counts),
                k_box_refine=count_wrapper(arm.k_box_refine, level_counts),
            )
            res = work.run("box", dev_args, examine=True)

        if not np.array_equal(res["runs"], ref) or not np.array_equal(res["offsets"], off):
            raise RuntimeError("Counted execution differs from the sequential binary64 FMA reference.")
        assert len(level_counts) == 3
        visits[name] = level_counts
        cells[name] = []
        for width, nodes in zip((STRIDE, 256, 64), res["nodes"], strict=True):
            ids = cell_keys(nodes)
            assert np.all(nodes[:, 3] - nodes[:, 2] == width) and np.all(np.diff(ids) > 0)
            cells[name].append(ids)

    pairs: dict[str, list[dict[str, int]]] = {}
    for first_name, second_name in (
        ("four_corner", "two_candidate"),
        ("two_candidate", "endpoints"),
    ):
        rows = []
        for left, right in zip(cells[first_name], cells[second_name], strict=True):
            both = int(np.intersect1d(left, right, assume_unique=True).size)
            rows.append(
                {
                    "first_only": int(left.size - both),
                    "both": both,
                    "second_only": int(right.size - both),
                }
            )
        pairs[f"{first_name}_vs_{second_name}"] = rows

    baseline = json.loads((out.parent / "table3_measurements.json").read_text(encoding="utf8"))
    for name, level_sets in cells.items():
        assert [a.size for a in level_sets] == baseline["work_counts"][name]["unresolved_by_level"]

    payload = {
        "widths": [STRIDE, 256, 64],
        "probe_frame_visits": visits,
        "unresolved_set_intersections": pairs,
        "complete_map_differences": 0,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")
    print(
        "probe visits",
        visits,
        "leaf intersections",
        {k: v[-1] for k, v in pairs.items()},
        flush=True,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
