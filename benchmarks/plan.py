"""Run a reported detector plan on a selected recorded workload."""

from pathlib import Path
import argparse
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/py"))
from datasets import make_canonical_gains, make_ewma_workload, make_zscore_workload

CASES = {
    "hourly": ("cesnet26_1h_466x4096.npz", "bytes"),
    "packets": ("cesnet26_1h_466x4096.npz", "packets"),
    "ten-minute": ("cesnet26_10m_460x4096.npz", "bytes"),
    "long": ("cesnet26_1h_390x8192.npz", "bytes"),
}


def inputs(case, windows):
    """Load a recorded CESNET batch or construct single-stream / sliding-window traces."""
    if case in CASES:
        name, field = CASES[case]
        with np.load(ROOT / "data" / name, allow_pickle=False) as f:
            return np.ascontiguousarray(f[field])
    return make_ewma_workload(case, windows, 1)["x"]


def grid(n):
    """Return the archived 65,536-point grid or generate the canonical binary64 grid."""
    if n == 65536:
        with np.load(ROOT / "paper/figure_source/hourly_bytes_rle.npz") as f:
            return f["gains"]
    return make_canonical_gains(n)


def main(opts):
    import cupy as cp
    from gpu_runners import EwmaGpuEngine, ZScoreGpuEngine

    zplan = opts.plan not in ("A", "C", "D")
    x = inputs(opts.case, opts.windows)
    if opts.subnets:
        x = x[: opts.subnets]
    if opts.gains < 2 or not len(x):
        raise ValueError("Use a nonempty batch and at least two gains")
    B, T = x.shape
    g = grid(opts.gains)
    G = len(g)
    if zplan and opts.windows != 1:
        raise ValueError("Single-stream Z timings use one window")
    xd, gd, mxd = map(cp.asarray, (x, g, np.ascontiguousarray(x.max(axis=1))))
    if not zplan:
        quantiles = [opts.quantile] * 4 if opts.quantile is not None else [0.50, 0.90, 0.99, 0.999]
        hd = cp.asarray(np.ascontiguousarray(np.quantile(x, quantiles, axis=1).T))
        e = EwmaGpuEngine()
        if opts.plan == "A":
            run = lambda: e.run_baseline("A_fp64", xd, gd, hd, mxd, B, T, G, dense_output=opts.dense)
        else:
            strata = (16, 64, 256, 512, 1024, 1024)
            i = next((i for i, n in enumerate((64, 256, 1024, 4096, 16384, 65536)) if G <= n), None)
            stride = opts.stride or (
                strata[i] if opts.case in CASES and i is not None else min(G, max(4096, G // 1024))
            )
            run = lambda: e.run_shared(
                xd,
                gd,
                hd,
                mxd,
                B,
                T,
                G,
                axis_mode="serial" if opts.plan == "C" else "time_parallel",
                stride=stride,
                fanout=opts.fanout,
                leaf_width=opts.leaf,
                dense_output=opts.dense,
            )
    else:
        e = ZScoreGpuEngine()
        zd = cp.asarray([2.0, 3.0, 4.0, 5.0])
        axis = "tp32" if opts.plan.endswith("TP32") else "serial"
        envelope = (
            "boxia"
            if opts.plan.startswith("BoxIA")
            else "corner"
            if opts.plan.startswith("CornerIA")
            else "affine0"
        )
        if opts.plan == "Selected-Ser":
            if opts.case not in CASES:
                raise ValueError("This matched two-moment plan uses the batched CESNET entry.")
            envelope = "selected"
        if opts.case in CASES:
            mu, m2, start = e.compute_batched_seeds_gpu(xd, B, T, True, 64)
            sf = cp.asarray(
                np.full(B, 1.0e-6) if opts.floor == "fixed" else (0.02 * x.mean(axis=1)) ** 2
            )
            if opts.plan == "Unpruned":
                run = lambda: e.run_batched_unpruned_oracle(xd, gd, zd, mu, m2, sf, B, T, G, start, 64)
            elif opts.plan in ("ZA", "ZE256"):
                run = lambda: e.run_batched_baseline(
                    opts.plan + "_fp64", xd, gd, zd, mxd, mu, m2, sf, B, T, G, start, 64
                )
            else:
                run = lambda: e.run_batched_shared(
                    xd,
                    gd,
                    zd,
                    mxd,
                    mu,
                    m2,
                    sf,
                    B,
                    T,
                    G,
                    start,
                    64,
                    axis_mode=axis,
                    envelope_mode=envelope,
                )
        else:
            if opts.plan == "Unpruned":
                raise ValueError("The unpruned reference row is a CESNET measurement")
            w = make_zscore_workload(opts.case, G)
            args = (
                xd.reshape(-1),
                gd,
                zd,
                T,
                G,
                float(x.max()),
                float(w["sigma_floor"]),
                bool(w["sample_seed"]),
                int(w["monitor_from"]),
            )
            if opts.plan in ("ZA", "ZE256"):
                run = lambda: e.run_baseline(opts.plan + "_fp64", *args)
            else:
                run = lambda: e.run_shared(
                    *args,
                    num_coarse_bins=min(16384, G),
                    splits=(8, 8),
                    axis_mode=axis,
                    envelope_mode=envelope,
                )
    run()
    measurements = []
    for _ in range(opts.reps):
        r = run()
        measurements.append(r.get("stages_ms", {k: r[k] for k in ("compute_ms", "total_ms") if k in r}))
    print(
        json.dumps(
            {
                "plan": opts.plan,
                "B": B,
                "T": T,
                "G": G,
                "samples": measurements,
                "runs": len(r["runs"]) if "runs" in r else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "plan",
        choices=(
            "A",
            "C",
            "D",
            "Unpruned",
            "ZA",
            "ZE256",
            "ZG-Ser",
            "ZG-TP32",
            "Selected-Ser",
            "BoxIA-Ser",
            "BoxIA-TP32",
            "CornerIA-Ser",
        ),
    )
    p.add_argument("--case", choices=(*CASES, "mawi", "power"), default="hourly")
    p.add_argument("--gains", type=int, default=65536)
    p.add_argument("--windows", type=int, default=1)
    p.add_argument("--subnets", type=int)
    p.add_argument("--fanout", type=int, default=4)
    p.add_argument("--leaf", type=int, default=4)
    p.add_argument("--stride", type=int)
    p.add_argument("--floor", choices=("fixed", "relative"), default="fixed")
    p.add_argument("--dense", action="store_true")
    p.add_argument("--quantile", type=float)
    p.add_argument("--reps", type=int, default=3)
    opts = p.parse_args()
    if opts.reps < 1:
        p.error("At least one timed run is required.")
    main(opts)
