"""Regenerate the incorrect answers for the two rules in Table 5."""

from __future__ import annotations
import gc, time, json
from typing import Any
from plan import ROOT, inputs, grid
from datasets import (
    default_ewma_stride,
    load_or_build_canonical_gains,
    make_ewma_workload,
    make_zscore_workload,
)
import numpy as np
import cupy as cp
from gpu_runners import EwmaGpuEngine, ZScoreGpuEngine, _load_module
from verifier import verify_rle_against_reference

I32 = np.int32
F64 = np.float64


def expand_rle_host(
    runs: np.ndarray, offsets: np.ndarray, B: int, G: int, H: int = 4
) -> tuple[np.ndarray, float]:
    """Expand host RLE (runs, offsets) into dense (B, G, H) int32 and return elapsed ms."""
    t0 = time.perf_counter()
    dense = np.empty((B * H, G), dtype=np.int32)
    for grp in range(B * H):
        s0, s1 = int(offsets[grp]), int(offsets[grp + 1])
        if s1 > s0:
            seg = runs[s0:s1]
            lengths = seg[:, 1] - seg[:, 0]
            dense[grp] = np.repeat(seg[:, 2], lengths)
    out = dense.reshape(B, H, G).transpose(0, 2, 1)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return out, dt_ms


def verify_dense_against_rle(
    dense: np.ndarray, ref_runs: np.ndarray, ref_off: np.ndarray, B: int, G: int, H: int = 4
) -> tuple[bool, int, int, list[dict[str, Any]]]:
    """Compare dense (B, G, H) or (G, H) int32 against reference RLE; return (ok, diffs, max_abs_diff, samples)."""
    d3 = dense.reshape(B, G, H)
    ref_d, _ = expand_rle_host(ref_runs, ref_off, B, G, H)
    diff_mask = d3 != ref_d
    n_diffs = int(np.count_nonzero(diff_mask))
    if n_diffs == 0:
        del ref_d
        return True, 0, 0, []
    abs_d = np.abs(d3.astype(np.int64) - ref_d.astype(np.int64))
    max_abs = int(abs_d[diff_mask].max())
    idxs = np.argwhere(diff_mask)[:5]
    samples = [
        {
            "b": int(b),
            "g_idx": int(gi),
            "k": int(k),
            "ref_tau": int(ref_d[b, gi, k]),
            "bad_tau": int(d3[b, gi, k]),
            "abs_diff": int(abs(int(d3[b, gi, k]) - int(ref_d[b, gi, k]))),
        }
        for b, gi, k in idxs
    ]
    del ref_d
    return False, n_diffs, max_abs, samples


def main():
    ewma = EwmaGpuEngine()
    zeng = ZScoreGpuEngine()
    neg_mod = _load_module("shortcut_controls.cu")
    k_ewma_nor = neg_mod.get_function("ewma_neg_classify_coarse_norefine")
    k_z_ung = neg_mod.get_function("zscore_neg_endpoint_merge_fp64")
    k_z_nor = neg_mod.get_function("zscore_neg_norefine_fp64")
    results = {}
    # A.2 & A.3: Real Traces (Modern MAWI 2025-04-09 & Power at G=4.19M x 4)
    G_e = 1 << 22
    g_np, _ = load_or_build_canonical_gains(G_e)
    g_dev = cp.asarray(g_np)
    stride_e = default_ewma_stride(G_e)  # 4096 (M0=1024)
    num_tiles = (G_e + stride_e - 1) // stride_e

    for src in ("mawi", "power"):
        wl = make_ewma_workload(src, 1, G_e)
        x_dev = cp.asarray(wl["x"].reshape(1, -1))
        h_dev = cp.asarray(wl["thresholds"].reshape(1, 4))
        mx_dev = cp.asarray(wl["max_x"])
        T = wl["T"]

        ref_r = ewma.run_baseline("A_fp64", x_dev, g_dev, h_dev, mx_dev, 1, T, G_e)
        cert_r = ewma.run_shared(
            x_dev,
            g_dev,
            h_dev,
            mx_dev,
            1,
            T,
            G_e,
            axis_mode="time_parallel",
            stride=stride_e,
            fanout=4,
            leaf_width=64,
        )
        ok_c, _ = verify_rle_against_reference(
            cert_r["runs"], cert_r["offsets"], ref_r["runs"], ref_r["offsets"], 4, G_e
        )
        assert ok_c

        # No-refinement coarse left-endpoint copy (Table 5: fill each coarse interval with its left endpoint's answer).
        ep_c = cp.empty(((num_tiles + 1) * 4, 6), dtype=cp.int32)
        seg_cap = num_tiles * 8 + 65536
        seg_buf = cp.empty(seg_cap * 6, dtype=cp.int32)
        seg_cnt = cp.zeros(1, dtype=cp.int32)
        ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
        ev0.record()
        ewma.k_coarse_tp(
            (num_tiles + 1,),
            (128,),
            (x_dev, I32(T), g_dev, I32(G_e), h_dev, I32(1), I32(stride_e), I32(num_tiles), mx_dev, ep_c),
        )
        k_ewma_nor(
            ((num_tiles * 4 + 255) // 256,),
            (256,),
            (I32(1), I32(G_e), I32(stride_e), I32(num_tiles), ep_c, seg_buf, seg_cnt, I32(seg_cap)),
        )
        runs_nr, off_nr = ewma.merge_segments_to_rle(seg_buf, seg_cnt, 4)
        ev1.record()
        ev1.synchronize()
        nr_ms = float(cp.cuda.get_elapsed_time(ev0, ev1))
        dense_nr, _ = expand_rle_host(runs_nr, off_nr, 1, G_e, 4)
        _, nr_diffs, nr_max_d, nr_samp = verify_dense_against_rle(
            dense_nr, ref_r["runs"], ref_r["offsets"], 1, G_e, 4
        )
        del dense_nr
        results["EWMA coarse fill " + src] = nr_diffs
    x_syn = np.full(120, 10.0, dtype=np.float64)
    x_syn[10] = 500.0
    x_syn[60] = 45.0
    g_syn = np.ascontiguousarray(np.geomspace(1.0 / 256.0, 0.8, 1024, dtype=np.float64))
    z_syn_t = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    xs_d, gs_d, zs_d = cp.asarray(x_syn), cp.asarray(g_syn), cp.asarray(z_syn_t)
    sf_syn = 1.0
    ref_syn = zeng.run_baseline(
        "ZA_fp64", xs_d, gs_d, zs_d, len(x_syn), len(g_syn), float(x_syn.max()), sf_syn, False, 20
    )
    zg_syn = zeng.run_shared(
        xs_d,
        gs_d,
        zs_d,
        len(x_syn),
        len(g_syn),
        float(x_syn.max()),
        sf_syn,
        False,
        20,
        num_coarse_bins=1,
        splits=(8, 8),
    )
    ok_syn, _ = verify_rle_against_reference(
        zg_syn["runs"], zg_syn["offsets"], ref_syn["runs"], ref_syn["offsets"], 4, len(g_syn)
    )
    assert ok_syn, "Synthetic Z-Score interior extremum witness failed ZG_fp64!"
    out_ug_syn = cp.empty((len(g_syn), 4), dtype=cp.int32)
    k_z_ung(
        (1,),
        (128,),
        (
            xs_d,
            I32(len(x_syn)),
            gs_d,
            I32(len(g_syn)),
            zs_d,
            I32(len(g_syn)),
            F64(sf_syn),
            I32(0),
            I32(20),
            out_ug_syn,
        ),
    )
    _, syn_ung_diffs, syn_ung_max, syn_ung_smps = verify_dense_against_rle(
        out_ug_syn.get(), ref_syn["runs"], ref_syn["offsets"], 1, len(g_syn), 4
    )
    results["EWMA-Z synthetic equal endpoints"] = syn_ung_diffs
    G_z = 1 << 24
    g_z_np, _ = load_or_build_canonical_gains(G_z)
    g_z_dev = cp.asarray(g_z_np)
    for src in ("mawi", "power"):
        wl = make_zscore_workload(src, G_z)
        x_dev = cp.asarray(wl["x"])
        z_dev = cp.asarray(wl["z_thresholds"])
        T = wl["T"]
        ref_z = zeng.run_baseline(
            "ZA_fp64",
            x_dev,
            g_z_dev,
            z_dev,
            T,
            G_z,
            wl["max_x"],
            wl["sigma_floor"],
            wl["sample_seed"],
            wl["monitor_from"],
        )
        zg_z = zeng.run_shared(
            x_dev,
            g_z_dev,
            z_dev,
            T,
            G_z,
            wl["max_x"],
            wl["sigma_floor"],
            wl["sample_seed"],
            wl["monitor_from"],
        )
        ok_z, _ = verify_rle_against_reference(
            zg_z["runs"], zg_z["offsets"], ref_z["runs"], ref_z["offsets"], 4, G_z
        )
        assert ok_z

        bin_stride = G_z // 16384  # 1024

        out_nr = cp.empty((G_z, 4), dtype=cp.int32)
        ev0.record()
        k_z_nor(
            ((16384 + 127) // 128,),
            (128,),
            (
                x_dev,
                I32(T),
                g_z_dev,
                I32(G_z),
                z_dev,
                I32(bin_stride),
                F64(wl["sigma_floor"]),
                I32(int(wl["sample_seed"])),
                I32(wl["monitor_from"]),
                out_nr,
            ),
        )
        ev1.record()
        ev1.synchronize()
        nr_ms = float(cp.cuda.get_elapsed_time(ev0, ev1))
        _, nr_diffs, nr_max_d, nr_samp = verify_dense_against_rle(
            out_nr.get(), ref_z["runs"], ref_z["offsets"], 1, G_z, 4
        )
        del out_nr
        results["EWMA-Z coarse fill " + src] = nr_diffs
    # Original adaptive shortcut: fill a cell on equal (closed) endpoint codes,
    # otherwise split by four and evaluate the individual retained leaf gains.
    x = inputs("hourly", 1)
    b, t = x.shape
    g = grid(65536)
    xd, gd, zd = map(cp.asarray, (x, g, np.array([2.0, 3.0, 4.0, 5.0])))
    mu, m2, begin = zeng.compute_batched_seeds_gpu(xd, b, t, True, 64)
    exact = zeng.run_batched_unpruned_oracle(
        xd, gd, zd, mu, m2, cp.full(b, 1.0e-6), b, t, len(g), begin, 64
    )
    runs, ofs = exact["runs"], exact["offsets"]
    wrong = 0
    for a, e in zip(ofs[:-1], ofs[1:]):
        rr = runs[a:e]
        codes = np.repeat(rr[:, 2], rr[:, 1] - rr[:, 0])
        stack = [(start, start + 1024) for start in range(0, len(g), 1024)]
        while stack:
            l, h = stack.pop()
            r = min(len(g) - 1, h)
            if codes[l] == codes[r]:
                wrong += int(np.sum(codes[l:h] != codes[l]))
            elif h - l > 4:
                w = (h - l) // 4
                stack.extend((j, j + w) for j in range(l, h, w))
    results["EWMA-Z hourly equal endpoints"] = wrong
    print(json.dumps(results))


if __name__ == "__main__":
    main()
