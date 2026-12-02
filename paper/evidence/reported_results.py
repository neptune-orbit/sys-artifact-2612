"""Reconstruct the paper's recorded counts and time comparisons. No device calls."""

import json
import statistics
from fractions import Fraction
from pathlib import Path
import numpy as np
from study_paths import HERE, artifact_root

ROOT = artifact_root()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check():
    toy=[]
    for gain in (.2,.4,.6,.8):
        y=0.0
        states=[]
        for sample in (2.,5.,3.,8.,6.):
            y=float(Fraction(gain)*Fraction(sample)+Fraction((1-gain)*y))
            states.append(y)
        toy.append(next((i for i,v in enumerate(states) if v>4.5),len(states)))
    assert toy==[5,3,3,3]
    values=[]
    for fused in (True,False):
        y=0.0
        for sample in (.1,.8):
            term=Fraction(.1)*Fraction(sample)
            carry=(1.-.1)*y
            y=float((term if fused else Fraction(float(term)))+Fraction(carry))
        values.append(y>0.08900000000000001)
    assert values==[False,True]
    d = read(ROOT / "results/ewma_subnets.json")["datasets"]
    hourly = d["1h_n_bytes_466x4096"]
    host = read(ROOT / "results/host_and_external.json")
    plot = read(HERE.parent / "figure_source/plot_data.json")
    sweep = hourly["N_sweep"]
    assert [r["N"] for r in sweep] == [r["N"] for r in plot["sweep"]]
    rows = []
    for i, (gpu, fig) in enumerate(zip(sweep, plot["sweep"], strict=True)):
        N = gpu["N"]
        times = [gpu["methods"][k]["timing"]["median_ms"] for k in ("A_rle", "C_fw64", "D_fw4")]
        assert times == [fig["methods"][k]["timing"]["median_ms"] for k in ("A_rle", "C_fw64", "D_fw4")]
        assert all(host[k][i]["N"] == N for k in ("cpu", "torch_compile", "jax_scan", "numba"))
        cpu = host["cpu"][i]
        times += [cpu["CPU_A_ms"], cpu["CPU_C_fw4_ms"]]
        times += [
            host[k][i][col]["median_ms"]
            for k, col in (
                ("torch_compile", "compile_ms"),
                ("jax_scan", "lax_scan_ms"),
                ("numba", "numba_parallel_ms"),
            )
        ]
        rows.append([N, *times])
    for v, r in zip(plot["batch"], hourly["B_sweep_N65536"], strict=True):
        assert v["B"] == r["B"] and abs(v["A_over_D_fw4"] - r["A_over_D_fw4"]) < 0.001
    threshold = read(HERE / "threshold_work.json")
    for r, q, w in zip(
        hourly["quantile_breakdown_N65536"]["rows"],
        plot["threshold"],
        threshold["repeated_threshold"],
        strict=True,
    ):
        assert q["quantile"] == w["quantile"] == r["quantile"]
        assert w["A_ms_from_GPU_record"] == r["A_rle_ms"] == q["A_rle_ms"]
        assert w["D4_ms_from_GPU_record"] == r["D_fw4_ms"] == q["D_fw4_ms"]
        assert w["levels"][-1][6] == w["leaf_visits_per_lane"]
        assert sum(l[2] for l in w["levels"]) == w["all_levels_margin_failures_per_lane"]
        assert all(l[7] == 0 for l in w["levels"])
        assert abs(w["baseline_updates"] / (r["mean_frames_visited"] * 466 * 65536) - 1) < 0.0001
    front = hourly["frontier_width4"]
    assert [sum(w["levels"][i][4] for w in threshold["repeated_threshold"]) for i in range(5)] == front[
        "level_cell_counts"
    ]
    assert (
        sum(w["leaf_visits_per_lane"] for w in threshold["repeated_threshold"])
        == front["W_frame_visits"]
    )
    work = read(HERE / "endpoint_gaps.json")["units"]
    assert all(
        w["unresolved_cell_symmetric_difference_from_bytes_by_level"] == [0, 0, 0] for w in work.values()
    )
    assert work["bytes"]["levels"][0]["maximum_strictly_after_common_hit"] == 38679
    caps = read(ROOT / "results/crossover.json")
    for name, meta in caps.items():
        for fig, raw in zip(plot["caps"][name], meta["caps"], strict=True):
            assert fig["block_cap_128t"] == raw["block_cap_128t"]
            assert abs(fig["crossover_M_interp"] - raw["crossover_M_interp"]) < 1
    output = read(ROOT / "results/output_and_splits.json")
    singles = {(row["source"],row["G"]):row for row in output["EWMA_streams_and_windows"] if row["B"]==1}
    for source in ("mawi","power"):
        medians=[]
        for gains in (2**22,2**27):
            row=singles[source,gains]
            assert row["leaf_width"]==64
            timing=row["device_input_to_host_rle_D"]
            assert abs(statistics.median(timing["reps_ms"])-timing["median_ms"])<.0011
            medians.append(timing["median_ms"])
        print(f"{source}: device input to host RLE at width 64, {medians[0]:.2f} to {medians[1]:.2f} ms.")
    assert set(output["cells"]) == {"A_dense", "A_rle", "C_dense", "C_rle", "D_dense", "D_rle"}
    for v in output["cells"].values():
        assert abs(statistics.median(v["reps_ms"]) - v["median_ms"]) <= 0.0011
    print(
        f"Reconstructed {len(rows)} grid sizes in Table 4, both Figure 3 capacity sweeps, "
        f"all four thresholds in Figure 4 and {len(output['cells'])} latency rows in Table 6."
    )
    return rows


if __name__ == "__main__":
    check()
