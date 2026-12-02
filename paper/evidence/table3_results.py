"""Reconstruct the matched Table 3(a) interval comparisons and §5.4 host-to-host timings.

Reads `table3_measurements.json`, `table3_work.json`, and
`results/interval_counts_and_settings.json` on CPU without requiring a GPU.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check() -> None:
    """Verify Williams block balance, 0-diff outputs, stage medians, and paired ratios."""
    matched = json.loads((HERE / "table3_measurements.json").read_text(encoding="utf8"))
    replay = json.loads((HERE / "table3_work.json").read_text(encoding="utf8"))

    methods = ("box", "four_corner", "two_candidate", "endpoints")
    orders = matched["orders"]
    samples = matched["device_samples"]

    # Ten Williams-balanced blocks over five methods: each method appears twice
    # per slot and every ordered adjacent pair appears twice across all blocks.
    assert set(samples) == {*methods, "early_stop"}
    assert len(orders) == 10 and all(
        set(order) == set(samples) and len(order) == 5 for order in orders
    )
    for position in zip(*orders, strict=True):
        assert set(Counter(position).values()) == {2}
    assert set(Counter(pair for row in orders for pair in zip(row, row[1:])).values()) == {2}
    assert matched["complete_map_differences"] == replay["complete_map_differences"] == 0

    config = matched["configuration"]
    assert config["B"] * config["G"] * config["K"] == 122_159_104
    assert 12 * matched["runs"] + 4 * matched["offsets"] == matched["result_bytes"]

    times: dict[str, dict[str, float]] = {}
    labels = ("box", "four candidates", "two candidates", "endpoints")
    print("Table 3(a), resident inputs through full host RLE, milliseconds")
    print(
        "interval test    leaves   constant    leaf frames     coarse    split     leaf   return      total (MAD)"
    )
    for method, label in zip(methods, labels, strict=True):
        rows = sorted(samples[method], key=lambda row: row["total_ms"])
        assert len(rows) == 10
        stages = {key: statistics.median(r[key] for r in rows) for key in rows[0]}
        times[method] = stages
        mad = statistics.median(abs(r["total_ms"] - stages["total_ms"]) for r in rows)
        work = matched["work_counts"][method]
        leaf_cells = work["unresolved_by_level"][-1]
        assert leaf_cells * config["leaf_width"] == work["leaf_query_instances"]
        print(
            f"{label:15s} {leaf_cells:7,d} {work['constant_answer_leaf_cells']:10,d} "
            f"{work['leaf_frame_visits']:14,d} {stages['bound_ms']:8.2f} "
            f"{stages['tree_ms']:8.2f} {stages['leaf_ms']:8.2f} "
            f"{stages['output_total_ms']:8.2f} {stages['total_ms']:10.2f} ({mad:.2f})"
        )

    early_stop_totals = [r["total_ms"] for r in samples["early_stop"]]
    print(f"Per-gain early stop: {statistics.median(early_stop_totals):,.2f} ms")

    two, ep = times["two_candidate"], times["endpoints"]
    ratios = [
        a["total_ms"] / b["total_ms"]
        for a, b in zip(samples["two_candidate"], samples["endpoints"], strict=True)
    ]
    assert ratios == matched["device_paired_ratios"]["two_candidate_over_endpoints"]["paired_ratios"]

    # Four-candidate and two-candidate bounds leave the exact same unresolved cells.
    for level_diff in replay["unresolved_set_intersections"]["four_corner_vs_two_candidate"]:
        assert level_diff["first_only"] == level_diff["second_only"] == 0
    assert replay["probe_frame_visits"]["four_corner"] == replay["probe_frame_visits"]["two_candidate"]

    comparisons = list(zip(samples["two_candidate"], samples["endpoints"], strict=True))
    probe_savings = [
        (a["bound_ms"] + a["tree_ms"]) - (b["bound_ms"] + b["tree_ms"]) for a, b in comparisons
    ]
    leaf_savings = [a["leaf_ms"] - b["leaf_ms"] for a, b in comparisons]
    assert min(probe_savings) > 0 and min(leaf_savings) > 0

    counts = matched["work_counts"]
    visits_saved = (
        1.0 - counts["endpoints"]["leaf_frame_visits"] / counts["two_candidate"]["leaf_frame_visits"]
    )
    print(
        f"Two candidates / endpoints: {two['total_ms'] / ep['total_ms']:.2f}x; "
        f"paired range {min(ratios):.2f}–{max(ratios):.2f}x; "
        f"{100 * visits_saved:.2f}% fewer leaf frame visits."
    )
    print(
        f"Median paired savings: probing and splitting {statistics.median(probe_savings):.2f} ms, "
        f"leaves and emission {statistics.median(leaf_savings):.2f} ms. "
        f"Output medians: {two['output_total_ms']:.3f} and {ep['output_total_ms']:.3f} ms."
    )

    # §5.4 host-to-host paired session (10 alternating pairs, prepared host arrays to host RLE).
    host = matched["host_job"]
    assert host["complete_map_differences"] == 0 and host["shared_leaf_width"] == 4
    assert Counter(r[0] for r in host["orders"]) == {"early_stop": 5, "time_parallel": 5}
    host_a = [r["total_ms"] for r in host["samples"]["early_stop"]]
    host_d = [r["total_ms"] for r in host["samples"]["time_parallel"]]
    paired = [x / y for x, y in zip(host_a, host_d, strict=True)]
    assert paired == host["A_over_D"]["paired_ratios"]
    print(
        f"Prepared host arrays to full host RLE: early stop {statistics.median(host_a):,.2f} ms; "
        f"time-parallel sharing {statistics.median(host_d):.2f} ms; ratio of medians "
        f"{statistics.median(host_a) / statistics.median(host_d):.2f}x; "
        f"paired range {min(paired):.2f}–{max(paired):.2f}x."
    )

    # §5.3 small-grid comparison under original buffer reservation at width 4.
    panel = json.loads(
        (HERE.parents[1] / "results/interval_counts_and_settings.json").read_text(encoding="utf8")
    )
    print("Section 5.3, separate original-buffer small-grid timings, early stop / endpoints (ms)")
    for setting in panel["configs"].values():
        assert setting["total_queries_BNK"] == config["B"] * setting["N"] * config["K"]
        values = [setting["methods"][k]["timing"]["median_ms"] for k in ("A_rle", "C_rle")]
        print(
            f"{setting['N']:6,d} gains, leaf width {setting['w_leaf']:2d}: "
            + ", ".join(f"{x:,.2f}" for x in values)
        )


if __name__ == "__main__":
    check()
