"""Render Figure 3 (`fig_scaling_en.pdf`) and Figure 4 (`fig_thresholds_en.pdf`)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def style_axis(ax) -> None:
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#87908d")
    ax.grid(axis="y", color="#dce2df", lw=0.55)
    ax.set_axisbelow(True)
    ax.tick_params(which="major", length=2.5, pad=2.0)


def main() -> None:
    data = json.loads((HERE / "plot_data.json").read_text(encoding="utf8"))
    dest = Path(os.environ.get("PVLDB_FIGURE_DIR", HERE.parents[1] / "build/paper/figures"))
    dest.mkdir(parents=True, exist_ok=True)

    sweep = data["sweep"]
    batch = data["batch"]
    threshold = data["threshold"]
    caps = data["caps"]
    colors = ["#424c5d", "#a3472b", "#11655e"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.3,
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
            "axes.titleweight": "bold",
        }
    )

    # Figure 3: Grid-resolution sweep, subnet-count scaling, and SM-capped scan crossover.
    fig, axs = plt.subplots(1, 3, figsize=(7.05, 1.98))
    fig.subplots_adjust(left=0.073, right=0.982, top=0.81, bottom=0.265, wspace=0.49)
    ax_a, ax_b, ax_c = axs
    for ax in axs:
        style_axis(ax)

    for idx, (method_key, label) in enumerate((("A_rle", "A"), ("C_fw64", "C"), ("D_fw4", "D"))):
        ax_a.plot(
            range(6),
            [r["methods"][method_key]["timing"]["median_ms"] for r in sweep],
            color=colors[idx],
            lw=1.5,
            marker=("o", "s", "^")[idx],
            ms=3,
            label=label,
        )
    ax_a.set_yscale("log")
    ax_a.set_ylim(1.45, 2600)
    ax_a.set_yticks([2, 10, 100, 1000], ["2", "10", "100", "1k"])
    ax_a.set_xticks([0, 2, 4, 5], ["64", "1k", "16k", "65k"])
    ax_a.legend(
        loc="upper left",
        ncol=3,
        handlelength=0.9,
        columnspacing=0.55,
        borderpad=0.05,
        fontsize=6.5,
        frameon=False,
    )
    ax_a.set_title("(a) Inputs on GPU", loc="left", fontsize=8, pad=7)
    ax_a.set_xlabel("Gains per stream")
    ax_a.set_ylabel("Latency (ms)")

    subnet_counts = [r["B"] for r in batch]
    ax_b.set_xscale("log", base=2)
    ax_b.plot(
        subnet_counts,
        [r["A_over_D_fw4"] for r in batch],
        marker="o",
        ms=3.8,
        color=colors[2],
        lw=1.7,
    )
    ax_b.set_xticks(subnet_counts, [str(r["B"]) for r in batch])
    ax_b.set_ylim(0, 100)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Distinct subnets")
    ax_b.set_ylabel("Speedup A/D")
    ax_b.set_title("(b) Fixed 65,536 gains", loc="left", fontsize=8, pad=7)

    for idx, (gpu_name, rows) in enumerate(caps.items()):
        ax_c.vlines(
            [r["block_cap_128t"] for r in rows],
            [r["bracket_M"][0] / 1000.0 for r in rows],
            [r["bracket_M"][1] / 1000.0 for r in rows],
            color=colors[2 - idx],
            alpha=0.65,
            lw=1.1,
            linestyles=("solid", "dashed")[idx],
            zorder=1,
        )
        ax_c.plot(
            [r["block_cap_128t"] for r in rows],
            [r["crossover_M_interp"] / 1000.0 for r in rows],
            color=colors[2 - idx],
            marker=("o", "s")[idx],
            lw=1.5,
            ms=3.2,
            label=gpu_name,
        )
    ax_c.set_title("(c) Scan crossover", loc="left", fontsize=8, pad=7)
    ax_c.set_xlabel("Concurrent block limit")
    ax_c.set_ylabel("Trajectories (thousands)")
    ax_c.set_xticks([64, 272, 432, 680], ["64", "272", "432", "680"])
    ax_c.set_ylim(0, 69)
    ax_c.set_yticks([0, 16, 32, 48, 64])
    ax_c.legend(loc="lower right", frameon=False, borderpad=0.04, fontsize=6.35, handlelength=1.0)
    fig.savefig(dest / "fig_scaling_en.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    # Figure 4: Alert-threshold quantile sweep and untimed per-threshold work breakdown.
    work = json.loads((HERE.parent / "evidence/threshold_work.json").read_text(encoding="utf8"))[
        "repeated_threshold"
    ]
    assert [q["quantile"] for q in work] == [q["quantile"] for q in threshold]

    fig, (ax_lat, ax_tbl) = plt.subplots(
        1, 2, figsize=(7.05, 2.05), gridspec_kw={"width_ratios": [0.90, 1.47]}
    )
    fig.subplots_adjust(left=0.088, right=0.985, top=0.84, bottom=0.30, wspace=0.26)
    style_axis(ax_lat)

    x_pos = np.arange(4)
    for idx, (key, label) in enumerate((("A_rle_ms", "A"), ("C_fw64_ms", "C"), ("D_fw4_ms", "D"))):
        ax_lat.plot(
            x_pos,
            [row[key] for row in threshold],
            color=colors[idx],
            lw=1.65,
            marker=("o", "s", "^")[idx],
            ms=4,
            label=label,
        )
    ax_lat.set_yscale("log")
    ax_lat.set_ylim(2, 2000)
    ax_lat.set_yticks([3, 10, 100, 1000], ["3", "10", "100", "1k"])
    tick_labels = [
        f"{q_lbl}\n{100.0 * row['active_frame_ratio']:.1f}%"
        for q_lbl, row in zip(("0.50", "0.90", "0.99", "0.999"), threshold, strict=True)
    ]
    ax_lat.set_xticks(x_pos, tick_labels)
    ax_lat.set_xlabel("Threshold quantile / frames visited by A")
    ax_lat.set_ylabel("Latency (ms)")
    ax_lat.legend(
        loc="upper left",
        ncol=3,
        frameon=False,
        borderpad=0.03,
        columnspacing=0.8,
        fontsize=6.5,
        handlelength=1.05,
    )
    ax_lat.set_title("(a) Latency to host output", loc="left", fontsize=8, pad=6)

    ax_tbl.set_axis_off()
    ax_tbl.set_title("(b) Work at each threshold (untimed replay)", loc="left", fontsize=8, pad=6)
    row_text = [
        ["Threshold quantile", "0.50", "0.90", "0.99", "0.999"],
        ["Interval tests", *[f"{sum(v[0] for v in q['levels']):,}" for q in work]],
        ["Equal at root", *[f"{q['root_equal_per_lane']:,}" for q in work]],
        ["Equal, gap too small", *[str(q["all_levels_margin_failures_per_lane"]) for q in work]],
        ["Unresolved leaves", *[f"{q['unresolved_leaves_per_lane']:,}" for q in work]],
        ["A shared updates (bn)", *[f"{q['baseline_updates'] / 1e9:.2f}" for q in work]],
        ["D leaf frames, 4 lanes (M)", *[f"{4 * q['leaf_visits_per_lane'] / 1e6:.2f}" for q in work]],
    ]
    table = ax_tbl.table(
        cellText=row_text,
        colWidths=[0.38, 0.155, 0.155, 0.155, 0.155],
        cellLoc="right",
        bbox=(0, -0.02, 1, 1.02),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.0)
    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.visible_edges = "B" if row_idx in (0, len(row_text) - 1) else ""
        cell.set_edgecolor("#82928c")
        cell.set_linewidth(0.55)
        cell.PAD = 0.025
        if col_idx == 0:
            cell.get_text().set_ha("left")
        if row_idx == 0:
            cell.get_text().set_weight("bold")

    fig.savefig(dest / "fig_thresholds_en.pdf", bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)


if __name__ == "__main__":
    main()
