"""Render Figure 1 (`fig_sensitivity_en.pdf`): coarse-grid alert plateaus missed on CESNET."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

HERE = Path(__file__).resolve().parent


def main() -> None:
    data = json.loads((HERE / "plot_data.json").read_text(encoding="utf8"))
    dest = Path(os.environ.get("PVLDB_FIGURE_DIR", HERE.parents[1] / "build/paper/figures"))
    dest.mkdir(parents=True, exist_ok=True)

    panel = data["sensitivity_panel"]
    case = json.loads((HERE / panel["record"]).read_text(encoding="utf8"))[panel["member"]]
    results = data["coarse_grids"]

    teal = "#11655e"
    rust = "#a3472b"
    ink = "#202a2b"
    gray = "#d8deda"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.7,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(7.0, 1.83), gridspec_kw={"width_ratios": [1.08, 1]}
    )
    fig.subplots_adjust(left=0.104, right=0.984, bottom=0.27, top=0.81, wspace=0.39)

    # Panel (a): Subnet #85 fine-grid plateaus between two adjacent 1,024-point coarse samples.
    finite = sorted({t for _, _, t in case["runs_in_gap_inclusive_indices"] if t != case["no_alert"]})
    outcomes = finite + [case["no_alert"]]
    ypos = {t: idx for idx, t in enumerate(outcomes)}
    for lo_idx, hi_idx, frame in case["runs_in_gap_inclusive_indices"]:
        grid = np.arange(lo_idx, hi_idx + 1)
        ax_left.scatter(
            grid, np.full(len(grid), ypos[frame]), s=4.5, color=teal, linewidths=0, zorder=2
        )

    lo_coarse, hi_coarse = case["coarse_indices"]
    ax_left.scatter(
        [lo_coarse, hi_coarse],
        [ypos[t] for t in case["coarse_frames"]],
        s=32,
        facecolors="white",
        edgecolors=rust,
        lw=1.35,
        zorder=3,
    )
    start, stop = case["missed_run_half_open"]
    ax_left.text(
        (start + stop - 1) / 2,
        ypos[case["missed_hour"]] + 0.19,
        f"{stop - start} gains",
        ha="center",
        color=teal,
        fontsize=7,
    )
    ax_left.set_xlim(lo_coarse - 3, hi_coarse + 3)
    ax_left.set_ylim(-0.45, len(outcomes) - 0.52)
    ax_left.set_yticks(range(len(outcomes)), [f"{f:,}" for f in finite] + ["No alert"])
    ax_left.set_xticks([lo_coarse, stop - 1, hi_coarse])
    ax_left.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax_left.set_title(
        "(a) Adjacent coarse samples on subnet #85", loc="left", fontsize=8.0, fontweight="bold", pad=7
    )
    ax_left.set_xlabel("Index on the 65,536-gain grid")
    ax_left.set_ylabel("First alert (hour)", labelpad=4)
    ax_left.grid(axis="y", color=gray, lw=0.5)
    ax_left.set_axisbelow(True)

    # Panel (b): Fraction of distinct finite alert hours missed across all 466 hourly byte streams.
    for pos, num_coarse in enumerate((64, 256, 1024)):
        rec = results[str(num_coarse)]
        pct = 100.0 * rec["missed_distinct_finite_frames"] / rec["fine_distinct_finite_frames"]
        ax_right.barh(pos, pct, height=0.39, color=teal, align="center")
        ax_right.text(pct + 1.35, pos, f"{pct:.1f}%", va="center", color=ink, fontsize=7.55)
        ax_right.text(
            78,
            pos,
            f"{rec['affected_subnets_finite_run']}/466",
            va="center",
            ha="center",
            color=ink,
            fontsize=7.55,
        )

    ax_right.set_title("(b) All 466 hourly byte streams", loc="left", fontsize=8.4, fontweight="bold", pad=7)
    ax_right.text(78, -0.72, "Subnets", ha="center", va="center", fontsize=7.0, color=ink)
    ax_right.set_xlim(0, 87)
    ax_right.set_ylim(2.45, -0.99)
    ax_right.set_yticks([0, 1, 2], ["64", "256", "1,024"])
    ax_right.set_xticks([0, 20, 40, 60])
    ax_right.spines["bottom"].set_bounds(0, 60)
    ax_right.set_xlabel("Distinct alert times missed (%)")
    ax_right.set_ylabel("Coarse gains", labelpad=2)

    for axis in (ax_left, ax_right):
        axis.spines[["right", "top"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#83928b")
        axis.tick_params(axis="both", which="major", length=2.3, pad=2.0)

    fig.savefig(dest / "fig_sensitivity_en.pdf", bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)


if __name__ == "__main__":
    main()
