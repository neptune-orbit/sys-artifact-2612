"""Render Figure 2 (`fig2_twobound.pdf`) from the recorded GPU board-power trace on CPU."""

from __future__ import annotations

import json
import math
import os
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
EPS = 2.0**-52
MIN_SUBNORMAL = 2.0**-1074
Q = Fraction.from_float


def fma64(a: float, b: float, c: float) -> float:
    """Evaluate IEEE-754 binary64 fused multiply-add `RN(a * b + c)`."""
    if hasattr(math, "fma"):
        return math.fma(a, b, c)
    return float(Q(a) * Q(b) + Q(c))


def round_directed(exact_val: Fraction, upward: bool) -> float:
    """Round an exact rational outward (`RU` if `upward` else `RD`) in binary64."""
    approx = float(exact_val)
    if (upward and Q(approx) < exact_val) or (not upward and Q(approx) > exact_val):
        return math.nextafter(approx, math.inf if upward else -math.inf)
    return approx


def ru(val: Fraction) -> float:
    return round_directed(val, True)


def rd(val: Fraction) -> float:
    return round_directed(val, False)


def ewma_trace(data: np.ndarray, gain: float, initial: float = 0.0) -> np.ndarray:
    """Advance one-sided binary64 FMA EWMA across `data`."""
    state = initial
    out: list[float] = []
    for sample in data:
        state = fma64(gain, float(sample), (1.0 - gain) * state)
        out.append(state)
    return np.asarray(out)


def first_zscore_alert(data: np.ndarray, gain: float, floor: float) -> int:
    """Return the first cold-seeded EWMA-Z crossing frame at multiplier kappa = 2."""
    mu = ewma_trace(data, gain, float(data[0]))
    second = ewma_trace(data * data, gain, float(data[0]) * float(data[0]))
    hits = np.flatnonzero((data - mu) ** 2 > 4.0 * np.maximum(floor, second - mu * mu))
    return int(hits[0]) if hits.size else len(data)


def radius_step(
    radius: float,
    sample: float,
    center_state: float,
    cw: float,
    half_width: float,
    decay_factor: float,
) -> float:
    """Advance the §3.3 centered moment error radius by one frame under directed rounding."""
    deviation = ru(abs(Q(sample) - Q(center_state)))
    magnitude = ru(Q(abs(center_state)) + Q(ru(Q(cw) * Q(abs(sample)))))
    local_budget = ru(Q(16.0 * EPS) * Q(magnitude) + Q(8.0 * MIN_SUBNORMAL))
    transport = ru(Q(decay_factor) * Q(radius) + Q(ru(Q(half_width) * Q(deviation))))
    return ru(Q(transport) + Q(local_budget))


def magnitude_bounds(lo: float, hi: float) -> tuple[float, float]:
    """Enclose `|v|` for `v in [lo, hi]`."""
    return max(0.0, lo, -hi), max(-lo, hi)


def interval_score_curves(
    data: np.ndarray, left_gain: float, right_gain: float, floor: float
) -> np.ndarray:
    """Compute outward-rounded squared-residual and threshold bands over `[left_gain, right_gain]`."""
    center_g = 0.5 * (left_gain + right_gain)
    half_w = max(ru(Q(center_g) - Q(left_gain)), ru(Q(right_gain) - Q(center_g)))
    cw = ru(Q(center_g) + Q(half_w))
    factor = ru(Q(1.0 + 8.0 * EPS) * Q(ru(Q(1.0) - Q(left_gain))))

    mu = float(data[0])
    second = mu * mu
    err_mu = 0.0
    err_second = 0.0
    curves: list[list[float]] = []

    for x in map(float, data):
        xx = x * x
        err_mu = radius_step(err_mu, x, mu, cw, half_w, factor)
        err_second = radius_step(err_second, xx, second, cw, half_w, factor)
        mu = fma64(center_g, x, (1.0 - center_g) * mu)
        second = fma64(center_g, xx, (1.0 - center_g) * second)

        mu_lo, mu_hi = rd(Q(mu) - Q(err_mu)), ru(Q(mu) + Q(err_mu))
        diff_lo, diff_hi = magnitude_bounds(rd(Q(x) - Q(mu_hi)), ru(Q(x) - Q(mu_lo)))
        abs_mu_lo, abs_mu_hi = magnitude_bounds(mu_lo, mu_hi)

        var_lo = max(floor, rd(Q(rd(Q(second) - Q(err_second))) - Q(ru(Q(abs_mu_hi) ** 2))))
        var_hi = max(floor, ru(Q(ru(Q(second) + Q(err_second))) - Q(rd(Q(abs_mu_lo) ** 2))))
        curves.append(
            [
                rd(Q(diff_lo) ** 2),
                ru(Q(diff_hi) ** 2),
                rd(Q(4.0) * Q(var_lo)),
                ru(Q(4.0) * Q(var_hi)),
            ]
        )
    return np.asarray(curves)


def render(head: np.ndarray, window: np.ndarray, recorded: dict, dest: Path) -> None:
    """Verify the Figure 2 crossing frames and save `fig2_twobound.pdf`."""
    floor = float.fromhex(recorded["floor_hex"])
    gains = recorded["gains"]
    times = [first_zscore_alert(window, g, floor) for g in gains]
    assert times == [61, 60, 61]

    left_g, right_g = recorded["child"]
    bands = interval_score_curves(window, left_g, right_g, floor)
    dl, dh, rl, rh = bands.T
    possible = np.flatnonzero(dh >= rl)
    first = int(possible[0])
    assert first == 61 and dl[first] > rh[first]

    q_left, q_right = 0.055, 0.082
    y_left = ewma_trace(head, q_left)
    peak_right = np.maximum.accumulate(ewma_trace(head, q_right))
    threshold_w = 86.0
    hit_frame = 76
    margin = ru(
        Q(64.0 * EPS)
        * Q(ru(Q(1.0) / Q(q_left)))
        * Q(ru(Q(1.0) + Q(float.fromhex(recorded["full_max_hex"]))))
    )
    assert threshold_w - peak_right[hit_frame - 1] > margin
    assert y_left[hit_frame] - threshold_w > margin

    teal, blue, rust = "#11655e", "#404f74", "#a3472b"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.25,
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.05, 1.9))
    fig.subplots_adjust(left=0.072, right=0.982, bottom=0.28, top=0.84, wspace=0.51)
    for ax in (ax_a, ax_b, ax_c):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#dce2df", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(which="major", length=2.5, pad=2.1)

    frames_a = np.arange(66, 80)
    ax_a.axhline(threshold_w, color=rust, lw=1.0, ls="--", label="$h=86$")
    ax_a.axvline(hit_frame, color="#909990", lw=0.7, ls=":")
    ax_a.plot(frames_a, peak_right[frames_a], label=r"$M_t(g_R)$", color=blue, lw=1.5)
    ax_a.plot(frames_a, y_left[frames_a], label=r"$y_t(g_L)$", color=teal, lw=1.5)
    ax_a.scatter(
        [hit_frame - 1, hit_frame],
        [peak_right[hit_frame - 1], y_left[hit_frame]],
        color=[blue, teal],
        s=15,
        zorder=3,
    )
    ax_a.set_title("(a) EWMA endpoints", loc="left", fontsize=8, weight="bold")
    ax_a.set_xlabel("Frame")
    ax_a.set_ylabel("State (W)")
    ax_a.legend(loc="upper left", fontsize=6, frameon=False, handlelength=1.3)

    ax_b.axhline(61, color=blue, ls="--", lw=0.8, zorder=1)
    ax_b.scatter(gains, times, c=[blue, rust, blue], s=26, zorder=2)
    ax_b.set_ylim(59.6, 61.45)
    ax_b.set_yticks([60, 61])
    ax_b.set_xticks(gains, [".015", ".035", ".065"])
    ax_b.set_title("(b) An earlier interior alert", loc="left", fontsize=8, weight="bold")
    ax_b.set_xlabel("Smoothing gain")
    ax_b.set_ylabel("First alert frame")

    frames_c = np.arange(55, 63)
    for lower, upper, color, label in (
        (dl, dh, teal, "Squared residual"),
        (rl, rh, blue, "Threshold"),
    ):
        ax_c.fill_between(frames_c, lower[frames_c], upper[frames_c], color=color, alpha=0.20)
        ax_c.plot(frames_c, lower[frames_c], color=color, ls="--", lw=0.8)
        ax_c.plot(frames_c, upper[frames_c], color=color, lw=1.35, label=label)
    ax_c.axvline(first, color=rust, ls=":", lw=0.8)
    ax_c.scatter([first], [dl[first]], color=teal, s=16, zorder=4)
    ax_c.set_title("(c) Bounds on the child", loc="left", fontsize=8, weight="bold")
    ax_c.set_xlabel("Frame")
    ax_c.set_ylabel(r"Score terms (W$^2$)")
    ax_c.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax_c.legend(loc="upper left", fontsize=5.9, frameon=False)

    fig.savefig(dest / "fig2_twobound.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(
        "Figure 2: EWMA crossing",
        hit_frame,
        "Z-score frames",
        times,
        "child first possible and definite",
        first,
    )


def main() -> None:
    root = Path(os.environ.get("PVLDB_ARTIFACT", HERE.parents[1]))
    item = json.loads((HERE / "interval_plot_input.json").read_text(encoding="utf8"))
    head = np.array([float.fromhex(v) for v in item["panel_a_samples_hex"]])
    window = np.array([float.fromhex(v) for v in item["panel_bc_samples_hex"]])
    power_file = root / "data/power_long_100ms.npy"
    if power_file.is_file():
        data = np.load(power_file, allow_pickle=False)
        assert np.array_equal(head, data[:80])
        assert np.array_equal(window, data[item["start"] : item["stop"]])
        assert data.max() == float.fromhex(item["full_max_hex"])
    dest = Path(os.environ.get("PVLDB_FIGURE_DIR", root / "build/paper/figures"))
    dest.mkdir(parents=True, exist_ok=True)
    render(head, window, item, dest)


if __name__ == "__main__":
    main()
