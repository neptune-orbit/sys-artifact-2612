"""Verify Figure 1(b) and §5.2 coarse-grid miss counts against the full 65,536-gain RLE map."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def distribution(values: list[float | int]) -> dict[str, float | int]:
    """Return count, min, median, 90th percentile, and max for a nonempty sample list."""
    if not values:
        return {"n": 0}
    arr = np.asarray(values)
    return {
        "n": len(values),
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "p90": float(np.quantile(arr, 0.9)),
        "max": float(arr.max()),
    }


def analyze_coarse_grid(
    runs: np.ndarray,
    offsets: np.ndarray,
    gains: np.ndarray,
    entity_ids: np.ndarray,
    num_coarse: int,
) -> dict:
    """Compare an equally spaced `num_coarse` index subsample against the 65,536-point RLE map."""
    horizon = 4096
    idx = np.rint(np.linspace(0, len(gains) - 1, num_coarse)).astype(np.int64)
    counts = {
        "fine_distinct_finite_frames": 0,
        "missed_distinct_finite_frames": 0,
        "unsampled_no_hit_runs": 0,
        "finite_runs_between_two_no_hits": 0,
    }
    affected_runs: set[str] = set()
    affected_frames: set[str] = set()
    widths: list[int] = []
    gain_spans: list[float] = []
    nearest_both: list[int] = []
    nearest_one: list[int] = []

    for group, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        subnet_idx, _ = divmod(group, 4)
        lo, hi, frames = runs[begin:end].T
        assert lo[0] == 0 and hi[-1] == len(gains) and np.array_equal(hi[:-1], lo[1:])
        assert np.all(lo < hi) and np.all(frames[:-1] != frames[1:])
        assert np.all((frames >= 0) & (frames <= horizon))

        coarse = frames[np.searchsorted(hi, idx, side="right")]
        fine_values = np.unique(frames[frames < horizon])
        missing = np.setdiff1d(fine_values, coarse)
        counts["fine_distinct_finite_frames"] += len(fine_values)
        counts["missed_distinct_finite_frames"] += len(missing)
        if missing.size:
            affected_frames.add(str(entity_ids[subnet_idx]))

        right = np.searchsorted(idx, lo, side="left")
        hidden = idx[right] >= hi
        counts["unsampled_no_hit_runs"] += int(np.sum(hidden & (frames == horizon)))

        for run_pos in np.flatnonzero(hidden & (frames < horizon)):
            affected_runs.add(str(entity_ids[subnet_idx]))
            cell = right[run_pos] - 1
            left_ans = int(coarse[cell])
            right_ans = int(coarse[cell + 1])
            true_ans = int(frames[run_pos])
            widths.append(int(hi[run_pos] - lo[run_pos]))
            gain_spans.append(float(gains[hi[run_pos] - 1] - gains[lo[run_pos]]))
            finite_neighbors = [v for v in (left_ans, right_ans) if v < horizon]
            if len(finite_neighbors) == 2:
                nearest_both.append(min(abs(true_ans - v) for v in finite_neighbors))
            elif len(finite_neighbors) == 1:
                nearest_one.append(abs(true_ans - finite_neighbors[0]))
            else:
                counts["finite_runs_between_two_no_hits"] += 1

    return {
        **counts,
        "affected_subnets_finite_run": len(affected_runs),
        "affected_subnets_missing_distinct_frame": len(affected_frames),
        "unweighted_finite_run_width_grid_points": distribution(widths),
        "unweighted_finite_run_gain_span": distribution(gain_spans),
        "min_hours_to_two_finite_endpoints": distribution(nearest_both),
        "hours_to_only_finite_endpoint": distribution(nearest_one),
    }


def main() -> None:
    folder = Path(__file__).resolve().parent
    expected = json.loads((folder / "plot_data.json").read_text(encoding="utf8"))["coarse_grids"]
    with np.load(folder / "hourly_bytes_rle.npz", allow_pickle=False) as archive:
        for num_coarse in (64, 256, 1024):
            result = analyze_coarse_grid(
                archive["runs"],
                archive["offsets"],
                archive["gains"],
                archive["entity_ids"],
                num_coarse,
            )
            assert result == expected[str(num_coarse)], num_coarse
            print(
                num_coarse,
                result["missed_distinct_finite_frames"],
                result["affected_subnets_finite_run"],
                result["min_hours_to_two_finite_endpoints"],
            )


if __name__ == "__main__":
    main()
