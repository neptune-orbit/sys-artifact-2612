"""Reconstruct Table 3(b), Table 7(b), and the subnet #85 reverse lookup in §5.2."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

from study_paths import HERE, hourly_map


def verify_paired_timings(record: dict) -> tuple[float, float]:
    """Validate 10 alternating paired blocks, 0-diff outputs, and reported medians."""
    names = record["methods"]
    rows = record["samples"]
    assert len(names) == 2 and len(record["orders"]) == 10
    for idx, order in enumerate(record["orders"]):
        expected_order = names if idx % 2 == 0 else names[::-1]
        assert order == expected_order

    first_name, second_name = names
    totals = {m: [r["total_ms"] for r in rows[m]] for m in names}
    assert all(len(v) == 10 for v in totals.values())
    assert record["complete_output_differences"] == 0

    medians = {m: statistics.median(v) for m, v in totals.items()}
    paired_ratios = [
        x / y for x, y in zip(totals[first_name], totals[second_name], strict=True)
    ]
    assert medians == record["medians_ms"]
    assert medians[first_name] / medians[second_name] == record["ratio_first_over_second"]
    assert [min(paired_ratios), max(paired_ratios)] == record["paired_ratio_range"]
    assert sum(v > 1.0 for v in paired_ratios) == record["second_faster_pairs"]
    return medians[first_name], medians[second_name]


def check() -> None:
    """Reconstruct Table 3(b), Table 7(b), and the subnet #85 hour-[1970, 1971) lookup."""
    data = json.loads((HERE / "paired_extensions.json").read_text(encoding="utf8"))

    print("Table 3(b), two candidates / running-peak endpoints (ms)")
    for row in data["ewma"].values():
        res_two, res_ep = verify_paired_timings(row["resident"])
        host_two, host_ep = verify_paired_timings(row["host_with_fresh_workspace"])
        work = row["work"]
        for method_work in work.values():
            assert method_work["leaf_cells"] == method_work["unresolved_by_level"][-1]
        assert work["two_candidate"]["equal_frame_margin_failures_by_level"] is None
        margins = work["endpoints"]["equal_frame_margin_failures_by_level"]
        assert len(margins) == len(work["endpoints"]["unresolved_by_level"])
        assert row["output_bytes"] == row["reference_runs"] * 12 + row["reference_offsets"] * 4
        print(
            f"{row['metric']}, N={row['G']}, leaf={row['leaf_width']}: "
            f"resident {res_two:.2f}/{res_ep:.2f}, host {host_two:.2f}/{host_ep:.2f}, "
            f"final unresolved {work['two_candidate']['leaf_cells']}/{work['endpoints']['leaf_cells']}, "
            f"leaf frames {work['two_candidate']['leaf_frame_visits']}/"
            f"{work['endpoints']['leaf_frame_visits']}, endpoint margin-only {sum(margins)}"
        )

    z_case = data["ewma_z"]
    sel_ms, mid_ms = verify_paired_timings(z_case["timings"])
    assert all(v["leaf_width"] == z_case["leaf_width"] for v in z_case["work"].values())
    print(
        f"Table 7(b), selected corners / midpoint {sel_ms:.2f}/{mid_ms:.2f} ms, "
        f"leaves {z_case['work']['selected']['level_unresolved_counts'][-1]}/"
        f"{z_case['work']['affine0']['level_unresolved_counts'][-1]}, "
        f"{z_case['reference_runs']:,} host runs."
    )

    # §5.2 reverse query on subnet #85 at the 90th-percentile threshold (lane 1):
    # selecting first-alert hour [1970, 1971) returns [40039, 40061) on the fine grid,
    # whereas the 1,024-point coarse grid misses that hour completely.
    with np.load(hourly_map(), allow_pickle=False) as archive:
        group_idx = 4 * int(np.flatnonzero(archive["entity_ids"] == "85")[0]) + 1
        runs = archive["runs"][archive["offsets"][group_idx] : archive["offsets"][group_idx + 1]]
        gains = archive["gains"]
    matched_runs = runs[(runs[:, 2] >= 1970) & (runs[:, 2] < 1971)]
    coarse_indices = np.rint(np.linspace(0, len(gains) - 1, 1024)).astype(int)
    coarse_frames = runs[np.searchsorted(runs[:, 1], coarse_indices, side="right"), 2]
    assert matched_runs.tolist() == [[40039, 40061, 1970]]
    assert np.count_nonzero((coarse_frames >= 1970) & (coarse_frames < 1971)) == 0
    print("Subnet 85, recorded hour [1970,1971): 22 fine-grid gains, zero coarse-grid gains.")


if __name__ == "__main__":
    check()
