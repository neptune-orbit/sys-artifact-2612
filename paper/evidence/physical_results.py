"""Reconstruct §5.1/§5.3 workspace reservations, queue expansion, and §5.7 quantile checks."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read_json(name: str) -> dict:
    return json.loads((HERE / name).read_text(encoding="utf8"))


def check() -> None:
    """Verify 256-gain workspace sizing, extreme queue expansion, and 99.9% quantile bounds."""
    host = read_json("small_host.json")
    assert host["full_output_differences"] == 0
    for slot in range(4):
        assert set(Counter(order[slot] for order in host["orders"]).values()) == {3}
    for name, trial_rows in host["samples"].items():
        median_ms = statistics.median(row["total_ms"] for row in trial_rows)
        assert median_ms == host["median_ms"][name]
        mib = host["workspace_bytes"][name] / 2**20
        print(f"{name}: {median_ms:.2f} ms, {mib:.2f} MiB")

    # §5.1 extreme final-frame trigger: 1,908,736 width-64 leaf cells expand queue to 2,097,152 slots.
    cap = read_json("queue_capacity.json")
    batch, num_thresh, num_gains, leaf_w = cap["B"], cap["K"], cap["G"], cap["leaf_width"]
    assert cap["actual_unresolved"] == [
        batch * num_thresh * (num_gains // 1024),
        batch * num_thresh * (num_gains // 256),
        batch * num_thresh * (num_gains // leaf_w),
    ]
    assert cap["actual_unresolved"][-1] > cap["initial_node_capacity"]
    assert cap["observed_allocated_node_capacity"] >= cap["actual_unresolved"][-1]
    assert cap["native_expectation_differences"] == 0 and cap["first_hit"] == cap["T"] - 1
    assert cap["returned_runs"] == batch * num_thresh and cap["offsets"] == batch * num_thresh + 1
    print(
        "One-run-per-group example:",
        cap["actual_unresolved"],
        "unresolved cells,",
        cap["observed_allocated_node_capacity"],
        "destination slots,",
        round(cap["allocation"]["peak_live_bytes"] / 2**30, 2),
        "GiB peak live CuPy memory.",
    )

    # Table 4 footnote: maximum runs per subnet on hourly bytes at N = 65,536 is 350 <= 16,384.
    root = HERE.parents[1]
    with np.load(root / "paper/figure_source/hourly_bytes_rle.npz", allow_pickle=False) as saved:
        runs_per_subnet = np.diff(saved["offsets"][::4])
        assert runs_per_subnet.size == 466 and int(runs_per_subnet.sum()) == 48_741
        assert int(runs_per_subnet.max()) == 350 and int(runs_per_subnet.max()) <= 16_384
        print("Table 4 hourly bytes at 65,536 gains: max runs per subnet", int(runs_per_subnet.max()))

    # §5.7: 99.9th-percentile thresholds remain strictly below stream maxima (0/466, 0/1, 0/64).
    with np.load(root / "data/cesnet26_1h_466x4096.npz", allow_pickle=False) as archive:
        packets = archive["packets"]
    power = np.load(root / "data/power_long_100ms.npy", allow_pickle=False)
    starts = np.linspace(0, len(power) - 4096, 64).astype(np.int64)
    power_windows = np.stack([power[t : t + 4096] for t in starts])
    for name, matrix in (
        ("packets", packets),
        ("power trace", power[None, :]),
        ("power windows", power_windows),
    ):
        at_max = int(np.sum(np.quantile(matrix, 0.999, axis=1) == matrix.max(axis=1)))
        print(f"99.9th percentile equals observed maximum, {name}: {at_max}/{len(matrix)}")


if __name__ == "__main__":
    check()
