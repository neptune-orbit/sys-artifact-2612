"""Maximal run-length encoding (RLE) structural and 0-diff reference verifier.

Checks that every packed RLE result:
  1. Partitions `[0, G)` contiguously for each `(stream, threshold)` group with
     strictly positive widths and maximal run coalescing (no two adjacent runs
     in the same group carry equal crossing frames);
  2. Terminates at `offsets[-1] == len(runs)`;
  3. Matches the sequential binary64 FMA reference run-for-run with 0 differences.
"""

from __future__ import annotations

import numpy as np


def verify_maximal_rle_invariants(
    runs: np.ndarray, offsets: np.ndarray, num_groups: int, num_gains: int
) -> tuple[bool, str]:
    """Validate structural invariants of a packed `(runs, offsets)` maximal RLE table."""
    if offsets.ndim != 1 or len(offsets) != num_groups + 1:
        return False, f"Invalid offsets shape {offsets.shape}, expected ({num_groups + 1},)"
    if int(offsets[0]) != 0:
        return False, f"offsets[0]={offsets[0]} != 0"
    if int(offsets[-1]) != len(runs):
        return False, f"offsets[-1]={offsets[-1]} != len(runs)={len(runs)}"
    if runs.ndim != 2 or runs.shape[1] != 3:
        return False, f"Invalid runs shape {runs.shape}, expected (Q, 3)"

    for grp in range(num_groups):
        lo = int(offsets[grp])
        hi = int(offsets[grp + 1])
        if hi <= lo:
            return False, f"Group {grp} has zero runs"
        sub = runs[lo:hi]
        if int(sub[0, 0]) != 0 or int(sub[-1, 1]) != num_gains:
            return False, (
                f"Group {grp} covers [{sub[0, 0]}, {sub[-1, 1]}) instead of [0, {num_gains})"
            )
        if np.any(sub[:, 1] <= sub[:, 0]):
            return False, f"Group {grp} contains empty or inverted interval"
        if len(sub) > 1:
            if np.any(sub[1:, 0] != sub[:-1, 1]):
                return False, f"Group {grp} has gap or overlap between adjacent runs"
            if np.any(sub[1:, 2] == sub[:-1, 2]):
                return False, f"Group {grp} is not maximal (adjacent runs have equal frame)"
    return True, "ok"


def verify_rle_against_reference(
    cand_runs: np.ndarray,
    cand_off: np.ndarray,
    ref_runs: np.ndarray,
    ref_off: np.ndarray,
    num_groups: int,
    num_gains: int,
) -> tuple[bool, str]:
    """Verify maximal RLE invariants and exact equality against a reference RLE table."""
    ok, msg = verify_maximal_rle_invariants(cand_runs, cand_off, num_groups, num_gains)
    if not ok:
        return False, f"Candidate invariant failed: {msg}"
    if cand_off.shape != ref_off.shape or not np.array_equal(cand_off, ref_off):
        return (
            False,
            f"Run count mismatch: cand={int(cand_off[-1])} vs ref={int(ref_off[-1])}",
        )
    if not np.array_equal(cand_runs, ref_runs):
        diff_rows = np.flatnonzero(np.any(cand_runs != ref_runs, axis=1))
        first = int(diff_rows[0])
        return (
            False,
            f"{len(diff_rows)} run mismatches; first at row {first}: "
            f"cand={cand_runs[first].tolist()} vs ref={ref_runs[first].tolist()}",
        )
    return True, "ok"
