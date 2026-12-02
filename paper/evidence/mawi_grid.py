"""Restore the exact binary64 gain grid used by the 16M-point MAWI replay."""

import hashlib
from pathlib import Path

import numpy as np


GRID_SHA256 = "d9444208834af1074341f20ca8d498af517bd789240f23e0689fceb9de281be9"


def load_mawi_grid(artifact_root):
    """Return the recorded gain array and the digest of its little-endian bytes."""
    path = Path(artifact_root) / "data" / "mawi_16m_grid.npz"
    with np.load(path, allow_pickle=False) as archive:
        second = archive["second_differences"]
        words = np.empty(second.size + 2, dtype="<i8")
        words[0] = archive["first_word"].item()
        words[1] = archive["first_difference"].item()
        words[2:] = second

    # The first sum restores successive word differences, the next the words.
    np.cumsum(words[1:], out=words[1:])
    np.cumsum(words, out=words)
    gains = words.view("<f8")
    digest = hashlib.sha256(memoryview(gains).cast("B")).hexdigest()
    if digest != GRID_SHA256:
        raise ValueError("Restored MAWI gain grid differs from the recorded grid.")
    return gains, digest
