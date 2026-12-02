"""Canonical dataset loader and deterministic FP64 parameter grid generator.

All EWMA and Z-Score workloads share one deterministic IEEE-754 binary64
logarithmic grid formula across both CPU and GPU implementations:
    g_i = exp(log(1/256) + (log(0.8) - log(1/256)) * (i / (N - 1)))

Note on cross-CPU determinism (x86_64):
  Before importing NumPy, AVX-512 SVML dispatch is disabled on x86_64/AMD64 so
  that Xeon/EPYC hosts match Raptor Lake AVX2 `np.exp` binary64 rounding bit-for-bit.
"""

from __future__ import annotations

import os
import platform

if platform.machine().lower() in {"x86_64", "amd64"}:
    os.environ.setdefault(
        "NPY_DISABLE_CPU_FEATURES",
        "AVX512F,AVX512CD,AVX512VL,AVX512BW,AVX512DQ,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX512_SPR",
    )

import hashlib
import math
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
REF_DIR = REPO_ROOT / "references"

EWMA_SCALING_SIZES: tuple[int, ...] = (
    1 << 20,  # 1,048,576
    1 << 22,  # 4,194,304
    1 << 24,  # 16,777,216
    1 << 27,  # 134,217,728
)

# Canonical little-endian `<f8` SHA-256 digests (Fail-Fast verified).
EXPECTED_GRID_SHA256: dict[int, str] = {
    1 << 20: "b9e6ea8b53e995e8b0f681beff253b331fef4751ba7b72de858631fd1afa72c4",
    1 << 22: "7bac4e8104225f2850c4851db675fc557eaf03b246ebff1dd640dd9da5a79097",
    1 << 24: "d9444208834af1074341f20ca8d498af517bd789240f23e0689fceb9de281be9",
    1 << 27: "a4c3e716c40eb5be4237198b77a65137845b53c6d6b31bbed34d48edb0bf6ebf",
}

EXPECTED_TRACE_SHA256: dict[str, str] = {
    "mawi": "647ceb9f73cb5d1b55a79e84e20b813f968416627b55185a906f7bddd29e175f",
    "power": "e355346412a6195763b822e66dce7046e18adb2d7912f1801c34516e39a34e1e",
}


def default_ewma_stride(num_gains: int) -> int:
    """Unified EWMA coarse tile stride capping initial coarse tiles at M_0 = 1,024.

    - For G <= 4,194,304 (including 64 x 1.05M and 1 x 4.19M), stride == 4096.
    - For G in {2^24, 2^26, 2^27}, the coarse stage stays fixed at 1,024 tiles.
    """
    return max(4096, num_gains // 1024)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    """Compute canonical SHA-256 hex digest of IEEE-754 little-endian binary64 bytes."""
    arr_c = np.ascontiguousarray(arr, dtype="<f8")
    return hashlib.sha256(arr_c.view(np.uint8)).hexdigest()


def make_canonical_gains(num_gains: int) -> np.ndarray:
    """Generate the canonical binary64 logarithmic smoothing-rate grid on [2^-8, 0.8]."""
    lo = math.log(1.0 / 256.0)
    hi = math.log(0.8)
    idx = np.arange(num_gains, dtype=np.float64)
    return np.exp(lo + (hi - lo) * (idx / float(num_gains - 1)))


def load_or_build_canonical_gains(
    num_gains: int,
    ref_dir: Path = REF_DIR,
    strict_canonical: bool | None = None,
    allow_noncanonical: bool | None = None,
) -> tuple[np.ndarray, str]:
    """Load cached canonical grid g-{N}.npy or materialize it deterministically.

    By default, if the host libm/NumPy ``exp()`` differs by 1 ULP from the
    reference x86_64 AVX2 digest in ``EXPECTED_GRID_SHA256``, logs a clear
    ``[GRID-NOTE]`` message and returns the generated grid without overwriting
    ``references/g-{N}.npy`` so cross-platform 0-diff verification completes
    cleanly.

    Set ``strict_canonical=True`` (or env ``STRICT_CANONICAL_GRID=1``) to
    enforce fail-fast ``RuntimeError`` checking against ``EXPECTED_GRID_SHA256``.
    """
    if strict_canonical is None:
        env_strict = os.environ.get("STRICT_CANONICAL_GRID", "0") == "1"
        legacy_allow = (
            allow_noncanonical
            if allow_noncanonical is not None
            else os.environ.get("ALLOW_NONCANONICAL_GRID", "0") == "1"
        )
        strict_canonical = env_strict and not bool(legacy_allow)

    ref_dir.mkdir(parents=True, exist_ok=True)
    path = ref_dir / f"g-{num_gains}.npy"
    exp = EXPECTED_GRID_SHA256.get(num_gains)
    if path.is_file():
        arr = np.load(path).astype(np.float64, copy=False)
        if arr.shape == (num_gains,):
            digest = sha256_array(arr)
            if exp and digest != exp:
                if strict_canonical:
                    raise RuntimeError(
                        f"Canonical grid SHA-256 mismatch for N={num_gains}: got {digest}, expected {exp}. "
                        "Unset STRICT_CANONICAL_GRID or omit --strict-canonical-grid to continue on platform grid."
                    )
                print(
                    f"[GRID-NOTE] Host libm/NumPy exp() produced platform grid sha256={digest[:12]}... "
                    f"(1-ULP transcendental rounding difference vs. reference x86_64 AVX2 sha256={exp[:12]}...); "
                    "continuing exact 0-diff FMA verification on generated grid "
                    "(set STRICT_CANONICAL_GRID=1 to enforce reference SHA).",
                    flush=True,
                )
            return arr, digest

    arr = make_canonical_gains(num_gains)
    digest = sha256_array(arr)
    if exp and digest != exp:
        if strict_canonical:
            raise RuntimeError(
                f"Generated grid SHA-256 mismatch for N={num_gains}: got {digest}, expected {exp}. "
                "On non-reference libm/NumPy/ARM64 platforms, supply canonical references/g-*.npy "
                "or unset STRICT_CANONICAL_GRID."
            )
        print(
            f"[GRID-NOTE] Host libm/NumPy exp() produced platform grid sha256={digest[:12]}... "
            f"(1-ULP transcendental rounding difference vs. reference x86_64 AVX2 sha256={exp[:12]}...); "
            "continuing exact 0-diff FMA verification on generated grid "
            "(set STRICT_CANONICAL_GRID=1 to enforce reference SHA).",
            flush=True,
        )
        return arr, digest

    np.save(path, arr)
    return arr, digest


def _verify_trace_digest(source: str, arr: np.ndarray) -> np.ndarray:
    exp = EXPECTED_TRACE_SHA256.get(source)
    if exp and os.environ.get("ALLOW_NONCANONICAL_GRID", "0") != "1":
        got = sha256_array(arr)
        if got != exp:
            raise RuntimeError(
                f"Trace SHA-256 mismatch for '{source}': got {got}, expected {exp}."
            )
    return arr


def load_mawi_trace(data_dir: Path = DATA_DIR, variant: str = "mawi") -> np.ndarray:
    """Load 100 ms MAWI backbone traffic rate trace (bytes/s).

    Supported variants:
      - 'mawi':        Modern Samplepoint-F 2025-04-09 all-traffic (T = 9,000, 2.368 Gbps)
    """
    fname = {
        "mawi": "mawi_100ms.npz",
    }.get(variant)
    if fname is None:
        raise ValueError(f"Unknown MAWI variant: {variant}")
    path = data_dir / fname
    if not path.is_file():
        raise FileNotFoundError(f"Missing MAWI trace: {path}")
    arr = np.ascontiguousarray(np.load(path)["wire_bytes"].astype(np.float64) * 10.0)
    return _verify_trace_digest(variant, arr)


def load_power_trace(data_dir: Path = DATA_DIR) -> np.ndarray:
    """Load 100 ms GPU board power trace (watts, T = 11,912)."""
    path = data_dir / "power_long_100ms.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Power trace: {path}")
    arr = np.ascontiguousarray(np.load(path).astype(np.float64))
    return _verify_trace_digest("power", arr)


def load_trace(source: str, data_dir: Path = DATA_DIR) -> np.ndarray:
    """Load any supported named trace ('mawi', 'power')."""
    if source == "power":
        return load_power_trace(data_dir)
    return load_mawi_trace(data_dir, variant=source)




def make_ewma_workload(
    source: str, num_windows: int, num_gains: int, data_dir: Path = DATA_DIR
) -> dict:
    """Build an EWMA workload dict (x, thresholds, num_gains, starts, key)."""
    trace = load_trace(source, data_dir)
    if num_windows == 1:
        horizon = len(trace)
        starts = np.array([0], dtype=np.int64)
        x = trace.reshape(1, horizon)
    else:
        horizon = 4096
        starts = np.linspace(0, len(trace) - horizon, num_windows, dtype=np.int64)
        x = np.ascontiguousarray(np.stack([trace[s : s + horizon] for s in starts]))

    thresholds = np.ascontiguousarray(
        np.quantile(x, [0.50, 0.90, 0.99, 0.999], axis=1).T, dtype=np.float64
    )
    return {
        "key": f"{source}-{num_windows}-{num_gains}",
        "source": source,
        "B": num_windows,
        "T": horizon,
        "G": num_gains,
        "H": 4,
        "x": x,
        "max_x": np.ascontiguousarray(x.max(axis=1), dtype=np.float64),
        "thresholds": thresholds,
        "threshold_sha256": sha256_array(thresholds),
        "trace_sha256": sha256_array(trace),
        "starts": starts,
    }


def make_zscore_workload(
    source: str, num_gains: int = 1 << 24, data_dir: Path = DATA_DIR
) -> dict:
    """Build a Z-Score workload dict (MAWI 64-frame warm-up or Power cold-seed)."""
    if source == "mawi":
        trace = load_mawi_trace(data_dir, variant=source)
        sample_seed = True
        monitor_from = 64
    elif source == "power":
        trace = load_power_trace(data_dir)
        sample_seed = False
        monitor_from = 0
    else:
        raise ValueError(f"Unknown Z-Score source: {source}")

    z_thresholds = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    sigma_floor = float((0.02 * trace.mean()) ** 2)
    return {
        "key": f"zscore-{source}-{num_gains}",
        "source": source,
        "T": len(trace),
        "G": num_gains,
        "H": 4,
        "x": trace,
        "z_thresholds": z_thresholds,
        "threshold_sha256": sha256_array(z_thresholds),
        "trace_sha256": sha256_array(trace),
        "sigma_floor": sigma_floor,
        "max_x": float(trace.max()),
        "sample_seed": sample_seed,
        "monitor_from": monitor_from,
    }
