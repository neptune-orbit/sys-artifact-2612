"""Install the serial two-candidate probes into the single-stream MAWI runner."""

from pathlib import Path
import os
import sys

from study_paths import artifact_root

os.environ.setdefault("CUPY_CACHE_DIR", str(artifact_root() / ".cupy_cache"))

import cupy as cp  # noqa: E402


def install(engine):
    """Install before timing and use run_shared(axis_mode="serial", envelope_mode="corner").

    The TP32 midpoint path uses axis_mode="tp32", envelope_mode="affine0".
    Both paths then use the engine's existing subdivision, leaf and RLE machinery.
    """
    cuda_dir = sys.modules[type(engine).__module__].CUDA_DIR
    source = Path(__file__).with_suffix(".cu").read_text(encoding="utf-8")
    module = cp.RawModule(
        code=source,
        options=("--fmad=false", "--std=c++17", f"-I{cuda_dir}"),
    )
    level_one = module.get_function("zscore_level1_selected_serial_fp64")
    subdivision = module.get_function("zscore_subdivide_selected_serial_fp64")
    engine.mod_single_selected = module
    engine.k_corner_ser_l1 = level_one
    engine.k_corner_ser_sub = subdivision
    return engine
