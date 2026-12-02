"""CUDA bindings for the uncoupled 1D interval-arithmetic (`1D-Box`) probes in Table 3(a)."""

from __future__ import annotations

from gpu_runners import EwmaGpuEngine, _load_module


class OrdinaryBox:
    """Uncoupled Moore interval-arithmetic coarse and subdivision probes (`ewma_box.cu`).

    Used by `SharedWorkspace` in `paper/evidence/table3_workspace.py` so that
    `1D-Box`, four-candidate, two-candidate, and running-peak endpoint tests
    share the exact same subdivision schedule, sequential FMA leaf kernel, and
    packed host RLE output stage in Table 3(a).
    """

    def __init__(self, ewma: EwmaGpuEngine) -> None:
        self.ewma = ewma
        self.mod = _load_module("ewma_box.cu")
        self.k_box_coarse = self.mod.get_function("ewma_1d_box_coarse_fp64")
        self.k_box_refine = self.mod.get_function("ewma_1d_box_refine_fp64")
