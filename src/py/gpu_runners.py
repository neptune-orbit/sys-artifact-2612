"""Python bindings for the binary64 FMA CUDA EWMA and EWMA-Z execution plans.

Every translation unit is compiled with `--fmad=false --std=c++17` so explicit
`__fma_rn` / `fma` updates match the §2.4 IEEE-754 binary64 FMA recurrence
bit-for-bit, while directed intrinsics (`__dadd_ru`, `__dadd_rd`, ...) maintain
outward interval bounds.

All runners return additive CUDA-event stage timings (`stages_ms`):
  - `prep_ms`:            input block-summary construction (`0.0` for index-free plans)
  - `bound_ms`:           root interval probing / analytic exclusion / block filter
  - `refine_ms`:          recursive subdivision + sequential binary64 FMA leaf evaluation
  - `output_gpu_pack_ms`: GPU-side RLE sort/coalesce or dense segment scatter
  - `output_d2h_ms`:      device-to-host transfer of the final RLE or dense output
  - `output_total_ms`:    `output_gpu_pack_ms + output_d2h_ms`
  - `total_ms`:           end-to-end CUDA event span from `ev0` to `ev3`
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CUDA_DIR = REPO_ROOT / "src" / "cuda"

# Default CuPy kernel cache inside the repository so restricted environments work cleanly.
os.environ.setdefault("CUPY_CACHE_DIR", str(REPO_ROOT / ".cupy_cache"))

import cupy as cp  # noqa: E402

from datasets import default_ewma_stride  # noqa: E402

I32 = np.int32
F64 = np.float64


def _load_module(filename: str, extra_opts: tuple[str, ...] = ()) -> cp.RawModule:
    """Compile a CUDA source file from `src/cuda/` with implicit FMA contraction disabled."""
    src = (CUDA_DIR / filename).read_text(encoding="utf-8")
    opts = ("--fmad=false", "--std=c++17", f"-I{CUDA_DIR}") + extra_opts
    return cp.RawModule(code=src, options=opts)


class EwmaGpuEngine:
    """Binary64 FMA GPU engine for one-sided EWMA shared plans (`C`, `D`) and baseline `A`."""

    def __init__(self) -> None:
        self.mod_shared = _load_module("ewma_shared.cu")
        self.mod_base = _load_module("ewma_baselines.cu")

        self.k_coarse_ser = self.mod_shared.get_function("ewma_coarse_endpoints_serial_fp64")
        self.k_coarse_tp = self.mod_shared.get_function("ewma_coarse_endpoints_tp128_fp64")
        self.k_cls_coarse = self.mod_shared.get_function("ewma_classify_coarse_intervals")
        self.k_sub_ser = self.mod_shared.get_function("ewma_subdivide_serial_fp64")
        self.k_sub_tp = self.mod_shared.get_function("ewma_subdivide_tp32_fp64")
        self.k_cls_child = self.mod_shared.get_function("ewma_classify_child_intervals")
        self.k_leaf_eval = self.mod_shared.get_function("ewma_eval_leaves_seq_fma64")
        self.k_leaf_emit = self.mod_shared.get_function("ewma_emit_leaf_segments")
        self.k_fill_dense = self.mod_shared.get_function("ewma_fill_dense_from_segments")
        self.k_leaf_ws = self.mod_shared.get_function("ewma_measure_leaf_work_span")

        self.k_ext_keys = self.mod_shared.get_function("extract_segment_keys")
        self.k_find_grp = self.mod_shared.get_function("find_sorted_group_bounds")
        self.k_cnt_runs = self.mod_shared.get_function("count_maximal_runs_per_group")
        self.k_wrt_runs = self.mod_shared.get_function("write_maximal_runs_per_group")

        self.k_base_ser = self.mod_base.get_function("ewma_baseline_serial_fp64")
        self.k_d2s = self.mod_base.get_function("dense_bgh_to_rle_starts")
        self.k_s2r = self.mod_base.get_function("build_rle_from_sorted_starts")

    def merge_segments_to_rle(
        self,
        seg_buf: cp.ndarray,
        seg_count_dev: cp.ndarray,
        num_groups: int,
        ev_pack_done: cp.cuda.Event | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sort emitted `RleSegment` records on GPU and coalesce into maximal host RLE."""
        n_segs = int(seg_count_dev.get()[0])
        if n_segs == 0:
            if ev_pack_done is not None:
                ev_pack_done.record()
            return np.zeros((0, 3), dtype=np.int32), np.zeros(num_groups + 1, dtype=np.int32)

        keys = cp.empty(n_segs, dtype=cp.uint64)
        self.k_ext_keys(((n_segs + 255) // 256,), (256,), (seg_buf, I32(n_segs), keys))
        order = cp.argsort(keys)

        grp_lo = cp.zeros(num_groups, dtype=cp.int32)
        grp_hi = cp.zeros(num_groups, dtype=cp.int32)
        self.k_find_grp(
            ((n_segs + 255) // 256,),
            (256,),
            (seg_buf, order, I32(n_segs), I32(num_groups), grp_lo, grp_hi),
        )

        run_cnts = cp.empty(num_groups, dtype=cp.int32)
        self.k_cnt_runs(
            ((num_groups + 127) // 128,),
            (128,),
            (seg_buf, order, grp_lo, grp_hi, I32(num_groups), run_cnts),
        )
        out_off_dev = cp.zeros(num_groups + 1, dtype=cp.int32)
        out_off_dev[1:] = cp.cumsum(run_cnts, dtype=cp.int32)
        total_runs = int(out_off_dev[-1].get())

        out_runs_dev = cp.empty((total_runs, 3), dtype=cp.int32)
        self.k_wrt_runs(
            ((num_groups + 127) // 128,),
            (128,),
            (seg_buf, order, grp_lo, grp_hi, out_off_dev, I32(num_groups), out_runs_dev),
        )
        if ev_pack_done is not None:
            ev_pack_done.record()
        return out_runs_dev.get(), out_off_dev.get()

    def compress_dense_to_rle_gpu(
        self,
        dense_dev: cp.ndarray,
        B: int,
        G: int,
        H: int,
        max_starts: int | None = None,
        ev_pack_done: cp.cuda.Event | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compress a device-resident dense `(B, G, H)` int32 matrix into maximal host RLE."""
        num_groups = B * H
        cap = max_starts if max_starts is not None else min(B * G * H, max(65536, num_groups * 4096))
        keys = cp.empty(cap, dtype=cp.uint64)
        frames = cp.empty(cap, dtype=cp.int32)
        cnt = cp.zeros(1, dtype=cp.int32)
        total = B * G * H
        self.k_d2s(
            ((total + 255) // 256,),
            (256,),
            (dense_dev, I32(B), I32(G), I32(H), keys, frames, cnt, I32(cap)),
        )
        n_starts = int(cnt.get()[0])
        if n_starts > cap:
            cap = n_starts
            keys = cp.empty(cap, dtype=cp.uint64)
            frames = cp.empty(cap, dtype=cp.int32)
            cnt.fill(0)
            self.k_d2s(
                ((total + 255) // 256,),
                (256,),
                (dense_dev, I32(B), I32(G), I32(H), keys, frames, cnt, I32(cap)),
            )
            n_starts = int(cnt.get()[0])
        order = cp.argsort(keys[:n_starts])
        runs_dev = cp.empty((n_starts, 3), dtype=cp.int32)
        off_dev = cp.zeros(num_groups + 1, dtype=cp.int32)
        self.k_s2r(
            ((n_starts + 255) // 256,),
            (256,),
            (keys, frames, order, I32(n_starts), I32(G), I32(num_groups), runs_dev, off_dev),
        )
        if ev_pack_done is not None:
            ev_pack_done.record()
        return runs_dev.get(), off_dev.get()

    def run_shared(
        self,
        x_dev: cp.ndarray,
        gains_dev: cp.ndarray,
        thresh_dev: cp.ndarray,
        max_x_dev: cp.ndarray,
        B: int,
        T: int,
        G: int,
        *,
        axis_mode: str = "serial",
        stride: int | None = None,
        fanout: int = 4,
        leaf_width: int = 64,
        flat_refinement: bool = False,
        dense_output: bool = False,
        dense_out_host: np.ndarray | None = None,
        collect_frontier: bool = False,
        cell_cap: int | None = None,
        seg_cap: int | None = None,
    ) -> dict[str, Any]:
        """Execute one-sided EWMA interval sharing (`C` for `serial`, `D` for `time_parallel`).

        As stated in §4.1, the execution axis (`"serial"` or `"time_parallel"`) is
        selected explicitly by the caller rather than by an automatic plan selector;
        surviving leaf intervals always evaluate the exact sequential binary64 FMA recurrence.
        """
        if axis_mode not in ("serial", "time_parallel"):
            raise ValueError(f"Invalid axis_mode={axis_mode!r}; expected 'serial' or 'time_parallel'.")
        if bool(cp.any(thresh_dev < 0.0)):
            raise ValueError("EWMA thresholds must satisfy thresholds >= 0.")
        if fanout < 2:
            raise ValueError(f"Invalid fanout={fanout}; expected >= 2.")

        if stride is None:
            stride = default_ewma_stride(G)
        num_tiles = (G + stride - 1) // stride

        steps: list[int] = []
        if flat_refinement:
            eff_leaf_width = stride
        else:
            eff_leaf_width = leaf_width
            cur_w = stride
            while cur_w > eff_leaf_width:
                nxt = max(eff_leaf_width, (cur_w + fanout - 1) // fanout)
                steps.append(nxt)
                cur_w = nxt

        num_groups = B * 4
        eff_cell_cap = cell_cap if cell_cap is not None else max(65536, B * 4096)
        eff_seg_cap = seg_cap if seg_cap is not None else max(131072, B * num_tiles * 4 + eff_cell_cap * 4)

        ep_coarse = cp.empty((B * (num_tiles + 1) * 4, 6), dtype=cp.int32)
        cells_a = cp.empty((eff_cell_cap, 16), dtype=cp.int32)
        cells_b = cp.empty((eff_cell_cap, 16), dtype=cp.int32)
        cnt_a = cp.zeros(1, dtype=cp.int32)
        cnt_b = cp.zeros(1, dtype=cp.int32)
        seg_buf = cp.empty(eff_seg_cap * 6, dtype=cp.int32)
        seg_cnt = cp.zeros(1, dtype=cp.int32)

        use_tp = axis_mode == "time_parallel"
        stage_axis_trace: list[dict[str, Any]] = []
        ev0, ev1, ev2, ev_pack, ev3 = [cp.cuda.Event() for _ in range(5)]
        ev0.record()

        # Stage 1: Coarse endpoint probing and Proposition 3.2 interval test.
        n_coarse_jobs = B * (num_tiles + 1)
        stage_axis_trace.append(
            {
                "stage": "coarse",
                "active_trajectories": n_coarse_jobs,
                "axis": "tp128" if use_tp else "param_serial",
            }
        )
        if use_tp:
            self.k_coarse_tp(
                (n_coarse_jobs,),
                (128,),
                (
                    x_dev,
                    I32(T),
                    gains_dev,
                    I32(G),
                    thresh_dev,
                    I32(B),
                    I32(stride),
                    I32(num_tiles),
                    max_x_dev,
                    ep_coarse,
                ),
            )
        else:
            self.k_coarse_ser(
                ((n_coarse_jobs + 127) // 128,),
                (128,),
                (
                    x_dev,
                    I32(T),
                    gains_dev,
                    I32(G),
                    thresh_dev,
                    I32(B),
                    I32(stride),
                    I32(num_tiles),
                    max_x_dev,
                    ep_coarse,
                ),
            )

        def _ensure_seg_cap(needed: int) -> None:
            nonlocal seg_buf, eff_seg_cap
            if needed <= eff_seg_cap:
                return
            cur_n = int(seg_cnt.get()[0])
            new_cap = max(needed, eff_seg_cap * 2)
            new_buf = cp.empty(new_cap * 6, dtype=cp.int32)
            if cur_n > 0:
                new_buf[: cur_n * 6] = seg_buf[: cur_n * 6]
            seg_buf = new_buf
            eff_seg_cap = new_cap

        n_tiles_all = B * num_tiles * 4
        if n_tiles_all > eff_cell_cap:
            eff_cell_cap = n_tiles_all
            cells_a = cp.empty((eff_cell_cap, 16), dtype=cp.int32)
            cells_b = cp.empty((eff_cell_cap, 16), dtype=cp.int32)
        _ensure_seg_cap(n_tiles_all)
        self.k_cls_coarse(
            ((n_tiles_all + 255) // 256,),
            (256,),
            (
                I32(B),
                I32(G),
                I32(T),
                I32(stride),
                I32(num_tiles),
                gains_dev,
                thresh_dev,
                max_x_dev,
                ep_coarse,
                cells_a,
                cnt_a,
                I32(eff_cell_cap),
                seg_buf,
                seg_cnt,
                I32(eff_seg_cap),
            ),
        )
        ev1.record()

        # Stage 2: Recursive b-way subdivision down to `leaf_width` with dynamic queue growth.
        src_cells, dst_cells = cells_a, cells_b
        src_cnt, dst_cnt = cnt_a, cnt_b
        level_counts = [int(src_cnt.get()[0])]
        ep_sub_buf = cp.empty((max(eff_cell_cap, 1) * (fanout + 1), 6), dtype=cp.int32)

        for lvl_idx, child_step in enumerate(steps):
            n_par = level_counts[-1]
            dst_cnt.fill(0)
            if n_par == 0:
                level_counts.append(0)
                src_cells, dst_cells = dst_cells, src_cells
                src_cnt, dst_cnt = dst_cnt, src_cnt
                continue

            # Grow destination queues before launch so fully unresolved fronts never overflow.
            worst_children = n_par * fanout
            if worst_children > dst_cells.shape[0]:
                dst_cells = cp.empty((max(worst_children, dst_cells.shape[0] * 2), 16), dtype=cp.int32)
            _ensure_seg_cap(int(seg_cnt.get()[0]) + worst_children)

            n_new_midpoints = n_par * (fanout - 1)
            stage_axis_trace.append(
                {
                    "stage": f"subdivide_L{lvl_idx + 1}",
                    "active_trajectories": n_new_midpoints,
                    "axis": "tp32" if use_tp else "param_serial",
                }
            )

            max_batch_parents = max(1, 33_554_432 // max(1, fanout))
            dst_cap_cur = int(dst_cells.shape[0])
            if n_par <= max_batch_parents:
                needed_ep = n_par * (fanout + 1)
                if needed_ep > ep_sub_buf.shape[0]:
                    ep_sub_buf = cp.empty((needed_ep, 6), dtype=cp.int32)
                if use_tp:
                    total_warps = min(n_par * (fanout + 1), 65536)
                    blocks = max(1, (total_warps + 3) // 4)
                    self.k_sub_tp(
                        (blocks,),
                        (128,),
                        (
                            x_dev,
                            I32(T),
                            gains_dev,
                            I32(G),
                            thresh_dev,
                            max_x_dev,
                            src_cells,
                            src_cnt,
                            I32(fanout),
                            I32(child_step),
                            ep_sub_buf,
                        ),
                    )
                else:
                    total_ep = n_par * (fanout + 1)
                    self.k_sub_ser(
                        ((total_ep + 127) // 128,),
                        (128,),
                        (
                            x_dev,
                            I32(T),
                            gains_dev,
                            I32(G),
                            thresh_dev,
                            max_x_dev,
                            src_cells,
                            src_cnt,
                            I32(fanout),
                            I32(child_step),
                            ep_sub_buf,
                        ),
                    )

                total_children = n_par * fanout
                self.k_cls_child(
                    ((total_children + 255) // 256,),
                    (256,),
                    (
                        I32(G),
                        I32(T),
                        gains_dev,
                        thresh_dev,
                        max_x_dev,
                        src_cells,
                        src_cnt,
                        ep_sub_buf,
                        I32(fanout),
                        I32(child_step),
                        dst_cells,
                        dst_cnt,
                        I32(dst_cap_cur),
                        seg_buf,
                        seg_cnt,
                        I32(eff_seg_cap),
                    ),
                )
            else:
                needed_ep = max_batch_parents * (fanout + 1)
                if needed_ep > ep_sub_buf.shape[0]:
                    ep_sub_buf = cp.empty((needed_ep, 6), dtype=cp.int32)
                for start_p in range(0, n_par, max_batch_parents):
                    batch_p = min(max_batch_parents, n_par - start_p)
                    batch_src = src_cells[start_p : start_p + batch_p]
                    batch_cnt_dev = cp.array([batch_p], dtype=cp.int32)
                    if use_tp:
                        total_warps = min(batch_p * (fanout + 1), 65536)
                        blocks = max(1, (total_warps + 3) // 4)
                        self.k_sub_tp(
                            (blocks,),
                            (128,),
                            (
                                x_dev,
                                I32(T),
                                gains_dev,
                                I32(G),
                                thresh_dev,
                                max_x_dev,
                                batch_src,
                                batch_cnt_dev,
                                I32(fanout),
                                I32(child_step),
                                ep_sub_buf,
                            ),
                        )
                    else:
                        total_ep = batch_p * (fanout + 1)
                        self.k_sub_ser(
                            ((total_ep + 127) // 128,),
                            (128,),
                            (
                                x_dev,
                                I32(T),
                                gains_dev,
                                I32(G),
                                thresh_dev,
                                max_x_dev,
                                batch_src,
                                batch_cnt_dev,
                                I32(fanout),
                                I32(child_step),
                                ep_sub_buf,
                            ),
                        )
                    total_children = batch_p * fanout
                    self.k_cls_child(
                        ((total_children + 255) // 256,),
                        (256,),
                        (
                            I32(G),
                            I32(T),
                            gains_dev,
                            thresh_dev,
                            max_x_dev,
                            batch_src,
                            batch_cnt_dev,
                            ep_sub_buf,
                            I32(fanout),
                            I32(child_step),
                            dst_cells,
                            dst_cnt,
                            I32(dst_cap_cur),
                            seg_buf,
                            seg_cnt,
                            I32(eff_seg_cap),
                        ),
                    )
            src_cells, dst_cells = dst_cells, src_cells
            src_cnt, dst_cnt = dst_cnt, src_cnt
            level_counts.append(int(src_cnt.get()[0]))

        # Stage 3: Exact sequential binary64 FMA leaf evaluation (drained in <= 64 MiB chunks).
        n_leaves = level_counts[-1]
        stage_axis_trace.append(
            {
                "stage": "leaves",
                "active_trajectories": n_leaves * eff_leaf_width,
                "axis": "param_serial_exact_fma64",
            }
        )
        if n_leaves > 0:
            max_batch_leaves = max(1, (16 * 1024 * 1024) // max(1, eff_leaf_width))
            if n_leaves <= max_batch_leaves:
                _ensure_seg_cap(int(seg_cnt.get()[0]) + n_leaves * eff_leaf_width)
                leaf_ans = cp.empty(n_leaves * eff_leaf_width, dtype=cp.int32)
                total_leaf_threads = n_leaves * eff_leaf_width
                self.k_leaf_eval(
                    ((total_leaf_threads + 127) // 128,),
                    (128,),
                    (
                        x_dev,
                        I32(T),
                        gains_dev,
                        thresh_dev,
                        src_cells,
                        src_cnt,
                        I32(eff_leaf_width),
                        leaf_ans,
                    ),
                )
                self.k_leaf_emit(
                    ((n_leaves + 127) // 128,),
                    (128,),
                    (src_cells, src_cnt, I32(eff_leaf_width), leaf_ans, seg_buf, seg_cnt, I32(eff_seg_cap)),
                )
            else:
                for start_l in range(0, n_leaves, max_batch_leaves):
                    batch_n = min(max_batch_leaves, n_leaves - start_l)
                    batch_cells = src_cells[start_l : start_l + batch_n]
                    batch_cnt_dev = cp.array([batch_n], dtype=cp.int32)
                    _ensure_seg_cap(int(seg_cnt.get()[0]) + batch_n * eff_leaf_width)
                    leaf_ans = cp.empty(batch_n * eff_leaf_width, dtype=cp.int32)
                    self.k_leaf_eval(
                        ((batch_n * eff_leaf_width + 127) // 128,),
                        (128,),
                        (
                            x_dev,
                            I32(T),
                            gains_dev,
                            thresh_dev,
                            batch_cells,
                            batch_cnt_dev,
                            I32(eff_leaf_width),
                            leaf_ans,
                        ),
                    )
                    self.k_leaf_emit(
                        ((batch_n + 127) // 128,),
                        (128,),
                        (
                            batch_cells,
                            batch_cnt_dev,
                            I32(eff_leaf_width),
                            leaf_ans,
                            seg_buf,
                            seg_cnt,
                            I32(eff_seg_cap),
                        ),
                    )
                    del leaf_ans
        ev2.record()

        # Stage 4: Output delivery (packed maximal RLE or dense int32 array for Table 6).
        if dense_output:
            n_segs = int(seg_cnt.get()[0])
            dense_dev = cp.empty((B, G, 4), dtype=cp.int32)
            self.k_fill_dense((n_segs,), (256,), (seg_buf, seg_cnt, I32(G), I32(4), dense_dev))
            ev_pack.record()
            host_dense = (
                dense_dev.get(out=dense_out_host) if dense_out_host is not None else dense_dev.get()
            )
            ev3.record()
            ev3.synchronize()
            out_payload: dict[str, Any] = {"dense": host_dense}
        else:
            runs, offsets = self.merge_segments_to_rle(
                seg_buf, seg_cnt, num_groups, ev_pack_done=ev_pack
            )
            ev3.record()
            ev3.synchronize()
            out_payload = {"runs": runs, "offsets": offsets}

        frontier = None
        if collect_frontier:
            w_dev = cp.zeros(1, dtype=cp.uint64)
            d_dev = cp.zeros(1, dtype=cp.int32)
            m_dev = cp.zeros(1, dtype=cp.uint64)
            unique_leaf_param_trajectories = 0
            leaf_query_evals_from_cells = 0
            if n_leaves > 0:
                self.k_leaf_ws(
                    ((n_leaves * eff_leaf_width + 127) // 128,),
                    (128,),
                    (
                        x_dev,
                        I32(T),
                        gains_dev,
                        thresh_dev,
                        src_cells,
                        src_cnt,
                        I32(eff_leaf_width),
                        w_dev,
                        d_dev,
                        m_dev,
                    ),
                )
                # Count both (b, k, gid) leaf query instances and distinct (b, gid) parameter trajectories.
                leaf_meta = src_cells[:n_leaves, :4].get()
                leaf_query_evals_from_cells = int(
                    np.maximum(0, leaf_meta[:, 3] - leaf_meta[:, 2]).sum()
                )
                order = np.lexsort((leaf_meta[:, 3], leaf_meta[:, 2], leaf_meta[:, 0]))
                sorted_meta = leaf_meta[order]
                cur_b = -1
                cur_lo = 0
                cur_hi = 0
                for row in sorted_meta:
                    rb, _, rlo, rhi = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                    if rhi <= rlo:
                        continue
                    if rb != cur_b:
                        unique_leaf_param_trajectories += cur_hi - cur_lo
                        cur_b, cur_lo, cur_hi = rb, rlo, rhi
                    elif rlo <= cur_hi:
                        if rhi > cur_hi:
                            cur_hi = rhi
                    else:
                        unique_leaf_param_trajectories += cur_hi - cur_lo
                        cur_lo, cur_hi = rlo, rhi
                unique_leaf_param_trajectories += cur_hi - cur_lo

            w_val = int(w_dev.get()[0])
            d_val = int(d_dev.get()[0])
            m_val = int(m_dev.get()[0])
            total_q = B * G * 4
            m_refine = sum(int(c) * (fanout - 1) for c in level_counts[:-1])
            level_steps = [int(stride)] + [int(s) for s in steps]
            frontier = {
                "M_0_endpoints": int(n_coarse_jobs),
                "coarse_undecided_tiles": int(level_counts[0]),
                "level_steps": level_steps,
                "level_cell_counts": level_counts,
                "level_nonempty_cells": level_counts,
                "M_refine_probes": int(m_refine),
                "leaf_cells": int(n_leaves),
                "leaf_width": int(eff_leaf_width),
                "M_leaf": int(m_val),
                "leaf_query_evaluations_M_leaf": int(m_val),
                "leaf_query_evaluations_cell_span": int(leaf_query_evals_from_cells),
                "unique_leaf_param_trajectories": int(unique_leaf_param_trajectories),
                "resolved_queries": int(total_q - m_val),
                "coverage_pct": round(100.0 * (1.0 - m_val / total_q), 6),
                "W_frame_visits": w_val,
                "D_max_span": d_val,
                "P_avg_W_over_D": round(w_val / max(1, d_val), 2),
            }

        return {
            **out_payload,
            "stages_ms": {
                "prep_ms": 0.0,
                "bound_ms": float(cp.cuda.get_elapsed_time(ev0, ev1)),
                "refine_ms": float(cp.cuda.get_elapsed_time(ev1, ev2)),
                "output_gpu_pack_ms": float(cp.cuda.get_elapsed_time(ev2, ev_pack)),
                "output_d2h_ms": float(cp.cuda.get_elapsed_time(ev_pack, ev3)),
                "output_total_ms": float(cp.cuda.get_elapsed_time(ev2, ev3)),
                "total_ms": float(cp.cuda.get_elapsed_time(ev0, ev3)),
            },
            "axis_trace": stage_axis_trace,
            "frontier": frontier,
        }

    def run_baseline(
        self,
        method: str,
        x_dev: cp.ndarray,
        gains_dev: cp.ndarray,
        thresh_dev: cp.ndarray,
        max_x_dev: cp.ndarray,
        B: int,
        T: int,
        G: int,
        *,
        dense_output: bool = False,
        max_starts: int | None = None,
    ) -> dict[str, Any]:
        """Run the grouped per-gain early-stopping EWMA baseline `A_fp64`."""
        del max_x_dev  # Kept in positional signature for uniform caller interface with `run_shared`.
        if method != "A_fp64":
            raise ValueError(f"Unsupported EWMA baseline {method!r}; expected 'A_fp64'.")
        if bool(cp.any(thresh_dev < 0.0)):
            raise ValueError("EWMA thresholds must satisfy thresholds >= 0.")

        dense_dev = cp.empty((B, G, 4), dtype=cp.int32)
        ev0, ev1, ev1b, ev2, ev_pack, ev3 = [cp.cuda.Event() for _ in range(6)]
        ev0.record()
        ev1.record()
        ev1b.record()
        total = B * G
        self.k_base_ser(
            ((total + 127) // 128,),
            (128,),
            (x_dev, I32(T), gains_dev, I32(G), thresh_dev, I32(B), dense_dev),
        )
        ev2.record()

        if dense_output:
            ev_pack.record()
            host_dense = dense_dev.get()
            ev3.record()
            ev3.synchronize()
            payload: dict[str, Any] = {"dense": host_dense}
        else:
            runs, offsets = self.compress_dense_to_rle_gpu(
                dense_dev, B, G, 4, max_starts=max_starts, ev_pack_done=ev_pack
            )
            ev3.record()
            ev3.synchronize()
            payload = {"runs": runs, "offsets": offsets}

        return {
            **payload,
            "stages_ms": {
                "prep_ms": float(cp.cuda.get_elapsed_time(ev0, ev1)),
                "bound_ms": float(cp.cuda.get_elapsed_time(ev1, ev1b)),
                "refine_ms": float(cp.cuda.get_elapsed_time(ev1b, ev2)),
                "output_gpu_pack_ms": float(cp.cuda.get_elapsed_time(ev2, ev_pack)),
                "output_d2h_ms": float(cp.cuda.get_elapsed_time(ev_pack, ev3)),
                "output_total_ms": float(cp.cuda.get_elapsed_time(ev2, ev3)),
                "total_ms": float(cp.cuda.get_elapsed_time(ev0, ev3)),
            },
        }


class ZScoreGpuEngine:
    """Binary64 FMA GPU engine for two-moment EWMA-Z shared plans and baselines (`ZA`, `ZE256`)."""

    def __init__(self) -> None:
        self.mod_base = _load_module("zscore_baselines.cu")

        self.k_lvl1 = self.mod_base.get_function("zscore_level1_coarse_fp64")
        self.k_sub = self.mod_base.get_function("zscore_subdivide_fp64")
        self.k_leaf_eval = self.mod_base.get_function("zscore_eval_leaves_seq_fma64")
        self.k_leaf_emit = self.mod_base.get_function("zscore_emit_leaf_segments")

        self.k_ext_keys = self.mod_base.get_function("extract_segment_keys")
        self.k_find_grp = self.mod_base.get_function("find_sorted_group_bounds")
        self.k_cnt_runs = self.mod_base.get_function("count_maximal_runs_per_group")
        self.k_wrt_runs = self.mod_base.get_function("write_maximal_runs_per_group")
        self.k_d2s = self.mod_base.get_function("dense_bgh_to_rle_starts")
        self.k_s2r = self.mod_base.get_function("build_rle_from_sorted_starts")

        self.k_za = self.mod_base.get_function("zscore_baseline_analytic_serial_fp64")
        self.k_zblk = self.mod_base.get_function("build_zscore_block_summaries_fp64")
        self.k_ze_filt = self.mod_base.get_function("zscore_zonemap_filter_fp64")
        self.k_ze_ver = self.mod_base.get_function("zscore_zonemap_verify_serial_fp64")
        self.k_zg_ser_l1 = self.mod_base.get_function("zscore_level1_serial_fp64")
        self.k_zg_ser_sub = self.mod_base.get_function("zscore_subdivide_serial_fp64")
        self.k_boxia_l1 = self.mod_base.get_function("zscore_level1_boxia_fp64")
        self.k_boxia_ser_sub = self.mod_base.get_function("zscore_subdivide_boxia_serial_fp64")
        self.k_boxia_tp_l1 = self.mod_base.get_function("zscore_level1_boxia_tp32_fp64")
        self.k_boxia_tp_sub = self.mod_base.get_function("zscore_subdivide_boxia_tp32_fp64")
        self.k_corner_ser_l1 = self.mod_base.get_function("zscore_level1_corner_serial_fp64")
        self.k_corner_ser_sub = self.mod_base.get_function("zscore_subdivide_corner_serial_fp64")

        self.mod_batched = _load_module("zscore_batched.cu")
        self.kb_init = self.mod_batched.get_function("zscore_batched_init_moments_fp64")
        self.kb_za = self.mod_batched.get_function("zscore_batched_ZA_fp64")
        self.kb_unpruned = self.mod_batched.get_function("zscore_batched_unpruned_oracle_fp64")
        self.kb_eq12_cnt = self.mod_batched.get_function("zscore_batched_count_eq12_pruned_fp64")
        self.kb_blk = self.mod_batched.get_function("zscore_batched_build_blocks_fp64")
        self.kb_ze = self.mod_batched.get_function("zscore_batched_ZE_fp64")
        self.kb_l1_zg_ser = self.mod_batched.get_function("zscore_batched_l1_zg_serial_fp64")
        self.kb_l1_zg_tp = self.mod_batched.get_function("zscore_batched_l1_zg_tp32_fp64")
        self.kb_sub_zg_ser = self.mod_batched.get_function("zscore_batched_sub_zg_serial_fp64")
        self.kb_sub_zg_tp = self.mod_batched.get_function("zscore_batched_sub_zg_tp32_fp64")
        self.kb_l1_box_ser = self.mod_batched.get_function("zscore_batched_l1_boxia_serial_fp64")
        self.kb_sub_box_ser = self.mod_batched.get_function("zscore_batched_sub_boxia_serial_fp64")
        self.kb_l1_box_tp = self.mod_batched.get_function("zscore_batched_l1_boxia_tp32_fp64")
        self.kb_sub_box_tp = self.mod_batched.get_function("zscore_batched_sub_boxia_tp32_fp64")
        self.kb_l1_cor_ser = self.mod_batched.get_function("zscore_batched_l1_corner_serial_fp64")
        self.kb_sub_cor_ser = self.mod_batched.get_function("zscore_batched_sub_corner_serial_fp64")
        self.kb_l1_selected = self.mod_batched.get_function("zscore_batched_l1_selected_serial_fp64")
        self.kb_sub_selected = self.mod_batched.get_function("zscore_batched_sub_selected_serial_fp64")
        self.kb_leaf_eval = self.mod_batched.get_function("zscore_batched_eval_leaves_fp64")
        self.kb_leaf_emit = self.mod_batched.get_function("zscore_batched_emit_leaves_fp64")

    @staticmethod
    def default_coarse_stride(G: int) -> int:
        """Return default coarse bin stride (`256` at `N = 65,536`, `ceil(N / 16,384)` for `N >= 4.19M`)."""
        if G <= 1024:
            return max(16, G // 4)
        return max(256, (G + 16383) // 16384)

    def compute_batched_seeds_gpu(
        self, x_dev: cp.ndarray, B: int, T: int, sample_seed: bool, monitor_from: int
    ) -> tuple[cp.ndarray, cp.ndarray, int]:
        """Compute per-stream `(mu0_dev, m20_dev, start_frame)` using exact binary64 FMA warm-up."""
        mu0_dev = cp.empty(B, dtype=cp.float64)
        m20_dev = cp.empty(B, dtype=cp.float64)
        self.kb_init(
            ((B + 127) // 128,),
            (128,),
            (x_dev, I32(B), I32(T), I32(int(sample_seed)), I32(monitor_from), mu0_dev, m20_dev),
        )
        return mu0_dev, m20_dev, (int(monitor_from) if sample_seed else 0)

    def run_batched_unpruned_oracle(
        self,
        x_dev: cp.ndarray,
        gains_dev: cp.ndarray,
        z_dev: cp.ndarray,
        mu0_dev: cp.ndarray,
        m20_dev: cp.ndarray,
        sf_dev: cp.ndarray,
        B: int,
        T: int,
        G: int,
        start_frame: int,
        monitor_from: int,
    ) -> dict[str, Any]:
        """Run the unpruned sequential binary64 FMA reference (`Unpruned FMA` in Table 7a)."""
        if z_dev.ndim != 1 or int(z_dev.shape[0]) != 4:
            raise ValueError(
                f"z_thresholds must be a 1-D array of length 4, got shape={tuple(z_dev.shape)}."
            )
        dense_dev = cp.empty((B, G, 4), dtype=cp.int32)
        ev0, ev1, ev2 = cp.cuda.Event(), cp.cuda.Event(), cp.cuda.Event()
        ev0.record()
        total = B * G
        self.kb_unpruned(
            ((total + 127) // 128,),
            (128,),
            (
                x_dev,
                I32(B),
                I32(T),
                gains_dev,
                I32(G),
                z_dev,
                mu0_dev,
                m20_dev,
                sf_dev,
                I32(start_frame),
                I32(monitor_from),
                dense_dev,
            ),
        )
        ev1.record()
        runs, offsets = self._dense_bgh_to_rle(dense_dev, B, G, 4)
        ev2.record()
        ev2.synchronize()
        return {
            "dense_dev": dense_dev,
            "runs": runs,
            "offsets": offsets,
            "compute_ms": float(cp.cuda.get_elapsed_time(ev0, ev1)),
            "total_ms": float(cp.cuda.get_elapsed_time(ev0, ev2)),
        }

    def count_batched_eq12_pruned(
        self,
        gains_dev: cp.ndarray,
        z_dev: cp.ndarray,
        max_x_dev: cp.ndarray,
        sf_dev: cp.ndarray,
        B: int,
        T: int,
        G: int,
    ) -> dict[str, Any]:
        """Count `(stream, gain, threshold)` queries excluded analytically by §3.3 Eq. (12)."""
        cnt_dev = cp.zeros(4, dtype=cp.uint64)
        total = B * G
        self.kb_eq12_cnt(
            ((total + 127) // 128,),
            (128,),
            (I32(B), I32(T), gains_dev, I32(G), z_dev, max_x_dev, sf_dev, cnt_dev),
        )
        per_k = [int(v) for v in cnt_dev.get().tolist()]
        tot_pruned = sum(per_k)
        tot_q = B * G * 4
        return {
            "total_queries": tot_q,
            "pruned_total": tot_pruned,
            "pruned_frac": round(tot_pruned / max(tot_q, 1), 6),
            "pruned_per_z_k": per_k,
        }

    def _dense_bgh_to_rle(
        self,
        dense_dev: cp.ndarray,
        B: int,
        G: int,
        H: int = 4,
        ev_pack_done: cp.cuda.Event | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        num_groups = B * H
        cap = max(4096, num_groups * 64)
        keys = cp.empty(cap, dtype=cp.uint64)
        frames = cp.empty(cap, dtype=cp.int32)
        cnt = cp.zeros(1, dtype=cp.int32)
        total = B * G * H
        self.k_d2s(
            ((total + 255) // 256,),
            (256,),
            (dense_dev, I32(B), I32(G), I32(H), keys, frames, cnt, I32(cap)),
        )
        n_starts = int(cnt.get()[0])
        if n_starts > cap:
            cap = n_starts
            keys = cp.empty(cap, dtype=cp.uint64)
            frames = cp.empty(cap, dtype=cp.int32)
            cnt.fill(0)
            self.k_d2s(
                ((total + 255) // 256,),
                (256,),
                (dense_dev, I32(B), I32(G), I32(H), keys, frames, cnt, I32(cap)),
            )
            n_starts = int(cnt.get()[0])
        order = cp.argsort(keys[:n_starts])
        runs_dev = cp.empty((n_starts, 3), dtype=cp.int32)
        off_dev = cp.zeros(num_groups + 1, dtype=cp.int32)
        self.k_s2r(
            ((n_starts + 255) // 256,),
            (256,),
            (keys, frames, order, I32(n_starts), I32(G), I32(num_groups), runs_dev, off_dev),
        )
        if ev_pack_done is not None:
            ev_pack_done.record()
        return runs_dev.get(), off_dev.get()

    def run_batched_baseline(
        self,
        method: str,
        x_dev: cp.ndarray,
        gains_dev: cp.ndarray,
        z_dev: cp.ndarray,
        max_x_dev: cp.ndarray,
        mu0_dev: cp.ndarray,
        m20_dev: cp.ndarray,
        sf_dev: cp.ndarray,
        B: int,
        T: int,
        G: int,
        start_frame: int,
        monitor_from: int,
        *,
        block_len: int = 256,
    ) -> dict[str, Any]:
        """Run batched multi-stream EWMA-Z baselines (`ZA_fp64` or `ZE256_fp64`) returning host RLE."""
        if z_dev.ndim != 1 or int(z_dev.shape[0]) != 4:
            raise ValueError(
                f"z_thresholds must be a 1-D array of length 4, got shape={tuple(z_dev.shape)}."
            )
        dense_dev = cp.empty((B, G, 4), dtype=cp.int32)
        ev0, ev1, ev2, ev_pack, ev3 = [cp.cuda.Event() for _ in range(5)]
        ev0.record()
        total = B * G
        if method == "ZA_fp64":
            ev1.record()
            self.kb_za(
                ((total + 127) // 128,),
                (128,),
                (
                    x_dev,
                    I32(B),
                    I32(T),
                    gains_dev,
                    I32(G),
                    z_dev,
                    max_x_dev,
                    mu0_dev,
                    m20_dev,
                    sf_dev,
                    I32(start_frame),
                    I32(monitor_from),
                    dense_dev,
                ),
            )
            ev2.record()
        elif method == "ZE256_fp64":
            num_blocks = (T + block_len - 1) // block_len
            xmin_b = cp.empty((B, num_blocks), dtype=cp.float64)
            xmax_b = cp.empty((B, num_blocks), dtype=cp.float64)
            x2min_b = cp.empty((B, num_blocks), dtype=cp.float64)
            x2max_b = cp.empty((B, num_blocks), dtype=cp.float64)
            self.kb_blk(
                ((B * num_blocks + 127) // 128,),
                (128,),
                (x_dev, I32(B), I32(T), I32(block_len), I32(num_blocks), xmin_b, xmax_b, x2min_b, x2max_b),
            )
            ev1.record()
            self.kb_ze(
                ((total + 127) // 128,),
                (128,),
                (
                    x_dev,
                    I32(B),
                    I32(T),
                    xmin_b,
                    xmax_b,
                    x2min_b,
                    x2max_b,
                    I32(block_len),
                    I32(num_blocks),
                    gains_dev,
                    I32(G),
                    z_dev,
                    max_x_dev,
                    mu0_dev,
                    m20_dev,
                    sf_dev,
                    I32(start_frame),
                    I32(monitor_from),
                    dense_dev,
                ),
            )
            ev2.record()
        else:
            raise ValueError(f"Unsupported batched Z-Score baseline: {method!r}")

        runs, offsets = self._dense_bgh_to_rle(dense_dev, B, G, 4, ev_pack_done=ev_pack)
        ev3.record()
        ev3.synchronize()
        return {
            "runs": runs,
            "offsets": offsets,
            "stages_ms": {
                "prep_ms": float(cp.cuda.get_elapsed_time(ev0, ev1)),
                "compute_ms": float(cp.cuda.get_elapsed_time(ev1, ev2)),
                "output_gpu_pack_ms": float(cp.cuda.get_elapsed_time(ev2, ev_pack)),
                "output_d2h_ms": float(cp.cuda.get_elapsed_time(ev_pack, ev3)),
                "output_total_ms": float(cp.cuda.get_elapsed_time(ev2, ev3)),
                "total_ms": float(cp.cuda.get_elapsed_time(ev0, ev3)),
            },
        }

    def run_batched_shared(
        self,
        x_dev: cp.ndarray,
        gains_dev: cp.ndarray,
        z_dev: cp.ndarray,
        max_x_dev: cp.ndarray,
        mu0_dev: cp.ndarray,
        m20_dev: cp.ndarray,
        sf_dev: cp.ndarray,
        B: int,
        T: int,
        G: int,
        start_frame: int,
        monitor_from: int,
        *,
        bin_stride: int | None = None,
        splits: tuple[int, ...] | None = None,
        axis_mode: str = "serial",
        envelope_mode: str = "affine0",
    ) -> dict[str, Any]:
        """Run batched multi-stream EWMA-Z interval sharing (`ZG`, `BoxIA`, `CornerIA`, `Selected`)."""
        if z_dev.ndim != 1 or int(z_dev.shape[0]) != 4:
            raise ValueError(
                f"z_thresholds must be a 1-D array of length 4, got shape={tuple(z_dev.shape)}."
            )
        if axis_mode not in ("tp32", "serial"):
            raise ValueError(f"Invalid batched axis_mode={axis_mode!r}; expected 'serial' or 'tp32'.")
        if envelope_mode not in ("affine0", "boxia", "corner", "selected"):
            raise ValueError(f"Invalid batched envelope_mode={envelope_mode!r}")
        if envelope_mode in ("corner", "selected") and axis_mode != "serial":
            raise ValueError("Both corner methods use serial probes.")

        if bin_stride is None:
            bin_stride = self.default_coarse_stride(G)
        num_bins = (G + bin_stride - 1) // bin_stride
        if splits is None:
            if bin_stride <= 16:
                splits = (4,)
            elif bin_stride <= 64:
                splits = (4, 4)
            else:
                splits = (4, 4, 4)
        leaf_width = bin_stride
        for factor in splits:
            leaf_width = (leaf_width + factor - 1) // factor

        total_l1_jobs = B * num_bins
        node_cap = max(65536, total_l1_jobs * 4)
        seg_cap = max(131072, total_l1_jobs * 6)
        nodes_a = cp.empty((node_cap, 4), dtype=cp.int32)
        nodes_b = cp.empty((node_cap, 4), dtype=cp.int32)
        cnt_a = cp.zeros(1, dtype=cp.int32)
        cnt_b = cp.zeros(1, dtype=cp.int32)
        seg_buf = cp.empty(seg_cap * 6, dtype=cp.int32)
        seg_cnt = cp.zeros(1, dtype=cp.int32)

        def _ensure_seg_cap(needed: int) -> None:
            nonlocal seg_buf, seg_cap
            if needed <= seg_cap:
                return
            cur_n = int(seg_cnt.get()[0])
            new_cap = max(needed, seg_cap * 2)
            new_buf = cp.empty(new_cap * 6, dtype=cp.int32)
            if cur_n > 0:
                new_buf[: cur_n * 6] = seg_buf[: cur_n * 6]
            seg_buf = new_buf
            seg_cap = new_cap

        use_tp = axis_mode == "tp32"
        ev0, ev1, ev2, ev_pack, ev3 = [cp.cuda.Event() for _ in range(5)]
        ev0.record()

        l1_args = (
            x_dev,
            I32(B),
            I32(T),
            gains_dev,
            I32(G),
            z_dev,
            I32(bin_stride),
            max_x_dev,
            mu0_dev,
            m20_dev,
            sf_dev,
            I32(start_frame),
            I32(monitor_from),
            nodes_a,
            cnt_a,
            I32(node_cap),
            seg_buf,
            seg_cnt,
            I32(seg_cap),
        )
        if envelope_mode == "boxia":
            if use_tp:
                self.kb_l1_box_tp(((total_l1_jobs + 3) // 4,), (128,), l1_args)
            else:
                self.kb_l1_box_ser(((total_l1_jobs + 127) // 128,), (128,), l1_args)
        elif envelope_mode == "selected":
            self.kb_l1_selected(((total_l1_jobs + 127) // 128,), (128,), l1_args)
        elif envelope_mode == "corner":
            self.kb_l1_cor_ser(((total_l1_jobs + 127) // 128,), (128,), l1_args)
        else:
            if use_tp:
                self.kb_l1_zg_tp(((total_l1_jobs + 3) // 4,), (128,), l1_args)
            else:
                self.kb_l1_zg_ser(((total_l1_jobs + 127) // 128,), (128,), l1_args)
        ev1.record()

        src_n, dst_n = nodes_a, nodes_b
        src_c, dst_c = cnt_a, cnt_b
        level_counts = [int(src_c.get()[0])]
        for factor in splits:
            n_in = level_counts[-1]
            dst_c.fill(0)
            if n_in == 0:
                level_counts.append(0)
                src_n, dst_n = dst_n, src_n
                src_c, dst_c = dst_c, src_c
                continue
            worst_out = n_in * factor
            if worst_out > dst_n.shape[0]:
                dst_n = cp.empty((max(worst_out, dst_n.shape[0] * 2), 4), dtype=cp.int32)
            _ensure_seg_cap(int(seg_cnt.get()[0]) + worst_out)
            dst_cap_cur = int(dst_n.shape[0])
            max_batch_parents = max(1, 16_777_216 // max(1, factor))
            for start_p in range(0, n_in, max_batch_parents):
                bp = min(max_batch_parents, n_in - start_p)
                b_src = src_n if (start_p == 0 and bp == n_in) else src_n[start_p : start_p + bp]
                b_cnt = src_c if (start_p == 0 and bp == n_in) else cp.array([bp], dtype=cp.int32)
                sub_args = (
                    x_dev,
                    I32(T),
                    gains_dev,
                    z_dev,
                    I32(factor),
                    max_x_dev,
                    mu0_dev,
                    m20_dev,
                    sf_dev,
                    I32(start_frame),
                    I32(monitor_from),
                    b_src,
                    b_cnt,
                    dst_n,
                    dst_c,
                    I32(dst_cap_cur),
                    seg_buf,
                    seg_cnt,
                    I32(seg_cap),
                )
                if envelope_mode == "boxia":
                    if use_tp:
                        self.kb_sub_box_tp((min(65535, (bp * factor + 3) // 4),), (128,), sub_args)
                    else:
                        self.kb_sub_box_ser(((bp * factor + 127) // 128,), (128,), sub_args)
                elif envelope_mode == "selected":
                    self.kb_sub_selected(((bp * factor + 127) // 128,), (128,), sub_args)
                elif envelope_mode == "corner":
                    self.kb_sub_cor_ser(((bp * factor + 127) // 128,), (128,), sub_args)
                else:
                    if use_tp:
                        self.kb_sub_zg_tp((min(65535, (bp * factor + 3) // 4),), (128,), sub_args)
                    else:
                        self.kb_sub_zg_ser(((bp * factor + 127) // 128,), (128,), sub_args)
            src_n, dst_n = dst_n, src_n
            src_c, dst_c = dst_c, src_c
            level_counts.append(int(src_c.get()[0]))

        n_leaves = level_counts[-1]
        if n_leaves > 0:
            max_batch_leaves = max(1, 16_777_216 // max(1, leaf_width))
            for start_l in range(0, n_leaves, max_batch_leaves):
                bn = min(max_batch_leaves, n_leaves - start_l)
                b_nodes = src_n if (start_l == 0 and bn == n_leaves) else src_n[start_l : start_l + bn]
                b_cnt = src_c if (start_l == 0 and bn == n_leaves) else cp.array([bn], dtype=cp.int32)
                _ensure_seg_cap(int(seg_cnt.get()[0]) + bn * leaf_width)
                leaf_ans = cp.empty(bn * leaf_width, dtype=cp.int32)
                self.kb_leaf_eval(
                    ((bn * leaf_width + 127) // 128,),
                    (128,),
                    (
                        x_dev,
                        I32(T),
                        gains_dev,
                        z_dev,
                        mu0_dev,
                        m20_dev,
                        sf_dev,
                        I32(start_frame),
                        I32(monitor_from),
                        b_nodes,
                        b_cnt,
                        I32(leaf_width),
                        leaf_ans,
                    ),
                )
                self.kb_leaf_emit(
                    ((bn + 127) // 128,),
                    (128,),
                    (b_nodes, b_cnt, I32(leaf_width), leaf_ans, seg_buf, seg_cnt, I32(seg_cap)),
                )
                del leaf_ans
        ev2.record()

        runs, offsets = self.merge_segments_to_rle(
            seg_buf, seg_cnt, num_groups=B * 4, ev_pack_done=ev_pack
        )
        ev3.record()
        ev3.synchronize()
        return {
            "runs": runs,
            "offsets": offsets,
            "stages_ms": {
                "bound_ms": float(cp.cuda.get_elapsed_time(ev0, ev1)),
                "refine_ms": float(cp.cuda.get_elapsed_time(ev1, ev2)),
                "output_gpu_pack_ms": float(cp.cuda.get_elapsed_time(ev2, ev_pack)),
                "output_d2h_ms": float(cp.cuda.get_elapsed_time(ev_pack, ev3)),
                "output_total_ms": float(cp.cuda.get_elapsed_time(ev2, ev3)),
                "total_ms": float(cp.cuda.get_elapsed_time(ev0, ev3)),
            },
            "pruning_anatomy": {
                "B": B,
                "G": G,
                "bin_stride": bin_stride,
                "num_coarse_bins_per_stream": num_bins,
                "splits": list(splits),
                "leaf_width": leaf_width,
                "level_unresolved_counts": level_counts,
                "max_leaf_queries": n_leaves * leaf_width,
            },
        }

    def merge_segments_to_rle(
        self,
        seg_buf: cp.ndarray,
        seg_count_dev: cp.ndarray,
        num_groups: int = 4,
        ev_pack_done: cp.cuda.Event | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sort emitted `RleSegment` records on GPU and coalesce into maximal host RLE."""
        n_segs = int(seg_count_dev.get()[0])
        keys = cp.empty(n_segs, dtype=cp.uint64)
        self.k_ext_keys(((n_segs + 255) // 256,), (256,), (seg_buf, I32(n_segs), keys))
        order = cp.argsort(keys)
        grp_lo = cp.zeros(num_groups, dtype=cp.int32)
        grp_hi = cp.zeros(num_groups, dtype=cp.int32)
        self.k_find_grp(
            ((n_segs + 255) // 256,),
            (256,),
            (seg_buf, order, I32(n_segs), I32(num_groups), grp_lo, grp_hi),
        )
        run_cnts = cp.empty(num_groups, dtype=cp.int32)
        self.k_cnt_runs(
            ((num_groups + 127) // 128,),
            (128,),
            (seg_buf, order, grp_lo, grp_hi, I32(num_groups), run_cnts),
        )
        out_off_dev = cp.zeros(num_groups + 1, dtype=cp.int32)
        out_off_dev[1:] = cp.cumsum(run_cnts, dtype=cp.int32)
        total_runs = int(out_off_dev[-1].get())
        out_runs_dev = cp.empty((total_runs, 3), dtype=cp.int32)
        self.k_wrt_runs(
            ((num_groups + 127) // 128,),
            (128,),
            (seg_buf, order, grp_lo, grp_hi, out_off_dev, I32(num_groups), out_runs_dev),
        )
        if ev_pack_done is not None:
            ev_pack_done.record()
        return out_runs_dev.get(), out_off_dev.get()

    def run_shared(
        self,
        x_dev: cp.ndarray,
        gains_dev: cp.ndarray,
        z_dev: cp.ndarray,
        T: int,
        G: int,
        max_x: float,
        sigma_floor: float,
        sample_seed: bool,
        monitor_from: int,
        *,
        num_coarse_bins: int = 16384,
        splits: tuple[int, ...] = (8, 8),
        axis_mode: str = "tp32",
        envelope_mode: str = "affine0",
    ) -> dict[str, Any]:
        """Run single-stream EWMA-Z interval sharing (`ZG`, `BoxIA`, `CornerIA`) returning host RLE."""
        if axis_mode not in ("tp32", "serial"):
            raise ValueError(f"Invalid Z-Score axis_mode={axis_mode!r}")
        if envelope_mode not in ("affine0", "boxia", "corner"):
            raise ValueError(f"Invalid Z-Score envelope_mode={envelope_mode!r}")
        if envelope_mode == "corner" and axis_mode != "serial":
            raise ValueError("envelope_mode='corner' supports axis_mode='serial'")

        bin_stride = (G + num_coarse_bins - 1) // num_coarse_bins
        leaf_width = bin_stride
        for factor in splits:
            leaf_width = (leaf_width + factor - 1) // factor

        node_cap = max(262144, num_coarse_bins * 4)
        seg_cap = max(524288, num_coarse_bins * 8)
        nodes_a = cp.empty((node_cap, 3), dtype=cp.int32)
        nodes_b = cp.empty((node_cap, 3), dtype=cp.int32)
        cnt_a = cp.zeros(1, dtype=cp.int32)
        cnt_b = cp.zeros(1, dtype=cp.int32)
        seg_buf = cp.empty(seg_cap * 6, dtype=cp.int32)
        seg_cnt = cp.zeros(1, dtype=cp.int32)
        stats_dev = cp.zeros(6, dtype=cp.uint64)

        ev0, ev1, ev2, ev_pack, ev3 = [cp.cuda.Event() for _ in range(5)]
        ev0.record()

        l1_args = (
            x_dev,
            I32(T),
            gains_dev,
            I32(G),
            z_dev,
            I32(bin_stride),
            F64(max_x),
            F64(sigma_floor),
            I32(int(sample_seed)),
            I32(monitor_from),
            nodes_a,
            cnt_a,
            I32(node_cap),
            seg_buf,
            seg_cnt,
            I32(seg_cap),
            stats_dev,
        )
        if envelope_mode == "boxia" and axis_mode == "serial":
            self.k_boxia_l1(((num_coarse_bins + 127) // 128,), (128,), l1_args)
        elif envelope_mode == "boxia" and axis_mode == "tp32":
            self.k_boxia_tp_l1(((num_coarse_bins + 3) // 4,), (128,), l1_args)
        elif envelope_mode == "corner":
            self.k_corner_ser_l1(((num_coarse_bins + 127) // 128,), (128,), l1_args)
        elif axis_mode == "serial":
            self.k_zg_ser_l1(((num_coarse_bins + 127) // 128,), (128,), l1_args)
        else:
            self.k_lvl1(((num_coarse_bins + 3) // 4,), (128,), l1_args)
        ev1.record()

        def _z_ensure_seg_cap(needed: int) -> None:
            nonlocal seg_buf, seg_cap
            if needed <= seg_cap:
                return
            cur_n = int(seg_cnt.get()[0])
            new_cap = max(needed, seg_cap * 2)
            new_buf = cp.empty(new_cap * 6, dtype=cp.int32)
            if cur_n > 0:
                new_buf[: cur_n * 6] = seg_buf[: cur_n * 6]
            seg_buf = new_buf
            seg_cap = new_cap

        src_n, dst_n = nodes_a, nodes_b
        src_c, dst_c = cnt_a, cnt_b
        level_counts = [int(src_c.get()[0])]
        for factor in splits:
            n_in = level_counts[-1]
            dst_c.fill(0)
            if n_in == 0:
                level_counts.append(0)
                src_n, dst_n = dst_n, src_n
                src_c, dst_c = dst_c, src_c
                continue
            worst_out = n_in * factor
            if worst_out > dst_n.shape[0]:
                dst_n = cp.empty((max(worst_out, dst_n.shape[0] * 2), 3), dtype=cp.int32)
            _z_ensure_seg_cap(int(seg_cnt.get()[0]) + worst_out)
            dst_cap_cur = int(dst_n.shape[0])
            max_batch_parents = max(1, 33_554_432 // max(1, factor))
            for start_p in range(0, n_in, max_batch_parents):
                batch_p = min(max_batch_parents, n_in - start_p)
                batch_src = (
                    src_n if (start_p == 0 and batch_p == n_in) else src_n[start_p : start_p + batch_p]
                )
                batch_cnt = (
                    src_c
                    if (start_p == 0 and batch_p == n_in)
                    else cp.array([batch_p], dtype=cp.int32)
                )
                if axis_mode == "serial":
                    total_jobs = batch_p * factor
                    ser_sub_k = (
                        self.k_boxia_ser_sub
                        if envelope_mode == "boxia"
                        else (
                            self.k_corner_ser_sub if envelope_mode == "corner" else self.k_zg_ser_sub
                        )
                    )
                    ser_sub_k(
                        ((total_jobs + 127) // 128,),
                        (128,),
                        (
                            x_dev,
                            I32(T),
                            gains_dev,
                            I32(G),
                            z_dev,
                            F64(max_x),
                            F64(sigma_floor),
                            I32(int(sample_seed)),
                            I32(monitor_from),
                            batch_src,
                            I32(batch_p),
                            I32(factor),
                            dst_n,
                            dst_c,
                            I32(dst_cap_cur),
                            seg_buf,
                            seg_cnt,
                            I32(seg_cap),
                            stats_dev,
                        ),
                    )
                elif envelope_mode == "boxia":
                    total_warps = min(batch_p * factor, 65536)
                    blocks = max(1, (total_warps + 3) // 4)
                    self.k_boxia_tp_sub(
                        (blocks,),
                        (128,),
                        (
                            x_dev,
                            I32(T),
                            gains_dev,
                            z_dev,
                            I32(factor),
                            F64(max_x),
                            F64(sigma_floor),
                            I32(int(sample_seed)),
                            I32(monitor_from),
                            batch_src,
                            batch_cnt,
                            dst_n,
                            dst_c,
                            I32(dst_cap_cur),
                            seg_buf,
                            seg_cnt,
                            I32(seg_cap),
                            stats_dev,
                        ),
                    )
                else:
                    total_warps = min(batch_p * factor, 65536)
                    blocks = max(1, (total_warps + 3) // 4)
                    self.k_sub(
                        (blocks,),
                        (128,),
                        (
                            x_dev,
                            I32(T),
                            gains_dev,
                            z_dev,
                            I32(factor),
                            F64(max_x),
                            F64(sigma_floor),
                            I32(int(sample_seed)),
                            I32(monitor_from),
                            batch_src,
                            batch_cnt,
                            dst_n,
                            dst_c,
                            I32(dst_cap_cur),
                            seg_buf,
                            seg_cnt,
                            I32(seg_cap),
                            stats_dev[3:],
                        ),
                    )
            src_n, dst_n = dst_n, src_n
            src_c, dst_c = dst_c, src_c
            level_counts.append(int(src_c.get()[0]))

        n_leaves = level_counts[-1]
        if n_leaves > 0:
            max_batch_leaves = max(1, (16 * 1024 * 1024) // max(1, leaf_width))
            if n_leaves <= max_batch_leaves:
                _z_ensure_seg_cap(int(seg_cnt.get()[0]) + n_leaves * leaf_width)
                leaf_ans = cp.empty(n_leaves * leaf_width, dtype=cp.int32)
                self.k_leaf_eval(
                    ((n_leaves * leaf_width + 127) // 128,),
                    (128,),
                    (
                        x_dev,
                        I32(T),
                        gains_dev,
                        z_dev,
                        F64(sigma_floor),
                        I32(int(sample_seed)),
                        I32(monitor_from),
                        src_n,
                        src_c,
                        I32(leaf_width),
                        leaf_ans,
                        stats_dev,
                    ),
                )
                self.k_leaf_emit(
                    ((n_leaves + 127) // 128,),
                    (128,),
                    (src_n, src_c, I32(leaf_width), leaf_ans, seg_buf, seg_cnt, I32(seg_cap)),
                )
            else:
                for start_l in range(0, n_leaves, max_batch_leaves):
                    batch_n = min(max_batch_leaves, n_leaves - start_l)
                    batch_nodes = src_n[start_l : start_l + batch_n]
                    batch_cnt_dev = cp.array([batch_n], dtype=cp.int32)
                    _z_ensure_seg_cap(int(seg_cnt.get()[0]) + batch_n * leaf_width)
                    leaf_ans = cp.empty(batch_n * leaf_width, dtype=cp.int32)
                    self.k_leaf_eval(
                        ((batch_n * leaf_width + 127) // 128,),
                        (128,),
                        (
                            x_dev,
                            I32(T),
                            gains_dev,
                            z_dev,
                            F64(sigma_floor),
                            I32(int(sample_seed)),
                            I32(monitor_from),
                            batch_nodes,
                            batch_cnt_dev,
                            I32(leaf_width),
                            leaf_ans,
                            stats_dev,
                        ),
                    )
                    self.k_leaf_emit(
                        ((batch_n + 127) // 128,),
                        (128,),
                        (
                            batch_nodes,
                            batch_cnt_dev,
                            I32(leaf_width),
                            leaf_ans,
                            seg_buf,
                            seg_cnt,
                            I32(seg_cap),
                        ),
                    )
                    del leaf_ans
        ev2.record()

        runs, offsets = self.merge_segments_to_rle(
            seg_buf, seg_cnt, num_groups=4, ev_pack_done=ev_pack
        )
        ev3.record()
        ev3.synchronize()

        st = [int(v) for v in stats_dev.get()]
        return {
            "runs": runs,
            "offsets": offsets,
            "stages_ms": {
                "prep_ms": 0.0,
                "bound_ms": float(cp.cuda.get_elapsed_time(ev0, ev1)),
                "refine_ms": float(cp.cuda.get_elapsed_time(ev1, ev2)),
                "output_gpu_pack_ms": float(cp.cuda.get_elapsed_time(ev2, ev_pack)),
                "output_d2h_ms": float(cp.cuda.get_elapsed_time(ev_pack, ev3)),
                "output_total_ms": float(cp.cuda.get_elapsed_time(ev2, ev3)),
                "total_ms": float(cp.cuda.get_elapsed_time(ev0, ev3)),
            },
            "pruning_anatomy": {
                "envelope_mode": envelope_mode,
                "axis_mode": axis_mode,
                "num_coarse_bins_x4": num_coarse_bins * 4,
                "o1_analytic_pruned_bins": st[0],
                "level1_envelope_certified_bins": st[1],
                "level1_unresolved_bins": st[2],
                "subdivision_certified_nodes": st[3],
                "level_unresolved_counts": level_counts,
                "leaf_width": leaf_width,
                "max_leaf_queries": n_leaves * leaf_width,
                "evaluated_leaf_trajectories": st[5],
                "total_visited_frames": st[4],
            },
        }

    def run_baseline(
        self,
        method: str,
        x_dev: cp.ndarray,
        gains_dev: cp.ndarray,
        z_dev: cp.ndarray,
        T: int,
        G: int,
        max_x: float,
        sigma_floor: float,
        sample_seed: bool,
        monitor_from: int,
        block_len: int = 256,
    ) -> dict[str, Any]:
        """Run single-stream EWMA-Z baselines (`ZA_fp64` or `ZE256_fp64`) returning host RLE."""
        dense_dev = cp.empty((G, 4), dtype=cp.int32)
        ev0, ev1, ev1b, ev2, ev_pack, ev3 = [cp.cuda.Event() for _ in range(6)]
        ev0.record()
        n_cands_out = 0

        if method == "ZA_fp64":
            ev1.record()
            ev1b.record()
            self.k_za(
                ((G + 127) // 128,),
                (128,),
                (
                    x_dev,
                    I32(T),
                    gains_dev,
                    I32(G),
                    z_dev,
                    F64(max_x),
                    F64(sigma_floor),
                    I32(int(sample_seed)),
                    I32(monitor_from),
                    dense_dev,
                ),
            )
            ev2.record()
        elif method == "ZE256_fp64":
            block_len = 256
            num_blocks = (T + block_len - 1) // block_len
            bmin_x = cp.empty(num_blocks, dtype=cp.float64)
            bmax_x = cp.empty(num_blocks, dtype=cp.float64)
            bmin_xx = cp.empty(num_blocks, dtype=cp.float64)
            bmax_xx = cp.empty(num_blocks, dtype=cp.float64)
            self.k_zblk(
                ((num_blocks + 127) // 128,),
                (128,),
                (x_dev, I32(T), I32(block_len), I32(num_blocks), bmin_x, bmax_x, bmin_xx, bmax_xx),
            )
            ev1.record()

            cand_q = cp.empty((G, 2), dtype=cp.int32)
            cand_cnt = cp.zeros(1, dtype=cp.int32)
            self.k_ze_filt(
                ((G + 127) // 128,),
                (128,),
                (
                    x_dev,
                    bmin_x,
                    bmax_x,
                    bmin_xx,
                    bmax_xx,
                    I32(T),
                    I32(block_len),
                    I32(num_blocks),
                    gains_dev,
                    I32(G),
                    z_dev,
                    F64(max_x),
                    F64(sigma_floor),
                    I32(int(sample_seed)),
                    I32(monitor_from),
                    dense_dev,
                    cand_q,
                    cand_cnt,
                    I32(G),
                ),
            )
            ev1b.record()

            n_cands = int(cand_cnt.get()[0])
            n_cands_out = n_cands
            if n_cands > 0:
                self.k_ze_ver(
                    ((n_cands + 127) // 128,),
                    (128,),
                    (
                        x_dev,
                        I32(T),
                        gains_dev,
                        z_dev,
                        F64(sigma_floor),
                        I32(int(sample_seed)),
                        I32(monitor_from),
                        cand_q,
                        cand_cnt,
                        dense_dev,
                    ),
                )
            ev2.record()
        else:
            raise ValueError(f"Unsupported single-stream Z-Score baseline: {method!r}")

        cap = max(65536, 4 * 4096)
        keys = cp.empty(cap, dtype=cp.uint64)
        frames = cp.empty(cap, dtype=cp.int32)
        cnt = cp.zeros(1, dtype=cp.int32)
        total = G * 4
        self.k_d2s(
            ((total + 255) // 256,),
            (256,),
            (dense_dev, I32(1), I32(G), I32(4), keys, frames, cnt, I32(cap)),
        )
        n_starts = int(cnt.get()[0])
        if n_starts > cap:
            cap = n_starts
            keys = cp.empty(cap, dtype=cp.uint64)
            frames = cp.empty(cap, dtype=cp.int32)
            cnt.fill(0)
            self.k_d2s(
                ((total + 255) // 256,),
                (256,),
                (dense_dev, I32(1), I32(G), I32(4), keys, frames, cnt, I32(cap)),
            )
            n_starts = int(cnt.get()[0])
        order = cp.argsort(keys[:n_starts])
        runs_dev = cp.empty((n_starts, 3), dtype=cp.int32)
        off_dev = cp.zeros(5, dtype=cp.int32)
        self.k_s2r(
            ((n_starts + 255) // 256,),
            (256,),
            (keys, frames, order, I32(n_starts), I32(G), I32(4), runs_dev, off_dev),
        )
        ev_pack.record()
        runs, offsets = runs_dev.get(), off_dev.get()
        ev3.record()
        ev3.synchronize()
        payload = {"runs": runs, "offsets": offsets}

        return {
            **payload,
            "n_cands": n_cands_out,
            "stages_ms": {
                "prep_ms": float(cp.cuda.get_elapsed_time(ev0, ev1)),
                "bound_ms": float(cp.cuda.get_elapsed_time(ev1, ev1b)),
                "refine_ms": float(cp.cuda.get_elapsed_time(ev1b, ev2)),
                "output_gpu_pack_ms": float(cp.cuda.get_elapsed_time(ev2, ev_pack)),
                "output_d2h_ms": float(cp.cuda.get_elapsed_time(ev_pack, ev3)),
                "output_total_ms": float(cp.cuda.get_elapsed_time(ev2, ev3)),
                "total_ms": float(cp.cuda.get_elapsed_time(ev0, ev3)),
            },
        }
