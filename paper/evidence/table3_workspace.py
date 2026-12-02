"""Common tree, FMA leaf and host-output workspace for Table 3(a)."""
import sys
import numpy as np
import cupy as cp
from study_paths import HERE, artifact_root

ART = artifact_root()
sys.path.insert(0, str(ART / "src/py"))
from gpu_runners import EwmaGpuEngine

B, T, G, K, STRIDE, W = 466, 4096, 65536, 4, 1024, 64
TILES = G // STRIDE
SEG, NODE, LEAF = 1 << 24, 1 << 20, 1 << 24
I = np.int32


from ordinary_box import OrdinaryBox


class SharedWorkspace:
    def __init__(self, e, ia, n_gains=G, stride=STRIDE, leaf_width=W, workspace_plan=None):
        if not (1 <= leaf_width <= stride <= n_gains) or n_gains % stride:
            raise ValueError("Expected a grid divisible by its initial interval width")
        self.n_gains, self.stride, self.leaf_width = n_gains, stride, leaf_width
        self.tiles = n_gains // stride
        self.steps = []
        width = stride
        while width > leaf_width:
            width = max(leaf_width, (width + 3) // 4)
            self.steps.append(width)
        if workspace_plan not in (None, "box", "endpoints"):
            raise ValueError(workspace_plan)
        self.workspace_plan = workspace_plan
        self.node_capacity, self.segment_capacity, self.leaf_capacity = NODE, SEG, LEAF
        child_parents = NODE
        pitch = 16
        if workspace_plan is not None:
            # A fully unresolved four-way tree bounds every level using input
            # dimensions alone. The leaf and segment bounds include padding.
            self.node_capacity = B * K * self.tiles * 4**len(self.steps)
            self.leaf_capacity = self.node_capacity * leaf_width
            self.segment_capacity = self.leaf_capacity
            child_parents = self.node_capacity // 4 if self.steps else 0
            pitch = 16 if workspace_plan == "endpoints" else 4
        self.e, self.ia = e, ia
        module = cp.RawModule(
            code=(HERE / "common_leaf.cu").read_text(encoding="utf8"),
            options=("--fmad=false", "--std=c++17", "-I" + str(ART / "src/cuda")),
        )
        self.leaf = module.get_function("common_leaf")
        self.emit = module.get_function("common_emit")
        self.nodes = [cp.empty(self.node_capacity * pitch, dtype=cp.int32) for _ in range(2)]
        self.counts = [cp.zeros(1, dtype=cp.int32) for _ in range(2)]
        self.segs = cp.empty(self.segment_capacity * 6, dtype=cp.int32)
        self.seg_count = cp.zeros(1, dtype=cp.int32)
        self.frames = cp.empty(self.leaf_capacity, dtype=cp.int32)
        self.end_coarse = None
        self.end_child = None
        if workspace_plan != "box":
            self.end_coarse = cp.empty(B * (self.tiles + 1) * 4 * 6, dtype=cp.int32)
            self.end_child = cp.empty(child_parents * 5 * 6, dtype=cp.int32)
        self.step_counter = cp.zeros(1, dtype=cp.uint64) if workspace_plan != "endpoints" else None
        self.bytes = sum(
            a.nbytes
            for a in [
                *self.nodes,
                *self.counts,
                self.segs,
                self.seg_count,
                self.frames,
                self.end_coarse,
                self.end_child,
                self.step_counter,
            ] if a is not None
        )

    def run(self, method, args, examine=False, full_nodes=False):
        G, STRIDE, W, TILES = self.n_gains, self.stride, self.leaf_width, self.tiles
        x, g, h, mx = args
        if method not in {"box", "endpoints"}:
            raise ValueError(method)
        if self.workspace_plan is not None and self.workspace_plan != method:
            raise ValueError("This workspace is reserved for the other interval method.")
        node_cap, seg_cap = self.node_capacity, self.segment_capacity
        endpoint = method == "endpoints"
        pitch = 16 if endpoint else 4
        ev = [cp.cuda.Event() for _ in range(6)]
        first, second = self.nodes
        count, other = self.counts
        zero = I(0)
        nodes = []
        seg = self.segs
        sc = self.seg_count
        ev[0].record()
        count.fill(0)
        other.fill(0)
        sc.fill(0)
        if endpoint:
            jobs = B * (TILES + 1)
            self.e.k_coarse_ser(
                ((jobs + 127) // 128,),
                (128,),
                (x, I(T), g, I(G), h, I(B), I(STRIDE), I(TILES), mx, self.end_coarse),
            )
            jobs = B * TILES * 4
            self.e.k_cls_coarse(
                ((jobs + 255) // 256,),
                (256,),
                (
                    I(B),
                    I(G),
                    I(T),
                    I(STRIDE),
                    I(TILES),
                    g,
                    h,
                    mx,
                    self.end_coarse,
                    first,
                    count,
                    I(node_cap),
                    seg,
                    sc,
                    I(seg_cap),
                ),
            )
        else:
            coarse = self.ia.k_box_coarse
            coarse(
                ((B * TILES + 127) // 128,),
                (128,),
                (
                    x,
                    I(T),
                    g,
                    I(G),
                    h,
                    I(B),
                    I(STRIDE),
                    I(TILES),
                    first,
                    count,
                    I(node_cap),
                    seg,
                    sc,
                    I(seg_cap),
                    zero,
                    self.step_counter,
                ),
            )
        ev[1].record()
        n = int(count.get()[0])
        assert n <= node_cap
        for step in self.steps:
            if examine:
                nodes.append(first[: n * pitch].reshape(n, pitch)[:, :(pitch if full_nodes else 4)].get())
            if n == 0:
                continue
            total = n * 4
            assert total <= node_cap and int(sc.get()[0]) + total <= seg_cap
            other.fill(0)
            if endpoint:
                jobs = n * 5
                self.e.k_sub_ser(
                    ((jobs + 127) // 128,),
                    (128,),
                    (x, I(T), g, I(G), h, mx, first, count, I(4), I(step), self.end_child),
                )
                self.e.k_cls_child(
                    ((total + 255) // 256,),
                    (256,),
                    (
                        I(G),
                        I(T),
                        g,
                        h,
                        mx,
                        first,
                        count,
                        self.end_child,
                        I(4),
                        I(step),
                        second,
                        other,
                        I(node_cap),
                        seg,
                        sc,
                        I(seg_cap),
                    ),
                )
            else:
                refine = self.ia.k_box_refine
                refine(
                    ((total + 127) // 128,),
                    (128,),
                    (
                        x,
                        I(T),
                        g,
                        h,
                        first,
                        count,
                        I(4),
                        I(step),
                        second,
                        other,
                        I(node_cap),
                        seg,
                        sc,
                        I(seg_cap),
                        zero,
                        self.step_counter,
                    ),
                )
            first, second = second, first
            count, other = other, count
            n = int(count.get()[0])
            assert n <= node_cap
        if examine:
            nodes.append(first[: n * pitch].reshape(n, pitch)[:, :(pitch if full_nodes else 4)].get())
        nquery = n * W
        assert nquery <= self.leaf_capacity and int(sc.get()[0]) + nquery <= seg_cap
        ev[2].record()
        if n:
            self.leaf(
                ((nquery + 127) // 128,), (128,), (x, I(T), g, h, first, I(pitch), I(n), I(W), self.frames)
            )
            self.emit(
                ((n + 127) // 128,), (128,), (first, I(pitch), I(n), I(W), self.frames, seg, sc, I(seg_cap))
            )
        ev[3].record()
        r, o = self.e.merge_segments_to_rle(seg, sc, B * K, ev_pack_done=ev[4])
        ev[5].record()
        ev[5].synchronize()
        ms = lambda a, b: float(cp.cuda.get_elapsed_time(ev[a], ev[b]))
        return {
            "runs": r,
            "offsets": o,
            "nodes": nodes,
            "stages_ms": {
                "bound_ms": ms(0, 1),
                "refine_ms": ms(1, 3),
                "tree_ms": ms(1, 2),
                "leaf_ms": ms(2, 3),
                "output_total_ms": ms(3, 5),
                "output_gpu_pack_ms": ms(3, 4),
                "output_d2h_ms": ms(4, 5),
                "total_ms": ms(0, 5),
            },
        }
