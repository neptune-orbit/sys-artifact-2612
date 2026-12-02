"""Repeat a single Figure 3(c) point with identical limits on resident thread blocks."""

import argparse
import json
import numpy as np
from plan import grid, inputs


def main(m, cap, reps):
    import cupy as cp
    from gpu_runners import _load_module

    x = inputs("mawi", 1).ravel()
    # The measured sweep uses the first M points of one fixed 65,536-point grid.
    xd = cp.asarray(x)
    gd = cp.asarray(grid(65536))
    hd = cp.asarray(np.quantile(x, [0.5, 0.9, 0.99, 0.999]))
    module = _load_module("ewma_capped.cu")
    times = {}
    out = {}
    for temporal in (False, True):
        name = "tp32" if temporal else "serial"
        f = module.get_function("sweep_capped_" + name + "_fp64")
        blocks = min(cap, max(1, (m + 3) // 4 if temporal else (m + 127) // 128))
        result = cp.empty((m, 4), dtype=cp.int32)
        args = (xd, np.int32(len(x)), gd, np.int32(m), hd, result)
        f((blocks,), (128,), args)
        samples = []
        for _ in range(reps):
            start, stop = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            f((blocks,), (128,), args)
            stop.record()
            stop.synchronize()
            samples.append(float(cp.cuda.get_elapsed_time(start, stop)))
        times[name] = samples
        out[name] = result.get()
    print(
        json.dumps(
            {
                "trajectories": m,
                "block_cap": cap,
                "samples_ms": times,
                "different_frames": int(np.count_nonzero(out["tp32"] != out["serial"])),
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectories", type=int, default=8192)
    p.add_argument("--cap", type=int, default=272)
    p.add_argument("--reps", type=int, default=3)
    v = p.parse_args()
    if not 1 <= v.trajectories <= 65536 or min(v.cap, v.reps) < 1:
        p.error("Invalid sweep point")
    main(v.trajectories, v.cap, v.reps)
