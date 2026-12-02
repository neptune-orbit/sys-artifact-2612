"""Fresh runs of the native CPU and external EWMA implementations in Table 4."""

import argparse
import ctypes as ct
import json
import os
import time
from pathlib import Path
import numpy as np
from plan import inputs, grid


def pytorch(x, h, g):
    """Build a compiled PyTorch (`torch.compile`) 64-step chunked GPU EWMA runner."""
    import torch

    device = torch.device("cuda")
    B, T = x.shape
    x_t = torch.as_tensor(x, dtype=torch.float64, device=device)
    h_t = torch.as_tensor(h, dtype=torch.float64, device=device)
    g_t = torch.as_tensor(g, dtype=torch.float64, device=device)

    def _chunk_step(y, first, x_blk, g_v, a_v, h_v, t_base, T_val: int):
        for dt in range(64):
            xt = x_blk[:, dt : dt + 1]
            y = a_v * y + g_v * xt
            hit = y.unsqueeze(-1) > h_v
            first = torch.where(hit & (first == T_val), t_base + dt, first)
        return y, first

    def _run_torch(g_t, step_fn):
        N_ = g_t.shape[0]
        a_v = (1.0 - g_t).view(1, N_)
        g_v = g_t.view(1, N_)
        h_v = h_t.view(B, 1, 4)
        y = torch.zeros((B, N_), dtype=torch.float64, device=device)
        first = torch.full((B, N_, 4), T, dtype=torch.int32, device=device)
        for t0 in range(0, T, 64):
            tb = torch.tensor(t0, dtype=torch.int32, device=device)
            y, first = step_fn(y, first, x_t[:, t0 : t0 + 64], g_v, a_v, h_v, tb, T)
        torch.cuda.synchronize()
        return first

    compiled = torch.compile(_chunk_step)
    return lambda: _run_torch(g_t, compiled)


def jax_scan(x, h, g):
    """Build a JIT-compiled `jax.lax.scan` GPU EWMA runner in binary64."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    @jax.jit
    def _ewma_scan(x, g, h):
        a = 1.0 - g
        B_, T_ = x.shape
        N_ = g.shape[0]
        g_v, a_v, h_v = g[None, :], a[None, :], h[:, None, :]

        def step(carry, inputs):
            y, first = carry
            xt, t_idx = inputs
            y_new = a_v * y + g_v * xt[:, None]
            hit = y_new[:, :, None] > h_v
            return (y_new, jnp.where(hit & (first == T_), t_idx, first)), None

        init = (jnp.zeros((B_, N_), dtype=jnp.float64), jnp.full((B_, N_, 4), T_, dtype=jnp.int32))
        (_, first_out), _ = jax.lax.scan(step, init, (x.T, jnp.arange(T_, dtype=jnp.int32)))
        return first_out

    xj, hj, gj = map(jnp.asarray, (x, h, g))
    return lambda: _ewma_scan(xj, gj, hj).block_until_ready()


def numba(x, h, g):
    """Build a parallel CPU Numba `njit` per-gain early-stopping EWMA runner."""
    import numba as nb

    @nb.njit(parallel=True, fastmath=False)
    def _numba_ewma(x, g, h):
        B_, T_ = x.shape
        N_ = g.shape[0]
        out_a = np.full((B_, N_, 4), T_, dtype=np.int32)
        for idx in nb.prange(B_ * N_):
            b = idx // N_
            j = idx % N_
            gv = g[j]
            av = 1.0 - gv
            h0, h1, h2, h3 = h[b, 0], h[b, 1], h[b, 2], h[b, 3]
            y = 0.0
            live = 15
            for t in range(T_):
                y = av * y + gv * x[b, t]
                if (live & 1) and y > h0:
                    out_a[b, j, 0] = t
                    live ^= 1
                if (live & 2) and y > h1:
                    out_a[b, j, 1] = t
                    live ^= 2
                if (live & 4) and y > h2:
                    out_a[b, j, 2] = t
                    live ^= 4
                if (live & 8) and y > h3:
                    out_a[b, j, 3] = t
                    live ^= 8
                if live == 0:
                    break
        return out_a

    return lambda: _numba_ewma(x, g, h)


def native(x, h, g, plan, path):
    """Bind the CMake-built `paper_ewma` shared library (`CPU-A` or `CPU-C`)."""
    b, t = x.shape
    cap = 16384
    s = np.empty((b, cap, 3), dtype=np.int32)
    o = np.empty((b, 5), dtype=np.int32)
    lib = ct.CDLL(str(Path(path).resolve()))
    f = getattr(lib, "cpu_A_noshare_serial_runs" if plan == "CPU-A" else "cpu_C_share_serial_runs")
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    out = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    f.argtypes = (
        [ct.c_int, arr, ct.c_int, arr, ct.c_int, arr]
        + ([] if plan == "CPU-A" else [ct.c_int, ct.c_int])
        + [out, ct.c_int, out]
    )
    stride = next(
        (
            w
            for n, w in zip((64, 256, 1024, 4096, 16384, 65536), (16, 64, 256, 512, 1024, 1024))
            if len(g) <= n
        ),
        1024,
    )
    # `leaf_width = 4` (with 4 interior cut points -> 5 child sub-intervals per split).
    extra = [] if plan == "CPU-A" else [stride, 4]

    def run():
        if f(b, x, t, g, len(g), h, *extra, s, cap, o) != 0:
            raise RuntimeError("Native evaluation failed")
        return s, o

    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=("CPU-A", "CPU-C", "torch.compile", "jax.scan", "numba"))
    p.add_argument("--gains", type=int, choices=(64, 256, 1024, 4096, 16384, 65536), default=64)
    p.add_argument("--subnets", type=int, default=466)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--library", type=Path, help="CMake-built paper_ewma library for CPU-A/CPU-C")
    v = p.parse_args()
    x = inputs("hourly", 1)[: v.subnets]
    g = grid(v.gains)
    h = np.ascontiguousarray(np.quantile(x, [0.50, 0.90, 0.99, 0.999], axis=1).T)
    if v.engine.startswith("CPU-"):
        if v.library is None:
            p.error("--library is required for native CPU runs")
        run = native(x, h, g, v.engine, v.library)
    else:
        run = {"torch.compile": pytorch, "jax.scan": jax_scan, "numba": numba}[v.engine](x, h, g)
    run()
    samples = []
    for _ in range(v.reps):
        t = time.perf_counter()
        answer = run()
        samples.append((time.perf_counter() - t) * 1000)
    print(json.dumps({"engine": v.engine, "B": len(x), "G": len(g), "samples_ms": samples}))
