"""Use a local VictoriaMetrics instance for the 64-gain historical query in §5.4."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import time
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
import numpy as np
from plan import inputs, grid

EPOCH, STEP = 1704067200, 3600
NAMES = ("q50", "q90", "q99", "q999")


def ingest(url, x, h):
    """Import the 466 hourly byte series (with t=-1 zero sentinel) and thresholds into VictoriaMetrics."""
    ts = [(EPOCH + t * STEP) * 1000 for t in range(-1, x.shape[1])]

    def post(records):
        payload = "\n".join(json.dumps(r) for r in records) + "\n"
        with urlopen(
            Request(url + "/api/v1/import", data=payload.encode(), method="POST"), timeout=120
        ) as r:
            r.read()

    for start in range(0, len(x), 24):
        post(
            [
                {
                    "metric": {"__name__": "cesnet_bytes", "subnet": str(b)},
                    "values": [0.0, *x[b].tolist()],
                    "timestamps": ts,
                }
                for b in range(start, min(len(x), start + 24))
            ]
        )
    for start in range(0, len(x), 24):
        post(
            [
                {
                    "metric": {"__name__": "cesnet_thresh", "subnet": str(b), "q": key},
                    "values": [float(h[b, k])],
                    "timestamps": [(EPOCH - STEP) * 1000],
                }
                for b in range(start, min(len(x), start + 24))
                for k, key in enumerate(NAMES)
            ]
        )


def query(url, x):
    """Execute the 64-gain `smooth_exponential` range query with 4 worker threads."""
    t = x.shape[1]
    g = grid(64)
    out = np.full((len(x), 64, 4), t, np.int32)

    def one(i):
        expr = f"smooth_exponential(cesnet_bytes, {g[i]:.17g}) > on(subnet) group_left(q) last_over_time(cesnet_thresh[5000d])"
        args = {"query": expr, "start": EPOCH - STEP, "end": EPOCH + (t - 1) * STEP, "step": "3600s"}
        with urlopen(url + "/api/v1/query_range?" + urlencode(args), timeout=120) as r:
            answer = json.load(r)
        for s in answer["data"]["result"]:
            b = int(s["metric"]["subnet"])
            k = NAMES.index(s["metric"]["q"])
            for ts, _ in s["values"]:
                elapsed = int(ts) - EPOCH
                if 0 <= elapsed < t * STEP:
                    out[b, i, k] = round(elapsed / STEP)
                    break

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, range(len(g))))
    return {"total_ms": 1000 * (time.perf_counter() - start), "firing_groups": int(np.sum(out < t))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("ingest", "query"))
    p.add_argument("--url", default="http://127.0.0.1:8428")
    v = p.parse_args()
    url = v.url.rstrip("/")
    if urlsplit(url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        p.error("Supply a local instance")
    x = inputs("hourly", 1)
    h = np.quantile(x, [0.5, 0.9, 0.99, 0.999], axis=1).T
    if v.action == "ingest":
        ingest(url, x, h)
    else:
        print(json.dumps(query(url, x)))
