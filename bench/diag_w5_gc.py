"""W5 diagnostic: share of cyclic GC in W5 single-thread time (GC on vs off, number of collections).

python -m bench.diag_w5_gc  -> one JSON line
"""

import gc
import json
import sys
import time

from bench import workloads as W

SIZE = 2_000_000
REPEATS = 7


def run(args):
    t = time.perf_counter()
    for a in args:
        W.w5_chunk(a)
    return time.perf_counter() - t


def main():
    args = W.w5_tasks(SIZE, 1)
    run(args)
    out = {"sys_version": sys.version, "gil_enabled": W.gil_enabled(), "threshold": gc.get_threshold(),
           "size": SIZE, "repeats": REPEATS}
    for mode in ("gc_on", "gc_off"):
        (gc.enable if mode == "gc_on" else gc.disable)()
        before = [s["collections"] for s in gc.get_stats()]
        times = [run(args) for _ in range(REPEATS)]
        after = [s["collections"] for s in gc.get_stats()]
        out[mode] = {"times_s": times, "median_s": sorted(times)[REPEATS // 2],
                     "collections_per_run": [(a - b) / REPEATS for a, b in zip(after, before)]}
    gc.enable()
    print(json.dumps(out))


if __name__ == "__main__":
    main()
