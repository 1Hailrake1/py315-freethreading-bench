"""One measured run in a fresh interpreter process.

Usage: python -m bench.worker '{"workload": ..., "model": ..., "workers": N, "size": S}'
Prints one JSON object with metrics to stdout.
"""

import json
import multiprocessing as mp
import queue
import resource
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from bench import config
from bench import workloads as W


def jit_state():
    j = getattr(sys, "_jit", None)
    if j is None:
        return None, None
    return j.is_available(), j.is_enabled()


def make_pool(model, n, initializer=None, initargs=()):
    if model == "threads":
        return ThreadPoolExecutor(n)
    if model == "processes":
        ctx = mp.get_context(config.START_METHOD)
        return ProcessPoolExecutor(n, mp_context=ctx, initializer=initializer, initargs=initargs)
    if model == "interpreters":
        from concurrent.futures import InterpreterPoolExecutor
        return InterpreterPoolExecutor(n)
    raise ValueError(model)


def start_pool(pool, n):
    """Forces all n workers to exist before measuring."""
    futs = [pool.submit(W.pool_probe, 0.05) for _ in range(n)]
    return [f.result() for f in futs]


def run_chunks(pool, workload, size, n):
    if workload == "w4_server":
        payloads = [W.w4_payload(r) for r in range(size)]
        t0, c0 = time.perf_counter(), time.process_time()
        res = list(pool.map(W.run_task, ["w4_server"] * size, payloads))
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        values = [r[0][0] for r in res]
        latencies = sorted(r[0][1] for r in res)
        tasks = [(r[1], r[2], r[3], r[4]) for r in res]
        return wall, cpu, W.combine(workload, values), tasks, latencies
    args = W.CHUNK_TASKS[workload](size, n)
    t0, c0 = time.perf_counter(), time.process_time()
    res = list(pool.map(W.run_task, [workload] * len(args), args))
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    tasks = [(r[1], r[2], r[3], r[4]) for r in res]
    return wall, cpu, W.combine(workload, [r[0] for r in res]), tasks, None


def run_counter(model, size, n):
    """Returns (wall, checksum, tasks, None) for a fresh state."""
    parts = W.split(size, n)
    if model == "threads":
        state = {"value": 0, "lock": threading.Lock()}
        with make_pool(model, n) as pool:
            start_pool(pool, n)
            t0, c0 = time.perf_counter(), time.process_time()
            futs = [pool.submit(W.timed, W.w2_counter_thread, state, p) for p in parts]
            tasks = [f.result() for f in futs]
            wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        return wall, cpu, state["value"], tasks, None
    if model == "processes":
        ctx = mp.get_context(config.START_METHOD)
        v = ctx.Value("q", 0, lock=True)
        with make_pool(model, n, W.init_shared, (v,)) as pool:
            start_pool(pool, n)
            t0, c0 = time.perf_counter(), time.process_time()
            futs = [pool.submit(W.timed_process_counter, p) for p in parts]
            tasks = [f.result() for f in futs]
            wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        return wall, cpu, v.value, tasks, None
    raise ValueError(model)


def run_dict(model, size, n):
    if model != "threads":
        raise ValueError(model)
    d = {}
    with make_pool(model, n) as pool:
        start_pool(pool, n)
        t0, c0 = time.perf_counter(), time.process_time()
        futs = [pool.submit(W.timed, W.w2_dict_thread, d, w, n, size) for w in range(n)]
        tasks = [f.result() for f in futs]
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    checksum = sum(d.values()) if len(d) == size else -1
    return wall, cpu, checksum, tasks, None


def run_queue(model, size, n):
    """Main thread produces, n consumers in the pool."""
    if model == "threads":
        q = queue.Queue(maxsize=1024)
        pool = make_pool(model, n)
        submit = lambda: pool.submit(W.timed, W.w2_consume, q)
    elif model == "processes":
        q = mp.get_context(config.START_METHOD).Queue(maxsize=1024)
        pool = make_pool(model, n, W.init_shared, (q,))
        submit = lambda: pool.submit(W.timed_process_consume)
    elif model == "interpreters":
        from concurrent import interpreters
        q = interpreters.create_queue(maxsize=1024)
        pool = make_pool(model, n)
        submit = lambda: pool.submit(W.timed_interp_consume, q)
    else:
        raise ValueError(model)
    with pool:
        start_pool(pool, n)
        t0, c0 = time.perf_counter(), time.process_time()
        futs = [submit() for _ in range(n)]
        for i in range(size):
            q.put(i)
        for _ in range(n):
            q.put(None)
        res = [f.result() for f in futs]
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    total = sum(r[0][0] for r in res)
    count = sum(r[0][1] for r in res)
    tasks = [(r[1], r[2], r[3], r[4]) for r in res]
    return wall, cpu, total if count == size else -1, tasks, None


def measure(workload, model, n, size):
    if workload == "w2_counter":
        wall, cpu, checksum, tasks, lat = run_counter(model, size, n)
        if model == "threads":
            tasks = [t[1:] for t in tasks]
        return wall, cpu, checksum, tasks, lat, None
    if workload == "w2_dict":
        wall, cpu, checksum, tasks, lat = run_dict(model, size, n)
        return wall, cpu, checksum, [t[1:] for t in tasks], lat, None
    if workload == "w2_queue":
        wall, cpu, checksum, tasks, lat = run_queue(model, size, n)
        return wall, cpu, checksum, tasks, lat, None
    with make_pool(model, n) as pool:
        t0 = time.perf_counter()
        probes = start_pool(pool, n)
        pool_start = time.perf_counter() - t0
        warm = max(1, int(size * config.WARMUP_FRACTION))
        run_chunks(pool, workload, warm, n)
        wall, cpu, checksum, tasks, lat = run_chunks(pool, workload, size, n)
    return wall, cpu, checksum, tasks, lat, {"pool_start_s": pool_start,
                                        "distinct_workers": len({p[0] for p in probes})}


def warmup_w2(workload, model, n, size):
    warm = max(n, int(size * config.WARMUP_FRACTION))
    if workload == "w2_counter":
        run_counter(model, warm, n)
    elif workload == "w2_dict":
        run_dict(model, warm, n)
    else:
        run_queue(model, warm, n)


def percentile(sorted_vals, p):
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def main():
    spec = json.loads(sys.argv[1])
    workload, model, n, size = spec["workload"], spec["model"], spec["workers"], spec["size"]
    t_start = time.perf_counter()
    gil_at_start = W.gil_enabled()
    if workload == "w3_numpy":
        import numpy
    gil_after_imports = W.gil_enabled()

    if workload.startswith("w2_"):
        warmup_w2(workload, model, n, size)

    wall, cpu_main, checksum, tasks, lat, extra = measure(workload, model, n, size)

    if model == "processes":
        cpu_total = cpu_main + sum(t[0] for t in tasks)
        per_pid = {}
        for _, pid, rss, _ in tasks:
            per_pid[pid] = max(per_pid.get(pid, 0), rss)
        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + sum(per_pid.values())
    else:
        cpu_total = cpu_main
        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        per_pid = {}

    jit_avail, jit_enabled = jit_state()
    out = {
        "status": "ok",
        "sys_version": sys.version,
        "implementation_cache_tag": sys.implementation.cache_tag,
        "py_gil_disabled_build": bool(__import__("sysconfig").get_config_var("Py_GIL_DISABLED")),
        "gil_enabled_start": gil_at_start,
        "gil_enabled_after_imports": gil_after_imports,
        "gil_enabled_end": W.gil_enabled(),
        "gil_enabled_any_worker": any(t[3] for t in tasks),
        "jit_available": jit_avail,
        "jit_enabled": jit_enabled,
        "start_method": config.START_METHOD if model == "processes" else None,
        "wall_s": wall,
        "cpu_s": cpu_total,
        "cpu_main_s": cpu_main,
        "peak_rss_kb": rss_kb,
        "worker_processes": len(per_pid) if per_pid else None,
        "checksum": checksum,
        "n_tasks": len(tasks),
        "process_total_s": time.perf_counter() - t_start,
    }
    if extra:
        out.update(extra)
    if workload == "w3_numpy":
        out["numpy_version"] = numpy.__version__
    if lat is not None:
        out["throughput_rps"] = size / wall
        out["lat_p50_ms"] = percentile(lat, 50) * 1e3
        out["lat_p95_ms"] = percentile(lat, 95) * 1e3
        out["lat_p99_ms"] = percentile(lat, 99) * 1e3
        out["lat_mean_ms"] = sum(lat) / len(lat) * 1e3
        out["lat_max_ms"] = lat[-1] * 1e3
    print(json.dumps(out))


if __name__ == "__main__":
    main()
