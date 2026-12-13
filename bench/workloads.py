"""Workload kernels. Every function here is importable at module level so that
process and subinterpreter pools can unpickle it by reference."""

import hashlib
import json
import os
import resource
import sys
import time

CHUNKS = 96  # divisible by 1, 2, 4, 8, 12, 16 and 24, 32, 48

W1_WIDTH = 400
W1_MAX_ITER = 200

W2_LOCAL_ITERS = 10
W2_ITEM_ITERS = 40

W3_DIM = 160

W4_IO_S = 0.001
W4_LOOP = 40000
W4_ITEMS = 200

W5_BATCH = 5000


def gil_enabled():
    f = getattr(sys, "_is_gil_enabled", None)
    return True if f is None else f()


def run_task(name, arg):
    """Runs one chunk and reports per-task accounting for the parent."""
    t0 = time.thread_time()
    value = KERNELS[name](arg)
    cpu = time.thread_time() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value, cpu, os.getpid(), rss, gil_enabled()


def pool_probe(delay):
    time.sleep(delay)
    return os.getpid(), gil_enabled()


# --- W1: Mandelbrot, rows k, k+C, k+2C, ... (interleaved for load balance) ---

def w1_rows(arg):
    k, step, height = arg
    width, max_iter = W1_WIDTH, W1_MAX_ITER
    total = 0
    for y in range(k, height, step):
        ci = 2.0 * y / height - 1.0
        for x in range(width):
            cr = 3.0 * x / width - 2.0
            zr = zi = 0.0
            i = 0
            while i < max_iter and zr * zr + zi * zi <= 4.0:
                zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
                i += 1
            total += i
    return total


def w1_tasks(size, nworkers):
    return [(k, CHUNKS, size) for k in range(CHUNKS)]


# --- W3: numpy, operations that release the GIL ---

def w3_chunk(arg):
    import numpy as np
    k, nops = arg
    rng = np.random.default_rng(k)
    a = rng.standard_normal((W3_DIM, W3_DIM))
    b = rng.standard_normal((W3_DIM, W3_DIM)) / W3_DIM
    for _ in range(nops):
        a = np.tanh(a @ b + 0.1 * a)
        a = np.sort(a, axis=1)
    return float(a.sum())


def w3_tasks(size, nworkers):
    return [(k, n) for k, n in enumerate(split(size, CHUNKS))]


# --- W4: request handler (parse, compute, hash, I/O wait) ---

def w4_payload(rid):
    items = [{"a": i, "b": rid % 13, "tag": "item-%d" % i} for i in range(W4_ITEMS)]
    return json.dumps({"id": rid, "user": "user-%d" % (rid % 100), "items": items, "n": W4_LOOP})


def w4_handle(payload):
    t0 = time.perf_counter()
    obj = json.loads(payload)
    acc = 0
    for it in obj["items"]:
        acc += it["a"] * it["b"]
    for x in range(obj["n"]):
        acc = (acc * 31 + x) % 1000003
    digest = hashlib.sha256(payload.encode()).hexdigest()
    time.sleep(W4_IO_S)
    value = (acc + int(digest[:8], 16) + obj["id"]) % (1 << 61)
    return value, time.perf_counter() - t0


# --- W5: many small objects (allocator and GC) ---

class Node:
    def __init__(self, key, payload):
        self.key = key
        self.payload = payload
        self.children = []


def w5_chunk(arg):
    k, count = arg
    total = 0
    batch = []
    for i in range(count):
        t = (i, k, str(i))
        d = {"key": i, "tuple": t, "list": [i, i + 1]}
        n = Node(i, d)
        if batch:
            n.children.append(batch[-1])
        batch.append(n)
        if len(batch) == W5_BATCH:
            for m in batch:
                total += m.payload["tuple"][0] + len(m.children)
            batch = []
    for m in batch:
        total += m.payload["tuple"][0] + len(m.children)
    return total


def w5_tasks(size, nworkers):
    return [(k, n) for k, n in enumerate(split(size, CHUNKS))]


# --- W2: shared state ---

def local_work(i, iters):
    x = i
    for j in range(iters):
        x = (x * 31 + j) % 1000003
    return x


def w2_counter_thread(state, n):
    lock = state["lock"]
    for i in range(n):
        local_work(i, W2_LOCAL_ITERS)
        with lock:
            state["value"] += 1
    return n


_shared = None


def init_shared(obj):
    global _shared
    _shared = obj


def w2_counter_process(n):
    v = _shared
    for i in range(n):
        local_work(i, W2_LOCAL_ITERS)
        with v.get_lock():
            v.value += 1
    return n


def w2_dict_thread(d, w, nworkers, ops):
    for i in range(w, ops, nworkers):
        local_work(i, W2_LOCAL_ITERS)
        d[i] = 2 * i
        d.get(i - 1)
    return 0


def queue_item(i):
    return local_work(i, W2_ITEM_ITERS)


def w2_consume(q):
    total = 0
    count = 0
    while True:
        item = q.get()
        if item is None:
            return total, count
        total += queue_item(item)
        count += 1


def w2_consume_shared():
    return w2_consume(_shared)


def timed(fn, *args):
    t0 = time.thread_time()
    value = fn(*args)
    cpu = time.thread_time() - t0
    return value, cpu, os.getpid(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, gil_enabled()


def timed_process_counter(n):
    return timed(w2_counter_process, n)[1:]


def timed_process_consume():
    return timed(w2_consume_shared)


def timed_interp_consume(q):
    return timed(w2_consume, q)


def split(total, parts):
    base, rem = divmod(total, parts)
    return [base + (1 if i < rem else 0) for i in range(parts)]


KERNELS = {
    "w1_cpu": w1_rows,
    "w3_numpy": w3_chunk,
    "w4_server": w4_handle,
    "w5_alloc": w5_chunk,
}

CHUNK_TASKS = {
    "w1_cpu": w1_tasks,
    "w3_numpy": w3_tasks,
    "w5_alloc": w5_tasks,
}


def reference(workload, size):
    """Serial reference checksum (used by tests; not by the runner)."""
    if workload in CHUNK_TASKS:
        vals = [KERNELS[workload](a) for a in CHUNK_TASKS[workload](size, 1)]
        return combine(workload, vals)
    if workload == "w4_server":
        return combine(workload, [w4_handle(w4_payload(r))[0] for r in range(size)])
    if workload == "w2_counter":
        return size
    if workload == "w2_dict":
        return size * (size - 1)
    if workload == "w2_queue":
        return sum(queue_item(i) for i in range(size))
    raise ValueError(workload)


def combine(workload, values):
    if workload == "w3_numpy":
        return round(sum(values), 6)
    if workload == "w4_server":
        return sum(values) % (1 << 61)
    return sum(values)
