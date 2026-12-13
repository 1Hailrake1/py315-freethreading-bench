"""Experiment runner: calibration, randomized plan, isolated runs, JSONL output, resume.

python -m bench.runner --profile smoke|quick|full [--estimate-only] [--resume RUN_ID]
"""

import argparse
import hashlib
import json
import logging
import math
import os
import random
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

from bench import config, envsnap

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, "results")
BUDGET_H = 2.5

CAL_START = {"w1_cpu": 40, "w2_counter": 20000, "w2_dict": 20000, "w2_queue": 5000,
             "w3_numpy": 200, "w4_server": 100, "w5_alloc": 50000}

STARTUP_CMDS = {
    "startup_bare": ["-c", "pass"],
    "startup_imports": ["-c", "import json, hashlib, threading, concurrent.futures, multiprocessing"],
}

SERVER_TEMPLATE = {
    "provider": "", "plan": "", "region": "", "cpu": "", "vcpu": 16, "dedicated_vcpu": None,
    "ram_gb": 16, "disk": "", "os": "", "price_per_hour": "", "currency": "", "notes": "",
}

log = logging.getLogger("bench")


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def python_of(label):
    return os.path.join(REPO, config.INTERPRETERS[label]["venv"], "bin", "python")


def env_of(label):
    # Drop inherited PYTHON* variables (PYTHON_GIL, PYTHON_JIT, ...) so only the configuration applies.
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(config.COMMON_ENV)
    env.update(config.INTERPRETERS[label]["env"])
    env["PYTHONPATH"] = REPO
    return env


def read_stat(cpus):
    """Per-CPU (steal, total) jiffies summed over the given CPUs."""
    steal = total = 0
    want = {"cpu%d" % c for c in cpus}
    with open("/proc/stat") as f:
        for line in f:
            parts = line.split()
            if parts and parts[0] in want:
                vals = [int(x) for x in parts[1:9]]
                steal += vals[7]
                total += sum(vals)
    return steal, total


def steal_delta(before, after):
    ds, dt = after[0] - before[0], after[1] - before[1]
    return {"steal_jiffies": ds, "total_jiffies": dt, "steal_pct": 100.0 * ds / dt if dt else None}


def run_worker(label, spec, cpus, timeout):
    cmd = ["taskset", "-c", ",".join(map(str, cpus)), python_of(label), "-m", "bench.worker", json.dumps(spec)]
    st0 = read_stat(cpus)
    t0 = time.perf_counter()
    # Own process group, so a timeout also kills pool processes (forkserver, workers).
    p = subprocess.Popen(cmd, cwd=REPO, env=env_of(label), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
        elapsed = time.perf_counter() - t0
        rc = p.returncode
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        rc, out, err = None, "", "timeout after %.0f s" % timeout
    st1 = read_stat(cpus)
    res = {"returncode": rc, "elapsed_subprocess_s": elapsed, **steal_delta(st0, st1)}
    if rc == 0:
        try:
            res.update(json.loads(out.strip().splitlines()[-1]))
        except (ValueError, IndexError):
            res["status"] = "error"
            res["error"] = "unparsable output: " + out[-2000:]
    else:
        res["status"] = "timeout" if rc is None else "error"
        res["error"] = err[-4000:]
    return res


def calibrate(target, cpu):
    """Size so that 1 worker (threads) on 3.15 runs about `target` seconds. Measured, not assumed."""
    cal = {}
    for wl in config.WORKLOADS:
        wl_target = target * config.TARGET_FACTOR.get(wl, 1.0)
        size = CAL_START[wl]
        attempts = []
        for _ in range(4):
            spec = {"workload": wl, "model": "threads", "workers": 1, "size": size}
            r = run_worker("3.15", spec, [cpu], timeout=600)
            attempts.append({"size": size, "wall_s": r.get("wall_s"), "checksum": r.get("checksum"),
                             "status": r.get("status"), "error": r.get("error")})
            log.info("calibrate %s size=%d wall=%s", wl, size, r.get("wall_s"))
            if r.get("status") != "ok":
                raise SystemExit("calibration failed for %s: %s" % (wl, r.get("error")))
            ratio = wl_target / max(r["wall_s"], 1e-4)
            if 0.85 < ratio < 1.15 and size != CAL_START[wl]:
                break
            size = max(1, int(size * min(ratio, 50)))
        last = attempts[-1]
        cal[wl] = {"target_s": wl_target, "size": last["size"], "t1_s": last["wall_s"], "checksum": last["checksum"], "attempts": attempts}
    return cal


def worker_list(profile_list, ncpu):
    ws = [w for w in profile_list if w <= ncpu]
    if ncpu < max(profile_list) and ncpu not in ws:
        ws.append(ncpu)
    return ws


def build_cells(prof, ncpu):
    workers = worker_list(prof["workers"], ncpu)
    base_workers = worker_list(prof["base_workers"], ncpu)
    cells = []
    for (wl, model), groups in config.MATRIX.items():
        for group, labels in groups.items():
            ws = workers if group == "main" else base_workers
            for label in labels:
                for n in ws:
                    cells.append({"kind": "bench", "workload": wl, "model": model, "interp": label, "workers": n})
    for label in config.INTERPRETERS:
        for name in STARTUP_CMDS:
            cells.append({"kind": "startup", "workload": name, "model": None, "interp": label, "workers": 1})
    for c in cells:
        c["cell"] = "%s|%s|%s|%d" % (c["workload"], c["model"], c["interp"], c["workers"])
    return cells, workers, base_workers


SLOWDOWN = {"3.15": 1.0, "3.15-jit": 1.0, "3.15t": 1.25, "3.14": 1.0, "3.14t": 1.3}


def predict(cell, cal):
    """Rough a-priori duration of one run (seconds). Refined after the first round."""
    if cell["kind"] == "startup":
        return 0.05
    n, model, wl = cell["workers"], cell["model"], cell["workload"]
    t1 = cal[wl]["t1_s"] * SLOWDOWN[cell["interp"]]
    gil = not cell["interp"].endswith("t")
    if wl.startswith("w2_"):
        speed = 1.0
    elif model == "threads" and gil and wl == "w4_server":
        speed = min(n, 2.5)
    elif model == "threads" and gil and wl != "w3_numpy":
        speed = 1.0
    else:
        speed = n * 0.85 if n > 1 else 1.0
    pool = {"threads": 0.05, "processes": 0.2 + 0.03 * n, "interpreters": 0.1 + 0.03 * n}[model]
    warm = 1.0 + config.WARMUP_FRACTION
    if wl.startswith("w2_"):
        warm = 2.0 + config.WARMUP_FRACTION  # warmup has its own pool
    return 0.1 + pool + warm * t1 / speed


def load_observed(run_id):
    """Per-cell timings of an earlier run (normally smoke), used to estimate a larger run."""
    run_dir = os.path.join(RESULTS, run_id)
    with open(os.path.join(run_dir, "calibration.json")) as f:
        cal = json.load(f)["workloads"]
    obs = {}
    with open(os.path.join(run_dir, "records.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r["kind"] == "bench" and r.get("status") == "ok":
                cid = "%s|%s|%s|%d" % (r["workload"], r["model"], r["interp"], r["workers"])
                obs.setdefault(cid, []).append((r["wall_s"], r["elapsed_subprocess_s"]))
    return cal, obs


def predict_observed(cell, cal, observed):
    if observed is None or cell["kind"] != "bench" or cell["cell"] not in observed[1]:
        return predict(cell, cal)
    old_cal, obs = observed
    pairs = sorted(obs[cell["cell"]])
    wall, elapsed = pairs[len(pairs) // 2]
    work = wall * (1 + config.WARMUP_FRACTION)
    overhead = max(0.0, elapsed - work)
    scale = cal[cell["workload"]]["size"] / old_cal[cell["workload"]]["size"]
    return overhead + work * scale


def setup_logging(run_dir):
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fmt.converter = time.gmtime
    for h in (logging.FileHandler(os.path.join(run_dir, "run.log")), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")


def write_checksums(run_dir):
    lines = []
    for root, _, files in os.walk(run_dir):
        for name in sorted(files):
            p = os.path.join(root, name)
            rel = os.path.relpath(p, run_dir)
            if rel == "SHA256SUMS":
                continue
            with open(p, "rb") as f:
                lines.append("%s  %s" % (hashlib.sha256(f.read()).hexdigest(), rel))
    with open(os.path.join(run_dir, "SHA256SUMS"), "w") as f:
        f.write("\n".join(sorted(lines, key=lambda s: s.split("  ", 1)[1])) + "\n")


def check_interpreters():
    missing = [l for l in config.INTERPRETERS if not os.path.exists(python_of(l))]
    if missing:
        raise SystemExit("missing venvs for %s; run scripts/setup_envs.sh" % missing)


def run_startup(cell, cpu, samples):
    label = cell["interp"]
    times = []
    st0 = read_stat([cpu])
    for _ in range(samples):
        t0 = time.perf_counter()
        r = subprocess.run(["taskset", "-c", str(cpu), python_of(label), *STARTUP_CMDS[cell["workload"]]],
                           cwd=REPO, env=env_of(label), capture_output=True)
        dt = time.perf_counter() - t0
        if r.returncode != 0:
            return {"status": "error", "error": r.stderr.decode(errors="replace")[-2000:]}
        times.append(dt)
    return {"status": "ok", "samples_s": times, "wall_s": sorted(times)[len(times) // 2],
            **steal_delta(st0, read_stat([cpu]))}


def run_pyperformance(cfg, run_dir, cpu):
    out_dir = os.path.join(run_dir, "pyperformance")
    venv_dir = os.path.join(REPO, ".venvs", "pyperformance")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(venv_dir, exist_ok=True)
    exe = os.path.join(REPO, ".venvs", "analysis", "bin", "pyperformance")
    for label in config.INTERPRETERS:
        out = os.path.join(out_dir, label + ".json")
        if os.path.exists(out):
            continue
        cmd = [exe, "run", "--python", python_of(label), "-b", ",".join(cfg["benchmarks"]),
               "--affinity", str(cpu), "--inherit-environ", "PYTHON_JIT,OPENBLAS_NUM_THREADS,OMP_NUM_THREADS",
               "-o", out]
        if cfg["fast"]:
            cmd.insert(2, "--fast")
        env = env_of(label)
        env.pop("PYTHONPATH")
        t0 = time.time()
        log.info("pyperformance %s: %s", label, " ".join(cmd))
        # Append, so a failed attempt stays in the log after a retry via --resume.
        with open(os.path.join(out_dir, label + ".log"), "a") as f:
            f.write("=== %s %s\n" % (now_utc(), " ".join(cmd)))
            f.flush()
            rc = subprocess.run(cmd, cwd=venv_dir, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        log.info("pyperformance %s rc=%s in %.1f min", label, rc, (time.time() - t0) / 60)
        if rc != 0:
            log.warning("pyperformance failed for %s, see pyperformance/%s.log", label, label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(config.PROFILES))
    ap.add_argument("--resume", metavar="RUN_ID")
    ap.add_argument("--estimate-only", action="store_true", help="calibrate, print plan and estimate, then stop")
    ap.add_argument("--repeats", type=int, help="override profile repeats")
    ap.add_argument("--base-workers", help="override reduced worker list, e.g. 1,4,16")
    ap.add_argument("--estimate-from", metavar="RUN_ID", help="estimate durations from an earlier (smoke) run")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--force", action="store_true", help="run even if the estimate exceeds the budget")
    args = ap.parse_args()
    check_interpreters()

    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))

    if args.resume:
        run_id = args.resume
        run_dir = os.path.join(RESULTS, run_id)
        setup_logging(run_dir)
        with open(os.path.join(run_dir, "plan.json")) as f:
            plan = json.load(f)
        with open(os.path.join(run_dir, "calibration.json")) as f:
            cal = json.load(f)["workloads"]
        log.info("resume %s at commit %s (plan commit %s)", run_id, commit, plan["git_commit"])
        if commit != plan["git_commit"]:
            log.warning("git commit differs from the commit the run started with")
        write_json(os.path.join(run_dir, "environment_resume_%s.json" % datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")),
                   envsnap.collect(REPO))
    else:
        if not args.profile:
            ap.error("--profile or --resume is required")
        if args.profile == "full" and dirty and not args.allow_dirty:
            raise SystemExit("working tree has uncommitted changes; commit them first (or --allow-dirty)")
        prof = dict(config.PROFILES[args.profile])
        if args.repeats:
            prof["repeats"] = args.repeats
        if args.base_workers:
            prof["base_workers"] = [int(x) for x in args.base_workers.split(",")]
        allowed = sorted(os.sched_getaffinity(0))
        order = envsnap.cpu_order(allowed)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + args.profile
        if args.estimate_only:
            run_id += "_estimate"
        run_dir = os.path.join(RESULTS, run_id)
        os.makedirs(run_dir)
        setup_logging(run_dir)
        log.info("run %s commit %s dirty=%s cpus=%s order=%s", run_id, commit, dirty, len(allowed), order)
        write_json(os.path.join(run_dir, "environment.json"), envsnap.collect(REPO))
        if not os.path.exists(os.path.join(run_dir, "server.json")):
            write_json(os.path.join(run_dir, "server.json"), SERVER_TEMPLATE)
        cal = calibrate(prof["target_s"], order[0])
        write_json(os.path.join(run_dir, "calibration.json"),
                   {"target_s": prof["target_s"], "interp": "3.15", "model": "threads", "workers": 1,
                    "cpu": order[0], "workloads": cal})
        cells, workers, base_workers = build_cells(prof, len(allowed))
        rounds = []
        for r in range(prof["repeats"]):
            ids = [c["cell"] for c in cells]
            random.Random(config.SEED + r).shuffle(ids)
            rounds.append(ids)
        plan = {"run_id": run_id, "profile": args.profile, "created_utc": now_utc(), "git_commit": commit,
                "git_dirty": dirty, "seed": config.SEED, "repeats": prof["repeats"], "workers": workers,
                "base_workers": base_workers, "cpu_order": order, "startup_samples": max(2, math.ceil(prof["startup_repeats"] / prof["repeats"])),
                "warmup_fraction": config.WARMUP_FRACTION, "start_method": config.START_METHOD,
                "interpreters": config.INTERPRETERS, "common_env": config.COMMON_ENV,
                "pyperformance": prof["pyperformance"], "estimate_from": args.estimate_from,
                "cells": cells, "rounds": rounds}
        write_json(os.path.join(run_dir, "plan.json"), plan)

    cells = {c["cell"]: c for c in plan["cells"]}
    estimate_from = args.estimate_from or plan.get("estimate_from")
    observed = load_observed(estimate_from) if estimate_from else None
    per_round = sum(predict_observed(c, cal, observed) for c in plan["cells"])
    total = per_round * plan["repeats"]
    if observed:
        missing = [c["cell"] for c in plan["cells"] if c["kind"] == "bench" and c["cell"] not in observed[1]]
        log.info("estimate based on run %s (%d cells not observed, a priori for those)", estimate_from, len(missing))
        slow = sorted(((predict_observed(c, cal, observed), c["cell"]) for c in plan["cells"]), reverse=True)[:8]
        for t, cid in slow:
            log.info("  slowest cell %-40s %.1f s per run", cid, t)
    log.info("plan: %d cells x %d repeats = %d runs; workers=%s base=%s",
             len(cells), plan["repeats"], len(cells) * plan["repeats"], plan["workers"], plan["base_workers"])
    if plan.get("pyperformance"):
        total += plan["pyperformance"]["est_min"] * 60
        log.info("pyperformance after the matrix: %s, about %d min", plan["pyperformance"]["benchmarks"],
                 plan["pyperformance"]["est_min"])
    log.info("estimate: %.1f min per round, %.2f h total", per_round / 60, total / 3600)
    if args.estimate_only:
        write_checksums(run_dir)
        return
    if plan["profile"] == "full" and total / 3600 > BUDGET_H and not args.force and not args.resume:
        raise SystemExit("estimate %.2f h exceeds budget %.1f h; reduce (--base-workers, --repeats) or --force"
                         % (total / 3600, BUDGET_H))

    rec_path = os.path.join(run_dir, "records.jsonl")
    done = set()
    if os.path.exists(rec_path):
        with open(rec_path) as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["key"])
    log.info("%d runs already recorded", len(done))

    t_start = time.time()
    order = plan["cpu_order"]
    for r, ids in enumerate(plan["rounds"]):
        todo = [cid for cid in ids if "%s|%d" % (cid, r) not in done]
        if not todo:
            continue
        st0 = read_stat(order)
        round_t0 = time.time()
        log.info("round %d/%d: %d runs", r + 1, len(plan["rounds"]), len(todo))
        for i, cid in enumerate(todo):
            cell = cells[cid]
            key = "%s|%d" % (cid, r)
            rec = {"run_id": plan["run_id"], "key": key, "repeat": r, "position": i,
                   "timestamp_utc": now_utc(), "git_commit": commit, "git_dirty": dirty,
                   **{k: cell[k] for k in ("kind", "workload", "model", "interp", "workers")},
                   "interp_env": config.INTERPRETERS[cell["interp"]]["env"]}
            if cell["kind"] == "startup":
                rec["cpus"] = [order[0]]
                rec.update(run_startup(cell, order[0], plan["startup_samples"]))
            else:
                cal_wl = cal[cell["workload"]]
                spec = {"workload": cell["workload"], "model": cell["model"], "workers": cell["workers"],
                        "size": cal_wl["size"]}
                cpus = order[:cell["workers"]]
                rec["size"] = cal_wl["size"]
                rec["cpus"] = cpus
                rec.update(run_worker(cell["interp"], spec, cpus, timeout=max(120, 20 * predict_observed(cell, cal, observed))))
                rec["checksum_ref"] = cal_wl["checksum"]
                rec["checksum_ok"] = rec.get("checksum") == cal_wl["checksum"] if rec.get("status") == "ok" else None
                if rec.get("status") == "ok" and not rec["checksum_ok"]:
                    log.warning("checksum mismatch %s: %s != %s", key, rec.get("checksum"), cal_wl["checksum"])
            append_jsonl(rec_path, rec)
            if rec.get("status") != "ok":
                log.warning("%s status=%s %s", key, rec.get("status"), (rec.get("error") or "")[-300:])
            else:
                log.info("%s wall=%.3f steal=%.2f%%", key, rec["wall_s"], rec.get("steal_pct") or 0.0)
        elapsed = time.time() - round_t0
        append_jsonl(os.path.join(run_dir, "series.jsonl"),
                     {"round": r, "end_utc": now_utc(), "duration_s": elapsed, "runs": len(todo),
                      "cpus": order, **steal_delta(st0, read_stat(order))})
        left = len(plan["rounds"]) - r - 1
        log.info("round %d done in %.1f min; projected remaining %.2f h", r + 1, elapsed / 60, left * elapsed / 3600)
    if plan.get("pyperformance"):
        run_pyperformance(plan["pyperformance"], run_dir, order[0])
    log.info("finished in %.2f h", (time.time() - t_start) / 3600)
    write_checksums(run_dir)


if __name__ == "__main__":
    main()
