"""Statistics and tables from raw results. Reads results/<run_id>/ only; never writes there.

python -m analysis.analyze results/<run_id>
Writes tables/<run_id>/*.csv, *.md, summary.json and figures/<run_id>/*.png, *.svg.
"""

import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_BOOT = 10000
SEED = 20271009

INTERP_ORDER = ["3.15", "3.15-jit", "3.15t", "3.14", "3.14t"]
MODEL_ORDER = ["threads", "processes", "interpreters"]
WORKLOAD_ORDER = ["w1_cpu", "w2_counter", "w2_dict", "w2_queue", "w3_numpy", "w4_server", "w5_alloc"]

# Single-thread comparisons for RQ2/RQ6: (candidate, baseline)
PAIRS = [("3.15t", "3.15"), ("3.15-jit", "3.15"), ("3.14t", "3.14"), ("3.15", "3.14"), ("3.15t", "3.14t")]


def verify_checksums(run_dir):
    bad = []
    with open(os.path.join(run_dir, "SHA256SUMS")) as f:
        for line in f:
            digest, rel = line.rstrip("\n").split("  ", 1)
            with open(os.path.join(run_dir, rel), "rb") as g:
                if hashlib.sha256(g.read()).hexdigest() != digest:
                    bad.append(rel)
    return bad


def load(run_dir):
    with open(os.path.join(run_dir, "records.jsonl")) as f:
        recs = [json.loads(line) for line in f if line.strip()]
    df = pd.DataFrame(recs)
    df["model"] = df["model"].fillna("-")
    return df


def valid(df):
    ok = (df["status"] == "ok") & (df["checksum_ok"].isna() | (df["checksum_ok"] == True))  # noqa: E712
    return df[ok].copy(), df[~ok].copy()


def boot_median_ci(x, rng):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return np.nan, np.nan
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    meds = np.median(x[idx], axis=1)
    return np.percentile(meds, 2.5), np.percentile(meds, 97.5)


def boot_ratio_ci(num, den, rng):
    """CI of median(num) / median(den), groups resampled independently."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) < 2 or len(den) < 2:
        return np.nan, np.nan
    a = np.median(num[rng.integers(0, len(num), (N_BOOT, len(num)))], axis=1)
    b = np.median(den[rng.integers(0, len(den), (N_BOOT, len(den)))], axis=1)
    r = a / b
    return np.percentile(r, 2.5), np.percentile(r, 97.5)


def cell_stats(bench, rng):
    rows = []
    keys = ["workload", "model", "interp", "workers"]
    for key, g in bench.groupby(keys, sort=False):
        w = g["wall_s"].to_numpy()
        lo, hi = boot_median_ci(w, rng)
        row = dict(zip(keys, key))
        row.update({
            "n": len(w), "wall_median_s": np.median(w), "wall_q1_s": np.percentile(w, 25),
            "wall_q3_s": np.percentile(w, 75), "wall_ci_lo_s": lo, "wall_ci_hi_s": hi,
            "cpu_median_s": g["cpu_s"].median(),
            "rss_median_mb": g["peak_rss_kb"].median() / 1024,
            "steal_median_pct": g["steal_pct"].median(),
        })
        row["wall_iqr_s"] = row["wall_q3_s"] - row["wall_q1_s"]
        row["wall_iqr_rel"] = row["wall_iqr_s"] / row["wall_median_s"]
        if "pool_start_s" in g and g["pool_start_s"].notna().any():
            row["pool_start_median_s"] = g["pool_start_s"].median()
        if "throughput_rps" in g and g["throughput_rps"].notna().any():
            for c in ("throughput_rps", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms"):
                row[c + "_median"] = g[c].median()
            row["throughput_ci_lo"], row["throughput_ci_hi"] = boot_median_ci(g["throughput_rps"], rng)
            row["lat_p99_ci_lo"], row["lat_p99_ci_hi"] = boot_median_ci(g["lat_p99_ms"], rng)
        rows.append(row)
    return pd.DataFrame(rows)


def amdahl_fit(ns, speedups):
    ns, speedups = np.asarray(ns, float), np.asarray(speedups, float)
    loss = lambda f: np.sum((speedups - 1.0 / (f + (1.0 - f) / ns)) ** 2)
    return optimize.minimize_scalar(loss, bounds=(0.0, 1.0), method="bounded").x


def scaling(bench, rng):
    """Speedup and efficiency relative to the same interpreter and model at 1 worker."""
    rows, fits = [], []
    for (wl, model, interp), g in bench.groupby(["workload", "model", "interp"], sort=False):
        by_n = {n: gg["wall_s"].to_numpy() for n, gg in g.groupby("workers")}
        if 1 not in by_n:
            continue
        t1 = by_n[1]
        for n, tn in sorted(by_n.items()):
            s = np.median(t1) / np.median(tn)
            lo, hi = boot_ratio_ci(t1, tn, rng)
            kf = (1 / s - 1 / n) / (1 - 1 / n) if n > 1 else np.nan
            rows.append({"workload": wl, "model": model, "interp": interp, "workers": n, "speedup": s,
                         "speedup_ci_lo": lo, "speedup_ci_hi": hi, "efficiency": s / n,
                         "efficiency_ci_lo": lo / n, "efficiency_ci_hi": hi / n, "karp_flatt": kf})
        ns = sorted(by_n)
        if len(ns) >= 3:
            f = amdahl_fit(ns, [np.median(t1) / np.median(by_n[n]) for n in ns])
            boots = []
            for _ in range(1000):
                res = {n: rng.choice(v, len(v)) for n, v in by_n.items()}
                boots.append(amdahl_fit(ns, [np.median(res[1]) / np.median(res[n]) for n in ns]))
            max_s = max(np.median(t1) / np.median(by_n[n]) for n in ns)
            # Amdahl describes speedup limited by a serial part; it says nothing about slowdowns.
            fits.append({"workload": wl, "model": model, "interp": interp, "points": len(ns),
                         "max_speedup": max_s, "model_applicable": bool(max_s >= 1.5), "serial_fraction": f, "ci_lo": np.percentile(boots, 2.5),
                         "ci_hi": np.percentile(boots, 97.5), "max_speedup_limit": 1 / f if f > 0 else np.inf})
    return pd.DataFrame(rows), pd.DataFrame(fits)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def single_thread(bench, rng):
    one = bench[(bench["workers"] == 1) & (bench["model"] == "threads")]
    rows = []
    for wl in WORKLOAD_ORDER:
        for cand, base in PAIRS:
            a = one[(one["workload"] == wl) & (one["interp"] == cand)]["wall_s"].to_numpy()
            b = one[(one["workload"] == wl) & (one["interp"] == base)]["wall_s"].to_numpy()
            if len(a) == 0 or len(b) == 0:
                continue
            lo, hi = boot_ratio_ci(a, b, rng)
            p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) > 1 and len(b) > 1 else np.nan
            rows.append({"workload": wl, "candidate": cand, "baseline": base, "n_candidate": len(a),
                         "n_baseline": len(b), "ratio": np.median(a) / np.median(b),
                         "ratio_ci_lo": lo, "ratio_ci_hi": hi, "mannwhitney_p": p})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df["mannwhitney_p"].fillna(1.0))
    return df


def startup(df, rng):
    rows = []
    for (wl, interp), g in df[df["kind"] == "startup"].groupby(["workload", "interp"]):
        samples = np.concatenate([np.asarray(s, float) for s in g["samples_s"]]) * 1000
        lo, hi = boot_median_ci(samples, rng)
        rows.append({"what": wl, "interp": interp, "n": len(samples), "median_ms": np.median(samples),
                     "q1_ms": np.percentile(samples, 25), "q3_ms": np.percentile(samples, 75),
                     "ci_lo_ms": lo, "ci_hi_ms": hi})
    return pd.DataFrame(rows)


def version_change(cells):
    """3.15 vs 3.14 at the worker counts both were run with (RQ6)."""
    rows = []
    for (new, old) in (("3.15", "3.14"), ("3.15t", "3.14t")):
        a = cells[cells["interp"] == new].set_index(["workload", "model", "workers"])
        b = cells[cells["interp"] == old].set_index(["workload", "model", "workers"])
        for key in a.index.intersection(b.index):
            rows.append({"workload": key[0], "model": key[1], "workers": key[2], "new": new, "old": old,
                         "time_ratio_new_over_old": a.loc[key, "wall_median_s"] / b.loc[key, "wall_median_s"]})
    return pd.DataFrame(rows)


def pyperformance(run_dir):
    import pyperf
    d = os.path.join(run_dir, "pyperformance")
    if not os.path.isdir(d):
        return pd.DataFrame()
    rows = []
    for label in INTERP_ORDER:
        path = os.path.join(d, label + ".json")
        if not os.path.exists(path):
            continue
        for b in pyperf.BenchmarkSuite.load(path).get_benchmarks():
            v = np.asarray(b.get_values(), float)
            rows.append({"benchmark": b.get_name(), "interp": label, "n_values": len(v),
                         "median_ms": np.median(v) * 1000, "q1_ms": np.percentile(v, 25) * 1000,
                         "q3_ms": np.percentile(v, 75) * 1000})
    df = pd.DataFrame(rows)
    if len(df):
        base = df[df["interp"] == "3.15"].set_index("benchmark")["median_ms"]
        df["ratio_vs_3.15"] = df.apply(lambda r: r["median_ms"] / base.get(r["benchmark"], np.nan), axis=1)
    return df


def noise(df, run_dir):
    out = {"steal_pct_per_run": df["steal_pct"].describe(percentiles=[.5, .9, .99]).to_dict()}
    path = os.path.join(run_dir, "series.jsonl")
    if os.path.exists(path):
        with open(path) as f:
            series = [json.loads(line) for line in f]
        out["series"] = [{"round": s["round"], "duration_min": s["duration_s"] / 60, "steal_pct": s["steal_pct"]}
                         for s in series]
    return out


def sort_frame(df):
    order = {"workload": WORKLOAD_ORDER, "model": MODEL_ORDER + ["-"], "interp": INTERP_ORDER}
    keys = [k for k in ("workload", "model", "interp", "workers") if k in df.columns]
    if not keys:
        return df
    tmp = df.copy()
    for k in keys:
        if k in order:
            tmp[k] = pd.Categorical(tmp[k], order[k], ordered=True)
    return df.loc[tmp.sort_values(keys).index]


def write_table(df, out_dir, name, floatfmt=".4g"):
    df = sort_frame(df)
    df.to_csv(os.path.join(out_dir, name + ".csv"), index=False)
    with open(os.path.join(out_dir, name + ".md"), "w") as f:
        f.write(df.to_markdown(index=False, floatfmt=floatfmt) + "\n")


def main():
    run_dir = os.path.abspath(sys.argv[1])
    run_id = os.path.basename(run_dir.rstrip("/"))
    bad = verify_checksums(run_dir)
    if bad:
        print("WARNING: files differ from SHA256SUMS:", bad)
    tables = os.path.join(REPO, "tables", run_id)
    figures = os.path.join(REPO, "figures", run_id)
    os.makedirs(tables, exist_ok=True)
    os.makedirs(figures, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = load(run_dir)
    good, excluded = valid(df)
    bench = good[good["kind"] == "bench"]
    cells = cell_stats(bench, rng)
    scal, fits = scaling(bench, rng)
    single = single_thread(bench, rng)
    start = startup(good, rng)
    change = version_change(cells)
    perf = pyperformance(run_dir)

    write_table(cells, tables, "cells")
    write_table(scal, tables, "scaling")
    write_table(fits, tables, "amdahl")
    write_table(single, tables, "single_thread")
    write_table(start, tables, "startup")
    write_table(change, tables, "version_change")
    if len(perf):
        write_table(perf, tables, "pyperformance")
    write_table(excluded[["key", "status", "checksum_ok", "error"]] if len(excluded)
                else pd.DataFrame(columns=["key", "status", "checksum_ok", "error"]), tables, "excluded")

    flags = (bench.groupby("interp")[["gil_enabled_end", "gil_enabled_after_imports", "jit_enabled",
                                     "gil_enabled_any_worker"]].agg(lambda s: sorted(set(map(str, s)))))
    summary = {
        "run_id": run_id, "records": len(df), "valid": len(good), "excluded": len(excluded),
        "checksum_mismatch_files": bad, "flags": flags.to_dict(orient="index"), "noise": noise(df, run_dir),
        "n_boot": N_BOOT, "seed": SEED,
    }
    with open(os.path.join(tables, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)

    from analysis import plots
    plots.make_all(cells, scal, single, start, perf, bench, figures)
    print("tables:", tables)
    print("figures:", figures)
    print("records %d, valid %d, excluded %d" % (len(df), len(good), len(excluded)))


if __name__ == "__main__":
    main()
