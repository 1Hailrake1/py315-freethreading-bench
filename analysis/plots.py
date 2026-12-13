"""Figures for the paper: PNG (300 dpi) and SVG, axis labels in Russian.

Color identifies the interpreter build and never changes between figures; line style marks
GIL (solid) vs free-threaded (dashed) and every build has its own marker, so the figures
stay readable in grayscale print.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BUILD = {
    "3.15": {"label": "3.15 (GIL)", "color": "#257de0", "ls": "-", "marker": "o"},
    "3.15t": {"label": "3.15t (без GIL)", "color": "#f47230", "ls": "--", "marker": "s"},
    "3.15-jit": {"label": "3.15 + JIT", "color": "#00b894", "ls": "-", "marker": "^"},
    "3.14": {"label": "3.14 (GIL)", "color": "#f2a600", "ls": "-", "marker": "D"},
    "3.14t": {"label": "3.14t (без GIL)", "color": "#ee7fac", "ls": "--", "marker": "v"},
}
INTERP_ORDER = ["3.15", "3.15-jit", "3.15t", "3.14", "3.14t"]
MODEL = {"threads": "Потоки", "processes": "Процессы", "interpreters": "Субинтерпретаторы"}
MODEL_SHORT = {"threads": "Потоки", "processes": "Процессы", "interpreters": "Субинтер-\nпретаторы"}
WORKLOAD = {
    "w1_cpu": "W1: CPU, чистый Python",
    "w2_counter": "W2a: счётчик под Lock",
    "w2_dict": "W2b: общий dict",
    "w2_queue": "W2c: очередь",
    "w3_numpy": "W3: numpy",
    "w4_server": "W4: обработчик запросов",
    "w5_alloc": "W5: создание объектов",
}
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "svg.hashsalt": "py315-bench",
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 300, "svg.fonttype": "none",
})


def save(fig, out_dir, name):
    fig.savefig(os.path.join(out_dir, name + ".png"), bbox_inches="tight")
    # No creation date in SVG, so rerunning the analysis gives byte-identical files.
    fig.savefig(os.path.join(out_dir, name + ".svg"), bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def worker_axis(ax, ns):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("Число воркеров")


def speedup_axis(ax, values):
    """log2 y axis so that ideal scaling is a diagonal and slowdowns (< 1) stay visible."""
    vals = [v for v in values if np.isfinite(v) and v > 0]
    lo = min(vals + [1.0])
    hi = max(vals + [1.0])
    ticks = [2.0 ** k for k in range(-5, 6) if lo / 1.5 <= 2.0 ** k <= hi * 1.5]
    ax.set_yscale("log", base=2)
    ax.set_yticks(ticks)
    ax.set_yticklabels(["%g" % t for t in ticks])
    ax.minorticks_off()


def line(ax, g, x, y, lo, hi, interp):
    b = BUILD[interp]
    g = g.sort_values(x)
    ax.errorbar(g[x], g[y], yerr=[g[y] - g[lo], g[hi] - g[y]], color=b["color"], ls=b["ls"],
                marker=b["marker"], markersize=5, linewidth=1.6, capsize=2, elinewidth=0.8, label=b["label"])


def legend_below(fig, axes):
    handles = {}
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = [BUILD[i]["label"] for i in INTERP_ORDER if BUILD[i]["label"] in handles]
    extra = [l for l in handles if l not in order]
    names = order + extra
    fig.legend([handles[n] for n in names], names, loc="lower center", ncol=min(len(names), 6),
               bbox_to_anchor=(0.5, -0.02))


def scaling_figure(scal, workload, metric, out_dir):
    d = scal[scal["workload"] == workload]
    models = [m for m in MODEL if m in set(d["model"])]
    if not models:
        return
    ns = sorted(set(d["workers"]))
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.0), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        dm = d[d["model"] == m]
        if metric == "speedup":
            ax.plot(ns, ns, color=MUTED, ls=":", linewidth=1, label="Идеальное ускорение")
        else:
            ax.axhline(1.0, color=MUTED, ls=":", linewidth=1, label="Идеальная эффективность")
        for interp in INTERP_ORDER:
            g = dm[dm["interp"] == interp]
            if len(g):
                line(ax, g, "workers", metric, metric + "_ci_lo", metric + "_ci_hi", interp)
        worker_axis(ax, ns)
        ax.set_title(MODEL[m])
    if metric == "speedup":
        speedup_axis(axes[0][0], list(d["speedup_ci_lo"]) + list(d["speedup_ci_hi"]) + list(d["speedup"]) + ns)
    axes[0][0].set_ylabel("Ускорение, раз" if metric == "speedup" else "Эффективность")
    fig.suptitle(WORKLOAD[workload], y=1.02)
    legend_below(fig, axes)
    fig.subplots_adjust(bottom=0.28)
    save(fig, out_dir, "%s_%s" % (metric, workload))


def threads_overview(scal, out_dir):
    d = scal[scal["model"] == "threads"]
    wls = [w for w in WORKLOAD if w in set(d["workload"])]
    ns = sorted(set(d["workers"]))
    cols = 4
    rows = (len(wls) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.0 * rows), squeeze=False)
    for ax, wl in zip(axes.ravel(), wls):
        dw = d[d["workload"] == wl]
        ax.plot(ns, ns, color=MUTED, ls=":", linewidth=1, label="Идеальное ускорение")
        for interp in INTERP_ORDER:
            g = dw[dw["interp"] == interp]
            if len(g):
                line(ax, g, "workers", "speedup", "speedup_ci_lo", "speedup_ci_hi", interp)
        worker_axis(ax, ns)
        speedup_axis(ax, list(dw["speedup_ci_lo"]) + list(dw["speedup_ci_hi"]) + list(dw["speedup"]) + ns)
        ax.set_title(WORKLOAD[wl])
        ax.set_ylabel("Ускорение, раз")
    for ax in axes.ravel()[len(wls):]:
        ax.axis("off")
    legend_below(fig, axes)
    fig.subplots_adjust(hspace=0.45, wspace=0.3, bottom=0.14)
    save(fig, out_dir, "speedup_threads_overview")


def single_thread_figure(single, out_dir):
    """Time relative to the baseline build at 1 worker (threads), with 95% bootstrap CI."""
    pairs = [("3.15t", "3.15"), ("3.15-jit", "3.15"), ("3.14t", "3.14"), ("3.15", "3.14")]
    names = {("3.15t", "3.15"): "3.15t / 3.15", ("3.15-jit", "3.15"): "3.15 + JIT / 3.15",
             ("3.14t", "3.14"): "3.14t / 3.14", ("3.15", "3.14"): "3.15 / 3.14"}
    wls = [w for w in WORKLOAD if w in set(single["workload"])]
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(wls) * 1.6 + 1.0))
    step = 0.18
    for k, (cand, base) in enumerate(pairs):
        d = single[(single["candidate"] == cand) & (single["baseline"] == base)].set_index("workload")
        y = [i + (k - 1.5) * step for i in range(len(wls))]
        vals = [d["ratio"].get(w, np.nan) for w in wls]
        lo = [d["ratio_ci_lo"].get(w, np.nan) for w in wls]
        hi = [d["ratio_ci_hi"].get(w, np.nan) for w in wls]
        b = BUILD[cand]
        ax.errorbar(vals, y, xerr=[np.subtract(vals, lo), np.subtract(hi, vals)], fmt=b["marker"],
                    color=b["color"], markersize=5, capsize=2, elinewidth=0.8, label=names[(cand, base)])
    ax.axvline(1.0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(wls)))
    ax.set_yticklabels([WORKLOAD[w] for w in wls])
    ax.invert_yaxis()
    ax.set_xlabel("Отношение времени (1 воркер), меньше 1 = быстрее")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    save(fig, out_dir, "single_thread_ratio")


def pyperformance_figure(perf, out_dir):
    if perf is None or not len(perf):
        return
    d = perf[perf["interp"] != "3.15"]
    benches = sorted(set(d["benchmark"]))
    interps = [i for i in INTERP_ORDER if i in set(d["interp"])]
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(benches) * len(interps) / 2 + 1.2))
    step = 0.8 / max(1, len(interps))
    for k, interp in enumerate(interps):
        di = d[d["interp"] == interp].set_index("benchmark")
        y = [i + (k - (len(interps) - 1) / 2) * step for i in range(len(benches))]
        b = BUILD[interp]
        ax.barh(y, [di["ratio_vs_3.15"].get(x, np.nan) - 1 for x in benches], left=1, height=step * 0.85,
                color=b["color"], label=b["label"])
    ax.axvline(1.0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(benches)))
    ax.set_yticklabels(benches)
    ax.invert_yaxis()
    ax.set_xlabel("Время относительно 3.15 (GIL), меньше 1 = быстрее")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(interps))
    save(fig, out_dir, "pyperformance_ratio")


def rss_figure(cells, out_dir):
    wls = [w for w in ("w1_cpu", "w4_server", "w5_alloc") if w in set(cells["workload"])]
    if not wls:
        return
    nmax = cells["workers"].max()
    fig, axes = plt.subplots(1, len(wls), figsize=(3.8 * len(wls), 3.2), sharey=True, squeeze=False)
    for ax, wl in zip(axes[0], wls):
        d = cells[(cells["workload"] == wl) & (cells["workers"] == nmax)]
        models = [m for m in MODEL if m in set(d["model"])]
        interps = [i for i in INTERP_ORDER if i in set(d["interp"])]
        width = 0.8 / len(interps)
        for k, interp in enumerate(interps):
            di = d[d["interp"] == interp].set_index("model")
            x = [j + (k - (len(interps) - 1) / 2) * width for j in range(len(models))]
            ax.bar(x, [di["rss_median_mb"].get(m, np.nan) for m in models], width=width * 0.9,
                   color=BUILD[interp]["color"], label=BUILD[interp]["label"])
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([MODEL_SHORT[m] for m in models])
        ax.set_title("%s\n%d воркеров" % (WORKLOAD[wl], nmax))
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Пиковый RSS, МБ")
    legend_below(fig, axes)
    fig.subplots_adjust(bottom=0.25)
    save(fig, out_dir, "rss_max_workers")


def w4_figures(cells, out_dir):
    d = cells[cells["workload"] == "w4_server"]
    if not len(d):
        return
    ns = sorted(set(d["workers"]))
    models = [m for m in MODEL if m in set(d["model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.0), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        dm = d[d["model"] == m]
        for interp in INTERP_ORDER:
            g = dm[dm["interp"] == interp]
            if len(g):
                line(ax, g, "workers", "throughput_rps_median", "throughput_ci_lo", "throughput_ci_hi", interp)
        worker_axis(ax, ns)
        ax.set_title(MODEL[m])
    axes[0][0].set_ylabel("Пропускная способность, запросов/с")
    fig.suptitle(WORKLOAD["w4_server"], y=1.02)
    legend_below(fig, axes)
    fig.subplots_adjust(bottom=0.28)
    save(fig, out_dir, "w4_throughput")

    dt = d[d["model"] == "threads"]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True, squeeze=False)
    for ax, (col, title) in zip(axes[0], (("lat_p50_ms_median", "p50"), ("lat_p95_ms_median", "p95"),
                                          ("lat_p99_ms_median", "p99"))):
        for interp in INTERP_ORDER:
            g = dt[dt["interp"] == interp].sort_values("workers")
            if len(g):
                b = BUILD[interp]
                ax.plot(g["workers"], g[col], color=b["color"], ls=b["ls"], marker=b["marker"], markersize=5,
                        linewidth=1.6, label=b["label"])
        worker_axis(ax, ns)
        ax.set_title("Задержка %s, потоки" % title)
    axes[0][0].set_ylabel("Время обслуживания запроса, мс")
    legend_below(fig, axes)
    fig.subplots_adjust(bottom=0.28)
    save(fig, out_dir, "w4_latency_threads")


def startup_figure(start, out_dir):
    if not len(start):
        return
    whats = [("startup_bare", "python -c pass"), ("startup_imports", "импорт типовых модулей")]
    interps = [i for i in INTERP_ORDER if i in set(start["interp"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), squeeze=False)
    for ax, (w, title) in zip(axes[0], whats):
        d = start[start["what"] == w].set_index("interp")
        vals = [d["median_ms"].get(i, np.nan) for i in interps]
        lo = [d["ci_lo_ms"].get(i, np.nan) for i in interps]
        hi = [d["ci_hi_ms"].get(i, np.nan) for i in interps]
        ax.bar(range(len(interps)), vals, color=[BUILD[i]["color"] for i in interps],
               yerr=[np.subtract(vals, lo), np.subtract(hi, vals)], capsize=2, error_kw={"elinewidth": 0.8})
        ax.set_xticks(range(len(interps)))
        ax.set_xticklabels([BUILD[i]["label"] for i in interps], rotation=30, ha="right")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Время старта, мс")
    save(fig, out_dir, "startup")


def steal_figure(bench, out_dir):
    d = bench.sort_values("timestamp_utc")
    t = (d["timestamp_utc"].map(lambda s: np.datetime64(s[:26])) - np.datetime64(d["timestamp_utc"].iloc[0][:26]))
    minutes = t / np.timedelta64(1, "m")
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    ax.plot(minutes, d["steal_pct"], ls="none", marker="o", markersize=2.5, color="#257de0", alpha=0.6)
    ax.set_xlabel("Время от начала прогона, мин")
    ax.set_ylabel("Steal time, %")
    save(fig, out_dir, "steal_time")


def make_all(cells, scal, single, start, perf, bench, out_dir):
    for wl in WORKLOAD:
        scaling_figure(scal, wl, "speedup", out_dir)
        scaling_figure(scal, wl, "efficiency", out_dir)
    threads_overview(scal, out_dir)
    single_thread_figure(single, out_dir)
    pyperformance_figure(perf, out_dir)
    rss_figure(cells, out_dir)
    w4_figures(cells, out_dir)
    startup_figure(start, out_dir)
    steal_figure(bench, out_dir)
