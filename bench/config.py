"""Interpreter configurations, experiment matrix and run profiles."""

PY315 = "3.15.3"
PY314 = "3.14.11"

# label -> uv python request, venv dir, extra environment
INTERPRETERS = {
    "3.15": {"uv": PY315, "venv": ".venvs/3.15", "env": {"PYTHON_JIT": "0"}},
    "3.15-jit": {"uv": PY315, "venv": ".venvs/3.15", "env": {"PYTHON_JIT": "1"}},
    "3.15t": {"uv": PY315 + "t", "venv": ".venvs/3.15t", "env": {}},
    "3.14": {"uv": PY314, "venv": ".venvs/3.14", "env": {"PYTHON_JIT": "0"}},
    "3.14t": {"uv": PY314 + "t", "venv": ".venvs/3.14t", "env": {}},
}

# Applied to every run: keep BLAS single-threaded so W3 measures Python-level threads only.
COMMON_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
}

WORKLOADS = ["w1_cpu", "w2_counter", "w2_dict", "w2_queue", "w3_numpy", "w4_server", "w5_alloc"]
MODELS = ["threads", "processes", "interpreters"]
START_METHOD = "forkserver"

MAIN = ["3.15", "3.15-jit", "3.15t"]
BASE = ["3.14", "3.14t"]

# (workload, model) -> interpreters it runs on. Missing pairs are N/A, see docs/RUNBOOK.md.
# "main" uses the full worker list, "base" the reduced one, "ref" the reduced one on 3.15 only.
MATRIX = {
    ("w1_cpu", "threads"): {"main": MAIN, "base": BASE},
    ("w1_cpu", "processes"): {"main": MAIN, "base": BASE},
    ("w1_cpu", "interpreters"): {"main": ["3.15", "3.15t"], "base": BASE},
    ("w2_counter", "threads"): {"main": MAIN, "base": BASE},
    ("w2_counter", "processes"): {"ref": ["3.15"]},
    ("w2_dict", "threads"): {"main": MAIN, "base": BASE},
    ("w2_queue", "threads"): {"main": MAIN, "base": BASE},
    ("w2_queue", "processes"): {"ref": ["3.15"]},
    ("w2_queue", "interpreters"): {"ref": ["3.15", "3.15t"]},
    ("w3_numpy", "threads"): {"main": ["3.15", "3.15t"], "base": BASE},
    ("w4_server", "threads"): {"main": MAIN, "base": BASE},
    ("w4_server", "processes"): {"main": MAIN, "base": BASE},
    ("w4_server", "interpreters"): {"main": ["3.15", "3.15t"], "base": BASE},
    ("w5_alloc", "threads"): {"main": MAIN, "base": BASE},
    ("w5_alloc", "processes"): {"main": ["3.15", "3.15t"], "base": BASE},
    ("w5_alloc", "interpreters"): {"main": ["3.15", "3.15t"], "base": BASE},
}

# Single-threaded subset of pyperformance (RQ2); runs after the main matrix on one pinned CPU.
PYPERF_BENCHMARKS = ["chaos", "deltablue", "float", "json_loads", "nbody", "regex_compile",
                     "richards", "spectral_norm"]

PROFILES = {
    # target: wall time of 1 worker on 3.15 (GIL, no JIT) after calibration
    # smoke = full matrix at 1/10 size, one repeat; its timings feed the full estimate
    "smoke": {"target_s": 0.3, "repeats": 1, "workers": [1, 2, 4, 8, 12, 16], "base_workers": [1, 4, 16],
              "startup_repeats": 3, "pyperformance": {"benchmarks": ["nbody"], "fast": True, "est_min": 4}},
    "quick": {"target_s": 0.5, "repeats": 2, "workers": [1, 2], "base_workers": [1, 2],
              "startup_repeats": 5, "pyperformance": None},
    "full": {"target_s": 3.0, "repeats": 10, "workers": [1, 2, 4, 8, 12, 16],
             "base_workers": [1, 4, 16], "startup_repeats": 20,
             "pyperformance": {"benchmarks": PYPERF_BENCHMARKS, "fast": False, "est_min": 15}},
}

# W2 time grows with the number of workers (contention), so its 1-worker target is a third of the
# profile target; otherwise the 16-worker runs dominate the time budget.
TARGET_FACTOR = {"w2_counter": 1 / 3, "w2_dict": 1 / 3, "w2_queue": 1 / 3}

WARMUP_FRACTION = 0.1
SEED = 20271009
