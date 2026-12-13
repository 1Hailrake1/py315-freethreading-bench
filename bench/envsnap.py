"""Environment snapshot: hardware, OS, interpreters, packages."""

import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

from bench import config

PROBE = r"""
import json, sys, sysconfig, multiprocessing as mp
keys = ["Py_GIL_DISABLED", "Py_DEBUG", "Py_ENABLE_SHARED", "CONFIG_ARGS", "CC", "CFLAGS", "OPT",
        "PY_CFLAGS_NODIST", "LDFLAGS", "SOABI", "HOST_GNU_TYPE", "MULTIARCH", "WITH_MIMALLOC"]
out = {"sys_version": sys.version, "executable": sys.executable, "base_prefix": sys.base_prefix,
       "sysconfig": {k: sysconfig.get_config_var(k) for k in keys},
       "gil_enabled": sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True,
       "default_start_method": mp.get_start_method(),
       "cpu_count": __import__("os").cpu_count()}
j = getattr(sys, "_jit", None)
out["jit_available"] = j.is_available() if j else None
out["jit_enabled"] = j.is_enabled() if j else None
try:
    import concurrent.interpreters
    out["concurrent_interpreters"] = True
except ImportError as e:
    out["concurrent_interpreters"] = repr(e)
try:
    import numpy
    out["numpy_version"] = numpy.__version__
    out["gil_enabled_after_numpy"] = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
    cfg = numpy.show_config(mode="dicts")
    out["numpy_blas"] = cfg.get("Build Dependencies", {}).get("blas")
except Exception as e:
    out["numpy_error"] = repr(e)
print(json.dumps(out))
"""


def sh(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return r.stdout.strip() if r.returncode == 0 else "ERROR rc=%d: %s" % (r.returncode, r.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as e:
        return "ERROR: %r" % (e,)


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError as e:
        return "unavailable: %s" % e.strerror


def sha256(path):
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def topology():
    cpus = []
    for d in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*"), key=lambda p: int(p.rsplit("cpu", 1)[1])):
        n = int(d.rsplit("cpu", 1)[1])
        cpus.append({
            "cpu": n,
            "core_id": read(d + "/topology/core_id"),
            "package_id": read(d + "/topology/physical_package_id"),
            "siblings": read(d + "/topology/thread_siblings_list"),
        })
    return cpus


def cpu_order(allowed):
    """One hardware thread per core first, then SMT siblings."""
    by_core = {}
    for c in topology():
        if c["cpu"] in allowed:
            by_core.setdefault((c["package_id"], c["core_id"]), []).append(c["cpu"])
    first, rest = [], []
    for key in sorted(by_core, key=lambda k: min(by_core[k])):
        threads = sorted(by_core[key])
        first.append(threads[0])
        rest.extend(threads[1:])
    order = first + rest
    missing = sorted(set(allowed) - set(order))
    return order + missing


def governors():
    vals = {}
    for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor"):
        vals.setdefault(read(p), 0)
        vals[read(p)] += 1
    return vals or "unavailable (no cpufreq in guest)"


def probe_interpreter(label, repo):
    spec = config.INTERPRETERS[label]
    exe = os.path.join(repo, spec["venv"], "bin", "python")
    env = dict(os.environ, **config.COMMON_ENV, **spec["env"])
    out = {"label": label, "uv_request": spec["uv"], "venv": spec["venv"], "env": spec["env"],
           "python_VV": sh([exe, "-VV"]), "realpath": os.path.realpath(exe)}
    try:
        r = subprocess.run([exe, "-c", PROBE], capture_output=True, text=True, env=env, timeout=120)
        out["probe"] = json.loads(r.stdout) if r.returncode == 0 else {"error": r.stderr}
    except (OSError, subprocess.TimeoutExpired, ValueError) as e:
        out["probe"] = {"error": repr(e)}
    out["packages"] = sh(["uv", "pip", "freeze", "--python", exe]).splitlines()
    return out


def collect(repo):
    vuln = {os.path.basename(p): read(p) for p in sorted(glob.glob("/sys/devices/system/cpu/vulnerabilities/*"))}
    u = platform.uname()
    return {
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "uname": {"system": u.system, "release": u.release, "version": u.version, "machine": u.machine},
        "os_release": read("/etc/os-release"),
        "lscpu": sh(["lscpu"]),
        "lscpu_json": sh(["lscpu", "-J"]),
        "lscpu_topology": sh(["lscpu", "-p=CPU,CORE,SOCKET,NODE"]),
        "nproc": sh(["nproc"]),
        "os_cpu_count": os.cpu_count(),
        "sched_affinity": sorted(os.sched_getaffinity(0)),
        "cpu_order": cpu_order(os.sched_getaffinity(0)),
        "topology": topology(),
        "smt_active": read("/sys/devices/system/cpu/smt/active"),
        "smt_control": read("/sys/devices/system/cpu/smt/control"),
        "virtualization": sh(["systemd-detect-virt"]),
        "governor": governors(),
        "cpuinfo_first": read("/proc/cpuinfo").split("\n\n")[0],
        "meminfo": read("/proc/meminfo"),
        "thp": read("/sys/kernel/mm/transparent_hugepage/enabled"),
        "kernel_cmdline": read("/proc/cmdline"),
        "vulnerabilities": vuln,
        "loadavg": read("/proc/loadavg"),
        "uv_version": sh(["uv", "--version"]),
        "uv_lock_sha256": sha256(os.path.join(repo, "uv.lock")),
        "runner_python": sys.version,
        "common_env": config.COMMON_ENV,
        "interpreters": {label: probe_interpreter(label, repo) for label in config.INTERPRETERS},
    }


if __name__ == "__main__":
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(json.dumps(collect(repo), indent=1))
