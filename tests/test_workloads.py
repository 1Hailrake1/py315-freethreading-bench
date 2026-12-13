import json
import os
import subprocess
import sys

import pytest

from bench import config, worker
from bench import workloads as W

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SMALL = {"w1_cpu": 30, "w2_counter": 3000, "w2_dict": 3000, "w2_queue": 1000,
         "w3_numpy": 40, "w4_server": 60, "w5_alloc": 20000}

PAIRS = sorted(config.MATRIX)


@pytest.fixture(scope="module")
def refs():
    return {wl: W.reference(wl, SMALL[wl]) for wl in SMALL}


@pytest.mark.parametrize("workload,model", PAIRS)
@pytest.mark.parametrize("n", [1, 3])
def test_parallel_matches_serial(workload, model, n, refs):
    wall, cpu, checksum, tasks, lat, extra = worker.measure(workload, model, n, SMALL[workload])
    assert checksum == refs[workload]
    assert wall > 0
    assert len(tasks) >= 1


def test_analytic_references():
    assert W.reference("w2_counter", 1234) == 1234
    assert W.reference("w2_dict", 100) == sum(2 * i for i in range(100))


def test_split_covers_total():
    for total in (0, 1, 95, 96, 97, 1000):
        parts = W.split(total, W.CHUNKS)
        assert sum(parts) == total and len(parts) == W.CHUNKS


def test_w1_chunks_cover_all_rows():
    rows = sorted(y for k, step, h in W.w1_tasks(50, 4) for y in range(k, h, step))
    assert rows == list(range(50))


def test_gil_stays_disabled_on_free_threaded_build():
    import sysconfig
    if not sysconfig.get_config_var("Py_GIL_DISABLED"):
        pytest.skip("GIL build")
    import numpy  # noqa: F401
    worker.measure("w3_numpy", "threads", 2, 10)
    assert not sys._is_gil_enabled()


def test_worker_cli_output():
    spec = {"workload": "w4_server", "model": "threads", "workers": 2, "size": 40}
    env = dict(os.environ, PYTHONPATH=REPO)
    r = subprocess.run([sys.executable, "-m", "bench.worker", json.dumps(spec)], cwd=REPO, env=env,
                       capture_output=True, text=True, check=True)
    out = json.loads(r.stdout.strip().splitlines()[-1])
    for key in ("wall_s", "cpu_s", "peak_rss_kb", "checksum", "gil_enabled_end", "jit_enabled",
                "lat_p50_ms", "lat_p95_ms", "lat_p99_ms", "throughput_rps"):
        assert key in out
    assert out["checksum"] == W.reference("w4_server", 40)
