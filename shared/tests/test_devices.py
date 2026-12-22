"""Sharing a run between devices (shared/devices.py), with CPU workers and made-up GPUs.

python -m pytest shared/tests/test_devices.py
"""

import os
import signal
import subprocess
import sys
import time
from concurrent.futures.process import BrokenProcessPool
from functools import partial

import pytest
import torch

from shared import devices
from shared.devices import GB, map_on_devices, pick_devices


def load(device):
    return device, os.getpid()


def slow_first(model, item):
    time.sleep(1 if item == 0 else 0)
    return item * 10, model[1]


def fail_on_three(model, item):
    if item == 3:
        raise ValueError("item 3")
    return item


def full_on_two(model, item):
    if item == 2:
        raise torch.OutOfMemoryError("CUDA out of memory")
    return item


def load_unless_second(folder, device):
    """The second worker finds its GPU full, with the plain error some calls raise."""
    try:
        open(os.path.join(folder, "first"), "x").close()
    except FileExistsError:
        raise RuntimeError("CUDA error: out of memory") from None
    return device, os.getpid()


def crash_on_two(model, item):
    if item == 2:
        os._exit(1)
    return item


def sleep_long(model, item):
    time.sleep(120)


def running(pid):
    if os.name == "nt":
        listed = subprocess.run(
            ["tasklist", "/fi", f"pid eq {pid}", "/nh"], capture_output=True, text=True
        )
        return str(pid) in listed.stdout
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@pytest.mark.parametrize("workers", [1, 2, 8])
def test_results_keep_the_order_of_the_items(workers):
    used, results = map_on_devices(load, slow_first, range(5), ["cpu"] * workers)
    results = list(results)
    assert used == ["cpu"] * min(workers, 5)
    assert [value for value, _ in results] == [0, 10, 20, 30, 40]
    processes = {process for _, process in results}
    if workers == 1:
        assert processes == {os.getpid()}  # no extra process for one device
    else:
        assert os.getpid() not in processes and len(processes) > 1


@pytest.mark.parametrize("workers", [1, 3])
def test_an_error_comes_after_the_results_before_it(workers):
    _, results = map_on_devices(load, fail_on_three, range(6), ["cpu"] * workers)
    assert [next(results) for _ in range(3)] == [0, 1, 2]
    with pytest.raises(ValueError, match="item 3"):
        next(results)


def test_a_crashed_worker_stops_the_run_after_the_results_before_it():
    _, results = map_on_devices(load, crash_on_two, range(6), ["cpu"] * 3)
    assert [next(results) for _ in range(2)] == [0, 1]
    with pytest.raises(BrokenProcessPool):
        next(results)


def test_a_gpu_that_fills_up_during_the_run_stops_it():
    _, results = map_on_devices(load, full_on_two, range(6), ["cpu"] * 2)
    assert [next(results) for _ in range(2)] == [0, 1]
    with pytest.raises(RuntimeError, match="ran out of memory.*--device"):
        next(results)


def test_a_gpu_that_is_full_at_loading_is_left_out(tmp_path, capsys):
    first = partial(load_unless_second, tmp_path)
    used, results = map_on_devices(first, slow_first, range(3), ["cpu"] * 2)
    assert [value for value, _ in results] == [0, 10, 20]
    assert used == ["cpu"]
    assert "skipping it" in capsys.readouterr().out


def test_workers_end_when_the_main_process_is_killed():
    code = (
        "from shared.devices import map_on_devices\n"
        "from shared.tests.test_devices import load, sleep_long\n"
        "if __name__ == '__main__':\n"
        "    _, results = map_on_devices(load, sleep_long, range(2), ['cpu'] * 2)\n"
        "    import multiprocessing\n"
        "    print(*(p.pid for p in multiprocessing.active_children()), flush=True)\n"
        "    next(results)\n"
    )
    main = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    workers = [int(pid) for pid in main.stdout.readline().split()]
    assert len(workers) == 2 and all(map(running, workers))
    main.kill()
    main.wait()
    deadline = time.time() + 20
    while any(map(running, workers)) and time.time() < deadline:
        time.sleep(0.2)
    left = [pid for pid in workers if running(pid)]
    for pid in left:
        os.kill(pid, signal.SIGTERM)
    assert left == []


@pytest.fixture
def gpus(monkeypatch):
    """Pretend that these GPUs are visible: [(name, free GB), ...]."""

    def pretend(*state):
        monkeypatch.setattr(torch.cuda, "device_count", lambda: len(state))
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: state[i][0])
        monkeypatch.setattr(devices, "_gpus", lambda: [(n, f * GB) for n, f in state])

    return pretend


def test_every_gpu_with_enough_free_memory_is_used(gpus, capsys):
    gpus(("A6000", 47), ("A6000", 10), ("A6000", 30))
    assert pick_devices(None, 30 * GB) == ["cuda:0", "cuda:2"]
    printed = capsys.readouterr().out
    assert "cuda:1 (A6000): skipping, 10 GB free, 30 GB needed" in printed
    assert "different models" not in printed


def test_the_freest_gpu_is_used_when_none_has_enough(gpus):
    gpus(("A6000", 5), ("A6000", 9))
    assert pick_devices(None, 30 * GB) == ["cuda:1"]


def test_only_gpus_of_one_model_are_used_unless_listed(gpus, capsys):
    gpus(("A5000", 47), ("A6000", 47), ("A6000", 47))
    assert pick_devices(None, GB) == ["cuda:1", "cuda:2"]
    gpus(("A6000", 47), ("A5000", 47))
    assert pick_devices(None, GB) == ["cuda:0"]
    assert "WARN" not in capsys.readouterr().out
    assert pick_devices(["cuda:0", "cuda:1"], GB) == ["cuda:0", "cuda:1"]
    assert "different models" in capsys.readouterr().out


@pytest.mark.parametrize("message", ["CUDA error: out of memory", "driver failed"])
def test_a_gpu_too_full_to_look_at_counts_as_full(monkeypatch, message):
    def free(i):
        if i == 1:
            raise RuntimeError(message)
        return 40 * GB, 48 * GB

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "A6000")
    monkeypatch.setattr(torch.cuda, "mem_get_info", free)
    if "memory" in message:
        assert devices._read_gpus() == [("A6000", 40 * GB), ("A6000", 0)]
    else:
        with pytest.raises(RuntimeError, match="driver"):
            devices._read_gpus()


def test_one_gpu_or_none_needs_no_choice(gpus):
    gpus(("A6000", 0))
    assert pick_devices(None, 30 * GB) == ["cuda:0"]
    gpus()
    assert pick_devices(None, 30 * GB) == ["cpu"]


def test_requested_devices_are_used_as_given_or_refused(gpus):
    gpus(("A6000", 0), ("A6000", 0))
    assert pick_devices(["cuda:1"], 30 * GB) == ["cuda:1"]
    assert pick_devices(["cpu", "cpu"], 30 * GB) == ["cpu", "cpu"]
    with pytest.raises(ValueError, match="cuda:2 does not exist: 2 GPU"):
        pick_devices(["cuda:0", "cuda:2"], GB)
    assert pick_devices("cuda:1", GB) == ["cuda:1"]
    for same in (["cuda:0", "cuda:0"], ["cuda", "cuda:0"]):
        with pytest.raises(ValueError, match="twice"):
            pick_devices(same, GB)
    with pytest.raises(ValueError, match="not both"):
        pick_devices(["cuda:0", "cpu"], GB)
