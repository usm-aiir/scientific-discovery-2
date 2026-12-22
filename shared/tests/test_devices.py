"""Sharing a run between devices (shared/devices.py), with CPU workers and made-up GPUs.

python -m pytest shared/tests/test_devices.py
"""

import os
import time
from concurrent.futures.process import BrokenProcessPool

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


def crash_on_two(model, item):
    if item == 2:
        os._exit(1)
    return item


@pytest.mark.parametrize("workers", [1, 2, 8])
def test_results_keep_the_order_of_the_items(workers):
    results = list(map_on_devices(load, slow_first, range(5), ["cpu"] * workers))
    assert [value for value, _ in results] == [0, 10, 20, 30, 40]
    processes = {process for _, process in results}
    if workers == 1:
        assert processes == {os.getpid()}  # no extra process for one device
    else:
        assert os.getpid() not in processes and len(processes) > 1


@pytest.mark.parametrize("workers", [1, 3])
def test_an_error_comes_after_the_results_before_it(workers):
    results = map_on_devices(load, fail_on_three, range(6), ["cpu"] * workers)
    assert [next(results) for _ in range(3)] == [0, 1, 2]
    with pytest.raises(ValueError, match="item 3"):
        next(results)


def test_a_crashed_worker_stops_the_run_after_the_results_before_it():
    results = map_on_devices(load, crash_on_two, range(6), ["cpu"] * 3)
    assert [next(results) for _ in range(2)] == [0, 1]
    with pytest.raises(BrokenProcessPool):
        next(results)


@pytest.fixture
def gpus(monkeypatch):
    """Pretend that these GPUs are visible: [(name, free GB), ...]."""

    def pretend(*state):
        monkeypatch.setattr(torch.cuda, "device_count", lambda: len(state))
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


def test_different_gpu_models_are_pointed_out(gpus, capsys):
    gpus(("A6000", 47), ("A5000", 47))
    assert pick_devices(None, GB) == ["cuda:0", "cuda:1"]
    assert "different models" in capsys.readouterr().out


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
    with pytest.raises(ValueError, match="twice"):
        pick_devices(["cuda:0", "cuda:0"], GB)
