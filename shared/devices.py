"""Share a run over many questions between the GPUs: one copy of the model on each.

Every item is still computed on its own, as on one GPU, and the results come back in the order
of the items. With one device everything runs in this process.
"""

import gc
import multiprocessing
import multiprocessing.connection
import os
import threading
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

GB = 1024**3


def model_memory(folder, extra_gb):
    """Bytes a saved model needs on a GPU: its weights plus extra_gb to work in."""
    weights = sum(f.stat().st_size for f in Path(folder).glob("*.safetensors"))
    return weights + extra_gb * GB


def out_of_memory(error):
    """Whether a GPU was full. Some calls raise a plain RuntimeError for that."""
    import torch

    return isinstance(error, torch.OutOfMemoryError) or (
        isinstance(error, RuntimeError) and "out of memory" in str(error)
    )


def _read_gpus():
    import torch

    gpus = []
    for i in range(torch.cuda.device_count()):
        try:
            free = torch.cuda.mem_get_info(i)[0]
        except RuntimeError as error:
            if not out_of_memory(error):
                raise
            free = 0  # too full even to look at it
        gpus.append((torch.cuda.get_device_name(i), free))
    return gpus


def _gpus():
    """Name and free bytes of every visible GPU."""
    import torch

    # Give back what an earlier model of this process still holds.
    gc.collect()
    torch.cuda.empty_cache()
    # Looking at a GPU takes memory on it until the process ends, so another process looks.
    with ProcessPoolExecutor(1, multiprocessing.get_context("spawn")) as pool:
        return pool.submit(_read_gpus).result()


def pick_devices(requested, needed):
    """
    Choose the devices of a run, and print the choice.

    Only the GPUs in CUDA_VISIBLE_DEVICES count, when it is set.

    Parameters
    ----------
    requested : str, list of str or None
        Devices to use as given, or None for every GPU with enough free memory. These are all
        of one model, because scores can differ slightly between models. If no GPU has enough
        memory, the one with the most free memory is used.
    needed : int
        Bytes of free memory one copy of the model needs.

    Returns
    -------
    list of str
        At least one device, for example ["cuda:0", "cuda:1"].

    Raises
    ------
    ValueError
        When a requested GPU does not exist or is listed twice, or the cpu is listed with it.
    """
    import torch

    count = torch.cuda.device_count()
    if requested:
        requested = [requested] if isinstance(requested, str) else list(requested)
        parsed = [torch.device(name) for name in requested]
        gpus = [device.index or 0 for device in parsed if device.type == "cuda"]
        if gpus and max(gpus) >= count:
            raise ValueError(
                f"cuda:{max(gpus)} does not exist: {count} GPU(s) are visible"
            )
        if len(set(gpus)) < len(gpus):
            raise ValueError("A GPU is listed twice")
        if gpus and len(gpus) < len(parsed):
            raise ValueError("List GPUs or the cpu, not both")
        if len(gpus) > 1 and len({torch.cuda.get_device_name(i) for i in gpus}) > 1:
            print(
                "[WARN] These GPUs are different models, so scores can differ slightly "
                "between them"
            )
        return requested
    if count == 0:
        print(
            "No GPU found; using the CPU, which is slow and can give slightly other scores"
        )
        return ["cpu"]
    if count == 1:
        return ["cuda:0"]

    gpus = _gpus()
    fits = [name for name, free in gpus if free >= needed]
    if fits:
        model = max(fits, key=fits.count)  # the first one, if equally many fit
        chosen = [
            i for i, gpu in enumerate(gpus) if gpu[0] == model and gpu[1] >= needed
        ]
    else:
        chosen = [max(range(count), key=lambda i: gpus[i][1])]
    for i, (name, free) in enumerate(gpus):
        other = fits and free >= needed and i not in chosen
        print(
            f"cuda:{i} ({name}): {'using' if i in chosen else 'skipping'}, "
            f"{free / GB:.0f} GB free, {needed / GB:.0f} GB needed"
            + (f"; not a {model}" if other else "")
        )
    return [f"cuda:{i}" for i in chosen]


_model = None


def _end_with_parent():
    """End this worker when the main process is gone, even if killed, to free the GPU."""
    multiprocessing.connection.wait([multiprocessing.parent_process().sentinel])
    os._exit(1)


def _start(load, device):
    global _model
    threading.Thread(target=_end_with_parent, daemon=True).start()
    _model = load(device)


def _run(run, item):
    return run(_model, item)


def map_on_devices(load, run, items, devices):
    """
    Load one model per device, and run(model, item) for every item.

    The models are loaded before this returns. With several devices, one that another program
    filled since pick_devices is left out. An error in run stops the results at that item.

    Parameters
    ----------
    load : callable
        load(device) returns the model. With several devices, load, run, the items and the
        results are sent between processes, so they must be picklable.
    run : callable
        run(model, item) returns the result of one item.
    items : iterable
        The items; with several devices they are all read first.
    devices : list of str
        From pick_devices.

    Returns
    -------
    tuple
        The list of devices used, and an iterator over the results in the order of the items.
    """
    if len(devices) > 1:
        items = list(items)
        devices = devices[: max(1, len(items))]
    if len(devices) == 1:
        model = load(devices[0])
        return devices, (run(model, item) for item in items)

    context = multiprocessing.get_context("spawn")
    pools = [ProcessPoolExecutor(1, context) for _ in devices]
    starts = [pool.submit(_start, load, d) for pool, d in zip(pools, devices)]
    used, ready, error = [], {}, None
    try:
        for pool, device, start in zip(pools, devices, starts):
            try:
                start.result()
                used.append(device)
                ready[pool] = device
            except RuntimeError as full:
                if not out_of_memory(full):
                    raise
                error = full
                print(f"{device}: not enough free memory any more, skipping it")
        if not ready:
            raise error
    except BaseException:
        _stop(pools)
        raise
    return used, _results(run, items, pools, ready)


def _results(run, items, pools, ready):
    """Give the next item to each free worker, and yield the results in order."""
    todo, running, results, position = enumerate(items), {}, {}, 0
    idle = list(ready)
    try:
        while position < len(items):
            while idle and (entry := next(todo, None)) is not None:
                pool = idle.pop()
                running[pool.submit(_run, run, entry[1])] = entry[0], pool
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                index, pool = running.pop(future)
                results[index] = future, ready[pool]
                if future.exception() is None:
                    idle.append(pool)
            while position in results:
                future, device = results.pop(position)
                if (error := future.exception()) and out_of_memory(error):
                    raise RuntimeError(
                        f"{device} ran out of memory; another program may be using it. "
                        "Run again with --device and one free GPU."
                    ) from error
                yield future.result()
                position += 1
    finally:
        _stop(pools)


def _stop(pools):
    for pool in pools:
        pool.shutdown(cancel_futures=True)
