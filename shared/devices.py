"""Share a run over many questions between the GPUs: one copy of the model on each.

Every item is still computed on its own, as on one GPU, and the results come back in the order
of the items. With one device everything runs in this process.
"""

import gc
import multiprocessing
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

GB = 1024**3


def model_memory(folder, extra_gb):
    """Bytes a saved model needs on a GPU: its weights plus extra_gb to work in."""
    weights = sum(f.stat().st_size for f in Path(folder).glob("*.safetensors"))
    return weights + extra_gb * GB


def _read_gpus():
    import torch

    return [
        (torch.cuda.get_device_name(i), torch.cuda.mem_get_info(i)[0])
        for i in range(torch.cuda.device_count())
    ]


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
    requested : list of str or None
        Devices to use as given, or None for every GPU with enough free memory. If no GPU has
        enough, the one with the most free memory is used.
    needed : int
        Bytes of free memory one copy of the model needs.

    Returns
    -------
    list of str
        At least one device, for example ["cuda:0", "cuda:1"].

    Raises
    ------
    ValueError
        When a requested GPU does not exist or is listed twice.
    """
    import torch

    count = torch.cuda.device_count()
    if requested:
        for name in requested:
            device = torch.device(name)
            if device.type == "cuda" and (device.index or 0) >= count:
                raise ValueError(f"{name} does not exist: {count} GPU(s) are visible")
        gpus = [name for name in requested if name != "cpu"]
        if len(set(gpus)) < len(gpus):
            raise ValueError("A GPU is listed twice")
        return list(requested)
    if count == 0:
        print("No GPU found; using the CPU, which is slow")
        return ["cpu"]
    if count == 1:
        return ["cuda:0"]

    gpus = _gpus()
    chosen = [i for i, (_, free) in enumerate(gpus) if free >= needed]
    if not chosen:
        chosen = [max(range(count), key=lambda i: gpus[i][1])]
    for i, (name, free) in enumerate(gpus):
        print(
            f"cuda:{i} ({name}): {'using' if i in chosen else 'skipping'}, "
            f"{free / GB:.0f} GB free, {needed / GB:.0f} GB needed"
        )
    if len({gpus[i][0] for i in chosen}) > 1:
        print(
            "[WARN] These GPUs are different models, so scores can differ slightly "
            "between them. Use --device to choose equal ones."
        )
    return [f"cuda:{i}" for i in chosen]


_model = None


def _start(load, device):
    global _model
    _model = load(device)


def _run(run, item):
    return run(_model, item)


def map_on_devices(load, run, items, devices):
    """
    Load one model per device, then yield run(model, item) for every item, in order.

    The models are loaded before this returns. A device whose memory was taken since
    pick_devices is left out. An error in run stops the results at that item.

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
    iterator
        The results.
    """
    if len(devices) > 1:
        items = list(items)
        devices = devices[: max(1, len(items))]
    if len(devices) == 1:
        model = load(devices[0])
        return (run(model, item) for item in items)

    import torch

    context = multiprocessing.get_context("spawn")
    pools = [ProcessPoolExecutor(1, context) for _ in devices]
    starts = [pool.submit(_start, load, d) for pool, d in zip(pools, devices)]
    ready, error = [], None
    try:
        for pool, device, start in zip(pools, devices, starts):
            try:
                start.result()
                ready.append(pool)
            except torch.OutOfMemoryError as full:
                error = full
                print(f"{device}: not enough free memory any more, skipping it")
        if not ready:
            raise error
    except BaseException:
        _stop(pools)
        raise
    return _results(run, items, pools, ready)


def _results(run, items, pools, idle):
    """Give the next item to each free worker, and yield the results in order."""
    todo, running, results, position = enumerate(items), {}, {}, 0
    try:
        while position < len(items):
            while idle and (entry := next(todo, None)) is not None:
                pool = idle.pop()
                running[pool.submit(_run, run, entry[1])] = entry[0], pool
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                index, pool = running.pop(future)
                results[index] = future
                if future.exception() is None:
                    idle.append(pool)
            while position in results:
                yield results.pop(position).result()
                position += 1
    finally:
        _stop(pools)


def _stop(pools):
    for pool in pools:
        pool.shutdown(cancel_futures=True)
