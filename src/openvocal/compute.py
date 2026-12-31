"""Bounded, ordered scheduling for local separation. One worker per device."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack


def devices(mode="auto", *, torch_api=None):
    if mode == "cpu":
        return ["cpu"]
    if mode not in ("auto", "cuda", "single"):
        raise ValueError("Unknown accelerator choice")
    if torch_api is None:
        try:
            import torch as torch_api
        except ImportError:
            if mode == "auto":
                return ["cpu"]
            raise RuntimeError(
                "Use the CUDA launcher to install GPU support."
            ) from None
    n = torch_api.cuda.device_count() if torch_api.cuda.is_available() else 0
    if n:
        return [f"cuda:{i}" for i in range(1 if mode == "single" else n)]
    if mode != "auto":
        raise RuntimeError(
            "No NVIDIA GPU is available to PyTorch. Check the CUDA launcher and driver or explicitly choose CPU."
        )
    return ["cpu"]


def default_mode():
    return {"1": "cuda", "0": "cpu"}.get(
        os.environ.get("PHRASELAB_REQUIRE_CUDA"), "auto"
    )


def ordered(items, lanes, make_worker):
    """Run one item per lane at a time. Deterministic merge order, bounded memory."""
    it = iter(items)
    if len(lanes) == 1:
        run = make_worker(lanes[0])
        for v in it:
            yield run(v)
        return

    def runner(device):
        worker = None

        def work(task):
            nonlocal worker
            if worker is None:
                worker = make_worker(device)
            return worker(task)

        return work

    with ExitStack() as stack:
        workers = [
            (stack.enter_context(ThreadPoolExecutor(max_workers=1)), runner(d))
            for d in lanes
        ]
        while True:
            fs = [pool.submit(fn, item) for (pool, fn), item in zip(workers, it)]
            if not fs:
                break
            for f in fs:
                yield f.result()
            del f, fs


def groups(jobs, lanes):
    """Partition idle cards among concurrent model passes, including the last batch."""
    for start in range(0, len(jobs), len(lanes)):
        batch = jobs[start : start + len(lanes)]
        yield [(job, lanes[i :: len(batch)]) for i, job in enumerate(batch)]
