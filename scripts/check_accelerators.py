"""Run local multi-device inference with synthetic stereo only. No user audio read."""

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import time
from threading import Lock
import numpy as np
from openvocal import compute, stems, separate
from check_stems import signals


@contextmanager
def verify_onnx(lanes):
    """Require kernel events on the requested provider for every MDX session."""
    start = separate.onnx_session
    sessions = []
    lock = Lock()
    with TemporaryDirectory() as tmp:

        def open_profile(ort, model, device):
            with lock:
                prefix = Path(tmp) / f"mdx-{len(sessions)}"
                session = start(ort, model, device, profile_prefix=prefix)
                sessions.append((device, session))
                return session

        with patch.object(separate, "onnx_session", open_profile):
            yield
        if sorted(d for d, _ in sessions) != sorted(lanes):
            raise RuntimeError("Missing MDX worker")
        for device, session in sessions:
            profile = Path(session.end_profiling())
            events = json.loads(profile.read_text(encoding="utf8"))
            provider = (
                "CPUExecutionProvider" if device == "cpu" else "CUDAExecutionProvider"
            )
            kernels = sum(
                e.get("cat") == "Node" and e.get("args", {}).get("provider") == provider
                for e in events
            )
            if not kernels:
                raise RuntimeError("No ONNX kernel recorded on " + device)
            print(device, provider, "node events", kernels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--simulate", action="store_true", help="Two CPU workers for scheduling tests"
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--full", action="store_true", help="Also run the five-pass six-stem route"
    )
    args = parser.parse_args()
    import torch
    import onnxruntime as ort

    opts = stems.Options(
        device="cpu" if args.simulate else "cuda", offline=args.offline
    )
    lanes = ["cpu", "cpu"] if args.simulate else compute.devices("cuda")
    print(
        "Torch",
        torch.__version__,
        "ORT",
        ort.__version__,
        "providers",
        ort.get_available_providers(),
    )
    if not args.simulate:
        print("Visible NVIDIA cards", len(lanes))
        if len(lanes) == 1:
            print("One card visible. Only single-GPU operation can be verified.")
        for i, d in enumerate(lanes):
            print(d, torch.cuda.get_device_name(i))
            torch.cuda.reset_peak_memory_stats(i)
    else:
        print("Two CPU workers. No GPU test.")
    # Each device gets at least one real inference window on each model.
    x = sum(signals().values())
    x = np.tile(x, (max(3, len(lanes) * 2), 1))[
        : max(12, len(lanes) * 6) * 44100
    ].copy()
    lock = Lock()

    def progress(msg):
        with lock:
            print(msg, flush=True)

    for job in ("fast", "mdx"):

        def run(devices):
            t = time.perf_counter()
            with verify_onnx(devices) if job == "mdx" else nullcontext():
                out = stems.infer(x, 44100, job, opts, progress, devices)
            if not out or any(
                z.shape != x.shape or not np.isfinite(z).all() for z in out.values()
            ):
                raise RuntimeError("Invalid output")
            if max(np.std(z) for z in out.values()) < 1e-10:
                raise RuntimeError("All estimates silent")
            return out, round(time.perf_counter() - t, 3)

        single, t1 = run(lanes[:1])
        multi, t2 = run(lanes)
        err = max(float(abs(single[k] - multi[k]).max()) for k in single)
        print(
            json.dumps(
                dict(
                    model=job,
                    workers=len(lanes),
                    single_seconds=t1,
                    distributed_seconds=t2,
                    peak_sample_difference=err,
                )
            ),
            flush=True,
        )
        if err > 0.001:
            raise RuntimeError("Unexpected difference across devices")
    if not args.simulate:
        for i, d in enumerate(lanes):
            allocated = torch.cuda.max_memory_allocated(i)
            if allocated <= 0:
                raise RuntimeError("No Torch allocation recorded on " + d)
            print(d, "peak Torch allocated MiB", round(allocated / 2**20, 2))
    if args.full:
        full = stems.Options(engine="max", device=opts.device, offline=opts.offline)
        # Cache the seventh file used by profiles with a separate Other model.
        stems.checkpoint("other", args.offline, progress)
        with (
            patch.object(compute, "devices", return_value=lanes)
            if args.simulate
            else nullcontext()
        ):
            parts, meta = stems.separate_mix(x, 44100, full, progress)
        print(json.dumps(meta))
        stems.check_mix(x, parts)
    print("PASS", "CPU scheduling simulation" if args.simulate else "CUDA inference")


if __name__ == "__main__":
    main()
