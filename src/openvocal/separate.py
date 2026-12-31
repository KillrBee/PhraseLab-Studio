"""Local inference for UVR MDX-Net Voc FT. Never send audio over the network."""

import hashlib
import json
import math
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal
from . import compute

CACHE = Path(tempfile.gettempdir()) / "PhraseLabAudio"
CACHE.mkdir(exist_ok=True)
MODEL = CACHE / "Voc_FT.onnx"
URL = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx"
SHA = "534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111"
# Optional demo details stay with the local recording, outside source control.
_DEMO_CONFIG = Path(__file__).resolve().parents[2] / "demo.local.json"
try:
    DEMO_INFO = json.loads(_DEMO_CONFIG.read_text(encoding="utf-8-sig"))
    DEMO = Path(DEMO_INFO["source"])
except (OSError, ValueError, TypeError, KeyError):
    DEMO_INFO = {}
    DEMO = None


def resample(x, s, r):
    d = math.gcd(s, r)
    return signal.resample_poly(x, r // d, s // d, axis=0) if s != r else x


def key(x, s):
    return hashlib.sha256(str(s).encode() + x.tobytes()).hexdigest()[:24]


def onnx_session(ort, model, device, *, profile_prefix=None):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 4
    if profile_prefix is not None:
        cfg.enable_profiling = True
        cfg.profile_file_prefix = str(profile_prefix)
    if device == "cpu":
        return ort.InferenceSession(str(model), cfg, providers=["CPUExecutionProvider"])
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(
            "MDX needs ONNX Runtime GPU. Use the GPU launcher, select a Demucs-only engine, or choose CPU."
        )
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    index = int(device.split(":")[1])
    providers = [("CUDAExecutionProvider", {"device_id": index, "use_tf32": 0})]
    sess = ort.InferenceSession(str(model), cfg, providers=providers)
    if "CUDAExecutionProvider" not in sess.get_providers():
        raise RuntimeError(f"MDX could not start on {device}. Check CUDA and cuDNN.")
    actual = sess.get_provider_options()["CUDAExecutionProvider"].get("device_id")
    if str(actual) != str(index):
        raise RuntimeError(
            f"MDX requested {device}, but ONNX Runtime reported device {actual}."
        )
    sess.disable_fallback()
    return sess


def vocals(x, s, progress=print, *, model_path=None, lanes=None):
    import onnxruntime as ort

    model = MODEL if model_path is None else Path(model_path)
    out = CACHE / (key(x, s) + "-v1.wav")
    if out.exists() and model_path is None:
        v, r = sf.read(out, dtype="float32", always_2d=True)
        if v.shape == x.shape and r == s:
            progress("Reusing the vocal separation cache")
            return v
    if model_path is None and not model.exists():
        from .stems import cache

        shared = cache() / "Voc_FT.onnx"
        if shared.is_file():
            model = shared
    if not model.exists():
        if model_path is not None:
            raise FileNotFoundError(model)
        progress("Downloading the 67 MB vocal model")
        data = urllib.request.urlopen(URL, timeout=90).read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Unexpected model checksum")
        model.write_bytes(data)
    if hashlib.sha256(model.read_bytes()).hexdigest() != SHA:
        raise ValueError("Invalid separation model")
    if lanes is None:
        mode = compute.default_mode()
        lanes = compute.devices(mode)
        if (
            mode == "auto"
            and "CUDAExecutionProvider" not in ort.get_available_providers()
        ):
            lanes = ["cpu"]
    a = resample(x, s, 44100)
    n = 7680
    hop = 1024
    L = 255 * hop
    over = 24 * hop
    step = L - 2 * over
    padded = np.pad(a, ((over, L), (0, 0)))
    result = np.zeros_like(a)
    offsets = range(0, len(a), step)
    lanes = lanes[: len(offsets)]

    def create(device):
        sess = onnx_session(ort, model, device)
        name = sess.get_inputs()[0].name
        progress(f"MDX · {device}")

        def run(i):
            z = signal.stft(
                padded[i : i + L].T, nperseg=n, noverlap=n - hop, padded=False
            )[2] * (n / 2)
            inp = (
                np.stack((z.real, z.imag), axis=1)
                .reshape(1, 4, -1, 256)[:, :, :3072]
                .copy()
            )
            inp[:, :, :3] = 0
            y = sess.run(None, {name: inp})[0][0]
            z[:] = 0
            z[:, :3072] = y[::2] + 1j * y[1::2]
            w = signal.istft(z / (n / 2), nperseg=n, noverlap=n - hop)[1].T * 1.021
            return w

        return run

    for i, w in zip(offsets, compute.ordered(offsets, lanes, create)):
        progress(f"MDX · {', '.join(lanes)} · {round(100*min(len(a),i+step)/len(a))}%")
        size = min(len(a) - i, step)
        result[i : i + size] = w[over : over + size]
    v = resample(result, 44100, s)[: len(x)]
    if model_path is not None:
        return v
    tmp = out.with_suffix(".tmp.wav")
    sf.write(tmp, v, s, subtype="FLOAT")
    tmp.replace(out)
    return v


if __name__ == "__main__":
    if DEMO is None:
        raise SystemExit(
            "Configure demo.local.json before running the separation demo."
        )
    x, s = sf.read(DEMO, dtype="float32", always_2d=True)
    v = vocals(x, s)
    print(key(x, s), v.shape, np.max(abs(v)), np.std(v), np.std(x - v))
