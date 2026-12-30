"""CPU inference for UVR MDX-Net Voc FT. Never send audio over the network."""

import hashlib
import json
import math
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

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


def vocals(x, s, progress=print):
    import onnxruntime as ort

    out = CACHE / (key(x, s) + "-v1.wav")
    if out.exists():
        v, r = sf.read(out, dtype="float32", always_2d=True)
        if v.shape == x.shape and r == s:
            return v
    if not MODEL.exists():
        progress("Downloading the 67 MB vocal model")
        data = urllib.request.urlopen(URL, timeout=90).read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Unexpected model checksum")
        MODEL.write_bytes(data)
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != SHA:
        raise ValueError("Invalid separation model")
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 6
    sess = ort.InferenceSession(str(MODEL), cfg, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    a = resample(x, s, 44100)
    n = 7680
    hop = 1024
    L = 255 * hop
    over = 24 * hop
    step = L - 2 * over
    padded = np.pad(a, ((over, L), (0, 0)))
    result = np.zeros_like(a)
    for i in range(0, len(a), step):
        progress("Separating vocals · " + str(round(100 * i / len(a))) + "%")
        z = signal.stft(padded[i : i + L].T, nperseg=n, noverlap=n - hop, padded=False)[
            2
        ] * (n / 2)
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
        size = min(len(a) - i, step)
        result[i : i + size] = w[over : over + size]
    v = resample(result, 44100, s)[: len(x)]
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
