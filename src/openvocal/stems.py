"""Local multistem inference. Only fixed model files can be fetched."""

import hashlib
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal

from . import separate, compute

FOUR = ("vocals", "drums", "bass", "other")
SIX = ("vocals", "drums", "bass", "guitar", "piano", "other")
PROFILES = {
    "auto": "Auto · listen to the recording",
    "voice": "Vocal-forward · pop / rap",
    "rhythm": "Rhythm-forward · electronic / dance",
    "band": "Guitar or keys · live / acoustic",
    "balanced": "Balanced ensemble",
}
ENGINES = {
    "adaptive": "Adaptive studio · 4 or 6 stems",
    "max": "Full hybrid · 6 stems",
    "fast": "HTDemucs · 4 stems",
    "fine": "HTDemucs fine-tuned · 4 stems",
    "six": "HTDemucs 6s · 6 stems",
}
# Exact official model bytes. No user-provided PyTorch checkpoints or remote code.
WEIGHTS = {
    "fast": (
        "955717e8-8726e21a.th",
        "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4",
    ),
    "six": (
        "5c90dfd2-34c22ccb.th",
        "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd",
    ),
    "drums": (
        "f7e0c4bc-ba3fe64a.th",
        "ba3fe64ae8ef66ac9a4857222ce48efbdc5eb3ad375cb79dd13debee5aaa4066",
    ),
    "bass": (
        "d12395a8-e57c48e6.th",
        "e57c48e6b0e38af4f7118d7bd08c49f0a0c0edf7d09143bdd902ea0d237303e6",
    ),
    "other": (
        "92cfc3b6-ef3bcb9c.th",
        "ef3bcb9c8b40d14ae5d51b6db2587339cc12c6b77c0be151ce6d69002e087bf2",
    ),
    "vocals": (
        "04573f0d-f3cf25b2.th",
        "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49",
    ),
}
ROOT = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/"


@dataclass(frozen=True)
class Options:
    profile: str = "auto"
    engine: str = "adaptive"
    device: str = "auto"
    offline: bool = False


def cache():
    return Path(
        os.environ.get("PHRASELAB_MODELS", Path.home() / ".phraselab" / "models")
    )


def checkpoint(name, offline, progress):
    if name == "mdx":
        filename, expected, url = "Voc_FT.onnx", separate.SHA, separate.URL
    else:
        filename, expected = WEIGHTS[name]
        url = ROOT + filename
    path = cache() / filename
    if name == "mdx" and not path.exists() and separate.MODEL.is_file():
        path = separate.MODEL
    if not path.exists():
        if offline:
            raise FileNotFoundError(f"Offline mode needs {filename} in {path.parent}")
        path.parent.mkdir(parents=True, exist_ok=True)
        progress(f"Downloading model · {filename}")
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            tmp = Path(folder) / "weights"
            digest = hashlib.sha256()
            with (
                urllib.request.urlopen(url, timeout=120) as stream,
                tmp.open("wb") as f,
            ):
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
                    f.write(chunk)
                    if f.tell() > 120_000_000:
                        raise ValueError("Unexpected model length")
            if digest.hexdigest() != expected:
                raise ValueError(f"Model download failed verification · {filename}")
            tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Invalid model checksum. Check {path}")
    return path


def classify(parts):
    """Transparent instrument-energy heuristic, not a trained genre classifier."""
    e = {k: float(np.mean(np.square(a), dtype=np.float64)) for k, a in parts.items()}
    total = sum(e.values())
    if total < 1e-12:
        return "balanced", {}
    shares = {k: round(v / total, 5) for k, v in e.items()}
    if shares["guitar"] + shares["piano"] >= 0.155:
        return "band", shares
    if shares["vocals"] >= 0.275:
        return "voice", shares
    if shares["drums"] + shares["bass"] >= 0.48:
        return "rhythm", shares
    return "balanced", shares


def probe(x, s):
    """Sample an active passage in each third. Limit inference to one 7.2s probe."""
    n = round(s * 2.4)
    if len(x) <= n * 3:
        return x
    spans = []
    for t in np.array_split(x, 3):
        starts = np.linspace(0, len(t) - n, 7, dtype=int)
        start = max(starts, key=lambda i: float(np.mean(t[i : i + n : 8] ** 2)))
        w = t[start : start + n].copy()
        k = round(s * 0.02)
        w[:k] *= np.linspace(0, 1, k)[:, None]
        w[-k:] *= np.linspace(1, 0, k)[:, None]
        spans.append(w)
    return np.concatenate(spans)


def plan(profile, engine):
    """Each FT checkpoint contributes only the source it specializes in."""
    if engine in ("fast", "six"):
        return [engine]
    band = engine == "max" or (engine == "adaptive" and profile == "band")
    jobs = ["drums", "bass", "vocals"]
    if band:
        jobs.insert(0, "six")
    else:
        jobs.append("other")
    if engine == "max" or (engine == "adaptive" and profile == "voice"):
        jobs.append("mdx")
    if engine == "adaptive" and profile == "rhythm":
        jobs.append("fast")
    return jobs


def infer(x, s, job, opts, progress, lanes):
    """Normalize once. Process aligned model windows with bounded look-ahead."""
    try:
        import torch
        from demucs_infer.apply import apply_model, TensorChunk
        from demucs_infer.states import load_model
    except ImportError as exc:
        raise RuntimeError(
            "Launch with Start-PhraseLab-Stems.cmd or install the stems extra."
        ) from exc
    file = checkpoint(job, opts.offline, progress)
    if job == "mdx":
        return {"vocals": separate.vocals(x, s, progress, model_path=file, lanes=lanes)}
    # Checkpoint SHA was checked above. Duplicate the trusted model in memory
    # for multiple cards, avoiding any parallel unpickling of the same weights.
    import copy

    model = load_model(file).eval()
    rate = model.samplerate
    a = separate.resample(x, s, rate)
    mix = torch.from_numpy(np.ascontiguousarray(a.T, dtype="f"))
    mono = mix.mean(0)
    scale = mono.std()
    if float(scale) < 1e-7:
        scale = mix.std().clamp_min(1e-7)
    mean = mono.mean()
    audio = ((mix - mean) / scale)[None]
    size = int(rate * model.segment)
    stride = int(size * (0.75 if opts.engine == "fast" else 0.5))
    offsets = range(0, len(a), stride)
    active = lanes[: len(offsets)]
    keep = [i for i, k in enumerate(model.sources) if job not in FOUR or k == job]
    if not keep:
        raise ValueError("Checkpoint does not supply the requested instrument.")

    def create(device):
        if device != "cpu":
            torch.cuda.set_device(device)
        m = (copy.deepcopy(model) if len(active) > 1 else model).to(device).eval()
        progress(f"Separating · {job} · {device}")

        def run(start):
            with torch.inference_mode():
                z = apply_model(
                    m,
                    TensorChunk(audio, start, size),
                    shifts=0,
                    split=False,
                    device=device,
                )
                if z.device != torch.device(device):
                    raise RuntimeError("Unexpected inference device")
                return z[0, keep].cpu().numpy()

        return run

    weight = np.minimum(np.arange(1, size + 1), np.arange(size, 0, -1)).astype("f")
    weight /= weight.max()
    denom = np.zeros(len(a), dtype="f")
    z = np.zeros((len(keep), 2, len(a)), dtype="f")
    for off, chunk in zip(offsets, compute.ordered(offsets, active, create)):
        n = chunk.shape[-1]
        z[:, :, off : off + n] += chunk * weight[:n]
        denom[off : off + n] += weight[:n]
        progress(
            f"{job} · {', '.join(active)} · {round(100*(off//stride+1)/len(offsets))}%"
        )
    if not np.all(denom > 0):
        raise RuntimeError("Uncovered separation samples")
    z /= denom
    z *= scale.item()
    z += mean.item()
    return {
        model.sources[i]: np.ascontiguousarray(
            separate.resample(z[j].T, rate, s)[: len(x)], dtype="f"
        )
        for j, i in enumerate(keep)
    }


def fuse(primary, secondary, weight):
    """Complex-domain blend. Stereo-linked confidence suppresses phase cancellation.
    Stream overlapping transforms in batches so scratch stays bounded.
    """
    if primary.shape != secondary.shape or not 0 <= weight <= 1:
        raise ValueError("Invalid ensemble inputs")
    n, hop = 2048, 512
    w = signal.windows.hann(n, sym=False).astype("f")
    y = np.zeros_like(primary)
    for start in range(0, len(y), hop * 192):
        stop = min(len(y), start + hop * 192)
        left = max(0, start - n)
        right = min(len(y), stop + n)

        def transform(x):
            return signal.stft(x[left:right].T, nperseg=n, noverlap=n - hop, window=w)[
                2
            ]

        a, b = transform(primary), transform(secondary)
        cross = (a.real * b.real + a.imag * b.imag).sum(axis=0)
        power = (abs(a) ** 2 + abs(b) ** 2).sum(axis=0)
        agreement = np.clip(2 * cross / (power + 1e-18), 0.0, 1.0)
        z = a + (b - a) * (weight * agreement)
        chunk = signal.istft(z, nperseg=n, noverlap=n - hop, window=w)[1].T
        y[start:stop] = chunk[start - left : stop - left]
    return y


def check_mix(x, parts):
    if set(parts) not in (set(FOUR), set(SIX)):
        raise ValueError("Incomplete or unknown stem set.")
    for k, v in parts.items():
        if v.shape != x.shape or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError(f"Invalid {k} stem")
    for i in range(0, len(x), 262144):
        sl = slice(i, i + 262144)
        if not np.allclose(
            sum(v[sl] for v in parts.values()), x[sl], rtol=2e-6, atol=2e-6
        ):
            raise ValueError("Stem sum does not match this recording.")


def separate_mix(x, s, opts, progress=print):
    if (
        opts.engine not in ENGINES
        or opts.profile not in PROFILES
        or opts.device not in ("auto", "cpu", "cuda", "single")
    ):
        raise ValueError("Unknown separation settings.")
    lanes = compute.devices(opts.device)
    progress("Compute · " + ", ".join(lanes))
    profile = opts.profile
    energies = {}
    cached = None
    if opts.engine == "adaptive" and profile == "auto":
        progress("Estimating instrument balance")
        sample = probe(x, s)
        prediction = infer(sample, s, "six", opts, progress, lanes)
        profile, energies = classify(prediction)
        if sample is x:
            cached = prediction
        del prediction
    elif opts.engine != "adaptive":
        profile = "manual"
    jobs = plan(profile, opts.engine)
    parts = {}
    schedule = {}
    if cached is not None and "six" not in jobs:
        cached = None

    def run(task):
        job, group = task
        if job == "six" and cached is not None:
            return cached
        return infer(x, s, job, opts, progress, group)

    for batch in compute.groups(jobs, lanes):
        progress("Parallel passes · " + " + ".join(j for j, _ in batch))
        pending = compute.ordered(batch, [grp[0] for _, grp in batch], lambda _: run)
        for (job, group), part in zip(batch, pending):
            schedule[job] = group
            if job == "mdx":
                parts["vocals"] = fuse(parts["vocals"], part["vocals"], 0.45)
            elif job == "fast" and parts:
                for k in ("drums", "bass"):
                    parts[k] = fuse(parts[k], part[k], 0.25)
            elif job in FOUR and job in parts:
                parts[job] = fuse(part[job], parts[job], 0.2)
            else:
                parts.update(part)
        pending.close()
        cached = None
        del part
    # Keep all unassigned audio exactly once, including model disagreement.
    keys = SIX if "guitar" in parts else FOUR
    if set(parts) != set(keys):
        raise ValueError("Model returned unexpected sources.")
    progress("Reconciling stereo stems with the original mix")
    reconcile(x, parts)
    residue = x.copy()
    for k in keys[:-1]:
        residue -= parts[k]
    parts["other"] = residue
    parts = {k: parts[k] for k in keys}
    check_mix(x, parts)
    return parts, dict(
        version=1,
        engine=opts.engine,
        profile=profile,
        probe=energies,
        models=jobs,
        devices=lanes,
        allocation=schedule,
    )


def reconcile(x, parts):
    """Allocate part of the mismatch by local band power. Leave uncertainty in Other.
    Use common stereo weights and overlap the batch boundaries by a full window.
    """
    n, hop = 2048, 512
    w = signal.windows.hann(n, sym=False).astype("f")
    residual = x.copy()
    for v in parts.values():
        residual -= v
    # Use original estimates for both sides of batch boundaries.
    for k, v in list(parts.items()):
        if k != "other":
            parts[k] = v.copy()
    # Track untouched context for the next frame group without retaining a second bank.
    context = {}
    for start in range(0, len(x), hop * 192):
        stop = min(len(x), start + hop * 192)
        left = max(0, start - n)
        right = min(len(x), stop + n)

        def transform(a):
            return signal.stft(a.T, nperseg=n, noverlap=n - hop, window=w)[2]

        err = transform(residual[left:right])
        power = {}
        for key, v in parts.items():
            chunk = v[left:right].copy()
            if start:
                chunk[:n] = context[key]
            context[key] = v[max(0, stop - n) : stop].copy()
            power[key] = np.sum(abs(transform(chunk)) ** 2, axis=0)
        total = sum(power.values()) + 1e-16
        for key, v in parts.items():
            if key == "other":
                continue
            correction = signal.istft(
                err * (0.35 * power[key] / total), nperseg=n, noverlap=n - hop, window=w
            )[1].T
            v[start:stop] += correction[start - left : stop - left]
