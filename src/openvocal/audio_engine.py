"""Edits use original seconds. Apply vocal differences first, then common time edits."""

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import parselmouth as pm
import soundfile as sf
from parselmouth.praat import call
from scipy import signal


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-8))


def amp(d):
    return 10 ** (d / 20)


def ff(cmd):
    r = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", *cmd],
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace")[-350:])
    return r.stderr.decode(errors="replace")


def stats(path):
    log = ff(["-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"]).split(
        "Summary:"
    )[-1]

    def find(k):
        v = float(re.search(k + r":\s*(-?[\d.]+|-inf)", log).group(1))
        return max(-120.0, v)

    return dict(lufs=find("I"), peak=find("Peak"), lra=find("LRA"))


def load(path):
    x, s = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    if (
        x.shape[1] != 2
        or s < 16000
        or s > 96000
        or len(x) < s
        or len(x) > s * 900
        or not np.isfinite(x).all()
    ):
        raise ValueError(
            "Use a mono or stereo track from 1 second to 15 minutes, 16 to 96 kHz."
        )
    return x, s


def contour(x, s):
    snd = pm.Sound(x.mean(1), s)
    p = snd.to_pitch(time_step=0.01, pitch_floor=72, pitch_ceiling=650)
    f = p.selected_array["frequency"]
    return p.xs(), np.where(f > 0, 69 + 12 * np.log2(np.maximum(1, f) / 440), 0)


def waveform(x, s):
    n = max(1, int(s * 0.01))
    return (abs(x[: len(x) // n * n]).reshape(-1, n * 2).max(1).round(4)).tolist()


def pitch_data(x, s):
    t, m = contour(x, s)
    return dict(offset=float(t[0]), midi=np.round(m, 2).tolist())


def fade(n, s, ms=22):
    k = min(n // 2, int(s * ms / 1000))
    a = np.ones(n, "f")
    if k:
        a[:k] = np.sin(np.linspace(0, np.pi / 2, k)) ** 2
        a[-k:] = a[:k][::-1]
    return a[:, None]


def stretch(x, s, seconds, *, semitones=0):
    ratio = (len(x) + round(s * seconds)) / len(x)
    if not 0.68 <= ratio <= 1.5:
        raise ValueError(
            "Select a longer passage. Stretch is limited to 68% through 150% of the original length."
        )
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.wav", Path(d) / "b.wav"
        pad = int(0.25 * s)
        sf.write(a, np.pad(x, ((pad, pad), (0, 0)), mode="reflect"), s, subtype="FLOAT")
        effect = f"rubberband=tempo={1 / ratio}:channels=together"
        if semitones:
            effect = f"rubberband=pitch={2**(semitones/12)}:channels=together:pitchq=quality:transients=smooth"
        ff(
            [
                "-i",
                str(a),
                "-af",
                effect,
                "-c:a",
                "pcm_f32le",
                str(b),
            ]
        )
        y = sf.read(b, dtype="float32", always_2d=True)[0]
        start = round(pad * ratio)
        size = round(len(x) * ratio)
        y = y[start : start + size]
        if len(y) != size:
            raise ValueError("Stretch returned a short render. Use a smaller change.")
        k = min(int(0.012 * s), size // 4, len(x) // 4)
        f = fade(size, s, 12)
        for sl in (slice(0, k), slice(-k, None)):
            y[sl] = f[sl] * y[sl] + (1 - f[sl]) * x[sl]
        return y


def tune(x, s, a, b, op):
    # PSOLA modifies only the Mid channel. Preserve the Side information.
    l = max(0, a - round(0.18 * s))
    r = min(len(x), b + round(0.18 * s))
    mid = x[l:r].mean(1)
    snd = pm.Sound(mid, s)
    man = call(snd, "To Manipulation", 0.01, 72, 650)
    tier = call(man, "Extract pitch tier")
    count = call(tier, "Get number of points")
    pts = [
        (
            call(tier, "Get time from index", j + 1),
            call(tier, "Get value at index", j + 1),
        )
        for j in range(count)
    ]
    call(tier, "Remove points between", 0, snd.duration + 0.1)
    active = 0
    root = int(op.get("root", 0)) % 12
    scale = np.array(
        [
            k
            for k in range(25, 98)
            if (k - root) % 12
            in (
                [0, 2, 3, 5, 7, 8, 10]
                if op.get("scale", "minor") == "minor"
                else [0, 2, 4, 5, 7, 9, 11]
            )
        ]
    )
    if op["kind"] == "modulation":
        from scipy.ndimage import gaussian_filter1d

        clean = np.array([p[1] for p in pts])
        bends = 12 * np.log2(np.maximum(1, clean) / 440)
        center = gaussian_filter1d(bends, 5) if len(bends) else bends
    for index, (t, h) in enumerate(pts):
        u = (t * s + l - a) / (b - a)
        m = 69 + 12 * np.log2(h / 440)
        if 0 <= u <= 1:
            active += 1
            if op["kind"] == "shift":
                delta = op["amount"]
            elif op["kind"] == "modulation":
                delta = np.clip(
                    (bends[index] - center[index]) * (op["amount"] / 100 - 1), -3, 3
                )
            elif op["kind"] == "snap":
                delta = (scale[np.argmin(abs(scale - m))] - m) * op["amount"] / 100
            else:
                target = op["amount"] * (1 - u) + op["endPitch"] * u
                delta = np.clip(target - m, -6, 6) * op["strength"] / 100
            h *= 2 ** (delta / 12)
        call(tier, "Add point", t, h)
    if active < 2:
        raise ValueError(
            "No stable voiced note detected. Select a sustained vowel on the vocal track."
        )
    call([tier, man], "Replace pitch tier")
    out = call(man, "Get resynthesis (overlap-add)").values[0]
    return (out[: len(mid)] - mid)[a - l : b - l, None].astype("f")


def eq(x, s, f, kind):
    return signal.sosfilt(
        signal.butter(2, f, fs=s, btype=kind, output="sos"), x, axis=0
    ).astype("f")


def character(z, s, kind):
    if kind == "drive":
        y = z + 0.55 * eq(eq(z, s, 1250, "high"), s, 5500, "low")
        return np.tanh(2.2 * y) / 1.65
    if kind == "soft":
        return 0.88 * (0.35 * z + 0.65 * eq(z, s, 2700, "low"))
    # Diffuse stereo convolution, pre-delay and damped high end
    n = round(s * 1.55)
    rng = np.random.default_rng(37)
    ir = rng.standard_normal((n, 2)) * np.exp(-np.arange(n)[:, None] / (0.31 * s))
    ir[: int(0.048 * s)] = 0
    ir /= np.linalg.norm(ir, axis=0)
    wet = signal.fftconvolve(
        eq(eq(z, s, 220, "high"), s, 5900, "low"), ir.astype("f"), axes=0
    )
    return wet * 0.34


def validate(ops, s, n):
    times = []
    if len(ops) > 5000:
        raise ValueError("Too many edits.")
    for o in ops:
        a, b = round(o["a"] * s), round(o["b"] * s)
        k = o["kind"]
        if not (0 <= a < b <= n and b - a >= 0.055 * s):
            raise ValueError("Select at least 60 ms inside the source.")
        if not (
            k
            in [
                "pause",
                "stretch",
                "gain",
                "duck",
                "drive",
                "soft",
                "air",
                "snap",
                "tune",
                "shift",
                "modulation",
                "voicelevel",
                "deess",
                "offset",
            ]
            and -12 <= o["amount"] <= (175 if k == "modulation" else 100)
        ):
            raise ValueError("Invalid edit")
        if k in ["pause", "stretch"]:
            if abs(o["amount"]) > 4 or (k == "pause" and o["amount"] <= 0):
                raise ValueError("Choose a valid time adjustment.")
            end = a + 1 if k == "pause" else b
            if any(a < q and end > p for p, q in times):
                raise ValueError(
                    "Time edits overlap. Undo the previous time edit or choose a new range."
                )
            times.append((a, end))
        if k == "deess" and not -9 <= o["amount"] <= 0:
            raise ValueError("Use a high frequency cut between 0 and 9 dB.")
        if k in ["gain", "duck", "voicelevel"] and not -12 <= o["amount"] <= 9:
            raise ValueError("Invalid level")
        if (
            k == "stretch"
            and not 0.68 <= (b - a + round(o["amount"] * s)) / (b - a) <= 1.5
        ):
            raise ValueError("Stretch must stay within 68% to 150%.")
        if k == "offset" and not -0.5 <= o["amount"] <= 0.5:
            raise ValueError("Maximum vocal nudge is half a second.")
        if k == "shift" and abs(o["amount"]) > 6:
            raise ValueError("Limit pitch moves to six semitones.")
        if k == "tune" and not (
            38 <= o["amount"] <= 80
            and 38 <= o["endPitch"] <= 80
            and 0 <= o["strength"] <= 100
        ):
            raise ValueError("Invalid pitch targets.")
        if (
            k == "offset"
            and not 0 <= a + round(o["amount"] * s) < b + round(o["amount"] * s) <= n
        ):
            raise ValueError("Moved phrase would exceed the track.")
        if k == "snap" and (
            o.get("scale", "minor") not in ["major", "minor"]
            or o.get("root", 0) not in range(12)
        ):
            raise ValueError("Invalid scale.")
        if k in ["drive", "soft", "air", "snap", "modulation"] and o["amount"] < 0:
            raise ValueError("Invalid strength.")


def render(x, v, s, ops, *, instrument=False):
    validate(ops, s, len(x))
    y = x.copy()
    w = v.copy() if v is not None else None
    times = []
    for o in ops:
        a, b = round(o["a"] * s), round(o["b"] * s)
        k = o["kind"]
        val = o["amount"]
        if (
            (k == "tune" and not o["strength"])
            or (k == "modulation" and val == 100)
            or (k not in ("modulation", "tune") and not val)
        ):
            continue
        if k in ["pause", "stretch"]:
            times.append((a, b, k, val))
            continue
        f = fade(b - a, s, min(100, (b - a) * 120 / s) if k == "duck" else 22)
        if k == "gain":
            y[a:b] *= 1 + f * (amp(val) - 1)
            if w is not None:
                w[a:b] *= 1 + f * (amp(val) - 1)
            continue
        if w is None:
            raise ValueError("Isolate vocals or load a synchronized vocal stem first.")
        z = w[a:b]
        if k == "duck":
            y[a:b] += (y[a:b] - z) * f * (amp(val) - 1)
            continue
        if k == "offset":
            step = round(s * val)
            if not 0 <= a + step < b + step <= len(y):
                raise ValueError("Moved phrase would exceed the track.")
            piece = (z * f).copy()
            for track in (w, y):
                track[a:b] -= piece
                track[a + step : b + step] += piece
            continue
        if k == "voicelevel":
            d = z * f * (amp(val) - 1)
        elif k == "deess":
            # A zero-phase high-band cut only on the selected consonant.
            high = signal.sosfiltfilt(
                signal.butter(3, 5400, fs=s, btype="highpass", output="sos"), z, axis=0
            )
            d = high.astype("f") * f * (amp(val) - 1)
        elif k == "shift" and instrument:
            d = f * (stretch(z, s, 0, semitones=val) - z)
        elif k in ["tune", "snap", "shift", "modulation"]:
            d = f * tune(w, s, a, b, o)
        elif k == "air":
            d = character(z * f, s, k)[: len(y) - a] * val / 100
        else:
            d = f * (character(z, s, k) - z) * val / 100
        y[a : a + len(d)] += d
        w[a : a + len(d)] += d
    for a, b, k, val in sorted(times, reverse=True):
        if k == "stretch":
            y = np.concatenate((y[:a], stretch(y[a:b], s, val), y[b:]))
        else:
            edge = min(a, len(y) - a, int(0.012 * s))
            if edge:
                t = np.linspace(0, np.pi / 2, edge)[:, None]
                y[a - edge : a] *= np.cos(t) ** 2
                y[a : a + edge] *= np.sin(t) ** 2
            y = np.concatenate((y[:a], np.zeros((round(val * s), 2), "f"), y[a:]))
    if not np.isfinite(y).all():
        raise ValueError("Invalid audio values. Edit was not committed.")
    return y
