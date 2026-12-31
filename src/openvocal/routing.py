"""Source-time operations. Process individual stems first, then the stereo bus."""

from pathlib import Path
import tempfile
import os
import numpy as np
import soundfile as sf

from . import audio_engine as dsp
from . import separate, stems


def destinations(op, parts):
    dest = op.get("target")
    if dest is None:
        if op["kind"] in ("gain", "pause", "stretch"):
            return "mix"
        if op["kind"] == "duck":
            return [k for k in parts if k != "vocals"]
        return ["vocals"]
    if dest == "mix":
        return dest
    if (
        not isinstance(dest, list)
        or not dest
        or not all(isinstance(k, str) and k in parts for k in dest)
        or len(set(dest)) != len(dest)
    ):
        raise ValueError("Select one or more available stems.")
    return dest


def split(ops, parts, s, n):
    if len(ops) > 5000:
        raise ValueError("Too many edits.")
    bank = {k: [] for k in parts}
    bus = []
    for op in ops:
        target = destinations(op, parts)
        # With a target, backing duck and vocal level mean a direct gain change.
        edit = dict(op)
        if edit["kind"] in ("voicelevel", "duck"):
            edit["kind"] = "gain"
        if target == "mix":
            bus.append(edit)
        else:
            for k in target:
                bank[k].append(edit)
    for edits in [*bank.values(), bus]:
        dsp.validate(edits, s, n)
    return bank, bus


def process(parts, x, s, ops, selected=None):
    """Return stereo bus, or a pre-bus sum of the named processed stems."""
    bank, bus = split(ops, parts, s, len(x))
    if selected is not None:
        destinations({"target": selected}, parts)
        if not isinstance(selected, list):
            raise ValueError("Choose stems.")
    n = max(
        [len(x)]
        + [
            len(x)
            + sum(
                round(e["amount"] * s)
                for e in edits
                if e["kind"] in ("stretch", "pause")
            )
            for edits in bank.values()
        ]
    )
    y = np.zeros((n, 2), dtype="f")
    if selected is None:
        y[: len(x)] = x
    for name, edits in bank.items():
        if selected is not None and name not in selected:
            continue
        if not edits and selected is None:
            continue
        a = parts[name]
        z = dsp.render(a, a, s, edits, instrument=name != "vocals") if edits else a
        if selected is not None:
            y[: len(z)] += z
        else:
            # Only the delta reaches the original. Neutral edits leave it bit-exact.
            common = min(len(z), len(a))
            y[:common] += z[:common] - a[:common]
            if len(z) > common:
                y[common : len(z)] += z[common:]
            if len(a) > common:
                y[common : len(a)] -= a[common:]
    if bus and selected is None:
        y = dsp.render(y, y, s, bus, instrument=True)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite stem mix")
    return y


def save_sources(path, parts, s):
    """Keep original estimates with the project. Never overwrite a sidecar WAV."""
    folder = path.with_name(path.name + ".stems")
    folder.mkdir(exist_ok=True)
    keys = {}
    for k, v in parts.items():
        key = separate.key(v, s)
        keys[k] = key
        dst = folder / f"{k}-{key}.wav"
        if dst.exists():
            a, rate = sf.read(dst, dtype="float32", always_2d=True)
            if rate != s or separate.key(a, s) != key:
                raise ValueError(f"Changed stem file: {dst}")
            continue
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            file = Path(tmp) / "source.wav"
            sf.write(file, v, s, subtype="FLOAT")
            # Atomic publication without replacing another project writer's files.
            try:
                os.link(file, dst)
            except OSError:
                import shutil

                with dst.open("xb") as f, file.open("rb") as r:
                    shutil.copyfileobj(r, f)
    return keys


def restore_sources(path, keys, x, s):
    folder = Path(path).with_name(Path(path).name + ".stems")
    if not isinstance(keys, dict) or set(keys) not in (set(stems.FOUR), set(stems.SIX)):
        raise ValueError("Missing or invalid stem list.")
    parts = {}
    for k, key in keys.items():
        if (
            not isinstance(key, str)
            or len(key) != 24
            or any(c not in "0123456789abcdef" for c in key)
        ):
            raise ValueError("Invalid stem identity")
        file = folder / f"{k}-{key}.wav"
        if not file.is_file():
            raise ValueError(
                f"Missing {k}. Keep the .ovp.stems folder beside the project."
            )
        a, sr = dsp.load(file)
        if sr != s or separate.key(a, sr) != key:
            raise ValueError(f"Changed {k} stem. Restore its original WAV.")
        parts[k] = a
    stems.check_mix(x, parts)
    return parts


def export_parts(session, folder, names):
    """32-bit float, aligned, one file per selected stem before global bus effects."""
    if not session.parts or not isinstance(names, list):
        raise ValueError("Choose stems first.")
    destinations({"target": names}, session.parts)
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError("Choose a new folder name.")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "stems"
        stage.mkdir()
        for k in names:
            y = process(
                session.parts, session.x, session.s, session.instructions(), [k]
            )
            f = stage / (k + ".wav")
            sf.write(f, y, session.s, subtype="FLOAT")
            if sf.info(f).frames != len(y):
                raise ValueError("Incorrect stem length")
        if folder.exists():
            raise FileExistsError("Destination already exists.")
        stage.rename(folder)
    return folder
