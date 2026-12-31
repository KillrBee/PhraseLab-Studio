"""Immutable source, mementos for edits, stereo preview/export and source-time mapping."""

import copy
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter

from . import NoteBlob, Project, separate, routing, stems
from . import audio_engine as dsp


def meter(x, s):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "analysis.wav"
        sf.write(p, x, s, subtype="FLOAT")
        return dsp.stats(p)


def segment(v, s):
    t, m = dsp.contour(v, s)
    m = median_filter(m, 3)
    hop = round(s * 0.01)
    env = np.sqrt(np.mean(v[: len(v) // hop * hop].reshape(-1, hop * 2) ** 2, axis=1))
    amp = np.interp(t, np.arange(len(env)) * 0.01 + 0.005, env)
    m[amp < 0.003] = 0
    # Require a persistent pitch transition, not a single vibrato excursion.
    blobs = []
    i = 0
    while i < len(m):
        if not m[i]:
            i += 1
            continue
        j = i + 1
        while j < len(m) and m[j]:
            if j - i >= 7 and j + 2 < len(m):
                change = np.median(m[j : j + 3]) - np.median(m[max(i, j - 7) : j])
                if abs(change) > 1.65 and abs(m[j] - m[j - 1]) > 0.42:
                    break
            j += 1
        if j - i >= 6:
            a, b = round((t[i] - 0.005) * s), round((t[j - 1] + 0.005) * s)
            if blobs:
                a = max(a, blobs[-1].end_sample)
            blobs.append(
                NoteBlob(
                    len(blobs) + 1, a, b, s, 440 * 2 ** ((m[i:j] - 69) / 12), amp[i:j]
                )
            )
        i = j
    return blobs


def suggestions(x, v, s):
    def levels(w):
        n = round(s * 0.1)
        return dsp.db(np.sqrt((w[: len(w) // n * n].reshape(-1, n * 2) ** 2).mean(1)))

    a, b = levels(v), levels(x - v)
    avg = lambda z: np.convolve(z, np.ones(8) / 8, "same")
    score = avg(b - a)
    peaks = dsp.signal.find_peaks(
        np.where((avg(a) > -32) & (a > -34), score, -100), distance=110, height=1
    )[0]
    out = [
        ("Check vocal level", i / 10 - 0.8, i / 10 + 0.8, "duck")
        for i in sorted(peaks, key=lambda i: -score[i])[:5]
    ]
    gaps = [
        i
        for i in range(5, len(a) - 5)
        if a[i] < -43 and a[i + 1] < -40 and a[i - 2] > -29 and a[i + 3] > -30
    ]
    out.extend(("Short breath", i / 10, i / 10 + 0.6, "pause") for i in gaps[:5])
    return out


class Session:
    @classmethod
    def reopen(cls, path, progress=lambda msg: None):
        obj = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if obj.get("version") == 3:
            ses = cls(obj["source"], "multistem", progress, sidecar=(path, obj))
        else:
            ses = cls(obj["source"], obj["stem"], progress)
        ses.apply_recipe(obj)
        return ses

    def __init__(
        self, path, stem="ai", progress=lambda msg: None, *, options=None, sidecar=None
    ):
        self.path = Path(path).resolve()
        self.stem = str(stem)
        progress("Opening " + self.path.name)
        self.x, self.s = dsp.load(self.path)
        self.key = separate.key(self.x, self.s)
        self.parts = {}
        self.separation = {}
        self.active_target = None
        if options is not None or sidecar is not None:
            self.stem = "multistem"
            if sidecar is not None:
                project, recipe = sidecar
                if recipe["key"] != self.key:
                    raise ValueError("The source recording has changed.")
                self.parts = routing.restore_sources(
                    project, recipe["sources"], self.x, self.s
                )
                self.separation = recipe["separation"]
                if (
                    not isinstance(self.separation, dict)
                    or self.separation.get("engine") not in stems.ENGINES
                    or self.separation.get("profile") not in (*stems.PROFILES, "manual")
                    or any(
                        not isinstance(self.separation.get(field), list)
                        or not all(
                            isinstance(item, str) for item in self.separation[field]
                        )
                        for field in ["devices", "models"]
                    )
                ):
                    raise ValueError("Invalid separation settings in this project.")
            else:
                self.parts, self.separation = stems.separate_mix(
                    self.x, self.s, options, progress
                )
            self.v = self.parts["vocals"]
        elif self.stem == "ai":
            self.v = separate.vocals(self.x, self.s, progress)
        elif self.stem == "solo":
            self.v = self.x
        else:
            self.v, s = dsp.load(self.stem)
            if s != self.s or self.v.shape != self.x.shape:
                raise ValueError(
                    "Use an aligned stem with exactly the mix length and sample rate."
                )
        self.voice_key = separate.key(self.v, self.s)
        progress("Detecting notes and measuring the stereo mix")
        self.source = meter(self.x, self.s)
        self.project = Project(
            self.path.stem, self.path, self.v.mean(1), self.s, segment(self.v, self.s)
        )
        self.ops = []
        self.declined = set()
        self.production = None
        self.source_notes = tuple(replace(b) for b in self.project.blobs)
        self.mastering = dict(master=True, target=-14.0, ceiling=-1.5)
        self.reviews = suggestions(self.x, self.v, self.s)
        t = np.argmax(np.max(abs(self.x), axis=1)) / self.s
        self.reviews.insert(
            0,
            (
                "Peak • " + str(self.source["peak"]) + " dBTP",
                t - 0.45,
                t + 0.45,
                "gain",
            ),
        )
        if self.key == separate.DEMO_INFO.get("key"):
            self.reviews[1:1] = separate.DEMO_INFO.get("bookmarks", [])
        self.reviews = [
            (name, max(0.0, float(a)), min(self.project.duration, float(b)), k)
            for name, a, b, k in self.reviews
        ]
        self.wave = np.array(dsp.waveform(self.x, self.s), dtype="f")
        self.undos = []
        self.redos = []
        self.current = self.snapshot()
        self.saved = None if options is not None else self.signature()
        self.saved_mastering = self.mastering.copy()
        self.invalidate()

    def snapshot(self):
        return (
            [replace(n) for n in self.project.blobs],
            copy.deepcopy(self.ops),
            frozenset(self.declined),
        )

    def signature(self, snapshot=None):
        notes, ops, declined = (
            snapshot
            if snapshot is not None
            else (self.project.blobs, self.ops, self.declined)
        )
        return (
            [
                (
                    b.id,
                    b.start_sample,
                    b.end_sample,
                    b.shift_semitones,
                    b.stretch_ratio,
                    b.shift_target,
                    b.stretch_target,
                )
                for b in notes
            ],
            json.dumps(ops, sort_keys=True),
            tuple(sorted(declined)),
        )

    @property
    def dirty(self):
        return self.signature() != self.saved or self.saved_mastering != self.mastering

    def invalidate(self):
        self.preview = None
        self.level = None

    def restore(self, snap):
        notes, ops, declined = snap
        self.declined = set(declined)
        self.project.blobs = [replace(n) for n in notes]
        self.ops = copy.deepcopy(ops)
        self.current = snap
        self.invalidate()

    def instructions(self):
        notes = []
        for b in self.project.blobs:
            if abs(b.shift_semitones) > 0.00001:
                notes.append(
                    dict(
                        a=b.start_time,
                        b=b.end_time,
                        kind="shift",
                        amount=b.shift_semitones,
                        **(
                            {"target": b.shift_target}
                            if b.shift_target is not None
                            else {}
                        ),
                    )
                )
            if abs(b.stretch_ratio - 1) > 0.00001:
                notes.append(
                    dict(
                        a=b.start_time,
                        b=b.end_time,
                        kind="stretch",
                        amount=b.stretched_duration - b.duration,
                        **(
                            {"target": b.stretch_target}
                            if b.stretch_target is not None
                            else {}
                        ),
                    )
                )
        return notes + self.ops

    def targeted(self, op):
        if self.parts and self.active_target is not None:
            return dict(op, target=copy.deepcopy(self.active_target))
        return op

    def capture_note_targets(self):
        if not self.parts:
            return
        before = {b.id: b for b in self.current[0]}
        for b in self.project.blobs:
            prev = before.get(b.id)
            if prev is None or b.shift_semitones != prev.shift_semitones:
                b.shift_target = (
                    copy.deepcopy(self.active_target) if b.shift_semitones else None
                )
            if prev is None or b.stretch_ratio != prev.stretch_ratio:
                b.stretch_target = (
                    copy.deepcopy(self.active_target) if b.stretch_ratio != 1 else None
                )

    def process(self, ops):
        if self.parts:
            return routing.process(self.parts, self.x, self.s, ops)
        if any("target" in op for op in ops):
            raise ValueError("Targeted edits require a multistem session.")
        return dsp.render(self.x, self.v, self.s, ops)

    def commit(self):
        # Selecting an existing note should preserve redo history and the rendered preview.
        if self.signature() == self.signature(self.current):
            return False
        try:
            ops = self.instructions()
            if self.parts:
                routing.split(ops, self.parts, self.s, len(self.x))
            else:
                if any("target" in op for op in ops):
                    raise ValueError("Open as stems to select individual sources.")
                dsp.validate(ops, self.s, len(self.x))
        except Exception:
            self.restore(self.current)
            raise
        self.undos = (self.undos + [self.current])[-45:]
        self.current = self.snapshot()
        self.redos = []
        self.invalidate()
        return True

    def undo(self, redo=False):
        src, dest = (self.redos, self.undos) if redo else (self.undos, self.redos)
        if src:
            dest.append(self.current)
            self.restore(src.pop())

    def render(self):
        if self.preview is None:
            l = self.instructions()
            y = self.process(l) if l else self.x
            m = meter(y, self.s) if l else self.source
            self.preview = y
            self.level = m
        return self.preview

    def timeline(self):
        return timeline_for(self.instructions(), self.s)

    def audition_stems(self, names, edited=True):
        if not self.parts or not isinstance(names, list):
            raise ValueError("Select stems.")
        data = routing.process(
            self.parts, self.x, self.s, self.instructions() if edited else [], names
        )
        return data, 0.96 / max(1, float(np.max(np.abs(data))))

    def audition(self, mode):
        if mode in ("A", "B"):
            y = self.render()
            target = min(
                self.level["lufs"] - max(0, self.level["peak"] + 0.4),
                self.source["lufs"] - max(0, self.source["peak"] + 0.4),
            )
            x, m = (y, self.level) if mode == "B" else (self.x, self.source)
            return x, dsp.amp(target - m["lufs"])
        x = self.v if mode == "Vocals" else self.x - self.v
        return x, 0.96 / max(1, float(np.max(np.abs(x))))

    def export(self, path, ceiling=-1.5, target=-14, master=True):
        path = Path(path).resolve()
        if path.suffix.lower() not in [".flac", ".wav"]:
            raise ValueError("Use .wav or .flac")
        if path.exists():
            raise FileExistsError(
                "Choose an unused filename. Existing files are never replaced."
            )
        y = self.render()
        db = (
            min(target - self.level["lufs"], ceiling - self.level["peak"] - 0.1)
            if master
            else 0.0
        )
        if not master and np.max(abs(y)) >= 1:
            raise ValueError(
                "This raw edit would clip. Enable mastering or lower the mix gain."
            )
        with tempfile.TemporaryDirectory(dir=path.parent) as d:
            temp = Path(d) / ("output" + path.suffix)
            for _ in range(3):
                sf.write(temp, y * dsp.amp(db), self.s, subtype="PCM_24")
                check = dsp.stats(temp)
                if not master or check["peak"] <= ceiling:
                    break
                db -= check["peak"] - ceiling + 0.15
            else:
                raise ValueError("True peak verification failed")
            if sf.info(temp).frames != len(y):
                raise ValueError("Unexpected export length")
            # On Windows rename cannot silently clobber a concurrent export.
            if path.exists():
                raise FileExistsError("Destination exists")
            temp.rename(path)
        return check

    def save(self, path):
        path = Path(path)
        if path.suffix.lower() != ".ovp":
            raise ValueError("Use an .ovp project file")
        obj = dict(
            version=3 if self.parts else 2,
            declined=sorted(self.declined),
            mastering=self.mastering,
            key=self.key,
            stem=self.stem,
            voice_key=self.voice_key,
            source=str(self.path),
            ops=self.ops,
            notes=[
                dict(
                    id=b.id,
                    start=b.start_sample,
                    end=b.end_sample,
                    f=b.original_f0.tolist(),
                    amp=b.amplitude_envelope.tolist(),
                    shift=b.shift_semitones,
                    ratio=b.stretch_ratio,
                    **(
                        dict(
                            shift_target=b.shift_target, stretch_target=b.stretch_target
                        )
                        if self.parts
                        else {}
                    ),
                )
                for b in self.project.blobs
            ],
        )
        if self.parts:
            obj["sources"] = routing.save_sources(path, self.parts, self.s)
            obj["separation"] = self.separation
            obj["active_target"] = self.active_target
        with tempfile.TemporaryDirectory(dir=path.parent) as d:
            p = Path(d) / "save"
            p.write_text(json.dumps(obj, allow_nan=False), encoding="utf8")
            p.replace(path)
        self.saved = self.signature()
        self.saved_mastering = self.mastering.copy()

    def apply_recipe(self, obj):
        if obj["key"] != self.key:
            raise ValueError("Session belongs to a different mix.")
        if obj.get("version") == 1:
            if obj["stem"] != ("mdx" if self.stem == "ai" else Path(self.stem).name):
                raise ValueError("Load matching vocal stem first.")
            self.ops = copy.deepcopy(obj["ops"])
            self.commit()
            return
        if (
            obj.get("version") != (3 if self.parts else 2)
            or obj["voice_key"] != self.voice_key
        ):
            raise ValueError("Session version or vocal file mismatch.")
        if self.parts:
            routing.destinations(
                {"target": obj.get("active_target"), "kind": "gain"}, self.parts
            )
            self.active_target = copy.deepcopy(obj.get("active_target"))
        settings = obj.get("mastering", self.mastering)
        if not (
            isinstance(settings.get("master"), bool)
            and -30 <= settings["target"] <= -8
            and -6 <= settings["ceiling"] <= -0.3
        ):
            raise ValueError("Invalid mastering settings")
        notes = []
        for n in obj["notes"]:
            b = NoteBlob(
                n["id"],
                n["start"],
                n["end"],
                self.s,
                np.array(n["f"]),
                np.array(n["amp"]),
                n["shift"],
                n["ratio"],
            )
            if not (
                0 <= b.start_sample < b.end_sample <= len(self.x)
                and b.duration >= 0.055
                and 0.68 <= b.stretch_ratio <= 1.5
                and abs(b.shift_semitones) <= 6
                and len(b.original_f0)
                and np.all((b.original_f0 > 0) & (b.original_f0 < 2000))
            ):
                raise ValueError("Invalid note data")
            if self.parts:
                b.shift_target = n.get("shift_target")
                b.stretch_target = n.get("stretch_target")
                for target in (b.shift_target, b.stretch_target):
                    routing.destinations(
                        {"target": target, "kind": "shift"}, self.parts
                    )
            notes.append(b)
        if len({b.id for b in notes}) != len(notes) or any(
            b.start_sample < a.end_sample for a, b in zip(notes, notes[1:])
        ):
            raise ValueError("Overlapping notes or duplicate IDs")
        declined = obj.get("declined", [])
        if not isinstance(declined, list) or not all(
            isinstance(key, str) and len(key) == 20 for key in declined
        ):
            raise ValueError("Invalid review decisions")
        self.declined = set(declined)
        self.project.blobs = notes
        self.ops = obj["ops"]
        self.commit()
        self.mastering = dict(settings)
        self.saved = self.signature()
        self.saved_mastering = self.mastering.copy()
        self.undos.clear()


def map_time(sample, timeline, reverse=False):
    offset = 0
    for a, b, d in timeline:
        t = sample - offset if reverse else sample
        if t < a:
            break
        width = b - a
        if reverse and t < b + d:
            return a + round((t - a) * width / (width + d))
        if not reverse and (t < b or (t == a and a == b)):
            return t + offset + (round((t - a) * d / width) if width else 0)
        offset += d
    return sample - offset if reverse else sample + offset


def timeline_for(ops, s):
    return sorted(
        (
            round(o["a"] * s),
            round(o["b"] * s) if o["kind"] == "stretch" else round(o["a"] * s),
            round(o["amount"] * s),
        )
        for o in ops
        if o["kind"] in ("pause", "stretch") and o.get("target") in (None, "mix")
    )
