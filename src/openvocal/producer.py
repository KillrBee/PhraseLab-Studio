"""Local production review. Learn from the recording and keep proposals outside its edit list."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import json

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from . import audio_engine as dsp
from .session import map_time, timeline_for


@dataclass(frozen=True)
class Suggestion:
    title: str
    evidence: str
    listen: str
    op: dict
    category: str = "Balance"
    location: str = ""

    @property
    def id(self):
        # Source coordinates and action identify the proposal independently of the chosen amount.
        payload = f"p1/{self.op['kind']}/{self.op['a']:.4f}/{self.op['b']:.4f}"
        return hashlib.sha256(payload.encode()).hexdigest()[:20]

    def trial(self, strength=100):
        if not 25 <= strength <= 150:
            raise ValueError("Use 25% to 150% of the recommendation.")
        field = "strength" if self.op["kind"] == "tune" else "amount"
        return dict(
            self.op,
            **{field: round(float(self.op[field]) * strength / 100, 4)},
            proposal=self.id,
            weight=int(strength),
        )

    def state(self, session):
        if any(o.get("proposal") == self.id for o in session.ops):
            return "Accepted"
        return "Rejected" if self.id in session.declined else "Pending"

    def context(self, session):
        return (
            max(0, self.op["a"] - 2.25),
            min(session.project.duration, self.op["b"] + 2.45),
        )


def describe(op):
    k = op["kind"]
    amt = op["amount"]
    if k == "duck":
        return f"Backing   {amt:+.2f} dB"
    if k == "voicelevel":
        return f"Vocal   {amt:+.2f} dB"
    if k == "deess":
        return f"Vocal highs   {amt:+.2f} dB"
    if k == "stretch":
        return f"Stereo stretch   {amt * 1000:+.0f} ms"
    if k == "tune":
        from . import NoteBlob

        note = NoteBlob.midi_to_note_name
        return f"{note(int(amt))} to {note(int(op['endPitch']))}   /   {op['strength']:.1f}% pull"
    if k == "air":
        return f"Stereo reverb   {amt:.1f}%"
    raise ValueError("Unknown proposal")


def _db(power):
    return 10 * np.log10(np.maximum(power, 1e-12))


def _frames(x, s, n, band=None):
    # Bound memory on long stereo sessions. Keep filter history across chunks.
    h = None
    if band:
        h = signal.butter(2, band, btype="bandpass", fs=s, output="sos").astype("f")
        zi = np.zeros((len(h), 2, 2), "f")
    count = len(x) // n
    out = np.zeros(count)
    for a in range(0, count, 512):
        z = x[a * n : min(a + 512, count) * n]
        if h is not None:
            z, zi = signal.sosfilt(h, z, axis=0, zi=zi)
        out[a : a + 512] = (z * z).reshape(-1, n * 2).mean(1)
    return _db(out)


def _average(db, n):
    return _db(uniform_filter1d(10 ** (db / 10), n, mode="nearest"))


def _learn(features, active):
    """Outlier percentile within voiced windows, never a probability of a mistake."""
    from sklearn.ensemble import IsolationForest

    data = features[active]
    forest = IsolationForest(
        n_estimators=96, max_samples=min(256, len(data)), random_state=39, n_jobs=1
    )
    forest.fit(data)
    score = -forest.score_samples(features)
    return np.searchsorted(np.sort(score[active]), score, side="left") / len(data)


def _context(key):
    path = Path(__file__).with_name("cues.json")
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8-sig")).get(key, [])


def analyse(session, progress=lambda msg: None):
    """Scan the unedited sources, preserving candidate IDs across commits and reopens."""
    s = session.s
    n = round(0.05 * s)
    dt = n / s
    x, v = session.x, session.v
    if len(x) < 4 * s:
        return []
    progress("Measuring separated vocals, backing and consonants")
    back = x - v
    V = _frames(v, s, n)
    B = _frames(back, s, n)
    X = _frames(x, s, n)
    P = _frames(v, s, n, (1300, 4500))
    Q = _frames(back, s, n, (1300, 4500))
    H = _frames(v, s, n, (5400, min(10500, s * 0.45)))
    del back
    t = (np.arange(len(V)) + 0.5) * dt
    normal = max(-52, float(np.percentile(V, 90)) - 14)
    active = V > normal
    if active.sum() < 40 or V.max() < -55:
        return []
    voice = _average(V, 13)
    band = _average(P, 13)
    rival = _average(Q, 13)
    level = _average(B, 13)
    presence = band - rival
    local = _average(V, 81)
    score = H - V
    progress("Learning which moments stand out in this recording")
    features = np.column_stack(
        [
            V,
            voice - local,
            np.clip(B - V, -42, 25),
            P - V,
            score,
            H,
            np.clip(presence, -23, 36),
            voice - B.clip(-65, 0),
            X - _average(X, 21),
            V - voice,
        ]
    )
    weight = _learn(features, active)
    cues = _context(session.key)
    result = []

    def add(title, why, listen, kind, a, b, value, group, **kw):
        a, b = round(max(0, float(a)), 4), round(min(float(b), len(x) / s), 4)
        if b - a < 0.06:
            return
        op = dict(kind=kind, a=a, b=b, amount=float(value), **kw)
        dsp.validate([op], s, len(x))
        at = (a + b) * 0.5
        cue = next(
            ((name, tip) for start, end, name, tip in cues if start <= at < end), None
        )
        result.append(
            Suggestion(
                title,
                why,
                listen if not cue else cue[1] + " " + listen,
                op,
                group,
                cue[0] if cue else "",
            )
        )

    def picks(valid, merit, limit, apart=14):
        keep = (t > 0.45) & (t < t[-1] - 0.45) & valid
        for _ in range(limit):
            if not keep.any():
                break
            i = int(np.argmax(np.where(keep, merit, -np.inf)))
            yield i
            keep &= abs(t - t[i]) >= apart

    # Reduce a competitor only where both stems carry energy in the speech band.
    overlap = (level - voice) * 0.42 - presence * 0.58
    usual = np.percentile(overlap[active], 65)
    valid = (
        active
        & (voice > normal + 3)
        & (band > normal - 6)
        & (rival > -47)
        & (presence < 2)
        & (level > voice - 1.5)
    )
    valid &= (overlap > max(0.25, usual + 1)) & (
        uniform_filter1d(active.astype(float), 13) > 0.65
    )
    # When lyric landmarks are available, reserve room for two active word sequences.
    words = np.zeros(len(t), dtype=bool)
    for start, end, *_ in cues:
        if end - start <= 4:
            words |= (t >= start + 0.18) & (t <= end - 0.18)
    lead = list(
        picks(
            valid & words & (uniform_filter1d(active.astype(float), 13) > 0.80),
            overlap + weight * 4,
            2,
            22,
        )
    )
    for i in lead:
        valid &= abs(t - t[i]) > 20
    for i in lead + list(picks(valid, overlap + weight * 4, 3 - len(lead), 22)):
        amt = -float(np.clip(round((1 + overlap[i] * 0.12) * 4) / 4, 1, 2.5))
        add(
            "Clear room for the vocal",
            f"Over 650 ms, the backing measures {level[i] - voice[i]:+.1f} dB relative to the voice. In the 1.3 to 4.5 kHz band the difference is {-presence[i]:+.1f} dB.",
            "Check that the words emerge without a noticeable dip in the groove. A separated choir can register as lead.",
            "duck",
            t[i] - 0.52,
            t[i] + 0.55,
            amt,
            "Balance",
        )

    # Use relative brightness and absolute energy together so noise in silence is ignored.
    hi90 = np.percentile(H[active], 90)
    high = active & (H > hi90 + 2.5) & (score > -5) & (H > normal - 2)
    for i in picks(high, H + 0.38 * score + 3 * weight, 2, 32):
        if any(abs(t[i] - (r.op["a"] + r.op["b"]) / 2) < 1.2 for r in result):
            continue
        a = b = i
        while a > 0 and i - a < 3 and H[a - 1] > H[i] - 9:
            a -= 1
        while b + 1 < len(H) and b - i < 3 and H[b + 1] > H[i] - 9:
            b += 1
        add(
            "Soften one consonant",
            f"The upper vocal band peaks {H[i] - hi90:.1f} dB above its 90th percentile over active vocal frames. The proposed cut is confined to this burst.",
            "Keep the leading edge of the word. Reject it if the consonant loses definition.",
            "deess",
            t[a] - 0.067,
            t[b] + 0.067,
            -float(np.clip(round((H[i] - hi90) * 0.45, 1), 1.5, 3.5)),
            "Detail",
        )

    # Stretch the low-energy interval itself so the room tone continues.
    q = _average(X, 3)
    lo = np.minimum(np.roll(voice, 6), np.roll(voice, -6))
    drop = lo - q
    in_gap = (
        (drop > 9)
        & (q < -30)
        & (V < normal - 5)
        & (lo > normal + 1)
        & (np.roll(V, 5) > normal)
        & (np.roll(V, -5) > normal)
    )
    for i in picks(in_gap, drop + weight * 2, 1):
        a, b = i, i
        while a > 0 and i - a < 3 and V[a - 1] < normal - 2:
            a -= 1
        while b + 1 < len(V) and b - i < 3 and V[b + 1] < normal - 2:
            b += 1
        if b - a < 2:
            continue
        extra = round(min(0.095, (b - a + 1) * dt * 0.30), 3)
        add(
            "Let the line land",
            f"The mix drops {drop[i]:.1f} dB below the quieter of the two neighboring vocal windows. This gap contains about {(b - a + 1) * dt * 1000:.0f} ms of low vocal energy.",
            "Both channels stretch together. Check the next attack against the beat. Everything after this moves later.",
            "stretch",
            a * dt,
            (b + 1) * dt,
            extra,
            "Timing",
        )

    # Contrast with a local baseline, requiring several contiguous frames of vocal activity.
    difference = local - voice
    valid = (
        active
        & (voice > normal + 1)
        & (difference > 3.5)
        & (band > voice - 13)
        & (level < voice - 1)
        & (uniform_filter1d(active.astype(float), 13) > 0.74)
    )
    for i in picks(valid, difference + weight * 2, 1):
        if any(abs(t[i] - (r.op["a"] + r.op["b"]) / 2) < 1.4 for r in result):
            continue
        add(
            "Recover a quiet phrase",
            f"The vocal sits {difference[i]:.1f} dB below its surrounding four-second average.",
            "Check whether the syllables become easier to follow. Keep the original if the quieter delivery is the point.",
            "voicelevel",
            t[i] - 0.45,
            t[i] + 0.45,
            min(2, round(difference[i] * 0.28, 1)),
            "Balance",
        )

    # A creative alternative only. Stable notes are not pitch mistakes.
    held = []
    for note in session.source_notes:
        if note.duration < 1.1 or note.duration > 3.5:
            continue
        pitches = 69 + 12 * np.log2(np.array(note.original_f0) / 440)
        p = round(float(np.median(pitches)))
        mid = np.flatnonzero((t >= note.start_time) & (t < note.end_time))
        if (
            not len(mid)
            or not 40 <= p <= 80
            or np.quantile(abs(pitches - p), 0.8) > 0.28
        ):
            continue
        gap = np.median(V[mid] - B[mid])
        if gap > 5 and np.median(V[mid]) > normal - 1:
            held.append((note.duration + weight[mid].mean() * 0.3, note, p, gap))
    if held:
        _, note, p, gap = max(held, key=lambda r: r[0])
        add(
            "Try a falling release",
            f"A {note.duration:.2f} s pitch is already stable. The vocal stem leads the backing by a median {gap:.1f} dB here. This is an expressive option.",
            "Listen for a slight fall at the end of the hold. Reject any instrumental bleed or artificial wobble.",
            "tune",
            note.end_time - min(1.15, note.duration * 0.65),
            note.end_time,
            p,
            "Expression",
            endPitch=p - 1,
            strength=35,
        )

    # Look for a clean phrase ending with at least 0.65 s free of foreground sound.
    releases = []
    for i in range(15, len(V) - 15):
        if V[i] < normal or max(V[i + 2 : i + 15]) > normal - 11:
            continue
        phrase = slice(i - 11, i + 1)
        if np.mean(active[phrase]) < 0.58 or np.median((V - B)[phrase]) < 10:
            continue
        if any(abs(t[i] - (r.op["a"] + r.op["b"]) / 2) < 2.0 for r in result):
            continue
        quiet = _db(np.mean(10 ** (X[i + 2 : i + 15] / 10)))
        if quiet > -30:
            continue
        releases.append((float(voice[i] - quiet + weight[i] * 3), i, quiet))
    if releases:
        _, i, quiet = max(releases)
        add(
            "Let the room answer",
            f"The voice drops away for at least 650 ms. The mix averages {quiet:.1f} dBFS in that space. A little reverb can emphasize the distance.",
            "Compare the tail with the intimacy of the dry voice. Leave it dry if silence carries more weight.",
            "air",
            t[i] - 0.59,
            t[i] + 0.06,
            24,
            "Expression",
        )

    return sorted(result, key=lambda r: r.op["a"])


def conflicts(session, item):
    op = item.op
    for other in session.instructions():
        if other.get("proposal") == item.id:
            continue
        if op["a"] < other["b"] and op["b"] > other["a"]:
            if op["kind"] == "stretch" and other["kind"] in ("pause", "stretch"):
                if other["kind"] == "pause" and other["a"] < op["a"]:
                    continue
                return "This overlaps a timing edit. Remove that edit before trying this stretch."
            if op["kind"] == other["kind"] or (
                op["kind"] == "tune"
                and other["kind"] in ("shift", "snap", "modulation")
            ):
                return "This overlaps a similar edit. Check B for overprocessing."
    return ""


def decide(session, item, choice, weight=100):
    """One undo step even for replacing a decision. Never flatten the audio."""
    if choice not in ("Pending", "Accepted", "Rejected"):
        raise ValueError("Unknown review state")
    if item.state(session) == choice:
        return False
    new = [op for op in session.ops if op.get("proposal") != item.id]
    if choice == "Accepted":
        new.append(session.targeted(item.trial(weight)))
    session.ops = new
    session.declined.discard(item.id)
    if choice == "Rejected":
        session.declined.add(item.id)
    return session.commit()


@dataclass
class Comparison:
    a: np.ndarray
    b: np.ndarray
    before: list
    after: list
    region: tuple
    gain: float
    rate: int

    def start(self, player, side, at):
        data, plan = (self.a, self.before) if side == "A" else (self.b, self.after)
        if player.stream and player.loop and player.sample_rate == self.rate:
            player.switch_loop(data, self.gain, self.region, plan)
        else:
            player.start(data, self.rate, self.gain, at, self.region, plan)


def compare(session, item, weight=100):
    """Use the export renderer. Only the selected proposal may differ between A and B."""
    edits = session.instructions()
    left = [op for op in edits if op.get("proposal") != item.id]
    right = (
        edits
        if len(left) != len(edits)
        else edits + [session.targeted(item.trial(weight))]
    )
    region = item.context(session)

    def prepare(ops):
        data = session.x
        if ops:
            if ops == edits and session.preview is not None:
                data = session.preview
            else:
                data = session.process(ops)
        plan = timeline_for(ops, session.s)
        a, b = [map_time(round(t * session.s), plan) for t in region]
        if not 0 <= a < b <= len(data):
            raise ValueError("Invalid playback range.")
        return data, plan, float(np.max(np.abs(data[a:b])))

    a, leftmap, p = prepare(left)
    b, rightmap, q = prepare(right)
    if a.shape == b.shape and np.array_equal(a, b):
        raise ValueError(
            "The edit would have no effect. Leave it out or choose another suggestion."
        )
    # One fixed level protects headroom while retaining small gain differences.
    return Comparison(a, b, leftmap, rightmap, region, 0.9 / max(1, p, q), session.s)
