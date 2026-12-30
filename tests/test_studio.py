"""Headless tests of DSP, non-destructive sessions and source time mapping."""

import numpy as np
import pytest
import soundfile as sf

from openvocal import audio_engine as dsp
from openvocal.playback import Player
from openvocal.session import Session, map_time


@pytest.fixture
def solo(tmp_path):
    sr = 48000
    t = np.arange(sr * 2) / sr
    a = 0.24 * np.sin(2 * np.pi * 220 * t)
    p = tmp_path / "voice.wav"
    sf.write(p, np.stack([a, a], axis=1), sr)
    return Session(p, "solo")


def test_shift_and_glide(solo):
    f = solo.s
    x = solo.x
    y = dsp.render(x, x, f, [dict(a=0.25, b=1.75, kind="shift", amount=2)])
    assert np.array_equal(x[:12000], y[:12000])
    assert np.median(dsp.contour(y[24000:72000], f)[1]) == pytest.approx(59, abs=0.12)
    z = dsp.render(
        x,
        x,
        f,
        [dict(a=0.25, b=1.75, kind="tune", amount=59, endPitch=55, strength=100)],
    )
    assert (
        np.median(dsp.contour(z[18000:29000], f)[1])
        > np.median(dsp.contour(z[67000:78000], f)[1]) + 1.5
    )


def test_locks_and_history(solo, tmp_path):
    p = solo.project.blobs[0]
    p.shift_semitones = 1.25
    solo.commit()
    solo.ops.append(dict(kind="pause", a=0.4, b=0.9, amount=0.2))
    solo.commit()
    solo.undo()
    assert not solo.ops
    solo.undo()
    assert solo.project.blobs[0].shift_semitones == 0
    solo.undo(True)
    solo.undo(True)
    assert solo.ops
    solo.save(tmp_path / "session.ovp")
    assert not solo.dirty
    with pytest.raises(FileExistsError):
        solo.export(solo.path)
    with pytest.raises(ValueError):
        solo.save(solo.path)
    solo.ops.append(dict(kind="stretch", a=0.25, b=0.8, amount=0.1))
    with pytest.raises(ValueError):
        solo.commit()
    assert len(solo.ops) == 1


def test_time(solo):
    solo.ops = [
        dict(kind="pause", a=0.1, b=0.3, amount=0.1),
        dict(kind="stretch", a=0.6, b=1.4, amount=0.12),
    ]
    solo.commit()
    z = solo.render()
    assert len(z) == round(solo.s * 2.22)
    assert np.max(abs(z[4800:9600])) == 0
    assert np.array_equal(z[-20000:], solo.x[-20000:])
    timeline = solo.timeline()
    for n in (0, 4800, 14000, 30000, 41321, 90000):
        assert abs(map_time(map_time(n, timeline), timeline, True) - n) <= 1
    assert map_time(6000, timeline, True) == 4800


def test_loop():
    p = Player()
    p.loop = (1, 4)
    p.cursor = 1
    p.audio = np.arange(12, dtype="f").reshape(6, 2)
    p.gain = 0.5
    out = np.zeros_like(p.audio)
    p.fill(out, 6, None, None)
    np.testing.assert_equal(out, np.tile(p.audio[1:4] * 0.5, (2, 1)))


@pytest.mark.parametrize(
    "kind", ["modulation", "voicelevel", "drive", "air", "soft", "duck", "gain", "snap"]
)
def test_phrase_controls(solo, kind):
    v = solo.x * 0.75
    y = dsp.render(
        solo.x,
        v,
        solo.s,
        [
            dict(
                kind=kind,
                a=0.3,
                b=1.0,
                amount=-1.5 if kind in ["voicelevel", "gain", "duck"] else 65,
            )
        ],
    )
    assert np.isfinite(y).all() and np.array_equal(y[:12000], solo.x[:12000])
    if kind != "air":
        assert np.array_equal(y[48000:], solo.x[48000:])
    assert not np.array_equal(y, solo.x)


def test_offset_and_guide(solo, tmp_path):
    from openvocal.midi import write_guide

    p = tmp_path / "test.mid"
    write_guide(solo, p)
    assert p.read_bytes()[:4] == b"MThd"
    assert p.read_bytes()[-3:] == bytes.fromhex("ff 2f 00")
    v = np.zeros_like(solo.x)
    v[15000:24000] = solo.x[15000:24000]
    x = v + solo.x
    moved = dsp.render(x, v, 48000, [dict(a=0.25, b=0.55, amount=0.10, kind="offset")])
    assert np.max(np.abs(moved - (solo.x + np.roll(v, 4800, axis=0)))) < 1e-6


def test_preserve_master_settings(solo, tmp_path):
    import json

    p = tmp_path / "settings.ovp"
    solo.mastering.update(target=-17.2, ceiling=-1.8, master=False)
    assert solo.dirty
    solo.save(p)
    assert not solo.dirty
    other = Session(solo.path, "solo")
    other.apply_recipe(json.loads(p.read_text()))
    assert not other.dirty and other.mastering == solo.mastering
    with pytest.raises(ValueError):
        other.apply_recipe(
            dict(
                json.loads(p.read_text()),
                mastering=dict(target=-45, ceiling=0, master=False),
            )
        )


def test_neutral_controls_are_transparent(solo):
    ops = [
        dict(a=0.2, b=1.2, kind="modulation", amount=100),
        dict(a=0.3, b=1.2, kind="tune", amount=60, endPitch=55, strength=0),
        dict(a=0.2, b=1.2, kind="snap", amount=0),
        dict(a=0.2, b=1.2, kind="stretch", amount=0),
    ]
    assert np.array_equal(dsp.render(solo.x, solo.x, solo.s, ops), solo.x)


def test_selecting_notes_keeps_redo(solo):
    solo.project.blobs[0].shift_semitones = 1
    assert solo.commit()
    solo.undo()
    audio = solo.render()
    solo.project.blobs[0].select()
    assert not solo.commit()
    assert solo.preview is audio
    solo.undo(True)
    assert solo.instructions()[0]["amount"] == 1
