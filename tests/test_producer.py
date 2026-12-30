"""Regression tests for keep/reject isolation and track-dependent recommendations."""

import json
import numpy as np
import pytest
import soundfile as sf

from openvocal import producer
from openvocal.session import Session, map_time
from openvocal import audio_engine as dsp


@pytest.fixture
def voice(tmp_path):
    rate = 24000
    t = np.arange(9 * rate) / rate
    # A steady synthetic voiced tone, a brief high band burst and an isolated loud competitor.
    body = 0.09 * np.sin(2 * np.pi * 220 * t) + 0.055 * np.sin(2 * np.pi * 1800 * t)
    high = 0.225 * np.sin(2 * np.pi * 6800 * t) * ((t > 2.9) & (t < 3.12))
    lead = body + high
    backing = 0.19 * np.sin(2 * np.pi * 1900 * t) * ((t > 6) & (t < 7.4))
    mix, stem = tmp_path / "mix.wav", tmp_path / "voice.wav"
    sf.write(mix, lead + backing, rate)
    sf.write(stem, lead, rate)
    return Session(mix, stem)


def suggestion(kind="voicelevel", amt=1.2, a=2, b=3):
    return producer.Suggestion("Test", "", "", dict(kind=kind, amount=amt, a=a, b=b))


def test_model_finds_inserted_events(voice):
    rs = producer.analyse(voice)
    assert len(rs) >= 2
    assert any(
        r.op["kind"] == "deess" and r.op["a"] < 3.12 and r.op["b"] > 2.9 for r in rs
    )
    assert any(r.op["kind"] == "duck" and r.op["a"] < 7.4 and r.op["b"] > 6 for r in rs)
    assert not voice.dirty and not voice.instructions()
    assert rs == producer.analyse(voice)


def test_no_suggestion_for_silence(tmp_path):
    src = tmp_path / "quiet.wav"
    sf.write(src, np.zeros(96000), 16000)
    assert not producer.analyse(Session(src, "solo"))


def test_decline_isolated_and_undo(voice, tmp_path):
    a, b = suggestion(), suggestion("gain", -1, 4, 5)
    original = voice.signature()
    assert producer.decide(voice, a, "Rejected")
    assert voice.dirty and voice.render() is voice.x and not voice.instructions()
    assert a.state(voice) == "Rejected" and b.state(voice) == "Pending"
    voice.undo()
    assert voice.signature() == original
    voice.undo(True)
    producer.decide(voice, b, "Accepted", 75)
    assert not producer.decide(voice, b, "Accepted")
    assert len(voice.ops) == 1
    p = tmp_path / "recall.ovp"
    voice.save(p)
    again = Session(voice.path, voice.stem)
    again.apply_recipe(json.loads(p.read_text()))
    assert not again.dirty and again.signature() == voice.signature()
    assert a.state(again) == "Rejected" and b.state(again) == "Accepted"
    producer.decide(again, a, "Pending")
    assert b.state(again) == "Accepted"
    producer.decide(again, b, "Rejected")
    assert not again.ops and b.state(again) == "Rejected"
    again.undo()
    assert b.state(again) == "Accepted"


def test_exactly_one_difference(voice):
    first = suggestion("stretch", 0.12, 0.3, 1.3)
    producer.decide(voice, first, "Accepted")
    second = suggestion()
    previous = voice.render()
    test = producer.compare(voice, second, 75)
    assert test.a is previous
    assert np.array_equal(voice.render(), previous)
    assert len(voice.ops) == 1
    start = map_time(round(2 * voice.s), test.before)
    stop = map_time(round(3 * voice.s), test.after)
    assert np.array_equal(test.a[:start], test.b[:start])
    assert np.array_equal(test.a[stop:], test.b[stop:])
    assert not np.array_equal(test.a[start:stop], test.b[start:stop])
    producer.decide(voice, second, "Accepted", 75)
    assert np.array_equal(test.b, voice.render())
    check = producer.compare(voice, second)
    assert np.array_equal(check.b, test.b) and np.array_equal(check.a, test.a)
    producer.decide(voice, second, "Pending")
    assert len(voice.ops) == 1 and first.state(voice) == "Accepted"


def test_overlap_failure_is_atomic(voice):
    a, b = suggestion("stretch", 0.1), suggestion("stretch", 0.08, 2.5, 3.5)
    producer.decide(voice, a, "Accepted")
    producer.decide(voice, b, "Rejected")
    before = voice.signature()
    assert producer.conflicts(voice, b)
    with pytest.raises(ValueError):
        producer.compare(voice, b)
    with pytest.raises(ValueError):
        producer.decide(voice, b, "Accepted")
    assert before == voice.signature() and b.state(voice) == "Rejected"


def test_high_band_cut(voice):
    item = suggestion("deess", -3.5, 2.8, 3.2)
    ab = producer.compare(voice, item)

    def tone(x, hz):
        y = x[int(2.95 * voice.s) : int(3.05 * voice.s), 0]
        return np.abs(np.fft.rfft(y))[round(hz * len(y) / voice.s)]

    assert 20 * np.log10(tone(ab.b, 6800) / tone(ab.a, 6800)) < -2.6
    assert abs(20 * np.log10(tone(ab.b, 220) / tone(ab.a, 220))) < 0.01
    with pytest.raises(ValueError):
        dsp.validate([dict(item.op, amount=4)], voice.s, len(voice.x))


def test_legacy_session(voice, tmp_path):
    dst = tmp_path / "v02.ovp"
    voice.save(dst)
    obj = json.loads(dst.read_text())
    del obj["declined"]
    restored = Session(voice.path, voice.stem)
    restored.apply_recipe(obj)
    assert not restored.dirty and not restored.declined


def test_live_switch_maps_added_time_and_crossfades():
    from openvocal.playback import Player

    player = Player()
    player.sample_rate = 48000
    player.audio = np.ones((48000, 2), "f") * 0.1
    player.cursor = 30000
    player.loop = (0, 48000)
    player.gain = 1
    new = np.ones((48960, 2), "f") * 0.3
    player.switch_loop(new, 1, (0, 1), [(9000, 12000, 960)])
    out = np.empty((118, 2), "f")
    player.fill(out, len(out), None, None)
    assert player.cursor == 30000 + 960 + 118
    assert player.position == pytest.approx((30000 + 118) / 48000)
    assert out[0, 0] == pytest.approx(0.1)
    assert out[-1, 1] == pytest.approx(0.3)
    assert np.diff(out[:, 0]).min() > 0
