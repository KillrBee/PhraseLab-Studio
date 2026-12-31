"""Selections, edits, pre-bus export, and project reopen with no model requests."""

import os
import shutil
import numpy as np
import pytest
import soundfile as sf
from openvocal import routing, stems, producer, session
from openvocal.audio_engine import amp

RATE = 22050


def tone(f):
    mono = np.sin(2 * np.pi * f * np.arange(2 * RATE) / RATE)
    return np.column_stack((mono * 0.09, mono * 0.08)).astype("f")


@pytest.fixture()
def ses(tmp_path, monkeypatch):
    bank = {k: tone(f) for k, f in zip(stems.SIX, (220, 83, 113, 330, 440, 605))}
    path = tmp_path / "src.wav"
    sf.write(path, sum(bank.values()), RATE, subtype="FLOAT")
    meta = dict(
        engine="max", profile="manual", devices=["cpu"], models=["six"], allocation={}
    )
    monkeypatch.setattr(stems, "separate_mix", lambda *a: (bank, meta))
    monkeypatch.setattr(session, "meter", lambda x, s: dict(peak=-5, lufs=-20, lra=3))
    return session.Session(path, options=stems.Options())


def level(**kw):
    return dict(a=0.2, b=1.5, kind="gain", amount=-4, **kw)


@pytest.mark.parametrize("target", [["guitar"], ["drums", "bass"], "mix", None])
def test_scope_and_undo(ses, target):
    np.testing.assert_array_equal(ses.render(), ses.x)
    ses.active_target = target
    ses.ops.append(ses.targeted(level()))
    assert ses.commit()
    ses.active_target = ["piano"]
    expected = (
        ses.x if not isinstance(target, list) else sum(ses.parts[k] for k in target)
    )
    region = slice(RATE // 2, RATE)
    np.testing.assert_allclose(
        ses.render()[region], (ses.x + expected * (amp(-4) - 1))[region], atol=2e-7
    )
    np.testing.assert_array_equal(ses.render()[:3000], ses.x[:3000])
    ses.undo()
    np.testing.assert_array_equal(ses.render(), ses.x)
    ses.undo(True)
    assert len(ses.ops) == 1


def test_master_applied_once_after_group(ses):
    local = level(target=["piano", "bass"])
    bus = level(target="mix")
    y = ses.process([bus, local])
    region = slice(RATE // 2, RATE)
    np.testing.assert_allclose(
        y[region], ses.process([local])[region] * amp(-4), atol=2e-7
    )
    ses.ops = [bus, local]
    np.testing.assert_array_equal(
        ses.audition_stems(["guitar"])[0], ses.parts["guitar"]
    )
    np.testing.assert_allclose(
        ses.audition_stems(["bass"])[0][region],
        ses.parts["bass"][region] * amp(-4),
        atol=1e-7,
    )


@pytest.mark.parametrize("target", [[], ["missing"], ["bass", "bass"], "guitar"])
def test_invalid_target_rollback(ses, target):
    ses.ops.append(level(target=target))
    with pytest.raises(ValueError):
        ses.commit()
    assert ses.ops == []


def test_time_stays_local_and_exports_aligned(ses, tmp_path):
    ses.ops = [dict(kind="pause", a=0.55, b=0.9, amount=0.25, target=["piano"])]
    ses.commit()
    out = routing.export_parts(ses, tmp_path / "exports", ["piano", "bass"])
    bass, s = sf.read(out / "bass.wav", dtype="float32")
    piano, _ = sf.read(out / "piano.wav", dtype="float32")
    assert len(piano) == len(bass) == len(ses.render()) == len(ses.x) + round(s * 0.25)
    np.testing.assert_array_equal(bass[: len(ses.x)], ses.parts["bass"])
    assert not bass[len(ses.x) :].any() and ses.timeline() == []
    assert sf.info(out / "piano.wav").subtype == "FLOAT"
    with pytest.raises(FileExistsError):
        routing.export_parts(ses, out, ["piano"])


def test_reopen_verifies_sources_and_keeps_note_target(ses, tmp_path, monkeypatch):
    ses.active_target = ["bass", "guitar"]
    ses.project.blobs[0].shift_semitones = 1.5
    ses.capture_note_targets()
    ses.commit()
    ses.active_target = "mix"
    ses.ops.append(ses.targeted(level()))
    ses.commit()
    project = tmp_path / "check.ovp"
    ses.save(project)
    monkeypatch.setattr(
        stems, "separate_mix", lambda *a: pytest.fail("unexpected model call")
    )
    restored = session.Session.reopen(project)
    assert not restored.dirty and restored.active_target == "mix"
    assert restored.instructions()[0]["target"] == ["bass", "guitar"]
    assert restored.instructions()[-1]["target"] == "mix"
    f = next((tmp_path / "check.ovp.stems").glob("bass-*.wav"))
    sf.write(f, tone(88), RATE, subtype="FLOAT")
    with pytest.raises(ValueError, match="Changed bass"):
        session.Session.reopen(project)
    with pytest.raises(ValueError, match="Changed stem"):
        ses.save(project)


def test_assistant_matches_preview_and_committed(ses):
    item = producer.Suggestion("Check level", "level", "listen", level())
    ses.active_target = ["guitar"]
    audition = producer.compare(ses, item)
    assert producer.decide(ses, item, "Accepted")
    assert ses.ops[-1]["target"] == ["guitar"]
    np.testing.assert_array_equal(ses.render(), audition.b)
    np.testing.assert_array_equal(ses.x, audition.a)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs ffmpeg")
def test_instrument_transpose_preserves_length(ses):
    ses.ops = [dict(a=0.1, b=1.9, kind="shift", amount=2, target=["guitar"])]
    ses.commit()
    y = ses.audition_stems(["guitar"])[0]
    assert len(y) == len(ses.x)
    hz = np.argmax(abs(np.fft.rfft(y[4000 : 4000 + RATE, 0])))
    assert abs(hz - 330 * 2 ** (2 / 12)) < 3


def test_window_targets(ses, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PyQt6.QtWidgets")
    from openvocal.ui.main_window import MainWindow, StemOptions

    app = qt.QApplication.instance() or qt.QApplication([])
    window = MainWindow()
    window.install(ses)
    monkeypatch.setenv("PHRASELAB_REQUIRE_CUDA", "1")
    assert StemOptions(window).options().device == "cuda"
    window.stems.buttons["drums"].click()
    assert ses.active_target == ["drums"]
    window.stems.buttons["bass"].click()
    assert ses.active_target == ["drums", "bass"]
    window.tool.setCurrentIndex(window.tool.findData("gain"))
    window.focus(0.35, 1.4)
    window.play_range = lambda: None
    window.apply()
    window.stems.scope.setCurrentIndex(2)
    assert ses.active_target == "mix" and ses.ops[-1]["target"] == ["drums", "bass"]
    window.deleteLater()
    app.processEvents()
