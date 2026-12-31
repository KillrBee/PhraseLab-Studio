"""Optional real-checkpoint smoke test on original nonmusical stationary signals.
Run with PYTHONPATH=src. No downloads unless --download is explicit.
"""

from pathlib import Path
import argparse
import tempfile
import time
import json
import numpy as np
import soundfile as sf
from openvocal.stems import Options
from openvocal.session import Session
from openvocal import routing


def signals(rate=44100):
    t = np.arange(rate * 4) / rate
    rng = np.random.default_rng(80)
    phase = t % 0.5
    # Synthetic reference sources. A kick with a falling pitch, brief wideband
    # bursts, amplitude-modulated low harmonics and a sustained vowel-like bank.
    kick = np.sin(2 * np.pi * (53 * phase + 2.4 * (1 - np.exp(-phase * 44)))) * np.exp(
        -17 * phase
    )
    burst = rng.normal(size=len(t)) * np.exp(-70 * ((t + 0.25) % 0.5))
    low = np.sin(2 * np.pi * 82.41 * t) + 0.35 * np.sin(2 * np.pi * 164.82 * t)
    theta = 2 * np.pi * 206.4 * t + 0.4 * np.sin(2 * np.pi * 5 * t)
    vowel = sum(
        np.cos(theta * h)
        * (
            np.exp(-0.5 * ((h - 3.3) / 1.2) ** 2)
            + 0.5 * np.exp(-0.5 * ((h - 7.9) / 1.3) ** 2)
        )
        for h in range(1, 18)
    )
    vowel *= np.clip(4 * np.sin(2 * np.pi * 0.9 * t), 0, 1)

    def stereo(a):
        return np.stack([a, a], axis=1).astype("f")

    return dict(
        drums=stereo(0.24 * kick + 0.09 * burst),
        bass=stereo(0.14 * low * (0.7 + 0.3 * np.sin(2 * np.pi * t))),
        vocals=stereo(0.065 * vowel),
        other=np.stack(
            [0.055 * np.sin(2 * np.pi * f * t) for f in (390, 392)], axis=1
        ).astype("f"),
    )


def sisdr(y, x):
    clean = x.astype(float).ravel()
    pred = y.astype(float).ravel()
    clean -= clean.mean()
    pred -= pred.mean()
    if np.std(pred) < 1e-10:
        return None
    ideal = clean * (pred @ clean) / (clean @ clean)
    return round(
        float(
            10
            * np.log10(
                (ideal @ ideal + 1e-20) / ((pred - ideal) @ (pred - ideal) + 1e-20)
            )
        ),
        2,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--engines", nargs="+", default=["fast", "adaptive", "max"])
    args = parser.parse_args()
    refs = signals()
    x = sum(refs.values())
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "fixture.wav"
        sf.write(p, x, 44100, subtype="FLOAT")
        for engine in args.engines:
            start = time.perf_counter()
            options = Options(engine=engine, offline=not args.download, device="cpu")
            s = Session(p, options=options)
            elapsed = time.perf_counter() - start
            err = float(np.abs(x - sum(s.parts.values())).max())
            assert err < 3e-6 and np.array_equal(s.render(), x)
            s.ops.append(
                dict(a=0.25, b=3.75, kind="gain", amount=-3, target=["drums", "bass"])
            )
            s.commit()
            y = s.render()
            assert not np.array_equal(y, x) and np.isfinite(y).all()
            project = p.with_suffix(".ovp")
            s.save(project)
            restored = Session.reopen(project)
            np.testing.assert_array_equal(y, restored.render())
            out = routing.export_parts(restored, Path(d) / engine, list(s.parts))
            np.testing.assert_allclose(
                sum(sf.read(f, dtype="float32")[0] for f in out.glob("*.wav")),
                y,
                rtol=0,
                atol=3e-6,
            )
            print(
                json.dumps(
                    dict(
                        engine=engine,
                        seconds=round(elapsed, 2),
                        route=s.separation,
                        error=err,
                        si_sdr_db={
                            k: sisdr(s.parts[k], refs[k])
                            for k in ("drums", "bass", "vocals")
                        },
                        mix_baseline_db={
                            k: sisdr(x, refs[k]) for k in ("drums", "bass", "vocals")
                        },
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
