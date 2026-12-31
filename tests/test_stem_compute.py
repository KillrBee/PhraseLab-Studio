"""Device, model selection and reconstruction tests. Never download anything."""

from types import SimpleNamespace
from threading import Barrier
import numpy as np
import pytest
from openvocal import compute, separate, stems


def hardware(n):
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: n > 0, device_count=lambda: n)
    )


def test_device_selection(monkeypatch):
    assert compute.devices("auto", torch_api=hardware(3)) == [
        "cuda:0",
        "cuda:1",
        "cuda:2",
    ]
    assert compute.devices("single", torch_api=hardware(3)) == ["cuda:0"]
    assert compute.devices("cpu", torch_api=hardware(3)) == ["cpu"]
    assert compute.devices("auto", torch_api=hardware(0)) == ["cpu"]
    monkeypatch.setenv("PHRASELAB_REQUIRE_CUDA", "0")
    assert compute.default_mode() == "cpu"
    monkeypatch.setenv("PHRASELAB_REQUIRE_CUDA", "1")
    with pytest.raises(RuntimeError, match="NVIDIA"):
        compute.devices(compute.default_mode(), torch_api=hardware(0))


def test_parallel_model_schedule():
    lanes = ["cuda:0", "cuda:1"]
    jobs = stems.plan("rhythm", "adaptive")
    assert list(compute.groups(jobs, lanes)) == [
        [("drums", lanes[:1]), ("bass", lanes[1:])],
        [("vocals", lanes[:1]), ("other", lanes[1:])],
        [("fast", lanes)],
    ]
    assert list(compute.groups(["six", "drums"], ["a", "b", "c"])) == [
        [("six", ["a", "c"]), ("drums", ["b"])]
    ]


def test_workers_really_overlap_and_merge_in_order():
    barrier = Barrier(2, timeout=5)
    workers = []

    def create(d):
        workers.append(d)

        def go(i):
            if i < 4:
                barrier.wait()
            return (d, i)

        return go

    assert list(compute.ordered(range(5), ["a", "b"], create)) == [
        ("a", 0),
        ("b", 1),
        ("a", 2),
        ("b", 3),
        ("a", 4),
    ]
    assert sorted(workers) == ["a", "b"]


def test_failed_worker_is_visible():
    with pytest.raises(ZeroDivisionError):
        list(compute.ordered([1, 0, 2], ["a", "b"], lambda d: lambda i: 1 / i))


def test_onnx_pin_and_fail_closed():
    seen = {}

    def create(path, cfg, providers):
        seen.update(providers[0][1])
        return SimpleNamespace(
            get_providers=lambda: seen["active"],
            get_provider_options=lambda: {"CUDAExecutionProvider": {"device_id": "1"}},
            disable_fallback=lambda: seen.update(disabled=True),
        )

    ort = SimpleNamespace(
        SessionOptions=SimpleNamespace,
        InferenceSession=create,
        get_available_providers=lambda: ["CUDAExecutionProvider"],
    )
    seen["active"] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    separate.onnx_session(ort, "test", "cuda:1")
    assert seen["device_id"] == 1 and seen["disabled"]
    seen["active"] = ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError):
        separate.onnx_session(ort, "test", "cuda:1")
    ort.get_available_providers = lambda: seen["active"]
    with pytest.raises(RuntimeError):
        separate.onnx_session(ort, "test", "cuda:0")


@pytest.mark.parametrize(
    "name,profile,extra",
    [
        ("guitar", "band", "six"),
        ("piano", "band", "six"),
        ("vocals", "voice", "mdx"),
        ("drums", "rhythm", "fast"),
        ("bass", "rhythm", "fast"),
        ("other", "balanced", "other"),
    ],
)
def test_profile(name, profile, extra):
    parts = {k: np.full((512, 2), float(k == name), dtype="f") for k in stems.SIX}
    choice, shares = stems.classify(parts)
    assert choice == profile and shares[name] == 1
    assert extra in stems.plan(choice, "adaptive")


def test_offline_and_corrupt_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("PHRASELAB_MODELS", str(tmp_path))
    monkeypatch.setattr(
        stems.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network")
    )
    with pytest.raises(FileNotFoundError):
        stems.checkpoint("fast", True, print)
    (tmp_path / stems.WEIGHTS["fast"][0]).write_bytes(b"wrong weights")
    with pytest.raises(ValueError, match="checksum"):
        stems.checkpoint("fast", True, print)


def test_fusion_avoids_cancelling_opposite_phase():
    x = np.random.default_rng(7).normal(0, 0.05, (120123, 2)).astype("f")
    for other in [x, -x]:
        np.testing.assert_allclose(stems.fuse(x, other, 0.5), x, atol=2e-7)


@pytest.mark.parametrize("engine", list(stems.ENGINES))
def test_end_to_end_schedule_without_hardware(monkeypatch, engine):
    x = np.random.default_rng(8).normal(0, 0.1, (120123, 2)).astype("f")
    before = x.copy()

    def predict(a, s, job, opts, progress, lanes):
        assert lanes
        keys = (
            stems.SIX
            if job == "six"
            else stems.FOUR if job == "fast" else ["vocals" if job == "mdx" else job]
        )
        return {k: a * (0.5 if k == "vocals" else 0.055) for k in keys}

    monkeypatch.setattr(stems, "infer", predict)
    monkeypatch.setattr(compute, "devices", lambda d: ["cuda:0", "cuda:1"])
    parts, meta = stems.separate_mix(x, 16000, stems.Options(engine=engine))
    assert tuple(parts) == (stems.SIX if engine in ("max", "six") else stems.FOUR)
    if engine == "adaptive":
        assert meta["profile"] == "voice" and "mdx" in meta["models"]
    assert set(sum(meta["allocation"].values(), [])) == {"cuda:0", "cuda:1"}
    np.testing.assert_allclose(sum(parts.values()), x, atol=2e-7)
    np.testing.assert_array_equal(before, x)
