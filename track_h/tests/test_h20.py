"""Tests for the historical H20 entry point and its frozen inputs."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import h20
import run_track_h
from h20_assets import build_payload, prepared_png
from hopper_io import MANIFEST, hashes

ROOT = Path(__file__).resolve().parents[1]
BUSY = "GPU-11111111-1111-1111-1111-111111111111"
LOCKED = "GPU-22222222-2222-2222-2222-222222222222"
FREE = "GPU-33333333-3333-3333-3333-333333333333"
OTHER = "GPU-44444444-4444-4444-4444-444444444444"
INVENTORY = f"""\
0, {BUSY}, NVIDIA H20, 00000000:05:00.0, Disabled
1, {LOCKED}, NVIDIA H20, 00000000:03:00.0, Disabled
2, {FREE}, NVIDIA H20, 00000000:04:00.0, Disabled
3, {OTHER}, NVIDIA H200, 00000000:06:00.0, Disabled
"""


def test_launcher_invokes_historical_python_profile():
    env = {**os.environ, "SPARSEEDIT_H20_PYTHON": sys.executable}
    result = subprocess.run(["bash", str(ROOT / "run_h20.sh"), "--help"], env=env,
                            check=True, capture_output=True, text=True, cwd="/")
    assert "--gedit" in result.stdout


def test_profile_default_paths_and_formal_order(tmp_path, monkeypatch, capsys):
    @contextmanager
    def prepared(dataset, scratch):
        assert dataset == Path("/data7/homie/datasets/GEdit-Bench")
        assert scratch is None
        yield tmp_path, {"files": {"test": "0"}, "origin": "GEdit-Bench"}

    monkeypatch.setattr(run_track_h.h20, "prepared_assets", prepared)
    assert run_track_h.main(["--h20", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["profile"] == "h20"
    assert plan["attention_backend"] == "TORCH_SDPA"
    assert plan["run_mode"] == "formal"
    assert tuple(plan["stages"]) == ("H1", "H2", "H3", "H4")
    assert plan["model_paths"] == {
        "flux": "/data7/homie/models/FLUX.1-Kontext-dev",
        "longcat": "/data7/homie/models/LongCat-Image-Edit",
        "qwen": "/data7/homie/models/Qwen-Image-Edit",
    }
    assert Path(plan["planned_output"]).parent == Path("/data7/homie/data/flux/results/flux-kontext/sparseedit-track-h")


def test_h20_candidate_order_scope_and_allocation():
    assert h20.candidate_uuids(INVENTORY, {}) == [BUSY, LOCKED, FREE]
    assert h20.candidate_uuids(INVENTORY, {"CUDA_VISIBLE_DEVICES": FREE}) == [FREE]
    assert h20.candidate_uuids(INVENTORY, {"CUDA_VISIBLE_DEVICES": ""}) == []
    assert h20.candidate_uuids(INVENTORY, {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}) == [FREE]
    assert h20.candidate_uuids(INVENTORY, {"NVIDIA_VISIBLE_DEVICES": "2"}) == [FREE]
    assert not h20.candidate_uuids(INVENTORY.replace("Disabled", "Enabled"), {})
    with pytest.raises(ValueError, match="CUDA_DEVICE_ORDER"):
        h20.candidate_uuids(INVENTORY, {"CUDA_VISIBLE_DEVICES": "1"})


def test_auto_admission_skips_busy_and_locked_uuids(tmp_path, monkeypatch):
    import fcntl

    calls = []

    def device(uuid):
        calls.append(uuid)
        if uuid == BUSY:
            raise ValueError("active compute process")
        return {"gpu_uuid": uuid, "model": "NVIDIA H20"}

    monkeypatch.setattr(run_track_h, "check_device", device)
    monkeypatch.setattr(run_track_h, "LOCK_ROOT", tmp_path)
    monkeypatch.setattr(run_track_h.h20, "available_uuids", lambda: [BUSY, LOCKED, FREE])
    with (tmp_path / f"gpu-{LOCKED}.lock").open("a") as busy:
        fcntl.flock(busy, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with run_track_h.admit_gpu(None, use_h20=True) as (uuid, before, under):
            assert uuid == before["gpu_uuid"] == under["gpu_uuid"] == FREE
            with (tmp_path / f"gpu-{FREE}.lock").open("a") as locked:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert calls == [BUSY, LOCKED, FREE, FREE]


def test_reconstruction_preserves_centering_and_checks_png_bytes(tmp_path):
    from PIL import Image
    from io import BytesIO

    source = Image.new("RGB", (480, 576), "blue")
    png = prepared_png(source)
    rebuilt = Image.open(BytesIO(png))
    assert rebuilt.size == (1024, 1024)
    assert rebuilt.getpixel((84, 512)) == (255, 255, 255)
    assert rebuilt.getpixel((85, 512)) == (0, 0, 255)
    assert rebuilt.getpixel((937, 512)) == (0, 0, 255)
    assert rebuilt.getpixel((938, 512)) == (255, 255, 255)

    meta = tmp_path / "metadata"
    (meta / "flux").mkdir(parents=True)
    (meta / "h1").mkdir()
    expected = hashlib.sha256(png).hexdigest()
    row = {"dataset_index": 5, "key": "fixture", "prepared_sha256": expected}
    (meta / "flux/bundle.json").write_text(json.dumps({"cases": {"calibration": [row]}}))
    (meta / "h1/cohort_bindings.json").write_text(json.dumps({"cases": {}}))
    pins = hashes(meta)
    pins.update({"first/fixture.png": expected, "other/case.png": expected})
    (meta / MANIFEST).write_text(json.dumps({"format": "sparseedit-track-h-assets-v1", "files": pins}))
    output = tmp_path / "verified"
    output.mkdir()
    build_payload(meta, output, pins, lambda cases: [(expected, png)] if cases == {expected: row} else [])
    assert (output / "first/fixture.png").read_bytes() == png == (output / "other/case.png").read_bytes()
    assert hashes(output) == {**pins, MANIFEST: hashes(meta)[MANIFEST]}

    broken = tmp_path / "broken"
    broken.mkdir()
    with pytest.raises(ValueError, match="frozen PNG"):
        build_payload(meta, broken, pins, lambda cases: [(expected, b"different PNG")])


def test_h20_runs_formal_stages_under_lock_and_preserves_failures(tmp_path, monkeypatch):
    import fcntl

    source = tmp_path / "stages"
    source.mkdir()
    output = tmp_path / "results"
    locks = tmp_path / "locks"
    locks.mkdir()
    for stage in run_track_h.STAGES:
        (source / (stage.lower() + ".py")).write_text(
            "import fcntl, json, os, sys\n"
            "from pathlib import Path\n"
            "config = json.loads(Path(sys.argv[2]).read_text())\n"
            "out = Path(sys.argv[-1]); out.mkdir()\n"
            f"assert config['gpu_uuid'] == {FREE!r}\n"
            "assert config['run_mode'] == 'formal'\n"
            "assert os.environ['DIFFUSION_ATTENTION_BACKEND'] == 'TORCH_SDPA'\n"
            f"assert os.environ['CUDA_VISIBLE_DEVICES'] == {('' if stage == 'H4' else FREE)!r}\n"
            f"with Path({str(locks / f'gpu-{FREE}.lock')!r}).open('a') as lock:\n"
            "    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "    except BlockingIOError: pass\n"
            "    else: raise AssertionError('GPU lock is not held')\n"
            f"(out / 'completion.json').write_text({('damaged receipt' if stage == 'H2' else json.dumps({'phase': stage, 'status': 'PASS'}))!r})\n"
        )

    @contextmanager
    def assets(dataset, scratch):
        yield tmp_path, {"files": {}, "origin": "fixture"}

    def probe(uuid, log):
        with (locks / f"gpu-{uuid}.lock").open("a") as held:
            with pytest.raises(BlockingIOError):
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return {"gpu_uuid": uuid}

    monkeypatch.setattr(run_track_h, "ROOT", source)
    monkeypatch.setattr(run_track_h, "LOCK_ROOT", locks)
    monkeypatch.setattr(run_track_h, "check_device", lambda uuid: {"gpu_uuid": uuid})
    monkeypatch.setattr(h20, "available_uuids", lambda: [FREE])
    monkeypatch.setattr(h20, "prepared_assets", assets)
    monkeypatch.setattr(h20, "cuda_probe", probe)
    monkeypatch.setattr(h20, "new_output", lambda: output)

    assert run_track_h.main(["--h20"]) == 2
    receipt = json.loads((output / "completion.json").read_text())
    assert receipt["status"] == "PARTIAL"
    assert receipt["gpu_uuid"] == receipt["cuda_preflight"]["gpu_uuid"] == FREE
    assert {stage: info["status"] for stage, info in receipt["stages"].items()} == {
        "H1": "PASS", "H2": "FAIL", "H3": "PASS", "H4": "PASS",
    }
    assert "H2/completion.json" in receipt["output_sha256"]
    assert output.with_name(output.name + "_receipts.tar.gz.sha256").is_file()
