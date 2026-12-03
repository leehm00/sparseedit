"""Track H multi-device schedules keep each comparison group on one GPU."""

from contextlib import contextmanager
import json
import os

import pytest

import h20
import run_track_h
from h20_workloads import assign_workloads, parse_indices
from h2 import experiment_points
from h3_runtime.contracts import panels

GPU2 = "GPU-22222222-2222-2222-2222-222222222222"
GPU3 = "GPU-33333333-3333-3333-3333-333333333333"


def test_physical_index_parser_matches_historical_comma_list():
    assert parse_indices("4,5, 6,7") == (4, 5, 6, 7)
    for value in ("", "2,,3", "2,02", "-1,2", "GPU-a"):
        with pytest.raises(ValueError):
            parse_indices(value)


def test_disjoint_workloads_keep_calibration_and_heldout_together():
    assignment = assign_workloads((4, 5, 6, 7), ("H1", "H2", "H3", "H4"))
    scopes = {scope.name: (gpu, scope) for gpu, scopes in assignment.items() for scope in scopes}
    assert set(scopes) == {"flux-768", "flux-1024", "flux-1536", "qwen-1024", "longcat-1024"}
    assert all(assignment.values())
    assert scopes["flux-768"][1].stages == ("H2", "H3", "H4")
    assert scopes["qwen-1024"][1].stages == ("H1", "H3", "H4")
    assert scopes["flux-1536"][1].stages == ("H2", "H4")
    assert scopes["longcat-1024"][1].stages == ("H3",)
    assert scopes["flux-768"][1].config == {"h2_sides": [768], "h3_panel": "flux-768"}
    assert set(assign_workloads((3, 2, 4, 7), ("H1",))) == {3}


def test_scoped_stages_preserve_full_cohorts():
    bundle = {"cases": {"calibration": list(range(3)), "test": list(range(48))}}
    all_points = experiment_points(bundle, "formal", 48)
    assert experiment_points(bundle, "formal", 48, [1536]) == [p for p in all_points if p.side == 1536]
    with pytest.raises(ValueError, match="resolution"):
        experiment_points(bundle, "formal", 48, [2048])
    assert panels("qwen-1024") == [p for p in panels() if p["model"] == "qwen"]
    with pytest.raises(ValueError, match="panel"):
        panels("longcat-768")


def test_multi_gpu_profiles_keep_failures_and_make_one_verified_archive(tmp_path, monkeypatch):
    source = tmp_path / "stages"
    source.mkdir()
    locks = tmp_path / "locks"
    locks.mkdir()
    output = tmp_path / "combined"

    # The gate requires both workers to be in H3 at the same time. Qwen's
    # synthetic failure must still preserve the other GPU's report.
    gate = tmp_path / "gate"
    gate.mkdir()
    (source / "h3.py").write_text(
        "import json, os, sys, time, fcntl\n"
        "from pathlib import Path\n"
        "conf = json.loads(Path(sys.argv[2]).read_text())\n"
        "uuid = conf['gpu_uuid']\n"
        "assert os.environ['CUDA_VISIBLE_DEVICES'] == uuid\n"
        "assert os.environ['SPARSEEDIT_SINGLE_REQUEST'] == '1'\n"
        "out = Path(sys.argv[-1]); out.mkdir()\n"
        f"lock = (Path({str(locks)!r}) / f'gpu-{{uuid}}.lock').open('a')\n"
        "try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "except BlockingIOError: pass\n"
        "else: raise AssertionError('missing exclusive GPU lock')\n"
        "panel = conf['h3_panel']\n"
        f"gate = Path({str(gate)!r})\n"
        "(gate / uuid).touch()\n"
        "until = time.monotonic() + 5\n"
        "while len(list(gate.iterdir())) < 2 and time.monotonic() < until: time.sleep(.01)\n"
        "assert len(list(gate.iterdir())) == 2\n"
        "status = 'FAIL' if panel == 'qwen-1024' else 'PASS'\n"
        "(out / 'completion.json').write_text(json.dumps(dict(phase='H3', status=status, gpu_uuid=uuid)))\n"
        "sys.exit(status == 'FAIL')\n"
    )

    @contextmanager
    def assets(dataset, scratch):
        yield tmp_path, {"files": {"fixture.png": "0" * 64}, "origin": "fixture"}

    monkeypatch.setattr(run_track_h, "ROOT", source)
    monkeypatch.setattr(run_track_h, "LOCK_ROOT", locks)
    monkeypatch.setattr(run_track_h, "check_device", lambda uuid: {"gpu_uuid": uuid})
    monkeypatch.setattr(h20, "available_devices", lambda: {2: GPU2, 3: GPU3})
    monkeypatch.setattr(h20, "cuda_probe", lambda uuid, log: {"gpu_uuid": uuid})
    monkeypatch.setattr(h20, "prepared_assets", assets)
    # Preserve an inherited scheduler allocation in the parent.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{GPU2},{GPU3}")
    assert run_track_h.main(["--h20", "-gpus", "2,3", "--stages", "H3", "--output", str(output)]) == 2
    assert os.environ["CUDA_VISIBLE_DEVICES"] == f"{GPU2},{GPU3}"
    receipt = json.loads((output / "completion.json").read_text())
    assert {item["gpu_uuid"] for item in receipt["workloads"].values()} == {GPU2, GPU3}
    for name, item in receipt["workloads"].items():
        assert item["status"] == ("PARTIAL" if name == "qwen-1024" else "PASS")
        assert f"workloads/{name}/H3/completion.json" in receipt["output_sha256"]
    assert output.with_name("combined_receipts.tar.gz.sha256").is_file()
    assert not list(output.rglob("*_receipts.tar.gz"))
    report = (output / "report.md").read_text()
    assert "qwen-1024" in report and "flux-768" in report
