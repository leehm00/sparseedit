# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "track_h"), str(ROOT / "scripts")]

import gpu_pool
from hopper_io import hashes, write
import h20
import run_track_h
import score_h20_v5


GPU4 = "GPU-44444444-4444-4444-4444-444444444444"
GPU5 = "GPU-55555555-5555-5555-5555-555555555555"


def test_gpu_pool_plan_lists_model_resolution_jobs():
    output = subprocess.check_output(
        ["bash", str(ROOT / "track_h/run_h20.sh"), "--gpus", "4,5,6,7", "--dry-run"],
        text=True,
    )
    plan = json.loads(output)
    assert plan["hardware"]["physical_gpu_indices"] == [4, 5, 6, 7]
    assert plan["hardware"]["scheduling"] == "dynamic_idle_pool"
    assert {(job["stage"], job.get("shard_key") or job["resolution"]) for job in plan["workloads"]} == {
        ("H1", 768),
        ("H1", 1024),
        ("H2", 768),
        ("H2", 1024),
        ("H2", 1536),
        ("H3", 1024),
        ("H6", "qwen-768"),
        ("H6", "flux-768"),
        ("H6", "flux-1024"),
        ("H7", "teacache-toca-768"),
        ("H7", "ras-regione-768"),
        ("H7", "routing-768"),
        ("H7", "selector-768"),
        ("H7", "selector-1024"),
    }

    with_ncu = json.loads(subprocess.check_output(
        ["bash", str(ROOT / "track_h/run_h20.sh"), "--gpus", "4,5", "--ncu", "--dry-run"],
        text=True,
    ))
    assert any(job["stage"] == "H5" for job in with_ncu["workloads"])

    cal3 = json.loads(subprocess.check_output(
        ["bash", str(ROOT / "track_h/run_h20.sh"), "--gpus", "4,5", "--run-mode", "cal3", "--dry-run"],
        text=True,
    ))
    assert "H4" not in cal3["stages"]


@pytest.mark.parametrize("option", ["", "4,4", "4,04", "4,,5", "-1,4", "GPU-a"])
def test_gpu_pool_rejects_invalid_physical_indices(option):
    result = subprocess.run(
        ["bash", str(ROOT / "track_h/run_h20.sh"), f"--gpus={option}", "--dry-run"],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "distinct nonnegative physical GPU indices" in result.stderr


class _FakeProcess:
    def __init__(self, polls_until_done):
        self.polls = polls_until_done
        self.returncode = 0
        self.pid = 999999

    def poll(self):
        if self.polls > 0:
            self.polls -= 1
            return None
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode


def test_gpu_pool_dynamic_dispatch_waits_for_busy_gpu_and_reuses_idle_cards():
    jobs = [dict(name=f"job-{i}", stage="H1", resolution=i, status="PENDING") for i in range(4)]
    devices = {4: GPU4, 5: GPU5}
    active_locks = set()
    gpu5_checks = 0
    progress_calls = 0

    @contextmanager
    def lease_gpu(uuid):
        nonlocal gpu5_checks
        assert uuid not in active_locks
        if uuid == GPU5:
            gpu5_checks += 1
            if gpu5_checks <= 2:
                raise gpu_pool.GPUUnavailable("busy on another job")
        active_locks.add(uuid)
        try:
            yield {"uuid": uuid, "index": 4 if uuid == GPU4 else 5}
        finally:
            active_locks.remove(uuid)

    def start(job, device):
        job["status"] = "RUNNING"
        return _FakeProcess(polls_until_done=1)

    def complete(job, returncode):
        job["status"] = "PASS"
        job["exit_code"] = returncode

    def progress():
        nonlocal progress_calls
        progress_calls += 1

    gpu_pool.run_pool(jobs, devices, lease_gpu, start, complete, progress, wait_seconds=5, poll_seconds=0)
    assert all(job["status"] == "PASS" for job in jobs)
    assert {job["physical_gpu_index"] for job in jobs} == {4, 5}
    assert active_locks == set()
    assert progress_calls > 0


def test_gpu_pool_requeues_job_when_cuda_probe_fails_and_blocks_if_none_healthy():
    jobs = [dict(name="job-a", status="PENDING"), dict(name="job-b", status="PENDING")]
    devices = {4: GPU4, 5: GPU5}

    @contextmanager
    def lease_gpu(uuid):
        yield {"uuid": uuid, "index": 4 if uuid == GPU4 else 5}

    def start_gpu4_fails(job, device):
        if device["index"] == 4:
            raise gpu_pool.GPUUnavailable("CUDA probe failed on GPU 4")
        return _FakeProcess(polls_until_done=0)

    def complete(job, returncode):
        job["status"] = "PASS"

    gpu_pool.run_pool(
        jobs, devices, lease_gpu, start_gpu4_fails, complete, lambda: None, wait_seconds=5, poll_seconds=0
    )
    assert [job["status"] for job in jobs] == ["PASS", "PASS"]
    assert all(job["physical_gpu_index"] == 5 for job in jobs)

    # When all selected GPUs fail CUDA probe, pending jobs become BLOCKED immediately.
    blocked_jobs = [dict(name="job-c", status="PENDING")]
    gpu_pool.run_pool(
        blocked_jobs,
        {4: GPU4, 5: GPU5},
        lease_gpu,
        lambda job, device: (_ for _ in ()).throw(gpu_pool.GPUUnavailable("probe error")),
        complete,
        lambda: None,
        wait_seconds=999,
        poll_seconds=0,
    )
    assert blocked_jobs[0]["status"] == "BLOCKED"
    assert "CUDA preflight" in blocked_jobs[0]["error"]
    assert set(blocked_jobs[0]["unavailable_gpus"]) == {4, 5}


def test_gpu_pool_blocks_pending_jobs_on_wait_timeout():
    jobs = [dict(name="job-0", status="PENDING")]
    devices = {4: GPU4, 5: GPU5}

    @contextmanager
    def busy_lease(uuid):
        raise gpu_pool.GPUUnavailable(f"{uuid} has active compute processes [1234]")
        yield  # pragma: no cover

    gpu_pool.run_pool(
        jobs, devices, busy_lease, lambda *_: None, lambda *_: None, lambda: None, wait_seconds=0, poll_seconds=0
    )
    assert jobs[0]["status"] == "BLOCKED"
    assert "became idle" in jobs[0]["error"]
    assert set(jobs[0]["unavailable_gpus"]) == {4, 5}


def _fake_stage_script(real_root: Path, locks_dir: Path) -> str:
    return f'''#!/usr/bin/env python3
import argparse
import fcntl
import json
import os
from pathlib import Path
import runpy
import sys

REAL_ROOT = Path({str(real_root)!r})
LOCKS_DIR = Path({str(locks_dir)!r})
sys.path[:0] = [str(REAL_ROOT / "track_h"), str(REAL_ROOT / "scripts")]

from hopper_io import hashes, sha, write

parser = argparse.ArgumentParser()
parser.add_argument("stage")
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--model", type=Path)
parser.add_argument("--mode", required=True)
parser.add_argument("--resolution", type=int)
parser.add_argument("--stage-dir", type=Path)
args, _ = parser.parse_known_args()

if args.stage == "H4":
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""
    runpy.run_path(str(REAL_ROOT / "track_h" / "run_stage.py"), run_name="__main__")
    raise SystemExit(0)

uuid = os.environ["CUDA_VISIBLE_DEVICES"]
assert os.environ["SPARSEEDIT_SINGLE_REQUEST"] == "1"
gpu_idx = int(os.environ["SPARSEEDIT_GPU_INDEX"])
master_port = int(os.environ["MASTER_PORT"])
base = 29500 + (gpu_idx % 16) * 100
assert master_port != 29500
assert base <= master_port < base + 100
with (LOCKS_DIR / f"gpu-{{uuid}}.lock").open("a") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError(f"missing exclusive GPU lock for {{uuid}}")

side = args.resolution
out = args.stage_dir
out.mkdir(parents=True, exist_ok=True)
rows = []

def emit_row(split, ratio, rep, source_id, arm, *, wall_ms, sparse_ms=None, reuse_steps=0,
             reuse_ms=0, full_steps=9, sparse_steps=12, trials=0):
    rel_png = f"{{side}}/{{split}}/k{{round(100 * ratio):02d}}/rep{{rep}}/{{source_id}}/{{arm}}/output.png"
    png_path = out / rel_png
    png_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.write_bytes(f"{{args.stage}}-{{side}}-{{split}}-{{arm}}-{{source_id}}-{{rep}}".encode())
    row = dict(
        source_id=source_id,
        case_tag=source_id,
        resolution=side,
        split=split,
        ratio=ratio,
        effective_ratio=ratio,
        repetition=rep,
        arm=arm,
        request_wall_ms=wall_ms,
        dense_step_ms=250.0,
        sparse_step_ms=sparse_ms,
        reuse_step_ms=reuse_ms,
        request_overhead_ms=150.0,
        capture_trials=trials,
        capture_wall_ms=0.0,
        full_steps=full_steps,
        sparse_steps=sparse_steps,
        reuse_steps=reuse_steps,
        generated_tokens=2304 if side == 768 else 4096,
        reference_tokens=2304 if side == 768 else 4096,
        text_tokens=64,
        active_text_tokens=64,
        png=rel_png,
        png_sha256=sha(png_path),
        instruction="edit",
        gpu_uuid=uuid,
    )
    rows.append(row)

if args.stage == "H1":
    for budget in (10, 20, 35):
        for i in range(3):
            emit_row("cal3", budget / 100, 0, f"cal{{i}}", "varlen_joint_cfg_b2",
                     wall_ms=3000.0, sparse_ms=100.0 + budget)
    for i in range(3):
        emit_row("online_cal3", 0.2, 0, f"cal{{i}}", "online_kb",
                 wall_ms=3967.0, sparse_ms=120.0, reuse_steps=7, reuse_ms=1.0, trials=1)
    for rep in range(2):
        for i in range(48):
            emit_row("online_heldout", 0.2, rep, f"test{{i}}", "online_kb",
                     wall_ms=3967.0, sparse_ms=120.0, reuse_steps=7, trials=1)
    sess_serial = out / f"sessions/{{side}}/cal0/forced_serial/output.png"
    sess_cold = out / f"sessions/{{side}}/cal0/cold/output.png"
    sess_serial.parent.mkdir(parents=True, exist_ok=True)
    sess_cold.parent.mkdir(parents=True, exist_ok=True)
    sess_serial.write_bytes(b"serial")
    sess_cold.write_bytes(b"cold")
    write(out / "sessions.json", [dict(
        model="qwen",
        resolution=side,
        correctness=dict(paths=dict(
            forced_serial=sess_serial.relative_to(out).as_posix(),
            cold=sess_cold.relative_to(out).as_posix(),
        )),
    )])
elif args.stage == "H2":
    if side in (768, 1024):
        for fixed_arm, online_arm in [("sparseedit_pack", "online_pack"), ("sparseedit_pad64", "online_pad64")]:
            for budget in (10, 20, 35):
                for i in range(3):
                    emit_row("cal3", budget / 100, 0, f"cal{{i}}", fixed_arm,
                             wall_ms=3000.0, sparse_ms=100.0 + budget)
            for i in range(3):
                emit_row("online_cal3", 0.2, 0, f"cal{{i}}", online_arm,
                         wall_ms=3967.0, sparse_ms=120.0, reuse_steps=7, reuse_ms=1.0, trials=1)
            for rep in range(2):
                for i in range(48):
                    emit_row("online_heldout", 0.2, rep, f"test{{i}}", online_arm,
                             wall_ms=3967.0, sparse_ms=120.0, reuse_steps=7, trials=1)
    else:
        emit_row("cal3", 0.2, 0, "cal0", "sparseedit_pack", wall_ms=4000.0, sparse_ms=180.0)
elif args.stage == "H3":
    emit_row("cal3", 0.2, 0, "cal0", "sparse_graph", wall_ms=2000.0, sparse_ms=90.0)

write(out / "requests.json", rows)
(out / "review.md").write_text(f"# Stage {{args.stage}}\\n")
receipt = dict(
    phase=args.stage,
    status="PASS",
    declared_scope=dict(resolutions=[side]),
    gpu_uuid=uuid,
    output_sha256=hashes(out),
)
write(out / "completion.json", receipt)
'''


def test_gpu_pool_end_to_end_shards_h4_and_uuid_tamper_gate(tmp_path, monkeypatch):
    locks = tmp_path / "locks"
    locks.mkdir()
    fake_here = tmp_path / "fake_track_h"
    fake_here.mkdir()
    fake_stage = fake_here / "run_stage.py"
    fake_stage.write_text(_fake_stage_script(ROOT, locks))
    fake_stage.chmod(0o755)

    assets = tmp_path / "assets"
    assets.mkdir()
    out = tmp_path / "pool_run"

    @contextmanager
    def fake_prepared_assets(_root, _dataset, _supplied=None):
        yield assets, {"origin": "fixture", "png_files": 0}

    monkeypatch.setattr(run_track_h, "HERE", fake_here)
    monkeypatch.setattr(run_track_h, "LOCK_ROOT", locks)
    monkeypatch.setattr(run_track_h, "inspect_package", lambda: "0" * 64)
    monkeypatch.setattr(run_track_h, "prepared_assets", fake_prepared_assets)
    monkeypatch.setattr(run_track_h, "check_device", lambda uuid: {
        "uuid": uuid, "index": 4 if uuid == GPU4 else 5, "name": "NVIDIA H20",
        "total_mib": 97871, "free_mib": 96000, "driver": "550.0",
    })
    monkeypatch.setattr(h20, "available_devices", lambda: {4: GPU4, 5: GPU5})
    monkeypatch.setattr(h20, "cuda_probe", lambda uuid, log: {"gpu_uuid": uuid})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{GPU4},{GPU5}")
    monkeypatch.setenv("MASTER_PORT", "29500")

    rc = run_track_h.main(
        ["--gpus", "4,5", "--stages", "H1", "H2", "H3", "H4", "--gpu-wait-seconds", "5", "--output", str(out)]
    )
    assert rc == 0
    assert os.environ["CUDA_VISIBLE_DEVICES"] == f"{GPU4},{GPU5}"

    session_receipt = score_h20_v5.verify_receipt(out / "completion.json")
    assert session_receipt["status"] == "PASS"
    assert session_receipt["kind"] == "sparseedit-track-h-gpu-pool-v5"
    assert {item["gpu_uuid"] for item in session_receipt["workloads"].values()} == {GPU4, GPU5}

    h1_sessions = json.loads((out / "H1" / "sessions.json").read_text())
    assert len(h1_sessions) == 2
    for entry in h1_sessions:
        for rel in entry["correctness"]["paths"].values():
            assert rel.startswith("shards/")
            assert (out / "H1" / rel).is_file()

    h4_verdict = json.loads((out / "H4" / "prediction.json").read_text())
    assert h4_verdict["status"] == "PASS"
    assert set(h4_verdict["gpu_uuids"]) <= {GPU4, GPU5}
    assert set(h4_verdict["group_gpu_uuids"]) == {"qwen_768", "qwen_1024", "flux_768", "flux_1024"}

    scores_path = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", ["score_h20_v5.py", str(out), "--output", str(scores_path)])
    assert score_h20_v5.main() == 0
    scores = json.loads(scores_path.read_text())
    assert scores["H4"]["status"] == "PASS"

    archive = out.with_name(out.name + "_receipts.tar.gz")
    checksum = out.with_name(out.name + "_receipts.tar.gz.sha256")
    assert archive.is_file() and checksum.is_file()

    # Tamper one held-out row's gpu_uuid in a sharded run and verify H4 rejects it.
    tampered = tmp_path / "tampered"
    shutil.copytree(out, tampered)
    h1_requests = json.loads((tampered / "H1" / "requests.json").read_text())
    for row in h1_requests:
        if row["split"] == "online_heldout":
            row["gpu_uuid"] = "GPU-99999999-9999-9999-9999-999999999999"
            break
    (tampered / "H1" / "requests.json").write_text(json.dumps(h1_requests))
    h1_completion = json.loads((tampered / "H1" / "completion.json").read_text())
    h1_completion.pop("output_sha256", None)
    h1_completion["output_sha256"] = hashes(tampered / "H1")
    (tampered / "H1" / "completion.json").write_text(json.dumps(h1_completion))
    tamper_verdict = score_h20_v5.score_h4(tampered, ROOT / "config/roofline_summary_v2.json")
    assert tamper_verdict["status"] == "BLOCKED"

    # Unsharded runs must still reject mismatched UUIDs across H1 and H2.
    unsharded = tmp_path / "unsharded"
    for phase, uuid in (("H1", GPU4), ("H2", GPU5)):
        stage_dir = unsharded / phase
        stage_dir.mkdir(parents=True)
        rows = json.loads((out / phase / "requests.json").read_text())
        for row in rows:
            row["gpu_uuid"] = uuid
        (stage_dir / "requests.json").write_text(json.dumps(rows))
        comp = {"phase": phase, "status": "PASS", "gpu_uuid": uuid}
        comp["output_sha256"] = hashes(stage_dir)
        (stage_dir / "completion.json").write_text(json.dumps(comp))
    unsharded_verdict = score_h20_v5.score_h4(unsharded, ROOT / "config/roofline_summary_v2.json")
    assert unsharded_verdict["status"] == "BLOCKED"


def test_gpu_pool_prints_failure_traceback_and_log_path(tmp_path, monkeypatch, capsys):
    locks = tmp_path / "locks"
    locks.mkdir()
    fake_here = tmp_path / "fake_track_h"
    fake_here.mkdir()
    fake_stage = fake_here / "run_stage.py"
    fake_stage.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "print('worker stderr: CUDA OOM / killed exit=-9', file=sys.stderr)\n"
        "raise ValueError('synthetic H20 failure: diffusers mismatch')\n"
    )
    fake_stage.chmod(0o755)

    assets = tmp_path / "assets"
    assets.mkdir()
    out = tmp_path / "failed_pool"

    @contextmanager
    def fake_prepared_assets(_root, _dataset, _supplied=None):
        yield assets, {"origin": "fixture", "png_files": 0}

    monkeypatch.setattr(run_track_h, "HERE", fake_here)
    monkeypatch.setattr(run_track_h, "LOCK_ROOT", locks)
    monkeypatch.setattr(run_track_h, "inspect_package", lambda: "0" * 64)
    monkeypatch.setattr(run_track_h, "prepared_assets", fake_prepared_assets)
    monkeypatch.setattr(run_track_h, "check_device", lambda uuid: {
        "uuid": uuid, "index": 4, "name": "NVIDIA H20",
        "total_mib": 97871, "free_mib": 96000, "driver": "550.0",
    })
    monkeypatch.setattr(h20, "available_devices", lambda: {4: GPU4})
    monkeypatch.setattr(h20, "cuda_probe", lambda uuid, log: {"gpu_uuid": uuid})

    rc = run_track_h.main(["--gpus", "4", "--stages", "H3", "--output", str(out)])
    assert rc == 1
    captured = capsys.readouterr()
    assert f"[pool] Output directory: {out.resolve()}" in captured.out
    assert "H3-1024.log" in captured.err
    assert "worker stderr: CUDA OOM / killed exit=-9" in captured.err
    assert "synthetic H20 failure: diffusers mismatch" in captured.err
    report = json.loads((out / "report.json").read_text())
    assert "synthetic H20 failure: diffusers mismatch" in report["workloads"]["H3-1024"]["error_summary"]


def test_gpu_pool_named_shards_h6_h7_collect_and_tamper_gate(tmp_path):
    scope = run_track_h.STAGES["H6"]
    out = tmp_path / "run_h6"
    records = []
    for idx, entry in enumerate(scope["shards"]):
        key = entry["key"]
        side = entry["resolution"]
        gpu_uuid = GPU4 if idx % 2 == 0 else GPU5
        shard_dir = out / "H6" / "shards" / key
        png = shard_dir / "768" / "case.png"
        png.parent.mkdir(parents=True, exist_ok=True)
        png.write_bytes(b"png")
        write(
            shard_dir / "requests.json",
            [{"gpu_uuid": gpu_uuid, "resolution": side, "png": "768/case.png"}],
        )
        write(shard_dir / "summary.json", {"shard": key, "resolution": side, "ok": True})
        write(
            shard_dir / "completion.json",
            {
                "phase": "H6",
                "status": "PASS",
                "gpu_uuid": gpu_uuid,
                "declared_scope": {"resolutions": [side], "shard": key},
            },
        )
        records.append(
            {
                "name": f"H6-{key}",
                "stage": "H6",
                "resolution": side,
                "shard_key": key,
                "model": entry["model"],
                "gpu_uuid": gpu_uuid,
                "status": "PASS",
            }
        )

    collected = gpu_pool.collect_shards(out, "H6", scope, records)
    assert collected["status"] == "PASS"
    assert set(collected["shards"]) == {"qwen-768", "flux-768", "flux-1024"}
    summary = json.loads((out / "H6" / "summary.json").read_text())
    assert set(summary) == {"qwen-768", "flux-768", "flux-1024"}
    requests = json.loads((out / "H6" / "requests.json").read_text())
    assert {r["png"] for r in requests} == {
        "shards/qwen-768/768/case.png",
        "shards/flux-768/768/case.png",
        "shards/flux-1024/768/case.png",
    }

    # Tampering declared shard name fails strict collection.
    comp_path = out / "H6" / "shards" / "flux-768" / "completion.json"
    tampered = json.loads(comp_path.read_text())
    tampered["declared_scope"]["shard"] = "wrong-shard"
    comp_path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="incorrect shard binding"):
        gpu_pool.collect_shards(out, "H6", scope, records)
