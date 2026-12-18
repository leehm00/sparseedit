#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Execute the SparseEdit Track H v5 experiment on one or more physical H20s."""
import argparse
import atexit
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from time import perf_counter
import traceback
from uuid import uuid4

from h20_assets import DEFAULT_DATASET, prepared_assets

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCK_ROOT = Path("/tmp")
DEFAULT_STAGES = ("H1", "H2", "H3", "H4", "H6", "H7")
STAGES = {
    "H1": {"model": "qwen", "resolutions": [768, 1024],
           "fixed_arms": ["dense", "dense_graph", "direct", "ready", "cond_persist_b1", "varlen_joint_cfg_b2"],
           "cal3_extra_arms": ["direct", "cond_persist_b1", "masked_joint_cfg_b2"],
           "online_arms": ["dense", "online_kb"],
           "online_control": "online_serial", "correctness": "forced actions and indices",
           "session_repetitions": {"cold": 1, "hot": 3},
           "sparse_cfg": {"varlen_joint_cfg_b2": "varlen_joint_cfg_b2", "online_kb": "varlen_joint_cfg_b2"},
           "heldout_sources": 48},
    "H2": {"model": "flux", "resolutions": [768, 1024, 1536],
           "fixed_arms": ["dense", "direct", "standard_fastops", "sparseedit_pack", "sparseedit_pad64"],
           "cal3_extra_arms": ["direct", "dense_graph"],
           "online_arms": ["dense", "online_pack", "online_pad64"], "online_resolutions": [768, 1024],
           "online_control": "online_serial", "session_repetitions": {"cold": 1, "hot": 3},
           "idle_prewarm_resolutions": [768, 1024], "heldout_sources": 48},
    "H3": {"model": "longcat", "resolutions": [1024],
           "fixed_arms": ["dense", "dense_graph", "direct", "ready", "sparse_graph"],
           "cal3_extra_arms": ["direct", "sparse_graph"],
           "online_arms": ["dense", "online_kb"],
           "sparse_cfg": "serial", "heldout_sources": 48},
    "H4": {"models": ["flux", "qwen"], "resolutions": [768, 1024], "calibration_sources": 3,
           "calibration_budgets_pct": [10, 20, 35],
           "heldout_sources": 48, "threshold_mape_pct": 5, "protocol": "Hopper-calibrated transfer"},
    "H6": {"models": ["qwen", "flux"], "resolutions": [768, 1024],
           "shards": [
               {"key": "qwen-768", "model": "qwen", "resolution": 768},
               {"key": "flux-768", "model": "flux", "resolution": 768},
               {"key": "flux-1024", "model": "flux", "resolution": 1024},
           ]},
    "H7": {"model": "flux", "resolutions": [768],
           "shards": [
               {"key": "teacache-toca-768", "model": "flux", "resolution": 768},
               {"key": "ras-regione-768", "model": "flux", "resolution": 768},
               {"key": "routing-768", "model": "flux", "resolution": 768},
           ]},
    "H8": {"models": ["qwen", "flux", "longcat"], "resolutions": [768, 1024, 1536],
           "shards": [
               {"key": "selector-a-768", "model": "flux", "resolution": 768},
               {"key": "selector-b-768", "model": "flux", "resolution": 768},
               {"key": "ext-heldout-768", "model": "flux", "resolution": 768},
               {"key": "routing-heldout-768", "model": "flux", "resolution": 768},
               {"key": "qwen-masked-768", "model": "qwen", "resolution": 768},
               {"key": "qwen-masked-1024", "model": "qwen", "resolution": 1024},
               {"key": "flux-warm-1536", "model": "flux", "resolution": 1536},
               {"key": "diag-qwen-1024", "model": "qwen", "resolution": 1024},
               {"key": "diag-flux-1024", "model": "flux", "resolution": 1024},
               {"key": "diag-longcat-1024", "model": "longcat", "resolution": 1024},
           ]},
    "H9": {"models": ["qwen", "flux", "longcat"], "resolutions": [768, 1024],
           "shards": [
               {"key": "longcat-budget-1024", "model": "longcat", "resolution": 1024},
               {"key": "qwen-budget-1024", "model": "qwen", "resolution": 1024},
               {"key": "ext-heldout-1024", "model": "flux", "resolution": 1024},
               {"key": "flux-pareto-768", "model": "flux", "resolution": 768},
               {"key": "flux-pareto-1024", "model": "flux", "resolution": 1024},
               {"key": "qwen-traj-masked-768", "model": "qwen", "resolution": 768},
               {"key": "qwen-traj-masked-1024", "model": "qwen", "resolution": 1024},
               {"key": "selector-late-768", "model": "flux", "resolution": 768},
               {"key": "longcat-warm-1024", "model": "longcat", "resolution": 1024},
           ]},
    "H10": {"models": ["qwen", "flux", "longcat"], "resolutions": [768, 1024],
            "shards": [
                {"key": "fixed48-flux-768", "model": "flux", "resolution": 768},
                {"key": "fixed48-flux-1024", "model": "flux", "resolution": 1024},
                {"key": "fixed48-qwen-768", "model": "qwen", "resolution": 768},
                {"key": "fixed48-qwen-1024", "model": "qwen", "resolution": 1024},
                {"key": "fixed48-longcat-1024", "model": "longcat", "resolution": 1024},
                {"key": "perlayer-768", "model": "flux", "resolution": 768},
                {"key": "controller-route-768", "model": "flux", "resolution": 768},
                {"key": "controller-step-768", "model": "flux", "resolution": 768},
                {"key": "regret-grid-flux-768", "model": "flux", "resolution": 768},
                {"key": "regret-grid-flux-1024", "model": "flux", "resolution": 1024},
                {"key": "regret-grid-qwen-768", "model": "qwen", "resolution": 768},
                {"key": "regret-grid-qwen-1024", "model": "qwen", "resolution": 1024},
                {"key": "regret-grid-longcat-1024", "model": "longcat", "resolution": 1024},
            ]},
    "H11": {"models": ["qwen"], "resolutions": [768, 1024],
            "shards": [
                {"key": f"qwen-attention-{side}", "model": "qwen", "resolution": side}
                for side in (768, 1024)
            ]},
    "H12": {"models": ["flux"], "resolutions": [768, 1024, 1536],
            "shards": [
                {"key": "flux-spatial-microbench", "model": "flux", "resolution": 1024},
                {"key": "flux-spatial-768", "model": "flux", "resolution": 768},
                {"key": "flux-spatial-1024", "model": "flux", "resolution": 1024},
                {"key": "flux-spatial-1536", "model": "flux", "resolution": 1536},
            ]},
}
DEFAULT_MODELS = {
    "qwen": "/data7/homie/models/Qwen-Image-Edit",
    "flux": "/data7/homie/models/FLUX.1-Kontext-dev",
    "longcat": "/data7/homie/models/LongCat-Image-Edit",
}
DEFAULT_OUTPUT = Path("/data7/homie/data/flux/results/flux-kontext/sparseedit-track-h")


def now():
    return datetime.now(timezone.utc).isoformat()


def parse_gpus(value):
    tokens = [token.strip() for token in value.split(",")]
    if not tokens or any(not re.fullmatch(r"0|[1-9][0-9]*", token) for token in tokens):
        raise ValueError("--gpus requires comma-separated distinct nonnegative physical GPU indices, e.g. 4,5,6,7")
    indices = [int(token) for token in tokens]
    if len(indices) != len(set(indices)):
        raise ValueError("--gpus requires comma-separated distinct nonnegative physical GPU indices, e.g. 4,5,6,7")
    return indices


def inspect_package():
    """Return the package manifest SHA-256 without enforcing directory-wide diff checks."""
    from hopper_io import sha

    manifest_path = ROOT / "package_manifest.json"
    if not manifest_path.is_file():
        return None
    return sha(manifest_path)


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=30)


def check_device(uuid):
    rows = csv.reader(smi("--query-gpu=uuid,index,name,memory.total,memory.free,driver_version",
                          "--format=csv,noheader,nounits").splitlines(), skipinitialspace=True)
    rows = [row for row in rows if row[0] == uuid]
    if len(rows) != 1:
        raise ValueError(f"GPU inventory does not identify {uuid} uniquely")
    _, index, name, total, free, driver = rows[0]
    if not re.search(r"\bH20\b", name) or int(total) < 90 * 1024:
        raise ValueError(f"Expected a 96 GB H20, observed {name}, {total} MiB")
    apps = csv.reader(smi("--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits").splitlines(),
                      skipinitialspace=True)
    active = [pid for gpu, pid in apps if gpu == uuid]
    if active:
        raise ValueError(f"GPU {uuid} has active compute processes {active}")
    return dict(uuid=uuid, index=int(index), name=name, total_mib=int(total), free_mib=int(free), driver=driver)


@contextmanager
def admit_gpu(index, uuid):
    import h20

    devices = h20.available_devices()
    selected = [candidate for ordinal, candidate in devices.items()
                if (index is None or index == ordinal) and (uuid is None or uuid == candidate)]
    failures = []
    for candidate in selected:
        with (LOCK_ROOT / f"gpu-{candidate}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                receipt = check_device(candidate)
                if candidate not in h20.available_devices().values():
                    raise ValueError(f"GPU {candidate} is outside the current allocation")
            except (ValueError, BlockingIOError) as error:
                failures.append(str(error))
                continue
            yield receipt
            return
    raise RuntimeError("No idle 96 GB H20 is available in the selected allocation." + " ".join(failures))


@contextmanager
def lease_gpu(uuid):
    import h20
    from gpu_pool import GPUUnavailable

    with (LOCK_ROOT / f"gpu-{uuid}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = check_device(uuid)
            if uuid not in h20.available_devices().values():
                raise ValueError(f"GPU {uuid} is outside the current allocation")
        except (ValueError, BlockingIOError) as error:
            raise GPUUnavailable(str(error)) from error
        yield device


def _prepare_output(requested):
    out = (requested or DEFAULT_OUTPUT / f"h20-v5-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}").resolve()
    if out.is_relative_to(ROOT.resolve()):
        raise ValueError("choose an output directory outside the package")
    out.mkdir(parents=True)
    return out


def _stage_env(assets, cuda_visible):
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": cuda_visible,
        "VLLM_OMNI_ATTENTION_BACKEND": "TORCH_SDPA",
        "DIFFUSION_ATTENTION_BACKEND": "TORCH_SDPA",
        "PYTHONPATH": str(ROOT / "source"),
        "SPARSEEDIT_H20_ASSETS": str(assets),
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONFAULTHANDLER": "1",
    }
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.pop("MASTER_PORT", None)
    return env


def _pick_gpu_port(gpu_index):
    base = 29500 + (int(gpu_index) % 16) * 100
    for port in range(base, base + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return base


def _failure_excerpt(log_path, completion_data=None, max_lines=45):
    text = ""
    if log_path.is_file():
        text = log_path.read_text(encoding="utf-8", errors="replace")
    tb = (completion_data or {}).get("traceback")
    reason = (completion_data or {}).get("reason")
    if not text.strip() and isinstance(tb, str) and tb.strip():
        text = tb
    if not text.strip() and isinstance(reason, str) and reason.strip():
        text = reason
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "", None
    summary = None
    if isinstance(tb, str) and tb.strip():
        tb_lines = [line.strip() for line in tb.splitlines() if line.strip()]
        if tb_lines:
            summary = tb_lines[-1]
    elif isinstance(reason, str) and reason.strip():
        summary = reason.strip()
    if not summary:
        for line in reversed(lines):
            stripped = line.strip()
            if "resource_tracker.py:" in stripped or stripped.startswith("warnings.warn("):
                continue
            summary = stripped
            break
        if not summary:
            summary = lines[-1].strip()
    return "\n".join(lines[-max_lines:]), summary


def _print_failure(prefix, name, status, returncode, log_path, excerpt):
    print(
        f"[{prefix}] ERROR {name} -> {status} (exit={returncode}, log={log_path})",
        file=sys.stderr,
        flush=True,
    )
    if excerpt:
        print(excerpt, file=sys.stderr, flush=True)


def run(args, stages, plan, assets):
    import h20
    from hopper_io import seal_result, sha, write

    out = _prepare_output(args.output)
    print(f"[track_h] Output directory: {out}", flush=True)
    receipt = {"kind": "sparseedit-track-h-single-gpu-v5", "status": "FAILED", "started_utc": now(),
               "plan": plan, "environment": h20.environment(), "stages": {}}
    start = perf_counter()
    try:
        with admit_gpu(args.gpu, args.gpu_uuid) as device:
            receipt["device"] = device
            receipt["cuda"] = h20.cuda_probe(device["uuid"], out / "cuda_probe.log")
            env = {
                **_stage_env(assets, device["uuid"]),
                "SPARSEEDIT_GPU_INDEX": str(device["index"]),
                "SPARSEEDIT_SINGLE_REQUEST": "1",
            }
            for stage in stages:
                begin = perf_counter()
                log_path = out / f"{stage}.log"
                print(f"[track_h] START {stage}", flush=True)
                if args.shards and "shards" in plan["stages"][stage]:
                    from gpu_pool import collect_shards

                    shard_jobs = []
                    exit_code = 0
                    with log_path.open("x") as log:
                        for entry in plan["stages"][stage]["shards"]:
                            shard_dir = out / stage / "shards" / entry["key"]
                            cmd = [
                                sys.executable, "-u", str(HERE / "run_stage.py"), stage,
                                "--output", str(out), "--mode", args.run_mode,
                                "--shard", entry["key"],
                                "--resolution", str(entry["resolution"]),
                                "--stage-dir", str(shard_dir),
                                "--model", str(Path(plan["model_paths"][entry["model"]]).resolve()),
                            ]
                            res = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                            comp_path = shard_dir / "completion.json"
                            comp_data = json.loads(comp_path.read_text()) if comp_path.is_file() else {}
                            shard_jobs.append({
                                "name": f"{stage}-{entry['key']}",
                                "stage": stage,
                                "resolution": entry["resolution"],
                                "shard_key": entry["key"],
                                "model": entry["model"],
                                "gpu_uuid": device["uuid"],
                                "status": comp_data.get("status", "FAILED") if res.returncode == 0 else "FAILED",
                            })
                            if res.returncode != 0:
                                exit_code = res.returncode
                    collected = collect_shards(out, stage, plan["stages"][stage], shard_jobs)
                    path = out / stage / "completion.json"
                    data = json.loads(path.read_text()) if path.is_file() else {}
                    status = collected["status"]
                    wall_seconds = perf_counter() - begin
                    print(f"[track_h] DONE  {stage} -> {status} ({wall_seconds:.1f}s)", flush=True)
                    stage_entry = {
                        "status": status, "exit_code": exit_code,
                        "wall_seconds": wall_seconds, "completion_sha256": collected["completion_sha256"],
                        "shards": collected["shards"],
                    }
                    if status != "PASS" or exit_code != 0:
                        excerpt, summary = _failure_excerpt(log_path, data)
                        if summary:
                            stage_entry["error_summary"] = summary
                        _print_failure("track_h", stage, status, exit_code, log_path, excerpt)
                    receipt["stages"][stage] = stage_entry
                    continue
                with log_path.open("x") as log:
                    cmd = [sys.executable, "-u", str(HERE / "run_stage.py"), stage,
                           "--output", str(out), "--mode", args.run_mode]
                    if stage in ("H6", "H8", "H9", "H10", "H11", "H12"):
                        cmd.extend((
                            "--qwen-model", str(Path(plan["model_paths"]["qwen"]).resolve()),
                            "--flux-model", str(Path(plan["model_paths"]["flux"]).resolve()),
                        ))
                        if stage in ("H8", "H9", "H10"):
                            cmd.extend(("--longcat-model", str(Path(plan["model_paths"]["longcat"]).resolve())))
                    elif stage != "H4":
                        model = plan["stages"][stage]["model"]
                        cmd.extend(("--model", str(Path(plan["model_paths"][model]).resolve())))
                    result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                path = out / stage / "completion.json"
                data = json.loads(path.read_text()) if path.is_file() else {}
                status = data.get("status", "FAILED")
                wall_seconds = perf_counter() - begin
                print(f"[track_h] DONE  {stage} -> {status} ({wall_seconds:.1f}s)", flush=True)
                stage_entry = {
                    "status": status, "exit_code": result.returncode,
                    "wall_seconds": wall_seconds, "completion_sha256": sha(path) if data else None,
                }
                if status != "PASS" or result.returncode != 0:
                    excerpt, summary = _failure_excerpt(log_path, data)
                    if not excerpt and stage == "H4" and (out / "H4" / "prediction.json").is_file():
                        pred = json.loads((out / "H4" / "prediction.json").read_text())
                        excerpt, summary = _failure_excerpt(log_path, pred)
                    if summary:
                        stage_entry["error_summary"] = summary
                    _print_failure("track_h", stage, status, result.returncode, log_path, excerpt)
                receipt["stages"][stage] = stage_entry
            if args.ncu:
                from ncu_step import run as run_ncu

                try:
                    receipt["optional_H5"] = {
                        "status": run_ncu(
                            Path(args.qwen_model), out / "H5", env, flux_model=Path(args.flux_model),
                        )
                    }
                except Exception:
                    receipt["optional_H5"] = {"status": "FAILED", "traceback": traceback.format_exc()}
                    print(receipt["optional_H5"]["traceback"], file=sys.stderr, flush=True)
        terminal = {stage["status"] for stage in receipt["stages"].values()}
        receipt["status"] = "PASS" if terminal == {"PASS"} and all(
            stage["exit_code"] == 0 for stage in receipt["stages"].values()
        ) else "PARTIAL"
    except Exception:
        receipt["traceback"] = traceback.format_exc()
        print(receipt["traceback"], file=sys.stderr, flush=True)
    receipt.update(finished_utc=now(), wall_seconds=perf_counter() - start)
    write(out / "report.json", receipt)
    archive, checksum = seal_result(out, receipt)
    print(archive, checksum, sep="\n")
    return 0 if receipt["status"] == "PASS" else 1


def run_pool_session(args, stages, plan, assets, gpu_indices):
    import h20
    from gpu_pool import GPUUnavailable, collect_shards, run_pool
    from hopper_io import seal_result, sha, write

    out = _prepare_output(args.output)
    print(f"[pool] Output directory: {out}", flush=True)
    receipt = {
        "kind": "sparseedit-track-h-gpu-pool-v5",
        "status": "FAILED",
        "started_utc": now(),
        "plan": plan,
        "environment": h20.environment(),
        "devices": {},
        "cuda": {},
        "workloads": {},
        "stages": {},
    }
    session_start = perf_counter()
    try:
        visible = h20.available_devices()
        missing = [index for index in gpu_indices if index not in visible]
        if missing:
            raise RuntimeError(
                f"Requested GPU indices {missing} are not available H20 devices; "
                f"available H20 indices: {sorted(visible)}"
            )
        devices = {index: visible[index] for index in gpu_indices}
        jobs = [dict(job, status="PENDING") for job in plan["workloads"]]
        gpu_stages = [stage for stage in stages if stage != "H4"]
        for stage in gpu_stages:
            (out / stage / "shards").mkdir(parents=True, exist_ok=True)

        def clean_job(job):
            return {key: value for key, value in job.items() if not key.startswith("_")}

        def progress():
            tmp = out / ".progress.json.tmp"
            tmp.write_text(
                json.dumps(
                    {"updated_utc": now(), "workloads": [clean_job(job) for job in jobs]},
                    indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False,
                ) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, out / "progress.json")

        def start(job, device):
            key = str(device["index"])
            if key not in receipt["cuda"]:
                try:
                    probe = h20.cuda_probe(device["uuid"], out / f"cuda_probe_gpu{device['index']}.log")
                except RuntimeError as error:
                    raise GPUUnavailable(str(error)) from error
                receipt["devices"][key] = device
                receipt["cuda"][key] = probe

            if job["stage"] == "H5":
                cmd = [
                    sys.executable, "-u", str(HERE / "run_stage.py"), "H5",
                    "--output", str(out), "--mode", args.run_mode,
                    "--model", str(Path(plan["model_paths"]["qwen"]).resolve()),
                    "--flux-model", str(Path(plan["model_paths"]["flux"]).resolve()),
                    "--stage-dir", str((out / "H5").resolve()),
                ]
            elif "shard_key" in job:
                model = job["model"]
                stage_dir = (out / job["stage"] / "shards" / job["shard_key"]).resolve()
                cmd = [
                    sys.executable, "-u", str(HERE / "run_stage.py"), job["stage"],
                    "--output", str(out), "--mode", args.run_mode,
                    "--shard", job["shard_key"],
                    "--resolution", str(job["resolution"]),
                    "--stage-dir", str(stage_dir),
                    "--model", str(Path(plan["model_paths"][model]).resolve()),
                ]
            else:
                model = plan["stages"][job["stage"]]["model"]
                stage_dir = (out / job["stage"] / "shards" / str(job["resolution"])).resolve()
                cmd = [
                    sys.executable, "-u", str(HERE / "run_stage.py"), job["stage"],
                    "--output", str(out), "--mode", args.run_mode,
                    "--resolution", str(job["resolution"]),
                    "--stage-dir", str(stage_dir),
                    "--model", str(Path(plan["model_paths"][model]).resolve()),
                ]

            env = {
                **_stage_env(assets, device["uuid"]),
                "SPARSEEDIT_GPU_INDEX": key,
                "SPARSEEDIT_SINGLE_REQUEST": "1",
                "MASTER_PORT": str(_pick_gpu_port(device["index"])),
            }
            with (out / f"{job['name']}.log").open("x") as log:
                process = subprocess.Popen(
                    cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True,
                )
            job.update(
                status="RUNNING",
                log=f"{job['name']}.log",
                started_utc=now(),
                _started_perf=perf_counter(),
            )
            print(f"[pool] START {job['name']} on GPU {device['index']} ({device['uuid']})", flush=True)
            return process

        def complete(job, returncode):
            wall_seconds = perf_counter() - job.pop("_started_perf")
            finished_utc = now()
            shard_sub = job.get("shard_key") or str(job["resolution"])
            path = (
                out / "H5" / "completion.json"
                if job["stage"] == "H5"
                else out / job["stage"] / "shards" / shard_sub / "completion.json"
            )
            data = json.loads(path.read_text()) if path.is_file() else {}
            status = data.get("status", "FAILED")
            if returncode != 0 and (
                (job["stage"] == "H5" and status in ("PASS", "SKIPPED"))
                or (job["stage"] != "H5" and status == "PASS")
            ):
                status = "FAILED"
            job.update(
                status=status,
                exit_code=returncode,
                finished_utc=finished_utc,
                wall_seconds=wall_seconds,
                completion_sha256=sha(path) if data else None,
            )
            print(
                f"[pool] DONE  {job['name']} on GPU {job['physical_gpu_index']} -> {status} ({wall_seconds:.1f}s)",
                flush=True,
            )
            if status not in ("PASS", "SKIPPED") or returncode != 0:
                log_path = out / job["log"]
                excerpt, summary = _failure_excerpt(log_path, data)
                if summary:
                    job["error_summary"] = summary
                _print_failure("pool", job["name"], status, returncode, log_path, excerpt)

        progress()
        run_pool(jobs, devices, lease_gpu, start, complete, progress, args.gpu_wait_seconds)

        for stage in gpu_stages:
            stage_jobs = [job for job in jobs if job["stage"] == stage]
            collected = collect_shards(out, stage, plan["stages"][stage], stage_jobs)
            receipt["stages"][stage] = {
                "status": collected["status"],
                "exit_code": 0 if collected["status"] == "PASS" else 1,
                "wall_seconds": sum(job.get("wall_seconds", 0.0) for job in stage_jobs),
                "completion_sha256": collected["completion_sha256"],
                "shards": collected["shards"],
            }

        if args.ncu:
            receipt["optional_H5"] = clean_job(next(job for job in jobs if job["stage"] == "H5"))

        if "H4" in stages:
            begin = perf_counter()
            h4_log = out / "H4.log"
            with h4_log.open("x") as log:
                cmd = [
                    sys.executable, "-u", str(HERE / "run_stage.py"), "H4",
                    "--output", str(out), "--mode", args.run_mode,
                ]
                result = subprocess.run(
                    cmd, stdout=log, stderr=subprocess.STDOUT, env=_stage_env(assets, ""),
                )
            path = out / "H4" / "completion.json"
            data = json.loads(path.read_text()) if path.is_file() else {}
            h4_status = data.get("status", "FAILED")
            h4_entry = {
                "status": h4_status,
                "exit_code": result.returncode,
                "wall_seconds": perf_counter() - begin,
                "completion_sha256": sha(path) if data else None,
            }
            if h4_status != "PASS" or result.returncode != 0:
                excerpt, summary = _failure_excerpt(h4_log, data)
                if not excerpt and (out / "H4" / "prediction.json").is_file():
                    pred = json.loads((out / "H4" / "prediction.json").read_text())
                    excerpt, summary = _failure_excerpt(h4_log, pred)
                if summary:
                    h4_entry["error_summary"] = summary
                _print_failure("pool", "H4", h4_status, result.returncode, h4_log, excerpt)
            receipt["stages"]["H4"] = h4_entry

        receipt["workloads"] = {job["name"]: clean_job(job) for job in jobs}
        terminal = {stage["status"] for stage in receipt["stages"].values()}
        receipt["status"] = "PASS" if terminal == {"PASS"} and all(
            stage["exit_code"] == 0 for stage in receipt["stages"].values()
        ) else "PARTIAL"
    except Exception:
        receipt["traceback"] = traceback.format_exc()
        print(receipt["traceback"], file=sys.stderr, flush=True)
    if receipt["status"] != "PASS":
        failed = [
            job for job in receipt["workloads"].values()
            if job.get("status") not in ("PASS", "SKIPPED")
        ]
        if failed:
            print("[pool] Failure summary:", file=sys.stderr, flush=True)
            for job in failed:
                detail = job.get("error_summary") or job.get("error") or "see log"
                log_ref = out / job["log"] if "log" in job else out
                print(
                    f"  - {job['name']} ({job.get('status')}): {detail} [{log_ref}]",
                    file=sys.stderr,
                    flush=True,
                )
    receipt.update(finished_utc=now(), wall_seconds=perf_counter() - session_start)
    write(out / "report.json", receipt)
    archive, checksum = seal_result(out, receipt)
    print(archive, checksum, sep="\n")
    return 0 if receipt["status"] == "PASS" else 1


def filter_stage_shards(stages, requested_shards):
    """Filter sharded stage scopes by requested shard keys (`key` or `STAGE:key`)."""
    if not requested_shards:
        return stages, {stage: STAGES[stage] for stage in stages}
    selected_stages = {}
    matched = set()
    for stage in stages:
        spec = STAGES[stage]
        if "shards" not in spec:
            selected_stages[stage] = spec
            continue
        filtered = []
        for entry in spec["shards"]:
            qualified = f"{stage}:{entry['key']}"
            if entry["key"] in requested_shards or qualified in requested_shards:
                filtered.append(entry)
                if entry["key"] in requested_shards:
                    matched.add(entry["key"])
                if qualified in requested_shards:
                    matched.add(qualified)
        if filtered:
            selected_stages[stage] = {
                **spec,
                "models": [m for m in spec.get("models", [spec.get("model")]) if any(e["model"] == m for e in filtered)],
                "resolutions": sorted({e["resolution"] for e in filtered}),
                "shards": filtered,
            }
    unknown = [token for token in requested_shards if token not in matched]
    if unknown:
        raise ValueError(f"unknown or unselected shard(s): {', '.join(unknown)}")
    return [stage for stage in stages if stage in selected_stages], selected_stages


def main(argv=None):
    from gpu_pool import workloads
    from h20 import patch_multiprocess_resource_tracker

    atexit.register(patch_multiprocess_resource_tracker)

    parser = argparse.ArgumentParser(description=__doc__)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int, help="physical H20 card index")
    device.add_argument("--gpu-uuid", help="physical H20 UUID")
    device.add_argument("--gpus", help="comma-separated physical H20 card indices for dynamic task pool")
    parser.add_argument("--gpu-wait-seconds", type=float, default=300.0,
                        help="seconds to wait for a busy GPU before blocking pending pool jobs")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-inputs", action="store_true", help="verify all frozen images during dry run")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="local GEdit-Bench Arrow snapshot")
    parser.add_argument("--assets", type=Path, help="verified v5 assets directory including the frozen PNGs")
    parser.add_argument("--ncu", action="store_true", help="collect optional hardware counters for Qwen step 10")
    parser.add_argument("--stages", nargs="+", choices=tuple(STAGES), default=list(DEFAULT_STAGES))
    parser.add_argument(
        "--shards", nargs="+", default=None,
        help="optional shard keys (or STAGE:SHARD) to run within selected sharded stages",
    )
    parser.add_argument("--run-mode", choices=("cal3", "formal"), default="formal")
    for name, path in DEFAULT_MODELS.items():
        parser.add_argument(f"--{name}-model", default=path)
    args = parser.parse_args(argv)
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be a nonnegative physical index")
    if not math.isfinite(args.gpu_wait_seconds) or args.gpu_wait_seconds < 0:
        parser.error("--gpu-wait-seconds must be finite and nonnegative")
    gpu_indices = None
    if args.gpus is not None:
        try:
            gpu_indices = parse_gpus(args.gpus)
        except ValueError as error:
            parser.error(str(error))
    if len(set(args.stages)) != len(args.stages):
        parser.error("duplicate stage selection")
    stages = [stage for stage in STAGES if stage in args.stages]
    if args.run_mode == "cal3":
        stages = [stage for stage in stages if stage != "H4"]
    if not stages:
        parser.error("H4 requires a formal run with H1 and H2 observations")
    if "H4" in stages and not {"H1", "H2"}.issubset(stages):
        parser.error("select H1 and H2 with H4 to measure both models' calibration and held-out requests")
    try:
        stages, selected_stages = filter_stage_shards(stages, args.shards)
    except ValueError as error:
        parser.error(str(error))
    if not stages:
        parser.error("no stages or shards matched the selection")
    hardware = (
        {
            "family": "H20",
            "gpu_count": len(gpu_indices),
            "physical_gpu_indices": gpu_indices,
            "scheduling": "dynamic_idle_pool",
        }
        if gpu_indices is not None
        else {"family": "H20", "gpu_count": 1, "gpu_index": args.gpu}
    )
    plan = {
        "hardware": hardware,
        "gpu_uuid": args.gpu_uuid,
        "run_mode": args.run_mode,
        "model_paths": {name: getattr(args, f"{name}_model") for name in DEFAULT_MODELS},
        "stages": selected_stages,
        "requested_shards": list(args.shards) if args.shards else None,
        "optional_H5": {"requested": args.ncu, "model": "qwen", "step": 10},
        "dataset": str(args.dataset),
        "assets_override": str(args.assets) if args.assets else None,
    }
    if (ROOT / ".git").exists():
        try:
            plan["git_revision"] = subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            plan["git_revision"] = None
    if gpu_indices is not None:
        plan["workloads"] = workloads(selected_stages, args.ncu)
    if (ROOT / "package_manifest.json").exists():
        plan["package_manifest_sha256"] = inspect_package()
    elif not args.dry_run or args.check_inputs:
        parser.error("run from a verified v5 Git checkout or delivery archive")
    if args.dry_run and not args.check_inputs:
        print(json.dumps(plan, indent=2))
        return 0
    with prepared_assets(ROOT, args.dataset, args.assets) as (assets, identity):
        plan["input_verification"] = identity
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        if gpu_indices is not None:
            return run_pool_session(args, stages, plan, assets, gpu_indices)
        return run(args, stages, plan, assets)


if __name__ == "__main__":
    raise SystemExit(main())
