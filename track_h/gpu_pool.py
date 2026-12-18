# SPDX-License-Identifier: Apache-2.0
"""Dispatch complete comparison groups to available H20s."""

from collections import deque
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
from time import perf_counter, sleep

from hopper_io import hashes, sha, write

WORKLOAD_PRIORITY = {
    "H2-1024": 0,
    "H1-1024": 1,
    "H6-flux-1024": 2,
    "H2-1536": 3,
    "H2-768": 4,
    "H1-768": 5,
    "H6-flux-768": 6,
    "H7-routing-768": 7,
    "H7-teacache-toca-768": 8,
    "H7-ras-regione-768": 9,
    "H3-1024": 10,
    "H6-qwen-768": 11,
    "H5": 12,
    "H8-selector-a-768": 20,
    "H8-selector-b-768": 21,
    "H8-ext-heldout-768": 22,
    "H8-routing-heldout-768": 23,
    "H8-qwen-masked-1024": 24,
    "H8-flux-warm-1536": 25,
    "H8-qwen-masked-768": 26,
    "H8-diag-flux-1024": 27,
    "H8-diag-qwen-1024": 28,
    "H8-diag-longcat-1024": 29,
    "H9-ext-heldout-1024": 30,
    "H9-qwen-budget-1024": 31,
    "H9-longcat-budget-1024": 32,
    "H9-qwen-traj-masked-1024": 33,
    "H9-qwen-traj-masked-768": 34,
    "H9-longcat-warm-1024": 35,
    "H9-flux-pareto-1024": 36,
    "H9-selector-late-768": 37,
    "H9-flux-pareto-768": 38,
    "H10-fixed48-qwen-1024": 39,
    "H10-fixed48-flux-1024": 40,
    "H10-fixed48-longcat-1024": 41,
    "H10-fixed48-qwen-768": 42,
    "H10-fixed48-flux-768": 43,
    "H10-controller-route-768": 44,
    "H10-controller-step-768": 45,
    "H10-perlayer-768": 46,
    "H10-regret-grid-qwen-1024": 47,
    "H10-regret-grid-flux-1024": 48,
    "H10-regret-grid-longcat-1024": 49,
    "H10-regret-grid-qwen-768": 50,
    "H10-regret-grid-flux-768": 51,
    "H11-qwen-attention-1024": 52,
    "H11-qwen-attention-768": 53,
    "H12-flux-spatial-1024": 54,
    "H12-flux-spatial-1536": 55,
    "H12-flux-spatial-768": 56,
    "H12-flux-spatial-microbench": 57,
}


class GPUUnavailable(RuntimeError):
    pass


def workloads(stages, include_ncu):
    jobs = []
    for stage, scope in stages.items():
        if stage == "H4":
            continue
        if "shards" in scope:
            for entry in scope["shards"]:
                jobs.append(
                    dict(
                        name=f"{stage}-{entry['key']}",
                        stage=stage,
                        resolution=entry["resolution"],
                        shard_key=entry["key"],
                        model=entry["model"],
                    )
                )
        else:
            for side in scope["resolutions"]:
                jobs.append(dict(name=f"{stage}-{side}", stage=stage, resolution=side))
    if include_ncu:
        jobs.append(dict(name="H5", stage="H5", resolution=768))
    return sorted(jobs, key=lambda job: WORKLOAD_PRIORITY.get(job["name"], 99))


def _rewrite_session_entry(entry, relative):
    correctness = entry.get("correctness")
    if isinstance(correctness, dict) and isinstance(correctness.get("paths"), dict):
        return {
            **entry,
            "correctness": {
                **correctness,
                "paths": {
                    key: (relative / value).as_posix()
                    for key, value in correctness["paths"].items()
                },
            },
        }
    return entry


def collect_shards(out, stage, scope, records):
    directory = out / stage
    directory.mkdir(parents=True, exist_ok=True)
    named = "shards" in scope
    rows, sessions, shards, summaries = [], [], {}, {}
    for job in records:
        side = job["resolution"]
        shard_id = job["shard_key"] if named else str(side)
        relative = Path("shards") / shard_id
        shard = directory / relative
        completion = shard / "completion.json"
        if not completion.is_file():
            continue
        witness = json.loads(completion.read_text())
        decl = witness.get("declared_scope", {})
        if (witness.get("gpu_uuid") != job.get("gpu_uuid")
                or not job.get("gpu_uuid")
                or decl.get("resolutions") != [side]
                or (named and decl.get("shard") != shard_id)):
            raise ValueError(f"incorrect shard binding for {stage}-{shard_id}")
        shards[shard_id] = dict(
            path=completion.relative_to(directory).as_posix(),
            sha256=sha(completion),
            gpu_uuid=job["gpu_uuid"],
            status=witness["status"],
        )
        requests_path = shard / "requests.json"
        if requests_path.is_file():
            for row in json.loads(requests_path.read_text()):
                if row["gpu_uuid"] != job["gpu_uuid"] or row["resolution"] != side:
                    raise ValueError(f"incorrect request binding for {stage}-{shard_id}")
                rows.append({**row, "png": (relative / row["png"]).as_posix()})
        sessions_path = shard / "sessions.json"
        if sessions_path.is_file():
            for entry in json.loads(sessions_path.read_text()):
                sessions.append(_rewrite_session_entry(entry, relative))
        summary_path = shard / "summary.json"
        if summary_path.is_file():
            summaries[shard_id] = json.loads(summary_path.read_text())

    write(directory / "requests.json", rows)
    if sessions:
        write(directory / "sessions.json", sessions)
    if summaries:
        write(directory / "summary.json", summaries)

    expected_keys = (
        {entry["key"] for entry in scope["shards"]}
        if named
        else {str(side) for side in scope["resolutions"]}
    )
    all_passed = (
        bool(records)
        and all(job.get("status") == "PASS" for job in records)
        and set(shards) == expected_keys
        and all(info["status"] == "PASS" for info in shards.values())
    )
    if all_passed:
        status = "PASS"
    elif any(info["status"] == "PASS" for info in shards.values()) or rows:
        status = "PARTIAL"
    else:
        status = "FAILED"

    review_lines = [f"# Stage {stage}", "", f"Status `{status}`.", ""]
    for side_key, info in sorted(shards.items()):
        review_lines.append(
            f"- `{stage}-{side_key}`: `{info['status']}` on `{info['gpu_uuid']}`"
        )
    if not shards:
        review_lines.append("No completed shards were collected.")
    (directory / "review.md").write_text("\n".join(review_lines) + "\n", encoding="utf-8")

    unique_uuids = sorted({info["gpu_uuid"] for info in shards.values() if info.get("gpu_uuid")})
    receipt = dict(
        phase=stage,
        status=status,
        declared_scope=scope,
        shards=shards,
        gpu_uuids=unique_uuids,
    )
    if len(unique_uuids) == 1:
        receipt["gpu_uuid"] = unique_uuids[0]
    receipt["output_sha256"] = hashes(directory)
    write(directory / "completion.json", receipt)
    return dict(
        status=status,
        completion_sha256=sha(directory / "completion.json"),
        shards=shards,
    )


def run_pool(jobs, devices, lease_gpu, start, complete, progress, wait_seconds, *, poll_seconds=1.0):
    pending = deque(jobs)
    device_map = dict(devices)
    active = {}
    unavailable = {}
    idle_since = perf_counter()

    previous_sigterm = None
    if threading.current_thread() is threading.main_thread():
        def handle_sigterm(_signum, _frame):
            raise SystemExit(143)
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, handle_sigterm)

    try:
        while pending or active:
            for index, (job, process, lease) in list(active.items()):
                if process.poll() is None:
                    continue
                lease.close()
                del active[index]
                complete(job, process.returncode)
                progress()
                idle_since = perf_counter()
            for index, uuid in list(device_map.items()):
                if not pending:
                    break
                if uuid is None or index in active:
                    continue
                lease = ExitStack()
                with lease:
                    try:
                        device = lease.enter_context(lease_gpu(uuid))
                    except GPUUnavailable as error:
                        unavailable[index] = str(error)
                        continue
                    job = pending.popleft()
                    job.update(physical_gpu_index=index, gpu_uuid=uuid)
                    try:
                        process = start(job, device)
                    except GPUUnavailable as error:
                        unavailable[index] = str(error)
                        device_map[index] = None
                        job.pop("physical_gpu_index", None)
                        job.pop("gpu_uuid", None)
                        pending.appendleft(job)
                        progress()
                        continue
                    idle_since = perf_counter()
                    active[index] = (job, process, lease.pop_all())
                    unavailable.pop(index, None)
                    progress()
            if not active and pending:
                no_healthy_devices = not any(u is not None for u in device_map.values())
                if no_healthy_devices or perf_counter() - idle_since >= wait_seconds:
                    error_msg = (
                        "No selected GPU passed CUDA preflight"
                        if no_healthy_devices
                        else "No selected GPU became idle"
                    )
                    for job in pending:
                        job.update(status="BLOCKED", error=error_msg, unavailable_gpus=dict(unavailable))
                    progress()
                    return
            if pending or active:
                sleep(poll_seconds)
    finally:
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)
        for job, process, lease in active.values():
            stop_process(process)
            job.update(status="INTERRUPTED")
            lease.close()
        if active:
            progress()


def stop_process(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=10)
            break
        except subprocess.TimeoutExpired:
            continue
    process.wait()
