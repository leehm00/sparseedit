#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-command serial Hopper evaluation and result archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import socket
from statistics import mean
import subprocess
import sys
from threading import Event
from time import perf_counter
import traceback

import h20
from h20_assets import pinned_assets
from h20_workloads import assign_workloads, parse_indices
from hopper_io import seal_result, sha, verified_assets, write

ROOT = Path(__file__).resolve().parent
LOCK_ROOT = Path("/tmp")
DEFAULT_STAGES = ("H1", "H2", "H3", "H4")
STAGES = (*DEFAULT_STAGES, "H5")
DEFAULT_MODELS = {
    "qwen": "/mnt/sda1/models/Qwen-Image-Edit",
    "flux": "/mnt/sda1/experiments/flux_a40_kontext_28step_20260912/models/FLUX.1-Kontext-dev",
    "longcat": "/mnt/sda1/models/meituan-longcat/LongCat-Image-Edit",
}


def selected_stages(stages):
    if len(stages) != len(set(stages)):
        raise ValueError("duplicate stage selection")
    return tuple(stage for stage in STAGES if stage in stages)


def parse_device(uuid, listing, info, apps):
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid):
        raise ValueError("a full physical GPU UUID is required")
    matches = [row for row in csv.reader(info.splitlines(), skipinitialspace=True) if row and row[0] == uuid]
    if len(matches) != 1:
        raise ValueError("the requested GPU UUID is not uniquely present on this machine")
    _, idx, model, memory, free, driver = matches[0]
    if not re.search(r"\bH(?:20|200)\b", model):
        raise ValueError(f"Track H accepts an H20/H200 GPU, got {model}")
    expected = f"GPU {idx}: {model} (UUID: {uuid})"
    if expected not in {line.strip() for line in listing.splitlines() if not line.startswith(" ")}:
        raise ValueError("nvidia-smi -L does not match physical index, model and UUID")
    if re.search(rf"^\s+MIG .*\(UUID:", listing.split(expected, 1)[1].split("\nGPU ", 1)[0], re.MULTILINE):
        raise ValueError("Track H requires a complete physical GPU without MIG slices")
    compute = []
    for record in csv.reader(apps.splitlines(), skipinitialspace=True):
        if not record or record[0].strip() == "gpu_uuid":
            continue
        if len(record) != 2 or not record[0].startswith("GPU-") or not record[1].strip().isdigit():
            raise ValueError(f"unrecognized compute-process record: {record!r}")
        compute.append({"gpu_uuid": record[0].strip(), "pid": int(record[1])})
    active = [p for p in compute if p["gpu_uuid"] == uuid]
    if active:
        raise ValueError(f"selected GPU has compute processes {active}")
    return dict(gpu_uuid=uuid, physical_index=int(idx), model=model, total_mib=int(memory), free_mib=int(free),
                driver_version=driver, device_list=listing, compute_processes=compute, host=socket.gethostname())


def check_device(uuid):
    def smi(*argv):
        return subprocess.check_output(["nvidia-smi", *argv], text=True)
    return parse_device(
        uuid, smi("-L"),
        smi("--query-gpu=uuid,index,name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"),
        smi("--query-compute-apps=gpu_uuid,pid", "--format=csv"),
    )


@contextmanager
def admit_gpu(requested, use_h20):
    if use_h20:
        candidates = h20.available_uuids()
        if requested is not None:
            if requested not in candidates:
                raise ValueError(f"Requested UUID {requested} is outside the visible full H20 allocation")
            candidates = [requested]
    else:
        candidates = [requested]
    failures = []
    for uuid in candidates:
        with ExitStack() as stack:
            try:
                before = check_device(uuid)
                lock = stack.enter_context((LOCK_ROOT / f"gpu-{uuid}.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                under = check_device(uuid)
                if use_h20 and uuid not in h20.available_uuids():
                    raise ValueError(f"GPU {uuid} stopped qualifying as a visible full H20")
            except (ValueError, BlockingIOError) as exc:
                if requested is not None:
                    raise
                failures.append(f"{uuid}: {exc}")
                continue
            yield uuid, before, under
            return
    detail = "\n".join(failures) or "No full H20 UUID is visible in the current allocation"
    raise RuntimeError(f"No idle, lockable H20 GPU is available.\n{detail}")


def open_assets(args, scratch):
    if args.assets is None:
        return h20.prepared_assets(args.gedit, scratch)
    verify = pinned_assets if args.h20 else verified_assets
    return verify(args.assets.resolve(), scratch)


def stage_result(name, dest, returncode):
    path = dest / "completion.json"
    if not path.is_file():
        return dict(status="FAIL", returncode=returncode, reason="Stage produced no completion.json")
    try:
        data = json.loads(path.read_text())
    except (UnicodeError, json.JSONDecodeError):
        data = None
    if (not isinstance(data, dict) or data.get("phase") != name
            or not isinstance(data.get("status"), str) or not data["status"]):
        return dict(status="FAIL", returncode=returncode, reason="Invalid stage completion.json",
                    invalid_completion_sha256=sha(path))
    status = "FAIL" if returncode and data["status"] == "PASS" else data["status"]
    return dict(
        status=status, returncode=returncode, completion_sha256=sha(path),
        coverage_gaps=data.get("coverage_gaps", data.get("gaps", data.get("unsupported"))),
    )


def summaries(data):
    requests = data.get("requests", [])
    if isinstance(requests, dict):
        requests = list(requests.values())
    groups = {}
    for row in requests:
        if (not isinstance(row, dict) or row.get("warmup") or row.get("status") not in (None, "PASS")
                or row.get("timing_role") not in (None, "measurement")):
            continue
        value = row.get("request_wall_s", row.get("request_wall_seconds"))
        if not isinstance(value, (int, float)) or value <= 0:
            continue
        grouping = (row.get("model", "—"), str(row.get("resolution", row.get("side", "—"))),
                    str(row.get("arm", row.get("method", "unknown"))))
        groups.setdefault(grouping, []).append(value)
    return [(group, len(values), mean(values)) for group, values in sorted(groups.items())]


def report(output, receipt):
    lines = [
        "# SparseEdit Track H 实验结果", "",
        f"总状态 **{receipt['status']}**", "",
        "| 阶段 | 实测状态 | 退出码 | 收据 |",
        "|---|---|---:|---|",
    ]
    for name, row in receipt["stages"].items():
        rel = output / name / "completion.json"
        link = f"[completion.json]({name}/completion.json)" if rel.is_file() else "—"
        lines.append(f"| {name} | {row['status']} | {row.get('returncode', '—')} | {link} |")
    for name, row in receipt["stages"].items():
        if row.get("reason"):
            lines += ["", f"{name} · {row['reason']}"]
        if row.get("coverage_gaps"):
            gaps = json.dumps(row["coverage_gaps"], ensure_ascii=False)
            lines += ["", f"{name} 缺项见该阶段收据。", "", f"`{gaps}`"]
        path = output / name / "completion.json"
        if "completion_sha256" not in row:
            continue
        data = json.loads(path.read_text())
        table = summaries(data)
        if table:
            lines += ["", f"## {name} 同步请求墙钟", "",
                      "| 模型 | 分辨率 | 配置 | 请求数 | 均值（s） |", "|---|---|---|---:|---:|"]
            for group, n, value in table:
                lines.append(f"| {' | '.join(group)} | {n} | {value:.3f} |")
        if name == "H4" and data.get("comparisons"):
            lines += ["", "## H4 样本外预测", "",
                      "| 模型 | 分辨率 | 配置 | 状态 | MAPE |", "|---|---|---|---|---:|"]
            for item in data["comparisons"]:
                error = f"{item['mape_percent']:.3f}%" if "mape_percent" in item else "—"
                lines.append(f"| {item['model']} | {item['resolution']} | {item['runtime']} | {item['status']} | {error} |")
    if receipt.get("error"):
        lines += ["", "## 启动或执行错误", "", "```text", receipt["error"].rstrip(), "```"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def progress(output, receipt):
    temp = output / ".session_progress.json.tmp"
    temp.write_text(json.dumps(receipt["stages"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(output / "session_progress.json")


def run_child(argv, log, env, cancelled):
    options = dict(cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if cancelled is None:
        return subprocess.run(argv, **options).returncode
    with subprocess.Popen(argv, start_new_session=True, **options) as child:
        while child.poll() is None:
            if cancelled.wait(0.25):
                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(child.pid, sig)
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        continue
                    except ProcessLookupError:
                        pass
                    break
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                raise KeyboardInterrupt
        return child.returncode


def run_stages(args, models, assets, output, receipt, selection=None, cancelled=None):
    with admit_gpu(receipt["gpu_uuid"], args.h20) as (uuid, before, under):
        receipt.update(gpu_uuid=uuid, before_lock=before, under_lock=under)
        print(f"GPU {uuid} {under.get('model', '')} {output}", flush=True)
        if args.h20 and any(stage != "H4" for stage in receipt["stages"]):
            receipt["cuda_preflight"] = h20.cuda_probe(uuid, output / "h20_preflight.log")
        config = dict(models=models, gpu_uuid=uuid, assets=str(assets),
                      prior_results=str(output), run_mode=args.run_mode,
                      representative_sources=args.representative_sources,
                      include_int8_tradeoff=args.include_int8_tradeoff,
                      warmup_full_steps=args.warmup_full_steps)
        if selection:
            config.update(selection)
        if args.h20:
            config["attention_backend"] = h20.ATTENTION_BACKEND
        config_path = output / "run_config.json"
        write(config_path, config)
        progress(output, receipt)
        for stage in receipt["stages"]:
            if cancelled is not None and cancelled.is_set():
                raise KeyboardInterrupt
            dest = output / stage
            runner = ROOT / (stage.lower() + ".py")
            if not runner.is_file():
                receipt["stages"][stage] = {"status": "BLOCKED", "reason": "stage runner missing"}
                progress(output, receipt)
                continue
            write(output / f"{stage}_device.json", check_device(uuid))
            receipt["stages"][stage] = {"status": "RUNNING"}
            progress(output, receipt)
            print(f"START {stage} {output / (stage + '.log')}", flush=True)
            python = (args.qwen_python or sys.executable) if stage == "H1" else sys.executable
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid if stage != "H4" else "",
                   "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
                   "TRANSFORMERS_OFFLINE": "1", "SPARSEEDIT_SINGLE_REQUEST": "1"}
            if args.h20:
                env["DIFFUSION_ATTENTION_BACKEND"] = h20.ATTENTION_BACKEND
            with (output / f"{stage}.log").open("x") as log:
                rc = run_child([str(python), "-u", str(runner), "--config", str(config_path), "--output", str(dest)],
                               log, env, cancelled)
            receipt["stages"][stage] = stage_result(stage, dest, rc)
            progress(output, receipt)
            print(f"END {stage} {receipt['stages'][stage]['status']} {dest}", flush=True)
        receipt["after_stages"] = check_device(uuid)
    outcomes = [record["status"] for record in receipt["stages"].values()]
    receipt["status"] = "PASS" if all(status == "PASS" for status in outcomes) else "PARTIAL"


def finish_stages(receipt):
    for state in receipt["stages"].values():
        if state["status"] == "RUNNING":
            state["status"] = "INTERRUPTED" if receipt["status"] == "INTERRUPTED" else "FAIL"
        elif state["status"] == "PENDING":
            state["status"] = "BLOCKED"
    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()


def run_workloads(args, models, assets, output, receipt, assignments, devices):
    records = receipt["workloads"]
    cancelled = Event()
    for index, workloads in assignments.items():
        for workload in workloads:
            records[workload.name] = dict(
                phase="Track_H_workload", status="PENDING", physical_index=index, gpu_uuid=devices[index],
                batch_size=1, run_mode=args.run_mode, selection=workload.config,
                stages={stage: {"status": "PENDING"} for stage in workload.stages},
            )
    plan = {name: {"physical_index": row["physical_index"], "gpu_uuid": row["gpu_uuid"],
                   "stages": list(row["stages"])} for name, row in records.items()}
    write(output / "workload_plan.json", plan)

    def run_on_one_gpu(workloads):
        for workload in workloads:
            dest = output / "workloads" / workload.name
            dest.mkdir(parents=True)
            record = records[workload.name]
            record.update(status="FAIL", started_utc=datetime.now(timezone.utc).isoformat())
            started = perf_counter()
            try:
                if cancelled.is_set():
                    raise KeyboardInterrupt
                run_stages(args, models, assets, dest, record, workload.config, cancelled)
            except KeyboardInterrupt:
                record.update(status="INTERRUPTED", error="Interrupted by operator")
            except Exception:
                record["error"] = traceback.format_exc()
                print(record["error"], file=sys.stderr, flush=True)
            finally:
                record["wall_seconds"] = perf_counter() - started
                finish_stages(record)
                progress(dest, record)
                report(dest, record)
                write(dest / "completion.json", record)

    def cancel_on_termination(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, cancel_on_termination)
    try:
        with ThreadPoolExecutor(max_workers=len(assignments)) as pool:
            try:
                jobs = [pool.submit(run_on_one_gpu, workloads) for workloads in assignments.values()]
                for job in jobs:
                    job.result()
            except BaseException:
                cancelled.set()
                raise
    finally:
        signal.signal(signal.SIGTERM, previous)
    outcomes = {record["status"] for record in records.values()}
    receipt["status"] = "PASS" if outcomes == {"PASS"} else "FAIL" if outcomes == {"FAIL"} else "PARTIAL"


def write_workload_report(output, receipt):
    lines = ["# SparseEdit Track H 多卡实验结果", "", f"总状态 **{receipt['status']}**", "",
             "| 项目 | 物理卡 | GPU UUID | 状态 | 阶段 | 时长（s） |",
             "|---|---:|---|---|---|---:|"]
    for name, row in receipt["workloads"].items():
        states = ", ".join(f"{stage} {state['status']}" for stage, state in row["stages"].items())
        link = f"[{name}](workloads/{name}/report.md)" if (output / "workloads" / name / "report.md").is_file() else name
        lines.append(f"| {link} | {row['physical_index']} | {row['gpu_uuid']} | {row['status']} | {states} | "
                     f"{row.get('wall_seconds', 0):.1f} |")
    if receipt.get("unused_physical_indices"):
        indices = ", ".join(map(str, receipt["unused_physical_indices"]))
        lines += ["", f"本次可分配的比较组已全部分配，物理卡 {indices} 空闲于本次运行。"]
    lines += ["", "每组报告含同步请求墙钟和实际覆盖。分配到不同物理卡的组保留各自的计时与校准结果。"]
    if receipt.get("error"):
        lines += ["", "## 启动或执行错误", "", "```text", receipt["error"].rstrip(), "```"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_h5(args, models, assets, output, states, indices, devices):
    from h5 import selected_pair

    uuids = selected_pair(indices, devices)
    started = perf_counter()
    with ExitStack() as stack:
        witnesses = {}
        for uuid in sorted(uuids):
            _, before, under = stack.enter_context(admit_gpu(uuid, args.h20))
            witnesses[uuid] = {"before": before, "under_lock": under}
        for ordinal, uuid in enumerate(uuids):
            witnesses[uuid]["cuda_preflight"] = h20.cuda_probe(uuid, output / f"H5_gpu_{ordinal}_preflight.log")
        config = dict(models=models, assets=str(assets), run_mode=args.run_mode, gpu_uuids=uuids,
                      warmup_full_steps=args.warmup_full_steps, lock_witnesses=witnesses)
        config_path = output / "h5_config.json"
        write(config_path, config)
        dest = output / "H5"
        states["H5"] = {"status": "RUNNING", "gpu_uuids": uuids}
        env = {
            **os.environ, "CUDA_VISIBLE_DEVICES": ",".join(uuids),
            "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "DIFFUSION_ATTENTION_BACKEND": h20.ATTENTION_BACKEND,
        }
        with (output / "H5.log").open("x") as log:
            rc = run_child([sys.executable, "-u", str(ROOT / "h5.py"), "--config", str(config_path),
                            "--output", str(dest)], log, env, None)
        result = stage_result("H5", dest, rc)
        states["H5"] = {**result, "gpu_uuids": uuids, "locks": witnesses, "wall_seconds": perf_counter() - started}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h20", action="store_true", help="use the historical H20 server profile")
    gpu = p.add_mutually_exclusive_group()
    gpu.add_argument("--gpu-uuid")
    gpu.add_argument("-gpus", "--gpus", help="H20 physical indices, comma-separated")
    p.add_argument("--assets", type=Path)
    p.add_argument("--gedit", type=Path, default=h20.GEDIT, help="GEdit-Bench snapshot for --h20")
    p.add_argument("--output", type=Path)
    p.add_argument("--run-mode", choices=("cal3", "formal"), default="formal")
    p.add_argument("--stages", choices=STAGES, nargs="+", default=list(DEFAULT_STAGES))
    p.add_argument("--representative-sources", type=int, choices=(24, 48), default=24)
    p.add_argument("--include-int8-tradeoff", action="store_true",
                   help="measure the optional FLUX reference KV capacity comparison")
    p.add_argument("--dry-run", action="store_true")
    for name in DEFAULT_MODELS:
        p.add_argument(f"--{name}-model", type=Path)
    p.add_argument("--qwen-python", type=Path)
    args = p.parse_args(argv)
    cadence_file = ROOT / "warmup_promotion.json"
    args.warmup_full_steps = json.loads(cadence_file.read_text())["warmup_full_steps"] if cadence_file.is_file() else None
    stages = selected_stages(args.stages)
    single_stages = tuple(stage for stage in stages if stage != "H5")
    dual_stage = "H5" in stages
    indices = ()
    assignments = {}
    if args.gpus is not None:
        if not args.h20:
            p.error("--gpus requires the H20 profile")
        try:
            indices = parse_indices(args.gpus)
        except ValueError as exc:
            p.error(str(exc))
        if len(indices) > 1 and single_stages:
            assignments = assign_workloads(indices, single_stages)
            if not assignments:
                p.error("multiple GPUs require at least one of H1, H2 or H3 for the single-GPU comparisons")
    if dual_stage and (not args.h20 or len(indices) < 2):
        p.error("H5 requires --gpus with at least two distinct physical GPU indices")
    defaults = h20.MODELS if args.h20 else DEFAULT_MODELS
    models = {name: str(Path(getattr(args, f"{name}_model") or default).resolve())
              for name, default in defaults.items()}
    if args.h20 and args.output is None:
        args.output = h20.new_output()
    if not args.h20 and args.assets is None:
        p.error("manual execution requires --assets")
    if args.dry_run:
        with open_assets(args, None) as (_, identity):
            plan = {"stages": {s: (ROOT / (s.lower() + ".py")).is_file() for s in stages},
                    "asset_files": len(identity["files"]), "model_paths_present": {
                        name: Path(path).is_dir() for name, path in models.items()
                    }, "run_mode": args.run_mode, "include_int8_tradeoff": args.include_int8_tradeoff,
                    "warmup_full_steps": args.warmup_full_steps}
            if args.h20:
                plan.update(profile="h20", model_paths=models, planned_output=str(args.output),
                            asset_origin=identity.get("origin", str(args.assets)),
                            asset_manifest_sha256=identity.get("manifest_sha256"), **h20.environment())
            if indices:
                plan["physical_gpu_indices"] = indices
            if dual_stage:
                plan["h5_pair"] = indices[:2]
            if assignments:
                plan["workloads"] = {index: {work.name: list(work.stages) for work in items}
                                     for index, items in assignments.items()}
            print(json.dumps(plan, indent=2))
        return 0
    if not args.h20 and (not args.gpu_uuid or args.output is None):
        p.error("real execution requires --gpu-uuid and --output")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f"OUTPUT {output}", flush=True)
    exclude = {"payload_data", "frozen_assets_v2", "__pycache__", ".pytest_cache", ".git"}
    code = {
        path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(ROOT.rglob("*"))
        if path.is_file() and not path.is_symlink() and not (exclude & set(path.relative_to(ROOT).parts))
    }
    exported_commit = ROOT.parent / "SOURCE_COMMIT"
    version = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    commit = exported_commit.read_text().strip() if exported_commit.is_file() else version.stdout.strip()
    receipt = dict(
        phase="Track_H", status="FAIL", gpu_uuid=args.gpu_uuid, run_mode=args.run_mode, batch_size=1,
        started_utc=datetime.now(timezone.utc).isoformat(), stages={s: {"status": "PENDING"} for s in single_stages},
        source_sha256=code, git_commit=commit if re.fullmatch(r"[0-9a-f]{40}", commit) else None,
    )
    if assignments:
        receipt.pop("stages")
        receipt["workloads"] = {}
    if indices:
        receipt["requested_physical_indices"] = indices
    try:
        if args.h20:
            receipt.update(profile="h20", environment=h20.environment())
        with open_assets(args, output.parent) as (assets, identity):
            receipt["inputs"] = identity
            devices = h20.available_devices() if indices else {}
            missing = [index for index in indices if index not in devices]
            if missing:
                raise ValueError(f"Physical GPU indices outside the visible full H20 allocation: {missing}")
            if assignments:
                used = set(assignments) | (set(indices[:2]) if dual_stage else set())
                receipt["unused_physical_indices"] = [index for index in indices if index not in used]
                run_workloads(args, models, assets, output, receipt, assignments, devices)
            elif single_stages:
                if indices:
                    receipt["gpu_uuid"] = devices[indices[0]]
                run_stages(args, models, assets, output, receipt)
            if dual_stage:
                if assignments:
                    dual = dict(status="PENDING", physical_index=list(indices[:2]),
                                gpu_uuid=[devices[index] for index in indices[:2]], stages={})
                    receipt["workloads"]["dual-gpu-pipeline"] = dual
                    states = dual["stages"]
                else:
                    states = receipt["stages"]
                states["H5"] = {"status": "PENDING"}
                try:
                    run_h5(args, models, assets, output, states, indices, devices)
                except (ValueError, RuntimeError, BlockingIOError):
                    states["H5"] = {"status": "FAIL", "error": traceback.format_exc()}
                status = states["H5"]["status"]
                if assignments:
                    dual.update(status=status, wall_seconds=states["H5"].get("wall_seconds", 0))
                receipt["status"] = (
                    "PASS" if status == "PASS" and (not single_stages or receipt["status"] == "PASS")
                    else "FAIL" if status == "FAIL" and receipt["status"] == "FAIL"
                    else "PARTIAL"
                )
    except KeyboardInterrupt:
        receipt.update(status="INTERRUPTED", error="Interrupted by operator")
    except Exception:
        receipt["error"] = traceback.format_exc()
        print(receipt["error"], file=sys.stderr, flush=True)
    finally:
        if assignments:
            receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
            write_workload_report(output, receipt)
        else:
            finish_stages(receipt)
            progress(output, receipt)
            report(output, receipt)
        archive, checksum = seal_result(output, receipt)
        print(f"{receipt['status']}\n{output / 'report.md'}\n{archive}\n{checksum}", flush=True)
    return {"PASS": 0, "PARTIAL": 2, "INTERRUPTED": 130}.get(receipt["status"], 1)


if __name__ == "__main__":
    raise SystemExit(main())
