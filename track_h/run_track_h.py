#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Execute the SparseEdit Track H v5 experiment on one physical H20."""
import argparse
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
import traceback
from uuid import uuid4

from h20_assets import DEFAULT_DATASET, asset_png, prepared_assets

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STAGES = {
    "H1": {"model": "qwen", "resolutions": [768, 1024],
           "fixed_arms": ["dense", "dense_graph", "direct", "ready", "cond_persist_b1", "varlen_joint_cfg_b2"],
           "online_arms": ["dense", "online_kb"],
           "online_control": "online_serial", "correctness": "forced actions and indices",
           "session_repetitions": {"cold": 1, "hot": 3},
           "sparse_cfg": {"varlen_joint_cfg_b2": "varlen_joint_cfg_b2", "online_kb": "varlen_joint_cfg_b2"},
           "heldout_sources": 48},
    "H2": {"model": "flux", "resolutions": [768, 1024, 1536],
           "fixed_arms": ["dense", "direct", "standard_fastops", "sparseedit_pack", "sparseedit_pad64"],
           "online_arms": ["dense", "online_pack", "online_pad64"], "online_resolutions": [768, 1024],
           "online_control": "online_serial", "session_repetitions": {"cold": 1, "hot": 3},
           "idle_prewarm_resolutions": [768, 1024], "heldout_sources": 48},
    "H3": {"model": "longcat", "resolutions": [1024],
           "fixed_arms": ["dense", "dense_graph", "direct", "ready", "sparse_graph"],
           "online_arms": ["dense", "online_kb"],
           "sparse_cfg": "serial", "heldout_sources": 48},
    "H4": {"models": ["flux", "qwen"], "resolutions": [768, 1024], "calibration_sources": 3,
           "calibration_budgets_pct": [10, 20, 35],
           "heldout_sources": 48, "threshold_mape_pct": 5, "protocol": "Hopper-calibrated transfer"},
}
DEFAULT_MODELS = {
    "qwen": "/data7/homie/models/Qwen-Image-Edit",
    "flux": "/data7/homie/models/FLUX.1-Kontext-dev",
    "longcat": "/data7/homie/models/LongCat-Image-Edit",
}
DEFAULT_OUTPUT = Path("/data7/homie/data/flux/results/flux-kontext/sparseedit-track-h")


def now():
    return datetime.now(timezone.utc).isoformat()


def inspect_package():
    """Bind dry runs and receipts to the exact shipped files."""
    from hopper_io import hashes, sha

    manifest = json.loads((ROOT / "package_manifest.json").read_text())
    current = hashes(ROOT, exclude_top_level=(".git",))
    current.pop("package_manifest.json")
    expected = {name: digest for name, digest in manifest["files"].items()
                if not asset_png(name) or name in current}
    if manifest["kind"] != "track-h-single-gpu-v5" or expected != current:
        difference = sorted(k for k in current.keys() | expected.keys() if current.get(k) != expected.get(k))
        raise ValueError(f"package content differs from manifest: {difference[:8]}")
    return sha(ROOT / "package_manifest.json")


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
    from h20 import available_devices

    devices = available_devices()
    selected = [candidate for ordinal, candidate in devices.items()
                if (index is None or index == ordinal) and (uuid is None or uuid == candidate)]
    failures = []
    for candidate in selected:
        with (Path("/tmp") / f"gpu-{candidate}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                receipt = check_device(candidate)
                if candidate not in available_devices().values():
                    raise ValueError(f"GPU {candidate} is outside the current allocation")
            except (ValueError, BlockingIOError) as error:
                failures.append(str(error))
                continue
            yield receipt
            return
    raise RuntimeError("No idle 96 GB H20 is available in the selected allocation." + " ".join(failures))


def run(args, stages, plan, assets):
    from h20 import cuda_probe, environment
    from hopper_io import seal_result, sha, write

    out = (args.output or DEFAULT_OUTPUT / f"h20-v5-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}").resolve()
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("choose an output directory outside the package")
    out.mkdir(parents=True)
    receipt = {"kind": "sparseedit-track-h-single-gpu-v5", "status": "FAILED", "started_utc": now(),
               "plan": plan, "environment": environment(), "stages": {}}
    start = perf_counter()
    try:
        with admit_gpu(args.gpu, args.gpu_uuid) as device:
            receipt["device"] = device
            receipt["cuda"] = cuda_probe(device["uuid"], out / "cuda_probe.log")
            env = {
                **os.environ, "CUDA_VISIBLE_DEVICES": device["uuid"], "SPARSEEDIT_GPU_INDEX": str(device["index"]),
                "SPARSEEDIT_SINGLE_REQUEST": "1", "VLLM_OMNI_ATTENTION_BACKEND": "TORCH_SDPA",
                "DIFFUSION_ATTENTION_BACKEND": "TORCH_SDPA", "PYTHONPATH": str(ROOT / "source"),
                "SPARSEEDIT_H20_ASSETS": str(assets),
            }
            for stage in stages:
                begin = perf_counter()
                with (out / f"{stage}.log").open("x") as log:
                    cmd = [sys.executable, "-u", str(HERE / "run_stage.py"), stage,
                           "--output", str(out.resolve()), "--mode", args.run_mode]
                    if stage != "H4":
                        model = plan["stages"][stage]["model"]
                        cmd.extend(("--model", str(Path(plan["model_paths"][model]).resolve())))
                    result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                path = out / stage / "completion.json"
                data = json.loads(path.read_text()) if path.is_file() else {}
                receipt["stages"][stage] = {
                    "status": data.get("status", "FAILED"), "exit_code": result.returncode,
                    "wall_seconds": perf_counter() - begin, "completion_sha256": sha(path) if data else None,
                }
            if args.ncu:
                from ncu_step import run as run_ncu

                try:
                    receipt["optional_H5"] = {"status": run_ncu(Path(args.qwen_model), out / "H5", env)}
                except Exception:
                    receipt["optional_H5"] = {"status": "FAILED", "traceback": traceback.format_exc()}
        terminal = {stage["status"] for stage in receipt["stages"].values()}
        receipt["status"] = "PASS" if terminal == {"PASS"} and all(
            stage["exit_code"] == 0 for stage in receipt["stages"].values()
        ) else "PARTIAL"
    except Exception:
        receipt["traceback"] = traceback.format_exc()
    receipt.update(finished_utc=now(), wall_seconds=perf_counter() - start)
    write(out / "report.json", receipt)
    archive, checksum = seal_result(out, receipt)
    print(archive, checksum, sep="\n")
    return 0 if receipt["status"] == "PASS" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int, help="physical H20 card index")
    device.add_argument("--gpu-uuid", help="physical H20 UUID")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-inputs", action="store_true", help="verify all frozen images during dry run")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="local GEdit-Bench Arrow snapshot")
    parser.add_argument("--assets", type=Path, help="verified v5 assets directory including the frozen PNGs")
    parser.add_argument("--ncu", action="store_true", help="collect optional hardware counters for Qwen step 10")
    parser.add_argument("--stages", nargs="+", choices=tuple(STAGES), default=list(STAGES))
    parser.add_argument("--run-mode", choices=("cal3", "formal"), default="formal")
    for name, path in DEFAULT_MODELS.items():
        parser.add_argument(f"--{name}-model", default=path)
    args = parser.parse_args()
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be a nonnegative physical index")
    if len(set(args.stages)) != len(args.stages):
        parser.error("duplicate stage selection")
    stages = [stage for stage in STAGES if stage in args.stages]
    if args.run_mode == "cal3":
        stages = [stage for stage in stages if stage != "H4"]
    if not stages:
        parser.error("H4 requires a formal run with H1 and H2 observations")
    if "H4" in stages and not {"H1", "H2"}.issubset(stages):
        parser.error("select H1 and H2 with H4 to measure both models' calibration and held-out requests")
    plan = {
        "hardware": {"family": "H20", "gpu_count": 1, "gpu_index": args.gpu},
        "gpu_uuid": args.gpu_uuid, "run_mode": args.run_mode,
        "model_paths": {name: getattr(args, f"{name}_model") for name in DEFAULT_MODELS},
        "stages": {stage: STAGES[stage] for stage in stages},
        "optional_H5": {"requested": args.ncu, "model": "qwen", "step": 10},
        "dataset": str(args.dataset), "assets_override": str(args.assets) if args.assets else None,
    }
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
        return run(args, stages, plan, assets)


if __name__ == "__main__":
    raise SystemExit(main())
