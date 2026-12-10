"""Profile steady step-10 Qwen (10%/20%) and FLUX (20%) runs with Nsight Compute or torch.profiler fallback."""

import argparse
from datetime import datetime, timezone
import gc
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from hopper_io import hashes, write


METRICS = (
    "dram__bytes_read.sum", "dram__bytes_write.sum",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
)

QWEN_NCU_TARGETS = (
    ("qwen_k20_direct", "qwen", 0.2, "direct"),
    ("qwen_k20_cond_persist_b1", "qwen", 0.2, "cond_persist_b1"),
    ("qwen_k20_masked_joint_cfg_b2", "qwen", 0.2, "masked_joint_cfg_b2"),
    ("qwen_k20_varlen_joint_cfg_b2", "qwen", 0.2, "varlen_joint_cfg_b2"),
    ("qwen_k10_cond_persist_b1", "qwen", 0.1, "cond_persist_b1"),
    ("qwen_k10_masked_joint_cfg_b2", "qwen", 0.1, "masked_joint_cfg_b2"),
)

FLUX_NCU_TARGETS = (
    ("flux_k20_direct", "flux", 0.2, "direct"),
    ("flux_k20_sparseedit_pack", "flux", 0.2, "sparseedit_pack"),
    ("flux_k20_sparseedit_pad64", "flux", 0.2, "sparseedit_pad64"),
)

FLUX_NCU_EXTENDED_TARGETS = (
    ("flux_k20_standard_fastops", "flux", 0.2, "standard_fastops"),
    ("flux_k20_pack_noproj", "flux", 0.2, "sparseedit_pack_noproj"),
)

ALL_FLUX_NCU_TARGETS = FLUX_NCU_TARGETS + FLUX_NCU_EXTENDED_TARGETS


def _flux_case_options(arm, ratio, trace):
    from run_stage import flux_options

    if arm == "sparseedit_pack_noproj":
        method, options = flux_options(ratio, "sparseedit_pack", trace)
        options["sparseedit_pack_projection"] = False
        return method, options, False
    check_batched = arm in ("sparseedit_pack", "sparseedit_pad64")
    method, options = flux_options(ratio, arm, trace)
    return method, options, check_batched


def _ensure_flux_768_trace(assets_root, destination, model, uuid, source_root, case):
    from h2_runtime.flux_native import native_worker
    from run_stage import run_flux_case

    trace = assets_root / "traces" / f"{case['case_tag']}.json"
    if trace.is_file():
        return trace
    witness_dir = Path(destination) / "_witness"
    witness_dir.mkdir(parents=True, exist_ok=True)
    with native_worker(
        model, gpu_uuid=uuid, profile=True, stage_memory=True,
        encoder_residency="resident", source_root=source_root,
    ) as worker:
        run_flux_case(worker, witness_dir, case, 768, 0.2, "trace_witness", None, collect=True)
    return witness_dir / "trace.json"


def request(model, destination, arm, *, backend="qwen", ratio=0.2):
    import torch
    from PIL import Image
    from run_stage import ASSETS, frozen_cases

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if backend == "flux":
        from h2_runtime.flux_native import load_bundle, native_worker
        from run_stage import run_flux_case

        root = ASSETS / "flux"
        load_bundle(root)
        case = frozen_cases(root, "calibration")[0]
        uuid = os.environ["CUDA_VISIBLE_DEVICES"]
        source_root = Path(__file__).resolve().parents[1] / "source"
        trace = _ensure_flux_768_trace(root, destination, model, uuid, source_root, case)
        method, opts, check_batched = _flux_case_options(arm, ratio, trace)
        with native_worker(
            model, gpu_uuid=uuid, profile=True, stage_memory=True,
            encoder_residency="resident", source_root=source_root, ncu_step=10,
        ) as worker:
            run_flux_case(
                worker, destination, case, 768, ratio, arm, trace,
                options_override=opts, method_override=method, check_batched_graph=check_batched,
            )
        return

    from run_stage import qwen_model, qwen_sparse
    from track_h_qwen.native import patch
    from track_h_qwen.frozen.qwen_image.sparseedit_native_pipeline import QwenSparseDenoiser

    case = frozen_cases(ASSETS / "qwen", "calibration")[0]
    pipeline, _ = qwen_model(torch, model)
    module = importlib.import_module(type(pipeline).__module__)

    def instrument(original):
        def forward(self, branch, **kwargs):
            if self.step == 10 and self.action == "sparse" and branch == "positive":
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
            output = original(self, branch, **kwargs)
            if self.step == 10 and self.action == "sparse" and branch == "negative":
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
            return output
        return forward

    with torch.inference_mode(), Image.open(case["input_path"]) as raw, \
            raw.convert("RGB").resize((768, 768)) as image, \
            patch(module, "calculate_dimensions", lambda original: lambda _area, r: original(768**2, r)):
        options = {"height": 768, "width": 768, "num_inference_steps": 28, "true_cfg_scale": 4.0,
                   "guidance_scale": 1.0, "generator": torch.Generator(device="cuda").manual_seed(110)}
        with patch(QwenSparseDenoiser, "_forward", instrument):
            qwen_sparse(torch, pipeline, options, image, case["instruction"], destination, ratio, arm, None)


def _collect_torch_profiler_fallback(targets, model, flux_model, out, env):
    """Run step-10 torch.profiler fallback across all requested Qwen/FLUX targets."""
    import torch
    from PIL import Image
    from h8_hopper_followups import _scheduler_step_profiler
    from run_stage import ASSETS, SEED, frozen_cases, qwen_model, qwen_sparse
    from track_h_qwen.native import patch

    qwen_targets = [item for item in targets if item[1] == "qwen"]
    flux_targets = [item for item in targets if item[1] == "flux"]
    profiles: dict[str, dict] = {}
    results: dict[str, str] = {}

    if qwen_targets:
        case = frozen_cases(ASSETS / "qwen", "calibration")[0]
        pipeline, _ = qwen_model(torch, Path(model))
        module = importlib.import_module(type(pipeline).__module__)
        options = {
            "height": 768,
            "width": 768,
            "num_inference_steps": 28,
            "true_cfg_scale": 4.0,
            "guidance_scale": 1.0,
        }
        try:
            with torch.inference_mode(), Image.open(case["input_path"]) as raw, \
                    raw.convert("RGB").resize((768, 768)) as image, \
                    patch(module, "calculate_dimensions", lambda original: lambda _area, r: original(768**2, r)):
                for name, _backend, ratio, arm in qwen_targets:
                    dest = out / name
                    dest.mkdir(parents=True, exist_ok=True)
                    holder: dict = {}
                    kwargs = {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)}
                    with _scheduler_step_profiler(torch, pipeline, target_step=10, label=name, result_holder=holder):
                        qwen_sparse(torch, pipeline, kwargs, image, case["instruction"], dest, ratio, arm, None)
                    if "profile" not in holder:
                        results[name] = "FAILED"
                        continue
                    profiles[name] = holder["profile"]
                    write(dest / "torch_profiler_step10.json", holder["profile"])
                    results[name] = "PASS"
        finally:
            del pipeline
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if flux_targets and flux_model is not None:
        from h2_runtime.flux_native import load_bundle, native_worker
        from run_stage import run_flux_case

        root = ASSETS / "flux"
        load_bundle(root)
        case = frozen_cases(root, "calibration")[0]
        uuid = env.get("CUDA_VISIBLE_DEVICES") or os.environ["CUDA_VISIBLE_DEVICES"]
        source_root = Path(__file__).resolve().parents[1] / "source"
        flux_prof_dir = out / "_flux_profiles"
        flux_prof_dir.mkdir(parents=True, exist_ok=True)
        trace = _ensure_flux_768_trace(root, out, Path(flux_model), uuid, source_root, case)
        seen: set[Path] = set()
        with native_worker(
            Path(flux_model),
            gpu_uuid=uuid,
            profile=True,
            stage_memory=True,
            encoder_residency="resident",
            source_root=source_root,
            profile_step=10,
            profile_dir=flux_prof_dir,
        ) as worker:
            for name, _backend, ratio, arm in flux_targets:
                dest = out / name
                dest.mkdir(parents=True, exist_ok=True)
                method, opts, check_batched = _flux_case_options(arm, ratio, trace)
                run_flux_case(
                    worker, dest, case, 768, ratio, arm, trace,
                    options_override=opts, method_override=method, check_batched_graph=check_batched,
                )
                new_files = sorted(set(flux_prof_dir.glob("req_*_step10.json")) - seen)
                if not new_files:
                    results[name] = "FAILED"
                    continue
                seen.update(new_files)
                profile_payload = json.loads(new_files[-1].read_text(encoding="utf-8"))
                profiles[name] = profile_payload
                write(dest / "torch_profiler_step10.json", profile_payload)
                results[name] = "PASS"

    write(
        out / "torch_profiler_fallback.json",
        {
            "schema_version": 1,
            "kind": "h5_torch_profiler_fallback",
            "step": 10,
            "targets": list(profiles),
            "profiles": profiles,
        },
    )
    return results


def _can_run_torch_profiler_fallback(model):
    import torch

    return Path(model).is_dir() and torch.cuda.is_available()


def run(model, out, env, *, flux_model=None, fallback_mode="auto"):
    out.mkdir()
    started = datetime.now(timezone.utc).isoformat()
    begin = perf_counter()
    executable = shutil.which("ncu")
    results = {}
    targets = list(QWEN_NCU_TARGETS)
    if flux_model is not None and Path(flux_model).is_dir():
        targets.extend(ALL_FLUX_NCU_TARGETS)
    denied = False
    used_fallback = None
    fallback_reason = None
    if executable:
        for name, backend, ratio, arm in targets:
            target_model = Path(flux_model) if backend == "flux" else Path(model)
            destination = out / name
            destination.mkdir(parents=True, exist_ok=True)
            cmd = [
                executable, "--target-processes", "all", "--profile-from-start", "off",
                "--graph-profiling", "node", "--replay-mode", "kernel", "--csv",
                "--metrics", ",".join(METRICS), "--log-file", str(destination / "metrics.csv"),
                sys.executable, str(Path(__file__).resolve()),
                "--backend", backend, "--ratio", str(ratio),
                str(target_model), str(destination), arm,
            ]
            with (destination / "ncu.log").open("x") as log:
                result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            report = (destination / "metrics.csv")
            output = (destination / "ncu.log").read_text(errors="replace")
            if report.is_file():
                output += report.read_text(errors="replace")
            denied = any(flag in output.lower() for flag in ("err_nvgpuctrperm", "permission", "not supported"))
            observed = report.is_file() and all(metric in output for metric in METRICS)
            results[name] = "PASS" if result.returncode == 0 and observed else "SKIPPED" if denied else "FAILED"
            if denied:
                fallback_reason = "ncu_permission_denied"
                break
    else:
        fallback_reason = "ncu_executable_missing"

    should_fallback = (executable is None or denied) and (
        fallback_mode == "force"
        or (fallback_mode == "auto" and _can_run_torch_profiler_fallback(model))
    )
    if should_fallback:
        used_fallback = "torch_profiler"
        results = _collect_torch_profiler_fallback(targets, model, flux_model, out, env)

    status = (
        "PASS"
        if results and set(results.values()) == {"PASS"}
        else "FAILED"
        if "FAILED" in results.values()
        else "SKIPPED"
    )
    (out / "review.md").write_text(
        f"# H5 Hardware / Step-10 Profiling\n\nStatus {status}"
        + (f" (fallback `{used_fallback}`: {fallback_reason})" if used_fallback else "")
        + ". Covers 768px step 10 across Qwen (10%/20%) and optional FLUX (20%) regimes.\n"
    )
    write(
        out / "completion.json",
        {
            "status": status,
            "gpu_uuid": env["CUDA_VISIBLE_DEVICES"],
            "ncu": executable,
            "fallback_mode": used_fallback,
            "fallback_reason": fallback_reason,
            "metrics": list(METRICS),
            "arms": results,
            "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "synchronized_wall_seconds": perf_counter() - begin,
            "output_sha256": hashes(out),
        },
    )
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "arm",
        choices=(
            "direct",
            "standard_fastops",
            "cond_persist_b1",
            "masked_joint_cfg_b2",
            "varlen_joint_cfg_b2",
            "sparseedit_pack",
            "sparseedit_pack_noproj",
            "sparseedit_pad64",
        ),
    )
    parser.add_argument("--backend", choices=("qwen", "flux"), default="qwen")
    parser.add_argument("--ratio", type=float, default=0.2)
    args = parser.parse_args()
    if os.environ.get("SPARSEEDIT_SINGLE_REQUEST") != "1":
        parser.error("launch through Track H's single-card lock")
    request(args.model, args.output, args.arm, backend=args.backend, ratio=args.ratio)
