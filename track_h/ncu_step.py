"""Profile steady step-10 Qwen (10%/20%) and FLUX (20%) runs with Nsight Compute."""

import argparse
from datetime import datetime, timezone
import importlib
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
        trace = root / "traces" / f"{case['case_tag']}.json"
        if not trace.is_file():
            raise FileNotFoundError(f"FLUX frozen trace missing for NCU: {trace}")
        uuid = os.environ["CUDA_VISIBLE_DEVICES"]
        source_root = Path(__file__).resolve().parents[1] / "source"
        with native_worker(
            model, gpu_uuid=uuid, profile=True, stage_memory=True,
            encoder_residency="resident", source_root=source_root, ncu_step=10,
        ) as worker:
            run_flux_case(worker, destination, case, 768, ratio, arm, trace)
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


def run(model, out, env, *, flux_model=None):
    out.mkdir()
    started = datetime.now(timezone.utc).isoformat()
    begin = perf_counter()
    executable = shutil.which("ncu")
    results = {}
    targets = list(QWEN_NCU_TARGETS)
    if flux_model is not None and Path(flux_model).is_dir():
        targets.extend(FLUX_NCU_TARGETS)
    if executable:
        for name, backend, ratio, arm in targets:
            target_model = Path(flux_model) if backend == "flux" else Path(model)
            destination = out / name
            destination.mkdir()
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
                break
    status = "PASS" if results and set(results.values()) == {"PASS"} else "FAILED" if "FAILED" in results.values() else "SKIPPED"
    (out / "review.md").write_text(
        f"# H5 Nsight Compute\n\nStatus {status}. The measured range covers 768px step 10 "
        "across Qwen (10%/20%) and optional FLUX (20%) regimes.\n"
    )
    write(out / "completion.json", {"status": status, "gpu_uuid": env["CUDA_VISIBLE_DEVICES"],
                                    "ncu": executable, "metrics": list(METRICS), "arms": results,
                                    "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                                    "synchronized_wall_seconds": perf_counter() - begin, "output_sha256": hashes(out)})
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "arm",
        choices=("direct", "cond_persist_b1", "masked_joint_cfg_b2", "varlen_joint_cfg_b2",
                 "sparseedit_pack", "sparseedit_pad64"),
    )
    parser.add_argument("--backend", choices=("qwen", "flux"), default="qwen")
    parser.add_argument("--ratio", type=float, default=0.2)
    args = parser.parse_args()
    if os.environ.get("SPARSEEDIT_SINGLE_REQUEST") != "1":
        parser.error("launch through Track H's single-card lock")
    request(args.model, args.output, args.arm, backend=args.backend, ratio=args.ratio)
