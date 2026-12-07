"""Profile one steady Qwen sparse step on a frozen calibration source."""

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


def request(model, destination, arm):
    import torch
    from PIL import Image
    from run_stage import ASSETS, frozen_cases, qwen_model, qwen_sparse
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
            patch(module, "calculate_dimensions", lambda original: lambda _area, ratio: original(768**2, ratio)):
        options = {"height": 768, "width": 768, "num_inference_steps": 28, "true_cfg_scale": 4.0,
                   "guidance_scale": 1.0, "generator": torch.Generator(device="cuda").manual_seed(110)}
        with patch(QwenSparseDenoiser, "_forward", instrument):
            qwen_sparse(torch, pipeline, options, image, case["instruction"], destination, .2, arm, None)


def run(model, out, env):
    out.mkdir()
    started = datetime.now(timezone.utc).isoformat()
    begin = perf_counter()
    executable = shutil.which("ncu")
    results = {}
    if executable:
        for arm in ("direct", "varlen_joint_cfg_b2"):
            destination = out / arm
            destination.mkdir()
            cmd = [
                executable, "--target-processes", "all", "--profile-from-start", "off",
                "--graph-profiling", "node", "--replay-mode", "kernel", "--csv",
                "--metrics", ",".join(METRICS), "--log-file", str(destination / "metrics.csv"),
                sys.executable, str(Path(__file__).resolve()), str(model), str(destination), arm,
            ]
            with (destination / "ncu.log").open("x") as log:
                result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            report = (destination / "metrics.csv")
            output = (destination / "ncu.log").read_text(errors="replace")
            if report.is_file():
                output += report.read_text(errors="replace")
            denied = any(flag in output.lower() for flag in ("err_nvgpuctrperm", "permission", "not supported"))
            observed = report.is_file() and all(metric in output for metric in METRICS)
            results[arm] = "PASS" if result.returncode == 0 and observed else "SKIPPED" if denied else "FAILED"
            if denied:
                break
    status = "PASS" if set(results.values()) == {"PASS"} else "FAILED" if "FAILED" in results.values() else "SKIPPED"
    (out / "review.md").write_text(
        f"# H5 Nsight Compute\n\nStatus {status}. The measured range covers native Qwen 768px step 10 "
        "for direct and varlen CFG. FLUX hardware counters require a worker-side range.\n"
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
    parser.add_argument("arm", choices=("direct", "varlen_joint_cfg_b2"))
    args = parser.parse_args()
    if os.environ.get("SPARSEEDIT_SINGLE_REQUEST") != "1":
        parser.error("launch through Track H's single-card lock")
    request(args.model, args.output, args.arm)
