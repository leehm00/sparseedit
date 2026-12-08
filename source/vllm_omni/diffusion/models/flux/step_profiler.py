# SPDX-License-Identifier: Apache-2.0
"""Opt-in step-level PyTorch CUDA profiler helper for Hopper Track H8 diagnostics.

Zero-overhead when SPARSEEDIT_PROFILE_STEP or SPARSEEDIT_PROFILE_DIR is unset:
heavy torch imports are deferred until profiling is explicitly active.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
from typing import Any

_PROFILE_SEQ = 0

CATEGORIES: tuple[str, ...] = (
    "attention",
    "gemm_cublas",
    "norm_rope_elemwise",
    "copy_scatter_gather",
    "other",
)


def categorize_cuda_kernel(name: str) -> str:
    """Assign a CUDA kernel name to one of five non-overlapping diagnostic buckets."""
    lower = name.lower()
    if any(tok in lower for tok in ("flash", "fmha", "cudnn", "sdpa", "attention", "cutlassf")):
        return "attention"
    if any(tok in lower for tok in ("gemm", "cublas", "nvjet", "cutlass", "splitk", "wgmma", "mma")):
        return "gemm_cublas"
    if any(
        tok in lower
        for tok in (
            "rms",
            "layer_norm",
            "layernorm",
            "rotary",
            "rope",
            "silu",
            "gelu",
            "elementwise",
            "vectorized_elementwise",
            "unrolled_elementwise",
            "mul",
            "add",
            "fused_mod",
        )
    ):
        return "norm_rope_elemwise"
    if any(
        tok in lower
        for tok in (
            "copy",
            "memcpy",
            "memset",
            "scatter",
            "gather",
            "index_select",
            "index_copy",
            "cat",
            "permute",
            "transpose",
            "slice",
            "clone",
            "fill",
        )
    ):
        return "copy_scatter_gather"
    return "other"


def _event_us(evt: Any, primary: str, fallback: str) -> float:
    if hasattr(evt, primary):
        value = getattr(evt, primary)
        return float(value or 0.0)
    return float(getattr(evt, fallback, 0.0) or 0.0)


def summarize_torch_profiler(
    prof: Any,
    *,
    top_k: int = 25,
    label: str = "",
    step: int = 10,
) -> dict[str, Any]:
    """Summarize PyTorch profiler output by CUDA kernel bucket and top kernels."""
    import torch

    cuda_type = torch.autograd.DeviceType.CUDA
    cpu_type = torch.autograd.DeviceType.CPU
    averages = list(prof.key_averages())

    cuda_events = [evt for evt in averages if getattr(evt, "device_type", None) == cuda_type]
    if not cuda_events:
        # Fallback for mock or older profiler outputs that lack device_type=CUDA tags.
        cuda_events = [
            evt
            for evt in averages
            if getattr(evt, "device_type", None) != cpu_type
            and _event_us(evt, "self_device_time_total", "self_cuda_time_total") > 0.0
        ]

    categories_ms: dict[str, float] = {cat: 0.0 for cat in CATEGORIES}
    kernel_rows: list[dict[str, Any]] = []
    for evt in cuda_events:
        name = str(getattr(evt, "key", getattr(evt, "name", "<unknown>")))
        self_cuda_ms = _event_us(evt, "self_device_time_total", "self_cuda_time_total") / 1000.0
        cat = categorize_cuda_kernel(name)
        categories_ms[cat] += self_cuda_ms
        kernel_rows.append(
            {
                "name": name,
                "category": cat,
                "self_cuda_ms": self_cuda_ms,
                "count": int(getattr(evt, "count", 0) or 0),
            }
        )

    total_cuda_ms = sum(categories_ms.values())
    total_cpu_ms = (
        sum(
            float(getattr(evt, "self_cpu_time_total", 0.0) or 0.0)
            for evt in averages
            if getattr(evt, "device_type", None) == cpu_type
        )
        / 1000.0
    )

    categories_pct = {
        cat: (100.0 * val / total_cuda_ms) if total_cuda_ms > 0.0 else 0.0
        for cat, val in categories_ms.items()
    }
    kernel_rows.sort(key=lambda row: row["self_cuda_ms"], reverse=True)
    top_kernels = [
        {
            **row,
            "pct_cuda": (100.0 * row["self_cuda_ms"] / total_cuda_ms) if total_cuda_ms > 0.0 else 0.0,
        }
        for row in kernel_rows[:top_k]
    ]
    return {
        "label": str(label),
        "step": int(step),
        "total_cuda_ms": total_cuda_ms,
        "total_cpu_ms": total_cpu_ms,
        "categories_ms": categories_ms,
        "categories_pct": categories_pct,
        "top_kernels": top_kernels,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


@contextmanager
def flux_step_profiler_context(step: int, label: str = ""):
    """Opt-in context manager profiling or NCU-gating one FLUX step when env vars are set."""
    global _PROFILE_SEQ

    ncu_step_env = os.environ.get("SPARSEEDIT_NCU_STEP", "").strip()
    profile_step_env = os.environ.get("SPARSEEDIT_PROFILE_STEP", "").strip()
    profile_dir_env = os.environ.get("SPARSEEDIT_PROFILE_DIR", "").strip()
    want_ncu = bool(ncu_step_env) and int(step) == int(ncu_step_env)
    want_prof = bool(profile_step_env and profile_dir_env) and int(step) == int(profile_step_env)
    if not want_ncu and not want_prof:
        yield None
        return

    import torch

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if want_ncu and not want_prof:
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
        try:
            yield None
        finally:
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
        return

    _PROFILE_SEQ += 1
    seq = _PROFILE_SEQ
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
        torch.cuda.synchronize()
    with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
        yield prof
    if device.type == "cuda":
        torch.cuda.synchronize()
    summary = summarize_torch_profiler(prof, top_k=25, label=label, step=int(step))
    summary["seq"] = seq
    out_path = Path(profile_dir_env) / f"req_{seq:03d}_step{int(step)}.json"
    _atomic_write_json(out_path, summary)
