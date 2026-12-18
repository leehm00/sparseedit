#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit H20 historical Paper Table 1 outputs and compute frozen CLIP scores.

This script implements the exact frozen CLIP semantic quality protocol
(`openai/clip-vit-base-patch32`, float32 eager, L2-normalized float64 cosine,
unscaled [-1, 1], seed-110 paired bootstrap CI) offline on NVIDIA H20 servers.
It discovers surviving historical Table 1 PNG sets across the repository's
historical runner schemas without blind full-tree image globs, optionally scores
Track H v5 / H8 runs (`--track-h-run`), and emits a compact Markdown report
directly to stdout for air-gapped copy-paste workflows.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
import csv
from dataclasses import dataclass, field
import hashlib
import importlib.metadata
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median
import sys
import time
from typing import Any, Callable


MODELS = ("LongCat-Image-Edit", "FLUX.1 Kontext Dev", "Qwen-Image-Edit")
BENCHMARKS = ("GEdit-Bench", "KontextBench")
METHODS = (
    "Dense",
    "Cache-DiT",
    "TeaCache",
    "RAS",
    "ToCa",
    "SpotEdit",
    "RegionE",
    "SparseEdit",
)
BENCHMARK_EXPECTED_CASES = {
    "GEdit-Bench": 606,
    "KontextBench": 1026,
}

# Exact Paper Table 1 (tab:main-results, thesis/content/5_experiment.tex L53-L95).
TABLE1_TARGETS: dict[tuple[str, str, str], dict[str, float | None]] = {
    # LongCat-Image-Edit · GEdit-Bench
    ("LongCat-Image-Edit", "GEdit-Bench", "Dense"): {"lpips": None, "psnr": None, "ssim": None, "latency_s": 49.19, "speedup": 1.000},
    ("LongCat-Image-Edit", "GEdit-Bench", "Cache-DiT"): {"lpips": 0.064, "psnr": 28.302, "ssim": 0.991, "latency_s": 28.45, "speedup": 1.729},
    ("LongCat-Image-Edit", "GEdit-Bench", "TeaCache"): {"lpips": 0.049, "psnr": 28.785, "ssim": 0.978, "latency_s": 23.35, "speedup": 2.107},
    ("LongCat-Image-Edit", "GEdit-Bench", "RAS"): {"lpips": 0.070, "psnr": 26.990, "ssim": 0.981, "latency_s": 32.11, "speedup": 1.532},
    ("LongCat-Image-Edit", "GEdit-Bench", "ToCa"): {"lpips": 0.052, "psnr": 30.471, "ssim": 0.977, "latency_s": 36.06, "speedup": 1.364},
    ("LongCat-Image-Edit", "GEdit-Bench", "SpotEdit"): {"lpips": 0.056, "psnr": 28.712, "ssim": 0.984, "latency_s": 32.23, "speedup": 1.526},
    ("LongCat-Image-Edit", "GEdit-Bench", "RegionE"): {"lpips": 0.048, "psnr": 30.078, "ssim": 0.991, "latency_s": 26.78, "speedup": 1.837},
    ("LongCat-Image-Edit", "GEdit-Bench", "SparseEdit"): {"lpips": 0.042, "psnr": 31.103, "ssim": 0.992, "latency_s": 22.25, "speedup": 2.211},
    # LongCat-Image-Edit · KontextBench
    ("LongCat-Image-Edit", "KontextBench", "Dense"): {"lpips": None, "psnr": None, "ssim": None, "latency_s": 49.16, "speedup": 1.000},
    ("LongCat-Image-Edit", "KontextBench", "Cache-DiT"): {"lpips": 0.082, "psnr": 24.403, "ssim": 0.909, "latency_s": 28.40, "speedup": 1.731},
    ("LongCat-Image-Edit", "KontextBench", "TeaCache"): {"lpips": 0.061, "psnr": 26.792, "ssim": 0.917, "latency_s": 29.94, "speedup": 1.642},
    ("LongCat-Image-Edit", "KontextBench", "RAS"): {"lpips": 0.075, "psnr": 24.455, "ssim": 0.897, "latency_s": 32.93, "speedup": 1.493},
    ("LongCat-Image-Edit", "KontextBench", "ToCa"): {"lpips": 0.079, "psnr": 24.394, "ssim": 0.905, "latency_s": 40.39, "speedup": 1.217},
    ("LongCat-Image-Edit", "KontextBench", "SpotEdit"): {"lpips": 0.052, "psnr": 29.212, "ssim": 0.926, "latency_s": 37.82, "speedup": 1.300},
    ("LongCat-Image-Edit", "KontextBench", "RegionE"): {"lpips": 0.058, "psnr": 27.086, "ssim": 0.917, "latency_s": 30.35, "speedup": 1.620},
    ("LongCat-Image-Edit", "KontextBench", "SparseEdit"): {"lpips": 0.050, "psnr": 30.342, "ssim": 0.933, "latency_s": 26.91, "speedup": 1.827},
    # FLUX.1 Kontext Dev · GEdit-Bench
    ("FLUX.1 Kontext Dev", "GEdit-Bench", "Dense"): {"lpips": None, "psnr": None, "ssim": None, "latency_s": 83.76, "speedup": 1.000},
    ("FLUX.1 Kontext Dev", "GEdit-Bench", "Cache-DiT"): {"lpips": 0.048, "psnr": 32.852, "ssim": 0.934, "latency_s": 36.06, "speedup": 2.323},
    ("FLUX.1 Kontext Dev", "GEdit-Bench", "TeaCache"): {"lpips": 0.077, "psnr": 28.125, "ssim": 0.924, "latency_s": 35.86, "speedup": 2.336},
    ("FLUX.1 Kontext Dev", "GEdit-Bench", "RAS"): {"lpips": 0.054, "psnr": 33.524, "ssim": 0.930, "latency_s": 47.78, "speedup": 1.753},
    ("FLUX.1 Kontext Dev", "GEdit-Bench", "ToCa"): {"lpips": 0.074, "psnr": 29.803, "ssim": 0.906, "latency_s": 60.61, "speedup": 1.382},
    ("FLUX.1 Kontext Dev", "GEdit-Bench", "SpotEdit"): {"lpips": 0.052, "psnr": 33.621, "ssim": 0.937, "latency_s": 43.99, "speedup": 1.904},
    ("FLUX.1 Kontext Dev", "GEdit-Bench", "RegionE"): {"lpips": 0.059, "psnr": 34.327, "ssim": 0.947, "latency_s": 36.28, "speedup": 2.309},
    ("FLUX.1 Kontext Dev", "GEdit-Bench", "SparseEdit"): {"lpips": 0.029, "psnr": 35.168, "ssim": 0.955, "latency_s": 32.72, "speedup": 2.560},
    # FLUX.1 Kontext Dev · KontextBench
    ("FLUX.1 Kontext Dev", "KontextBench", "Dense"): {"lpips": None, "psnr": None, "ssim": None, "latency_s": 83.77, "speedup": 1.000},
    ("FLUX.1 Kontext Dev", "KontextBench", "Cache-DiT"): {"lpips": 0.055, "psnr": 32.575, "ssim": 0.929, "latency_s": 43.93, "speedup": 1.907},
    ("FLUX.1 Kontext Dev", "KontextBench", "TeaCache"): {"lpips": 0.082, "psnr": 28.028, "ssim": 0.878, "latency_s": 45.48, "speedup": 1.842},
    ("FLUX.1 Kontext Dev", "KontextBench", "RAS"): {"lpips": 0.094, "psnr": 28.998, "ssim": 0.868, "latency_s": 50.34, "speedup": 1.664},
    ("FLUX.1 Kontext Dev", "KontextBench", "ToCa"): {"lpips": 0.062, "psnr": 29.638, "ssim": 0.898, "latency_s": 64.29, "speedup": 1.303},
    ("FLUX.1 Kontext Dev", "KontextBench", "SpotEdit"): {"lpips": 0.063, "psnr": 29.387, "ssim": 0.913, "latency_s": 49.86, "speedup": 1.680},
    ("FLUX.1 Kontext Dev", "KontextBench", "RegionE"): {"lpips": 0.058, "psnr": 31.215, "ssim": 0.913, "latency_s": 39.59, "speedup": 2.116},
    ("FLUX.1 Kontext Dev", "KontextBench", "SparseEdit"): {"lpips": 0.051, "psnr": 33.221, "ssim": 0.948, "latency_s": 36.81, "speedup": 2.276},
    # Qwen-Image-Edit · GEdit-Bench
    ("Qwen-Image-Edit", "GEdit-Bench", "Dense"): {"lpips": None, "psnr": None, "ssim": None, "latency_s": 109.85, "speedup": 1.000},
    ("Qwen-Image-Edit", "GEdit-Bench", "Cache-DiT"): {"lpips": 0.097, "psnr": 30.299, "ssim": 0.901, "latency_s": 57.69, "speedup": 1.904},
    ("Qwen-Image-Edit", "GEdit-Bench", "TeaCache"): {"lpips": 0.050, "psnr": 31.766, "ssim": 0.969, "latency_s": 57.06, "speedup": 1.925},
    ("Qwen-Image-Edit", "GEdit-Bench", "RAS"): {"lpips": 0.073, "psnr": 25.727, "ssim": 0.910, "latency_s": 73.92, "speedup": 1.486},
    ("Qwen-Image-Edit", "GEdit-Bench", "ToCa"): {"lpips": 0.075, "psnr": 25.956, "ssim": 0.919, "latency_s": 81.13, "speedup": 1.354},
    ("Qwen-Image-Edit", "GEdit-Bench", "SpotEdit"): {"lpips": 0.042, "psnr": 29.708, "ssim": 0.976, "latency_s": 68.31, "speedup": 1.608},
    ("Qwen-Image-Edit", "GEdit-Bench", "RegionE"): {"lpips": 0.041, "psnr": 29.355, "ssim": 0.979, "latency_s": 49.57, "speedup": 2.216},
    ("Qwen-Image-Edit", "GEdit-Bench", "SparseEdit"): {"lpips": 0.037, "psnr": 31.742, "ssim": 0.981, "latency_s": 49.13, "speedup": 2.236},
    # Qwen-Image-Edit · KontextBench
    ("Qwen-Image-Edit", "KontextBench", "Dense"): {"lpips": None, "psnr": None, "ssim": None, "latency_s": 109.91, "speedup": 1.000},
    ("Qwen-Image-Edit", "KontextBench", "Cache-DiT"): {"lpips": 0.050, "psnr": 29.897, "ssim": 0.916, "latency_s": 72.36, "speedup": 1.519},
    ("Qwen-Image-Edit", "KontextBench", "TeaCache"): {"lpips": 0.067, "psnr": 27.917, "ssim": 0.917, "latency_s": 57.70, "speedup": 1.905},
    ("Qwen-Image-Edit", "KontextBench", "RAS"): {"lpips": 0.052, "psnr": 28.716, "ssim": 0.924, "latency_s": 81.23, "speedup": 1.353},
    ("Qwen-Image-Edit", "KontextBench", "ToCa"): {"lpips": 0.068, "psnr": 26.408, "ssim": 0.909, "latency_s": 85.93, "speedup": 1.279},
    ("Qwen-Image-Edit", "KontextBench", "SpotEdit"): {"lpips": 0.097, "psnr": 23.854, "ssim": 0.876, "latency_s": 63.90, "speedup": 1.720},
    ("Qwen-Image-Edit", "KontextBench", "RegionE"): {"lpips": 0.061, "psnr": 27.825, "ssim": 0.928, "latency_s": 54.93, "speedup": 2.001},
    ("Qwen-Image-Edit", "KontextBench", "SparseEdit"): {"lpips": 0.049, "psnr": 30.158, "ssim": 0.926, "latency_s": 52.36, "speedup": 2.099},
}

ENCODER_ID = "openai/clip-vit-base-patch32"
METRIC_KEYS = ("preservation", "dense_fidelity", "text_alignment")

# Exact 8 pinned SHA-256 checksums from metric_manifest_v2.json.
FROZEN_CLIP_SHA256: dict[str, tuple[str, int]] = {
    "config.json": ("b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770", 4186),
    "preprocessor_config.json": ("910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd", 316),
    "tokenizer_config.json": ("34b7336e4bee12e0a9730eaf5189f582ef3c3eea5027f65730e5717256755aad", 592),
    "special_tokens_map.json": ("f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf", 389),
    "vocab.json": ("5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363", 862328),
    "merges.txt": ("f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85", 524657),
    "pytorch_model.bin": ("a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f", 605247071),
    "tokenizer.json": ("b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842", 2224041),
}

EXPECTED_PREPROCESSOR = {
    "crop_size": 224,
    "size": 224,
    "do_resize": True,
    "do_center_crop": True,
    "do_normalize": True,
    "resample": 3,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
}

# Curated historical H20 run directories relative to --data-root (/data7/homie/data).
CURATED_TABLE1_PATTERNS: tuple[str, ...] = (
    # LongCat · GEdit-Bench
    "longcat_gedit_five_method_*",
    "longcat_gedit_baselines_28step_*",
    "longcat_gedit_remaining_baselines_*",
    "longcat_gedit_teacache_midcurve_*",
    "longcat_gedit_ras_28step_*",
    "longcat_gedit_sparseedit_avd_28step_*",
    "longcat_gedit_sparseedit_velocity_reuse_28step_*",
    "longcat_gedit_balanced*",
    # LongCat · KontextBench
    "kontext_all_baselines_28step_full/longcat_*",
    "longcat_kontext_sparseedit_avd_28step_replay*",
    "longcat_kontext_sparseedit_avd_28step",
    "longcat_kontext_sparseedit_velocity_reuse_28step*",
    # FLUX · GEdit-Bench
    "flux_kontext_gedit_broad",
    "flux_kontext_gedit_full",
    "flux_kontext_gedit_all_defaults",
    "flux_kontext_gedit_broad_screen",
    "flux_gedit_sparseedit_replay",
    "flux/results/flux-kontext/gedit/*",
    "flux/results/flux-kontext/gedit/*/*",
    "flux/results/flux-kontext/*/*/*",
    # FLUX · KontextBench
    "flux_kontext_kbench_broad_full",
    "flux_kontext_bench_broad",
    "flux_kontext_sparseedit_replay",
    "flux/results/flux-kontext/kontext*/*",
    # Qwen · GEdit-Bench
    "gedit_cfg4_native_baselines_28_full",
    "gedit_28_baseline_methods_full",
    "gedit_28_cache_backend_sweep_full",
    "gedit_baseline_cache_backends_full_with_toca",
    "gedit_bench_baseline_cache_backends_*",
    "gedit_qwen_edit_cache_selected_cfgoff_full",
    "gedit_spotedit_regione_broad_en606*",
    "gedit_spotedit_regione_broad_full*",
    "gedit_spotedit_regione_selected_full",
    "gedit_ras_*",
    "gedit_sparseedit_avd_*",
    "gedit_sparseedit_native_full_final_v1_*",
    "gedit_sparseedit_v2_*",
    "gedit_sparseedit_cond_*",
    # Qwen · KontextBench
    "kontext_all_baselines_28step_full/qwen_*",
    "qwen_kontext_sparseedit_avd_28step*",
    "qwen_kontext_sparseedit_velocity_reuse_28step*",
    "kontext_qwen_edit_*",
    "kontext_bench_baseline_*",
    "kontext_warmup_*",
)

DEBUG_EXACT_NAMES = frozenset({
    "smoke",
    "dryrun",
    "dry_run",
    "dense_one_case",
    "debug",
    "test",
    "tiny",
    "preview",
})

DEBUG_SKIP_TOKENS = (
    "debug_",
    "_smoke",
    "_dryrun",
    "dry_run",
    "_pilot",
    "_tiny",
    "_preview",
    "_xxx",
    "dense_one_case",
    "_small",
)

SUPPORTED_METHOD_STRATEGIES: dict[str, tuple[str, ...]] = {
    "teacache": ("baseline", "teacache"),
    "cachedit": ("baseline", "cachedit"),
    "toca": ("toca_dit", "toca"),
    "regione": ("regione",),
    "spotedit": ("spotedit_paper", "spotedit_source"),
    "ras": ("ras_official", "ras_intended", "ras_high_std", "ras_low_std"),
}

SHALLOW_SKIP_DIRS = frozenset({
    "runs",
    "frontier",
    "source_images",
    "logs",
    "shards",
    "cal3",
    "768",
    "1024",
    "1536",
    "sparseedit-track-h",
    "dense_pair_eval",
    "metrics",
    "offline_route_analysis",
    "full_dataset_replay",
})

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT / "track_h") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "track_h"))


# ---------------------------------------------------------------------------
# Pure Math, Statistics, and Formatting Helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_float(val: Any) -> float | None:
    if val in (None, "", "N/A", "nan", "NaN", "-"):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(out):
        return None
    return out


def safe_finite_float(val: Any) -> float | None:
    out = safe_float(val)
    if out is None or not math.isfinite(out):
        return None
    return out


def normalize_features(values: Any):
    import numpy as np

    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("embedding must be a finite 1D vector")
    norm = float(np.linalg.norm(x))
    if not norm > 0.0:
        raise ValueError("embedding must have nonzero norm")
    return x / norm


def metric_scores(output: Any, source: Any | None, dense: Any | None, text: Any | None) -> dict[str, float | None]:
    import numpy as np

    out = normalize_features(output)
    results: dict[str, float | None] = {}
    for key, ref_vec in (("preservation", source), ("dense_fidelity", dense), ("text_alignment", text)):
        if ref_vec is None:
            results[key] = None
            continue
        ref = normalize_features(ref_vec)
        if ref.shape != out.shape:
            raise ValueError(f"embedding dimension mismatch for {key}: {ref.shape} vs {out.shape}")
        results[key] = float(np.clip(np.dot(out, ref), -1.0, 1.0))
    return results


def bootstrap_mean(values: list[float], *, resamples: int = 5000, seed: int = 110) -> dict[str, Any]:
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("bootstrap requires nonempty finite values")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(resamples, len(arr)))
    boot = arr[idx].mean(axis=1)
    q = np.quantile(boot, [0.025, 0.975]).tolist()
    return {
        "mean": float(arr.mean()),
        "CI95": [float(q[0]), float(q[1])],
        "negative_cases": int((arr < 0.0).sum()),
        "n": int(len(arr)),
    }


def _slugify_task(text: Any) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(text or "").strip().lower()).strip("._-")
    return cleaned


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_(none)_\n"
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    fmt = lambda cells: "| " + " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells)) + " |"
    return "\n".join([fmt(headers), sep, *(fmt(r) for r in rows)]) + "\n"


def _fmt_float(val: float | None, digits: int = 4, default: str = "-") -> str:
    if val is None:
        return default
    if math.isinf(val):
        return "inf" if val > 0 else "-inf"
    if not math.isfinite(val):
        return default
    return f"{val:.{digits}f}"


GLOBAL_TASK_TYPES = frozenset({"background_change", "style_change", "tone_transfer"})


def _compute_pair_ssim_and_exact(out_path: Path, dense_path: Path, *, same_sha: bool = False) -> tuple[float, bool]:
    """Compute Gaussian-windowed RGB SSIM and exact pixel equality between two PNG paths."""
    import numpy as np
    from PIL import Image

    if same_sha or out_path.resolve() == dense_path.resolve():
        return 1.0, True
    with Image.open(dense_path) as d_im:
        d_rgb = d_im.convert("RGB")
        d_size = d_rgb.size
        b_u8 = np.asarray(d_rgb, dtype=np.uint8)
    with Image.open(out_path) as o_im:
        o_rgb = o_im.convert("RGB")
        same_size = o_rgb.size == d_size
        if not same_size:
            o_rgb = o_rgb.resize(d_size, Image.Resampling.BICUBIC)
        a_u8 = np.asarray(o_rgb, dtype=np.uint8)
    if same_size and np.array_equal(a_u8, b_u8):
        return 1.0, True
    a = a_u8.astype(np.float64)
    b = b_u8.astype(np.float64)
    coords = np.arange(11, dtype=np.float64) - 5.0
    kern = np.exp(-(coords ** 2) / (2.0 * 1.5 * 1.5))
    kern /= kern.sum()

    def _conv(stack: np.ndarray) -> np.ndarray:
        k = len(kern)
        if stack.shape[0] < k or stack.shape[1] < k:
            return np.mean(stack, axis=(0, 1), keepdims=True)
        h_lim = stack.shape[1] - k + 1
        horiz = np.zeros((stack.shape[0], h_lim, stack.shape[2]), dtype=np.float64)
        for idx_k, w_k in enumerate(kern):
            horiz += float(w_k) * stack[:, idx_k : idx_k + h_lim, :]
        v_lim = stack.shape[0] - k + 1
        vert = np.zeros((v_lim, h_lim, stack.shape[2]), dtype=np.float64)
        for idx_k, w_k in enumerate(kern):
            vert += float(w_k) * horiz[idx_k : idx_k + v_lim, :, :]
        return vert

    c = a.shape[2]
    blurred = _conv(np.concatenate([a, b, a * a, b * b, a * b], axis=2))
    ux = blurred[..., :c]
    uy = blurred[..., c : 2 * c]
    exx = blurred[..., 2 * c : 3 * c]
    eyy = blurred[..., 3 * c : 4 * c]
    exy = blurred[..., 4 * c : 5 * c]
    sxx = np.maximum(0.0, exx - ux * ux)
    syy = np.maximum(0.0, eyy - uy * uy)
    sxy = exy - ux * uy
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    num = (2.0 * ux * uy + c1) * (2.0 * sxy + c2)
    den = (ux * ux + uy * uy + c1) * (sxx + syy + c2)
    return float(np.mean(num / den)), False


def _fmt_signed_ci(delta: dict[str, Any] | None, digits: int = 4) -> str:
    if not delta:
        return "-"
    lo, hi = delta["CI95"]
    return f"{delta['mean']:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _is_debug_name(name: str) -> bool:
    low = name.lower()
    if low in DEBUG_EXACT_NAMES or any(tok in low for tok in DEBUG_SKIP_TOKENS):
        return True
    if re.search(r"(?:^|_)limit\d+", low):
        return True
    return False


# ---------------------------------------------------------------------------
# Frozen CLIP Discovery, SHA-256 Verification, Cache & Scorer
# ---------------------------------------------------------------------------


def verify_clip_model_dir(local_dir: Path) -> dict[str, Any]:
    """Validate local openai/clip-vit-base-patch32 directory and 8 SHA-256 pins."""
    resolved = local_dir.resolve()
    required_core = (
        "config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    )
    missing: list[str] = [name for name in required_core if not (resolved / name).is_file()]
    weight_files = [name for name in ("pytorch_model.bin", "model.safetensors") if (resolved / name).is_file()]
    if not weight_files:
        missing.append("pytorch_model.bin or model.safetensors")

    config: dict[str, Any] = {}
    if (resolved / "config.json").is_file():
        try:
            config = json.loads((resolved / "config.json").read_text(encoding="utf-8"))
        except Exception as exc:
            missing.append(f"invalid config.json ({exc})")
    if config:
        vision = config.get("vision_config", {})
        text = config.get("text_config", {})
        arch_ok = (
            config.get("model_type") == "clip"
            and config.get("projection_dim") == 512
            and vision.get("patch_size") == 32
            and vision.get("hidden_size") == 768
            and vision.get("image_size") == 224
            and text.get("hidden_size") == 512
            and text.get("max_position_embeddings") == 77
        )
        if not arch_ok:
            missing.append("config does not match openai/clip-vit-base-patch32 architecture")

    preproc: dict[str, Any] = {}
    if (resolved / "preprocessor_config.json").is_file():
        try:
            preproc = json.loads((resolved / "preprocessor_config.json").read_text(encoding="utf-8"))
        except Exception as exc:
            missing.append(f"invalid preprocessor_config.json ({exc})")
    if preproc:
        for k, v in EXPECTED_PREPROCESSOR.items():
            actual = preproc.get(k)
            if k == "size" and isinstance(actual, dict):
                actual = actual.get("shortest_edge")
            if k == "crop_size" and isinstance(actual, dict):
                if actual.get("height") == 224 and actual.get("width") == 224:
                    continue
            if actual != v:
                missing.append(f"preprocessor mismatch for {k}: got {preproc.get(k)!r}, expected {v!r}")

    assets: dict[str, dict[str, Any]] = {}
    mismatched_hashes: list[str] = []
    exact_matches = 0
    for fname in (*required_core, *weight_files, "tokenizer.json"):
        fpath = resolved / fname
        if not fpath.is_file():
            continue
        actual_sha = sha256_file(fpath)
        actual_bytes = fpath.stat().st_size
        pinned = FROZEN_CLIP_SHA256.get(fname)
        pin_match = (pinned is not None and actual_sha == pinned[0])
        if pinned is not None:
            if pin_match:
                exact_matches += 1
            else:
                mismatched_hashes.append(f"{fname}: expected {pinned[0][:12]}..., got {actual_sha[:12]}...")
        assets[fname] = {
            "path": str(fpath),
            "sha256": actual_sha,
            "bytes": actual_bytes,
            "expected_sha256": pinned[0] if pinned else None,
            "matches_frozen_pin": pin_match if pinned else None,
        }

    # Exact frozen match requires all 6 core files + pytorch_model.bin + tokenizer.json matching,
    # OR 6 core + pytorch_model.bin if tokenizer.json is absent.
    core_bin_match = all(
        assets.get(fn, {}).get("matches_frozen_pin") is True
        for fn in (*required_core, "pytorch_model.bin")
    )
    tok_json_ok = ("tokenizer.json" not in assets) or bool(assets["tokenizer.json"].get("matches_frozen_pin"))
    exact_frozen_match = bool(not missing and core_bin_match and tok_json_ok and not mismatched_hashes)

    return {
        "id": ENCODER_ID,
        "local_dir": str(resolved),
        "ready": len(missing) == 0,
        "exact_frozen_match": exact_frozen_match,
        "matched_pinned_files": exact_matches,
        "total_pinned_files": len(FROZEN_CLIP_SHA256),
        "missing": missing,
        "mismatched_hashes": mismatched_hashes,
        "weight_format": "pytorch_model.bin" if "pytorch_model.bin" in weight_files else (weight_files[0] if weight_files else None),
        "assets": assets,
    }


def discover_clip_model_dir(explicit: Path | None = None) -> tuple[dict[str, Any] | None, list[str]]:
    """Search known offline paths on H20 / local workstation for openai/clip-vit-base-patch32."""
    searched: list[str] = []
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_dir = os.environ.get("CLIP_MODEL_DIR")
    if env_dir:
        candidates.append(Path(env_dir))

    static_dirs = [
        Path("/data7/homie/models/clip-vit-base-patch32"),
        Path("/data7/homie/models/openai/clip-vit-base-patch32"),
        Path("/data7/homie/models/openai--clip-vit-base-patch32"),
    ]
    candidates.extend(static_dirs)

    for glob_base, pat in (
        (Path("/data7/homie/models"), "*clip*"),
        (Path("/data7/homie/models"), "*/*clip*"),
        (Path.home() / "models", "*clip*"),
        (Path.home() / "models", "*/*clip*"),
    ):
        if glob_base.is_dir():
            for match in sorted(glob_base.glob(pat)):
                if match.is_dir():
                    candidates.append(match)

    # Bounded depth-<=3 scan under ModelScope hubs for local offline CLIP mirrors
    for ms_hub in (
        Path.home() / ".cache/modelscope/hub",
        Path("/data7/homie/.cache/modelscope/hub"),
    ):
        if not ms_hub.is_dir():
            continue
        queue: list[tuple[Path, int]] = [(ms_hub, 0)]
        while queue:
            cur, depth = queue.pop(0)
            if depth > 0 and "clip" in cur.name.lower() and (cur / "config.json").is_file():
                candidates.append(cur)
                continue
            if depth >= 3:
                continue
            for sub in sorted(cur.iterdir()):
                if sub.is_dir() and not sub.name.startswith("."):
                    if depth == 0 or "clip" in sub.name.lower() or "openai" in sub.name.lower():
                        queue.append((sub, depth + 1))

    hf_roots = [
        Path.home() / ".cache/huggingface/hub",
        Path("/data7/homie/.cache/huggingface/hub"),
    ]
    if os.environ.get("HF_HOME"):
        hf_roots.insert(0, Path(os.environ["HF_HOME"]) / "hub")
        hf_roots.append(Path(os.environ["HF_HOME"]))
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        hf_roots.insert(0, Path(os.environ["HUGGINGFACE_HUB_CACHE"]))

    for hf_hub in hf_roots:
        snap_root = hf_hub / "models--openai--clip-vit-base-patch32" / "snapshots"
        if snap_root.is_dir():
            for snap in sorted(snap_root.iterdir()):
                if snap.is_dir():
                    candidates.append(snap)

    # Node1 local workstation fallback for offline verification / unit tests
    candidates.append(Path("/mnt/sda1/experiments/longcat_a40_kontext_28step_20260906/models/clip-vit-base-patch32"))

    seen: set[Path] = set()
    first_ready_partial: dict[str, Any] | None = None
    for raw in candidates:
        p = raw.expanduser()
        key = p.resolve() if p.exists() else p
        if key in seen:
            continue
        seen.add(key)
        searched.append(str(p))
        if not p.is_dir():
            continue
        spec = verify_clip_model_dir(p)
        if spec["exact_frozen_match"]:
            return spec, searched
        if spec["ready"] and first_ready_partial is None:
            first_ready_partial = spec
    return first_ready_partial, searched


class EmbeddingCache:
    """In-memory (+ optional persistent .npz) content-keyed cache for CLIP vectors."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir.resolve() if cache_dir else None
        self.images: dict[str, Any] = {}
        self.texts: dict[str, tuple[Any, int]] = {}
        self.image_hits = 0
        self.image_misses = 0
        self.text_hits = 0
        self.text_misses = 0
        if self.cache_dir is not None:
            self._load()

    def _load(self) -> None:
        import numpy as np

        assert self.cache_dir is not None
        img_npz = self.cache_dir / "image_embeddings.npz"
        txt_json = self.cache_dir / "text_embeddings.json"
        if img_npz.is_file():
            with np.load(img_npz, allow_pickle=False) as z:
                for k in z.files:
                    self.images[k] = np.asarray(z[k], dtype=np.float64)
        if txt_json.is_file():
            data = json.loads(txt_json.read_text(encoding="utf-8"))
            for txt, item in data.items():
                self.texts[txt] = (np.asarray(item["vec"], dtype=np.float64), int(item["tokens"]))

    def save(self) -> None:
        import numpy as np

        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.images:
            tmp_npz = self.cache_dir / ".image_embeddings.tmp.npz"
            np.savez(tmp_npz, **{k: v for k, v in self.images.items()})
            tmp_npz.replace(self.cache_dir / "image_embeddings.npz")
        if self.texts:
            tmp_json = self.cache_dir / ".text_embeddings.tmp.json"
            payload = {k: {"vec": v[0].tolist(), "tokens": v[1]} for k, v in self.texts.items()}
            tmp_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp_json.replace(self.cache_dir / "text_embeddings.json")


class FrozenCLIPScorer:
    """Exact frozen openai/clip-vit-base-patch32 scorer with batched encoding and parity check."""

    def __init__(
        self,
        model_spec: dict[str, Any],
        *,
        device: str = "auto",
        batch_size: int | None = None,
        cpu_threads: int = 4,
    ) -> None:
        import torch
        import transformers
        from transformers import CLIPModel, CLIPTokenizer

        self.model_spec = model_spec
        self.local_dir = model_spec["local_dir"]
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.batch_size = batch_size or (64 if self.device.startswith("cuda") else 16)
        self.cpu_threads = cpu_threads
        torch.set_num_threads(cpu_threads)
        if self.device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("highest")

        # Transformers 5.x accepts `dtype=torch.float32`; 4.x may only accept `torch_dtype`.
        try:
            self.model, loading_info = CLIPModel.from_pretrained(
                self.local_dir,
                local_files_only=True,
                dtype=torch.float32,
                output_loading_info=True,
                attn_implementation="eager",
            )
        except TypeError:
            self.model, loading_info = CLIPModel.from_pretrained(
                self.local_dir,
                local_files_only=True,
                torch_dtype=torch.float32,
                output_loading_info=True,
                attn_implementation="eager",
            )

        unexpected = set(loading_info.get("unexpected_keys", []))
        known_pos = {"text_model.embeddings.position_ids", "vision_model.embeddings.position_ids"}
        verified_pos: list[str] = []
        if unexpected and unexpected <= known_pos:
            ckpt = Path(self.local_dir) / "pytorch_model.bin"
            if ckpt.is_file():
                state = torch.load(ckpt, map_location="cpu", weights_only=True)
                buffers = dict(self.model.named_buffers())
                for key in sorted(unexpected):
                    if key in state and torch.equal(state[key], buffers[key]):
                        verified_pos.append(key)
                del state
        if loading_info.get("missing_keys") or loading_info.get("mismatched_keys") or loading_info.get("error_msgs"):
            raise RuntimeError(f"incomplete pretrained CLIP loading: {loading_info}")
        remaining_unexpected = unexpected - set(verified_pos)
        # Allow regenerating the two nonpersistent position_ids buffers even when only safetensors is present
        if remaining_unexpected and not (remaining_unexpected <= known_pos and not (Path(self.local_dir) / "pytorch_model.bin").is_file()):
            raise RuntimeError(f"unexpected pretrained CLIP weights: {sorted(remaining_unexpected)}")

        self.model = self.model.eval().to(self.device)
        if hasattr(transformers, "CLIPImageProcessorPil"):
            self.image_processor = transformers.CLIPImageProcessorPil.from_pretrained(
                self.local_dir, local_files_only=True
            )
        else:
            from transformers import CLIPImageProcessor

            self.image_processor = CLIPImageProcessor.from_pretrained(
                self.local_dir, local_files_only=True, use_fast=False
            )
        self.tokenizer = CLIPTokenizer.from_pretrained(self.local_dir, local_files_only=True)

        pkg_versions: dict[str, str | None] = {}
        for pkg in ("torch", "transformers", "tokenizers", "numpy", "Pillow", "safetensors"):
            try:
                pkg_versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                pkg_versions[pkg] = None

        self.identity = {
            "encoder_id": ENCODER_ID,
            "local_dir": self.local_dir,
            "exact_frozen_match": model_spec["exact_frozen_match"],
            "matched_pinned_files": model_spec["matched_pinned_files"],
            "total_pinned_files": model_spec["total_pinned_files"],
            "mismatched_hashes": model_spec["mismatched_hashes"],
            "weight_format": model_spec["weight_format"],
            "device": self.device,
            "dtype": "float32",
            "attn_implementation": "eager",
            "allow_tf32": False,
            "processor_classes": {
                "image": type(self.image_processor).__name__,
                "text": type(self.tokenizer).__name__,
            },
            "model_class": type(self.model).__name__,
            "verified_position_buffers": verified_pos,
            "loading_info": {
                "missing_keys": sorted(loading_info.get("missing_keys", [])),
                "unexpected_keys": sorted(loading_info.get("unexpected_keys", [])),
                "mismatched_keys": sorted(loading_info.get("mismatched_keys", [])),
            },
            "versions": pkg_versions,
        }

    @staticmethod
    def _extract_tensor(values: Any):
        import torch

        if not isinstance(values, torch.Tensor):
            values = values.pooler_output
        return values

    def encode_image_pil_batch(self, images: list[Any], *, force_device: str | None = None) -> list[Any]:
        import torch

        dev = force_device or self.device
        rgb_images = [im.convert("RGB") for im in images]
        batch = self.image_processor(images=rgb_images, return_tensors="pt")
        inputs = {k: v.to(dev) for k, v in batch.items()}
        with torch.inference_mode():
            feats = self._extract_tensor(self.model.get_image_features(**inputs))
        arr = feats.float().cpu().numpy()
        return [normalize_features(arr[i]) for i in range(arr.shape[0])]

    def encode_text_batch(self, texts: list[str], *, force_device: str | None = None) -> list[tuple[Any, int]]:
        import torch

        dev = force_device or self.device
        raw_counts = [len(self.tokenizer(t, truncation=False)["input_ids"]) for t in texts]
        batch = self.tokenizer(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        inputs = {k: v.to(dev) for k, v in batch.items()}
        with torch.inference_mode():
            feats = self._extract_tensor(self.model.get_text_features(**inputs))
        arr = feats.float().cpu().numpy()
        return [(normalize_features(arr[i]), raw_counts[i]) for i in range(arr.shape[0])]

    def ensure_cached(
        self,
        cache: EmbeddingCache,
        *,
        image_paths: dict[str, Path],
        in_memory_images: dict[str, Callable[[], Any]],
        texts: list[str],
    ) -> None:
        """Encode all uncached images and texts in deterministic batches."""
        from PIL import Image

        # 1. File-backed images (keyed by content SHA-256)
        path_to_digest: dict[Path, str] = {}
        missing_digests: dict[str, Path] = {}
        for key, p in sorted(image_paths.items()):
            digest = key if len(key) == 64 and all(c in "0123456789abcdef" for c in key) else None
            if digest is None:
                digest = sha256_file(p)
            path_to_digest[p] = digest
            if digest in cache.images:
                cache.image_hits += 1
            else:
                cache.image_misses += 1
                missing_digests.setdefault(digest, p)

        # 2. In-memory Arrow images (keyed by content digest)
        missing_mem: dict[str, Callable[[], Any]] = {}
        for digest, loader in sorted(in_memory_images.items()):
            if digest in cache.images:
                cache.image_hits += 1
            elif digest not in missing_digests:
                cache.image_misses += 1
                missing_mem.setdefault(digest, loader)

        # Encode missing file-backed images in batches
        items: list[tuple[str, Callable[[], Any]]] = []
        for digest, p in missing_digests.items():
            items.append((digest, lambda path=p: Image.open(path)))
        for digest, loader in missing_mem.items():
            items.append((digest, loader))

        for start in range(0, len(items), self.batch_size):
            chunk = items[start : start + self.batch_size]
            opened = []
            digests = []
            try:
                for digest, loader in chunk:
                    im = loader()
                    opened.append(im)
                    digests.append(digest)
                vecs = self.encode_image_pil_batch(opened)
                for digest, vec in zip(digests, vecs, strict=True):
                    cache.images[digest] = vec
            finally:
                for im in opened:
                    try:
                        im.close()
                    except Exception:
                        pass

        # Encode missing texts in batches
        missing_texts = sorted({t for t in texts if t not in cache.texts})
        cache.text_hits += len(set(texts)) - len(missing_texts)
        cache.text_misses += len(missing_texts)
        for start in range(0, len(missing_texts), self.batch_size):
            chunk = missing_texts[start : start + self.batch_size]
            encoded = self.encode_text_batch(chunk)
            for txt, pair in zip(chunk, encoded, strict=True):
                cache.texts[txt] = pair

    def verify_cpu_parity(
        self,
        sample_images: list[Any],
        sample_texts: list[str],
    ) -> dict[str, Any] | None:
        """Check CUDA float32 (non-TF32) outputs against CPU float32 on a small sample."""
        import numpy as np

        if not self.device.startswith("cuda") or (not sample_images and not sample_texts):
            return None
        gpu_img = self.encode_image_pil_batch(sample_images) if sample_images else []
        gpu_txt = [v for v, _ in self.encode_text_batch(sample_texts)] if sample_texts else []

        self.model = self.model.to("cpu")
        try:
            cpu_img = self.encode_image_pil_batch(sample_images, force_device="cpu") if sample_images else []
            cpu_txt = [v for v, _ in self.encode_text_batch(sample_texts, force_device="cpu")] if sample_texts else []
        finally:
            self.model = self.model.to(self.device)

        max_img_diff = max(
            (float(np.max(np.abs(a - b))) for a, b in zip(gpu_img, cpu_img, strict=True)),
            default=0.0,
        )
        max_txt_diff = max(
            (float(np.max(np.abs(a - b))) for a, b in zip(gpu_txt, cpu_txt, strict=True)),
            default=0.0,
        )
        return {
            "sample_images": len(sample_images),
            "sample_texts": len(sample_texts),
            "max_abs_image_embed_diff": max_img_diff,
            "max_abs_text_embed_diff": max_txt_diff,
        }


ALEXNET_FILENAME = "alexnet-owt-7be5be79.pth"


def discover_lpips_alex_weights(explicit: Path | None = None) -> tuple[Path | None, list[str]]:
    """Locate cached torchvision AlexNet weights offline without triggering downloads."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    torch_home = os.environ.get("TORCH_HOME")
    if torch_home:
        candidates.append(Path(torch_home) / "hub" / "checkpoints" / ALEXNET_FILENAME)
    candidates.extend([
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / ALEXNET_FILENAME,
        Path("/data7/homie/.cache/torch/hub/checkpoints") / ALEXNET_FILENAME,
        Path("/data7/homie/models") / ALEXNET_FILENAME,
    ])
    searched: list[str] = []
    seen: set[Path] = set()
    for raw in candidates:
        p = raw.expanduser()
        key = p.resolve() if p.exists() else p
        if key in seen:
            continue
        seen.add(key)
        searched.append(str(p))
        if p.is_file():
            return p.resolve(), searched
    return None, searched


class OfflineLPIPSScorer:
    """Strictly-offline AlexNet LPIPS v0.1 scorer matching lpips.LPIPS(net='alex')."""

    def __init__(self, alex_weights: Path | None = None, *, device: str = "auto") -> None:
        import lpips
        import torch
        from torchvision import models as tv

        alex_path, searched = alex_weights, []
        if alex_path is None:
            alex_path, searched = discover_lpips_alex_weights()
        elif not alex_path.is_file():
            searched = [str(alex_path)]
            alex_path = None
        if alex_path is None:
            raise FileNotFoundError(f"Offline {ALEXNET_FILENAME} not found in: {searched}")

        linear_path = Path(lpips.__file__).resolve().parent / "weights" / "v0.1" / "alex.pth"
        if not linear_path.is_file():
            raise FileNotFoundError(f"LPIPS v0.1 linear calibration weights missing: {linear_path}")

        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.alex_weights_path = str(alex_path)

        try:
            tv_alex = tv.alexnet(weights=None)
        except TypeError:
            tv_alex = tv.alexnet(pretrained=False)
        try:
            alex_sd = torch.load(alex_path, map_location="cpu", weights_only=True)
        except TypeError:
            alex_sd = torch.load(alex_path, map_location="cpu")
        tv_alex.load_state_dict(alex_sd)

        # pnet_rand=True skips downloading AlexNet inside lpips while pretrained=True still loads local v0.1/alex.pth.
        net = lpips.LPIPS(net="alex", pretrained=True, pnet_rand=True, model_path=str(linear_path), verbose=False)
        slice_ranges = (
            (net.net.slice1, range(2)),
            (net.net.slice2, range(2, 5)),
            (net.net.slice3, range(5, 8)),
            (net.net.slice4, range(8, 10)),
            (net.net.slice5, range(10, 12)),
        )
        for dst_slice, idx_range in slice_ranges:
            for idx in idx_range:
                getattr(dst_slice, str(idx)).load_state_dict(tv_alex.features[idx].state_dict())

        for param in net.parameters():
            param.requires_grad = False
        self.net = net.eval().to(self.device)
        self._torch = torch

    def _load_rgb_tensor(self, path: Path, *, resize_to: tuple[int, int] | None = None):
        import numpy as np
        from PIL import Image

        with Image.open(path) as im:
            rgb = im.convert("RGB")
            size = rgb.size
            if resize_to is not None and size != resize_to:
                rgb = rgb.resize(resize_to, Image.Resampling.BICUBIC)
            arr = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0
        tensor = self._torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return tensor, size

    def score_pair_paths(self, out_path: Path, dense_path: Path, *, same_sha: bool = False) -> float:
        """Compute LPIPS v0.1 distance between candidate output PNG and paired dense PNG."""
        if same_sha or out_path.resolve() == dense_path.resolve():
            return 0.0
        t_dense, dense_size = self._load_rgb_tensor(dense_path)
        t_out, _ = self._load_rgb_tensor(out_path, resize_to=dense_size)
        with self._torch.inference_mode():
            val = float(self.net(t_out, t_dense).item())
        return val


# ---------------------------------------------------------------------------
# Offline Benchmark Metadata & Source Image Index
# ---------------------------------------------------------------------------


@dataclass
class SourceRecord:
    benchmark: str
    key: str
    case_tag: str
    category: str
    instruction: str
    target_caption: str | None = None
    image_path: Path | None = None
    arrow_shard: Path | None = None
    arrow_row: int | None = None
    source_id: str | None = None


class BenchmarkMetadataIndex:
    """Resolve input image paths and original instructions/captions offline."""

    def __init__(self, gedit_dataset: Path | None, kontext_dataset: Path | None) -> None:
        self.gedit_dataset = gedit_dataset.resolve() if gedit_dataset and gedit_dataset.is_dir() else None
        self.kontext_dataset = kontext_dataset.resolve() if kontext_dataset and kontext_dataset.is_dir() else None
        self._records: dict[tuple[str, str], SourceRecord] = {}
        self._run_records: dict[str, SourceRecord] = {}
        self._gedit_loaded = False
        self._kontext_loaded = False
        self._arrow_tables: dict[Path, Any] = {}
        self.warnings: list[str] = []

    def dataset_status(self) -> dict[str, Any]:
        return {
            "GEdit-Bench": {
                "path": str(self.gedit_dataset) if self.gedit_dataset else None,
                "exists": self.gedit_dataset is not None,
            },
            "KontextBench": {
                "path": str(self.kontext_dataset) if self.kontext_dataset else None,
                "exists": self.kontext_dataset is not None,
            },
        }

    def register_manifest(self, benchmark: str, jsonl_path: Path, run_dir: Path | None = None) -> int:
        if not jsonl_path.is_file():
            return 0
        count = 0
        manifest_dir = jsonl_path.parent
        candidate_source_roots = [manifest_dir / "source_images"]
        if run_dir is not None:
            candidate_source_roots.append(run_dir / "no_model/source_images")
            candidate_source_roots.append(run_dir / "shared/no_model/source_images")
        for row in _read_jsonl(jsonl_path):
            count += 1
            instr = str(row.get("instruction") or "").strip()
            cap = row.get("target_caption")
            cap_str = str(cap).strip() if isinstance(cap, str) and cap.strip() else None
            cat = _slugify_task(row.get("category_slug") or row.get("task_type") or row.get("category") or "")
            raw_img = row.get("image_path") or row.get("input_image") or row.get("source_image_path")
            img_path: Path | None = None
            if raw_img:
                cand = Path(str(raw_img))
                if cand.is_file():
                    img_path = cand.resolve()
                elif not cand.is_absolute():
                    for base in (manifest_dir, *(candidate_source_roots)):
                        p = base / cand
                        if p.is_file():
                            img_path = p.resolve()
                            break
                elif row.get("file_name"):
                    for base in candidate_source_roots:
                        p = base / str(row["file_name"])
                        if p.is_file():
                            img_path = p.resolve()
                            break
            keys = {
                str(k)
                for k in (
                    row.get("case_tag"),
                    row.get("key"),
                    row.get("source_key"),
                    f"{cat}_{row.get('key')}" if cat and row.get("key") else None,
                )
                if k
            }
            rec = SourceRecord(
                benchmark=benchmark,
                key=str(row.get("source_key") or row.get("key") or row.get("case_tag") or ""),
                case_tag=str(row.get("case_tag") or row.get("key") or ""),
                category=cat,
                instruction=instr,
                target_caption=cap_str,
                image_path=img_path,
                source_id=str(row.get("image_idx") or "") or None,
            )
            for k in keys:
                prev = self._run_records.get(f"{benchmark}::{k}")
                if prev is None or (prev.image_path is None and rec.image_path is not None) or (not prev.instruction and rec.instruction):
                    self._run_records[f"{benchmark}::{k}"] = rec
                prev_any = self._run_records.get(f"*::{k}")
                if prev_any is None or (prev_any.image_path is None and rec.image_path is not None):
                    self._run_records[f"*::{k}"] = rec
        return count

    def _ensure_kontext(self) -> None:
        if self._kontext_loaded or self.kontext_dataset is None:
            self._kontext_loaded = True
            return
        self._kontext_loaded = True
        meta_path = self.kontext_dataset / "test/metadata.jsonl"
        if not meta_path.is_file():
            self.warnings.append(f"KontextBench metadata missing at {meta_path}")
            return
        split_root = meta_path.parent
        for row in _read_jsonl(meta_path):
            key = str(row.get("key") or "").strip()
            cat = _slugify_task(row.get("category") or "")
            instr = str(row.get("instruction") or "").strip()
            fname = str(row.get("file_name") or "").strip()
            img_path = (split_root / fname).resolve() if fname and (split_root / fname).is_file() else None
            rec = SourceRecord(
                benchmark="KontextBench",
                key=key,
                case_tag=key,
                category=cat,
                instruction=instr,
                image_path=img_path,
                source_id=str(row.get("image_idx") or "") or None,
            )
            for k in {key, f"{cat}_{key}" if cat and key else ""}:
                if k:
                    self._records[("KontextBench", k)] = rec

    def _ensure_gedit(self) -> None:
        if self._gedit_loaded or self.gedit_dataset is None:
            self._gedit_loaded = True
            return
        self._gedit_loaded = True
        state_path = self.gedit_dataset / "state.json"
        shards: list[Path] = []
        if state_path.is_file():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                shards = [
                    self.gedit_dataset / e["filename"]
                    for e in state.get("_data_files", [])
                    if isinstance(e, dict) and e.get("filename") and (self.gedit_dataset / e["filename"]).is_file()
                ]
            except Exception:
                shards = []
        if not shards:
            shards = sorted(self.gedit_dataset.glob("data-*.arrow"))
        if not shards:
            self.warnings.append(f"GEdit-Bench Arrow shards missing at {self.gedit_dataset}")
            return
        try:
            import pyarrow as pa
            import pyarrow.ipc as ipc
        except ImportError:
            self.warnings.append("pyarrow not installed; skipping direct GEdit-Bench Arrow source fallback")
            return

        for shard in shards:
            try:
                src = pa.memory_map(str(shard), "r")
                try:
                    tbl = ipc.open_stream(src).read_all()
                except pa.ArrowInvalid:
                    src.seek(0)
                    tbl = ipc.open_file(src).read_all()
            except Exception as exc:
                self.warnings.append(f"failed reading {shard.name}: {exc}")
                continue
            cols = set(tbl.column_names)
            if "key" not in cols or "instruction" not in cols:
                continue
            keys = tbl["key"].to_pylist()
            instrs = tbl["instruction"].to_pylist()
            tasks = tbl["task_type"].to_pylist() if "task_type" in cols else ["" for _ in keys]
            langs = tbl["instruction_language"].to_pylist() if "instruction_language" in cols else ["en" for _ in keys]
            for idx, (k, instr, task, lang) in enumerate(zip(keys, instrs, tasks, langs)):
                if lang and str(lang).lower() != "en":
                    continue
                key_str = str(k or "")
                cat = _slugify_task(task)
                rec = SourceRecord(
                    benchmark="GEdit-Bench",
                    key=key_str,
                    case_tag=f"{cat}_{key_str}" if cat else key_str,
                    category=cat,
                    instruction=str(instr or "").strip(),
                    arrow_shard=shard,
                    arrow_row=idx,
                    source_id=key_str,
                )
                for lookup_key in {key_str, f"{cat}_{key_str}" if cat else ""}:
                    if lookup_key:
                        self._records[("GEdit-Bench", lookup_key)] = rec

    def _open_arrow_image_bytes(self, shard: Path, row_idx: int) -> bytes | None:
        import pyarrow as pa
        import pyarrow.ipc as ipc

        tbl = self._arrow_tables.get(shard)
        if tbl is None:
            src = pa.memory_map(str(shard), "r")
            try:
                tbl = ipc.open_stream(src).read_all()
            except pa.ArrowInvalid:
                src.seek(0)
                tbl = ipc.open_file(src).read_all()
            col = "input_image" if "input_image" in tbl.column_names else "input_image_raw"
            tbl = tbl.select([col])
            self._arrow_tables[shard] = tbl
        col_name = tbl.column_names[0]
        cell = tbl[col_name][row_idx].as_py()
        if isinstance(cell, dict):
            if cell.get("bytes") is not None:
                return bytes(cell["bytes"])
            if cell.get("path"):
                p = Path(cell["path"])
                if not p.is_absolute() and self.gedit_dataset is not None:
                    p = self.gedit_dataset / p
                if p.is_file():
                    return p.read_bytes()
        elif isinstance(cell, (bytes, bytearray, memoryview)):
            return bytes(cell)
        return None

    def resolve(
        self,
        benchmark: str,
        case_tag: str,
        source_key: str | None = None,
        fallback_instruction: str | None = None,
    ) -> dict[str, Any]:
        """Return resolved instruction/caption, text role, and either image_path or memory loader."""
        if benchmark == "KontextBench":
            self._ensure_kontext()
        elif benchmark == "GEdit-Bench":
            self._ensure_gedit()

        candidates = [c for c in (case_tag, source_key) if c]
        rec: SourceRecord | None = None
        for prefix in (f"{benchmark}::", "*::"):
            for cand in candidates:
                r = self._run_records.get(f"{prefix}{cand}")
                if r is not None:
                    rec = r
                    break
            if rec is not None:
                break

        ds_rec: SourceRecord | None = None
        for cand in candidates:
            ds_rec = self._records.get((benchmark, cand))
            if ds_rec is not None:
                break

        text = ""
        text_field = "instruction"
        text_role = "instruction_image_alignment"
        for src in (rec, ds_rec):
            if src and src.target_caption:
                text = src.target_caption
                text_field = "target_caption"
                text_role = "target_caption_image_alignment"
                break
        if not text:
            for src in (rec, ds_rec):
                if src and src.instruction:
                    text = src.instruction
                    break
        if not text and fallback_instruction:
            text = str(fallback_instruction).strip()

        image_path = rec.image_path if rec and rec.image_path and rec.image_path.is_file() else None
        if image_path is None and ds_rec and ds_rec.image_path and ds_rec.image_path.is_file():
            image_path = ds_rec.image_path

        arrow_digest: str | None = None
        arrow_loader: Callable[[], Any] | None = None
        if image_path is None and ds_rec and ds_rec.arrow_shard is not None and ds_rec.arrow_row is not None:
            raw = self._open_arrow_image_bytes(ds_rec.arrow_shard, ds_rec.arrow_row)
            if raw is not None:
                from PIL import Image

                arrow_digest = sha256_bytes(raw)
                shard_ref, r_idx = ds_rec.arrow_shard, ds_rec.arrow_row

                def _load(s=shard_ref, i=r_idx) -> Any:
                    b = self._open_arrow_image_bytes(s, i)
                    return Image.open(BytesIO(b))

                arrow_loader = _load

        return {
            "text": text,
            "text_field": text_field,
            "text_role": text_role,
            "image_path": image_path,
            "arrow_digest": arrow_digest,
            "arrow_loader": arrow_loader,
            "source_id": (rec.source_id if rec else None) or (ds_rec.source_id if ds_rec else None) or case_tag,
        }


# ---------------------------------------------------------------------------
# Normalization & Candidate Data Structures
# ---------------------------------------------------------------------------


@dataclass
class CandidateRow:
    case_tag: str
    category: str
    output_path: Path
    dense_path: Path | None
    source_key: str | None = None
    instruction: str | None = None
    target_caption: str | None = None
    input_path: Path | None = None
    input_loader: Callable[[], Any] | None = None
    lpips: float | None = None
    psnr: float | None = None
    ssim: float | None = None
    candidate_s: float | None = None
    dense_s: float | None = None
    source_id: str | None = None


@dataclass
class CandidateConfig:
    schema: str
    run_dir: Path
    model: str | None
    benchmark: str | None
    method: str | None
    cfg_mode: str  # "cfg_on" | "cfg_off" | "unknown"
    config_id: str
    variant_label: str = ""
    source_file: str = ""
    reported_cases: int | None = None
    expected_cases: int | None = None
    existing_candidate_pngs: int | None = None
    existing_dense_pngs: int | None = None
    mean_lpips: float | None = None
    mean_psnr: float | None = None
    mean_ssim: float | None = None
    latency_s: float | None = None
    speedup: float | None = None
    manifests: list[Path] = field(default_factory=list)
    row_loader: Callable[[], list[CandidateRow]] | None = None
    notes: str = ""
    _cached_rows: list[CandidateRow] | None = None

    def load_rows(self) -> list[CandidateRow]:
        if self._cached_rows is None:
            self._cached_rows = self.row_loader() if self.row_loader is not None else []
            self.reported_cases = len(self._cached_rows)
            self.existing_candidate_pngs = sum(1 for r in self._cached_rows if r.output_path.is_file())
            self.existing_dense_pngs = sum(
                1 for r in self._cached_rows if r.dense_path is not None and r.dense_path.is_file()
            )
        return self._cached_rows


def canonicalize_method(raw_method: Any, config_id: str = "", variant: str = "") -> str | None:
    text = f"{raw_method or ''} {config_id} {variant}".strip().lower()
    raw = str(raw_method or "").strip().lower()
    if raw in ("dense", "baseline", "dense_default"):
        return "Dense"
    if any(k in raw for k in ("cachedit", "cache_dit", "cache-dit", "cacheedit")):
        return "Cache-DiT"
    if "teacache" in raw or "tea_cache" in raw or "tea_rel" in raw:
        return "TeaCache"
    if raw == "ras" or raw.startswith("ras_") or "ras_" in raw:
        return "RAS"
    if "toca" in raw:
        return "ToCa"
    if "spotedit" in raw or "spot_edit" in raw:
        return "SpotEdit"
    if "regione" in raw or "region_e" in raw:
        return "RegionE"
    if "sparseedit" in raw or "sparse_edit" in raw or "avd" in raw or "route" in raw:
        return "SparseEdit"
    # Fallback inspect combined string
    for tok, name in (
        ("dense_default", "Dense"),
        ("cachedit", "Cache-DiT"),
        ("cache_dit", "Cache-DiT"),
        ("cacheedit", "Cache-DiT"),
        ("teacache", "TeaCache"),
        ("tea_cache", "TeaCache"),
        ("toca", "ToCa"),
        ("spotedit", "SpotEdit"),
        ("regione", "RegionE"),
        ("ras_", "RAS"),
        ("sparseedit", "SparseEdit"),
        ("structure_3_rank", "SparseEdit"),
        ("risk_score", "SparseEdit"),
    ):
        if tok in text:
            return name
    if re.search(r"\bbaseline\b", raw):
        return "Dense"
    return None


def canonicalize_model(text: str) -> str | None:
    low = text.lower()
    if "longcat" in low:
        return "LongCat-Image-Edit"
    if "flux" in low:
        return "FLUX.1 Kontext Dev"
    if "qwen" in low:
        return "Qwen-Image-Edit"
    return None


def canonicalize_benchmark(text: str) -> str | None:
    low = text.lower()
    if "gedit" in low:
        return "GEdit-Bench"
    if "kbench" in low or "kontext_bench" in low or "kontext-bench" in low:
        return "KontextBench"
    if "flux_kontext" in low or "kontext_" in low or "_kontext_" in low or low.startswith("kontext"):
        # Note: FLUX repo is named FLUX.1-Kontext; avoid confusing FLUX + GEdit!
        if "gedit" not in low:
            return "KontextBench"
    return None


def canonicalize_cfg(text: str) -> str:
    low = text.lower()
    if "cfgoff" in low or "cfg_off" in low or "nocfg" in low:
        return "cfg_off"
    if "cfgon" in low or "cfg_on" in low or "cfg4" in low or "true_cfg_on" in low:
        return "cfg_on"
    if "guidance" in low and "3.5" in low:
        return "cfg_on"
    return "unknown"


def _infer_run_context(run_dir: Path, payload: dict[str, Any] | None = None) -> tuple[str | None, str | None, str]:
    blob = str(run_dir)
    if payload:
        blob += " " + json.dumps(
            {
                k: payload.get(k)
                for k in ("model", "model_path", "dataset", "dataset_root", "dataset_format", "dataset_name", "cfg_enabled", "cfg_scale", "guidance_scale", "protocol")
                if k in payload
            },
            default=str,
        )
    model = canonicalize_model(blob)
    # Qwen was the default model on the earliest gedit_* / kontext_* runs before multi-model sweeps
    if model is None and (run_dir.name.startswith("gedit_") or run_dir.name.startswith("kontext_bench_") or run_dir.name.startswith("kontext_warmup")):
        model = "Qwen-Image-Edit"
    if payload:
        fmt = str(payload.get("dataset_format") or payload.get("dataset_name") or "").lower()
        ds = str(payload.get("dataset") or payload.get("dataset_root") or "").lower()
        if "gedit" in fmt or "gedit" in ds:
            benchmark: str | None = "GEdit-Bench"
        elif "kontext" in fmt or "kontext" in ds:
            benchmark = "KontextBench"
        else:
            benchmark = canonicalize_benchmark(blob)
    else:
        benchmark = canonicalize_benchmark(blob)
    if benchmark is None and model == "FLUX.1 Kontext Dev" and "gedit" not in blob.lower():
        if "kontext_bench" in blob.lower() or "kbench" in blob.lower() or "replay" in blob.lower():
            benchmark = "KontextBench"
    cfg = canonicalize_cfg(blob)
    if cfg == "unknown" and model == "FLUX.1 Kontext Dev":
        cfg = "cfg_on" if "true_cfg_on" in blob.lower() else "cfg_off"
    return model, benchmark, cfg


def _resolve_maybe_moved_path(raw: str | Path, search_roots: Sequence[Path] | tuple[Path, ...]) -> Path:
    p = Path(str(raw))
    if p.is_file():
        return p.resolve()
    parts = p.parts
    for root in search_roots:
        # Try suffix match by root name if run_dir was copied/moved across machines
        if root.name in parts:
            idx = len(parts) - 1 - parts[::-1].index(root.name)
            rel = Path(*parts[idx + 1 :])
            cand = root / rel
            if cand.is_file():
                return cand.resolve()
        if not p.is_absolute():
            cand = root / p
            if cand.is_file():
                return cand.resolve()
    return p


# ---------------------------------------------------------------------------
# Fast Structured Discovery & 5-Schema Historical Run Parsers + Schema D
# ---------------------------------------------------------------------------


def discover_run_directories(
    data_root: Path,
    explicit_runs: list[Path],
    *,
    include_debug: bool = False,
) -> list[Path]:
    """Find candidate run directories without recursing into per-case output trees."""
    discovered: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path, *, allow_debug: bool = False) -> None:
        if not p.is_dir():
            return
        if not allow_debug and not include_debug and _is_debug_name(p.name):
            return
        rp = p.resolve()
        if not allow_debug and "sparseedit-track-h" in rp.parts:
            return
        if rp in seen:
            return
        seen.add(rp)
        discovered.append(rp)

    for exp in explicit_runs:
        _add(exp, allow_debug=True)
        # If explicit run is e.g. kontext_all_baselines_28step_full, also include qwen_*/longcat_* children
        for sub_name in ("qwen_cfgon", "qwen_cfgoff", "longcat_cfgon", "longcat_cfgoff"):
            if (exp / sub_name).is_dir():
                _add(exp / sub_name, allow_debug=True)

    if data_root.is_dir():
        for pattern in CURATED_TABLE1_PATTERNS:
            for match in sorted(data_root.glob(pattern)):
                _add(match)
        # Shallow depth-1 scan for any other non-debug run directories with known marker files
        markers = (
            "sweep_manifest.json",
            "control/cases.jsonl",
            "dense/no_model/selected_cases.jsonl",
            "full_dataset_replay/full_replay_summary.csv",
            "cfg_on/full_dataset_replay/full_replay_summary.csv",
            "cfg_off/full_dataset_replay/full_replay_summary.csv",
            "no_model/selected_cases.jsonl",
            "gedit_frontier_strategy_rows.csv",
            "kontext_frontier_strategy_rows.csv",
            "baseline_cache_backends_rows.csv",
        )
        for child in sorted(data_root.iterdir()):
            if not child.is_dir() or (not include_debug and _is_debug_name(child.name)):
                continue
            if any((child / m).exists() for m in markers) or any(child.glob("*_cfgon")):
                _add(child)
                for sub in sorted(child.iterdir()):
                    if sub.is_dir() and any(k in sub.name for k in ("qwen_", "longcat_")):
                        _add(sub)

        # Bounded depth-<=5 walk under data_root/flux (never entering heavy per-case subtrees)
        flux_root = data_root / "flux"
        if flux_root.is_dir():
            queue: list[tuple[Path, int]] = [(flux_root, 0)]
            while queue:
                cur, depth = queue.pop(0)
                if not include_debug and _is_debug_name(cur.name):
                    continue
                if any(
                    (cur / marker).is_file()
                    for marker in ("sweep_manifest.json", "control/cases.jsonl", "dense_pair_eval/pair_metrics.csv")
                ):
                    _add(cur)
                if depth >= 5:
                    continue
                for sub in sorted(cur.iterdir()):
                    if not sub.is_dir():
                        continue
                    if sub.name in SHALLOW_SKIP_DIRS or sub.name.startswith("."):
                        continue
                    if not include_debug and _is_debug_name(sub.name):
                        continue
                    queue.append((sub, depth + 1))
    return discovered


def _parse_schema_b_flux_sweep(run_dir: Path) -> list[CandidateConfig]:
    manifest_path = run_dir / "sweep_manifest.json"
    if not manifest_path.is_file():
        return []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    configs = manifest.get("configs")
    if not isinstance(configs, list):
        return []

    model, benchmark, cfg_mode = _infer_run_context(run_dir, manifest)
    expected_cases = BENCHMARK_EXPECTED_CASES.get(benchmark or "", None)
    cases_jsonl = run_dir / "shared/no_model/cases.jsonl"
    cases = _read_jsonl(cases_jsonl) if cases_jsonl.is_file() else []
    eval_csv = run_dir / "dense_pair_eval/pair_metrics.csv"
    eval_summary_csv = run_dir / "dense_pair_eval/config_summary.csv"

    pair_by_cfg: dict[str, list[dict[str, str]]] = defaultdict(list)
    if eval_csv.is_file():
        for r in _read_csv(eval_csv):
            pair_by_cfg[str(r.get("config_id") or "")].append(r)

    summary_by_cfg: dict[str, dict[str, str]] = {}
    if eval_summary_csv.is_file():
        for r in _read_csv(eval_summary_csv):
            summary_by_cfg[str(r.get("config_id") or "")] = r

    # Locate Dense output directory cleanly
    dense_cfg = next((c for c in configs if c.get("config_id") == "dense_default" or canonicalize_method(c.get("method")) == "Dense"), None)
    dense_roots: list[Path] = []
    if isinstance(dense_cfg, dict):
        if dense_cfg.get("output_root"):
            dense_roots.append(Path(str(dense_cfg["output_root"])) / "dense")
        dense_roots.append(run_dir / "runs" / str(dense_cfg.get("method", "dense")) / str(dense_cfg.get("variant_id", "default")) / "dense")

    def _find_dense_png(category: str, case_tag: str) -> Path | None:
        for dr in dense_roots:
            cand = dr / category / case_tag / "output.png"
            if cand.is_file():
                return cand.resolve()
        return None

    out: list[CandidateConfig] = []
    manifests = [cases_jsonl] if cases_jsonl.is_file() else []
    for cfg in configs:
        if not isinstance(cfg, dict):
            continue
        config_id = str(cfg.get("config_id") or cfg.get("variant_id") or "")
        raw_method = str(cfg.get("method") or "")
        variant_id = str(cfg.get("variant_id") or "")
        method = canonicalize_method(raw_method, config_id, variant_id)
        if not method:
            continue
        cfg_specific_mode = canonicalize_cfg(json.dumps(cfg, default=str))
        if cfg_specific_mode == "unknown":
            cfg_specific_mode = cfg_mode

        cand_roots: list[Path] = []
        if cfg.get("output_root"):
            cand_roots.append(Path(str(cfg["output_root"])) / raw_method)
        cand_roots.append(run_dir / "runs" / raw_method / variant_id / raw_method)

        sum_row = summary_by_cfg.get(config_id, {})
        pair_rows = pair_by_cfg.get(config_id, [])

        def _make_loader(
            m_raw=raw_method,
            v_id=variant_id,
            c_id=config_id,
            c_roots=cand_roots,
            p_rows=pair_rows,
            is_dense=(method == "Dense"),
        ) -> Callable[[], list[CandidateRow]]:
            def _load() -> list[CandidateRow]:
                rows: list[CandidateRow] = []
                if p_rows and not is_dense:
                    for r in p_rows:
                        cat = str(r.get("category") or r.get("category_slug") or "")
                        tag = str(r.get("case_tag") or "")
                        cand_p = _resolve_maybe_moved_path(r.get("candidate_path") or "", (run_dir,))
                        if not cand_p.is_file():
                            for cr in c_roots:
                                alt = cr / cat / tag / "output.png"
                                if alt.is_file():
                                    cand_p = alt.resolve()
                                    break
                        dense_p = _resolve_maybe_moved_path(r.get("dense_path") or "", (run_dir,))
                        if not dense_p.is_file():
                            dense_p = _find_dense_png(cat, tag) or dense_p
                        rows.append(
                            CandidateRow(
                                case_tag=tag,
                                category=cat,
                                output_path=cand_p,
                                dense_path=dense_p if dense_p else None,
                                lpips=safe_finite_float(r.get("lpips")),
                                psnr=safe_float(r.get("psnr")),
                                ssim=safe_finite_float(r.get("ssim")),
                                candidate_s=safe_finite_float(r.get("candidate_seconds")),
                                dense_s=safe_finite_float(r.get("dense_seconds")),
                            )
                        )
                    return rows

                for c in cases:
                    cat = str(c.get("category_slug") or "")
                    tag = str(c.get("case_tag") or "")
                    cand_p = next((cr / cat / tag / "output.png" for cr in c_roots if (cr / cat / tag / "output.png").is_file()), c_roots[-1] / cat / tag / "output.png")
                    dense_p = cand_p if is_dense else _find_dense_png(cat, tag)
                    cand_s = None
                    man_p = cand_p.with_name("manifest.json")
                    if man_p.is_file():
                        try:
                            cand_s = safe_finite_float(json.loads(man_p.read_text(encoding="utf-8")).get("generation_seconds"))
                        except Exception:
                            cand_s = None
                    rows.append(
                        CandidateRow(
                            case_tag=tag,
                            category=cat,
                            output_path=cand_p,
                            dense_path=dense_p,
                            source_key=str(c.get("source_key") or c.get("key") or "") or None,
                            instruction=str(c.get("instruction") or "") or None,
                            input_path=Path(str(c["image_path"])) if c.get("image_path") and Path(str(c["image_path"])).is_file() else None,
                            candidate_s=cand_s,
                        )
                    )
                return rows

            return _load

        cand_sec = safe_finite_float(sum_row.get("mean_candidate_seconds"))
        speedup = safe_finite_float(sum_row.get("total_speedup"))
        dense_sec = (cand_sec * speedup) if (cand_sec and speedup) else None
        out.append(
            CandidateConfig(
                schema="flux_sweep",
                run_dir=run_dir,
                model=model,
                benchmark=benchmark,
                method=method,
                cfg_mode=cfg_specific_mode,
                config_id=config_id,
                variant_label=variant_id,
                source_file=str(manifest_path),
                reported_cases=len(pair_rows) if pair_rows else (len(cases) or None),
                expected_cases=expected_cases,
                mean_lpips=safe_finite_float(sum_row.get("mean_lpips")),
                mean_psnr=safe_finite_float(sum_row.get("mean_psnr")),
                mean_ssim=safe_finite_float(sum_row.get("mean_ssim")),
                latency_s=cand_sec,
                speedup=speedup,
                manifests=manifests,
                row_loader=_make_loader(),
            )
        )
    return out


def _parse_schema_c_flux_replay(run_dir: Path) -> list[CandidateConfig]:
    cases_jsonl = run_dir / "control/cases.jsonl"
    if not cases_jsonl.is_file():
        return []
    cases = _read_jsonl(cases_jsonl)
    state_path = run_dir / "control/state.json"
    state_payload: dict[str, Any] = {}
    if state_path.is_file():
        try:
            state_payload = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state_payload = {}
    model, benchmark, cfg_mode = _infer_run_context(run_dir, state_payload)
    model = model or "FLUX.1 Kontext Dev"
    expected_cases = BENCHMARK_EXPECTED_CASES.get(benchmark or "", None)
    manifests = [cases_jsonl]

    pair_csv = run_dir / "metrics/pair_metrics.csv"
    pair_rows_all = _read_csv(pair_csv) if pair_csv.is_file() else []
    pair_by_prof: dict[str, list[dict[str, str]]] = defaultdict(list)
    pair_lookup: dict[tuple[str, str, str], dict[str, str]] = {}
    dense_map: dict[tuple[str, str], tuple[Path, float | None]] = {}
    for r in pair_rows_all:
        prof = str(r.get("profile_id") or r.get("config_id") or "")
        cat = str(r.get("category_slug") or r.get("category") or "")
        tag = str(r.get("case_tag") or "")
        dp = _resolve_maybe_moved_path(r.get("dense_path") or "", (run_dir,))
        ds = safe_finite_float(r.get("dense_seconds"))
        if dp.is_file():
            dense_map.setdefault((cat, tag), (dp, ds))
        if prof:
            pair_by_prof[prof].append(r)
            pair_lookup[(prof, cat, tag)] = r

    # Index any routed summary / route_test_rows / partial_replay_rows / full_dataset_replay
    out: list[CandidateConfig] = []

    # 1. Dense baseline entry
    def _load_dense() -> list[CandidateRow]:
        rows: list[CandidateRow] = []
        for c in cases:
            cat = str(c.get("category_slug") or "")
            tag = str(c.get("case_tag") or "")
            dp = dense_map.get((cat, tag), (run_dir / "runs/dense" / cat / tag / "output.png", None))[0]
            if not dp.is_file():
                alt = run_dir / "runs/dense" / cat / tag / "output.png"
                if alt.is_file():
                    dp = alt.resolve()
            ds = dense_map.get((cat, tag), (dp, None))[1]
            if ds is None and dp.with_name("manifest.json").is_file():
                try:
                    ds = safe_finite_float(json.loads(dp.with_name("manifest.json").read_text(encoding="utf-8")).get("generation_seconds"))
                except Exception:
                    ds = None
            rows.append(
                CandidateRow(
                    case_tag=tag,
                    category=cat,
                    output_path=dp,
                    dense_path=dp,
                    instruction=str(c.get("instruction") or "") or None,
                    candidate_s=ds,
                    dense_s=ds,
                )
            )
        return rows

    out.append(
        CandidateConfig(
            schema="flux_replay",
            run_dir=run_dir,
            model=model,
            benchmark=benchmark,
            method="Dense",
            cfg_mode=cfg_mode,
            config_id="dense",
            source_file=str(cases_jsonl),
            reported_cases=len(cases),
            expected_cases=expected_cases,
            manifests=manifests,
            row_loader=_load_dense,
        )
    )

    # 2. Routed policies under offline_route_analysis / full_dataset_replay
    route_csvs = sorted(run_dir.glob("offline_route_analysis*/routes/*/route_test_rows.csv"))
    route_csvs += sorted(run_dir.glob("full_dataset_replay/selected_rows/*.csv"))
    if (run_dir / "offline_route_analysis/partial_replay_rows.csv").is_file():
        route_csvs.append(run_dir / "offline_route_analysis/partial_replay_rows.csv")
    for rcsv in route_csvs:
        rrows = _read_csv(rcsv)
        if not rrows:
            continue
        by_policy: dict[str, list[dict[str, str]]] = defaultdict(list)
        default_pol = f"route__{rcsv.parent.name}" if rcsv.name == "route_test_rows.csv" else rcsv.stem
        for r in rrows:
            by_policy[str(r.get("replay_policy") or default_pol)].append(r)
        for pol, prows in sorted(by_policy.items()):
            lpips_vals = [v for v in (safe_finite_float(x.get("lpips") or x.get("lpips_vs_baseline")) for x in prows) if v is not None]
            psnr_vals = [v for v in (safe_finite_float(x.get("psnr") or x.get("psnr_vs_baseline")) for x in prows) if v is not None]
            ssim_vals = [v for v in (safe_finite_float(x.get("ssim") or x.get("ssim_vs_baseline")) for x in prows) if v is not None]
            c_secs = [v for v in (safe_finite_float(x.get("candidate_seconds") or x.get("time_sec")) for x in prows) if v is not None]
            d_secs = [v for v in (safe_finite_float(x.get("dense_seconds") or x.get("estimated_baseline_time_sec")) for x in prows) if v is not None]

            def _make_route_loader(p_list=prows) -> Callable[[], list[CandidateRow]]:
                def _load() -> list[CandidateRow]:
                    res: list[CandidateRow] = []
                    for r in p_list:
                        cat = str(r.get("category_slug") or r.get("category") or "")
                        tag = str(r.get("case_tag") or "")
                        prof = str(r.get("profile_id") or r.get("config_id") or "")
                        cp = _resolve_maybe_moved_path(r.get("candidate_path") or r.get("final_image_path") or "", (run_dir,))
                        if not cp.is_file() and prof:
                            pr = pair_lookup.get((prof, cat, tag))
                            if pr:
                                cp = _resolve_maybe_moved_path(pr.get("candidate_path") or "", (run_dir,))
                            if not cp.is_file():
                                alt = run_dir / "runs/grid" / prof / cat / tag / "output.png"
                                if alt.is_file():
                                    cp = alt.resolve()
                        dp = _resolve_maybe_moved_path(r.get("dense_path") or r.get("baseline_image_path") or "", (run_dir,))
                        if not dp.is_file():
                            dp = dense_map.get((cat, tag), (dp, None))[0]
                        res.append(
                            CandidateRow(
                                case_tag=tag,
                                category=cat,
                                output_path=cp,
                                dense_path=dp if dp else None,
                                lpips=safe_finite_float(r.get("lpips") or r.get("lpips_vs_baseline")),
                                psnr=safe_float(r.get("psnr") or r.get("psnr_vs_baseline")),
                                ssim=safe_finite_float(r.get("ssim") or r.get("ssim_vs_baseline")),
                            )
                        )
                    return res

                return _load

            out.append(
                CandidateConfig(
                    schema="flux_replay",
                    run_dir=run_dir,
                    model=model,
                    benchmark=benchmark,
                    method="SparseEdit",
                    cfg_mode=cfg_mode,
                    config_id=pol,
                    source_file=str(rcsv),
                    reported_cases=len(prows),
                    expected_cases=expected_cases,
                    mean_lpips=mean(lpips_vals) if lpips_vals else None,
                    mean_psnr=mean(psnr_vals) if psnr_vals else None,
                    mean_ssim=mean(ssim_vals) if ssim_vals else None,
                    latency_s=mean(c_secs) if c_secs else None,
                    speedup=(sum(d_secs) / sum(c_secs)) if (d_secs and c_secs and sum(c_secs) > 0) else None,
                    manifests=manifests,
                    row_loader=_make_route_loader(),
                )
            )

    # 3. Fixed profiles from fixed_profile_summary.csv + pair_metrics.csv
    fixed_csv = run_dir / "offline_route_analysis/fixed_profile_summary.csv"
    fixed_map: dict[str, dict[str, str]] = {}
    if fixed_csv.is_file():
        for r in _read_csv(fixed_csv):
            fixed_map[str(r.get("profile_id") or r.get("config_id") or "")] = r

    for prof in sorted(set(pair_by_prof) | set(fixed_map)):
        if not prof:
            continue
        f_row = fixed_map.get(prof, {})
        p_rows = pair_by_prof.get(prof, [])
        lpips_vals = [v for v in (safe_finite_float(r.get("lpips")) for r in p_rows) if v is not None]
        psnr_vals = [v for v in (safe_finite_float(r.get("psnr")) for r in p_rows) if v is not None]
        ssim_vals = [v for v in (safe_finite_float(r.get("ssim")) for r in p_rows) if v is not None]
        c_secs = [v for v in (safe_finite_float(r.get("candidate_seconds")) for r in p_rows) if v is not None]
        d_secs = [v for v in (safe_finite_float(r.get("dense_seconds")) for r in p_rows) if v is not None]

        def _make_fixed_loader(p_id=prof, pl=p_rows) -> Callable[[], list[CandidateRow]]:
            def _load() -> list[CandidateRow]:
                if pl:
                    return [
                        CandidateRow(
                            case_tag=str(r.get("case_tag") or ""),
                            category=str(r.get("category_slug") or r.get("category") or ""),
                            output_path=_resolve_maybe_moved_path(r.get("candidate_path") or "", (run_dir,)),
                            dense_path=_resolve_maybe_moved_path(r.get("dense_path") or "", (run_dir,)),
                            lpips=safe_finite_float(r.get("lpips")),
                            psnr=safe_float(r.get("psnr")),
                            ssim=safe_finite_float(r.get("ssim")),
                        )
                        for r in pl
                    ]
                return [
                    CandidateRow(
                        case_tag=str(c.get("case_tag") or ""),
                        category=str(c.get("category_slug") or ""),
                        output_path=run_dir / "runs/grid" / p_id / str(c.get("category_slug") or "") / str(c.get("case_tag") or "") / "output.png",
                        dense_path=dense_map.get((str(c.get("category_slug") or ""), str(c.get("case_tag") or "")), (None, None))[0],
                    )
                    for c in cases
                ]

            return _load

        out.append(
            CandidateConfig(
                schema="flux_replay",
                run_dir=run_dir,
                model=model,
                benchmark=benchmark,
                method="SparseEdit",
                cfg_mode=cfg_mode,
                config_id=prof,
                source_file=str(fixed_csv if fixed_csv.is_file() else pair_csv),
                reported_cases=int(f_row["case_count"]) if f_row.get("case_count") else (len(p_rows) or len(cases)),
                expected_cases=expected_cases,
                mean_lpips=safe_finite_float(f_row.get("mean_lpips")) or (mean(lpips_vals) if lpips_vals else None),
                mean_psnr=safe_finite_float(f_row.get("mean_psnr")) or (mean(psnr_vals) if psnr_vals else None),
                mean_ssim=safe_finite_float(f_row.get("mean_ssim")) or (mean(ssim_vals) if ssim_vals else None),
                latency_s=safe_finite_float(f_row.get("mean_candidate_seconds") or f_row.get("mean_time_sec")) or (mean(c_secs) if c_secs else None),
                speedup=safe_finite_float(f_row.get("aggregate_speedup") or f_row.get("total_speedup")) or (
                    (sum(d_secs) / sum(c_secs)) if (d_secs and c_secs and sum(c_secs) > 0) else None
                ),
                manifests=manifests,
                row_loader=_make_fixed_loader(),
            )
        )
    return out


def _group_strategy_rows_into_configs(
    *,
    schema: str,
    run_dir: Path,
    csv_path: Path,
    rows: list[dict[str, str]],
    model: str | None,
    benchmark: str | None,
    cfg_mode: str,
    manifests: list[Path],
    dense_map: dict[tuple[str, str], tuple[Path, str | None, float | None]] | None = None,
) -> list[CandidateConfig]:
    rel_parent = ""
    try:
        rel_dir = csv_path.parent.relative_to(run_dir)
        if str(rel_dir) != ".":
            filtered_parts = [
                p
                for p in rel_dir.parts
                if p not in ("baseline_cache_backend_accuracy", "summary", "cache_summary")
            ]
            rel_parent = "/".join(filtered_parts)
    except ValueError:
        rel_parent = ""

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        raw_method = str(r.get("method") or r.get("backend") or "")
        strategy = str(r.get("strategy_name") or r.get("strategy") or "")
        if not raw_method:
            if "teacache_image_path" in r or "teacache" in csv_path.name.lower():
                raw_method = "teacache"
            elif "cachedit" in csv_path.name.lower():
                raw_method = "cachedit"
        cfg_id = str(r.get("config_id") or r.get("label") or r.get("case_id") or r.get("profile") or "")
        if not cfg_id:
            group = str(r.get("group_name") or "")
            ratio = str(r.get("ratio") or "")
            prefix = strategy or raw_method
            cfg_id = f"{prefix}__{group}" if group else (f"{prefix}__r{ratio}" if ratio else prefix)
            if rel_parent:
                cfg_id = f"{rel_parent}/{cfg_id}" if cfg_id else rel_parent
        method_hint = raw_method or strategy or cfg_id
        if (not raw_method or raw_method.lower() == "baseline") and rel_parent:
            parent_method = canonicalize_method(rel_parent)
            if parent_method and parent_method != "Dense":
                method_hint = rel_parent
        method = canonicalize_method(method_hint, cfg_id, strategy)
        if not method:
            continue
        grouped[(method, cfg_id)].append(r)

    expected_cases = BENCHMARK_EXPECTED_CASES.get(benchmark or "", None)
    configs: list[CandidateConfig] = []
    for (method, cfg_id), grp in sorted(grouped.items()):
        # De-duplicate by (category_slug, case_tag/key), keeping the last row if repeated
        dedup: dict[tuple[str, str], dict[str, str]] = {}
        for r in grp:
            cat = str(r.get("category_slug") or r.get("category") or "")
            tag = str(r.get("case_tag") or r.get("key") or r.get("case_id") or "")
            dedup[(cat, tag)] = r
        urows = list(dedup.values())

        lpips_vals = [
            v
            for v in (
                safe_finite_float(r.get("lpips_vs_baseline") or r.get("lpips_vs_dense") or r.get("backend_lpips") or r.get("teacache_lpips") or r.get("lpips"))
                for r in urows
            )
            if v is not None
        ]
        psnr_vals = [
            v
            for v in (
                safe_finite_float(r.get("psnr_vs_baseline") or r.get("psnr_vs_dense") or r.get("backend_psnr") or r.get("teacache_psnr") or r.get("psnr"))
                for r in urows
            )
            if v is not None
        ]
        ssim_vals = [
            v
            for v in (
                safe_finite_float(r.get("ssim_vs_baseline") or r.get("ssim_vs_dense") or r.get("backend_ssim") or r.get("teacache_ssim") or r.get("ssim"))
                for r in urows
            )
            if v is not None
        ]
        c_secs = [
            v
            for v in (
                safe_finite_float(
                    r.get("e2e_time_sec")
                    or r.get("method_e2e_time_sec")
                    or r.get("backend_time_sec")
                    or r.get("teacache_time_sec")
                    or r.get("time_sec")
                    or r.get("candidate_seconds")
                )
                for r in urows
            )
            if v is not None
        ]
        d_secs = []
        for r in urows:
            ds = safe_finite_float(
                r.get("baseline_e2e_time_sec")
                or r.get("baseline_time_sec")
                or r.get("estimated_baseline_time_sec")
                or r.get("dense_seconds")
            )
            if ds is None:
                t = safe_finite_float(
                    r.get("time_sec")
                    or r.get("e2e_time_sec")
                    or r.get("backend_time_sec")
                    or r.get("teacache_time_sec")
                )
                sp = safe_finite_float(r.get("speedup_vs_baseline") or r.get("e2e_speedup_vs_baseline"))
                if t and sp:
                    ds = t * sp
            if ds is not None:
                d_secs.append(ds)

        def _make_loader(items=urows, is_dense=(method == "Dense")) -> Callable[[], list[CandidateRow]]:
            def _load() -> list[CandidateRow]:
                res: list[CandidateRow] = []
                for r in items:
                    cat = str(r.get("category_slug") or r.get("category") or "")
                    tag = str(r.get("case_tag") or r.get("key") or r.get("case_id") or "")
                    raw_cand = (
                        r.get("final_image_path")
                        or r.get("method_image_path")
                        or r.get("backend_image_path")
                        or r.get("teacache_image_path")
                        or r.get("candidate_path")
                        or r.get("image_path")
                        or ""
                    )
                    cand_p = _resolve_maybe_moved_path(raw_cand, (csv_path.parent, run_dir))
                    raw_dense = r.get("baseline_image_path") or r.get("dense_path") or ""
                    dense_p: Path | None = None
                    if raw_dense:
                        dp = _resolve_maybe_moved_path(raw_dense, (csv_path.parent, run_dir))
                        dense_p = dp
                    elif is_dense:
                        dense_p = cand_p
                    elif dense_map and (cat, tag) in dense_map:
                        dense_p = dense_map[(cat, tag)][0]
                    src_raw = r.get("source_image_path") or r.get("input_image") or ""
                    in_p = _resolve_maybe_moved_path(src_raw, (csv_path.parent, run_dir)) if src_raw else None
                    res.append(
                        CandidateRow(
                            case_tag=tag,
                            category=cat,
                            output_path=cand_p,
                            dense_path=dense_p,
                            source_key=str(r.get("source_key") or r.get("key") or "") or None,
                            instruction=str(r.get("instruction") or "") or None,
                            input_path=in_p if in_p and in_p.is_file() else None,
                            lpips=safe_finite_float(r.get("lpips_vs_baseline") or r.get("lpips_vs_dense") or r.get("backend_lpips") or r.get("teacache_lpips") or r.get("lpips")),
                            psnr=safe_float(r.get("psnr_vs_baseline") or r.get("psnr_vs_dense") or r.get("backend_psnr") or r.get("teacache_psnr") or r.get("psnr")),
                            ssim=safe_finite_float(r.get("ssim_vs_baseline") or r.get("ssim_vs_dense") or r.get("backend_ssim") or r.get("teacache_ssim") or r.get("ssim")),
                            candidate_s=safe_finite_float(
                                r.get("e2e_time_sec")
                                or r.get("method_e2e_time_sec")
                                or r.get("backend_time_sec")
                                or r.get("teacache_time_sec")
                                or r.get("time_sec")
                            ),
                        )
                    )
                return res

            return _load

        configs.append(
            CandidateConfig(
                schema=schema,
                run_dir=run_dir,
                model=model,
                benchmark=benchmark,
                method=method,
                cfg_mode=cfg_mode,
                config_id=cfg_id,
                source_file=str(csv_path),
                reported_cases=len(urows),
                expected_cases=expected_cases,
                mean_lpips=mean(lpips_vals) if lpips_vals else None,
                mean_psnr=mean(psnr_vals) if psnr_vals else None,
                mean_ssim=mean(ssim_vals) if ssim_vals else None,
                latency_s=mean(c_secs) if c_secs else None,
                speedup=(sum(d_secs) / sum(c_secs)) if (d_secs and c_secs and sum(c_secs) > 0) else None,
                manifests=manifests,
                row_loader=_make_loader(),
            )
        )
    return configs


def _find_shallow_row_csvs(run_dir: Path, *, max_depth: int = 4) -> list[Path]:
    """Find *_rows.csv up to depth max_depth without descending into per-case trees."""
    skip_dirs = SHALLOW_SKIP_DIRS | {"no_model"}
    found: list[Path] = []
    queue: list[tuple[Path, int]] = [(run_dir, 0)]
    while queue:
        cur, depth = queue.pop(0)
        for p in sorted(cur.glob("*_rows.csv")):
            if not p.is_file() or p.name == "case_profile_rows.csv":
                continue
            if "baseline_cache_backends" in p.name and (cur / "baseline_cache_backends_rows.csv").is_file() and p.name != "baseline_cache_backends_rows.csv":
                continue
            found.append(p)
        if depth >= max_depth:
            continue
        for sub in sorted(cur.iterdir()):
            if sub.is_dir() and sub.name not in skip_dirs and not sub.name.startswith("."):
                queue.append((sub, depth + 1))
    return found


def _find_frontier_case_image(base_dir: Path, category: str, tag: str, strategy: str) -> Path | None:
    case_dirs = [base_dir / category / tag, base_dir / tag] if category else [base_dir / tag]
    for cd in case_dirs:
        if not cd.is_dir():
            continue
        for cand in (cd / strategy / f"{strategy}.png", cd / f"{strategy}.png"):
            if cand.is_file():
                return cand
    return None


def _collect_frontier_configs(
    *,
    schema: str,
    run_dir: Path,
    dense_cases_path: Path | None,
    dense_roots: Sequence[Path],
    search_parents: Sequence[Path],
    model: str | None,
    benchmark: str | None,
    cfg_mode: str,
    manifests: list[Path],
    existing_keys: set[tuple[str, str]],
) -> list[CandidateConfig]:
    """Direct frontier/ fallback for sweeps whose summary/rows.csv was not exported."""
    if dense_cases_path is None or not dense_cases_path.is_file():
        return []
    cases = _read_jsonl(dense_cases_path)
    if not cases:
        return []

    sample_cases = cases[:3]
    dense_base: Path | None = None
    dense_strat: str = "baseline"
    for dr in dense_roots:
        if not dr.is_dir():
            continue
        for sub in (dr / "baseline", dr / "frontier/ratio_1p0", dr):
            if not sub.is_dir():
                continue
            for ds in ("baseline", "dense"):
                if any(
                    _find_frontier_case_image(sub, str(c.get("category_slug") or c.get("task_type") or ""), str(c.get("case_tag") or c.get("key") or ""), ds)
                    is not None
                    for c in sample_cases
                ):
                    dense_base = sub
                    dense_strat = ds
                    break
            if dense_base is not None:
                break
        if dense_base is not None:
            break

    expected_cases = BENCHMARK_EXPECTED_CASES.get(benchmark or "", None)
    configs: list[CandidateConfig] = []

    if dense_base is not None and ("Dense", "direct_dense") not in existing_keys and not any(k[0] == "Dense" for k in existing_keys):
        def _load_dense_direct(db=dense_base, d_st=dense_strat, cs=cases) -> list[CandidateRow]:
            rows: list[CandidateRow] = []
            for c in cs:
                cat = str(c.get("category_slug") or c.get("task_type") or "")
                tag = str(c.get("case_tag") or c.get("key") or "")
                dp = _find_frontier_case_image(db, cat, tag, d_st) or (db / cat / tag / d_st / f"{d_st}.png")
                rows.append(
                    CandidateRow(
                        case_tag=tag,
                        category=cat,
                        output_path=dp,
                        dense_path=dp,
                        source_key=str(c.get("source_key") or c.get("key") or "") or None,
                        instruction=str(c.get("instruction") or "") or None,
                        input_path=Path(str(c["image_path"])) if c.get("image_path") and Path(str(c["image_path"])).is_file() else None,
                    )
                )
            return rows

        configs.append(
            CandidateConfig(
                schema=schema,
                run_dir=run_dir,
                model=model,
                benchmark=benchmark,
                method="Dense",
                cfg_mode=cfg_mode,
                config_id="direct_dense",
                source_file=str(dense_base),
                reported_cases=len(cases),
                expected_cases=expected_cases,
                manifests=manifests,
                row_loader=_load_dense_direct,
            )
        )

    for parent_root in search_parents:
        if not parent_root.is_dir():
            continue
        for method_dir_name, strategies in SUPPORTED_METHOD_STRATEGIES.items():
            method_root = parent_root / method_dir_name
            if not method_root.is_dir():
                continue
            method_canonical = canonicalize_method(method_dir_name)
            if not method_canonical:
                continue
            cfg_dirs = [p for p in sorted(method_root.iterdir()) if p.is_dir() and p.name not in ("summary", "logs", "no_model")]
            if (method_root / "frontier").is_dir():
                cfg_dirs.append(method_root)
            frontier_dirs: list[Path] = []
            for cd in cfg_dirs:
                if (cd / "frontier").is_dir():
                    frontier_dirs.append(cd / "frontier")
                for subf in sorted(cd.glob("*/frontier")):
                    if subf.is_dir() and subf.parent.name not in ("logs", "no_model", "summary"):
                        frontier_dirs.append(subf)
            group_dirs: list[Path] = []
            for fdir in frontier_dirs:
                rdirs = [rp for rp in sorted(fdir.glob("ratio_*")) if rp.is_dir()]
                group_dirs.extend(rdirs or [fdir])

            for gdir in group_dirs:
                rel_prefix = gdir.relative_to(parent_root).as_posix()
                for strat in strategies:
                    has_any = any(
                        _find_frontier_case_image(gdir, str(c.get("category_slug") or c.get("task_type") or ""), str(c.get("case_tag") or c.get("key") or ""), strat)
                        is not None
                        for c in sample_cases
                    )
                    if not has_any:
                        continue
                    cfg_id = f"{rel_prefix}/{strat}"
                    if (method_canonical, cfg_id) in existing_keys:
                        continue
                    existing_keys.add((method_canonical, cfg_id))

                    def _make_direct_loader(gd=gdir, st=strat, db=dense_base, d_st=dense_strat, cs=cases) -> Callable[[], list[CandidateRow]]:
                        def _load() -> list[CandidateRow]:
                            rows: list[CandidateRow] = []
                            for c in cs:
                                cat = str(c.get("category_slug") or c.get("task_type") or "")
                                tag = str(c.get("case_tag") or c.get("key") or "")
                                out_p = _find_frontier_case_image(gd, cat, tag, st) or (gd / cat / tag / st / f"{st}.png")
                                dense_p = _find_frontier_case_image(db, cat, tag, d_st) if db is not None else None
                                rows.append(
                                    CandidateRow(
                                        case_tag=tag,
                                        category=cat,
                                        output_path=out_p,
                                        dense_path=dense_p,
                                        source_key=str(c.get("source_key") or c.get("key") or "") or None,
                                        instruction=str(c.get("instruction") or "") or None,
                                        input_path=Path(str(c["image_path"])) if c.get("image_path") and Path(str(c["image_path"])).is_file() else None,
                                    )
                                )
                            return rows

                        return _load

                    configs.append(
                        CandidateConfig(
                            schema=schema,
                            run_dir=run_dir,
                            model=model,
                            benchmark=benchmark,
                            method=method_canonical,
                            cfg_mode=cfg_mode,
                            config_id=cfg_id,
                            source_file=str(gdir),
                            reported_cases=len(cases),
                            expected_cases=expected_cases,
                            manifests=manifests,
                            row_loader=_make_direct_loader(),
                            notes="direct_frontier_fallback",
                        )
                    )
    return configs


def _parse_schema_a1_supported_sweep(run_dir: Path) -> list[CandidateConfig]:
    dense_cases = run_dir / "dense/no_model/selected_cases.jsonl"
    if not dense_cases.is_file():
        return []
    model, benchmark, cfg_mode = _infer_run_context(run_dir)
    manifests = [dense_cases]
    configs: list[CandidateConfig] = []
    rows_csv = run_dir / "summary/rows.csv"
    if rows_csv.is_file():
        configs.extend(
            _group_strategy_rows_into_configs(
                schema="supported_sweep",
                run_dir=run_dir,
                csv_path=rows_csv,
                rows=_read_csv(rows_csv),
                model=model,
                benchmark=benchmark,
                cfg_mode=cfg_mode,
                manifests=manifests,
            )
        )
    else:
        for rcsv in _find_shallow_row_csvs(run_dir, max_depth=4):
            rows = _read_csv(rcsv)
            if not rows:
                continue
            configs.extend(
                _group_strategy_rows_into_configs(
                    schema="supported_sweep",
                    run_dir=run_dir,
                    csv_path=rcsv,
                    rows=rows,
                    model=model,
                    benchmark=benchmark,
                    cfg_mode=cfg_mode,
                    manifests=manifests,
                )
            )

    existing_keys = {(c.method or "", c.config_id) for c in configs}
    configs.extend(
        _collect_frontier_configs(
            schema="supported_sweep",
            run_dir=run_dir,
            dense_cases_path=dense_cases,
            dense_roots=(run_dir / "dense",),
            search_parents=(run_dir,),
            model=model,
            benchmark=benchmark,
            cfg_mode=cfg_mode,
            manifests=manifests,
            existing_keys=existing_keys,
        )
    )
    return configs


def _reconstruct_avd_candidate_path(
    mode_dir: Path,
    *,
    profile_id: str,
    variant_label: str,
    ratio: str,
    category: str,
    case_tag: str,
) -> Path | None:
    """Resolve SparseEdit + AVD candidate PNG when selected_rows/*.csv omits final_image_path."""
    # profile_id pattern: "<variant_label>__<strategy_name>__ratio_<ratio_tag>"
    parts = profile_id.split("__")
    var = variant_label or (parts[0] if parts else "")
    strat = parts[1] if len(parts) >= 2 else "sparseedit"
    r_str = ratio or (parts[2].replace("ratio_", "").replace("p", ".") if len(parts) >= 3 else "")
    try:
        r_tag = f"ratio_{str(float(r_str)).replace('.', 'p')}" if r_str else ""
    except ValueError:
        r_tag = ""
    candidates: list[Path] = []
    if var and r_tag:
        case_dir = mode_dir / var / "frontier" / r_tag / category / case_tag
        candidates.extend(
            [
                case_dir / strat / f"{strat}.png",
                case_dir / f"{strat}.png",
                case_dir / "sparseedit/sparseedit.png",
            ]
        )
        bundle = case_dir / "llm_analysis_bundle.json"
        if bundle.is_file():
            try:
                b = json.loads(bundle.read_text(encoding="utf-8"))
                for st in b.get("strategies", []):
                    if not strat or st.get("strategy_name") == strat:
                        for key in ("final_image_path", "image_path"):
                            p = st.get("artifacts", {}).get(key) or st.get(key)
                            if p:
                                candidates.insert(0, Path(str(p)))
            except Exception:
                pass
    for c in candidates:
        resolved = _resolve_maybe_moved_path(c, (mode_dir,))
        if resolved.is_file():
            return resolved
    return candidates[0] if candidates else None


def _parse_schema_a2_avd_replay(run_dir: Path) -> list[CandidateConfig]:
    mode_dirs = [sub for sub in (run_dir, run_dir / "cfg_on", run_dir / "cfg_off") if (sub / "full_dataset_replay/full_replay_summary.csv").is_file() or any(sub.glob("offline_route_analysis*/fixed_profile_summary.csv"))]
    if not mode_dirs:
        return []

    out: list[CandidateConfig] = []
    for mode_dir in mode_dirs:
        model, benchmark, cfg_mode = _infer_run_context(mode_dir)
        expected_cases = BENCHMARK_EXPECTED_CASES.get(benchmark or "", None)
        manifests = [
            p
            for p in (
                mode_dir / "shared_metric_baseline/no_model/selected_cases.jsonl",
                mode_dir / "shared_metric_baseline/selected_cases.jsonl",
                mode_dir / "no_model/selected_cases.jsonl",
            )
            if p.is_file()
        ]
        # Lazy shared lookup across case_profile_rows.csv (only loaded if row_loader is called!)
        analysis_dir = next(iter(sorted(mode_dir.glob("offline_route_analysis*"))), None)
        case_profile_cache: dict[tuple[str, str, str], dict[str, str]] | None = None
        dense_from_selected: dict[tuple[str, str], Path] | None = None

        def _get_case_profiles() -> dict[tuple[str, str, str], dict[str, str]]:
            nonlocal case_profile_cache
            if case_profile_cache is None:
                case_profile_cache = {}
                if analysis_dir and (analysis_dir / "case_profile_rows.csv").is_file():
                    for r in _read_csv(analysis_dir / "case_profile_rows.csv"):
                        k = (
                            str(r.get("category_slug") or r.get("category") or ""),
                            str(r.get("case_tag") or r.get("key") or ""),
                            str(r.get("profile_id") or ""),
                        )
                        case_profile_cache[k] = r
            return case_profile_cache

        def _get_dense_map() -> dict[tuple[str, str], Path]:
            nonlocal dense_from_selected
            if dense_from_selected is None:
                dense_from_selected = {}
                # Try selected_cases.jsonl or shared_metric_baseline strategy rows first
                for bcsv in sorted((mode_dir / "shared_metric_baseline").glob("*strategy_rows.csv"))[:1]:
                    for r in _read_csv(bcsv):
                        if str(r.get("strategy_name") or "") in ("baseline", "dense", ""):
                            cat = str(r.get("category_slug") or "")
                            tag = str(r.get("case_tag") or r.get("key") or "")
                            p = _resolve_maybe_moved_path(
                                r.get("final_image_path") or r.get("baseline_image_path") or "",
                                (mode_dir,),
                            )
                            if p.is_file():
                                dense_from_selected[(cat, tag)] = p
                if not dense_from_selected:
                    for sr in sorted(mode_dir.glob("full_dataset_replay/selected_rows/*.csv"))[:1]:
                        for r in _read_csv(sr):
                            cat = str(r.get("category_slug") or "")
                            tag = str(r.get("case_tag") or "")
                            p = _resolve_maybe_moved_path(r.get("baseline_image_path") or "", (mode_dir,))
                            if p.is_file():
                                dense_from_selected[(cat, tag)] = p
            return dense_from_selected

        # Also add Dense row from shared_metric_baseline
        if manifests:
            cases = _read_jsonl(manifests[0])

            def _load_replay_dense(md=mode_dir, cs=cases) -> list[CandidateRow]:
                dmap = _get_dense_map()
                rows: list[CandidateRow] = []
                for c in cs:
                    cat = str(c.get("category_slug") or c.get("task_type") or "")
                    tag = str(c.get("case_tag") or c.get("key") or "")
                    dp = dmap.get((cat, tag))
                    if dp is None:
                        cand = md / "shared_metric_baseline/frontier/ratio_1p0" / cat / tag / "baseline/baseline.png"
                        if cand.is_file():
                            dp = cand.resolve()
                        else:
                            dp = cand
                    rows.append(
                        CandidateRow(
                            case_tag=tag,
                            category=cat,
                            output_path=dp,
                            dense_path=dp,
                            source_key=str(c.get("source_key") or c.get("key") or "") or None,
                            instruction=str(c.get("instruction") or "") or None,
                            input_path=Path(str(c["image_path"])) if c.get("image_path") and Path(str(c["image_path"])).is_file() else None,
                        )
                    )
                return rows

            out.append(
                CandidateConfig(
                    schema="avd_replay",
                    run_dir=mode_dir,
                    model=model,
                    benchmark=benchmark,
                    method="Dense",
                    cfg_mode=cfg_mode,
                    config_id="shared_metric_baseline",
                    source_file=str(manifests[0]),
                    reported_cases=len(cases),
                    expected_cases=expected_cases,
                    manifests=manifests,
                    row_loader=_load_replay_dense,
                )
            )

        def _make_avd_sel_loader(md: Path, sc: Path) -> Callable[[], list[CandidateRow]]:
            def _load() -> list[CandidateRow]:
                cp_idx = _get_case_profiles()
                dmap = _get_dense_map()
                rows: list[CandidateRow] = []
                for r in _read_csv(sc):
                    cat = str(r.get("category_slug") or r.get("category") or "")
                    tag = str(r.get("case_tag") or r.get("key") or "")
                    pid = str(r.get("profile_id") or "")
                    dp = _resolve_maybe_moved_path(r.get("baseline_image_path") or r.get("dense_path") or "", (md,))
                    if not dp.is_file():
                        dp = dmap.get((cat, tag), dp)
                    cp_row = cp_idx.get((cat, tag, pid), {})
                    raw_cand = (
                        r.get("final_image_path")
                        or r.get("candidate_path")
                        or cp_row.get("final_image_path")
                        or cp_row.get("method_image_path")
                        or ""
                    )
                    cand_p = _resolve_maybe_moved_path(raw_cand, (md,)) if raw_cand else None
                    if cand_p is None or not cand_p.is_file():
                        cand_p = _reconstruct_avd_candidate_path(
                            md,
                            profile_id=pid,
                            variant_label=str(r.get("variant_label") or cp_row.get("variant_label") or ""),
                            ratio=str(r.get("ratio") or cp_row.get("ratio") or ""),
                            category=cat,
                            case_tag=tag,
                        ) or (md / f"missing_{pid}_{tag}.png")
                    rows.append(
                        CandidateRow(
                            case_tag=tag,
                            category=cat,
                            output_path=cand_p,
                            dense_path=dp,
                            lpips=safe_finite_float(r.get("lpips_vs_baseline") or r.get("lpips")),
                            psnr=safe_float(r.get("psnr_vs_baseline") or r.get("psnr")),
                            ssim=safe_finite_float(r.get("ssim_vs_baseline") or r.get("ssim")),
                            candidate_s=safe_finite_float(r.get("time_sec") or r.get("candidate_seconds")),
                            dense_s=safe_finite_float(r.get("estimated_baseline_time_sec") or r.get("dense_seconds")),
                        )
                    )
                return rows

            return _load

        # Routed policies in full_replay_summary.csv
        replay_csv = mode_dir / "full_dataset_replay/full_replay_summary.csv"
        if replay_csv.is_file():
            for row in _read_csv(replay_csv):
                pol = str(row.get("policy") or "")
                kind = str(row.get("kind") or "")
                sel_csv = mode_dir / "full_dataset_replay/selected_rows" / f"{pol}.csv"
                if not pol or not sel_csv.is_file():
                    continue
                is_oracle = "oracle" in kind.lower() or "oracle" in pol.lower()
                out.append(
                    CandidateConfig(
                        schema="avd_replay",
                        run_dir=mode_dir,
                        model=model,
                        benchmark=benchmark,
                        method="SparseEdit",
                        cfg_mode=cfg_mode,
                        config_id=pol,
                        variant_label=kind,
                        source_file=str(sel_csv),
                        reported_cases=int(row["case_count"]) if row.get("case_count") else None,
                        expected_cases=expected_cases,
                        mean_lpips=safe_finite_float(row.get("mean_lpips")),
                        mean_psnr=safe_finite_float(row.get("mean_psnr")),
                        mean_ssim=safe_finite_float(row.get("mean_ssim")),
                        latency_s=safe_finite_float(row.get("mean_time_sec")),
                        speedup=safe_finite_float(row.get("aggregate_speedup")),
                        manifests=manifests,
                        row_loader=_make_avd_sel_loader(mode_dir, sel_csv),
                        notes="oracle" if is_oracle else "",
                    )
                )

        # Routed held-out test policies under offline_route_analysis*/routes/*/route_test_rows.csv
        if analysis_dir is not None:
            for rcsv in sorted(analysis_dir.glob("routes/*/route_test_rows.csv")):
                rrows = _read_csv(rcsv)
                if not rrows:
                    continue
                lp_v = [v for v in (safe_finite_float(x.get("lpips_vs_baseline") or x.get("lpips")) for x in rrows) if v is not None]
                ps_v = [v for v in (safe_finite_float(x.get("psnr_vs_baseline") or x.get("psnr")) for x in rrows) if v is not None]
                ss_v = [v for v in (safe_finite_float(x.get("ssim_vs_baseline") or x.get("ssim")) for x in rrows) if v is not None]
                c_s = [v for v in (safe_finite_float(x.get("time_sec") or x.get("candidate_seconds")) for x in rrows) if v is not None]
                d_s = [v for v in (safe_finite_float(x.get("estimated_baseline_time_sec") or x.get("dense_seconds")) for x in rrows) if v is not None]
                out.append(
                    CandidateConfig(
                        schema="avd_replay",
                        run_dir=mode_dir,
                        model=model,
                        benchmark=benchmark,
                        method="SparseEdit",
                        cfg_mode=cfg_mode,
                        config_id=f"route_test__{rcsv.parent.name}",
                        variant_label="heldout_route",
                        source_file=str(rcsv),
                        reported_cases=len(rrows),
                        expected_cases=expected_cases,
                        mean_lpips=mean(lp_v) if lp_v else None,
                        mean_psnr=mean(ps_v) if ps_v else None,
                        mean_ssim=mean(ss_v) if ss_v else None,
                        latency_s=mean(c_s) if c_s else None,
                        speedup=(sum(d_s) / sum(c_s)) if (d_s and c_s and sum(c_s) > 0) else None,
                        manifests=manifests,
                        row_loader=_make_avd_sel_loader(mode_dir, rcsv),
                    )
                )

        # Fixed profiles in fixed_profile_summary.csv
        fixed_csv = analysis_dir / "fixed_profile_summary.csv" if analysis_dir else None
        if fixed_csv and fixed_csv.is_file():
            for row in _read_csv(fixed_csv):
                pid = str(row.get("profile_id") or "")
                if not pid:
                    continue

                def _make_fixed_avd_loader(md=mode_dir, p_id=pid, r_meta=row) -> Callable[[], list[CandidateRow]]:
                    def _load() -> list[CandidateRow]:
                        cp_idx = _get_case_profiles()
                        dmap = _get_dense_map()
                        matched = [r for (c, t, p), r in sorted(cp_idx.items()) if p == p_id]
                        rows: list[CandidateRow] = []
                        for r in matched:
                            cat = str(r.get("category_slug") or r.get("category") or "")
                            tag = str(r.get("case_tag") or r.get("key") or "")
                            dp = _resolve_maybe_moved_path(r.get("baseline_image_path") or "", (md,))
                            if not dp.is_file():
                                dp = dmap.get((cat, tag), dp)
                            raw_cand = r.get("final_image_path") or r.get("method_image_path") or ""
                            cand_p = _resolve_maybe_moved_path(raw_cand, (md,)) if raw_cand else None
                            if cand_p is None or not cand_p.is_file():
                                cand_p = _reconstruct_avd_candidate_path(
                                    md,
                                    profile_id=p_id,
                                    variant_label=str(r.get("variant_label") or ""),
                                    ratio=str(r.get("ratio") or ""),
                                    category=cat,
                                    case_tag=tag,
                                ) or (md / f"missing_{p_id}_{tag}.png")
                            rows.append(
                                CandidateRow(
                                    case_tag=tag,
                                    category=cat,
                                    output_path=cand_p,
                                    dense_path=dp,
                                    lpips=safe_finite_float(r.get("lpips_vs_baseline")),
                                    psnr=safe_float(r.get("psnr_vs_baseline")),
                                    ssim=safe_finite_float(r.get("ssim_vs_baseline")),
                                    candidate_s=safe_finite_float(r.get("time_sec")),
                                    dense_s=safe_finite_float(r.get("estimated_baseline_time_sec")),
                                )
                            )
                        return rows

                    return _load

                out.append(
                    CandidateConfig(
                        schema="avd_replay",
                        run_dir=mode_dir,
                        model=model,
                        benchmark=benchmark,
                        method="SparseEdit",
                        cfg_mode=cfg_mode,
                        config_id=pid,
                        variant_label=str(row.get("variant_label") or ""),
                        source_file=str(fixed_csv),
                        reported_cases=int(row["case_count"]) if row.get("case_count") else None,
                        expected_cases=expected_cases,
                        mean_lpips=safe_finite_float(row.get("mean_lpips")),
                        mean_psnr=safe_finite_float(row.get("mean_psnr")),
                        mean_ssim=safe_finite_float(row.get("mean_ssim")),
                        latency_s=safe_finite_float(row.get("mean_time_sec")),
                        speedup=safe_finite_float(row.get("aggregate_speedup")),
                        manifests=manifests,
                        row_loader=_make_fixed_avd_loader(),
                    )
                )
    return out


def _parse_schema_a3_rows_sweep(run_dir: Path) -> list[CandidateConfig]:
    row_csvs = _find_shallow_row_csvs(run_dir, max_depth=4)
    model, benchmark, cfg_mode = _infer_run_context(run_dir)
    manifests = [
        p
        for p in (
            run_dir / "no_model/selected_cases.jsonl",
            run_dir / "baseline/no_model/selected_cases.jsonl",
            run_dir / "n28/baseline/no_model/selected_cases.jsonl",
            run_dir / "baseline/selected_cases.jsonl",
        )
        if p.is_file()
    ]
    out: list[CandidateConfig] = []
    for rcsv in row_csvs:
        rows = _read_csv(rcsv)
        if not rows:
            continue
        out.extend(
            _group_strategy_rows_into_configs(
                schema="rows_sweep",
                run_dir=run_dir,
                csv_path=rcsv,
                rows=rows,
                model=model,
                benchmark=benchmark,
                cfg_mode=cfg_mode,
                manifests=manifests,
            )
        )

    existing_keys = {(c.method or "", c.config_id) for c in out}
    dense_cases = next((p for p in manifests if "baseline" in p.parts or (run_dir / "baseline").is_dir() or (run_dir / "n28/baseline").is_dir()), None)
    if dense_cases is not None:
        out.extend(
            _collect_frontier_configs(
                schema="rows_sweep",
                run_dir=run_dir,
                dense_cases_path=dense_cases,
                dense_roots=(run_dir / "baseline", run_dir / "n28/baseline"),
                search_parents=(run_dir, run_dir / "n28"),
                model=model,
                benchmark=benchmark,
                cfg_mode=cfg_mode,
                manifests=manifests,
                existing_keys=existing_keys,
            )
        )
    return out


def _load_track_h_asset_inputs(assets_dir: Path, gedit_dataset: Path | None) -> dict[str, tuple[str, Path | None, Callable[[], Any] | None]]:
    """Load Track H frozen input images from materialized assets or offline GEdit-Bench Arrow shards."""
    out: dict[str, tuple[str, Path | None, Callable[[], Any] | None]] = {}
    bundles: list[tuple[str, dict[str, Any], Path]] = []
    for sub in ("qwen", "qwen_independent6", "flux", "flux_independent6", "longcat"):
        adir = assets_dir / sub
        if not adir.is_dir():
            continue
        if (adir / "bundle.json").is_file():
            data = json.loads((adir / "bundle.json").read_text(encoding="utf-8"))["cases"]
            for grp in data.values():
                for c in grp:
                    p = adir / "inputs" / c["input_filename"]
                    out[c["case_tag"]] = (c.get("instruction", ""), p.resolve() if p.is_file() else None, None)
                    bundles.append((c["case_tag"], c, adir))
        elif (adir / "cohort.json").is_file():
            data = json.loads((adir / "cohort.json").read_text(encoding="utf-8"))["cases"]
            for grp in data.values():
                for c in grp:
                    p = adir / c["input"]
                    out[c["case_tag"]] = (c.get("instruction", ""), p.resolve() if p.is_file() else None, None)
                    bundles.append((c["case_tag"], c, adir))

    # Materialize any missing deferred Track H inputs into memory on demand from GEdit-Bench
    if any(v[1] is None for v in out.values()) and gedit_dataset is not None and gedit_dataset.is_dir():
        try:
            import h20_assets  # type: ignore[import-not-found]
            idx_map = {c.get("dataset_index"): (tag, c) for tag, c, _ in bundles if c.get("dataset_index") is not None and out[tag][1] is None}
            if idx_map:
                # Lazily decode prepared PNG bytes using h20_assets.prepared_png on first access
                cached_png: dict[str, bytes] = {}
                for tag, c, _ in bundles:
                    if out[tag][1] is not None or c.get("dataset_index") is None:
                        continue
                    ds_idx = int(c["dataset_index"])
                    expected_key = c.get("key")
                    expected_sha = c.get("prepared_sha256") or c.get("input_sha256")

                    def _make_loader(idx=ds_idx, exp_k=expected_key, exp_s=expected_sha, ds=gedit_dataset, t=tag):
                        def _load():
                            from PIL import Image
                            raw = cached_png.get(t)
                            if raw is None:
                                with h20_assets._open_gedit_rows(ds) as get_row:
                                    rk, img_ctx = get_row(idx)
                                    with img_ctx as im:
                                        if exp_k and rk != exp_k:
                                            raise ValueError(f"GEdit row {idx} key {rk!r} != {exp_k!r}")
                                        raw = h20_assets.prepared_png(im)
                                        if exp_s and sha256_bytes(raw) != exp_s:
                                            raise ValueError(f"Frozen PNG SHA-256 differs for row {idx}")
                                cached_png[t] = raw
                            return Image.open(BytesIO(raw))

                        return _load

                    instr, _, _ = out[tag]
                    out[tag] = (instr, None, _make_loader())
        except Exception:
            pass
    return out


def _infer_track_h_row_model(st: str, row: dict[str, Any]) -> str:
    """Infer canonical model from stage and relative row fields (ignoring absolute run path)."""
    if st == "H1":
        return "Qwen-Image-Edit"
    if st in ("H2", "H7", "H12"):
        return "FLUX.1 Kontext Dev"
    if st == "H3":
        return "LongCat-Image-Edit"
    if st == "H11":
        return "Qwen-Image-Edit"
    if st in ("H6", "H8", "H9", "H10"):
        png_rel = str(row.get("png") or "").lower()
        shard_hint = str(row.get("_shard") or "").lower()
        spl_l = str(row.get("split") or "").lower()
        arm_l = str(row.get("arm") or "").lower()
        if (
            "longcat" in png_rel
            or "longcat" in shard_hint
            or "longcat" in spl_l
            or "warm_longcat" in spl_l
            or spl_l in ("fixed_heldout", "regret_speed6")
            or arm_l in ("sparse_graph", "sparse_graph_sidestream", "sparse_graph_cold", "sparse_graph_hot")
            or (arm_l == "ready" and ("longcat" in png_rel or "longcat" in shard_hint or "longcat" in spl_l))
            or (arm_l.startswith("online_kb_b") and not arm_l.endswith("_masked") and "qwen" not in png_rel)
        ):
            return "LongCat-Image-Edit"
        if (
            "qwen" in png_rel
            or "qwen" in shard_hint
            or "qwen" in spl_l
            or "trajectory" in spl_l
            or spl_l == "h6_trajectory"
            or arm_l.endswith("_masked")
            or arm_l.startswith(("masked_joint_cfg_b2", "varlen_joint_cfg_b2"))
            or arm_l in (
                "cond_persist_b1",
                "online_kb_masked",
                "online_kb",
                "b1_eager",
                "forced_b1_eager",
                "forced_varlen_eager",
                "forced_varlen_graph",
                "forced_masked_eager",
                "forced_masked_graph",
                "masked_eager",
                "masked_graph",
                "b1_decision_terminal_b2",
                "b1_decision_terminal_b2_masked",
                "serial_graph",
                "varlen_eager",
                "varlen_graph",
            )
        ):
            return "Qwen-Image-Edit"
        return "FLUX.1 Kontext Dev"
    return "FLUX.1 Kontext Dev"


def _parse_schema_d_track_h(
    run_dir: Path,
    *,
    ref_run_dir: Path | None,
    assets_dir: Path,
    gedit_dataset: Path | None,
) -> list[CandidateConfig]:
    """Parse Track H v5 / H8 / H9 runs (H1, H2, H3, H6, H7, H8, H9) into CandidateConfigs."""
    stage_requests: list[tuple[str, Path, list[dict[str, Any]]]] = []
    for stage in ("H1", "H2", "H3", "H6", "H7", "H8", "H9", "H10", "H11", "H12"):
        stage_dir = run_dir / stage
        if not stage_dir.is_dir():
            continue
        req_file = stage_dir / "requests.json"
        if req_file.is_file():
            rows = json.loads(req_file.read_text(encoding="utf-8"))
            for r in rows:
                copied = dict(r)
                copied["_base_dir"] = stage_dir
                stage_requests.append((stage, stage_dir, [copied]))
        else:
            for sreq in sorted(stage_dir.glob("shards/*/requests.json")):
                sdir = sreq.parent
                rows = json.loads(sreq.read_text(encoding="utf-8"))
                for r in rows:
                    copied = dict(r)
                    copied["_base_dir"] = sdir
                    copied["_shard"] = sdir.name
                    stage_requests.append((stage, sdir, [copied]))
    if not stage_requests:
        return []

    # Load optional ref_run dense outputs for H8 fallback
    ref_dense_exact: dict[tuple[str, int, str, str], Path] = {}
    ref_dense_src: dict[tuple[str, int, str], Path] = {}
    if ref_run_dir and ref_run_dir.is_dir():
        for st in ("H1", "H2", "H3"):
            rfile = ref_run_dir / st / "requests.json"
            if not rfile.is_file():
                continue
            for r in json.loads(rfile.read_text(encoding="utf-8")):
                if r.get("arm") == "dense" and r.get("png"):
                    p = (ref_run_dir / st / r["png"]).resolve()
                    if p.is_file():
                        ref_dense_exact[(st, int(r["resolution"]), str(r["split"]), str(r["source_id"]))] = p
                        ref_dense_src.setdefault((st, int(r["resolution"]), str(r["source_id"])), p)

    asset_inputs = _load_track_h_asset_inputs(assets_dir, gedit_dataset)

    # Flatten rows by (stage, model, resolution, split, budget_pct, arm)
    dense_lookup: dict[tuple[str, str, int, str, int, str, int], Path] = {}
    stage_fallback_dense: dict[tuple[str, str, int, str], Path] = {}
    grouped: dict[tuple[str, str, int, str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for st, _sdir, lst in stage_requests:
        for r in lst:
            res = int(r.get("resolution") or 0)
            spl = str(r.get("split") or "")
            bpct = round(100 * float(r.get("ratio") or 0.0))
            arm = str(r.get("arm") or "")
            rep = int(r.get("repetition") or 0)
            src_id = str(r.get("source_id") or "")
            row_model = _infer_track_h_row_model(st, r)
            r["_stage"] = st
            r["_model"] = row_model
            if arm == "dense" and r.get("png"):
                p = (r["_base_dir"] / r["png"]).resolve()
                if p.is_file():
                    dense_lookup[(st, row_model, res, spl, bpct, src_id, rep)] = p
                    stage_fallback_dense.setdefault((st, row_model, res, src_id), p)
            grouped[(st, row_model, res, spl, bpct, arm)].append(r)

    out: list[CandidateConfig] = []
    for (st, model, res, spl, bpct, arm), grp in sorted(grouped.items()):
        ref_stage = "H1" if model == "Qwen-Image-Edit" else ("H2" if model == "FLUX.1 Kontext Dev" else "H3")
        config_id = f"{st}|r{res}|{spl}|k{bpct:02d}|{arm}"

        def _make_th_loader(items=grp, st_n=st, mod_n=model, r_st=ref_stage) -> Callable[[], list[CandidateRow]]:
            def _load() -> list[CandidateRow]:
                crows: list[CandidateRow] = []
                for r in items:
                    png_rel = r.get("png")
                    if not png_rel:
                        continue
                    out_p = (r["_base_dir"] / png_rel).resolve()
                    res_i = int(r.get("resolution") or 0)
                    spl_s = str(r.get("split") or "")
                    bpct_i = round(100 * float(r.get("ratio") or 0.0))
                    src_id = str(r.get("source_id") or "")
                    rep = int(r.get("repetition") or 0)
                    tag = str(r.get("case_tag") or src_id)
                    fb_split = {"independent": "fixed_indep6", "warm1536_session": "warm1536_ref"}.get(spl_s, spl_s)
                    dp = (
                        dense_lookup.get((st_n, mod_n, res_i, spl_s, bpct_i, src_id, rep))
                        or dense_lookup.get((r_st, mod_n, res_i, spl_s, bpct_i, src_id, rep))
                        or stage_fallback_dense.get((st_n, mod_n, res_i, src_id))
                        or ref_dense_exact.get((r_st, res_i, spl_s, src_id))
                        or ref_dense_exact.get((r_st, res_i, fb_split, src_id))
                        or ref_dense_src.get((r_st, res_i, src_id))
                        or (out_p if r.get("arm") == "dense" else None)
                    )
                    asset_info = asset_inputs.get(tag)
                    instr = str(r.get("instruction") or (asset_info[0] if asset_info else "") or "").strip() or None
                    in_p = asset_info[1] if asset_info else None
                    in_loader = asset_info[2] if asset_info else None
                    cat = "_".join(tag.split("_")[:-1]) if "_" in tag else spl_s
                    crows.append(
                        CandidateRow(
                            case_tag=tag,
                            category=cat,
                            output_path=out_p,
                            dense_path=dp,
                            instruction=instr,
                            input_path=in_p,
                            input_loader=in_loader,
                            candidate_s=(safe_finite_float(r.get("request_wall_ms")) or 0.0) / 1000.0 if r.get("request_wall_ms") else None,
                            source_id=src_id or tag,
                        )
                    )
                return crows

            return _load

        out.append(
            CandidateConfig(
                schema="track_h_v5",
                run_dir=run_dir,
                model=model,
                benchmark="GEdit-Bench",
                method="Dense" if arm == "dense" else "TrackH",
                cfg_mode="cfg_on",
                config_id=config_id,
                source_file=str(run_dir / st),
                reported_cases=len(grp),
                expected_cases=len(grp),
                row_loader=_make_th_loader(),
            )
        )
    return out


def parse_all_configs(discovered_dirs: list[Path]) -> list[CandidateConfig]:
    all_configs: list[CandidateConfig] = []
    seen_dirs: set[Path] = set()
    for run_dir in discovered_dirs:
        if run_dir in seen_dirs:
            continue
        seen_dirs.add(run_dir)
        parsed = _parse_schema_b_flux_sweep(run_dir)
        if not parsed:
            parsed = _parse_schema_c_flux_replay(run_dir)
        if not parsed:
            parsed = _parse_schema_a2_avd_replay(run_dir)
        if not parsed:
            parsed = _parse_schema_a1_supported_sweep(run_dir)
        if not parsed:
            parsed = _parse_schema_a3_rows_sweep(run_dir)
        all_configs.extend(parsed)
    return all_configs


# ---------------------------------------------------------------------------
# Table 1 Matching, Scoring & Bootstrap Aggregation
# ---------------------------------------------------------------------------


def _table1_distance(
    cfg: CandidateConfig,
    target: dict[str, float | None],
    *,
    prefer_cfg: str = "none",
) -> float:
    loss = 0.0
    if target["lpips"] is not None and cfg.mean_lpips is not None:
        loss += 5.0 * abs(cfg.mean_lpips - float(target["lpips"]))
    elif target["lpips"] is not None:
        loss += 1.0
    if target["psnr"] is not None and cfg.mean_psnr is not None and math.isfinite(cfg.mean_psnr):
        loss += 0.02 * abs(cfg.mean_psnr - float(target["psnr"]))
    if target["ssim"] is not None and cfg.mean_ssim is not None:
        loss += 0.5 * abs(cfg.mean_ssim - float(target["ssim"]))
    if target["speedup"] is not None and cfg.speedup is not None:
        loss += 0.05 * abs(cfg.speedup - float(target["speedup"]))
    elif target["latency_s"] is not None and cfg.latency_s is not None:
        loss += 0.005 * abs(cfg.latency_s - float(target["latency_s"]))
    if target["lpips"] is not None and float(target["lpips"]) > 0 and "degenerate_dense_copy" in cfg.notes.lower():
        loss += 5.0
    if prefer_cfg == "cfg_on":
        if cfg.cfg_mode == "cfg_off":
            loss += 2.0
        elif cfg.cfg_mode == "unknown":
            loss += 0.5
    elif prefer_cfg == "cfg_off":
        if cfg.cfg_mode == "cfg_on":
            loss += 2.0
        elif cfg.cfg_mode == "unknown":
            loss += 0.5
    elif cfg.cfg_mode == "cfg_off":
        # Prefer full non-oracle cfg_on runs slightly on ties
        loss += 0.01
    if "oracle" in cfg.notes.lower():
        loss += 0.25
    return loss


def match_table1_candidates(
    configs: list[CandidateConfig],
    *,
    spec_entries: list[dict[str, Any]] | None = None,
    top_k: int = 1,
    prefer_cfg: str = "none",
    cfg_filter: str = "all",
) -> dict[tuple[str, str, str], list[CandidateConfig]]:
    """Rank and match discovered CandidateConfigs to the 48 Table 1 cells."""
    by_cell: dict[tuple[str, str, str], list[CandidateConfig]] = defaultdict(list)
    for cfg in configs:
        if cfg_filter != "all" and cfg.cfg_mode != cfg_filter:
            continue
        if cfg.model in MODELS and cfg.benchmark in BENCHMARKS and cfg.method in METHODS:
            by_cell[(cfg.model, cfg.benchmark, cfg.method)].append(cfg)

    matched: dict[tuple[str, str, str], list[CandidateConfig]] = {}
    spec_map = {
        (e["model"], e["benchmark"], e["method"]): e
        for e in (spec_entries or [])
        if e.get("model") and e.get("benchmark") and e.get("method")
    }

    for cell, target in TABLE1_TARGETS.items():
        cands = list(by_cell.get(cell, []))
        pinned = spec_map.get(cell)
        if pinned:
            run_filter = str(Path(pinned["run_dir"]).resolve()) if pinned.get("run_dir") else None
            cfg_filter_id = pinned.get("config_id")
            filtered = [
                c
                for c in cands
                if (run_filter is None or str(c.run_dir.resolve()) == run_filter)
                and (cfg_filter_id is None or c.config_id == cfg_filter_id)
            ]
            if filtered:
                cands = filtered

        if not cands:
            matched[cell] = []
            continue

        expected_n = BENCHMARK_EXPECTED_CASES[cell[1]]
        # Fast pre-ranking by Table 1 proximity, then verify PNG existence across top candidates and unique (run_dir, cfg_mode)
        cands.sort(key=lambda c: (abs((c.reported_cases or 0) - expected_n), _table1_distance(c, target, prefer_cfg=prefer_cfg)))
        to_check: list[CandidateConfig] = []
        seen_check: set[int] = set()
        for c in cands[: max(12, top_k * 3)]:
            seen_check.add(id(c))
            to_check.append(c)
        seen_dir_cfg: set[tuple[Path, str]] = set()
        for c in cands:
            dc_key = (c.run_dir, c.cfg_mode)
            if dc_key not in seen_dir_cfg:
                seen_dir_cfg.add(dc_key)
                if id(c) not in seen_check:
                    seen_check.add(id(c))
                    to_check.append(c)
            if len(to_check) >= 24:
                break
        for c in to_check:
            loaded = c.load_rows()
            if (
                c.method != "Dense"
                and c.mean_lpips is None
                and (c.existing_candidate_pngs or 0) > 0
                and (c.existing_dense_pngs or 0) > 0
                and "degenerate_dense_copy" not in c.notes
            ):
                paired_probe = [
                    r for r in loaded
                    if r.output_path.is_file() and r.dense_path is not None and r.dense_path.is_file()
                ][:3]
                if paired_probe and all(
                    r.output_path.resolve() == r.dense_path.resolve()
                    or sha256_file(r.output_path) == sha256_file(r.dense_path)
                    for r in paired_probe
                    if r.dense_path is not None
                ):
                    c.notes = f"{c.notes};degenerate_dense_copy" if c.notes else "degenerate_dense_copy"

        cands.sort(
            key=lambda c: (
                0 if (c.existing_candidate_pngs or 0) > 0 and (c.existing_dense_pngs or 0) > 0 else 1,
                0 if (c.existing_candidate_pngs or 0) >= expected_n else 1,
                -(c.existing_candidate_pngs or 0),
                _table1_distance(c, target, prefer_cfg=prefer_cfg),
            )
        )
        matched[cell] = cands[:top_k]

    # Always ensure that if a non-Dense method in a (model, benchmark) has a matched config whose
    # dense images live inside the same run_dir, we also surface a Dense candidate with existing PNGs.
    for model in MODELS:
        for bench in BENCHMARKS:
            cell = (model, bench, "Dense")
            dense_cands = matched.get(cell, [])
            has_live_dense = any((c.existing_candidate_pngs or 0) > 0 for c in dense_cands)
            if not has_live_dense:
                for m in METHODS[1:]:
                    for mc in matched.get((model, bench, m), []):
                        if (mc.existing_dense_pngs or 0) > 0:
                            rows = mc.load_rows()
                            d_synth = CandidateConfig(
                                schema=mc.schema,
                                run_dir=mc.run_dir,
                                model=model,
                                benchmark=bench,
                                method="Dense",
                                cfg_mode=mc.cfg_mode,
                                config_id=f"paired_dense_from_{mc.config_id}",
                                source_file=mc.source_file,
                                reported_cases=len(rows),
                                expected_cases=BENCHMARK_EXPECTED_CASES[bench],
                                manifests=mc.manifests,
                                row_loader=lambda rs=rows: [
                                    CandidateRow(
                                        case_tag=r.case_tag,
                                        category=r.category,
                                        output_path=r.dense_path or r.output_path,
                                        dense_path=r.dense_path or r.output_path,
                                        source_key=r.source_key,
                                        instruction=r.instruction,
                                        input_path=r.input_path,
                                    )
                                    for r in rs
                                    if r.dense_path is not None
                                ],
                            )
                            d_synth.load_rows()
                            matched[cell] = [d_synth]
                            has_live_dense = True
                            break
                    if has_live_dense:
                        break
    return matched


@dataclass
class ScoredGroup:
    label: str
    model: str
    benchmark: str
    method: str
    cfg_mode: str
    config_id: str
    schema: str
    run_dir: str
    n_pairs: int
    n_with_input: int
    missing_output: int
    missing_dense: int
    missing_input: int
    missing_text: int
    truncated_texts: int
    lpips: float | None
    psnr: float | None
    ssim: float | None
    latency_s: float | None
    speedup: float | None
    clip_i: dict[str, Any] | None
    clip_d: dict[str, Any] | None
    clip_t: dict[str, Any] | None
    delta_clip_t_vs_dense: dict[str, Any] | None
    delta_clip_i_vs_dense: dict[str, Any] | None
    exact_images: int | None = None
    per_case_rows: list[dict[str, Any]] = field(default_factory=list)


def score_candidate_configs(
    configs: list[CandidateConfig],
    *,
    scorer: FrozenCLIPScorer,
    cache: EmbeddingCache,
    meta_index: BenchmarkMetadataIndex,
    limit_cases: int | None = None,
    lpips_scorer: OfflineLPIPSScorer | None = None,
    compute_ssim_exact: bool = False,
) -> list[ScoredGroup]:
    """Score a list of CandidateConfigs with the frozen CLIP encoder + paired bootstrap CI."""
    # First register any manifests referenced by configs
    for cfg in configs:
        bench = cfg.benchmark or "GEdit-Bench"
        for man in cfg.manifests:
            meta_index.register_manifest(bench, man, cfg.run_dir)

    # Gather unique image files, Arrow images, texts, and build per-config resolved pairs
    image_paths: dict[str, Path] = {}
    in_mem_loaders: dict[str, Callable[[], Any]] = {}
    texts: list[str] = []
    resolved_configs: list[tuple[CandidateConfig, list[dict[str, Any]]]] = []

    for cfg in configs:
        bench = cfg.benchmark or "GEdit-Bench"
        raw_rows = cfg.load_rows()
        if limit_cases is not None and limit_cases > 0:
            raw_rows = raw_rows[:limit_cases]
        cfg_items: list[dict[str, Any]] = []
        for r in raw_rows:
            out_ok = r.output_path.is_file()
            dense_ok = r.dense_path is not None and r.dense_path.is_file()
            if not out_ok or (cfg.method != "Dense" and not dense_ok):
                cfg_items.append({"skip": True, "missing_out": not out_ok, "missing_dense": not dense_ok})
                continue
            dp = r.output_path if (r.dense_path is None or cfg.method == "Dense") else r.dense_path
            meta = meta_index.resolve(bench, r.case_tag, r.source_key, r.instruction)
            in_p = r.input_path if (r.input_path and r.input_path.is_file()) else meta["image_path"]
            in_key: str | None = None
            if in_p is not None and in_p.is_file():
                in_key = sha256_file(in_p)
                image_paths[in_key] = in_p
            elif r.input_loader is not None:
                with r.input_loader() as im:
                    buf = BytesIO()
                    im.convert("RGB").save(buf, format="PNG")
                    in_key = sha256_bytes(buf.getvalue())
                in_mem_loaders[in_key] = r.input_loader
            elif meta["arrow_digest"] and meta["arrow_loader"]:
                in_key = meta["arrow_digest"]
                in_mem_loaders[in_key] = meta["arrow_loader"]

            out_key = sha256_file(r.output_path)
            image_paths[out_key] = r.output_path
            assert dp is not None
            dense_key = sha256_file(dp)
            image_paths[dense_key] = dp

            text_val = r.target_caption or meta["text"]
            if text_val:
                texts.append(text_val)

            cfg_items.append(
                {
                    "skip": False,
                    "case_tag": r.case_tag,
                    "category": r.category,
                    "source_id": r.source_id or meta["source_id"] or r.case_tag,
                    "out_key": out_key,
                    "dense_key": dense_key,
                    "dense_path": dp,
                    "in_key": in_key,
                    "text": text_val,
                    "text_role": "target_caption_image_alignment" if r.target_caption else meta["text_role"],
                    "row": r,
                }
            )
        resolved_configs.append((cfg, cfg_items))

    # Batch-encode all uncached images and texts
    scorer.ensure_cached(cache, image_paths=image_paths, in_memory_images=in_mem_loaders, texts=texts)
    cache.save()

    # Pass 1: score each config and retain per-source dense CLIP scores for paired delta CI
    dense_ref_scores: dict[tuple[str, str, str, str], dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    lpips_cache: dict[tuple[str, str], float] = {}
    ssim_exact_cache: dict[tuple[str, str], tuple[float, bool]] = {}
    want_ssim = bool(compute_ssim_exact or lpips_scorer is not None)
    results: list[ScoredGroup] = []

    for cfg, items in resolved_configs:
        missing_out = sum(1 for x in items if x.get("missing_out"))
        missing_dense = sum(1 for x in items if x.get("missing_dense"))
        valid = [x for x in items if not x.get("skip")]
        missing_in = sum(1 for x in valid if x["in_key"] is None)
        missing_txt = sum(1 for x in valid if not x["text"])
        trunc_txt = 0

        by_source_i: dict[str, list[float]] = defaultdict(list)
        by_source_d: dict[str, list[float]] = defaultdict(list)
        by_source_t: dict[str, list[float]] = defaultdict(list)
        case_rows: list[dict[str, Any]] = []

        for x in valid:
            out_vec = cache.images[x["out_key"]]
            dense_vec = cache.images[x["dense_key"]]
            in_vec = cache.images[x["in_key"]] if x["in_key"] else None
            if x["text"]:
                txt_vec, tok_cnt = cache.texts[x["text"]]
                if tok_cnt > 77:
                    trunc_txt += 1
            else:
                txt_vec, tok_cnt = None, 0

            scores = metric_scores(out_vec, in_vec, dense_vec, txt_vec)
            # Also track the paired dense output's CLIP-I and CLIP-T for paired delta
            dense_self = metric_scores(dense_vec, in_vec, dense_vec, txt_vec)

            sid = str(x["source_id"])
            if scores["preservation"] is not None:
                by_source_i[sid].append(scores["preservation"])
                if dense_self["preservation"] is not None:
                    dense_ref_scores[(cfg.run_dir.name, cfg.model or "", cfg.benchmark or "", x["case_tag"])]["i"] = dense_self["preservation"]
            if scores["dense_fidelity"] is not None:
                by_source_d[sid].append(scores["dense_fidelity"])
            if scores["text_alignment"] is not None:
                by_source_t[sid].append(scores["text_alignment"])
                if dense_self["text_alignment"] is not None:
                    dense_ref_scores[(cfg.run_dir.name, cfg.model or "", cfg.benchmark or "", x["case_tag"])]["t"] = dense_self["text_alignment"]

            # Store paired dense reference directly on case item too
            x["dense_clip_i"] = dense_self["preservation"]
            x["dense_clip_t"] = dense_self["text_alignment"]
            r_obj: CandidateRow = x["row"]
            lpips_val = r_obj.lpips
            if lpips_scorer is not None and lpips_val is None:
                if cfg.method == "Dense":
                    lpips_val = 0.0
                else:
                    lp_key = (x["out_key"], x["dense_key"])
                    lpips_val = lpips_cache.get(lp_key)
                    if lpips_val is None:
                        lpips_val = lpips_scorer.score_pair_paths(
                            r_obj.output_path,
                            x["dense_path"],
                            same_sha=(x["out_key"] == x["dense_key"]),
                        )
                        lpips_cache[lp_key] = lpips_val
            ssim_val = r_obj.ssim
            exact_val: bool | None = None
            if want_ssim:
                same_sha = x["out_key"] == x["dense_key"]
                if cfg.method == "Dense" or same_sha:
                    exact_val = True
                    if ssim_val is None:
                        ssim_val = 1.0
                else:
                    se_key = (x["out_key"], x["dense_key"])
                    cached_se = ssim_exact_cache.get(se_key)
                    if cached_se is None:
                        cached_se = _compute_pair_ssim_and_exact(r_obj.output_path, x["dense_path"], same_sha=False)
                        ssim_exact_cache[se_key] = cached_se
                    if ssim_val is None:
                        ssim_val = cached_se[0]
                    exact_val = cached_se[1]
            case_rows.append(
                {
                    "model": cfg.model,
                    "benchmark": cfg.benchmark,
                    "method": cfg.method,
                    "config_id": cfg.config_id,
                    "case_tag": x["case_tag"],
                    "category": x["category"],
                    "source_id": sid,
                    "clip_i": scores["preservation"],
                    "clip_d": scores["dense_fidelity"],
                    "clip_t": scores["text_alignment"],
                    "dense_clip_i": dense_self["preservation"],
                    "dense_clip_t": dense_self["text_alignment"],
                    "lpips": lpips_val,
                    "psnr": r_obj.psnr,
                    "ssim": ssim_val,
                    "exact": exact_val,
                    "_output_path": str(r_obj.output_path),
                    "text": x["text"],
                    "text_tokens": tok_cnt,
                    "text_truncated": tok_cnt > 77,
                }
            )

        # Average repeats within independent source before paired bootstrap
        clip_i_boot = bootstrap_mean([mean(vs) for _, vs in sorted(by_source_i.items())]) if by_source_i else None
        clip_d_boot = bootstrap_mean([mean(vs) for _, vs in sorted(by_source_d.items())]) if by_source_d else None
        clip_t_boot = bootstrap_mean([mean(vs) for _, vs in sorted(by_source_t.items())]) if by_source_t else None

        delta_t_by_src: dict[str, list[float]] = defaultdict(list)
        delta_i_by_src: dict[str, list[float]] = defaultdict(list)
        for cr in case_rows:
            sid = str(cr["source_id"])
            if cr["clip_t"] is not None and cr["dense_clip_t"] is not None:
                delta_t_by_src[sid].append(cr["clip_t"] - cr["dense_clip_t"])
            if cr["clip_i"] is not None and cr["dense_clip_i"] is not None:
                delta_i_by_src[sid].append(cr["clip_i"] - cr["dense_clip_i"])

        delta_t_boot = (
            bootstrap_mean([mean(vs) for _, vs in sorted(delta_t_by_src.items())])
            if (cfg.method != "Dense" and delta_t_by_src)
            else None
        )
        delta_i_boot = (
            bootstrap_mean([mean(vs) for _, vs in sorted(delta_i_by_src.items())])
            if (cfg.method != "Dense" and delta_i_by_src)
            else None
        )

        # Recompute aggregate image fidelity / latency directly from rows if summary lacked it
        lp_list = [cr["lpips"] for cr in case_rows if cr["lpips"] is not None]
        ps_list = [cr["psnr"] for cr in case_rows if cr["psnr"] is not None and math.isfinite(cr["psnr"])]
        ss_list = [cr["ssim"] for cr in case_rows if cr["ssim"] is not None]
        ex_list = [cr["exact"] for cr in case_rows if cr.get("exact") is not None]
        results.append(
            ScoredGroup(
                label=f"{cfg.model}/{cfg.benchmark}/{cfg.method}/{cfg.config_id}",
                model=cfg.model or "-",
                benchmark=cfg.benchmark or "-",
                method=cfg.method or "-",
                cfg_mode=cfg.cfg_mode,
                config_id=cfg.config_id,
                schema=cfg.schema,
                run_dir=str(cfg.run_dir),
                n_pairs=len(valid),
                n_with_input=len(valid) - missing_in,
                missing_output=missing_out,
                missing_dense=missing_dense,
                missing_input=missing_in,
                missing_text=missing_txt,
                truncated_texts=trunc_txt,
                lpips=cfg.mean_lpips if cfg.mean_lpips is not None else (mean(lp_list) if lp_list else None),
                psnr=cfg.mean_psnr if cfg.mean_psnr is not None else (mean(ps_list) if ps_list else None),
                ssim=cfg.mean_ssim if cfg.mean_ssim is not None else (mean(ss_list) if ss_list else None),
                latency_s=cfg.latency_s,
                speedup=cfg.speedup,
                clip_i=clip_i_boot,
                clip_d=clip_d_boot,
                clip_t=clip_t_boot,
                delta_clip_t_vs_dense=delta_t_boot,
                delta_clip_i_vs_dense=delta_i_boot,
                exact_images=sum(1 for e in ex_list if e) if ex_list else None,
                per_case_rows=case_rows,
            )
        )
    return results


def compute_track_h_task_stratification(scored_groups: list[ScoredGroup]) -> list[dict[str, Any]]:
    """Aggregate Track H online_heldout quality/CLIP by Local (8 cats) vs Global (3 cats) and per category."""
    th_held = [
        g for g in scored_groups
        if g.schema == "track_h_v5"
        and len(g.config_id.split("|")) >= 5
        and g.config_id.split("|")[2] == "online_heldout"
        and g.config_id.split("|")[4] != "dense"
    ]
    out: list[dict[str, Any]] = []
    for g in th_held:
        parts = g.config_id.split("|")
        stage_s, res_s, _, k_s, arm_s = parts[:5]
        by_regime: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for cr in g.per_case_rows:
            cat = str(cr.get("category") or "unknown")
            regime = "Global (3 cats)" if cat in GLOBAL_TASK_TYPES else "Local (8 cats)"
            by_regime[regime].append(cr)
            by_cat[cat].append(cr)

        def _agg(bucket: str, kind: str, items: list[dict[str, Any]]) -> dict[str, Any]:
            lp = [x["lpips"] for x in items if x.get("lpips") is not None]
            ss = [x["ssim"] for x in items if x.get("ssim") is not None]
            cd = [x["clip_d"] for x in items if x.get("clip_d") is not None]
            ct = [x["clip_t"] for x in items if x.get("clip_t") is not None]
            dt = [x["clip_t"] - x["dense_clip_t"] for x in items if x.get("clip_t") is not None and x.get("dense_clip_t") is not None]
            return {
                "model": g.model,
                "stage": stage_s,
                "res": res_s,
                "k": k_s,
                "arm": arm_s,
                "scope": kind,
                "bucket": bucket,
                "n": len(items),
                "lpips": mean(lp) if lp else None,
                "ssim": mean(ss) if ss else None,
                "clip_d": mean(cd) if cd else None,
                "clip_t": mean(ct) if ct else None,
                "delta_clip_t": mean(dt) if dt else None,
            }

        for regime in ("Local (8 cats)", "Global (3 cats)"):
            if by_regime.get(regime):
                out.append(_agg(regime, "regime", by_regime[regime]))
        for cat in sorted(by_cat):
            out.append(_agg(cat, "category", by_cat[cat]))
    return out


def compute_qwen_masked_vs_serial_parity(
    all_configs: list[CandidateConfig],
    *,
    scored_groups: list[ScoredGroup],
    lpips_scorer: OfflineLPIPSScorer | None,
) -> list[dict[str, Any]]:
    """Pairwise LPIPS/SSIM/exact/trace-divergence comparison of Qwen online_kb_masked vs online_serial."""
    scored_by_id = {(g.run_dir, g.config_id): g for g in scored_groups}
    masked_by_rk: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    serial_by_rk: dict[tuple[str, str, str], str] = {}

    for cfg in all_configs:
        if cfg.schema != "track_h_v5" or cfg.model != "Qwen-Image-Edit":
            continue
        parts = cfg.config_id.split("|")
        if len(parts) < 5 or parts[2] != "online_heldout":
            continue
        res_s, k_s, arm_s = parts[1], parts[3], parts[4]
        if arm_s not in ("online_kb_masked", "online_serial"):
            continue
        sg = scored_by_id.get((str(cfg.run_dir), cfg.config_id))
        if sg is not None and sg.per_case_rows:
            entries = [
                {"source_id": str(cr["source_id"]), "output_path": Path(cr["_output_path"])}
                for cr in sg.per_case_rows
                if cr.get("_output_path")
            ]
        else:
            entries = [
                {"source_id": str(r.source_id or r.case_tag), "output_path": r.output_path}
                for r in cfg.load_rows()
                if r.output_path.is_file()
            ]
        for ent in entries:
            if arm_s == "online_kb_masked":
                masked_by_rk[(res_s, k_s)].append(ent)
            else:
                serial_by_rk.setdefault((res_s, k_s, ent["source_id"]), str(ent["output_path"]))

    rows_out: list[dict[str, Any]] = []
    for (res_s, k_s), m_entries in sorted(masked_by_rk.items()):
        seen_src: set[str] = set()
        lpips_vals: list[float] = []
        ssim_vals: list[float] = []
        exact_n = 0
        paired_n = 0
        trace_checked = 0
        trace_diverged = 0
        div_steps: list[int] = []
        for ent in m_entries:
            sid = ent["source_id"]
            if sid in seen_src:
                continue
            s_path_str = serial_by_rk.get((res_s, k_s, sid))
            if not s_path_str:
                continue
            m_path = ent["output_path"]
            s_path = Path(s_path_str)
            if not m_path.is_file() or not s_path.is_file():
                continue
            seen_src.add(sid)
            paired_n += 1
            same_sha = sha256_file(m_path) == sha256_file(s_path)
            ssim_v, exact_v = _compute_pair_ssim_and_exact(m_path, s_path, same_sha=same_sha)
            ssim_vals.append(ssim_v)
            if exact_v:
                exact_n += 1
            if lpips_scorer is not None:
                lpips_vals.append(lpips_scorer.score_pair_paths(m_path, s_path, same_sha=same_sha))
            m_tr = m_path.with_name("trace.json")
            s_tr = s_path.with_name("trace.json")
            if m_tr.is_file() and s_tr.is_file():
                mt = json.loads(m_tr.read_text(encoding="utf-8")).get("steps") or []
                st = json.loads(s_tr.read_text(encoding="utf-8")).get("steps") or []
                if len(mt) == len(st) and mt:
                    trace_checked += 1
                    div = next(
                        (
                            idx for idx, (l, r) in enumerate(zip(mt, st))
                            if l.get("action") != r.get("action") or (l.get("indices") or []) != (r.get("indices") or [])
                        ),
                        None,
                    )
                    if div is not None:
                        trace_diverged += 1
                        div_steps.append(div)
        if paired_n > 0:
            rows_out.append(
                {
                    "model": "Qwen-Image-Edit",
                    "res": res_s,
                    "k": k_s,
                    "arm": "online_kb_masked_vs_serial",
                    "n": paired_n,
                    "exact_n": exact_n,
                    "lpips_vs_serial": mean(lpips_vals) if lpips_vals else None,
                    "ssim_vs_serial": mean(ssim_vals) if ssim_vals else None,
                    "trace_checked": trace_checked,
                    "trace_diverged": trace_diverged,
                    "first_div_step_median": median(div_steps) if div_steps else None,
                }
            )
    return rows_out


# ---------------------------------------------------------------------------
# Compact Markdown & JSON Reporting
# ---------------------------------------------------------------------------


def render_markdown_report(
    *,
    discover_only: bool,
    data_root: Path,
    clip_spec: dict[str, Any] | None,
    searched_clip_paths: list[str],
    scorer_identity: dict[str, Any] | None,
    parity_info: dict[str, Any] | None,
    cache_stats: dict[str, int] | None,
    meta_index: BenchmarkMetadataIndex,
    discovered_dirs: list[Path],
    all_configs: list[CandidateConfig],
    matched_table1: dict[tuple[str, str, str], list[CandidateConfig]],
    scored_groups: list[ScoredGroup],
    elapsed_s: float,
    show_table1_coverage: bool = True,
    lpips_status: str | None = None,
    discover_qwen_ablations: bool = False,
    task_stratification: list[dict[str, Any]] | None = None,
    qwen_serial_parity: list[dict[str, Any]] | None = None,
) -> str:
    lines: list[str] = []
    mode_tag = "Discovery Audit" if discover_only else "Frozen CLIP Scoring Report"
    lines.append(f"# SparseEdit Table 1 CLIP ({mode_tag})\n")

    # 1. Encoder & Environment Provenance
    lines.append("## 1. Frozen CLIP Scorer & Dataset Provenance\n")
    ds_stat = meta_index.dataset_status()
    prov_rows: list[list[str]] = [
        ["data_root", str(data_root)],
        ["GEdit-Bench", f"{ds_stat['GEdit-Bench']['path'] or 'MISSING'} (exists={ds_stat['GEdit-Bench']['exists']})"],
        ["KontextBench", f"{ds_stat['KontextBench']['path'] or 'MISSING'} (exists={ds_stat['KontextBench']['exists']})"],
    ]
    if clip_spec is None:
        prov_rows.append(["CLIP ViT-B/32", f"NOT FOUND on disk (searched {len(searched_clip_paths)} locations)"])
    else:
        status = "EXACT_FROZEN_MATCH" if clip_spec["exact_frozen_match"] else (
            "READY_HASH_DIFF" if clip_spec["ready"] else f"INCOMPLETE ({', '.join(clip_spec['missing'])})"
        )
        prov_rows.append(["CLIP path", clip_spec["local_dir"]])
        prov_rows.append(["CLIP SHA-256", f"{status} ({clip_spec['matched_pinned_files']}/{clip_spec['total_pinned_files']} pinned files, weights={clip_spec['weight_format']})"])
    if scorer_identity:
        prov_rows.append(["runtime", f"device={scorer_identity['device']} dtype={scorer_identity['dtype']} attn={scorer_identity['attn_implementation']} tf32={scorer_identity['allow_tf32']}"])
        prov_rows.append(["processors", f"img={scorer_identity['processor_classes']['image']} txt={scorer_identity['processor_classes']['text']} torch={scorer_identity['versions'].get('torch')} transformers={scorer_identity['versions'].get('transformers')}"])
    if lpips_status:
        prov_rows.append(["LPIPS (AlexNet)", lpips_status])
    if parity_info:
        prov_rows.append([
            "CUDA vs CPU parity",
            f"n={parity_info['sample_images']} max_abs_img_diff={parity_info['max_abs_image_embed_diff']:.2e} max_abs_txt_diff={parity_info['max_abs_text_embed_diff']:.2e}",
        ])
    if cache_stats:
        prov_rows.append(["embedding_cache", f"img_hits={cache_stats['image_hits']} img_enc={cache_stats['image_misses']} txt_hits={cache_stats['text_hits']} txt_enc={cache_stats['text_misses']}"])
    prov_rows.append(["wall_seconds", f"{elapsed_s:.1f}"])
    lines.append(_md_table(["field", "value"], prov_rows))

    # 2. 48-Cell Disk Coverage Matrix
    if show_table1_coverage:
        lines.append("\n## 2. Historical Paper Table 1 Disk Coverage (48 Cells)\n")
        scored_lookup = {(g.model, g.benchmark, g.method, g.config_id, g.cfg_mode, g.run_dir): g for g in scored_groups}
        cov_rows: list[list[str]] = []
        counts_by_status: dict[str, int] = defaultdict(int)

        for model in MODELS:
            for bench in BENCHMARKS:
                exp_n = BENCHMARK_EXPECTED_CASES[bench]
                for method in METHODS:
                    cell = (model, bench, method)
                    target = TABLE1_TARGETS[cell]
                    cands = matched_table1.get(cell, [])
                    if not cands:
                        counts_by_status["MISSING"] += 1
                        cov_rows.append([
                            model, bench, method, "MISSING", f"0/{exp_n}", "-", "-",
                            _fmt_float(target["lpips"], 3), "-", "-",
                        ])
                        continue
                    for cand_idx, cand in enumerate(cands):
                        sg = scored_lookup.get((model, bench, method, cand.config_id, cand.cfg_mode, str(cand.run_dir)))
                        n_png = cand.existing_candidate_pngs or 0
                        n_dense = cand.existing_dense_pngs or 0
                        if sg is not None and sg.n_pairs > 0:
                            st = "SCORED"
                        elif n_png >= exp_n and (method == "Dense" or n_dense >= exp_n):
                            st = "FOUND_PNGS"
                        elif n_png > 0:
                            st = "PARTIAL_PNGS"
                        elif (cand.reported_cases or 0) > 0:
                            st = "CSV_ONLY_NO_PNGS"
                        else:
                            st = "MISSING"
                        if cand_idx == 0:
                            counts_by_status[st] += 1
                        try:
                            rel_dir = str(cand.run_dir.relative_to(data_root))
                        except ValueError:
                            rel_dir = str(cand.run_dir)
                        cfg_label = cand.config_id if len(cands) == 1 else f"#{cand_idx + 1}: {cand.config_id}"
                        cov_rows.append([
                            model,
                            bench,
                            method,
                            st,
                            f"{n_png}/{exp_n}",
                            cand.cfg_mode,
                            cfg_label,
                            _fmt_float(target["lpips"], 3),
                            _fmt_float(sg.lpips if (sg is not None and cand.mean_lpips is None) else cand.mean_lpips, 3),
                            rel_dir,
                        ])

        lines.append(
            "Summary: "
            + ", ".join(f"{k}={v}" for k, v in sorted(counts_by_status.items()))
            + f" (discovered_run_dirs={len(discovered_dirs)})\n\n"
        )
        lines.append(_md_table(
            ["Model", "Benchmark", "Method", "Status", "PNGs", "CFG", "Matched Config", "T1_LPIPS", "Run_LPIPS", "Run Dir"],
            cov_rows,
        ))

    # 3. Table 1 CLIP Results (if scored)
    table1_scored = [g for g in scored_groups if g.schema != "track_h_v5"]
    if table1_scored:
        lines.append("\n## 3. Paper Table 1 Frozen CLIP Semantic Quality\n")
        for model in MODELS:
            for bench in BENCHMARKS:
                sub = [g for g in table1_scored if g.model == model and g.benchmark == bench]
                if not sub:
                    continue
                method_rank = {m: i for i, m in enumerate(METHODS)}
                sub.sort(key=lambda g: (method_rank.get(g.method, 99), g.config_id))
                lines.append(f"\n### {model} · {bench}\n")
                t_rows: list[list[str]] = []
                for g in sub:
                    trunc_pct = f"{(100.0 * g.truncated_texts / g.n_pairs):.1f}%" if g.n_pairs > 0 else "-"
                    t_rows.append([
                        g.method,
                        g.config_id,
                        g.cfg_mode,
                        f"{g.n_pairs}" + (f" (in:{g.n_with_input})" if g.missing_input > 0 else ""),
                        _fmt_float(g.lpips, 3),
                        _fmt_float(g.psnr, 2),
                        _fmt_float(g.ssim, 3),
                        _fmt_float(g.clip_d["mean"] if g.clip_d else None, 4),
                        _fmt_float(g.clip_i["mean"] if g.clip_i else None, 4),
                        _fmt_float(g.clip_t["mean"] if g.clip_t else None, 4),
                        _fmt_signed_ci(g.delta_clip_t_vs_dense, 4),
                        trunc_pct,
                    ])
                lines.append(_md_table(
                    ["Method", "Config", "CFG", "N", "LPIPS", "PSNR", "SSIM", "CLIP-D↑", "CLIP-I↑", "CLIP-T↑", "ΔCLIP-T vs Dense [95% CI]", "Trunc%"],
                    t_rows,
                ))

    # 4. Track H v5 / H8 (/ H9) CLIP Summary (if --track-h-run provided)
    th_scored = [g for g in scored_groups if g.schema == "track_h_v5"]
    if th_scored:
        has_h10 = any(g.config_id.startswith("H10|") for g in th_scored)
        has_h9 = any(g.config_id.startswith("H9|") for g in th_scored)
        sec4_title = (
            "## 4. Track H v5 / H8 / H9 / H10 Frozen CLIP Summary"
            if has_h10
            else (
                "## 4. Track H v5 / H8 / H9 Frozen CLIP Summary"
                if has_h9
                else "## 4. Track H v5 / H8 Frozen CLIP Summary"
            )
        )
        if any(g.config_id.startswith("H12|") for g in th_scored):
            sec4_title = "## 4. Track H through H12 Frozen CLIP Summary"
        elif any(g.config_id.startswith("H11|") for g in th_scored):
            sec4_title = "## 4. Track H through H11 Frozen CLIP Summary"
        lines.append(f"\n{sec4_title}\n")
        th_rows: list[list[str]] = []

        def _th_sort_key(x: ScoredGroup):
            p = (x.config_id.split("|") + ["-"] * 5)[:5]
            res_key = (0, int(p[1].lstrip("r"))) if p[1].lstrip("r").isdigit() else (1, p[1])
            return (x.model, p[0], res_key, p[2], p[3], p[4])

        for g in sorted(th_scored, key=_th_sort_key):
            parts = g.config_id.split("|")
            stage_s, res_s, split_s, k_s, arm_s = (parts + ["-"] * 5)[:5]
            trunc_pct = f"{(100.0 * g.truncated_texts / g.n_pairs):.1f}%" if g.n_pairs > 0 else "-"
            exact_str = f"{g.exact_images}/{g.n_pairs}" if g.exact_images is not None else "-"
            th_rows.append([
                g.model,
                stage_s,
                res_s,
                split_s,
                k_s,
                arm_s,
                f"{g.n_pairs}",
                _fmt_float(g.lpips, 3),
                _fmt_float(g.ssim, 3),
                exact_str,
                _fmt_float(g.clip_d["mean"] if g.clip_d else None, 4),
                _fmt_float(g.clip_i["mean"] if g.clip_i else None, 4),
                _fmt_float(g.clip_t["mean"] if g.clip_t else None, 4),
                _fmt_signed_ci(g.delta_clip_t_vs_dense, 4),
                trunc_pct,
            ])
        lines.append(_md_table(
            ["Model", "Stage", "Res", "Split", "k", "Arm", "N", "LPIPS↓", "SSIM↑", "Exact", "CLIP-D↑", "CLIP-I↑", "CLIP-T↑", "ΔCLIP-T [95% CI]", "Trunc%"],
            th_rows,
        ))

    if task_stratification:
        lines.append("\n## 4c. Track H Local vs Global & Per-Task Stratified Quality\n")
        reg_rows = [
            [
                r["model"], r["stage"], r["res"], r["k"], r["arm"], r["bucket"], str(r["n"]),
                _fmt_float(r["lpips"], 3), _fmt_float(r["ssim"], 3),
                _fmt_float(r["clip_d"], 4), _fmt_float(r["clip_t"], 4),
                f"{r['delta_clip_t']:+.4f}" if r["delta_clip_t"] is not None else "-",
            ]
            for r in task_stratification if r["scope"] == "regime"
        ]
        if reg_rows:
            lines.append("\n### Local (8 cats) vs Global (3 cats)\n")
            lines.append(_md_table(
                ["Model", "Stage", "Res", "k", "Arm", "Regime", "N", "LPIPS↓", "SSIM↑", "CLIP-D↑", "CLIP-T↑", "ΔCLIP-T"],
                reg_rows,
            ))
        cat_rows = [
            [
                r["model"], r["stage"], r["res"], r["k"], r["arm"], r["bucket"], str(r["n"]),
                _fmt_float(r["lpips"], 3), _fmt_float(r["ssim"], 3),
                _fmt_float(r["clip_d"], 4), _fmt_float(r["clip_t"], 4),
                f"{r['delta_clip_t']:+.4f}" if r["delta_clip_t"] is not None else "-",
            ]
            for r in task_stratification if r["scope"] == "category"
        ]
        if cat_rows:
            lines.append("\n### Per-Category Breakdown\n")
            lines.append(_md_table(
                ["Model", "Stage", "Res", "k", "Arm", "Category", "N", "LPIPS↓", "SSIM↑", "CLIP-D↑", "CLIP-T↑", "ΔCLIP-T"],
                cat_rows,
            ))

    if qwen_serial_parity:
        lines.append("\n## 4d. Qwen SM90 Masked vs Serial Trajectory & Quality Parity\n")
        qs_rows = [
            [
                r["res"], r["k"], r["arm"], str(r["n"]),
                f"{r['exact_n']}/{r['n']}",
                _fmt_float(r["lpips_vs_serial"], 4),
                _fmt_float(r["ssim_vs_serial"], 4),
                f"{r['trace_diverged']}/{r['trace_checked']}" if r["trace_checked"] else "-",
                _fmt_float(r["first_div_step_median"], 1),
            ]
            for r in qwen_serial_parity
        ]
        lines.append(_md_table(
            ["Res", "k", "Comparison", "N", "ExactPNG", "LPIPS_vs_Serial↓", "SSIM_vs_Serial↑", "TraceDiverged", "MedFirstDivStep"],
            qs_rows,
        ))

    if (show_table1_coverage or discover_qwen_ablations) and (discovered_dirs or any(c.schema != "track_h_v5" for c in all_configs)):
        qwen_ablation_rows: list[list[str]] = []
        ablation_pat = re.compile(
            r"(ablat|locality|pointwise|routing|aggressive|conservative|no_avd|no_reuse|fixed_)",
            re.IGNORECASE,
        )
        by_dir: dict[Path, list[CandidateConfig]] = defaultdict(list)
        for c in all_configs:
            if c.schema != "track_h_v5":
                by_dir[c.run_dir].append(c)
        for rd in sorted(set(discovered_dirs) | set(by_dir)):
            cfgs_here = by_dir.get(rd, [])
            is_qwen_dir = ("qwen" in rd.name.lower()) or any(c.model == "Qwen-Image-Edit" for c in cfgs_here)
            if is_qwen_dir and (
                ablation_pat.search(rd.name)
                or any(ablation_pat.search(c.config_id) for c in cfgs_here)
            ):
                png_cnt = sum((c.existing_candidate_pngs or 0) for c in cfgs_here) if cfgs_here else 0
                cfg_ids = ", ".join(c.config_id for c in cfgs_here[:4])
                if len(cfgs_here) > 4:
                    cfg_ids += f", ... (+{len(cfgs_here) - 4})"
                qwen_ablation_rows.append([str(rd), str(len(cfgs_here)), str(png_cnt), cfg_ids or "(unparsed dir)"])
        if qwen_ablation_rows:
            lines.append("\n## 4b. Candidate Qwen Ablation Directories (Table 2 Recovery)\n")
            lines.append(_md_table(["Run Dir", "#Configs", "#PNGs", "Sample Configs"], qwen_ablation_rows))
        if show_table1_coverage:
            lines.append("\n## 5. Discovered Historical Run Directories\n")
            all_run_dirs = sorted(set(discovered_dirs) | set(by_dir))
            inv_rows: list[list[str]] = []
            for rd in all_run_dirs[:80]:
                try:
                    rel_rd = str(rd.relative_to(data_root))
                except ValueError:
                    rel_rd = str(rd)
                cfgs = by_dir.get(rd, [])
                if not cfgs:
                    inv_rows.append([rel_rd, "-", "-", "-", "-", "(no parsed configs)"])
                    continue
                schemas = ",".join(sorted({c.schema for c in cfgs}))
                models = ",".join(sorted({c.model or "-" for c in cfgs}))
                benches = ",".join(sorted({c.benchmark or "-" for c in cfgs}))
                cfgs_mode = ",".join(sorted({c.cfg_mode for c in cfgs}))
                m_counts: dict[str, int] = defaultdict(int)
                for c in cfgs:
                    m_counts[c.method or "?"] += 1
                m_summary = ", ".join(f"{m}({cnt})" for m, cnt in sorted(m_counts.items()))
                inv_rows.append([rel_rd, schemas, models, benches, cfgs_mode, m_summary])
            lines.append(_md_table(
                ["Run Dir", "Schema", "Model", "Benchmark", "CFG", "Methods (#Configs)"],
                inv_rows,
            ))
            if len(all_run_dirs) > 80:
                lines.append(f"... ({len(all_run_dirs) - 80} more)\n")

    if meta_index.warnings:
        lines.append("\n## 6. Warnings\n")
        for w in dict.fromkeys(meta_index.warnings):
            lines.append(f"- {w}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--discover", action="store_true", help="Audit surviving Table 1 PNG directories and CLIP weights without scoring.")
    p.add_argument("--data-root", type=Path, default=None, help="Root directory containing H20 historical runs (default: /data7/homie/data when no --run-dir/--spec/--track-h-run is passed).")
    p.add_argument("--run-dir", type=Path, action="append", default=[], help="Explicit historical Table 1 run directory (repeatable).")
    p.add_argument("--spec", type=Path, default=None, help="Optional JSON mapping specific (model, benchmark, method) cells to run_dir/config_id.")
    p.add_argument("--gedit-dataset", type=Path, default=Path("/data7/homie/datasets/GEdit-Bench"), help="Offline GEdit-Bench Arrow directory.")
    p.add_argument("--kontext-dataset", type=Path, default=Path("/data7/homie/datasets/kontext-bench"), help="Offline KontextBench directory.")
    p.add_argument("--track-h-run", type=Path, action="append", default=[], help="Optional Track H v5 / H8 / H9 / H10 / H11 run directory to score with frozen CLIP.")
    p.add_argument("--track-h-ref-run", type=Path, default=None, help="Optional Track H v5 reference run directory for H8/H9/H10/H11 Dense pairing.")
    p.add_argument("--dense-ref-dir", type=Path, default=None, help="Alias for --track-h-ref-run.")
    p.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "assets", help="Track H assets directory (for Track H input images).")
    p.add_argument("--clip-model", type=Path, default=None, help="Explicit local directory of openai/clip-vit-base-patch32.")
    p.add_argument("--device", default="auto", help="CLIP inference device: auto, cuda, cuda:N, or cpu.")
    p.add_argument("--batch-size", type=int, default=None, help="CLIP encoding batch size (default: 64 on CUDA, 16 on CPU).")
    p.add_argument("--cpu-threads", type=int, default=4, help="CPU threads for PyTorch (default: 4).")
    p.add_argument("--verify-cpu-parity", type=int, default=4, help="Check CUDA float32 vs CPU parity on N images/texts (0 disables).")
    p.add_argument("--cache-dir", type=Path, default=None, help="Optional persistent directory for content-SHA256 CLIP embeddings.")
    p.add_argument("--selection", choices=("table1", "all"), default=None, help="Score best matched Table 1 candidates ('table1') or all discovered configs ('all').")
    p.add_argument("--top-k-per-cell", type=int, default=1, help="Number of matched configs to keep per Table 1 cell.")
    p.add_argument("--prefer-cfg", choices=("none", "cfg_on", "cfg_off"), default="none", help="Strongly prefer a specific CFG mode when ranking Table 1 candidates.")
    p.add_argument("--cfg-filter", choices=("all", "cfg_on", "cfg_off"), default="all", help="Restrict historical Table 1 candidates to a specific CFG mode.")
    p.add_argument("--model-filter", default=None, help="Comma-separated canonical model names to include.")
    p.add_argument("--benchmark-filter", default=None, help="Comma-separated benchmarks to include (GEdit-Bench,KontextBench).")
    p.add_argument("--method-filter", default=None, help="Comma-separated methods to include.")
    p.add_argument("--config-filter", default=None, help="Substring filter for config_id.")
    p.add_argument("--stage-filter", default=None, help="Comma-separated Track H stage filter (e.g. H1,H2,H3,H8,H9).")
    p.add_argument("--split-filter", default=None, help="Comma-separated Track H split filter (e.g. online_heldout).")
    p.add_argument("--arm-filter", default=None, help="Comma-separated Track H arm filter (e.g. online_kb,online_kb_b010).")
    p.add_argument("--discover-qwen-ablations", action="store_true", help="Also scan --data-root (depth<=2) for surviving Qwen ablation PNG directories (for Table 2 recovery).")
    p.add_argument("--compute-lpips", action="store_true", help="Compute paired AlexNet LPIPS and SSIM offline when summary metrics are missing.")
    p.add_argument("--lpips-alex-weights", type=Path, default=None, help="Explicit local path to alexnet-owt-7be5be79.pth.")
    p.add_argument("--stratify-tasks", action="store_true", help="Emit Local vs Global and per-category breakdown for Track H online_heldout runs.")
    p.add_argument("--compare-qwen-serial", action="store_true", help="Compute pairwise LPIPS/SSIM and trace divergence for Qwen online_kb_masked vs online_serial.")
    p.add_argument("--limit-cases", type=int, default=None, help="Limit cases per config (for quick smoke validation).")
    p.add_argument("--include-debug", action="store_true", help="Include debug/smoke/dryrun directories in discovery.")
    p.add_argument("--output-dir", type=Path, default=Path("./table1_clip_report"), help="Directory to save Markdown and JSON reports.")
    p.add_argument("--write-rows", action="store_true", help="Also write per-case CLIP CSV rows to output-dir.")
    p.add_argument("--quiet", action="store_true", help="Suppress stdout Markdown report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    args = parse_args(argv)
    scan_root = args.data_root
    if scan_root is None and not (args.run_dir or args.spec or args.track_h_run):
        scan_root = Path("/data7/homie/data")
    data_root_display = scan_root if scan_root is not None else (args.run_dir[0].parent if args.run_dir else (args.track_h_run[0].parent if args.track_h_run else Path("/data7/homie/data")))
    selection = args.selection or ("all" if (args.run_dir or args.track_h_run) and scan_root is None else "table1")

    clip_spec, searched_clip = discover_clip_model_dir(args.clip_model)
    meta_index = BenchmarkMetadataIndex(args.gedit_dataset, args.kontext_dataset)
    spec_entries: list[dict[str, Any]] | None = None
    explicit_runs = list(args.run_dir)
    if args.spec is not None:
        spec_payload = json.loads(args.spec.read_text(encoding="utf-8"))
        spec_entries = spec_payload.get("entries", spec_payload) if isinstance(spec_payload, dict) else spec_payload
        for e in spec_entries:
            if e.get("run_dir"):
                explicit_runs.append(Path(e["run_dir"]))

    discovered_dirs = discover_run_directories(
        scan_root if scan_root is not None else Path("/__disabled__"),
        explicit_runs,
        include_debug=args.include_debug,
    )
    if args.discover_qwen_ablations:
        abl_root = scan_root if scan_root is not None else Path("/data7/homie/data")
        abl_pat = re.compile(
            r"(ablat|locality|pointwise|routing|aggressive|conservative|no_avd|no_reuse|fixed_)",
            re.IGNORECASE,
        )
        seen_disc = {p.resolve() for p in discovered_dirs}
        if abl_root.is_dir():
            for depth1 in sorted(abl_root.iterdir()):
                if not depth1.is_dir():
                    continue
                cand_list = [depth1]
                if "qwen" in depth1.name.lower() or "gedit" in depth1.name.lower() or "ablat" in depth1.name.lower():
                    cand_list.extend(sorted(c for c in depth1.iterdir() if c.is_dir()))
                for cand_d in cand_list:
                    rc = cand_d.resolve()
                    if "sparseedit-track-h" in rc.parts or (not args.include_debug and _is_debug_name(rc.name)):
                        continue
                    if rc not in seen_disc and abl_pat.search(rc.name) and ("qwen" in str(rc).lower() or "gedit" in str(rc).lower()):
                        seen_disc.add(rc)
                        discovered_dirs.append(rc)
    all_configs = parse_all_configs(discovered_dirs)
    effective_ref_dir = args.dense_ref_dir or args.track_h_ref_run
    for th_run in args.track_h_run:
        all_configs.extend(
            _parse_schema_d_track_h(
                th_run.resolve(),
                ref_run_dir=effective_ref_dir.resolve() if effective_ref_dir else None,
                assets_dir=args.assets_dir.resolve(),
                gedit_dataset=args.gedit_dataset,
            )
        )

    show_table1_coverage = not (
        args.data_root is None and not args.run_dir and not args.spec and bool(args.track_h_run)
    )
    matched_table1 = (
        match_table1_candidates(
            [c for c in all_configs if c.schema != "track_h_v5"],
            spec_entries=spec_entries,
            top_k=args.top_k_per_cell,
            prefer_cfg=args.prefer_cfg,
            cfg_filter=args.cfg_filter,
        )
        if show_table1_coverage
        else {}
    )

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.discover or clip_spec is None or not clip_spec.get("ready"):
        md = render_markdown_report(
            discover_only=True,
            data_root=data_root_display,
            clip_spec=clip_spec,
            searched_clip_paths=searched_clip,
            scorer_identity=None,
            parity_info=None,
            cache_stats=None,
            meta_index=meta_index,
            discovered_dirs=discovered_dirs,
            all_configs=all_configs,
            matched_table1=matched_table1,
            scored_groups=[],
            elapsed_s=time.monotonic() - t0,
            show_table1_coverage=show_table1_coverage,
            discover_qwen_ablations=args.discover_qwen_ablations,
        )
        prefix = "table1_clip_discovery"
        (out_dir / f"{prefix}.md").write_text(md, encoding="utf-8")
        (out_dir / f"{prefix}.json").write_text(
            json.dumps(
                {
                    "clip_spec": clip_spec,
                    "searched_clip_paths": searched_clip,
                    "datasets": meta_index.dataset_status(),
                    "discovered_dirs": [str(d) for d in discovered_dirs],
                    "matched_cells": {
                        f"{m}|{b}|{a}": [
                            {
                                "config_id": c.config_id,
                                "run_dir": str(c.run_dir),
                                "cfg_mode": c.cfg_mode,
                                "existing_candidate_pngs": c.existing_candidate_pngs,
                                "existing_dense_pngs": c.existing_dense_pngs,
                                "mean_lpips": c.mean_lpips,
                            }
                            for c in cands
                        ]
                        for (m, b, a), cands in matched_table1.items()
                    },
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        if not args.quiet:
            print(md, flush=True)
        if not args.discover and (clip_spec is None or not clip_spec.get("ready")):
            print(
                "\nERROR: Frozen CLIP model openai/clip-vit-base-patch32 not found locally on disk.\n"
                "Searched paths:\n  " + "\n  ".join(searched_clip) + "\n"
                "Place the offline directory containing these 8 files on H20 (e.g. /data7/homie/models/clip-vit-base-patch32) "
                "or pass --clip-model <PATH>:\n  "
                + "\n  ".join(f"{fn}  (sha256={sha})" for fn, (sha, _) in FROZEN_CLIP_SHA256.items()),
                file=sys.stderr,
            )
            return 2
        return 0

    # Filter configs to score
    to_score: list[CandidateConfig] = []
    if selection == "table1":
        seen_ids: set[tuple[str, str, str, str, str]] = set()
        for cell_cands in matched_table1.values():
            for c in cell_cands:
                key = (str(c.run_dir), c.model or "", c.benchmark or "", c.method or "", c.config_id)
                if key not in seen_ids and (c.existing_candidate_pngs or 0) > 0:
                    seen_ids.add(key)
                    to_score.append(c)
        for c in all_configs:
            if c.schema == "track_h_v5":
                c.load_rows()
                if (c.existing_candidate_pngs or 0) > 0:
                    to_score.append(c)
    else:
        for c in all_configs:
            c.load_rows()
            if (c.existing_candidate_pngs or 0) > 0:
                to_score.append(c)

    if args.model_filter:
        allowed_m = {x.strip().lower() for x in args.model_filter.split(",") if x.strip()}
        to_score = [c for c in to_score if (c.model or "").lower() in allowed_m]
    if args.benchmark_filter:
        allowed_b = {x.strip().lower() for x in args.benchmark_filter.split(",") if x.strip()}
        to_score = [c for c in to_score if (c.benchmark or "").lower() in allowed_b]
    if args.method_filter:
        allowed_a = {x.strip().lower() for x in args.method_filter.split(",") if x.strip()}
        to_score = [c for c in to_score if (c.method or "").lower() in allowed_a]
    if args.cfg_filter != "all":
        to_score = [c for c in to_score if c.schema == "track_h_v5" or c.cfg_mode == args.cfg_filter]
    if args.config_filter:
        to_score = [c for c in to_score if args.config_filter in c.config_id]
    if args.stage_filter:
        allowed_st = {x.strip().lower() for x in args.stage_filter.split(",") if x.strip()}
        to_score = [
            c for c in to_score
            if c.schema != "track_h_v5" or c.config_id.split("|", 1)[0].lower() in allowed_st
        ]
    if args.split_filter:
        allowed_sp = {x.strip().lower() for x in args.split_filter.split(",") if x.strip()}
        to_score = [
            c for c in to_score
            if c.schema != "track_h_v5"
            or (len(c.config_id.split("|")) >= 3 and c.config_id.split("|")[2].lower() in allowed_sp)
        ]
    if args.arm_filter:
        allowed_ar = {x.strip().lower() for x in args.arm_filter.split(",") if x.strip()}
        to_score = [
            c for c in to_score
            if c.schema != "track_h_v5"
            or (len(c.config_id.split("|")) >= 5 and c.config_id.split("|")[4].lower() in allowed_ar)
        ]

    scorer = FrozenCLIPScorer(
        clip_spec,
        device=args.device,
        batch_size=args.batch_size,
        cpu_threads=args.cpu_threads,
    )
    lpips_scorer: OfflineLPIPSScorer | None = None
    lpips_status: str | None = None
    if args.compute_lpips:
        try:
            lpips_scorer = OfflineLPIPSScorer(args.lpips_alex_weights, device=scorer.device)
            lpips_status = f"OFFLINE_ALEX_READY ({lpips_scorer.alex_weights_path}, device={lpips_scorer.device})"
        except Exception as exc:
            lpips_scorer = None
            lpips_status = f"UNAVAILABLE_OFFLINE ({exc})"
            meta_index.warnings.append(f"LPIPS disabled offline: {exc}")

    cache = EmbeddingCache(args.cache_dir)
    scored_groups = score_candidate_configs(
        to_score,
        scorer=scorer,
        cache=cache,
        meta_index=meta_index,
        limit_cases=args.limit_cases,
        lpips_scorer=lpips_scorer,
        compute_ssim_exact=args.compute_lpips,
    )
    task_stratification = compute_track_h_task_stratification(scored_groups) if args.stratify_tasks else None
    qwen_serial_parity = (
        compute_qwen_masked_vs_serial_parity(all_configs, scored_groups=scored_groups, lpips_scorer=lpips_scorer)
        if args.compare_qwen_serial
        else None
    )

    parity_info: dict[str, Any] | None = None
    if args.verify_cpu_parity > 0 and scorer.device.startswith("cuda") and to_score:
        from PIL import Image

        sample_paths: list[Path] = []
        sample_texts: list[str] = []
        for g in scored_groups:
            if len(sample_texts) < args.verify_cpu_parity:
                for cr in g.per_case_rows:
                    if len(sample_texts) < args.verify_cpu_parity and cr.get("text"):
                        sample_texts.append(cr["text"])
        for c in to_score:
            for r in c.load_rows():
                if r.output_path.is_file() and r.output_path not in sample_paths:
                    sample_paths.append(r.output_path)
                    if len(sample_paths) >= args.verify_cpu_parity:
                        break
            if len(sample_paths) >= args.verify_cpu_parity:
                break
        opened = [Image.open(p) for p in sample_paths]
        try:
            parity_info = scorer.verify_cpu_parity(opened, sample_texts[: args.verify_cpu_parity])
        finally:
            for im in opened:
                im.close()

    cache_stats = {
        "image_hits": cache.image_hits,
        "image_misses": cache.image_misses,
        "text_hits": cache.text_hits,
        "text_misses": cache.text_misses,
    }
    md = render_markdown_report(
        discover_only=False,
        data_root=data_root_display,
        clip_spec=clip_spec,
        searched_clip_paths=searched_clip,
        scorer_identity=scorer.identity,
        parity_info=parity_info,
        cache_stats=cache_stats,
        meta_index=meta_index,
        discovered_dirs=discovered_dirs,
        all_configs=all_configs,
        matched_table1=matched_table1,
        scored_groups=scored_groups,
        elapsed_s=time.monotonic() - t0,
        show_table1_coverage=show_table1_coverage,
        lpips_status=lpips_status,
        discover_qwen_ablations=args.discover_qwen_ablations,
        task_stratification=task_stratification,
        qwen_serial_parity=qwen_serial_parity,
    )

    (out_dir / "table1_clip_summary.md").write_text(md, encoding="utf-8")
    json_payload = {
        "scorer_identity": scorer.identity,
        "lpips_status": lpips_status,
        "clip_spec": clip_spec,
        "cuda_cpu_parity": parity_info,
        "cache_stats": cache_stats,
        "datasets": meta_index.dataset_status(),
        "discovered_dirs": [str(d) for d in discovered_dirs],
        "track_h_task_stratification": task_stratification,
        "qwen_masked_vs_serial": qwen_serial_parity,
        "groups": [
            {
                "label": g.label,
                "model": g.model,
                "benchmark": g.benchmark,
                "method": g.method,
                "cfg_mode": g.cfg_mode,
                "config_id": g.config_id,
                "schema": g.schema,
                "run_dir": g.run_dir,
                "n_pairs": g.n_pairs,
                "n_with_input": g.n_with_input,
                "missing_output": g.missing_output,
                "missing_dense": g.missing_dense,
                "missing_input": g.missing_input,
                "missing_text": g.missing_text,
                "truncated_texts": g.truncated_texts,
                "lpips": g.lpips,
                "psnr": g.psnr if (g.psnr is None or math.isfinite(g.psnr)) else "inf",
                "ssim": g.ssim,
                "exact_images": g.exact_images,
                "latency_s": g.latency_s,
                "speedup": g.speedup,
                "clip_i": g.clip_i,
                "clip_d": g.clip_d,
                "clip_t": g.clip_t,
                "delta_clip_t_vs_dense": g.delta_clip_t_vs_dense,
                "delta_clip_i_vs_dense": g.delta_clip_i_vs_dense,
            }
            for g in scored_groups
        ],
    }
    (out_dir / "table1_clip_summary.json").write_text(
        json.dumps(json_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if args.write_rows:
        all_rows = [
            {k: v for k, v in r.items() if k != "text" and not str(k).startswith("_")}
            for g in scored_groups
            for r in g.per_case_rows
        ]
        if all_rows:
            fields = list(all_rows[0].keys())
            with (out_dir / "table1_clip_rows.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(all_rows)

    if not args.quiet:
        print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
