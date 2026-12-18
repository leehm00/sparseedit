# SPDX-License-Identifier: Apache-2.0
"""Stage H12: FLUX Spatial Kernels + Structural-to-System Coupling on H20 SM90."""

from __future__ import annotations

from collections import defaultdict
import gc
import math
import os
from pathlib import Path
from statistics import mean, median
from typing import Any

from h8_hopper_followups import _bench_cuda_fn, _ensure_source_on_path
from hopper_io import write
from run_stage import (
    SEED,
    cell,
    check_no_foreign_cuda_process,
    flux_options,
    record,
    run_flux_case,
)

H12_SHARDS: tuple[str, ...] = (
    "flux-spatial-microbench",
    "flux-spatial-768",
    "flux-spatial-1024",
    "flux-spatial-1536",
)

MICROBENCH_MORPHOLOGIES: tuple[str, ...] = (
    "early_coherent",
    "early_coherent_halo1",
    "moving_coherent",
    "late_scattered",
    "static_scatter",
    "uniform_random",
)

H12_GATE_THRESHOLD = 0.45
H12_MAX_ACTIVE_RATIO = 0.25


def _mean_or_none(values: list[float | int]) -> float | None:
    return float(mean(values)) if values else None


def _median_or_none(values: list[float | int]) -> float | None:
    return float(median(values)) if values else None


def select_stratified_cases(cases: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Deterministically select n cases balanced across editing categories."""
    if n <= 0 or not cases:
        return []
    if n >= len(cases):
        return list(cases)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        cat = str(case.get("category_slug") or case.get("category") or "unknown")
        by_cat[cat].append(case)
    buckets = [by_cat[cat] for cat in sorted(by_cat)]
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < n:
        progressed = False
        for bucket in buckets:
            if idx < len(bucket):
                selected.append(bucket[idx])
                progressed = True
                if len(selected) >= n:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def select_acmmm_minimal_cases(
    cases: list[dict[str, Any]],
    *,
    side: int,
    n: int,
) -> list[dict[str, Any]]:
    """Deterministically select minimal ACM MM cohort (local+text+global for 768/1024, local-first for 1536)."""
    if n <= 0 or not cases:
        return []
    if n >= len(cases):
        return list(cases)

    if int(side) == 1536:
        priority = (
            "material_alter",
            "subject_remove",
            "subject_replace",
            "color_alter",
            "subject_add",
            "motion_change",
        )
    else:
        priority = (
            "background_change",
            "material_alter",
            "style_change",
            "subject_remove",
            "subject_replace",
            "text_change",
        )

    selected: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for cat in priority:
        if len(selected) >= n:
            break
        match = next(
            (
                c
                for c in cases
                if id(c) not in seen_ids
                and str(c.get("category_slug") or c.get("category") or "") == cat
            ),
            None,
        )
        if match is not None:
            selected.append(match)
            seen_ids.add(id(match))

    if len(selected) < n:
        remaining = [c for c in cases if id(c) not in seen_ids]
        selected.extend(select_stratified_cases(remaining, n - len(selected)))
    return selected[:n]


def _coherent_rect_coords(grid_h: int, grid_w: int, k: int, *, r0: int, c0: int) -> list[int]:
    n_img = int(grid_h) * int(grid_w)
    side = max(1, int(math.ceil(math.sqrt(k))))
    side_h = min(grid_h, side)
    side_w = min(grid_w, max(1, int(math.ceil(k / side_h))))
    coords = [
        r * grid_w + c
        for r in range(r0, min(grid_h, r0 + side_h))
        for c in range(c0, min(grid_w, c0 + side_w))
    ]
    if len(coords) < k:
        used = set(coords)
        coords.extend(i for i in range(n_img) if i not in used)
    return sorted(coords[:k])


def _compute_bg_flip_rate(idx_a: Any, idx_b: Any, grid_h: int, grid_w: int) -> float:
    """Compute fraction of 2x2 tiles whose active/background state flips between two steps."""
    import torch

    th, tw = int(grid_h) // 2, int(grid_w) // 2
    n_img = int(grid_h) * int(grid_w)
    if th <= 0 or tw <= 0 or n_img <= 0:
        return 0.0

    def _tile_active(idx: Any) -> torch.Tensor:
        hits = torch.zeros((n_img,), dtype=torch.bool, device=idx.device)
        hits.index_fill_(0, idx.reshape(-1).to(device=idx.device, dtype=torch.long), True)
        return hits.view(th, 2, tw, 2).any(dim=3).any(dim=1)

    a_active = _tile_active(idx_a)
    b_active = _tile_active(idx_b)
    return float((a_active != b_active).float().mean().item())


def _evaluate_morphology_stationarity(
    morphology: str,
    idx: Any,
    grid_h: int,
    grid_w: int,
    k: int,
    *,
    device: Any = "cpu",
    seed: int = SEED,
) -> tuple[float, bool]:
    """Return (bg_flip_rate, temporal_stationary) for a spatial morphology."""
    if morphology == "moving_coherent":
        ref_idx = generate_morphology_mask(
            "early_coherent", grid_h, grid_w, k, device=device, seed=seed
        )
        return _compute_bg_flip_rate(idx, ref_idx, grid_h, grid_w), False
    if morphology == "uniform_random":
        next_idx = generate_morphology_mask(
            "uniform_random", grid_h, grid_w, k, device=device, seed=seed + 97
        )
        return _compute_bg_flip_rate(idx, next_idx, grid_h, grid_w), False
    return 0.0, True


def generate_morphology_mask(
    morphology: str,
    grid_h: int,
    grid_w: int,
    k: int,
    *,
    device: Any = "cpu",
    seed: int = SEED,
) -> Any:
    """Generate deterministic exact-K 1D token indices for a 2D spatial morphology."""
    import torch

    n_img = int(grid_h) * int(grid_w)
    if not 1 <= int(k) <= n_img:
        raise ValueError(f"k={k} out of range [1, {n_img}]")
    k = int(k)

    if morphology == "early_coherent":
        side = max(1, int(math.ceil(math.sqrt(k))))
        side_h = min(grid_h, side)
        side_w = min(grid_w, max(1, int(math.ceil(k / side_h))))
        r0 = max(0, (grid_h - side_h) // 2)
        c0 = max(0, (grid_w - side_w) // 2)
        return torch.tensor(
            _coherent_rect_coords(grid_h, grid_w, k, r0=r0, c0=c0),
            dtype=torch.long,
            device=device,
        )

    if morphology == "moving_coherent":
        return torch.tensor(
            _coherent_rect_coords(grid_h, grid_w, k, r0=0, c0=0),
            dtype=torch.long,
            device=device,
        )

    if morphology == "early_coherent_halo1":
        core_k = max(1, int(round(k * 0.72)))
        core = set(
            generate_morphology_mask(
                "early_coherent", grid_h, grid_w, core_k, device="cpu", seed=seed
            ).tolist()
        )
        halo: list[int] = []
        for idx in sorted(core):
            r, c = divmod(idx, grid_w)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < grid_h and 0 <= nc < grid_w:
                        cand = nr * grid_w + nc
                        if cand not in core:
                            halo.append(cand)
        halo = sorted(set(halo))
        chosen = sorted(core) + halo
        if len(chosen) < k:
            used = set(chosen)
            gen = torch.Generator(device="cpu").manual_seed(seed + 17)
            rest = [int(i) for i in torch.randperm(n_img, generator=gen).tolist() if int(i) not in used]
            chosen.extend(rest)
        return torch.tensor(sorted(chosen[:k]), dtype=torch.long, device=device)

    if morphology == "late_scattered":
        core_k = max(1, int(round(k * 0.40)))
        core = set(
            generate_morphology_mask(
                "early_coherent", grid_h, grid_w, core_k, device="cpu", seed=seed
            ).tolist()
        )
        gen = torch.Generator(device="cpu").manual_seed(seed + 31)
        perm = torch.randperm(n_img, generator=gen).tolist()
        scatter = [int(i) for i in perm if int(i) not in core][: max(0, k - len(core))]
        return torch.tensor(sorted([*core, *scatter][:k]), dtype=torch.long, device=device)

    if morphology == "static_scatter":
        stride = max(2, n_img // k)
        while math.gcd(stride, n_img) != 1 and stride < n_img:
            stride += 1
        chosen = sorted({(i * stride) % n_img for i in range(k)})
        if len(chosen) < k:
            used = set(chosen)
            chosen.extend(i for i in range(n_img) if i not in used)
        return torch.tensor(sorted(chosen[:k]), dtype=torch.long, device=device)

    if morphology == "uniform_random":
        gen = torch.Generator(device="cpu").manual_seed(seed + 53)
        idx = torch.randperm(n_img, generator=gen)[:k]
        return torch.sort(idx).values.to(device=device, dtype=torch.long)

    raise ValueError(f"unsupported mask morphology: {morphology!r}")


def _env_flag_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Unsupported boolean env {name}={raw!r}")


def _build_h12_arm_specs(side: int) -> list[dict[str, Any]]:
    """Build exact H12 end-to-end comparison arms for 768, 1024, or 1536px."""
    if side == 768:
        base_k, aligned_k = 460, 448
        layouts: list[tuple[str, int, str]] = [("pad64", 64, "")]
    elif side == 1024:
        base_k, aligned_k = 819, 832
        layouts = [("pad64", 64, ""), ("pack", 512, "_pack")]
    elif side == 1536:
        base_k, aligned_k = 1843, 1856
        layouts = [("pad64", 64, "")]
    else:
        raise ValueError(f"unsupported H12 FLUX resolution: {side}")

    layout_filter_raw = os.environ.get("SPARSEEDIT_H12_LAYOUTS", "").strip()
    if layout_filter_raw:
        wanted_layouts = {tok.strip() for tok in layout_filter_raw.split(",") if tok.strip()}
        valid_layouts = {name for name, _, _ in layouts}
        unknown_layouts = sorted(wanted_layouts - valid_layouts)
        if unknown_layouts:
            raise ValueError(f"Unsupported SPARSEEDIT_H12_LAYOUTS for {side}px: {unknown_layouts}")
        layouts = [entry for entry in layouts if entry[0] in wanted_layouts]
        if not layouts:
            raise ValueError(f"SPARSEEDIT_H12_LAYOUTS={layout_filter_raw!r} selected no layouts for {side}px")

    include_pooled_bg = _env_flag_enabled("SPARSEEDIT_H12_INCLUDE_POOLED_BG", default=True)
    include_dense = _env_flag_enabled(
        f"SPARSEEDIT_H12_{side}_INCLUDE_DENSE",
        default=_env_flag_enabled("SPARSEEDIT_H12_INCLUDE_DENSE", default=True),
    )

    specs: list[dict[str, Any]] = []
    if include_dense:
        specs.append(
            {
                "arm": "dense",
                "layout": "dense",
                "online": False,
                "method": "dense",
                "active_text_tokens": None,
                "expected_k": None,
                "options": {"sparseedit_return_metadata": True},
                "check_batched_graph": False,
            }
        )
    for layout_name, active_text, suffix in layouts:
        _, base_opts = flux_options(0.2, "sparseedit_pad64", None)
        base_opts["sparseedit_active_text_tokens"] = active_text
        base_opts["sparseedit_replay_trace"] = ""
        base_opts["sparseedit_collect_trace"] = False

        specs.extend(
            [
                {
                    "arm": f"base_k{base_k}{suffix}",
                    "layout": layout_name,
                    "online": False,
                    "method": "sparseedit",
                    "active_text_tokens": active_text,
                    "expected_k": base_k,
                    "options": {
                        **base_opts,
                        "sparseedit_kernel_opt_mode": "off",
                        "sparseedit_tile_align_k": False,
                    },
                    "check_batched_graph": True,
                },
                {
                    "arm": f"fused_qk_k{aligned_k}{suffix}",
                    "layout": layout_name,
                    "online": False,
                    "method": "sparseedit",
                    "active_text_tokens": active_text,
                    "expected_k": aligned_k,
                    "options": {
                        **base_opts,
                        "sparseedit_kernel_opt_mode": "fused_qk",
                        "sparseedit_tile_align_k": True,
                    },
                    "check_batched_graph": True,
                },
            ]
        )
        if include_pooled_bg:
            specs.append(
                {
                    "arm": f"two_stage_pooled_bg_k{aligned_k}{suffix}",
                    "layout": layout_name,
                    "online": False,
                    "method": "sparseedit",
                    "active_text_tokens": active_text,
                    "expected_k": aligned_k,
                    "options": {
                        **base_opts,
                        "sparseedit_kernel_opt_mode": "two_stage_pooled_bg",
                        "sparseedit_tile_align_k": True,
                        "sparseedit_pooled_bg_gate_threshold": H12_GATE_THRESHOLD,
                        "sparseedit_pooled_bg_max_active_ratio": H12_MAX_ACTIVE_RATIO,
                    },
                    "check_batched_graph": True,
                }
            )
            if side in (768, 1024):
                specs.append(
                    {
                        "arm": f"two_stage_pooled_bg_online{suffix}",
                        "layout": layout_name,
                        "online": True,
                        "method": "sparseedit",
                        "active_text_tokens": active_text,
                        "expected_k": aligned_k,
                        "options": {
                            **base_opts,
                            "sparseedit_cfg_execution": "budget",
                            "sparseedit_template_capacity": 3,
                            "sparseedit_pack_projection": True,
                            "sparseedit_kernel_opt_mode": "two_stage_pooled_bg",
                            "sparseedit_tile_align_k": True,
                            "sparseedit_pooled_bg_gate_threshold": H12_GATE_THRESHOLD,
                            "sparseedit_pooled_bg_max_active_ratio": H12_MAX_ACTIVE_RATIO,
                        },
                        "check_batched_graph": True,
                    }
                )
    return specs


def _run_prep_microbench_57(
    device: Any,
    warmup_iters: int,
    bench_iters: int,
    capture_and_bench_fn: Any,
) -> list[dict[str, Any]]:
    """Measure 57-layer 1x shared-index execution plan vs 57x per-layer independent prep."""
    import torch
    import torch.nn.functional as F

    d_model = 3072
    d_head = 128
    l_txt = 512
    num_layers = 57
    dtype = torch.bfloat16
    results: list[dict[str, Any]] = []

    for side, k_tok in ((768, 448), (1024, 832)):
        grid_h = side // 16
        grid_w = side // 16
        n_tok = grid_h * grid_w
        h_curr = torch.randn((1, n_tok, d_model), dtype=dtype, device=device)
        h_prev = torch.randn((1, n_tok, d_model), dtype=dtype, device=device)
        delta_out = torch.randn((1, k_tok, d_model), dtype=dtype, device=device)
        cached_delta = torch.zeros((1, n_tok, d_model), dtype=dtype, device=device)
        cos_full = torch.randn((l_txt + n_tok, d_head), dtype=dtype, device=device)
        sin_full = torch.randn((l_txt + n_tok, d_head), dtype=dtype, device=device)
        txt_idx = torch.arange(l_txt, device=device)
        out_compact = torch.empty((1, k_tok, d_model), dtype=dtype, device=device)
        out_cos = torch.empty((l_txt + k_tok, d_head), dtype=dtype, device=device)
        out_sin = torch.empty((l_txt + k_tok, d_head), dtype=dtype, device=device)
        active_mask = torch.zeros((1, n_tok), dtype=torch.bool, device=device)
        true_src = torch.ones((1, k_tok), dtype=torch.bool, device=device)

        def _one_step_select_and_rope() -> torch.Tensor:
            diff = h_curr.float() - h_prev.float()
            raw = torch.linalg.vector_norm(diff, dim=-1)
            mn = raw.min(dim=1, keepdim=True).values
            sp = (raw.max(dim=1, keepdim=True).values - mn).clamp_min(1e-8)
            nrm = (raw - mn) / sp
            loc = F.avg_pool2d(
                nrm.reshape(1, 1, grid_h, grid_w), 5, 1, 2, count_include_pad=False
            ).reshape(1, n_tok)
            prio = 0.5 * nrm + 0.5 * loc
            idx = (
                torch.sort(torch.argsort(-prio, dim=1, stable=True)[:, :k_tok], dim=1, stable=True)
                .values.reshape(-1)
            )
            rot_idx = torch.cat([txt_idx, l_txt + idx], dim=0)
            torch.index_select(cos_full, 0, rot_idx, out=out_cos)
            torch.index_select(sin_full, 0, rot_idx, out=out_sin)
            return idx

        def _one_step_gather_scatter(idx: torch.Tensor) -> torch.Tensor:
            torch.index_select(h_curr, 1, idx, out=out_compact)
            cached_delta[:, idx, :] = delta_out
            return h_curr + cached_delta

        def _shared_once() -> torch.Tensor:
            idx = _one_step_select_and_rope()
            return _one_step_gather_scatter(idx)

        def _per_layer_57_1gs() -> torch.Tensor:
            out_t = h_curr
            for _ in range(num_layers):
                idx = _one_step_select_and_rope()
                out_t = _one_step_gather_scatter(idx)
            return out_t

        def _per_layer_57_2gs() -> torch.Tensor:
            out_t = h_curr
            for _ in range(num_layers):
                idx = _one_step_select_and_rope()
                _one_step_gather_scatter(idx)
                out_t = _one_step_gather_scatter(idx)
            return out_t

        def _shared_once_with_mask_prep() -> torch.Tensor:
            idx = _one_step_select_and_rope()
            active_mask.zero_()
            active_mask.scatter_(1, idx.unsqueeze(0), true_src)
            return _one_step_gather_scatter(idx)

        def _per_layer_57_2gs_with_mask_prep() -> torch.Tensor:
            out_t = h_curr
            for _ in range(num_layers):
                idx = _one_step_select_and_rope()
                active_mask.zero_()
                active_mask.scatter_(1, idx.unsqueeze(0), true_src)
                _one_step_gather_scatter(idx)
                out_t = _one_step_gather_scatter(idx)
            return out_t

        def _per_layer_57_1gs_with_d2h_h2d_transfer() -> torch.Tensor:
            out_t = h_curr
            for _ in range(num_layers):
                idx = _one_step_select_and_rope()
                idx_cpu = idx.cpu()
                idx_gpu = idx_cpu.to(device, non_blocking=False)
                active_mask.zero_()
                active_mask.scatter_(1, idx_gpu.unsqueeze(0), true_src)
                out_t = _one_step_gather_scatter(idx_gpu)
            return out_t

        def _per_layer_57_2gs_with_d2h_h2d_transfer() -> torch.Tensor:
            out_t = h_curr
            for _ in range(num_layers):
                idx = _one_step_select_and_rope()
                idx_cpu = idx.cpu()
                idx_gpu = idx_cpu.to(device, non_blocking=False)
                active_mask.zero_()
                active_mask.scatter_(1, idx_gpu.unsqueeze(0), true_src)
                _one_step_gather_scatter(idx_gpu)
                out_t = _one_step_gather_scatter(idx_gpu)
            return out_t

        shared_1x_cg_ms = float(capture_and_bench_fn(_shared_once)["median_ms"])
        per_layer_1gs_cg_ms = float(capture_and_bench_fn(_per_layer_57_1gs)["median_ms"])
        per_layer_2gs_cg_ms = float(capture_and_bench_fn(_per_layer_57_2gs)["median_ms"])
        shared_1x_mask_cg_ms = float(capture_and_bench_fn(_shared_once_with_mask_prep)["median_ms"])
        per_layer_2gs_mask_cg_ms = float(
            capture_and_bench_fn(_per_layer_57_2gs_with_mask_prep)["median_ms"]
        )
        # Eager benchmarks (D2H/H2D transfers cannot be CUDA-graph captured)
        shared_1x_eager_ms = float(
            _bench_cuda_fn(torch, _shared_once_with_mask_prep, warmup=warmup_iters, iters=bench_iters)[
                "median_ms"
            ]
        )
        per_layer_1gs_eager_ms = float(
            _bench_cuda_fn(
                torch, _per_layer_57_1gs_with_d2h_h2d_transfer, warmup=warmup_iters, iters=bench_iters
            )["median_ms"]
        )
        per_layer_2gs_eager_ms = float(
            _bench_cuda_fn(
                torch, _per_layer_57_2gs_with_d2h_h2d_transfer, warmup=warmup_iters, iters=bench_iters
            )["median_ms"]
        )

        results.append(
            {
                "resolution": side,
                "n_tok": n_tok,
                "k_tok": k_tok,
                "num_layers": num_layers,
                "shared_1x_cg_ms": shared_1x_cg_ms,
                "per_layer_57x_1gs_cg_ms": per_layer_1gs_cg_ms,
                "speedup_1gs_cg": per_layer_1gs_cg_ms / shared_1x_cg_ms,
                "per_layer_57x_2gs_cg_ms": per_layer_2gs_cg_ms,
                "speedup_2gs_cg": per_layer_2gs_cg_ms / shared_1x_cg_ms,
                "shared_1x_mask_cg_ms": shared_1x_mask_cg_ms,
                "per_layer_57x_2gs_mask_cg_ms": per_layer_2gs_mask_cg_ms,
                "speedup_2gs_mask_cg": per_layer_2gs_mask_cg_ms / shared_1x_mask_cg_ms,
                "shared_1x_eager_ms": shared_1x_eager_ms,
                "per_layer_57x_1gs_eager_transfer_ms": per_layer_1gs_eager_ms,
                "speedup_1gs_eager_transfer": per_layer_1gs_eager_ms / shared_1x_eager_ms,
                "per_layer_57x_2gs_eager_transfer_ms": per_layer_2gs_eager_ms,
                "speedup_2gs_eager_transfer": per_layer_2gs_eager_ms / shared_1x_eager_ms,
            }
        )

        del (
            h_curr,
            h_prev,
            delta_out,
            cached_delta,
            cos_full,
            sin_full,
            txt_idx,
            out_compact,
            out_cos,
            out_sin,
            active_mask,
            true_src,
        )
        gc.collect()
        torch.cuda.empty_cache()

    return results


def _run_flux_spatial_microbench(out: Path, formal: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run H20 SM90 57-layer Joint-CFG microbenchmarks (fused QK+RoPE+KV, shared prep, optional pooling)."""
    _ensure_source_on_path()
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    import torch.nn.functional as F
    from vllm.vllm_flash_attn.layers.rotary import apply_rotary_emb
    from vllm_omni.diffusion.models.flux.kernel_opt_hooks import (
        PooledBgSegmentState,
        align_active_count,
    )
    from vllm_omni.diffusion.models.flux.specialized_cache import SpecializedKVCache
    from vllm_omni.diffusion.models.flux.triton_bg_pool_pack import triton_refresh_pooled_tiles_from_raw
    from vllm_omni.diffusion.models.flux.triton_fused_qk_rope_scatter import (
        fused_rmsnorm_rope_q,
        fused_rmsnorm_rope_scatter_kv,
        verify_numerical_parity,
    )
    from vllm_omni.diffusion.models.flux.triton_pooled_fa import pooled_flash_attn

    if not torch.cuda.is_available():
        raise RuntimeError("H12 flux-spatial-microbench requires CUDA on H20")

    mb_mode = os.environ.get("SPARSEEDIT_H12_MICROBENCH_MODE", "full").strip().lower()
    if mb_mode not in ("full", "zero_approx"):
        raise ValueError(f"Unsupported SPARSEEDIT_H12_MICROBENCH_MODE: {mb_mode!r}")

    b, h, d = 2, 24, 128
    num_layers = 57
    l_txt = 512
    dtype = torch.bfloat16
    device = torch.device("cuda:0")
    warmup_iters = 5 if formal else 2
    bench_iters = 20 if formal else 8

    resolutions = (768, 1024, 1536)
    all_layouts = (("pad64", 64), ("pack", 512))
    mb_layouts_raw = os.environ.get("SPARSEEDIT_H12_LAYOUTS", "").strip()
    if mb_layouts_raw:
        wanted_layouts = {tok.strip() for tok in mb_layouts_raw.split(",") if tok.strip()}
        valid_layouts = {name for name, _ in all_layouts}
        unknown_layouts = sorted(wanted_layouts - valid_layouts)
        if unknown_layouts:
            raise ValueError(f"Unsupported SPARSEEDIT_H12_LAYOUTS for microbench: {unknown_layouts}")
        layouts = tuple(entry for entry in all_layouts if entry[0] in wanted_layouts)
    elif mb_mode == "zero_approx":
        layouts = (("pad64", 64),)
    else:
        layouts = all_layouts

    fused_qk_parity = verify_numerical_parity()

    # Shared layer weights for fused_qk microbench
    norm_wq = torch.ones((d,), dtype=dtype, device=device)
    norm_wk = torch.ones((d,), dtype=dtype, device=device)
    eps = 1e-6

    shape_records: list[dict[str, Any]] = []
    fused_qk_op_records: list[dict[str, Any]] = []
    morphology_records: list[dict[str, Any]] = []

    def _capture_and_bench(fn) -> dict[str, float]:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(stream)
        pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, pool=pool):
            _out = fn()
        torch.cuda.current_stream().wait_stream(stream)
        stat = _bench_cuda_fn(torch, graph.replay, warmup=warmup_iters, iters=bench_iters)
        del graph, stream, pool, _out
        gc.collect()
        torch.cuda.empty_cache()
        return stat

    def _try_capture_and_bench(fn) -> float | None:
        try:
            with torch.no_grad():
                _ = fn()
            torch.cuda.synchronize()
            stat = _capture_and_bench(fn)
            return float(stat["median_ms"])
        except Exception:
            gc.collect()
            torch.cuda.empty_cache()
            return None

    for side in resolutions:
        grid_h = side // 16
        grid_w = side // 16
        n_img = grid_h * grid_w
        k_raw = int(math.floor(n_img * 0.2))
        n_full = l_txt + 2 * n_img

        for layout_name, l_act in layouts:
            k_aligned = align_active_count(k_raw, l_act, n_img, align=64)
            n_q = l_act + k_aligned
            ratio_eff = k_aligned / n_img

            pstate = None
            if mb_mode == "full":
                pstate = PooledBgSegmentState(
                    batch_size=b,
                    text_tokens=l_txt,
                    generated_tokens=n_img,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    num_kv_heads=h,
                    head_dim=d,
                    dtype=dtype,
                    device=device,
                )
                n_kv_eff = pstate.n_kv_eff
                n_arena_used = pstate.n_arena_used
            else:
                n_kv_eff = n_full
                n_arena_used = n_full

            full_kv_bytes_57 = num_layers * 2 * b * n_full * h * d * 2
            arena_kv_bytes_57 = full_kv_bytes_57
            extra_kv_bytes = 0

            # Allocate single-layer tensors reused across 57-layer CUDA graph replay
            q_raw = torch.randn((b, n_q, h, d), dtype=dtype, device=device)
            k_raw_t = torch.randn((b, n_q, h, d), dtype=dtype, device=device)
            v_raw_t = torch.randn((b, n_q, h, d), dtype=dtype, device=device)
            cos = torch.ones((n_q, d // 2), dtype=dtype, device=device)
            sin = torch.zeros((n_q, d // 2), dtype=dtype, device=device)

            q_bhsd = torch.randn((b, h, n_q, d), dtype=dtype, device=device)
            k_full_bshd = torch.randn((b, n_full, h, d), dtype=dtype, device=device)
            v_full_bshd = torch.randn((b, n_full, h, d), dtype=dtype, device=device)
            k_full_bhsd = k_full_bshd.transpose(1, 2).contiguous()
            v_full_bhsd = v_full_bshd.transpose(1, 2).contiguous()

            k_pool_bshd = None
            v_pool_bshd = None
            if pstate is not None:
                k_pool_bshd = k_full_bshd[:, : pstate.n_arena_used].contiguous()
                v_pool_bshd = v_full_bshd[:, : pstate.n_arena_used].contiguous()
            q_out_buf = torch.empty((b, n_q, h, d), dtype=dtype, device=device)
            cos_bf16 = cos.to(dtype)
            sin_bf16 = sin.to(dtype)

            init_idx = generate_morphology_mask("early_coherent", grid_h, grid_w, k_aligned, device=device)
            positions = init_idx + l_txt
            row_map = torch.arange(n_img, dtype=torch.int32, device=device) + l_txt

            def run_unfused_qk_op_57() -> tuple[torch.Tensor, torch.Tensor]:
                q_rot = q_raw
                for _ in range(num_layers):
                    q_rot = apply_rotary_emb(
                        F.rms_norm(q_raw, (d,), norm_wq, eps), cos_bf16, sin_bf16, interleaved=True
                    )
                    k_rot = apply_rotary_emb(
                        F.rms_norm(k_raw_t, (d,), norm_wk, eps), cos_bf16, sin_bf16, interleaved=True
                    )
                    k_full_bshd[:, :l_act].copy_(k_rot[:, :l_act])
                    v_full_bshd[:, :l_act].copy_(v_raw_t[:, :l_act])
                    k_full_bshd.index_copy_(1, positions, k_rot[:, l_act:])
                    v_full_bshd.index_copy_(1, positions, v_raw_t[:, l_act:])
                return q_rot, k_full_bshd

            def run_fused_qk_op_57() -> tuple[torch.Tensor, torch.Tensor]:
                for _ in range(num_layers):
                    fused_rmsnorm_rope_q(
                        q_raw, norm_wq, eps, cos, sin, out=q_out_buf, preserve_bf16_rounding=True
                    )
                    fused_rmsnorm_rope_scatter_kv(
                        k_raw_t,
                        v_raw_t,
                        norm_wk,
                        eps,
                        cos,
                        sin,
                        k_full_bshd,
                        v_full_bshd,
                        row_idx=positions,
                        active_start=l_act,
                        preserve_bf16_rounding=True,
                    )
                return q_out_buf, k_full_bshd

            def _make_run_sdpa_57(backend: Any):
                def _fn() -> torch.Tensor:
                    out_t = q_bhsd
                    with sdpa_kernel(backend):
                        for _ in range(num_layers):
                            out_t = F.scaled_dot_product_attention(q_bhsd, k_full_bhsd, v_full_bhsd)
                    return out_t
                return _fn

            def _make_run_act_sdpa_57(backend: Any):
                def _fn() -> torch.Tensor:
                    out_t = q_bhsd
                    with sdpa_kernel(backend):
                        for _ in range(num_layers):
                            q_rot = apply_rotary_emb(
                                F.rms_norm(q_raw, (d,), norm_wq, eps), cos_bf16, sin_bf16, interleaved=True
                            )
                            k_rot = apply_rotary_emb(
                                F.rms_norm(k_raw_t, (d,), norm_wk, eps), cos_bf16, sin_bf16, interleaved=True
                            )
                            k_full_bshd[:, :l_act].copy_(k_rot[:, :l_act])
                            v_full_bshd[:, :l_act].copy_(v_raw_t[:, :l_act])
                            k_full_bshd.index_copy_(1, positions, k_rot[:, l_act:])
                            v_full_bshd.index_copy_(1, positions, v_raw_t[:, l_act:])
                            out_t = F.scaled_dot_product_attention(
                                q_rot.transpose(1, 2),
                                k_full_bshd.transpose(1, 2),
                                v_full_bshd.transpose(1, 2),
                            )
                    return out_t
                return _fn

            def _make_run_regime1_57(backend: Any):
                def _fn() -> torch.Tensor:
                    out_t = q_bhsd
                    with sdpa_kernel(backend):
                        for _ in range(num_layers):
                            fused_rmsnorm_rope_q(
                                q_raw, norm_wq, eps, cos, sin, out=q_out_buf, preserve_bf16_rounding=True
                            )
                            fused_rmsnorm_rope_scatter_kv(
                                k_raw_t,
                                v_raw_t,
                                norm_wk,
                                eps,
                                cos,
                                sin,
                                k_full_bshd,
                                v_full_bshd,
                                row_idx=positions,
                                active_start=l_act,
                                preserve_bf16_rounding=True,
                            )
                            out_t = F.scaled_dot_product_attention(
                                q_out_buf.transpose(1, 2),
                                k_full_bshd.transpose(1, 2),
                                v_full_bshd.transpose(1, 2),
                            )
                    return out_t
                return _fn

            unfused_op_stat = _capture_and_bench(run_unfused_qk_op_57)
            fused_op_stat = _capture_and_bench(run_fused_qk_op_57)
            sdpa_stat = _capture_and_bench(_make_run_sdpa_57(SDPBackend.FLASH_ATTENTION))
            cudnn_ms = _try_capture_and_bench(_make_run_sdpa_57(SDPBackend.CUDNN_ATTENTION))
            act_sdpa_stat = _capture_and_bench(_make_run_act_sdpa_57(SDPBackend.FLASH_ATTENTION))
            act_cudnn_ms = _try_capture_and_bench(_make_run_act_sdpa_57(SDPBackend.CUDNN_ATTENTION))
            regime1_stat = _capture_and_bench(_make_run_regime1_57(SDPBackend.FLASH_ATTENTION))
            fused_cudnn_ms = _try_capture_and_bench(_make_run_regime1_57(SDPBackend.CUDNN_ATTENTION))

            triton_full_fa_ms: float | None = None
            regime2_pooled_bg_ms: float | None = None
            if pstate is not None:
                def run_triton_full_57() -> torch.Tensor:
                    out_t = q_out_buf
                    for _ in range(num_layers):
                        out_t = pooled_flash_attn(
                            q_out_buf, k_full_bshd, v_full_bshd, n_fine=n_full, layout="bshd"
                        )
                    return out_t

                def run_regime2_57() -> torch.Tensor:
                    out_t = q_out_buf
                    for _ in range(num_layers):
                        fused_rmsnorm_rope_q(q_raw, norm_wq, eps, cos, sin, out=q_out_buf)
                        fused_rmsnorm_rope_scatter_kv(
                            k_raw_t,
                            v_raw_t,
                            norm_wk,
                            eps,
                            cos,
                            sin,
                            k_pool_bshd,
                            v_pool_bshd,
                            row_idx=positions,
                            active_start=l_act,
                            row_map=row_map,
                            row_map_base=l_txt,
                        )
                        triton_refresh_pooled_tiles_from_raw(
                            k_pool_bshd,
                            v_pool_bshd,
                            pool_gen_off=pstate.pool_gen_off,
                            pool_raw_off=pstate.pool_raw_off,
                            n_pool=pstate.t_pool,
                        )
                        out_t = pooled_flash_attn(
                            q_out_buf,
                            k_pool_bshd[:, :n_kv_eff],
                            v_pool_bshd[:, :n_kv_eff],
                            n_fine=pstate.n_fine,
                            layout="bshd",
                        )
                    return out_t

                triton_full_fa_ms = float(_capture_and_bench(run_triton_full_57)["median_ms"])
                regime2_pooled_bg_ms = float(_capture_and_bench(run_regime2_57)["median_ms"])

            del (
                q_raw,
                k_raw_t,
                v_raw_t,
                cos,
                sin,
                cos_bf16,
                sin_bf16,
                q_bhsd,
                k_full_bshd,
                v_full_bshd,
                k_full_bhsd,
                v_full_bhsd,
                k_pool_bshd,
                v_pool_bshd,
                q_out_buf,
                init_idx,
                positions,
                row_map,
            )
            gc.collect()
            torch.cuda.empty_cache()

            unfused_op_ms = float(unfused_op_stat["median_ms"])
            fused_op_ms = float(fused_op_stat["median_ms"])
            act_sdpa_ms = float(act_sdpa_stat["median_ms"])
            reg1_ms = float(regime1_stat["median_ms"])
            base_sdpa_ms = float(sdpa_stat["median_ms"])

            fused_qk_op_records.append(
                {
                    "resolution": side,
                    "layout": layout_name,
                    "l_act": l_act,
                    "k_raw": k_raw,
                    "k_aligned": k_aligned,
                    "n_q": n_q,
                    "n_full": n_full,
                    "unfused_qk_op_ms": unfused_op_ms,
                    "fused_qk_op_ms": fused_op_ms,
                    "fused_qk_op_speedup": unfused_op_ms / fused_op_ms,
                    "base_full_sdpa_ms": base_sdpa_ms,
                    "base_full_cudnn_ms": cudnn_ms,
                    "act_full_sdpa_ms": act_sdpa_ms,
                    "act_full_cudnn_ms": act_cudnn_ms,
                    "regime1_fused_qk_ms": reg1_ms,
                    "regime1_fused_cudnn_ms": fused_cudnn_ms,
                    "combined_speedup_flash": act_sdpa_ms / reg1_ms,
                    "combined_speedup_cudnn": (
                        (act_cudnn_ms / fused_cudnn_ms)
                        if (act_cudnn_ms is not None and fused_cudnn_ms is not None)
                        else None
                    ),
                }
            )

            shape_records.append(
                {
                    "resolution": side,
                    "layout": layout_name,
                    "l_act": l_act,
                    "k_raw": k_raw,
                    "k_aligned": k_aligned,
                    "n_q": n_q,
                    "n_full": n_full,
                    "n_kv_eff": n_kv_eff,
                    "n_arena_used": n_arena_used,
                    "full_kv_bytes_57": full_kv_bytes_57,
                    "arena_kv_bytes_57": arena_kv_bytes_57,
                    "extra_kv_bytes": extra_kv_bytes,
                    "sdpa_backend": "FLASH_ATTENTION",
                    "cudnn_supported": cudnn_ms is not None,
                    "unfused_qk_op_ms": unfused_op_ms,
                    "fused_qk_op_ms": fused_op_ms,
                    "fused_qk_op_speedup": unfused_op_ms / fused_op_ms,
                    "base_full_sdpa_ms": base_sdpa_ms,
                    "base_full_cudnn_ms": cudnn_ms,
                    "act_full_sdpa_ms": act_sdpa_ms,
                    "act_full_cudnn_ms": act_cudnn_ms,
                    "triton_full_fa_ms": triton_full_fa_ms,
                    "regime1_fused_qk_ms": reg1_ms,
                    "regime1_fused_cudnn_ms": fused_cudnn_ms,
                    "regime2_pooled_bg_ms": regime2_pooled_bg_ms,
                }
            )
            if pstate is None:
                continue

            pstate.release()

            # In-place _CacheArena VRAM/pointer stability + parity + morphology gate evaluation
            cache = SpecializedKVCache(
                mode="rotated",
                text_token_count=l_txt,
                generated_token_count=n_img,
                reference_token_count=n_img,
                num_kv_heads=h,
                head_dim=d,
                dtype=dtype,
                device=device,
                batch_size=b,
            )
            layer_keys_57 = [("dual", i) for i in range(19)] + [("single", i) for i in range(38)]
            orig_ptrs: dict[tuple[str, int], tuple[int, int]] = {}
            for lk in layer_keys_57:
                st_layer = cache.ensure_layer(*lk)
                orig_ptrs[lk] = st_layer.pointers
            storage = cache.require_layer("dual", 0)
            torch.manual_seed(SEED)
            storage.key.normal_(mean=0.0, std=0.2)
            storage.value.normal_(mean=0.0, std=0.2)
            snapshot_k = storage.key.clone()
            snapshot_v = storage.value.clone()

            q_check = torch.randn((b, n_q, h, d), dtype=dtype, device=device)

            # Warm up Triton pack kernel autotuner outside measured 57-layer morphology timings
            warm_idx = generate_morphology_mask(MICROBENCH_MORPHOLOGIES[0], grid_h, grid_w, k_aligned, device=device)
            warm_st = PooledBgSegmentState(
                batch_size=b,
                text_tokens=l_txt,
                generated_tokens=n_img,
                grid_h=grid_h,
                grid_w=grid_w,
                num_kv_heads=h,
                head_dim=d,
                dtype=dtype,
                device=device,
            )
            warm_st.prepare_segment_inplace(
                cache,
                indices=warm_idx,
                priority=None,
                layer_keys=[("dual", 0)],
            )
            warm_st.release()
            del warm_st, warm_idx

            for morph in MICROBENCH_MORPHOLOGIES:
                # Restore pristine full KV on ("dual", 0) before each morphology pack/parity check
                storage.key.copy_(snapshot_k)
                storage.value.copy_(snapshot_v)
                if hasattr(cache, "_pooled_bg_state"):
                    delattr(cache, "_pooled_bg_state")

                idx = generate_morphology_mask(morph, grid_h, grid_w, k_aligned, device=device)
                st = PooledBgSegmentState(
                    batch_size=b,
                    text_tokens=l_txt,
                    generated_tokens=n_img,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    num_kv_heads=h,
                    head_dim=d,
                    dtype=dtype,
                    device=device,
                )
                cache._pooled_bg_state = st
                tile_frac = st.compute_active_2x2_tile_frac(idx)
                bg_flip_rate, temporal_stationary = _evaluate_morphology_stationarity(
                    morph, idx, grid_h, grid_w, k_aligned, device=device, seed=SEED
                )
                spatial_gate_passed = bool(
                    (ratio_eff <= H12_MAX_ACTIVE_RATIO) and (tile_frac <= H12_GATE_THRESHOLD)
                )
                gate_passed = bool(spatial_gate_passed and temporal_stationary)

                # Measure real 57-layer in-place pack (no 1 * 57 extrapolation)
                pack_57_ms = st.prepare_segment_inplace(
                    cache,
                    indices=idx,
                    priority=None,
                    layer_keys=layer_keys_57,
                )
                pack_1_ms = pack_57_ms / num_layers
                ptr_stable = all(
                    cache.require_layer(*lk).pointers == orig_ptrs[lk]
                    for lk in layer_keys_57
                )

                # Numerical parity against exact log(4)-weighted SDPA on pooled KV
                triton_out = pooled_flash_attn(
                    q_check,
                    storage.key[:, : st.n_kv_eff],
                    storage.value[:, : st.n_kv_eff],
                    n_fine=st.n_fine,
                    layout="bshd",
                )
                bias = torch.zeros((1, 1, 1, st.n_kv_eff), dtype=torch.float32, device=device)
                bias[..., st.n_fine :] = math.log(4.0)
                ref_out = F.scaled_dot_product_attention(
                    q_check.transpose(1, 2).float(),
                    storage.key[:, : st.n_kv_eff].transpose(1, 2).float(),
                    storage.value[:, : st.n_kv_eff].transpose(1, 2).float(),
                    attn_mask=bias,
                ).transpose(1, 2).to(dtype)
                max_abs_diff = float((triton_out - ref_out).abs().max().item())
                cos_sim = float(
                    F.cosine_similarity(
                        triton_out.float().reshape(-1), ref_out.float().reshape(-1), dim=0
                    ).item()
                )

                triton_fa_ms = float(triton_full_fa_ms)
                reg2_ms = float(regime2_pooled_bg_ms)
                repack_every_step_ms = reg2_ms + pack_57_ms
                if gate_passed:
                    gated_eff_ms = (15.0 * reg2_ms + pack_57_ms + 4.0 * reg1_ms) / 19.0
                else:
                    gated_eff_ms = reg1_ms

                morphology_records.append(
                    {
                        "resolution": side,
                        "layout": layout_name,
                        "morphology": morph,
                        "l_act": l_act,
                        "k_aligned": k_aligned,
                        "ratio_eff": ratio_eff,
                        "active_2x2_tile_frac": tile_frac,
                        "bg_flip_rate": bg_flip_rate,
                        "temporal_stationary": temporal_stationary,
                        "spatial_gate_passed": spatial_gate_passed,
                        "gate_passed": gate_passed,
                        "n_full": n_full,
                        "n_kv_eff": st.n_kv_eff,
                        "n_arena_used": st.n_arena_used,
                        "extra_kv_bytes": extra_kv_bytes,
                        "ptr_stable": ptr_stable,
                        "sdpa_backend": "FLASH_ATTENTION",
                        "pack_1layer_ms": pack_1_ms,
                        "pack_57layer_ms": pack_57_ms,
                        "pack_57layer_est_ms": pack_57_ms,
                        "repack_every_step_ms": repack_every_step_ms,
                        "parity_max_abs_diff": max_abs_diff,
                        "parity_cos_sim": cos_sim,
                        "base_full_sdpa_ms": base_sdpa_ms,
                        "base_full_cudnn_ms": cudnn_ms,
                        "act_full_sdpa_ms": act_sdpa_ms,
                        "triton_full_fa_ms": triton_fa_ms,
                        "regime1_fused_qk_ms": reg1_ms,
                        "regime1_fused_cudnn_ms": fused_cudnn_ms,
                        "regime2_pooled_bg_ms": reg2_ms,
                        "gated_effective_step_ms": gated_eff_ms,
                        "speedup_vs_sdpa": base_sdpa_ms / gated_eff_ms,
                        "speedup_vs_cudnn_sdpa": (cudnn_ms / gated_eff_ms) if cudnn_ms is not None else None,
                        "speedup_vs_fused_cudnn": (fused_cudnn_ms / gated_eff_ms) if fused_cudnn_ms is not None else None,
                        "speedup_vs_act_sdpa": act_sdpa_ms / gated_eff_ms,
                        "speedup_vs_triton_fa": triton_fa_ms / gated_eff_ms,
                        "speedup_vs_regime1": reg1_ms / gated_eff_ms,
                        "speedup_repack_vs_sdpa": base_sdpa_ms / repack_every_step_ms,
                        "speedup_repack_vs_cudnn": (cudnn_ms / repack_every_step_ms) if cudnn_ms is not None else None,
                    }
                )
                st.release()

            del storage, snapshot_k, snapshot_v, q_check
            cache.clear()
            gc.collect()
            torch.cuda.empty_cache()

    if morphology_records:
        if not all(r["ptr_stable"] and r["extra_kv_bytes"] == 0 for r in morphology_records):
            raise RuntimeError("_CacheArena in-place invariant failed during H12 microbenchmark")
        if any(r["parity_cos_sim"] < 0.999 for r in morphology_records):
            raise RuntimeError("Pooled-BG Triton FA parity cosine similarity dropped below 0.999")

    prep_records = _run_prep_microbench_57(device, warmup_iters, bench_iters, _capture_and_bench)

    def _fmt_opt(val: float | None, digits: int = 2, suffix: str = "") -> str:
        return f"{val:.{digits}f}{suffix}" if val is not None else "-"

    summary = {
        "kind": "flux_spatial_microbench",
        "shard": "flux-spatial-microbench",
        "resolution": 1024,
        "formal": formal,
        "microbench_mode": mb_mode,
        "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "device_name": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "sdpa_backend": "FLASH_ATTENTION",
        "cudnn_supported": any(s.get("cudnn_supported") for s in shape_records),
        "num_layers": num_layers,
        "batch_size": b,
        "heads": h,
        "head_dim": d,
        "dtype": "bfloat16",
        "gate_threshold": H12_GATE_THRESHOLD,
        "max_active_ratio": H12_MAX_ACTIVE_RATIO,
        "shapes": shape_records,
        "fused_qk_op_bench": fused_qk_op_records,
        "fused_qk_parity": fused_qk_parity,
        "prep_bench": prep_records,
        "morphologies": morphology_records,
    }
    report_lines = [
        "# H12 FLUX Spatial Kernel & Co-Design Microbenchmark",
        "",
        f"- Device: `{summary['device_name']}` (`{summary['gpu_uuid']}`)",
        f"- Mode: `{mb_mode}` | Config: `{num_layers}` layers, `B={b}`, `H={h}`, `D={d}`, `BF16`, CUDA Graph, cuDNN=`{summary['cudnn_supported']}`",
        "",
        "## 1. 57-Layer Standalone Triton 3-in-1 Fused QK+RoPE+KV & Hopper cuDNN",
        "",
        "| Res | Layout | K | UnfusedOp(ms) | FusedOp(ms) | OpSpeedup | Act+cuDNN(ms) | Fused+cuDNN(ms) | vsAct(cuDNN) | Act+Flash(ms) | Fused+Flash(ms) | vsAct(Flash) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in fused_qk_op_records:
        report_lines.append(
            f"| {r['resolution']} | {r['layout']} | {r['k_aligned']} | "
            f"{r['unfused_qk_op_ms']:.2f} | {r['fused_qk_op_ms']:.2f} | {r['fused_qk_op_speedup']:.2f}x | "
            f"{_fmt_opt(r['act_full_cudnn_ms'], 2)} | {_fmt_opt(r['regime1_fused_cudnn_ms'], 2)} | "
            f"{_fmt_opt(r['combined_speedup_cudnn'], 2, 'x')} | {r['act_full_sdpa_ms']:.2f} | "
            f"{r['regime1_fused_qk_ms']:.2f} | {r['combined_speedup_flash']:.2f}x |"
        )
    report_lines.extend(
        [
            "",
            "### Numerical Parity (`verify_numerical_parity`)",
            "",
            "| Case | q_max_abs_diff | k_max_abs_diff | v_max_abs_diff |",
            "| --- | --- | --- | --- |",
        ]
    )
    for cname, pvals in fused_qk_parity.items():
        report_lines.append(
            f"| {cname} | {pvals['q_max_abs_diff']:.6g} | {pvals['k_max_abs_diff']:.6g} | {pvals['v_max_abs_diff']:.6g} |"
        )
    report_lines.extend(
        [
            "",
            "## 2. 57-Layer Shared Execution Plan (`1x`) vs Per-Layer Independent Prep (`57x`)",
            "",
            "| Res | K | Shared1xCG(ms) | PerLayer57x1GS_CG(ms) | 1GS_Speedup | PerLayer57x2GS_CG(ms) | 2GS_Speedup | SharedMaskCG(ms) | PerLayer2GSMaskCG(ms) | MaskCG_Speedup | SharedEager(ms) | PerLayer2GSEagerXfer(ms) | EagerXfer_Speedup |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for p in prep_records:
        report_lines.append(
            f"| {p['resolution']} | {p['k_tok']} | {p['shared_1x_cg_ms']:.3f} | "
            f"{p['per_layer_57x_1gs_cg_ms']:.3f} | {p['speedup_1gs_cg']:.2f}x | "
            f"{p['per_layer_57x_2gs_cg_ms']:.3f} | {p['speedup_2gs_cg']:.2f}x | "
            f"{p['shared_1x_mask_cg_ms']:.3f} | {p['per_layer_57x_2gs_mask_cg_ms']:.3f} | "
            f"{p['speedup_2gs_mask_cg']:.2f}x | {p['shared_1x_eager_ms']:.3f} | "
            f"{p['per_layer_57x_2gs_eager_transfer_ms']:.3f} | {p['speedup_2gs_eager_transfer']:.2f}x |"
        )
    if morphology_records:
        report_lines.extend(
            [
                "",
                "## 3. Spatial Morphology Gate Microbenchmark",
                "",
                f"- Gate: `ratio <= {H12_MAX_ACTIVE_RATIO}`, `active_2x2_tile_frac <= {H12_GATE_THRESHOLD}`, and `temporal_stationary`",
                "",
                "| Res | Layout | Morphology | TileFrac | Flip | Gate | SDPA(ms) | cuDNN(ms) | Act+SDPA(ms) | TritonFA(ms) | Reg1(ms) | FusedCuDNN(ms) | Reg2(ms) | Pack57(ms) | Repack1Step(ms) | GatedEff(ms) | vs SDPA | vs cuDNN | vs Act+SDPA | vs TriFA | PtrStable | CosSim |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for r in morphology_records:
            report_lines.append(
                f"| {r['resolution']} | {r['layout']} | {r['morphology']} | {r['active_2x2_tile_frac']:.3f} | "
                f"{r['bg_flip_rate']:.3f} | {'PASS' if r['gate_passed'] else 'FALLBACK'} | "
                f"{r['base_full_sdpa_ms']:.2f} | {_fmt_opt(r['base_full_cudnn_ms'], 2)} | "
                f"{r['act_full_sdpa_ms']:.2f} | {_fmt_opt(r['triton_full_fa_ms'], 2)} | "
                f"{r['regime1_fused_qk_ms']:.2f} | {_fmt_opt(r['regime1_fused_cudnn_ms'], 2)} | "
                f"{_fmt_opt(r['regime2_pooled_bg_ms'], 2)} | {r['pack_57layer_ms']:.2f} | "
                f"{r['repack_every_step_ms']:.2f} | {r['gated_effective_step_ms']:.2f} | "
                f"{r['speedup_vs_sdpa']:.2f}x | {_fmt_opt(r['speedup_vs_cudnn_sdpa'], 2, 'x')} | "
                f"{r['speedup_vs_act_sdpa']:.2f}x | {_fmt_opt(r['speedup_vs_triton_fa'], 2, 'x')} | "
                f"{'Y' if r['ptr_stable'] else 'N'} | {r['parity_cos_sim']:.5f} |"
            )
    (out / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return [], summary


def _summarize_e2e_shard(
    rows: list[dict[str, Any]],
    *,
    shard: str,
    side: int,
    split: str,
    formal: bool,
    arm_specs: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    dense_by_src = {
        str(r["source_id"]): r for r in rows if str(r.get("arm")) == "dense" and r.get("source_id")
    }
    base_by_layout: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for spec in arm_specs:
        if spec["arm"].startswith("base_k"):
            for r in rows:
                if r.get("arm") == spec["arm"] and r.get("source_id"):
                    base_by_layout[spec["layout"]][str(r["source_id"])] = r

    arm_summaries: list[dict[str, Any]] = []
    for spec in arm_specs:
        arm = spec["arm"]
        grp = [r for r in rows if r.get("arm") == arm]
        if not grp:
            continue
        walls = [float(r["request_wall_ms"]) for r in grp]
        denoises = [float(r["denoise_ms"]) for r in grp if r.get("denoise_ms") is not None]
        sparse_ms = [float(r["sparse_step_ms"]) for r in grp if r.get("sparse_step_ms") is not None]
        s1_ms = [float(r["stage1_steady_step_ms"]) for r in grp if r.get("stage1_steady_step_ms") is not None]
        s2_ms = [float(r["stage2_steady_step_ms"]) for r in grp if r.get("stage2_steady_step_ms") is not None]
        tile_fracs = [float(r["active_2x2_tile_frac"]) for r in grp if r.get("active_2x2_tile_frac") is not None]
        gate_vals = [bool(r["pooled_bg_gate_passed"]) for r in grp if r.get("pooled_bg_gate_passed") is not None]
        active_steps = [int(r["pooled_bg_active_steps"]) for r in grp if r.get("pooled_bg_active_steps") is not None]
        fb_steps = [int(r["pooled_bg_fallback_steps"]) for r in grp if r.get("pooled_bg_fallback_steps") is not None]
        s2_steps = [
            int(r["pooled_bg_stage2_full_kv_steps"])
            for r in grp
            if r.get("pooled_bg_stage2_full_kv_steps") is not None
        ]
        n_kv_effs = [int(r["pooled_bg_n_kv_eff"]) for r in grp if r.get("pooled_bg_n_kv_eff") is not None]
        allocs = [int(r["peak_allocated_bytes"]) for r in grp if r.get("peak_allocated_bytes") is not None]
        resvs = [int(r["peak_reserved_bytes"]) for r in grp if r.get("peak_reserved_bytes") is not None]

        dense_pairs = [
            (dense_by_src[str(r["source_id"])], r)
            for r in grp
            if str(r.get("source_id")) in dense_by_src
        ]
        spd_dense = (
            mean(float(d["request_wall_ms"]) for d, _ in dense_pairs)
            / mean(float(c["request_wall_ms"]) for _, c in dense_pairs)
            if dense_pairs and arm != "dense"
            else (1.0 if arm == "dense" else None)
        )
        base_map = base_by_layout.get(spec["layout"], {})
        base_pairs = [
            (base_map[str(r["source_id"])], r)
            for r in grp
            if str(r.get("source_id")) in base_map
        ]
        spd_base = (
            mean(float(b["request_wall_ms"]) for b, _ in base_pairs)
            / mean(float(c["request_wall_ms"]) for _, c in base_pairs)
            if base_pairs and not arm.startswith("base_k")
            else (1.0 if arm.startswith("base_k") else None)
        )
        backends = sorted({str(b) for r in grp for b in (r.get("actual_backends") or ())})
        residency_ok = all(bool(r.get("encoder_residency_ok", True)) for r in grp)

        arm_summaries.append(
            {
                "arm": arm,
                "layout": spec["layout"],
                "n": len(grp),
                "kernel_opt_mode": grp[0].get("kernel_opt_mode", "off"),
                "tile_align_k": bool(grp[0].get("tile_align_k", False)),
                "active_text_tokens": spec["active_text_tokens"],
                "expected_k": spec["expected_k"],
                "mean_wall_ms": _mean_or_none(walls),
                "median_wall_ms": _median_or_none(walls),
                "mean_denoise_ms": _mean_or_none(denoises),
                "median_denoise_ms": _median_or_none(denoises),
                "mean_sparse_step_ms": _mean_or_none(sparse_ms),
                "median_sparse_step_ms": _median_or_none(sparse_ms),
                "mean_stage1_steady_step_ms": _mean_or_none(s1_ms),
                "mean_stage2_steady_step_ms": _mean_or_none(s2_ms),
                "speedup_vs_dense_wall": spd_dense,
                "speedup_vs_base_wall": spd_base,
                "gate_pass_count": sum(1 for g in gate_vals if g),
                "gate_total_count": len(gate_vals),
                "gate_pass_rate": (sum(1 for g in gate_vals if g) / len(gate_vals)) if gate_vals else None,
                "mean_active_2x2_tile_frac": _mean_or_none(tile_fracs),
                "mean_pooled_bg_active_steps": _mean_or_none(active_steps),
                "mean_pooled_bg_fallback_steps": _mean_or_none(fb_steps),
                "mean_pooled_bg_stage2_full_kv_steps": _mean_or_none(s2_steps),
                "pooled_bg_n_kv_eff": n_kv_effs[0] if n_kv_effs else None,
                "peak_allocated_bytes_max": max(allocs) if allocs else None,
                "peak_reserved_bytes_max": max(resvs) if resvs else None,
                "actual_backends": backends,
                "encoder_residency_all_ok": residency_ok,
            }
        )

    summary = {
        "kind": "flux_spatial_e2e",
        "shard": shard,
        "resolution": side,
        "split": split,
        "formal": formal,
        "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "requests": len(rows),
        "arms": arm_summaries,
        "encoder_residency_all_ok": all(a["encoder_residency_all_ok"] for a in arm_summaries),
    }

    def fmt(val: float | int | None, digits: int = 2, suffix: str = "") -> str:
        if val is None:
            return "-"
        return f"{float(val):.{digits}f}{suffix}"

    lines = [
        f"# H12 FLUX Spatial E2E Report (`{shard}`)",
        "",
        f"- Resolution: `{side}px` | Split: `{split}` | Formal: `{formal}` | GPU: `{summary['gpu_uuid']}`",
        f"- Encoder residency invariant: `{'PASS' if summary['encoder_residency_all_ok'] else 'FAIL'}`",
        "",
        "| Arm | Layout | N | Mode | AlignK | Wall(ms) | Denoise(ms) | Sparse(ms) | Stage1(ms) | Stage2(ms) | vsDense | vsBase | GatePass | TileFrac | Pooled/FB/S2 | Alloc(GiB) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for a in arm_summaries:
        gate_str = f"{a['gate_pass_count']}/{a['gate_total_count']}" if a["gate_total_count"] else "-"
        steps_str = (
            f"{fmt(a['mean_pooled_bg_active_steps'], 1)}/"
            f"{fmt(a['mean_pooled_bg_fallback_steps'], 1)}/"
            f"{fmt(a['mean_pooled_bg_stage2_full_kv_steps'], 1)}"
            if a["kernel_opt_mode"] != "off"
            else "-"
        )
        alloc_gib = (a["peak_allocated_bytes_max"] / (1024.0 ** 3)) if a["peak_allocated_bytes_max"] else None
        lines.append(
            f"| {a['arm']} | {a['layout']} | {a['n']} | {a['kernel_opt_mode']} | "
            f"{'Y' if a['tile_align_k'] else 'N'} | {fmt(a['mean_wall_ms'], 1)} | "
            f"{fmt(a['mean_denoise_ms'], 1)} | {fmt(a['mean_sparse_step_ms'], 2)} | "
            f"{fmt(a['mean_stage1_steady_step_ms'], 2)} | {fmt(a['mean_stage2_steady_step_ms'], 2)} | "
            f"{fmt(a['speedup_vs_dense_wall'], 2, 'x')} | {fmt(a['speedup_vs_base_wall'], 2, 'x')} | "
            f"{gate_str} | {fmt(a['mean_active_2x2_tile_frac'], 3)} | {steps_str} | {fmt(alloc_gib, 2)} |"
        )
    return summary, "\n".join(lines) + "\n"


def select_h12_e2e_cases(
    cal: list[dict[str, Any]],
    test: list[dict[str, Any]],
    *,
    side: int,
    formal: bool,
) -> tuple[list[dict[str, Any]], str]:
    """Select H12 E2E evaluation cases honoring ACM MM minimal profiles and overrides."""
    if not formal:
        return list(cal), "cal3"

    indices_raw = os.environ.get("SPARSEEDIT_H12_CASE_INDICES", "").strip()
    if indices_raw:
        indices = [int(tok.strip()) for tok in indices_raw.split(",") if tok.strip()]
        if not indices:
            raise ValueError("SPARSEEDIT_H12_CASE_INDICES must contain at least one index")
        for idx in indices:
            if idx < 0 or idx >= len(test):
                raise ValueError(f"SPARSEEDIT_H12_CASE_INDICES index {idx} out of range [0, {len(test)})")
        return [test[idx] for idx in indices], "online_heldout"

    profile = os.environ.get("SPARSEEDIT_H12_COHORT_PROFILE", "").strip().lower()
    if profile not in ("", "stratified", "acmmm_minimal"):
        raise ValueError(f"Unsupported SPARSEEDIT_H12_COHORT_PROFILE: {profile!r}")

    if side == 1536:
        raw_1536 = os.environ.get("SPARSEEDIT_H12_1536_CASES", "").strip()
        n_1536 = int(raw_1536) if raw_1536 else (3 if profile == "acmmm_minimal" else 12)
        if profile == "acmmm_minimal":
            return select_acmmm_minimal_cases(test, side=1536, n=n_1536), "online_heldout"
        return select_stratified_cases(test, n_1536), "online_heldout"

    override = os.environ.get("SPARSEEDIT_H12_CASES", "").strip()
    if profile == "acmmm_minimal":
        n_cases = int(override) if override else 6
        return select_acmmm_minimal_cases(test, side=side, n=n_cases), "online_heldout"
    cases = select_stratified_cases(test, int(override)) if override else list(test)
    return cases, "online_heldout"


def run_flux_spatial_e2e(
    out: Path,
    model: Path,
    *,
    side: int,
    formal: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run real FLUX.1-Kontext-dev spatial kernel comparisons on 768, 1024, or 1536px."""
    from h2_runtime.flux_native import native_worker
    from h7_baselines import _common_worker_kwargs, _load_flux_cohort

    cal, independent, test = _load_flux_cohort(out, model)
    cases, split = select_h12_e2e_cases(cal, test, side=side, formal=formal)

    arm_specs = _build_h12_arm_specs(side)
    fixed_specs = [s for s in arm_specs if not s["online"]]
    online_specs = [s for s in arm_specs if s["online"]]
    common = _common_worker_kwargs()
    rows: list[dict[str, Any]] = []

    local_warm_case = next(
        (c for c in cal if c.get("category_slug") in ("color_alter", "material_alter")),
        cal[1] if len(cal) > 1 else cal[0],
    )
    global_warm_case = next(
        (c for c in independent if c.get("category_slug") == "style_change"),
        cal[0],
    )

    def _run_warmup(
        worker: Any,
        spec: dict[str, Any],
        warm_dir: Path,
        warm_case: dict[str, Any],
        *,
        force_profile: str | None = None,
    ) -> dict[str, Any]:
        warm_dir.mkdir(parents=True, exist_ok=True)
        prev_force = os.environ.get("SPARSEEDIT_TRACK_A_PAPER_FORCE_PROFILE")
        try:
            if force_profile is not None:
                os.environ["SPARSEEDIT_TRACK_A_PAPER_FORCE_PROFILE"] = force_profile
            elif "SPARSEEDIT_TRACK_A_PAPER_FORCE_PROFILE" in os.environ:
                os.environ.pop("SPARSEEDIT_TRACK_A_PAPER_FORCE_PROFILE", None)
            _, _, warm_meta = run_flux_case(
                worker,
                warm_dir,
                warm_case,
                side,
                0.2,
                spec["arm"],
                None,
                options_override=spec["options"],
                method_override=spec["method"],
                check_batched_graph=spec["check_batched_graph"],
            )
            return warm_meta
        finally:
            if prev_force is None:
                os.environ.pop("SPARSEEDIT_TRACK_A_PAPER_FORCE_PROFILE", None)
            else:
                os.environ["SPARSEEDIT_TRACK_A_PAPER_FORCE_PROFILE"] = prev_force

    def _run_spec_block(worker: Any, spec: dict[str, Any]) -> None:
        arm = spec["arm"]
        warm_dir = out / "warmup" / f"{side}_{arm}"
        if spec["online"]:
            seen_profiles: set[str] = set()
            for tag, wcase in (("local", local_warm_case), ("global", global_warm_case)):
                wmeta = _run_warmup(worker, spec, warm_dir / tag, wcase)
                prof = (wmeta.get("track_a_warmup_route") or {}).get("profile")
                if prof:
                    seen_profiles.add(str(prof))
            for missing_profile in ("aggressive", "conservative"):
                if missing_profile not in seen_profiles:
                    wcase = local_warm_case if missing_profile == "aggressive" else global_warm_case
                    _run_warmup(
                        worker,
                        spec,
                        warm_dir / f"force_{missing_profile}",
                        wcase,
                        force_profile=missing_profile,
                    )
        else:
            _run_warmup(worker, spec, warm_dir, cal[0])
        for case in cases:
            target = cell(out, side, split, 0.2, 0, case["case_tag"], arm)
            wall, timing, _ = run_flux_case(
                worker,
                target,
                case,
                side,
                0.2,
                arm,
                None,
                options_override=spec["options"],
                method_override=spec["method"],
                check_batched_graph=spec["check_batched_graph"],
            )
            rows.append(
                record(
                    target,
                    case=case,
                    side=side,
                    split=split,
                    ratio=0.2,
                    rep=0,
                    arm=arm,
                    wall=wall,
                    timing=timing,
                    out=out,
                )
            )

    if fixed_specs:
        with native_worker(model, **common) as worker:
            for spec in fixed_specs:
                _run_spec_block(worker, spec)

    if online_specs:
        with native_worker(model, paper_budget=True, paper_joint=True, **common) as worker:
            for spec in online_specs:
                _run_spec_block(worker, spec)

    shard = f"flux-spatial-{side}"
    summary, report_md = _summarize_e2e_shard(
        rows, shard=shard, side=side, split=split, formal=formal, arm_specs=arm_specs
    )
    (out / "report.md").write_text(report_md, encoding="utf-8")
    return rows, summary


def execute_h12(shard: str, out: Path, model: Path, formal: bool) -> str:
    """Execute one named H12 shard and persist requests.json, summary.json, and report.md."""
    if shard not in H12_SHARDS:
        raise ValueError(f"unsupported H12 shard: {shard}")
    out.mkdir(parents=True, exist_ok=True)
    check_no_foreign_cuda_process()

    if shard == "flux-spatial-microbench":
        rows, summary = _run_flux_spatial_microbench(out, formal)
    elif shard in ("flux-spatial-768", "flux-spatial-1024", "flux-spatial-1536"):
        side = int(shard.rsplit("-", 1)[-1])
        rows, summary = run_flux_spatial_e2e(out, model, side=side, formal=formal)
    else:
        raise ValueError(f"unsupported H12 shard: {shard}")

    write(out / "requests.json", rows)
    write(out / "summary.json", summary)
    check_no_foreign_cuda_process()
    return "PASS"
