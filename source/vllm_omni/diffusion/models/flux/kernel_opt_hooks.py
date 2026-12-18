# SPDX-License-Identifier: Apache-2.0
"""Self-contained Triton kernel optimization hooks for FLUX SparseEdit.

Modes (via config.sparseedit_kernel_opt_mode or SPARSEEDIT_KERNEL_OPT_MODE):
- ``off``: unmodified H1-H11 path
- ``fused_qk``: fused Q/K RMSNorm + interleaved RoPE + scatter KV write
- ``fused_qk_pooled_bg``: ``fused_qk`` + in-place 2x2 background KV pooling with +log(4) FA2
- ``two_stage_pooled_bg``: Stage 1 concentration-gated in-place 2x2 Pooled-BG FA2 -> Step 23 refresh -> Stage 2 Full-KV ``fused_qk``
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .triton_bg_pool_pack import triton_bg_pool_pack_single, triton_refresh_pooled_tiles_from_raw
from .triton_fused_qk_rope_scatter import fused_rmsnorm_rope_q, fused_rmsnorm_rope_scatter_kv
from .triton_pooled_fa import pooled_flash_attn

_VALID_MODES = frozenset({"off", "fused_qk", "fused_qk_pooled_bg", "two_stage_pooled_bg"})


def get_kernel_opt_mode(config: Any = None) -> str:
    if config is not None:
        cfg_mode = getattr(config, "sparseedit_kernel_opt_mode", "off")
        if cfg_mode and cfg_mode != "off":
            if cfg_mode not in _VALID_MODES:
                raise ValueError(f"Unsupported sparseedit_kernel_opt_mode: {cfg_mode!r}")
            return str(cfg_mode)
    ctrl_path = os.environ.get("SPARSEEDIT_KERNEL_OPT_CTRL", "").strip()
    if ctrl_path:
        p = Path(ctrl_path)
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            mode = str(data.get("mode", "off")).strip() or "off"
            if mode not in _VALID_MODES:
                raise ValueError(f"Unsupported kernel_opt mode in {ctrl_path}: {mode!r}")
            return mode
    mode = os.environ.get("SPARSEEDIT_KERNEL_OPT_MODE", "off").strip() or "off"
    if mode not in _VALID_MODES:
        raise ValueError(f"Unsupported SPARSEEDIT_KERNEL_OPT_MODE: {mode!r}")
    return mode


def get_tile_align_k(config: Any = None) -> bool:
    if config is not None and bool(getattr(config, "sparseedit_tile_align_k", False)):
        return True
    raw = os.environ.get("SPARSEEDIT_TILE_ALIGN_K", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def get_pooled_bg_gate_threshold(config: Any = None) -> float:
    raw = os.environ.get("SPARSEEDIT_POOLED_BG_GATE_THRESHOLD", "").strip()
    if raw:
        return float(raw)
    if config is not None:
        return float(getattr(config, "sparseedit_pooled_bg_gate_threshold", 0.45))
    return 0.45


def get_pooled_bg_max_active_ratio(config: Any = None) -> float:
    raw = os.environ.get("SPARSEEDIT_POOLED_BG_MAX_ACTIVE_RATIO", "").strip()
    if raw:
        return float(raw)
    if config is not None:
        return float(getattr(config, "sparseedit_pooled_bg_max_active_ratio", 0.25))
    return 0.25


def align_active_count(
    k: int,
    l_act: int,
    count: int,
    align: int = 64,
    max_k: int | None = None,
) -> int:
    """Snap N_q = l_act + k to the nearest multiple of ``align`` (>= align), clamped to [1, min(count, max_k)]."""
    upper = int(count) if max_k is None else max(1, min(int(count), int(max_k)))
    if align <= 1:
        return max(1, min(upper, int(k)))
    n_q = int(l_act) + int(k)
    aligned_nq = max(int(align), ((n_q + int(align) // 2) // int(align)) * int(align))
    aligned_k = aligned_nq - int(l_act)
    if max_k is not None and aligned_k > upper:
        floored_nq = ((int(l_act) + upper) // int(align)) * int(align)
        if floored_nq >= int(align) and floored_nq - int(l_act) >= 1:
            return floored_nq - int(l_act)
        return max(1, min(upper, int(k)))
    return max(1, min(upper, aligned_k))


@dataclass
class PooledBgSegmentState:
    """In-place _CacheArena 2x2 pooled background state for CUDA Graph compatibility.

    Partitions ``SpecializedKVCache`` layer buffers ``[B, N_full, H, D]`` in-place:
    - ``[0 : L_txt]``: text (``0..L_act-1`` updated on ``pad64``)
    - ``[L_txt : L_txt + 4*t_fine]``: ``fine_gen``
    - ``[L_txt + 4*t_fine : L_txt + 8*t_fine]``: ``fine_ref``
    - ``[L_txt + 8*t_fine : L_txt + 8*t_fine + t_pool]``: ``pool_gen`` (``pool_gen_off``)
    - ``[pool_gen_off + t_pool : N_kv_eff]``: ``pool_ref``
    - ``[N_kv_eff : N_kv_eff + 4*t_pool]``: ``pool_gen_raw`` (4 raw rows per pooled tile)
    """

    batch_size: int
    text_tokens: int
    generated_tokens: int
    grid_h: int
    grid_w: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype
    device: torch.device
    t_fine: int | None = None
    all_tile_4idx: torch.Tensor = field(init=False)
    fine_gen_idx: torch.Tensor = field(init=False)
    pool4_idx: torch.Tensor = field(init=False)
    gen_to_raw: torch.Tensor = field(init=False)
    scratch: torch.Tensor | None = field(default=None, init=False, repr=False)
    prepared: bool = False
    active: bool = False
    last_tile_frac: float | None = None
    pack_events: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.grid_h % 2 != 0 or self.grid_w % 2 != 0:
            raise ValueError(f"Expected even grid dimensions, got {(self.grid_h, self.grid_w)}")
        th = self.grid_h // 2
        tw = self.grid_w // 2
        t_total = th * tw
        if self.t_fine is None:
            self.t_fine = max(1, t_total // 3)
        elif self.t_fine > t_total:
            self.t_fine = max(1, t_total // 3)
        if self.t_fine < 0:
            raise ValueError(f"t_fine must be non-negative, got {self.t_fine}")

        self.t_pool = t_total - self.t_fine
        self.n_fine_img = 4 * self.t_fine
        self.n_fine = self.text_tokens + 2 * self.n_fine_img
        self.pool_gen_off = self.n_fine
        self.pool_ref_off = self.pool_gen_off + self.t_pool
        self.n_kv_eff = self.pool_ref_off + self.t_pool
        self.pool_raw_off = self.n_kv_eff
        self.n_arena_used = self.n_kv_eff + 4 * self.t_pool
        self.n_full = self.text_tokens + 2 * self.generated_tokens

        if self.n_arena_used > self.n_full:
            raise AssertionError(
                f"In-place arena overflow: n_kv_eff({self.n_kv_eff}) + 4*t_pool({4 * self.t_pool}) = "
                f"{self.n_arena_used} > N_full({self.n_full})"
            )

        rows = torch.arange(th, device=self.device, dtype=torch.long) * 2
        cols = torch.arange(tw, device=self.device, dtype=torch.long) * 2
        rr, cc = torch.meshgrid(rows, cols, indexing="ij")
        i0 = rr * self.grid_w + cc
        i1 = i0 + 1
        i2 = i0 + self.grid_w
        i3 = i2 + 1
        self.all_tile_4idx = torch.stack([i0, i1, i2, i3], dim=-1).reshape(t_total, 4).contiguous()

        self.fine_gen_idx = torch.empty((self.n_fine_img,), dtype=torch.long, device=self.device)
        self.pool4_idx = torch.empty((self.t_pool, 4), dtype=torch.long, device=self.device)
        self.gen_to_raw = torch.empty((self.generated_tokens,), dtype=torch.int32, device=self.device)

    @property
    def th(self) -> int:
        return self.grid_h // 2

    @property
    def tw(self) -> int:
        return self.grid_w // 2

    @property
    def t_total(self) -> int:
        return self.th * self.tw

    def compute_active_2x2_tile_frac(self, indices: torch.Tensor) -> float:
        with torch.no_grad():
            hits_img = torch.zeros((self.generated_tokens,), dtype=torch.float32, device=self.device)
            hits_img.index_fill_(0, indices.reshape(-1).to(device=self.device, dtype=torch.long), 1.0)
            hits_tile = hits_img.view(self.th, 2, self.tw, 2).sum(dim=(1, 3))
            frac = float((hits_tile > 0).float().mean().item())
            self.last_tile_frac = frac
            return frac

    def _ensure_scratch(self) -> torch.Tensor:
        shape = (self.batch_size, self.n_full, self.num_kv_heads, self.head_dim)
        if (
            self.scratch is None
            or self.scratch.shape != shape
            or self.scratch.dtype != self.dtype
            or self.scratch.device != self.device
        ):
            self.scratch = torch.empty(shape, dtype=self.dtype, device=self.device)
        return self.scratch

    def prepare_segment_inplace(
        self,
        cache: Any,
        *,
        indices: torch.Tensor,
        priority: torch.Tensor | None,
        layer_keys: list[tuple[str, int]],
    ) -> float:
        """Select fine/pooled tiles outside graph and pack all layers in-place via 1 shared scratch pair."""
        dev = self.device
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()

        with torch.no_grad():
            hits_img = torch.zeros((self.generated_tokens,), dtype=torch.float32, device=dev)
            hits_img.index_fill_(0, indices.reshape(-1).to(device=dev, dtype=torch.long), 1.0)
            hits_tile = hits_img.view(self.th, 2, self.tw, 2).sum(dim=(1, 3))
            self.last_tile_frac = float((hits_tile > 0).float().mean().item())
            halo_tile = F.avg_pool2d(
                hits_tile.unsqueeze(0).unsqueeze(0), kernel_size=3, stride=1, padding=1
            )[0, 0]
            if priority is not None:
                p_flat = priority.reshape(-1).to(device=dev, dtype=torch.float32)
                p_span = (p_flat.max() - p_flat.min()).clamp_min(1e-6)
                p_norm = (p_flat - p_flat.min()) / p_span
                p_tile = p_norm.view(self.th, 2, self.tw, 2).amax(dim=(1, 3))
            else:
                p_tile = torch.zeros_like(hits_tile)
            tile_score = hits_tile * 1000.0 + halo_tile * 10.0 + p_tile

            top_tiles = torch.topk(tile_score.reshape(-1), k=self.t_fine).indices
            fine_tiles = torch.sort(top_tiles).values
            is_fine = torch.zeros((self.t_total,), dtype=torch.bool, device=dev)
            is_fine[fine_tiles] = True
            pool_tiles = torch.nonzero(~is_fine, as_tuple=False).reshape(-1)

            new_fine = torch.sort(self.all_tile_4idx[fine_tiles].reshape(-1)).values
            new_pool4 = self.all_tile_4idx[pool_tiles]
            self.fine_gen_idx.copy_(new_fine)
            self.pool4_idx.copy_(new_pool4)

            if self.n_fine_img > 0:
                fine_offsets = torch.arange(
                    self.text_tokens,
                    self.text_tokens + self.n_fine_img,
                    device=dev,
                    dtype=torch.int32,
                )
                self.gen_to_raw.index_copy_(0, new_fine, fine_offsets)
            if self.t_pool > 0:
                raw_offsets = torch.arange(
                    self.pool_raw_off,
                    self.n_arena_used,
                    device=dev,
                    dtype=torch.int32,
                )
                self.gen_to_raw.index_copy_(0, new_pool4.reshape(-1), raw_offsets)

            scratch = self._ensure_scratch()
            scratch_view = scratch[:, : self.n_arena_used]

            for key in layer_keys:
                stream, layer_index = key
                storage = cache.require_layer(stream, layer_index)
                triton_bg_pool_pack_single(
                    storage.key,
                    self.fine_gen_idx,
                    self.pool4_idx,
                    l_txt=cache.text_token_count,
                    n_img=cache.generated_token_count,
                    out=scratch_view,
                    pack_pool_gen_raw=True,
                )
                storage.key[:, : self.n_arena_used].copy_(scratch_view)
                triton_bg_pool_pack_single(
                    storage.value,
                    self.fine_gen_idx,
                    self.pool4_idx,
                    l_txt=cache.text_token_count,
                    n_img=cache.generated_token_count,
                    out=scratch_view,
                    pack_pool_gen_raw=True,
                )
                storage.value[:, : self.n_arena_used].copy_(scratch_view)

            self.prepared = True
            self.active = True

        end_ev.record()
        end_ev.synchronize()
        ms = float(start_ev.elapsed_time(end_ev))
        self.pack_events.append(ms)
        return ms

    def release(self) -> None:
        self.scratch = None
        self.prepared = False
        self.active = False


def ensure_pooled_bg_state(
    cache: Any,
    *,
    grid_h: int,
    grid_w: int,
    t_fine: int | None = None,
) -> PooledBgSegmentState:
    state: PooledBgSegmentState | None = getattr(cache, "_pooled_bg_state", None)
    if state is None:
        state = PooledBgSegmentState(
            batch_size=int(cache.batch_size),
            text_tokens=int(cache.text_token_count),
            generated_tokens=int(cache.generated_token_count),
            grid_h=int(grid_h),
            grid_w=int(grid_w),
            num_kv_heads=int(cache.num_kv_heads),
            head_dim=int(cache.head_dim),
            dtype=cache.dtype,
            device=cache.device,
            t_fine=t_fine,
        )
        cache._pooled_bg_state = state
    return state


def reset_pooled_bg_state(cache: Any) -> None:
    if cache is None:
        return
    state: PooledBgSegmentState | None = getattr(cache, "_pooled_bg_state", None)
    if state is not None:
        state.active = False


def ensure_pooled_bg_segment_inplace(
    cache: Any,
    *,
    indices: torch.Tensor,
    priority: torch.Tensor | None,
    grid_h: int,
    grid_w: int,
    layer_keys: list[tuple[str, int]],
    t_fine: int | None = None,
) -> float:
    state = ensure_pooled_bg_state(cache, grid_h=grid_h, grid_w=grid_w, t_fine=t_fine)
    return state.prepare_segment_inplace(
        cache, indices=indices, priority=priority, layer_keys=layer_keys
    )


def _eps(norm_module: Any) -> float:
    val = getattr(norm_module, "variance_epsilon", getattr(norm_module, "eps", 1e-6))
    return float(val)


def _squeeze_cos_sin(cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if cos.ndim == 3 and cos.shape[0] == 1:
        cos = cos[0]
    if sin.ndim == 3 and sin.shape[0] == 1:
        sin = sin[0]
    return cos, sin


def kernel_opt_eligible(
    *,
    mode: str,
    context: Any,
    direct: str,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    attention_mask: torch.Tensor | None,
) -> bool:
    if mode not in ("fused_qk", "fused_qk_pooled_bg", "two_stage_pooled_bg"):
        return False
    if direct != "off" or attention_mask is not None or image_rotary_emb is None:
        return False
    cache = getattr(context, "specialized_cache", None)
    if cache is None or getattr(cache, "mode", None) != "rotated":
        return False
    if getattr(context, "kv_action", None) != "update_active":
        return False
    if getattr(context, "freeze_text", False) or getattr(context, "contiguous_slice_commit", False):
        return False
    if getattr(context, "full_rotary_emb", None) is None:
        return False
    if getattr(cache, "attend_sparse", None) is not None:
        return False
    return True


def run_fused_qk_attention(
    *,
    mode: str,
    attn_module: Any,
    q_img: torch.Tensor,
    k_img: torch.Tensor,
    v_img: torch.Tensor,
    q_txt: torch.Tensor | None,
    k_txt: torch.Tensor | None,
    v_txt: torch.Tensor | None,
    hidden_states: torch.Tensor,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
    context: Any,
) -> torch.Tensor:
    """Execute fused QK RMSNorm+RoPE+scatter KV update and attention."""
    cache = context.specialized_cache
    stream, layer_index = context.resolve_layer()
    storage = cache.require_layer(stream, layer_index)

    pooled_state: PooledBgSegmentState | None = getattr(cache, "_pooled_bg_state", None)
    use_pooled = (
        mode in ("fused_qk_pooled_bg", "two_stage_pooled_bg")
        and pooled_state is not None
        and pooled_state.active
    )
    row_map = pooled_state.gen_to_raw if use_pooled else None
    row_map_base = int(cache.text_token_count)

    K = int(context.image_indices.numel()) if q_txt is not None else int(context.image_indices.shape[1])
    if getattr(context, "layer_fusion", False) and getattr(context, "layer_positions", False) and context.layer_kv_positions is not None:
        positions = context.layer_kv_positions.reshape(-1)
    else:
        positions = context.image_indices.to(device=q_img.device, dtype=torch.long).reshape(-1) + int(
            cache.text_token_count
        )

    q_cos, q_sin = _squeeze_cos_sin(*image_rotary_emb)

    if attn_module.added_kv_proj_dim is not None:
        assert q_txt is not None and k_txt is not None and v_txt is not None
        L_act = int(q_txt.shape[1])
        B, _, H, D = q_img.shape
        if int(q_cos.shape[0]) != L_act + K:
            raise ValueError(
                f"Expected query rotary length {L_act + K}, got {q_cos.shape[0]}"
            )
        cos_txt, sin_txt = q_cos[:L_act], q_sin[:L_act]
        cos_img, sin_img = q_cos[L_act:], q_sin[L_act:]

        query = torch.empty((B, L_act + K, H, D), dtype=q_img.dtype, device=q_img.device)
        fused_rmsnorm_rope_q(
            q_txt,
            attn_module.norm_added_q.weight,
            _eps(attn_module.norm_added_q),
            cos_txt,
            sin_txt,
            out=query[:, :L_act],
        )
        fused_rmsnorm_rope_q(
            q_img,
            attn_module.norm_q.weight,
            _eps(attn_module.norm_q),
            cos_img,
            sin_img,
            out=query[:, L_act:],
        )
        fused_rmsnorm_rope_scatter_kv(
            k_txt,
            v_txt,
            attn_module.norm_added_k.weight,
            _eps(attn_module.norm_added_k),
            cos_txt,
            sin_txt,
            storage.key,
            storage.value,
            row_idx=None,
            active_start=0,
        )
        fused_rmsnorm_rope_scatter_kv(
            k_img,
            v_img,
            attn_module.norm_k.weight,
            _eps(attn_module.norm_k),
            cos_img,
            sin_img,
            storage.key,
            storage.value,
            row_idx=positions,
            active_start=0,
            row_map=row_map,
            row_map_base=row_map_base,
        )
    else:
        L_act = int(hidden_states.shape[1]) - K
        if L_act <= 0:
            raise ValueError(f"Expected positive text prefix L_act, got {L_act}")
        query = fused_rmsnorm_rope_q(
            q_img,
            attn_module.norm_q.weight,
            _eps(attn_module.norm_q),
            q_cos,
            q_sin,
        )
        fused_rmsnorm_rope_scatter_kv(
            k_img,
            v_img,
            attn_module.norm_k.weight,
            _eps(attn_module.norm_k),
            q_cos,
            q_sin,
            storage.key,
            storage.value,
            row_idx=positions,
            active_start=L_act,
            row_map=row_map,
            row_map_base=row_map_base,
        )

    storage.writes += 1
    cache.record_submission(K, backend="triton_fused_qk_rope_scatter", text=True)

    if use_pooled:
        assert pooled_state is not None
        triton_refresh_pooled_tiles_from_raw(
            storage.key,
            storage.value,
            pool_gen_off=pooled_state.pool_gen_off,
            pool_raw_off=pooled_state.pool_raw_off,
            n_pool=pooled_state.t_pool,
        )
        cache.backends.add("triton_pooled_bg_fa")
        return pooled_flash_attn(
            query,
            storage.key[:, : pooled_state.n_kv_eff],
            storage.value[:, : pooled_state.n_kv_eff],
            n_fine=pooled_state.n_fine,
            layout="bshd",
        )

    return attn_module.attn(query, storage.key, storage.value, None)
