# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Per-layer vs layer-shared Top-K sparse attention ablation (D1) for FLUX."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm_omni.diffusion.models.flux.acceleration import (
    FluxKontextAccelerationConfig,
    FluxSparseKVCache,
    FluxStream,
    gather_ids,
    gather_tokens,
    scatter_tokens_,
    with_acceleration_context,
)
from vllm_omni.diffusion.models.flux.paper_selector import (
    paper_local_weight,
    select_paper_tokens,
)

PER_LAYER_MODES: tuple[str, ...] = (
    "layer_shared",
    "per_layer_raw",
    "per_layer_annealed",
)


def select_per_layer_tokens(
    current: torch.Tensor,
    previous: torch.Tensor,
    *,
    active_count: int,
    mode: str,
    step: int = 8,
    warmup_steps: int = 8,
    num_steps: int = 28,
    flow_time: float | None = None,
    warmup_flow_time: float | None = None,
    grid_height: int | None = None,
    grid_width: int | None = None,
    token_age: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select ``active_count`` ascending token indices according to D1 mode.

    Returns ``(sorted_indices, scores)`` where ``sorted_indices`` has shape
    ``[batch, active_count]`` on ``current.device``.
    """
    if mode not in PER_LAYER_MODES:
        raise ValueError(f"unsupported per-layer Top-K mode: {mode!r}")
    if current.shape != previous.shape or current.ndim != 3:
        raise ValueError("current and previous must have matching 3D shapes [B, N, D]")
    batch, count, _channels = current.shape
    k = int(active_count)
    if not 1 <= k <= count:
        raise ValueError(f"active_count={k} out of range [1, {count}]")

    if mode == "per_layer_raw":
        diff = current.to(torch.float32) - previous.to(torch.float32)
        raw = torch.linalg.vector_norm(diff, dim=-1)
        order = torch.argsort(-raw, dim=1, stable=True)
        selected = torch.sort(order[:, :k], dim=1, stable=True).values
        return selected, raw

    if grid_height is None or grid_width is None:
        side = math.isqrt(count)
        if side * side != count:
            raise ValueError(f"cannot infer square grid for {count} tokens; pass grid_height/width")
        grid_height = grid_width = side

    age = (
        torch.zeros((batch, count), dtype=torch.int64, device=current.device)
        if token_age is None
        else token_age
    )
    if flow_time is None or warmup_flow_time is None:
        warmup_t = max(1e-6, float(num_steps - warmup_steps) / float(max(1, num_steps)))
        flow_t = min(warmup_t, max(0.0, float(num_steps - step) / float(max(1, num_steps))))
    else:
        warmup_t = float(warmup_flow_time)
        flow_t = float(flow_time)
    weight = paper_local_weight(
        "forward",
        flow_time=flow_t,
        warmup_flow_time=warmup_t,
    )
    _mask, priority, sorted_indices = select_paper_tokens(
        current,
        previous,
        age,
        k,
        grid_height,
        grid_width,
        local_weight=weight,
    )
    return sorted_indices, priority


@dataclass
class FluxPerLayerTopKState:
    """Mutable per-request state passed to FLUX transformer blocks for D1."""

    mode: str
    kv_cache: FluxSparseKVCache
    generated_token_count: int
    reference_token_count: int
    active_count: int
    grid_height: int
    grid_width: int
    num_dual_layers: int
    num_single_layers: int
    num_steps: int = 28
    warmup_steps: int = 8
    kv_action: str = "store_full"
    full_img_ids: torch.Tensor | None = None
    full_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None
    text_token_count: int = 0
    text_positions: torch.Tensor | None = None
    image_indices: torch.Tensor | None = None
    step_index: int = 0
    flow_time: float | None = None
    warmup_flow_time: float | None = None
    record_jaccard: bool = True
    external_step_indices: dict[tuple[FluxStream, int], torch.Tensor] | None = None
    current_layer: tuple[FluxStream, int] | None = None
    prev_hidden: dict[tuple[FluxStream, int], torch.Tensor] = field(default_factory=dict)
    prev_delta: dict[tuple[FluxStream, int], torch.Tensor] = field(default_factory=dict)
    layer_age: torch.Tensor | None = None
    _layer_masks_prev_step: torch.Tensor | None = None
    _step_has_prev_layer: list[bool] = field(default_factory=list)
    _prev_layer_mask: torch.Tensor | None = None
    _has_prev_layer: bool = False
    _scratch_mask: torch.Tensor | None = None
    _layer_jacc_sum: torch.Tensor | None = None
    _step_jacc_sum: torch.Tensor | None = None
    _layer_jacc_count: int = 0
    _step_jacc_count: int = 0

    @property
    def full_image_token_count(self) -> int:
        return self.generated_token_count + self.reference_token_count

    @property
    def num_layers(self) -> int:
        return self.num_dual_layers + self.num_single_layers

    @property
    def needs_per_layer_residual_stream(self) -> bool:
        return self.mode in {"per_layer_raw", "per_layer_annealed"}

    def linear_layer_index(self, stream: FluxStream, layer_index: int) -> int:
        return layer_index if stream == "dual" else self.num_dual_layers + layer_index

    def set_layer(self, stream: FluxStream, layer_index: int) -> None:
        self.current_layer = (stream, layer_index)

    def resolve_layer(self) -> tuple[FluxStream, int]:
        if self.current_layer is None:
            raise RuntimeError("FluxPerLayerTopKState used outside a layer context")
        return self.current_layer

    def begin_step(
        self,
        step_index: int,
        *,
        kv_action: str,
        flow_time: float | None = None,
        warmup_flow_time: float | None = None,
    ) -> None:
        self.step_index = int(step_index)
        self.kv_action = kv_action
        self.flow_time = flow_time
        self.warmup_flow_time = warmup_flow_time
        self._has_prev_layer = False
        if kv_action == "store_full" and self.layer_age is not None:
            self.layer_age.zero_()

    def ensure_device_buffers(self, *, batch: int, device: torch.device) -> None:
        n_layers = self.num_layers
        n_tok = self.generated_token_count
        if self.mode == "per_layer_annealed" and self.layer_age is None:
            self.layer_age = torch.zeros((n_layers, batch, n_tok), dtype=torch.int64, device=device)
        if not self.record_jaccard:
            return
        if self._layer_masks_prev_step is None:
            self._layer_masks_prev_step = torch.zeros(
                (n_layers, batch, n_tok), dtype=torch.bool, device=device
            )
            self._step_has_prev_layer = [False] * n_layers
            self._prev_layer_mask = torch.zeros((batch, n_tok), dtype=torch.bool, device=device)
            self._scratch_mask = torch.zeros((batch, n_tok), dtype=torch.bool, device=device)
            self._layer_jacc_sum = torch.zeros((), dtype=torch.float32, device=device)
            self._step_jacc_sum = torch.zeros((), dtype=torch.float32, device=device)

    def _record_mask_overlap(self, linear_idx: int, mask: torch.Tensor) -> None:
        if not self.record_jaccard or self._layer_masks_prev_step is None:
            return
        if self._has_prev_layer and self._prev_layer_mask is not None and self._layer_jacc_sum is not None:
            inter = (mask & self._prev_layer_mask).sum().to(torch.float32)
            union = (mask | self._prev_layer_mask).sum().to(torch.float32).clamp_min(1.0)
            self._layer_jacc_sum.add_(inter / union)
            self._layer_jacc_count += 1
        assert self._prev_layer_mask is not None
        self._prev_layer_mask.copy_(mask)
        self._has_prev_layer = True

        if self._step_has_prev_layer[linear_idx] and self._step_jacc_sum is not None:
            prev_m = self._layer_masks_prev_step[linear_idx]
            inter_s = (mask & prev_m).sum().to(torch.float32)
            union_s = (mask | prev_m).sum().to(torch.float32).clamp_min(1.0)
            self._step_jacc_sum.add_(inter_s / union_s)
            self._step_jacc_count += 1
        self._layer_masks_prev_step[linear_idx].copy_(mask)
        self._step_has_prev_layer[linear_idx] = True

    def record_shared_step_indices(self, shared_indices: torch.Tensor) -> None:
        if not self.record_jaccard or self.num_layers <= 0:
            return
        self.ensure_device_buffers(batch=shared_indices.shape[0], device=shared_indices.device)
        assert self._scratch_mask is not None
        self._scratch_mask.zero_()
        self._scratch_mask.scatter_(1, shared_indices, True)
        for linear_idx in range(self.num_layers):
            self._record_mask_overlap(linear_idx, self._scratch_mask)

    def select_layer_indices(
        self, stream: FluxStream, layer_index: int, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        key = (stream, layer_index)
        linear_idx = self.linear_layer_index(stream, layer_index)
        self.ensure_device_buffers(batch=hidden_states.shape[0], device=hidden_states.device)
        if self.external_step_indices is not None and key in self.external_step_indices:
            return self.external_step_indices[key]

        previous = self.prev_hidden.get(key)
        if previous is None:
            raise RuntimeError(f"missing previous hidden state for {key}")
        age = self.layer_age[linear_idx] if self.layer_age is not None else None
        indices, _scores = select_per_layer_tokens(
            hidden_states,
            previous,
            active_count=self.active_count,
            mode=self.mode,
            step=self.step_index,
            warmup_steps=self.warmup_steps,
            num_steps=self.num_steps,
            flow_time=self.flow_time,
            warmup_flow_time=self.warmup_flow_time,
            grid_height=self.grid_height,
            grid_width=self.grid_width,
            token_age=age,
        )
        if self.external_step_indices is not None:
            self.external_step_indices[key] = indices

        if self._scratch_mask is not None or self.layer_age is not None:
            mask = (
                self._scratch_mask
                if self._scratch_mask is not None
                else torch.zeros(
                    (hidden_states.shape[0], self.generated_token_count),
                    dtype=torch.bool,
                    device=hidden_states.device,
                )
            )
            mask.zero_()
            mask.scatter_(1, indices, True)
            if self.layer_age is not None:
                self.layer_age[linear_idx].add_(1)
                self.layer_age[linear_idx].masked_fill_(mask, 0)
            self._record_mask_overlap(linear_idx, mask)
        return indices

    def store_input_hidden(
        self, stream: FluxStream, layer_index: int, hidden_states: torch.Tensor
    ) -> None:
        key = (stream, layer_index)
        buf = self.prev_hidden.get(key)
        if buf is None or buf.shape != hidden_states.shape or buf.dtype != hidden_states.dtype:
            self.prev_hidden[key] = hidden_states.detach().contiguous().clone()
        else:
            buf.copy_(hidden_states.detach())

    def store_delta(self, stream: FluxStream, layer_index: int, delta: torch.Tensor) -> None:
        key = (stream, layer_index)
        buf = self.prev_delta.get(key)
        if buf is None or buf.shape != delta.shape or buf.dtype != delta.dtype:
            self.prev_delta[key] = delta.detach().contiguous().clone()
        else:
            buf.copy_(delta.detach())

    def update_and_get_delta(
        self,
        stream: FluxStream,
        layer_index: int,
        indices: torch.Tensor,
        active_delta: torch.Tensor,
    ) -> torch.Tensor:
        key = (stream, layer_index)
        layer_delta = self.prev_delta.get(key)
        if layer_delta is None:
            raise RuntimeError(f"missing cached delta for {key}")
        scatter_tokens_(layer_delta, indices, active_delta.detach().to(layer_delta.dtype))
        return layer_delta

    def set_text_rows(self, text_tokens: int, device: torch.device) -> None:
        if self.text_positions is None or self.text_token_count != text_tokens or self.text_positions.device != device:
            self.text_token_count = int(text_tokens)
            self.text_positions = torch.arange(text_tokens, device=device, dtype=torch.long)

    def query_rotary(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.full_rotary_emb is None or self.image_indices is None or self.text_positions is None:
            raise RuntimeError("FluxPerLayerTopKState rotary metadata is incomplete")
        cos_full, sin_full = self.full_rotary_emb
        idx = self.image_indices[0].to(device=cos_full.device, dtype=torch.long)
        sel = torch.cat((self.text_positions.to(cos_full.device), self.text_token_count + idx), dim=0)
        return cos_full.index_select(-2, sel), sin_full.index_select(-2, sel)

    def jaccard_summary(self) -> dict[str, Any]:
        layer_mean = (
            float(self._layer_jacc_sum.item()) / self._layer_jacc_count
            if self._layer_jacc_count and self._layer_jacc_sum is not None
            else (1.0 if self.mode == "layer_shared" else None)
        )
        step_mean = (
            float(self._step_jacc_sum.item()) / self._step_jacc_count
            if self._step_jacc_count and self._step_jacc_sum is not None
            else None
        )
        return {
            "mode": self.mode,
            "layer_to_layer_mean": layer_mean,
            "step_to_step_mean": step_mean,
            "layer_pairs": self._layer_jacc_count,
            "step_pairs": self._step_jacc_count,
        }

    def reset(self) -> None:
        self.kv_cache.layers.clear()
        self.prev_hidden.clear()
        self.prev_delta.clear()
        self.full_rotary_emb = None
        self.image_indices = None
        self.text_positions = None
        self.layer_age = None
        self._layer_masks_prev_step = None
        self._prev_layer_mask = None
        self._scratch_mask = None


def resolve_perlayer_image_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None,
    context: FluxPerLayerTopKState,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Store full pre-RoPE K/V on dense steps or update active tokens on sparse steps."""
    stream, layer_index = context.resolve_layer()
    if encoder_hidden_states is None:
        expected_image_tokens = (
            context.full_image_token_count
            if context.kv_action == "store_full"
            else context.image_indices.shape[1]
        )
        text_tokens = hidden_states.shape[1] - expected_image_tokens
        if text_tokens < 0:
            raise ValueError("FLUX per-layer single-stream image token count exceeds sequence length")
        text_key, image_key = key[:, :text_tokens], key[:, text_tokens:]
        text_value, image_value = value[:, :text_tokens], value[:, text_tokens:]
    else:
        text_key = text_value = None
        image_key, image_value = key, value

    if context.kv_action == "store_full":
        if image_key.shape[1] != context.full_image_token_count:
            raise ValueError(
                f"per-layer dense step expected {context.full_image_token_count} image tokens, got {image_key.shape[1]}"
            )
        context.kv_cache.store_full(stream, layer_index, image_key, image_value)
        full_image_key, full_image_value = image_key, image_value
    else:
        if context.image_indices is None:
            raise RuntimeError("missing image_indices on sparse per-layer step")
        full_image_key, full_image_value = context.kv_cache.update_active(
            stream,
            layer_index,
            image_key,
            image_value,
            context.image_indices,
        )

    if text_key is None:
        return full_image_key, full_image_value
    return torch.cat([text_key, full_image_key], dim=1), torch.cat([text_value, full_image_value], dim=1)


def _block_kwargs_for_layer(
    joint_attention_kwargs: dict[str, Any] | None,
    *,
    stream: FluxStream,
    layer_index: int,
    state: FluxPerLayerTopKState,
) -> dict[str, Any]:
    state.set_layer(stream, layer_index)
    return joint_attention_kwargs or {}


def forward_per_layer_blocks(
    model: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    joint_attention_kwargs: dict[str, Any] | None,
    state: FluxPerLayerTopKState,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute FLUX dual + single transformer blocks under FluxPerLayerTopKState."""
    gen_tokens = state.generated_token_count
    if state.kv_action == "store_full":
        capture_history = state.needs_per_layer_residual_stream
        for idx, block in enumerate(model.transformer_blocks):
            h_in_gen = hidden_states[:, :gen_tokens] if capture_history else None
            if capture_history and h_in_gen is not None:
                state.store_input_hidden("dual", idx, h_in_gen)
            kwargs = _block_kwargs_for_layer(
                joint_attention_kwargs, stream="dual", layer_index=idx, state=state
            )
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=kwargs,
            )
            if capture_history and h_in_gen is not None:
                state.store_delta("dual", idx, hidden_states[:, :gen_tokens] - h_in_gen)
        for idx, block in enumerate(model.single_transformer_blocks):
            h_in_gen = hidden_states[:, :gen_tokens] if capture_history else None
            if capture_history and h_in_gen is not None:
                state.store_input_hidden("single", idx, h_in_gen)
            kwargs = _block_kwargs_for_layer(
                joint_attention_kwargs, stream="single", layer_index=idx, state=state
            )
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=kwargs,
            )
            if capture_history and h_in_gen is not None:
                state.store_delta("single", idx, hidden_states[:, :gen_tokens] - h_in_gen)
        return encoder_hidden_states, hidden_states

    if not state.needs_per_layer_residual_stream:
        for idx, block in enumerate(model.transformer_blocks):
            kwargs = _block_kwargs_for_layer(
                joint_attention_kwargs, stream="dual", layer_index=idx, state=state
            )
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=kwargs,
            )
        for idx, block in enumerate(model.single_transformer_blocks):
            kwargs = _block_kwargs_for_layer(
                joint_attention_kwargs, stream="single", layer_index=idx, state=state
            )
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=kwargs,
            )
        return encoder_hidden_states, hidden_states

    for stream_name, blocks in (
        ("dual", model.transformer_blocks),
        ("single", model.single_transformer_blocks),
    ):
        for idx, block in enumerate(blocks):
            indices = state.select_layer_indices(stream_name, idx, hidden_states)
            active_in = gather_tokens(hidden_states, indices)
            state.store_input_hidden(stream_name, idx, hidden_states)
            state.image_indices = indices
            kwargs = _block_kwargs_for_layer(
                joint_attention_kwargs, stream=stream_name, layer_index=idx, state=state
            )
            encoder_hidden_states, active_out = block(
                hidden_states=active_in,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb=None,
                joint_attention_kwargs=kwargs,
            )
            layer_delta = state.update_and_get_delta(stream_name, idx, indices, active_out - active_in)
            hidden_states = hidden_states + layer_delta
    return encoder_hidden_states, hidden_states


def _infer_grid(height: int, width: int, pipeline: Any, count: int) -> tuple[int, int]:
    scale = int(getattr(pipeline, "vae_scale_factor", 8)) * 2
    grid_h = int(height) // scale
    grid_w = int(width) // scale
    if grid_h * grid_w == count:
        return grid_h, grid_w
    side = math.isqrt(count)
    if side * side == count:
        return side, side
    raise ValueError(f"cannot resolve generated token grid for count={count}, size=({height}, {width})")


def _branch_predict(
    pipeline: Any,
    *,
    model_input: torch.Tensor,
    timestep: torch.Tensor,
    guidance: torch.Tensor | None,
    pooled_projections: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    text_ids: torch.Tensor,
    img_ids: torch.Tensor,
    state: FluxPerLayerTopKState,
    step_index: int,
) -> torch.Tensor:
    return pipeline.predict_noise(
        hidden_states=model_input,
        timestep=timestep,
        guidance=guidance,
        pooled_projections=pooled_projections,
        encoder_hidden_states=encoder_hidden_states,
        txt_ids=text_ids,
        img_ids=img_ids,
        joint_attention_kwargs=with_acceleration_context(
            getattr(pipeline, "joint_attention_kwargs", None),
            state,
            step_index=step_index,
        ),
        return_dict=False,
    )


def diffuse_flux_per_layer_topk(
    pipeline: Any,
    *,
    config: FluxKontextAccelerationConfig,
    prompt_embeds: torch.Tensor,
    pooled_prompt_embeds: torch.Tensor,
    negative_prompt_embeds: torch.Tensor | None,
    negative_pooled_prompt_embeds: torch.Tensor | None,
    latents: torch.Tensor,
    image_latents: torch.Tensor | None,
    latent_ids: torch.Tensor,
    text_ids: torch.Tensor,
    negative_text_ids: torch.Tensor | None,
    timesteps: torch.Tensor,
    do_true_cfg: bool,
    guidance: torch.Tensor | None,
    true_cfg_scale: float,
    height: int,
    width: int,
    callback_on_step_end: Callable[[int, int, dict], None] | None = None,
    callback_on_step_end_tensor_inputs: list[str] | None = None,
) -> torch.Tensor:
    """Run D1 ablation comparing layer-shared vs per-layer Top-K under identical 9/19/0 schedule."""
    num_steps = len(timesteps)
    if num_steps != config.num_inference_steps:
        raise ValueError(
            f"per-layer Top-K expects {config.num_inference_steps} steps, got {num_steps}"
        )
    gen_tokens = int(latents.shape[1])
    ref_tokens = int(image_latents.shape[1]) if image_latents is not None else 0
    grid_h, grid_w = _infer_grid(height, width, pipeline, gen_tokens)
    active_count = max(1, int(gen_tokens * float(config.sparseedit_ratio)))
    active_count = min(gen_tokens, active_count)
    gen_img_ids = latent_ids[:gen_tokens]
    transformer = pipeline.transformer
    num_dual = len(transformer.transformer_blocks)
    num_single = len(transformer.single_transformer_blocks)

    shared_cfg_indices: dict[tuple[FluxStream, int], torch.Tensor] | None = (
        {} if do_true_cfg else None
    )

    def _make_state(*, record_jaccard: bool) -> FluxPerLayerTopKState:
        return FluxPerLayerTopKState(
            mode=config.sparseedit_per_layer_mode,
            kv_cache=FluxSparseKVCache(),
            generated_token_count=gen_tokens,
            reference_token_count=ref_tokens,
            active_count=active_count,
            grid_height=grid_h,
            grid_width=grid_w,
            num_dual_layers=num_dual,
            num_single_layers=num_single,
            num_steps=num_steps,
            warmup_steps=config.sparseedit_warmup_steps,
            full_img_ids=latent_ids,
            record_jaccard=record_jaccard,
            external_step_indices=shared_cfg_indices,
        )

    pos_state = _make_state(record_jaccard=True)
    neg_state = _make_state(record_jaccard=False) if do_true_cfg else None
    token_age = torch.zeros((latents.shape[0], gen_tokens), dtype=torch.int64, device=latents.device)
    prev_velocity: torch.Tensor | None = None
    prev_prev_velocity: torch.Tensor | None = None
    cached_velocity: torch.Tensor | None = None
    use_cuda_events = latents.is_cuda and torch.cuda.is_available()
    event_pairs: list[tuple[Any, Any]] = []
    cpu_seconds: list[float] = []
    step_records: list[dict[str, Any]] = []
    callback_inputs = callback_on_step_end_tensor_inputs or ["latents"]

    sigmas = getattr(pipeline.scheduler, "sigmas", None)
    if sigmas is not None and len(sigmas) > config.sparseedit_warmup_steps and len(sigmas) >= num_steps:
        flow_times = [
            float(sigmas[idx].detach().float().item()) if isinstance(sigmas[idx], torch.Tensor) else float(sigmas[idx])
            for idx in range(num_steps)
        ]
        warmup_flow_time = float(flow_times[config.sparseedit_warmup_steps])
    else:
        flow_times = [
            max(0.0, float(num_steps - idx) / float(max(1, num_steps)))
            for idx in range(num_steps)
        ]
        warmup_flow_time = max(1e-6, float(flow_times[config.sparseedit_warmup_steps]))

    try:
        pipeline.scheduler.set_begin_index(0)
        for step_index, t in enumerate(timesteps):
            if getattr(pipeline, "interrupt", False):
                continue
            if shared_cfg_indices is not None:
                shared_cfg_indices.clear()

            warmup = step_index < config.sparseedit_warmup_steps
            refresh = bool(
                config.sparseedit_refresh_interval
                and step_index >= config.sparseedit_warmup_steps
                and (step_index - config.sparseedit_warmup_steps) % config.sparseedit_refresh_interval == 0
                and step_index > config.sparseedit_warmup_steps
            )
            dense = config.sparseedit_ratio == 1 or warmup or refresh
            kv_action = "store_full" if dense else "update_active"

            if use_cuda_events:
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                start_ev.record()
            else:
                start_cpu = time.perf_counter()

            cur_flow = flow_times[step_index]
            pos_state.begin_step(
                step_index,
                kv_action=kv_action,
                flow_time=cur_flow,
                warmup_flow_time=warmup_flow_time,
            )
            if neg_state is not None:
                neg_state.begin_step(
                    step_index,
                    kv_action=kv_action,
                    flow_time=cur_flow,
                    warmup_flow_time=warmup_flow_time,
                )

            step_indices_for_record: list[int] | None = None
            if dense:
                model_input = (
                    torch.cat([latents, image_latents], dim=1)
                    if image_latents is not None
                    else latents
                )
                step_img_ids = latent_ids
                token_age.zero_()
                step_active_tokens = gen_tokens
            elif config.sparseedit_per_layer_mode == "layer_shared":
                if prev_velocity is None or prev_prev_velocity is None:
                    raise RuntimeError("layer_shared sparse step reached before two dense velocities were cached")
                weight = paper_local_weight(
                    "forward",
                    flow_time=cur_flow,
                    warmup_flow_time=warmup_flow_time,
                )
                mask, _priority, step_idx = select_paper_tokens(
                    prev_velocity,
                    prev_prev_velocity,
                    token_age,
                    active_count,
                    grid_h,
                    grid_w,
                    local_weight=weight,
                )
                token_age.add_(1)
                token_age.masked_fill_(mask, 0)
                pos_state.image_indices = step_idx
                pos_state.record_shared_step_indices(step_idx)
                if neg_state is not None:
                    neg_state.image_indices = step_idx
                model_input = gather_tokens(latents, step_idx)
                step_img_ids = gather_ids(gen_img_ids, step_idx)
                step_active_tokens = int(step_idx.shape[1])
                step_indices_for_record = [int(v) for v in step_idx[0].detach().cpu().tolist()]
            else:
                model_input = latents
                step_img_ids = gen_img_ids
                step_active_tokens = active_count

            timestep = t.expand(latents.shape[0]).to(device=latents.device, dtype=latents.dtype) / 1000
            pipeline._current_timestep = t
            pos_out = _branch_predict(
                pipeline,
                model_input=model_input,
                timestep=timestep,
                guidance=guidance,
                pooled_projections=pooled_prompt_embeds,
                encoder_hidden_states=prompt_embeds,
                text_ids=text_ids,
                img_ids=step_img_ids,
                state=pos_state,
                step_index=step_index,
            )
            if do_true_cfg and neg_state is not None:
                neg_out = _branch_predict(
                    pipeline,
                    model_input=model_input,
                    timestep=timestep,
                    guidance=guidance,
                    pooled_projections=negative_pooled_prompt_embeds,
                    encoder_hidden_states=negative_prompt_embeds,
                    text_ids=negative_text_ids,
                    img_ids=step_img_ids,
                    state=neg_state,
                    step_index=step_index,
                )
                raw_pred = pipeline.combine_cfg_noise(
                    pos_out, neg_out, true_cfg_scale, cfg_normalize=False
                )
            else:
                raw_pred = pos_out

            if dense:
                noise_pred = raw_pred[:, :gen_tokens]
                cached_velocity = noise_pred.detach().clone()
            elif config.sparseedit_per_layer_mode == "layer_shared":
                assert cached_velocity is not None and pos_state.image_indices is not None
                noise_pred = cached_velocity.clone()
                scatter_tokens_(noise_pred, pos_state.image_indices, raw_pred[:, :step_active_tokens])
                cached_velocity = noise_pred.detach().clone()
            else:
                noise_pred = raw_pred[:, :gen_tokens]
                cached_velocity = noise_pred.detach().clone()

            prev_prev_velocity = prev_velocity
            prev_velocity = noise_pred.detach()
            latents = pipeline.scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg)

            if callback_on_step_end is not None:
                local_vars = {"latents": latents, "prompt_embeds": prompt_embeds}
                callback_kwargs = {k: local_vars[k] for k in callback_inputs}
                callback_outputs = callback_on_step_end(pipeline, step_index, t, callback_kwargs)
                latents = callback_outputs.pop("latents", latents)
                prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

            if use_cuda_events:
                end_ev.record()
                event_pairs.append((start_ev, end_ev))
            else:
                cpu_seconds.append(time.perf_counter() - start_cpu)

            step_records.append(
                {
                    "step": step_index,
                    "phase": "full" if dense else "sparse",
                    "transformer_computed": True,
                    "is_sparse_step": not dense,
                    "active_tokens": step_active_tokens,
                    "indices": step_indices_for_record,
                }
            )

        if use_cuda_events:
            torch.cuda.synchronize(latents.device)
            step_seconds = [float(s.elapsed_time(e)) / 1000.0 for s, e in event_pairs]
        else:
            step_seconds = cpu_seconds

        jaccard_info = pos_state.jaccard_summary()
        dense_count = sum(1 for row in step_records if not row["is_sparse_step"])
        sparse_count = sum(1 for row in step_records if row["is_sparse_step"])
        pipeline._last_flux_acceleration_metadata = {
            "method": config.method,
            "per_layer_mode": config.sparseedit_per_layer_mode,
            "config": config.to_metadata(),
            "summary": {
                "dense_steps": dense_count,
                "sparse_steps": sparse_count,
                "reuse_steps": 0,
                "generated_tokens": gen_tokens,
                "active_tokens": active_count,
                "num_layers": pos_state.num_layers,
            },
            "step_records": step_records,
            "timing": {
                "step_forward_device_seconds": step_seconds,
                "capture_step_indices": [],
                "reuse_device_seconds": [],
            },
            "run_config": {
                "graph": None,
                "single_stream_pack_projection": False,
            },
            "jaccard_summary": jaccard_info,
        }
        return latents
    finally:
        pos_state.reset()
        if neg_state is not None:
            neg_state.reset()


__all__ = [
    "PER_LAYER_MODES",
    "FluxPerLayerTopKState",
    "diffuse_flux_per_layer_topk",
    "forward_per_layer_blocks",
    "resolve_perlayer_image_kv",
    "select_per_layer_tokens",
]
