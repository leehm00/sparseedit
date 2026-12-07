# SPDX-License-Identifier: Apache-2.0
"""Compact queries and full cached context for native diffusers Qwen-Image-Edit.

This leaf module imports only torch and diffusers.  The original absolute image
RoPE table is indexed for compact queries; no compact image grid is generated.
"""

from __future__ import annotations

import math
from functools import partial
from dataclasses import dataclass
from typing import Literal

import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers.transformer_qwenimage import (
    apply_rotary_emb_qwen,
    compute_text_seq_len_from_mask,
)
from torch import nn
from torch.nn import functional as F
from .sparseedit_native_partition import LocalTensorCache

CacheMode = Literal["direct", "inplace", "ready"]


@dataclass(frozen=True)
class QwenSparseEditConfig:
    ratio: float = 0.2
    warmup_steps: int = 8
    refresh_steps: int = 23
    num_steps: int = 28
    local_weight: float = 0.5
    warmup_full_steps: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not 0 < self.ratio <= 1:
            raise ValueError("ratio must be in (0, 1]")
        if (self.num_steps, self.warmup_steps, self.refresh_steps) != (28, 8, 23):
            raise ValueError("Qwen protocol fixes 28 steps, W8 and refresh 23")

        cadence = self.warmup_full_steps
        if cadence is not None and (
            not cadence
            or any(type(step) is not int for step in cadence)
            or sorted(set(cadence)) != list(cadence)
            or cadence[0] != 0
            or cadence[-1] != self.warmup_steps - 1
            or self.ratio == 1
        ):
            raise ValueError("semi-dense warmup requires an increasing cadence from 0 to 7 and a sparse budget")

    @property
    def semi_warmup_steps(self) -> frozenset[int]:
        if self.warmup_full_steps is None:
            return frozenset()
        return frozenset(range(self.warmup_steps)).difference(self.warmup_full_steps)

    @property
    def dense_steps(self) -> frozenset[int]:
        if self.ratio == 1.0:
            return frozenset(range(self.num_steps))
        return frozenset(range(self.warmup_steps)) | {self.refresh_steps}


@dataclass
class QwenLayerKV:
    key: torch.Tensor
    value: torch.Tensor
    image_tokens: int
    generated_tokens: int
    text_tokens: int


class QwenSparseKVCache:
    """Request-owned image-only raw K/V or joint post-RoPE K/V."""

    def __init__(self, mode: CacheMode = "direct") -> None:
        if mode not in ("direct", "inplace", "ready"):
            raise ValueError(f"unsupported Qwen cache mode: {mode}")
        self.mode = mode
        self.layers: dict[tuple[str, int], QwenLayerKV] = {}
        self.layouts: dict[str, tuple] = {}
        self.full_masks: dict[str, torch.Tensor] = {}
        self.last_query_rope = None
        self.last_attention_mask = None
        self.local_aux = LocalTensorCache()

    def store(
        self,
        branch: str,
        layer: int,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        image_tokens: int = 0,
        generated_tokens: int = 0,
        text_tokens: int = 0,
    ) -> None:
        if key.shape != value.shape or key.ndim != 4 or key.shape[0] != 1:
            raise ValueError(
                "Qwen K/V must be equal-shaped [1, tokens, heads, dim] tensors"
            )
        previous = self.layers.get((branch, layer))
        reusable = (
            previous is not None
            and previous.key.shape == key.shape
            and previous.key.dtype == key.dtype
            and previous.key.device == key.device
            and previous.image_tokens == image_tokens
            and previous.text_tokens == text_tokens
        )
        if self.mode == "direct" or not reusable:
            self.layers[(branch, layer)] = QwenLayerKV(
                key.detach().clone(),
                value.detach().clone(),
                image_tokens,
                generated_tokens,
                text_tokens,
            )
        else:
            previous.key.copy_(key.detach())
            previous.value.copy_(value.detach())
            previous.generated_tokens = generated_tokens

    def adopt(
        self,
        branch: str,
        layer: int,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        image_tokens: int,
        generated_tokens: int,
    ) -> None:
        if self.mode != "direct":
            raise RuntimeError("adopt is valid only for direct raw-K control")
        text_tokens = self.require(branch, layer).text_tokens
        self.layers[(branch, layer)] = QwenLayerKV(
            key, value, image_tokens, generated_tokens, text_tokens
        )

    def require(self, branch: str, layer: int) -> QwenLayerKV:
        state = self.layers.get((branch, layer))
        if state is None:
            raise RuntimeError(
                f"Qwen sparse {branch} layer {layer} requires a dense warmup or refresh"
            )
        return state

    def reset_request(self) -> None:
        self.layers.clear()
        self.layouts.clear()
        self.full_masks.clear()
        self.last_query_rope = None
        self.last_attention_mask = None
        self.local_aux = LocalTensorCache()


class QwenCacheArena(QwenSparseKVCache):
    """Post-RoPE K/V slabs shared by both CFG branches and all budget templates."""

    branch_rows = {"positive": slice(0, 1), "negative": slice(1, 2), "joint": slice(0, 2)}

    def __init__(self, masks, lengths, *, attention="varlen"):
        super().__init__("ready")
        self.lengths = {name: lengths[name] for name in ("positive", "negative")}
        self.text_capacity = max(lengths.values())
        self.masks = masks
        if attention not in ("varlen", "masked"):
            raise ValueError(f"unsupported Qwen compact attention: {attention}")
        self.attention = attention
        self.valid_text = {
            name: torch.nonzero(mask.reshape(-1), as_tuple=True)[0]
            for name, mask in masks.items() if mask is not None
        } if attention == "varlen" else {}
        self.attention_mask = None
        self.context_lengths = ()
        self.cumulative_keys = None
        self.cumulative_branch_keys = {}
        self._calibrated = set()

    def text_tokens(self, branch):
        valid = self.valid_text.get(branch)
        return self.lengths[branch] if valid is None else valid.numel()

    def select_text(self, branch, text):
        valid = self.valid_text.get(branch)
        return text if valid is None else text.index_select(1, valid)

    def _context_span(self, branch):
        index = self.branch_rows[branch].start
        start = sum(self.context_lengths[:index])
        return slice(start, start + self.context_lengths[index])

    def offsets(self, indices, branch):
        if self.attention == "masked":
            return indices + self.text_capacity
        if branch != "joint":
            return (indices + self.text_tokens(branch)).unsqueeze(0)
        return torch.stack([
            indices + self._context_span(name).start + self.text_tokens(name)
            for name in self.lengths
        ])

    @staticmethod
    def query_cumulative(count, device, branch="joint"):
        boundaries = (0, count, count * 2) if branch == "joint" else (0, count)
        return torch.tensor(boundaries, dtype=torch.int32, device=device)

    def attend(self, branch, query, state, cumulative_query=None):
        lengths = self.context_lengths if branch == "joint" else (state.key.shape[1],)
        key, value = state.key[0], state.value[0]
        if query.is_cuda:
            cumulative_keys = (self.cumulative_keys if branch == "joint"
                               else self.cumulative_branch_keys[branch])
            if cumulative_query is None:
                cumulative_query = self.query_cumulative(query.shape[1], query.device, branch)
            # PyTorch's bundled FlashAttention-2 varlen ABI accepts packed
            # [total_tokens, heads, dim] tensors and device int32 boundaries.
            output = torch.ops.aten._flash_attention_forward(
                query.flatten(0, 1), key, value, cumulative_query,
                cumulative_keys, query.shape[1], max(lengths), 0.0, False, False,
            )[0]
            return output.view_as(query)
        return torch.cat([
            F.scaled_dot_product_attention(
                rows.transpose(0, 1)[None], keys.transpose(0, 1)[None],
                values.transpose(0, 1)[None],
            ).transpose(1, 2)
            for rows, keys, values in zip(query, key.split(lengths), value.split(lengths), strict=True)
        ])

    def store(self, branch, layer, key, value, *, image_tokens, generated_tokens, text_tokens):
        if branch not in self.lengths or text_tokens != self.lengths[branch]:
            raise ValueError("Qwen calibration changed the branch text layout")
        state = self.layers.get(("joint", layer))
        capacity = self.text_capacity
        packed = self.attention == "varlen"
        if state is None:
            if packed:
                lengths = tuple(self.text_tokens(name) + image_tokens for name in self.lengths)
                if not self.context_lengths:
                    self.context_lengths = lengths
                    self.cumulative_keys = torch.tensor((0, lengths[0], sum(lengths)),
                                                        dtype=torch.int32, device=key.device)
                    self.cumulative_branch_keys = {
                        name: torch.tensor((0, length), dtype=torch.int32, device=key.device)
                        for name, length in zip(self.lengths, lengths, strict=True)
                    }
                if lengths != self.context_lengths:
                    raise ValueError("Qwen calibrated packed context length changed")
                shape = (1, sum(lengths), *key.shape[2:])
            else:
                shape = (2, capacity + image_tokens, *key.shape[2:])
            state = QwenLayerKV(
                key.new_empty(shape), value.new_empty(shape), image_tokens, generated_tokens, capacity,
            )
            self.layers[("joint", layer)] = state
        if state.image_tokens != image_tokens or state.generated_tokens != generated_tokens:
            raise ValueError("Qwen calibration changed the image layout")
        row = self.branch_rows[branch]
        for target, source in ((state.key, key), (state.value, value)):
            if packed:
                target = target[:, self._context_span(branch)]
                valid_count = self.text_tokens(branch)
                target[:, :valid_count].copy_(self.select_text(branch, source[:, :text_tokens]))
                target[:, valid_count:].copy_(source[:, text_tokens:])
            else:
                target[row, :text_tokens].copy_(source[:, :text_tokens])
                target[row, text_tokens:capacity].zero_()
                target[row, capacity:].copy_(source[:, text_tokens:])
        self._calibrated.add((branch, layer))
        if not packed and self.attention_mask is None:
            length = capacity + image_tokens
            # Preserve row-stride alignment for CUDA's memory-efficient SDPA.
            aligned = (length + 7) // 8 * 8
            mask = torch.ones((2, 1, 1, aligned), dtype=torch.bool, device=key.device)
            mask[:, :, :, :capacity] = False
            for name, count in self.lengths.items():
                supplied = self.masks[name]
                mask[self.branch_rows[name], 0, 0, :count] = True if supplied is None else supplied
            self.attention_mask = mask[..., :length]

    def require(self, branch, layer):
        state = self.layers.get(("joint", layer))
        branches = self.lengths if branch == "joint" else (branch,)
        if state is None or any((name, layer) not in self._calibrated for name in branches):
            raise RuntimeError("Qwen CFG branches must calibrate before compact execution")
        if branch == "joint":
            return state
        if self.attention == "varlen":
            span = self._context_span(branch)
            return QwenLayerKV(state.key[:, span], state.value[:, span], state.image_tokens,
                               state.generated_tokens, self.text_tokens(branch))
        row = self.branch_rows[branch]
        return QwenLayerKV(
            state.key[row], state.value[row], state.image_tokens, state.generated_tokens, state.text_tokens,
        )

    def reset_request(self):
        super().reset_request()
        self.attention_mask = None
        self.context_lengths = ()
        self.cumulative_keys = None
        self.cumulative_branch_keys.clear()
        self.valid_text.clear()
        self._calibrated.clear()


class QwenCompactPlan:
    """Bind the active rows once and retain graph-visible pointers across steps."""

    def __init__(self, model, arena, shapes, hidden, count, timestep, *, guidance=None,
                 additional_t_cond=None, graph_pool=None):
        if model.zero_cond_t:
            raise ValueError("compact Qwen-Image-Edit requires the original time-conditioning ABI")
        self.model, self.arena = model, arena
        self.rope = model.pos_embed(shapes, max_txt_seq_len=arena.text_capacity, device=hidden.device)[0]
        self.latents = hidden.new_empty((1, count, hidden.shape[-1]))
        self.freqs = self.rope.new_empty((count, self.rope.shape[-1]))
        self.packed = arena.attention == "varlen"
        self.offsets = {
            branch: torch.empty((rows.stop - rows.start, count) if self.packed else (count,),
                                device=hidden.device, dtype=torch.long)
            for branch, rows in arena.branch_rows.items()
        }
        self.cumulative_queries = {
            branch: arena.query_cumulative(count, hidden.device, branch)
            for branch in arena.branch_rows
        } if self.packed else {}
        self.timestep = torch.empty_like(timestep)
        self.guidance = guidance
        self.additional_t_cond = additional_t_cond
        self.graphs = {}
        self.outputs = {}
        self.replays = {}
        self.graph_pool = graph_pool

    def bind(self, hidden, indices, timestep):
        torch.index_select(hidden, 1, indices, out=self.latents)
        torch.index_select(self.rope, 0, indices, out=self.freqs)
        if self.packed:
            for branch, offsets in self.offsets.items():
                offsets.copy_(self.arena.offsets(indices, branch))
        else:
            for offsets in self.offsets.values():
                torch.add(indices, self.arena.text_capacity, out=offsets)
        self.timestep.copy_(timestep)

    def forward(self, branch):
        rows = self.arena.branch_rows[branch]
        batch = rows.stop - rows.start
        model = self.model
        hidden = model.img_in(self.latents.expand(batch, -1, -1))
        timestep = self.timestep.to(hidden.dtype).expand(batch)
        if self.guidance is None:
            temb = model.time_text_embed(timestep, hidden, self.additional_t_cond)
        else:
            guidance = self.guidance.to(hidden.dtype).expand(batch) * 1000
            temb = model.time_text_embed(timestep, guidance, hidden, self.additional_t_cond)
        attention = None if self.packed else {"attention_mask": self.arena.attention_mask[rows]}
        with _BoundQwenAttention(model, self.arena, branch, freeze_text=True) as wrappers:
            for block, wrapper in zip(model.transformer_blocks, wrappers, strict=True):
                wrapper.plan = self
                wrapper.dense = False
                wrapper.query_image_freqs = self.freqs
                _, hidden = block(hidden, None, None, temb, joint_attention_kwargs=attention)
        return model.proj_out(model.norm_out(hidden, temb))

    def replay(self, branch):
        if branch not in self.graphs:
            stream = torch.cuda.Stream(device=self.latents.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                warm_output = self.forward(branch)
            torch.cuda.current_stream().wait_stream(stream)
            output = torch.empty_like(warm_output)
            del warm_output
            graph = torch.cuda.CUDAGraph()
            # Keep persistent outputs outside the pool. Shared capture
            # allocations then remain temporary even when replay order changes.
            with torch.cuda.graph(graph, stream=stream, pool=self.graph_pool):
                output.copy_(self.forward(branch))
            self.graphs[branch], self.outputs[branch] = graph, output
        self.graphs[branch].replay()
        self.replays[branch] = self.replays.get(branch, 0) + 1
        return self.outputs[branch]


def _rotate(value: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    return apply_rotary_emb_qwen(value, freqs, use_real=False)


def _scatter_rows(
    target: torch.Tensor, indices: torch.Tensor, source: torch.Tensor, offset: int = 0
) -> None:
    positions = indices.to(device=source.device, dtype=torch.long) + offset
    target.scatter_(
        1, positions.reshape(1, -1, 1, 1).expand_as(source), source.detach()
    )


class SparseQwenAttention(nn.Module):
    """Native Qwen double-stream processor with full generated/reference context."""

    def __init__(
        self, native: nn.Module, cache: QwenSparseKVCache, branch: str, layer: int
    ) -> None:
        super().__init__()
        if (
            native.added_kv_proj_dim is None
            or native.norm_q is None
            or native.norm_k is None
        ):
            raise ValueError(
                "SparseQwenAttention requires native separate-stream QK-normalized attention"
            )
        self.native = native
        self._attention_backend = native.processor._attention_backend
        self._parallel_config = native.processor._parallel_config
        self.cache = cache
        self.branch = branch
        self.layer = layer
        self.dense = True
        self.generated_only = False
        self.freeze_text = False
        self.indices: torch.Tensor | None = None
        self.image_tokens = 0
        self.generated_tokens = 0
        self.full_image_freqs = None
        self.query_image_freqs = None
        self.text_freqs = None
        self.local_attention_mask = None
        self.plan = None

    def configure(
        self,
        *,
        image_tokens: int,
        indices: torch.Tensor | None,
        full_image_freqs,
        query_image_freqs,
        text_freqs,
    ) -> None:
        self.image_tokens = int(image_tokens)
        self.indices = indices
        self.full_image_freqs = full_image_freqs
        self.query_image_freqs = query_image_freqs
        self.text_freqs = text_freqs

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states,
        attention_mask=None,
        image_rotary_emb=None,
        encoder_hidden_states_mask=None,
        **kwargs,
    ):
        if encoder_hidden_states is None and not self.freeze_text:
            raise ValueError("native Qwen joint attention requires text")
        if self.local_attention_mask is not None:
            attention_mask = self.local_attention_mask
        attn = self.native
        heads, dim = attn.heads, attn.inner_dim // attn.heads
        text_count = (
            self.cache.require(self.branch, self.layer).text_tokens
            if self.freeze_text else encoder_hidden_states.shape[1]
        )
        img_query = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (heads, dim)))
        img_key = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (heads, dim)))
        img_value = attn.to_v(hidden_states).unflatten(-1, (heads, dim))
        if not self.freeze_text:
            txt_query = attn.norm_added_q(
                attn.add_q_proj(encoder_hidden_states).unflatten(-1, (heads, dim))
            )
            txt_key = attn.norm_added_k(
                attn.add_k_proj(encoder_hidden_states).unflatten(-1, (heads, dim))
            )
            txt_value = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (heads, dim))
        if self.plan is not None:
            from .sparseedit_qwen_kernels import submit_rotated_kv

            state = self.cache.require(self.branch, self.layer)
            query = _rotate(img_query, self.query_image_freqs)
            submit_rotated_kv(img_key, img_value, state.key, state.value,
                              self.plan.freqs, self.plan.offsets[self.branch],
                              rotate=_rotate, packed=self.plan.packed)
            key, value = state.key, state.value
        elif self.dense:
            img_freqs, txt_freqs = image_rotary_emb
            query = torch.cat(
                (_rotate(txt_query, txt_freqs), _rotate(img_query, img_freqs)), dim=1
            )
            key = torch.cat(
                (_rotate(txt_key, txt_freqs), _rotate(img_key, img_freqs)), dim=1
            )
            value = torch.cat((txt_value, img_value), dim=1)
            if self.cache.mode == "ready":
                self.cache.store(
                    self.branch,
                    self.layer,
                    key,
                    value,
                    image_tokens=self.image_tokens,
                    generated_tokens=self.generated_tokens,
                    text_tokens=text_count,
                )
            else:
                self.cache.store(
                    self.branch,
                    self.layer,
                    img_key,
                    img_value,
                    image_tokens=self.image_tokens,
                    generated_tokens=self.generated_tokens,
                    text_tokens=text_count,
                )
        else:
            rows = self.generated_tokens if self.generated_only else self.indices.numel()
            if hidden_states.shape[1] != rows:
                raise ValueError("compact Qwen rows must match the active branch layout")
            state = self.cache.require(self.branch, self.layer)
            if state.key.device != hidden_states.device or state.value.device != hidden_states.device:
                raise ValueError("partition layer KV must remain on its owning block device")
            txt_freqs = self.text_freqs
            query = _rotate(img_query, self.query_image_freqs)
            if not self.freeze_text:
                query = torch.cat((_rotate(txt_query, txt_freqs), query), dim=1)
            if self.cache.mode == "ready":
                rotated_active = _rotate(img_key, self.query_image_freqs)
                cached_text_count = state.text_tokens
                if not self.freeze_text:
                    rotated_text = _rotate(txt_key, txt_freqs)
                    if isinstance(self.cache, QwenCacheArena) and self.cache.attention == "varlen":
                        rotated_text = self.cache.select_text(self.branch, rotated_text)
                        txt_value = self.cache.select_text(self.branch, txt_value)
                    state.key[:, :cached_text_count].copy_(rotated_text.detach())
                    state.value[:, :cached_text_count].copy_(txt_value.detach())
                if self.generated_only:
                    generated = slice(cached_text_count, cached_text_count + self.generated_tokens)
                    state.key[:, generated].copy_(rotated_active.detach())
                    state.value[:, generated].copy_(img_value.detach())
                else:
                    _scatter_rows(state.key, self.indices, rotated_active, cached_text_count)
                    _scatter_rows(state.value, self.indices, img_value, cached_text_count)
                key, value = state.key, state.value
            else:
                if state.key.shape[1] != self.image_tokens:
                    raise ValueError(
                        "raw Qwen cache image length differs from original full context"
                    )
                image_key = (
                    state.key if self.cache.mode == "inplace" else state.key.clone()
                )
                image_value = (
                    state.value if self.cache.mode == "inplace" else state.value.clone()
                )
                _scatter_rows(image_key, self.indices, img_key)
                _scatter_rows(image_value, self.indices, img_value)
                if self.cache.mode == "direct":
                    self.cache.adopt(
                        self.branch,
                        self.layer,
                        image_key,
                        image_value,
                        image_tokens=self.image_tokens,
                        generated_tokens=self.generated_tokens,
                    )
                key = torch.cat(
                    (
                        _rotate(txt_key, txt_freqs),
                        _rotate(image_key, self.full_image_freqs),
                    ),
                    dim=1,
                )
                value = torch.cat((txt_value, image_value), dim=1)
        if not self.dense and isinstance(self.cache, QwenCacheArena) and self.cache.attention == "varlen":
            self.cache.last_attention_mask = None
            cumulative = None if self.plan is None else self.plan.cumulative_queries[self.branch]
            output = self.cache.attend(self.branch, query, state, cumulative)
        else:
            self.cache.last_attention_mask = attention_mask
            output = dispatch_attention_fn(
                query, key, value, attn_mask=attention_mask, dropout_p=0.0,
                is_causal=False, backend=self._attention_backend, parallel_config=self._parallel_config,
            )
        output = output.flatten(2, 3).to(query.dtype)
        if self.freeze_text:
            image_output = output
        else:
            text_output, image_output = output.split_with_sizes(
                [text_count, output.shape[1] - text_count], dim=1
            )
        image_output = attn.to_out[0](image_output.contiguous())
        if len(attn.to_out) > 1:
            image_output = attn.to_out[1](image_output)
        return image_output, None if self.freeze_text else attn.to_add_out(text_output.contiguous())


def _frozen_text_block(
    block, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, temb,
    image_rotary_emb=None, joint_attention_kwargs=None, modulate_index=None,
):
    """The native image half of the double-stream residual block."""
    mod1, mod2 = block.img_mod(temb).chunk(2, dim=-1)
    image, gate = block._modulate(block.img_norm1(hidden_states), mod1, modulate_index)
    image, _ = block.attn(
        hidden_states=image, encoder_hidden_states=None,
        encoder_hidden_states_mask=encoder_hidden_states_mask,
        image_rotary_emb=image_rotary_emb, **(joint_attention_kwargs or {}),
    )
    hidden_states = hidden_states + gate * image
    image, gate = block._modulate(block.img_norm2(hidden_states), mod2, modulate_index)
    hidden_states = hidden_states + gate * block.img_mlp(image)
    if hidden_states.dtype == torch.float16:
        hidden_states = hidden_states.clip(-65504, 65504)
    return encoder_hidden_states, hidden_states


class _BoundQwenAttention:
    def __init__(self, model, cache, branch, *, freeze_text=False):
        self.model, self.cache, self.branch = model, cache, branch
        self.freeze_text = freeze_text
        self.saved = []
        self.saved_blocks = []
        self.wrappers = []

    def __enter__(self):
        try:
            for layer, block in enumerate(self.model.transformer_blocks):
                attention = block.attn
                wrapper = SparseQwenAttention(attention, self.cache, self.branch, layer)
                wrapper.freeze_text = self.freeze_text
                self.saved.append((attention, attention.processor))
                self.wrappers.append(wrapper)
                attention.__dict__["processor"] = wrapper
                if self.freeze_text:
                    original = block.__dict__.get("forward")
                    block.forward = partial(_frozen_text_block, block)
                    self.saved_blocks.append((block, original))
        except BaseException:
            self.__exit__()
            raise
        return self.wrappers

    def __exit__(self, *exc):
        for block, forward in reversed(self.saved_blocks):
            if forward is None:
                del block.forward
            else:
                block.forward = forward
        for attention, processor in reversed(self.saved):
            attention.__dict__["processor"] = processor


def _full_image_tokens(model, img_shapes) -> int:
    if not isinstance(img_shapes, list) or len(img_shapes) != 1:
        raise ValueError("Qwen SparseEdit requires batch-one full img_shapes")
    if any(
        not isinstance(shape, (list, tuple)) or len(shape) != 3
        for shape in img_shapes[0]
    ):
        raise ValueError(
            "full img_shapes must contain native (frame, height, width) entries"
        )
    return sum(math.prod(shape) for shape in img_shapes[0])


def qwen_sparse_model_call(
    model,
    *,
    cache: QwenSparseKVCache,
    branch: str,
    mode: str,
    active_indices: torch.Tensor | None = None,
    generated_tokens: int | None = None,
    full_img_shapes=None,
    native_call=None,
    prepare_only: bool = False,
    prepared: bool = False,
    freeze_text: bool = False,
    **kwargs,
) -> torch.Tensor:
    """Run native Qwen; dense uses native math and sparse uses original RoPE rows."""
    if mode not in ("dense", "sparse", "generated_only"):
        raise ValueError("unsupported Qwen execution mode")
    generated_only = mode == "generated_only"
    if generated_only and (cache.mode != "ready" or active_indices is not None or prepare_only):
        raise ValueError("generated-only Qwen execution requires direct slicing of ready KV")
    if (
        kwargs["hidden_states"].shape[0] != 1
        or kwargs["encoder_hidden_states"].shape[0] != 1
    ):
        raise ValueError("Qwen SparseEdit supports batch one only")
    img_shapes = kwargs.get("img_shapes")
    output_generated_tokens = generated_tokens
    image_tokens = _full_image_tokens(model, img_shapes)
    text_count, _, text_mask = compute_text_seq_len_from_mask(
        kwargs["encoder_hidden_states"], kwargs.get("encoder_hidden_states_mask")
    )
    native_grid = tuple(tuple(int(v) for v in shape) for shape in img_shapes[0])
    generated_tokens = (
        math.prod(native_grid[0]) if generated_tokens is None else generated_tokens
    )
    hidden, text = kwargs["hidden_states"], kwargs["encoder_hidden_states"]
    layout = (
        native_grid,
        generated_tokens,
        text_count,
        text.shape[2],
        hidden.dtype,
        hidden.device,
        text.dtype,
        text.device,
    )
    if mode == "dense":
        if kwargs["hidden_states"].shape[1] != image_tokens:
            raise ValueError("dense Qwen image tokens do not match full img_shapes")
        if generated_tokens != math.prod(native_grid[0]):
            raise ValueError("generated partition differs from native image layout")
        cache.layouts[branch] = layout
    else:
        if full_img_shapes != img_shapes:
            raise ValueError("full img_shapes do not match original image context")
        if not 0 < generated_tokens <= image_tokens:
            raise ValueError("sparse call requires the original generated token count")
        if generated_only:
            rows = generated_tokens
        else:
            if (
                active_indices is None
                or active_indices.ndim != 1
                or active_indices.dtype != torch.long
                or active_indices.numel() == 0
            ):
                raise ValueError("active indices must be a nonempty int64 vector")
            rows = active_indices.numel()
            if not prepared:
                if bool((active_indices < 0).any()) or bool((active_indices >= generated_tokens).any()):
                    raise ValueError("active indices exceed original generated image tokens")
                if torch.unique(active_indices).numel() != rows:
                    raise ValueError("active indices must be unique")
        if hidden.shape[1] != rows:
            raise ValueError("compact input must contain active generated rows only")
        if branch in cache.layouts and cache.layouts[branch] != layout:
            raise ValueError(
                "cached Qwen native grid/partition/text/dtype/device layout differs from dense context"
            )
        for layer in range(len(model.transformer_blocks)):
            state = cache.require(branch, layer)
            cached_text_count = (cache.text_tokens(branch)
                                 if isinstance(cache, QwenCacheArena) and cache.attention == "varlen"
                                 else text_count)
            expected_images = image_tokens + (
                cached_text_count if cache.mode == "ready" else 0
            )
            if (
                state.image_tokens != image_tokens
                or state.generated_tokens != generated_tokens
                or state.text_tokens != cached_text_count
                or state.key.shape[1] != expected_images
            ):
                raise ValueError(
                    "cached Qwen context length differs from original full generated+reference tokens"
                )
    if freeze_text and (cache.mode != "ready" or mode != "sparse" or prepare_only
                        or getattr(model, "_sparseedit_partition", None) is not None):
        raise ValueError("frozen text requires single-device ready sparse execution")
    with _BoundQwenAttention(model, cache, branch, freeze_text=freeze_text) as wrappers:
        partition = getattr(model, "_sparseedit_partition", None)
        if partition is not None:
            cache.local_aux.begin()
        if mode != "dense":
            # The native full table supplies both original absolute image rows
            # and the text rows whose starting position depends on image shapes.
            full_rope = model.pos_embed(
                img_shapes,
                max_txt_seq_len=text_count,
                device=kwargs["hidden_states"].device,
            )
            image_query_rope = (
                full_rope[0][:generated_tokens] if generated_only
                else full_rope[0].index_select(0, active_indices.to(full_rope[0].device))
            )
            query_rope = (image_query_rope, full_rope[1])
            cache.last_query_rope = query_rope
        attention_kwargs = dict(kwargs.get("attention_kwargs") or {})
        if text_mask is not None:
            mask = cache.full_masks.get(branch)
            if (
                mask is None
                or mask.shape != (1, 1, 1, text_count + image_tokens)
                or mask.device != text_mask.device
            ):
                mask = torch.ones(
                    (1, 1, 1, text_count + image_tokens),
                    dtype=torch.bool,
                    device=text_mask.device,
                )
                cache.full_masks[branch] = mask
            mask[:, 0, 0, :text_count].copy_(text_mask)
            attention_kwargs["attention_mask"] = mask
        elif branch in cache.full_masks and not prepared:
            # An absent mask binds all text positions, including after a masked
            # call. Keep graph-visible storage stable across bindings.
            cache.full_masks[branch].fill_(True)
            attention_kwargs["attention_mask"] = cache.full_masks[branch]
        kwargs["attention_kwargs"] = attention_kwargs
        # Native forward would overwrite a supplied full mask with a compact
        # image mask. Text-mask normalization/RoPE length has already occurred.
        kwargs["encoder_hidden_states_mask"] = None
        if prepare_only:
            return kwargs
        for wrapper in wrappers:
            wrapper.dense = mode == "dense"
            wrapper.generated_only = generated_only
            wrapper.image_tokens = image_tokens
            wrapper.generated_tokens = generated_tokens
            device = partition.layer_device(wrapper.layer) if partition is not None else hidden.device
            if partition is not None:
                wrapper.local_attention_mask = cache.local_aux.local(
                    attention_kwargs.get("attention_mask"), device, slot=f"{branch}/mask")
            if mode != "dense":
                wrapper.configure(
                    image_tokens=image_tokens,
                    indices=None if generated_only else cache.local_aux.local(
                        active_indices, device, slot=f"{branch}/indices",
                    ),
                    full_image_freqs=cache.local_aux.local(full_rope[0], device, slot=f"{branch}/full_rope"),
                    query_image_freqs=cache.local_aux.local(query_rope[0], device, slot=f"{branch}/query_rope"),
                    text_freqs=cache.local_aux.local(full_rope[1], device, slot=f"{branch}/text_rope"),
                )
        result = model(**kwargs) if native_call is None else native_call(**kwargs)
    output = result[0] if isinstance(result, tuple) else result.sample
    if output.ndim != 3:
        raise RuntimeError(f"native Qwen returned non-3D output {tuple(output.shape)}")
    return output if output_generated_tokens is None else output[:, :generated_tokens]


__all__ = [
    "QwenLayerKV",
    "QwenSparseEditConfig",
    "QwenSparseKVCache",
    "SparseQwenAttention",
    "qwen_sparse_model_call",
]
