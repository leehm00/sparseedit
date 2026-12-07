# SPDX-License-Identifier: Apache-2.0
"""Native-diffusers LongCat compact-query/full-context SparseEdit runtime.

Dense warmup/refresh executes native block math on generated+reference rows.
Sparse calls contain active generated rows only; all text queries are retained
and attention resolves full ``[text | generated | reference]`` cached context.
The direct, inplace and ready layouts use identical native arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.embeddings import apply_rotary_emb
from torch import nn

CacheMode = Literal["direct", "inplace", "ready"]


@dataclass(frozen=True)
class LongCatSparseEditConfig:
    ratio: float = 0.2
    warmup_steps: int = 8
    refresh_steps: int = 23
    num_steps: int = 28
    local_weight: float = 0.5

    def __post_init__(self) -> None:
        if not 0 < self.ratio <= 1:
            raise ValueError("ratio must be in (0, 1]")
        if self.num_steps != 28 or self.warmup_steps != 8 or self.refresh_steps != 23:
            raise ValueError("LongCat protocol fixes 28 steps, W8 and refresh 23")

    @property
    def dense_steps(self) -> frozenset[int]:
        if self.ratio == 1.0:
            return frozenset(range(self.num_steps))
        return frozenset(range(self.warmup_steps)) | {self.refresh_steps}


@dataclass
class LongCatLayerKV:
    key: torch.Tensor
    value: torch.Tensor
    text_tokens: int = 0


class LongCatSparseKVCache:
    """Owned per-layer/per-CFG storage with no cross-request numerical reuse."""

    def __init__(self, mode: CacheMode = "direct") -> None:
        if mode not in ("direct", "inplace", "ready"):
            raise ValueError(f"unsupported LongCat cache mode: {mode}")
        self.mode: CacheMode = mode
        self.layers: dict[tuple[str, int], LongCatLayerKV] = {}

    def store(self, branch: str, layer: int, key: torch.Tensor, value: torch.Tensor, *, text_tokens: int = 0) -> None:
        if key.shape != value.shape or key.ndim != 4:
            raise ValueError("cached LongCat K/V must be equal-shaped four-dimensional tensors")
        previous = self.layers.get((branch, layer))
        reusable = previous is not None and previous.key.shape == key.shape and previous.key.dtype == key.dtype and previous.key.device == key.device
        if self.mode == "direct" or not reusable:
            self.layers[(branch, layer)] = LongCatLayerKV(key.detach().clone(), value.detach().clone(), text_tokens)
        else:
            previous.key.copy_(key.detach())
            previous.value.copy_(value.detach())
            previous.text_tokens = text_tokens

    def adopt(self, branch: str, layer: int, key: torch.Tensor, value: torch.Tensor, *, text_tokens: int = 0) -> None:
        """Adopt the direct path's already-owned clone without a second copy."""
        if self.mode != "direct":
            raise RuntimeError("adopt is only valid for the direct cloned-cache path")
        self.layers[(branch, layer)] = LongCatLayerKV(key, value, text_tokens)

    def require(self, branch: str, layer: int) -> LongCatLayerKV:
        state = self.layers.get((branch, layer))
        if state is None:
            raise RuntimeError(f"LongCat sparse {branch} layer {layer} requires a dense warmup or refresh")
        return state

    def reset_request(self) -> None:
        self.layers.clear()


def _rope_at(rope, start: int = 0, count: int | None = None):
    if rope is None:
        return None
    end = None if count is None else start + count
    # Native LongCat position embeddings are [tokens, head_dim].
    return tuple(x[start:end] for x in rope)


def _rotate(key: torch.Tensor, rope) -> torch.Tensor:
    if rope is None:
        return key
    # Do not cast: native apply_rotary_emb controls its own dtype behavior.
    return apply_rotary_emb(key, rope, sequence_dim=1)


class SparseLongCatAttention(nn.Module):
    """Native LongCat processor with sparse compact queries and full context."""

    def __init__(self, native: nn.Module, cache: LongCatSparseKVCache, branch: str, layer: int) -> None:
        super().__init__()
        self.native = native
        self.cache = cache
        self.branch = branch
        self.layer = layer
        self.indices: torch.Tensor | None = None
        self.generated_tokens = 0
        self.reference_tokens = 0
        self.text_tokens = 0
        self.full_rotary = None
        self.full_image_tokens = 0
        self.dense = True
        self.is_single = native.added_kv_proj_dim is None

    def configure(self, *, generated_tokens: int, reference_tokens: int, text_tokens: int, active_indices: torch.Tensor, full_rotary=None) -> None:
        self.generated_tokens = int(generated_tokens)
        self.reference_tokens = int(reference_tokens)
        self.full_image_tokens = self.generated_tokens + self.reference_tokens
        self.text_tokens = int(text_tokens)
        self.indices = active_indices.detach().reshape(-1).to(dtype=torch.long)
        self.full_rotary = full_rotary

    def _dual_project(self, hidden_states, encoder_hidden_states):
        attn = self.native
        heads, dim = attn.heads, attn.head_dim
        query = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (heads, dim)))
        key = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (heads, dim)))
        value = attn.to_v(hidden_states).unflatten(-1, (heads, dim))
        text_query = attn.norm_added_q(attn.add_q_proj(encoder_hidden_states).unflatten(-1, (heads, dim)))
        text_key = attn.norm_added_k(attn.add_k_proj(encoder_hidden_states).unflatten(-1, (heads, dim)))
        text_value = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (heads, dim))
        return query, key, value, text_query, text_key, text_value

    def _dual(self, hidden_states, encoder_hidden_states, image_rotary_emb):
        attn = self.native
        query, key, value, text_query, text_key, text_value = self._dual_project(hidden_states, encoder_hidden_states)
        text_count = encoder_hidden_states.shape[1]
        query = torch.cat((text_query, query), dim=1)
        query = _rotate(query, image_rotary_emb)
        if self.dense:
            joint_key = _rotate(torch.cat((text_key, key), dim=1), image_rotary_emb)
            joint_value = torch.cat((text_value, value), dim=1)
            if self.cache.mode == "ready":
                self.cache.store(self.branch, self.layer, joint_key, joint_value, text_tokens=text_count)
                key, value = joint_key, joint_value
            else:
                self.cache.store(self.branch, self.layer, key, value)
                key, value = joint_key, joint_value
        else:
            if self.indices is None or hidden_states.shape[1] != self.indices.numel():
                raise ValueError("compact generated query count must match active indices")
            state = self.cache.require(self.branch, self.layer)
            if self.cache.mode == "ready":
                rotated_text = _rotate(text_key, _rope_at(image_rotary_emb, 0, text_count))
                rotated_active = _rotate(key, _rope_at(image_rotary_emb, text_count))
                positions = self.indices.to(key.device) + text_count
                scatter = positions.reshape(1, -1, 1, 1).expand_as(rotated_active)
                state.key[:, :text_count].copy_(rotated_text.detach())
                state.value[:, :text_count].copy_(text_value.detach())
                state.key.scatter_(1, scatter, rotated_active.detach())
                state.value.scatter_(1, scatter, value.detach())
                key, value = state.key, state.value
            else:
                image_key = state.key if self.cache.mode == "inplace" else state.key.clone()
                image_value = state.value if self.cache.mode == "inplace" else state.value.clone()
                scatter = self.indices.to(key.device).reshape(1, -1, 1, 1).expand_as(key)
                image_key.scatter_(1, scatter, key.detach())
                image_value.scatter_(1, scatter, value.detach())
                # The current sparse state becomes the next step's complete cache.
                if self.cache.mode == "direct":
                    self.cache.adopt(self.branch, self.layer, image_key, image_value)
                key = _rotate(torch.cat((text_key, image_key), dim=1), self.full_rotary)
                value = torch.cat((text_value, image_value), dim=1)
        output = dispatch_attention_fn(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, backend=type(attn.processor)._attention_backend, parallel_config=type(attn.processor)._parallel_config)
        output = output.flatten(2, 3).to(query.dtype)
        text_output, image_output = output.split_with_sizes([text_count, output.shape[1] - text_count], dim=1)
        return attn.to_out[1](attn.to_out[0](image_output)), attn.to_add_out(text_output)

    def _single(self, hidden_states, image_rotary_emb):
        attn = self.native
        heads, dim = attn.heads, attn.head_dim
        query = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (heads, dim)))
        key = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (heads, dim)))
        value = attn.to_v(hidden_states).unflatten(-1, (heads, dim))
        query = _rotate(query, image_rotary_emb)
        if self.dense:
            text_count = hidden_states.shape[1] - self.full_image_tokens
            if text_count < 0:
                raise ValueError("single-block rows do not cover configured image context")
            joint_key = _rotate(key, image_rotary_emb)
            if self.cache.mode == "ready":
                self.cache.store(self.branch, self.layer, joint_key, value, text_tokens=text_count)
                key = joint_key
            else:
                self.cache.store(self.branch, self.layer, key[:, text_count:], value[:, text_count:], text_tokens=text_count)
                key = joint_key
        else:
            state = self.cache.require(self.branch, self.layer)
            text_count = self.text_tokens
            if self.indices is None or hidden_states.shape[1] != text_count + self.indices.numel():
                raise ValueError("single-block compact rows must be [text|active generated]")
            text_key, text_value = key[:, :text_count], value[:, :text_count]
            active_key, active_value = key[:, text_count:], value[:, text_count:]
            if self.cache.mode == "ready":
                text_key = _rotate(text_key, _rope_at(image_rotary_emb, 0, text_count))
                active_key = _rotate(active_key, _rope_at(image_rotary_emb, text_count))
                positions = self.indices.to(key.device) + text_count
                scatter = positions.reshape(1, -1, 1, 1).expand_as(active_key)
                state.key[:, :text_count].copy_(text_key.detach())
                state.value[:, :text_count].copy_(text_value.detach())
                state.key.scatter_(1, scatter, active_key.detach())
                state.value.scatter_(1, scatter, active_value.detach())
                key, value = state.key, state.value
            else:
                image_key = state.key if self.cache.mode == "inplace" else state.key.clone()
                image_value = state.value if self.cache.mode == "inplace" else state.value.clone()
                scatter = self.indices.to(key.device).reshape(1, -1, 1, 1).expand_as(active_key)
                image_key.scatter_(1, scatter, active_key.detach())
                image_value.scatter_(1, scatter, active_value.detach())
                if self.cache.mode == "direct":
                    self.cache.adopt(self.branch, self.layer, image_key, image_value, text_tokens=text_count)
                key = _rotate(torch.cat((text_key, image_key), dim=1), self.full_rotary)
                value = torch.cat((text_value, image_value), dim=1)
        output = dispatch_attention_fn(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, backend=type(attn.processor)._attention_backend, parallel_config=type(attn.processor)._parallel_config)
        # Native pre_only single attention returns the flattened attention output
        # directly; the single block owns the shared output projection.
        return output.flatten(2, 3).to(query.dtype)

    def forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None, **kwargs):
        if self.is_single:
            return self._single(hidden_states, image_rotary_emb)
        return self._dual(hidden_states, encoder_hidden_states, image_rotary_emb)


class _BoundAttention:
    def __init__(self, model: nn.Module, cache: LongCatSparseKVCache, branch: str) -> None:
        self.model, self.cache, self.branch = model, cache, branch
        self.originals = []
        self.wrappers = []

    def __enter__(self):
        layer = 0
        for block_name in ("transformer_blocks", "single_transformer_blocks"):
            for block in getattr(self.model, block_name):
                original = block.attn
                wrapper = SparseLongCatAttention(original, self.cache, self.branch, layer)
                self.originals.append((block, original))
                self.wrappers.append(wrapper)
                block.attn = wrapper
                layer += 1
        return self.wrappers

    def __exit__(self, *args):
        for block, original in reversed(self.originals):
            block.attn = original


def sparse_model_call(model: nn.Module, *, cache: LongCatSparseKVCache, branch: str, mode: str, active_indices=None, generated_tokens=None, reference_tokens=0, full_img_ids=None, native_call=None, **kwargs) -> torch.Tensor:
    """Run native LongCat and return only generated output positions."""
    if mode not in ("dense", "sparse"):
        raise ValueError("mode must be dense or sparse")
    image_tokens = generated_tokens if generated_tokens is not None else kwargs["hidden_states"].shape[1]
    if mode == "sparse":
        if active_indices is None or generated_tokens is None or full_img_ids is None:
            raise ValueError("sparse call requires active indices, generated count and full image IDs")
        if kwargs["hidden_states"].shape[1] != active_indices.numel():
            raise ValueError("sparse model input must contain active generated rows only")
    with _BoundAttention(model, cache, branch) as wrappers:
        text_count = kwargs["encoder_hidden_states"].shape[1]
        full_rope = None if mode != "sparse" or cache.mode == "ready" else model.pos_embed(torch.cat((kwargs["txt_ids"], full_img_ids), dim=0))
        for wrapper in wrappers:
            wrapper.dense = mode == "dense"
            wrapper.full_image_tokens = int(image_tokens) + int(reference_tokens)
            if mode == "sparse":
                wrapper.configure(generated_tokens=generated_tokens, reference_tokens=reference_tokens, text_tokens=text_count, active_indices=active_indices, full_rotary=full_rope)
        result = (model(**kwargs) if native_call is None else native_call(**kwargs))
    output = result[0] if isinstance(result, tuple) else result.sample
    if output.ndim != 3:
        raise RuntimeError(f"native LongCat transformer returned non-3D output {tuple(output.shape)}")
    return output[:, :generated_tokens] if generated_tokens is not None else output


__all__ = ["LongCatLayerKV", "LongCatSparseEditConfig", "LongCatSparseKVCache", "SparseLongCatAttention", "sparse_model_call"]
