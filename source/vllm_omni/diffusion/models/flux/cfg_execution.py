# SPDX-License-Identifier: Apache-2.0
"""Stable sparse CFG batch layout and shared owned K/V allocation."""

from __future__ import annotations

import os

import torch


def paper_joint_cfg_enabled() -> bool:
    return (
        os.environ.get("SPARSEEDIT_TRACK_A_PAPER_BUDGET") == "1"
        and os.environ.get("SPARSEEDIT_TRACK_A_PAPER_JOINT_CFG") == "1"
    )


def choose_cfg_execution(mode, *, text_tokens, active_tokens, min_query_rows, compatible, generated_tokens=2304):
    if mode not in ("serial", "batched", "auto", "budget"):
        raise ValueError("unsupported CFG execution mode")
    if mode == "serial":
        return "serial", "explicit_serial"
    if not compatible:
        if mode == "batched":
            raise ValueError("batched CFG requires two branches and equal positional coordinates")
        return "serial", "incompatible_branch_positions_or_count"
    if mode == "batched":
        return "batched", "explicit_batched"
    if mode == "budget":
        limit = 2 * generated_tokens // 5
        if active_tokens <= limit:
            return "batched", f"sparse_budget_at_most_{limit}"
        return "serial", f"sparse_budget_above_{limit}"
    if text_tokens + active_tokens >= min_query_rows:
        return "batched", "query_rows_at_or_above_threshold"
    return "serial", "query_rows_below_threshold"


def distributed_cfg_branch(world_size, rank, *, enabled, true_cfg, execution):
    if world_size == 1 and not enabled:
        return None
    if not (world_size == 2 and rank in (0, 1) and enabled and true_cfg and execution == "serial"):
        raise ValueError("distributed CFG requires two ranks, true CFG and unbatched branch execution")
    return ("positive", "negative")[rank]


def reused_negative_guidance(current, previous_positive, previous_negative, scale, mode):
    if mode == "delta":
        return current + (scale - 1.0) * (previous_positive - previous_negative)
    if mode == "neg_direct":
        return previous_negative + scale * (current - previous_negative)
    raise ValueError(f"unsupported negative warmup reuse mode: {mode}")


class CFGCachePool:
    """One allocation per layer; serial branches and joint calls use views."""

    def __init__(self):
        self.layers = {}
        self.ready = {}

    def allocate(self, key, shape, *, dtype, device):
        full_shape = (2, *shape[1:])
        if key not in self.layers:
            self.layers[key] = (
                torch.empty(full_shape, dtype=dtype, device=device),
                torch.empty(full_shape, dtype=dtype, device=device),
            )
            self.ready[key] = set()
        k, v = self.layers[key]
        if k.shape != full_shape or k.dtype != dtype or k.device != device:
            raise ValueError("CFG cache pool shape/dtype/device changed")
        return k, v

    def mark_full(self, key, slot):
        self.ready[key].update((0, 1) if slot is None else (slot,))

    def require_full(self, key, slot):
        expected = {0, 1} if slot is None else {slot}
        if not expected <= self.ready.get(key, set()):
            raise RuntimeError(
                "both CFG branches must store full cache before joint reads"
                if slot is None
                else "CFG branch used before its full cache was stored"
            )

    def reset_full(self):
        for slots in self.ready.values():
            slots.clear()

    def owned_bytes(self):
        return sum(t.numel() * t.element_size() for pair in self.layers.values() for t in pair)

    def clear(self):
        self.layers.clear()
        self.ready.clear()


class CFGExecutionPlan:
    """One step packing; branch dimension persists through all transformer layers."""

    def __init__(self, *, active_tokens, latent_channels, dtype, device, joint_cache=None):
        self.pool = joint_cache.shared_pool if joint_cache is not None else CFGCachePool()
        self.input = torch.empty((2, active_tokens, latent_channels), dtype=dtype, device=device)
        self.prompt = self.pooled = self.guidance = None
        self.joint_cache = joint_cache
        self._owns_cache = joint_cache is None
        self.step_binds = 0
        self.requests = 0

    def borrow_joint_cache(self, cache):
        if cache.shared_pool is None or cache.batch_size != 2:
            raise ValueError("a shared arena requires a B2 cache view")
        self.pool = cache.shared_pool
        self.joint_cache = cache
        self._owns_cache = False

    @torch.no_grad()
    def bind_request(self, positive_prompt, negative_prompt, positive_pooled, negative_pooled, guidance):
        values = {
            "prompt": torch.cat((positive_prompt, negative_prompt), dim=0),
            "pooled": torch.cat((positive_pooled, negative_pooled), dim=0),
        }
        if guidance is not None:
            values["guidance"] = guidance.expand(2)
        for name, value in values.items():
            owned = getattr(self, name)
            if owned is None:
                setattr(self, name, value.detach().clone())
            else:
                if owned.shape != value.shape or owned.dtype != value.dtype:
                    raise ValueError("CFG conditioning layout changed")
                owned.copy_(value)
        self.requests += 1
        self.step_binds = 0

    @torch.no_grad()
    def bind_step(self, model_input):
        if model_input.shape != (1, self.input.shape[1], self.input.shape[2]):
            raise ValueError("CFG sparse input shape changed")
        self.input.copy_(model_input.expand(2, -1, -1))
        self.step_binds += 1

    def metadata(self):
        arrays = (self.input, self.prompt, self.pooled, self.guidance)
        return {
            "step_binds": self.step_binds,
            "lifetime_requests": self.requests,
            "input_and_conditioning_bytes": sum(t.numel() * t.element_size() for t in arrays if t is not None),
            "unique_kv_bytes": self.pool.owned_bytes(),
            "kv_allocation": "shared_B2_base_with_disjoint_serial_views",
            "per_layer_kv_pack_copies": 0,
            "dense_execution": "serial",
            "sparse_execution": "batched",
        }

    def release(self):
        if self._owns_cache:
            if self.joint_cache is not None:
                self.joint_cache.clear()
            self.pool.clear()
        self.joint_cache = None
        self.input = self.prompt = self.pooled = self.guidance = None
