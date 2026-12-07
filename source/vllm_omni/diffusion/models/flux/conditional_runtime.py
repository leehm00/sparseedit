# SPDX-License-Identifier: Apache-2.0
"""Experimental single-device FLUX execution policies."""

from dataclasses import dataclass, field, replace

import torch
from torch.nn import functional as F


def bind_nonpad_text_end(config, tokenizer, prompts):
    """Read original padding positions from both T5 prompts on the CPU."""
    if tokenizer.padding_side != "right" or tokenizer.pad_token_id is None:
        return config
    token_ids = tokenizer(prompts, padding=False, truncation=False).input_ids
    end = max(
        (i + 1 for row in token_ids for i, token in enumerate(row) if token != tokenizer.pad_token_id),
        default=0,
    )
    return replace(config, sparseedit_nonpad_text_end=end)


def resolve_active_text_tokens(cap: int | None, nonpad_end: int | None, full: int) -> int:
    """Use the full sequence when any non-padding position could be frozen."""
    if cap is None or nonpad_end is None or nonpad_end > cap:
        return full
    return min(cap, full)


def split_output_projection(attn, mlp, weight, bias):
    """Multiply disjoint views of one projection matrix without packing activations."""
    a = attn.shape[-1]
    out = F.linear(attn, weight[:, :a], bias)
    return out.flatten(0, -2).addmm_(mlp.flatten(0, -2), weight[:, a:].T).view_as(out)


def allow_full_joint_cfg(headroom, *, rows, width, element_size, missing_kv_bytes):
    # Budget the extra batch lane across QKV, FFN, modulation and attention.
    # CUDA workspace and allocator fragmentation have a separate 1 GiB reserve.
    transient = 32 * rows * width * element_size
    return headroom >= missing_kv_bytes + transient + (1 << 30)


@dataclass
class CalibrationPolicy:
    mode: str
    warmup: int = 8
    envelope: float = 0.0
    last_calibration: int | None = None
    prefixes: list[dict] = field(default_factory=list)
    drift: list[dict] = field(default_factory=list)

    @property
    def early(self):
        return self.mode in {"warmup", "both", "local6", "local6_20"}

    @property
    def early_steps(self):
        if not self.early:
            return ()
        return (5,) if self.mode in {"local6", "local6_20"} else (3, 5)

    @property
    def dynamic_refresh(self):
        return self.mode in {"refresh", "both"}

    def observe_prefix(self, step, stats):
        if stats is not None:
            self.prefixes.append(dict(W=step + 1, **stats))
            max_edit = {"local6": 0.15, "local6_20": 0.20}.get(self.mode, 0.45)
            if (
                step in self.early_steps and step + 1 < self.warmup and stats["profile"] == "aggressive"
                and stats["C"] <= 0.65 and stats["A"] <= max_edit
            ):
                self.warmup = step + 1
        if step == self.warmup - 1:
            self.last_calibration = step

    def should_refresh(self, step, residual):
        self.envelope += residual
        previous = self.last_calibration if self.last_calibration is not None else self.warmup - 1
        refresh = step - previous >= 7 and self.envelope >= 0.10
        self.drift.append(dict(step=step, residual=residual, cumulative=self.envelope, refresh=refresh))
        if refresh:
            self.last_calibration = step
            self.envelope = 0.0
        return refresh


def pack_projection_input(attn, mlp):
    """Write GELU into the packed activation while preserving both GEMMs."""
    a = attn.shape[-1]
    packed = attn.new_empty((*attn.shape[:-1], a + mlp.shape[-1]))
    packed[..., :a].copy_(attn)
    torch.ops.aten.gelu.out(mlp, approximate="tanh", out=packed[..., a:])
    return packed
