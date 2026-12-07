# SPDX-License-Identifier: Apache-2.0
"""Stable LongCat graph buffers and real CUDA graph replay.

Only the model forward is captured. Selector, scheduler, velocity history and
controller stay outside. Capture trials write only idempotent model/cache state
already bound for the current step and never advance request history.
"""

from __future__ import annotations

from typing import Callable

import torch


class LongCatStableBuffers:
    def __init__(self, active_count: int, channels: int, axes: int, dtype: torch.dtype, device: torch.device, *, text_tokens: int = 0, text_channels: int = 0, position_dtype: torch.dtype = torch.float32, timestep_dtype: torch.dtype | None = None) -> None:
        if active_count <= 0 or channels <= 0 or axes <= 0:
            raise ValueError("stable buffer dimensions must be positive")
        self.latents = torch.empty((1, active_count, channels), dtype=dtype, device=device)
        self.indices = torch.empty((active_count,), dtype=torch.long, device=device)
        self.ids = torch.empty((active_count, axes), dtype=position_dtype, device=device)
        self.timestep = torch.empty((1,), dtype=timestep_dtype or dtype, device=device)
        self.text = torch.empty((1, text_tokens, text_channels), dtype=dtype, device=device) if text_tokens else None
        self.text_ids = torch.empty((text_tokens, axes), dtype=position_dtype, device=device) if text_tokens else None
        self.graph = None
        self.graph_output = None

    def bind(self, latents: torch.Tensor, indices: torch.Tensor, timestep: torch.Tensor, ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if latents.shape != self.latents.shape:
            raise ValueError("bound compact latents have the wrong shape")
        if indices.numel() != self.indices.numel():
            raise ValueError("bound active indices have the wrong shape")
        self.latents.copy_(latents.detach())
        self.indices.copy_(indices.detach().reshape(-1))
        self.timestep.copy_(timestep.detach().reshape(1))
        if ids is not None:
            self.ids.copy_(ids.detach())
        return self.latents, self.indices, self.timestep, self.ids

    def pointers(self) -> dict[str, int]:
        names = ["latents", "indices", "ids", "timestep"] + (["text", "text_ids"] if self.text is not None else [])
        return {name: getattr(self, name).data_ptr() for name in names}

    def bind_condition(self, text: torch.Tensor, text_ids: torch.Tensor) -> None:
        if self.text is None or self.text_ids is None:
            raise RuntimeError("condition buffers were not allocated")
        if text.shape != self.text.shape or text_ids.shape != self.text_ids.shape:
            raise ValueError("condition shape differs from captured branch; no padding is allowed")
        self.text.copy_(text.detach())
        self.text_ids.copy_(text_ids.detach())

    def capture(self, forward: Callable[[], torch.Tensor], *, warmup_trials: int = 2, allow_fallback: bool = False) -> None:
        if self.latents.device.type != "cuda":
            raise RuntimeError("CUDA graph capture requires CUDA stable buffers")
        try:
            stream = torch.cuda.Stream(device=self.latents.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(warmup_trials):
                    forward()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.graph_output = forward()
        except Exception:
            self.graph = None
            self.graph_output = None
            if not allow_fallback:
                raise

    def replay(self) -> torch.Tensor:
        if self.graph is None or self.graph_output is None:
            raise RuntimeError("no captured LongCat graph is available")
        self.graph.replay()
        return self.graph_output


__all__ = ["LongCatStableBuffers"]
