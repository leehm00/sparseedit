# SPDX-License-Identifier: Apache-2.0
"""Complete-CFG velocity history and scheduler-numerics-preserving commit."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm_omni.diffusion.models.flux.paper_selector import paper_local_weight, select_paper_tokens
from vllm_omni.diffusion.models.longcat_image.sparseedit_runtime import LongCatSparseEditConfig


@dataclass(frozen=True)
class Selection:
    indices: torch.Tensor
    mask: torch.Tensor
    priority: torch.Tensor


class SparseEditVelocityHistory:
    """Track the two preceding complete combined-CFG scheduler velocities."""

    def __init__(self, config: LongCatSparseEditConfig) -> None:
        self.config = config
        self.velocities: list[torch.Tensor] = []
        self.flow_times: list[float] = []
        self.ages: torch.Tensor | None = None

    @staticmethod
    def flow_time(timestep: torch.Tensor | float) -> float:
        value = float(timestep.reshape(-1)[0].item()) if isinstance(timestep, torch.Tensor) else float(timestep)
        if not 0 <= value <= 1000:
            raise ValueError("native LongCat scheduler timestep must be in [0, 1000]")
        return value / 1000.0

    def record(self, complete_velocity: torch.Tensor, *, flow_time: float) -> None:
        if complete_velocity.ndim != 3 or complete_velocity.shape[0] != 1:
            raise ValueError(f"LongCat velocity must have shape [1, generated_tokens, channels], got {tuple(complete_velocity.shape)}")
        if self.velocities and self.velocities[-1].shape != complete_velocity.shape:
            raise ValueError("velocity shape changed within request")
        self.velocities.append(complete_velocity.detach().clone())
        self.velocities = self.velocities[-2:]
        self.flow_times.append(float(flow_time))
        self.flow_times = self.flow_times[-2:]
        if self.ages is None:
            self.ages = torch.zeros(complete_velocity.shape[:2], device=complete_velocity.device, dtype=torch.int64)

    def select(self, *, flow_time: float, warmup_flow_time: float, grid_height: int, grid_width: int,
               active_count: int | None = None) -> Selection | None:
        if len(self.velocities) < 2 or self.ages is None:
            return None
        if not 0 <= flow_time <= 1:
            raise ValueError("flow_time must be scheduler t/1000")
        count = active_count if active_count is not None else max(1, int(self.config.ratio * grid_height * grid_width))
        local_weight = paper_local_weight("forward", flow_time=flow_time, warmup_flow_time=warmup_flow_time)
        mask, priority, indices = select_paper_tokens(
            self.velocities[-1], self.velocities[-2], self.ages, count,
            grid_height, grid_width, local_weight=local_weight,
        )
        return Selection(indices=indices, mask=mask, priority=priority)

    def commit_sparse(self, positive: torch.Tensor, negative: torch.Tensor, indices: torch.Tensor, *, guidance_scale: float) -> torch.Tensor:
        """Form native CFG at active rows, retain latest inactive velocities."""
        if not self.velocities or self.ages is None:
            raise RuntimeError("sparse commit requires a complete preceding velocity")
        if positive.shape != negative.shape or positive.shape[1] != indices.numel():
            raise ValueError("active CFG predictions and indices have incompatible shapes")
        active = negative + guidance_scale * (positive - negative)
        complete = self.velocities[-1].clone()
        complete.scatter_(1, indices.reshape(1, -1, 1).expand_as(active), active)
        self.ages.add_(1)
        self.ages.scatter_(1, indices.reshape(1, -1), 0)
        return complete

    def commit_dense(self, positive: torch.Tensor, negative: torch.Tensor, *, guidance_scale: float) -> torch.Tensor:
        if positive.shape != negative.shape:
            raise ValueError("dense CFG branches must have matching generated shapes")
        if self.ages is not None:
            self.ages.zero_()
        return negative + guidance_scale * (positive - negative)


class SparseEditSchedulerWrapper:
    """Delegate unchanged scheduler stepping after complete velocity commit."""

    def __init__(self, scheduler, history: SparseEditVelocityHistory) -> None:
        self.scheduler = scheduler
        self.history = history

    def step(self, complete_velocity: torch.Tensor, timestep: torch.Tensor, latents: torch.Tensor, **kwargs):
        result = self.scheduler.step(complete_velocity, timestep, latents, **kwargs)
        self.history.record(complete_velocity, flow_time=self.history.flow_time(timestep))
        return result

    def __getattr__(self, name):
        return getattr(self.scheduler, name)


__all__ = ["Selection", "SparseEditSchedulerWrapper", "SparseEditVelocityHistory"]
