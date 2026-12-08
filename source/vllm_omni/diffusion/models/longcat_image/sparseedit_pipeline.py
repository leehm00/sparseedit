# SPDX-License-Identifier: Apache-2.0
"""Native LongCat pipeline wrappers for compact SparseEdit transformer calls.

The installed pipeline retains preprocessing, seeded VAE handling, its exact CFG
equation and scheduler stepping. Only its transformer and scheduler calls are
temporarily intercepted for the duration of one native pipeline invocation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from vllm_omni.diffusion.models.longcat_image.sparseedit_buffers import LongCatStableBuffers
from vllm_omni.diffusion.models.longcat_image.sparseedit_runtime import (
    LongCatSparseEditConfig,
    LongCatSparseKVCache,
    sparse_model_call,
)
from vllm_omni.diffusion.models.longcat_image.sparseedit_scheduler import SparseEditVelocityHistory
from vllm_omni.diffusion.models.longcat_image.sparseedit_trace import FixedMaskTrace, TraceStep


@dataclass
class DeviceEventTimer:
    enabled: bool
    events: list[tuple[str, Any, Any]] = field(default_factory=list)

    def mark(self, name: str) -> None:
        if self.enabled:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            self.events.append((name, start, end))

    def end(self) -> None:
        if self.enabled and self.events:
            self.events[-1][2].record()

    def milliseconds(self) -> list[dict[str, float | str]]:
        if not self.events:
            return []
        torch.cuda.synchronize()
        return [{"name": name, "milliseconds": start.elapsed_time(end)} for name, start, end in self.events]


@dataclass
class DenoisingResult:
    output: Any
    trace: FixedMaskTrace
    metadata: dict[str, Any]


@dataclass
class _BranchState:
    cache: LongCatSparseKVCache
    pending: torch.Tensor | None = None


class LongCatSparseDenoiser:
    """One request-scoped native pipeline transformer/scheduler interception."""

    def __init__(self, pipeline, config: LongCatSparseEditConfig, *, mode: str = "direct",
                 graph: bool = False, graph_fallback: bool = False, online: bool = False,
                 online_budget_scale: float = 1.0, online_max_consecutive_reuse: int | None = None) -> None:
        if mode not in ("direct", "inplace", "ready"):
            raise ValueError("unsupported LongCat execution mode")
        self.pipeline = pipeline
        self.config = config
        self.mode = mode
        self.graph = graph
        self.graph_fallback = graph_fallback
        self.online = online
        self.online_budget_scale = float(online_budget_scale)
        self.online_max_consecutive_reuse = online_max_consecutive_reuse
        self.online_policy = None
        self.reuse_decision = None
        self.history = SparseEditVelocityHistory(config)
        self.branches = {"positive": _BranchState(LongCatSparseKVCache(mode)), "negative": _BranchState(LongCatSparseKVCache(mode))}
        self.timer = DeviceEventTimer(False)
        self.step = -1
        self.action = "full"
        self.indices: torch.Tensor | None = None
        self.full_img_ids: torch.Tensor | None = None
        self.generated_tokens = 0
        self.reference_tokens = 0
        self.trace_device_rows: list[tuple[int, str, float, torch.Tensor | None]] = []
        self.branch_order: list[str] = []
        self.admission: list[dict[str, torch.Tensor]] = []
        self.graph_buffers: dict[str, LongCatStableBuffers] = {}
        self.graph_replays = {"positive": 0, "negative": 0}
        self.graph_fallbacks: list[str] = []
        self.capture_step_indices: set[int] = set()
        self.fixed_trace: FixedMaskTrace | None = None
        self._flow_times: list[float] | None = None
        self._warmup_flow_time: float | None = None
        self._grid_shape: tuple[int, int] | None = None
        self._fixed_indices: list[torch.Tensor | None] | None = None
        self._reference_latents: torch.Tensor | None = None
        self._original_transformer_forward = None
        self._original_scheduler_step = None

    def reset_for_session_request(self) -> None:
        """Reset per-request state while preserving captured CUDA graphs and ready KV arena."""
        for state in self.branches.values():
            state.pending = None
            if self.mode != "ready":
                state.cache.reset_request()
        self.history = SparseEditVelocityHistory(self.config)
        self.timer = DeviceEventTimer(False)
        self.step = -1
        self.action = "full"
        self.indices = None
        self.online_policy = None
        self.reuse_decision = None
        self.trace_device_rows = []
        self.branch_order = []
        self.admission = None
        self.capture_step_indices = set()
        self.graph_replays = {"positive": 0, "negative": 0}
        self.graph_fallbacks = []
        self.fixed_trace = None
        self._flow_times = None
        self._warmup_flow_time = None
        self._fixed_indices = None
        self._reference_latents = None
        self._original_transformer_forward = None
        self._original_scheduler_step = None

    def _timesteps(self) -> torch.Tensor:
        timesteps = getattr(self.pipeline.scheduler, "timesteps", None)
        if timesteps is None or len(timesteps) != self.config.num_steps:
            raise RuntimeError("native LongCat scheduler must expose exactly 28 timesteps")
        return timesteps

    def _start_step(self, latents) -> None:
        self.step += 1
        flow_time = self._flow_times[self.step]
        warmup_flow_time = self._warmup_flow_time
        self.action = "full" if self.step in self.config.dense_steps else "sparse"
        if self.online_policy is not None:
            self.reuse_decision = self.online_policy.decide(self.step, latents, self.history.velocities)
            action = self.reuse_decision.action
            self.action = "full" if action == "dense" else action
        if self.fixed_trace is not None:
            row = self.fixed_trace.steps[self.step]
            self.action = row.action
            self.indices = self._fixed_indices[self.step]
        elif self.action in ("full", "reuse"):
            self.indices = None
        else:
            height, width = self._grid_shape
            selection = self.history.select(
                flow_time=flow_time, warmup_flow_time=warmup_flow_time, grid_height=height, grid_width=width,
                active_count=self.online_policy.active_count if self.online_policy is not None else None,
            )
            if selection is None:
                raise RuntimeError(f"sparse step {self.step} lacks two complete CFG velocities")
            self.indices = selection.indices[0]
        # Device tensor retained for both branches; no CPU trace copies here.
        self.trace_device_rows.append((self.step, self.action, flow_time, None if self.indices is None else self.indices.detach().clone()))

    def _branch(self, encoder_hidden_states: torch.Tensor) -> str:
        # Native call order is cond then uncond. This also works when text lengths
        # differ and never assumes/pads a common condition shape.
        expected = ("positive", "negative")
        branch = expected[len(self.branch_order)]
        self.branch_order.append(branch)
        return branch

    def _prepare_branch(self, branch: str, hidden_states: torch.Tensor, img_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.action == "full":
            return hidden_states, img_ids
        assert self.indices is not None
        indices = self.indices.to(hidden_states.device)
        return hidden_states.index_select(1, indices), img_ids.index_select(0, indices)

    def _forward(self, branch: str, **kwargs) -> torch.Tensor:
        state = self.branches[branch]
        if self.action == "reuse":
            state.pending = self.history.velocities[-1]
            return state.pending
        hidden_states, img_ids = self._prepare_branch(branch, kwargs["hidden_states"], kwargs["img_ids"])
        call = dict(kwargs)
        call["hidden_states"], call["img_ids"] = hidden_states, img_ids
        if call["timestep"].ndim == 0:
            call["timestep"] = call["timestep"].reshape(1)
        if self.graph and self.action == "sparse":
            # Buffers own every changing model input including conditioning.
            if branch not in self.graph_buffers:
                self.graph_buffers[branch] = LongCatStableBuffers(
                    hidden_states.shape[1], hidden_states.shape[2], img_ids.shape[1], hidden_states.dtype, hidden_states.device,
                    text_tokens=call["encoder_hidden_states"].shape[1], text_channels=call["encoder_hidden_states"].shape[2], position_dtype=img_ids.dtype, timestep_dtype=call["timestep"].dtype,
                )
            buffers = self.graph_buffers[branch]
            buffers.bind(hidden_states, self.indices, kwargs["timestep"], img_ids)
            buffers.bind_condition(call["encoder_hidden_states"], call["txt_ids"])
            call.update(hidden_states=buffers.latents, img_ids=buffers.ids, timestep=buffers.timestep, encoder_hidden_states=buffers.text, txt_ids=buffers.text_ids)
            indices = buffers.indices
        else:
            indices = self.indices
        def forward():
            return sparse_model_call(
                self.pipeline.transformer, cache=state.cache, branch=branch, mode="dense" if self.action == "full" else "sparse",
                active_indices=indices, generated_tokens=self.generated_tokens, reference_tokens=self.reference_tokens,
                full_img_ids=self.full_img_ids, native_call=self._original_transformer_forward, **call,
            )
        if self.graph and self.action == "sparse":
            buffers = self.graph_buffers[branch]
            if buffers.graph is None:
                try:
                    buffers.capture(forward, allow_fallback=self.graph_fallback)
                except Exception as error:
                    if not self.graph_fallback:
                        raise
                    self.graph_fallbacks.append(f"{branch}:{type(error).__name__}:{error}")
                else:
                    if buffers.graph is not None:
                        self.capture_step_indices.add(self.step)
            if buffers.graph is not None:
                prediction = buffers.replay()
                self.graph_replays[branch] += 1
            else:
                prediction = forward()
        else:
            prediction = forward()
        state.pending = prediction
        return prediction

    def _transformer_call(self, *args, **kwargs):
        if args:
            raise RuntimeError("native LongCat transformer wrapper expects keyword arguments")
        if self.full_img_ids is None:
            self.full_img_ids = kwargs["img_ids"].clone()
            self.generated_tokens = kwargs["hidden_states"].shape[1] // 2
            self.reference_tokens = kwargs["hidden_states"].shape[1] - self.generated_tokens
            if self.reference_tokens <= 0:
                raise ValueError("LongCat SparseEdit requires a reference image")
            ids = self.full_img_ids[:self.generated_tokens]
            height = int(ids[:, 1].max().item() - ids[:, 1].min().item() + 1)
            width = int(ids[:, 2].max().item() - ids[:, 2].min().item() + 1)
            if height * width != self.generated_tokens:
                raise ValueError("generated LongCat IDs do not describe a rectangular grid")
            self._grid_shape = (height, width)
        elif self._flow_times is None:
            if kwargs["img_ids"].shape != self.full_img_ids.shape:
                raise ValueError("native LongCat image IDs changed shape across warm session requests")
            self.full_img_ids.copy_(kwargs["img_ids"])
            ids = self.full_img_ids[:self.generated_tokens]
            height = int(ids[:, 1].max().item() - ids[:, 1].min().item() + 1)
            width = int(ids[:, 2].max().item() - ids[:, 2].min().item() + 1)
            if (height, width) != self._grid_shape:
                raise ValueError("native LongCat grid shape changed across warm session requests")

        if self._flow_times is None:
            device = kwargs["hidden_states"].device
            self._flow_times = self._timesteps().detach().to("cpu", torch.float32).div(1000).tolist()
            if self.online:
                from track_h_qwen.frozen.qwen_image.sparseedit_native_scheduler import QwenOnlinePolicy

                sigmas = self.pipeline.scheduler.sigmas.detach().to("cpu", torch.float32).tolist()
                self.online_policy = QwenOnlinePolicy(
                    sigmas,
                    budget_scale=self.online_budget_scale,
                    max_consecutive_reuse=self.online_max_consecutive_reuse,
                )
                self._flow_times = sigmas[:-1]
                self._reference_latents = kwargs["hidden_states"][:, self.generated_tokens:]
            self._warmup_flow_time = self._flow_times[self.config.warmup_steps]
            if self.fixed_trace is not None:
                if self.fixed_trace.generated_tokens != self.generated_tokens:
                    raise ValueError("fixed LongCat trace generated token count mismatch")
                if self.fixed_trace.active_count != max(1, int(self.config.ratio * self.generated_tokens)):
                    raise ValueError("fixed LongCat trace ratio/active count mismatch")
                for row in self.fixed_trace.steps:
                    expected_action = "full" if row.step in self.config.dense_steps else "sparse"
                    if row.action != expected_action:
                        raise ValueError("fixed trace action differs from current protocol")
                self._fixed_indices = [None if row.action == "full" else torch.tensor(row.indices, dtype=torch.long, device=device) for row in self.fixed_trace.steps]
            else:
                self._fixed_indices = None
        if len(self.branch_order) == 0:
            self._start_step(kwargs["hidden_states"][:, :self.generated_tokens])
            if not self.timer.enabled and kwargs["hidden_states"].device.type == "cuda":
                self.timer.enabled = True
            self.timer.mark(f"step{self.step}:bind+2forwards+cfg_commit")
        if len(self.branch_order) >= 2:
            raise RuntimeError("native LongCat made more than two CFG transformer calls")
        branch = self._branch(kwargs["encoder_hidden_states"])
        prediction = self._forward(branch, **kwargs)
        return (prediction,) if kwargs.get("return_dict", True) is False else Transformer2DModelOutput(sample=prediction)

    def _scheduler_step(self, noise_pred, timestep, latents, *args, **kwargs):
        if self.step < 0 or len(self.branch_order) != 2:
            raise RuntimeError("scheduler commit requires two real LongCat CFG predictions")
        if self.action == "reuse":
            complete = (self.history.velocities[-1].float() * self.reuse_decision.ratio).to(latents.dtype)
            self.history.ages.add_(1)
        elif self.action == "sparse":
            if self.indices is None:
                raise RuntimeError("sparse scheduler commit has no active indices")
            complete = self.history.commit_sparse(self.branches["positive"].pending, self.branches["negative"].pending, self.indices, guidance_scale=self.pipeline.guidance_scale)
        else:
            complete = noise_pred
            if self.history.ages is not None:
                self.history.ages.zero_()
        if self.online_policy is not None:
            self.online_policy.observe(
                self.step, latents, complete, self._reference_latents,
                self.full_img_ids[:self.generated_tokens], self.full_img_ids[self.generated_tokens:],
            )
        self.timer.end()
        result = self._original_scheduler_step(complete, timestep, latents, *args, **kwargs)
        self.history.record(complete, flow_time=self._flow_times[self.step])
        if self.admission is not None:
            self.admission.append({
                "step": torch.tensor(self.step), "latents": result[0].detach().cpu().clone(),
                "positive_velocity": self.branches["positive"].pending.detach().cpu().clone(),
                "negative_velocity": self.branches["negative"].pending.detach().cpu().clone(),
                "complete_velocity": complete.detach().cpu().clone(),
            })
        self.branch_order.clear()
        self.branches["positive"].pending = self.branches["negative"].pending = None
        return result

    def run(self, *pipeline_args, identity=None, source_hashes=None, fixed_trace: FixedMaskTrace | None = None, admission_tensors: bool = False, **pipeline_kwargs) -> DenoisingResult:
        if fixed_trace is not None:
            if self.online:
                raise ValueError("Online LongCat requests compute their own action trace")
            fixed_trace.validate()
            if len(fixed_trace.steps) != self.config.num_steps:
                raise ValueError("fixed LongCat trace must contain 28 steps")
        if self.step != -1:
            raise RuntimeError("denoiser is request-scoped; construct a new one for each request")
        self.fixed_trace = fixed_trace
        self.admission = [] if admission_tensors else None
        self._flow_times = None
        self._warmup_flow_time = None
        self._fixed_indices = None
        self.capture_step_indices = set()
        self._original_scheduler_step = self.pipeline.scheduler.step
        transformer = self.pipeline.transformer
        scheduler = self.pipeline.scheduler
        self._original_transformer_forward = transformer.forward
        transformer.forward = self._transformer_call
        scheduler.step = self._scheduler_step
        started = time.perf_counter()
        try:
            output = self.pipeline(*pipeline_args, **pipeline_kwargs)
        finally:
            transformer.forward = self._original_transformer_forward
            scheduler.step = self._original_scheduler_step
        if self.step != 27 or self.branch_order:
            raise RuntimeError(f"incomplete native LongCat denoising: last step {self.step}")
        trace_rows = [
            TraceStep(step, action, list(range(self.generated_tokens)) if action == "full"
                      else [] if action == "reuse" else indices.cpu().tolist(), flow_time)
            for step, action, flow_time, indices in self.trace_device_rows
        ]
        active = self.online_policy.active_count if self.online_policy is not None else len(trace_rows[8].indices)
        trace = FixedMaskTrace.create(model_family="longcat-image-edit", generated_tokens=self.generated_tokens,
                                      active_count=active, steps=trace_rows, identity=identity, source_hashes=source_hashes)
        metadata = {
            "mode": self.mode, "arithmetic": "native_common", "device_events": self.timer.milliseconds(),
            "denoising_wall_seconds": time.perf_counter() - started,
            "graph_requested": self.graph,
            "graph_replays": self.graph_replays,
            "capture_step_indices": sorted(self.capture_step_indices),
            "graph_fallbacks": self.graph_fallbacks,
            "reference_tokens_stale_until_refresh": True,
            "velocity_reuse": "paper_k_plus_b" if self.online else "inactive_rows_only_no_step_skip",
            "routing": self.online_policy.route if self.online else None,
            "budget": self.online_policy.controller.metadata() if self.online else None,
        }
        if self.admission is not None:
            metadata["admission_tensors"] = self.admission
        return DenoisingResult(output, trace, metadata)


__all__ = ["DenoisingResult", "DeviceEventTimer", "LongCatSparseDenoiser"]
