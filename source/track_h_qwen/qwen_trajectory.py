"""Opt-in, host-resident Qwen trajectory diagnostics."""

from dataclasses import asdict

import torch

from .frozen.flux.paper_budget import BudgetDecision
from .frozen.qwen_image.sparseedit_native_pipeline import QwenSparseDenoiser
from .frozen.qwen_image.sparseedit_native_runtime import QwenCacheArena
from .frozen.qwen_image.sparseedit_native_scheduler import native_cfg_rescale
from sparseedit_qwen_online_serial import QwenOnlineSerialGraph


def policy_trace_equal(left, right):
    return [(r["action"], r["indices"]) for r in left] == [
        (r["action"], r["indices"]) for r in right
    ]


def tie_boundary(priority, count):
    if not 0 < count <= priority.numel():
        raise ValueError("invalid selector budget")
    flat = priority.reshape(-1).float().cpu()
    order = torch.argsort(-flat, stable=True)
    threshold = flat[order[count - 1]].item()
    following = flat[order[count]].item() if count < len(order) else None
    tied = torch.nonzero(flat == threshold).flatten().tolist()
    selected = set(order[:count].tolist())
    return dict(threshold=threshold, next_score=following,
                margin=None if following is None else threshold - following,
                tied=tied, selected_tied=[i for i in tied if i in selected])


def force_decision(proposed, reference):
    if proposed.step != reference["step"]:
        raise ValueError("forced Qwen budget step mismatch")
    return BudgetDecision(**reference)


def host(tensor):
    return None if tensor is None else tensor.detach().to(device="cpu", copy=True)


def current_indices(runner):
    if runner.action == "full":
        return list(range(runner.generated_tokens))
    return [] if runner.indices is None else runner.indices.detach().cpu().tolist()


class TrajectoryHooks:
    def configure(self, arm, *, collect, force=None, probe=None):
        self.trajectory_arm = arm
        self.audit_enabled = collect
        self.forced = force
        self.probe = probe
        self.audit = []
        self.shadow_history = []
        self.terminal_joint_steps = []
        self._current_audit = None
        self._prompt_masks = {}
        self._prompt_lengths = {}

    def run(self, *args, **kwargs):
        self._prompt_masks = {"positive": kwargs.get("prompt_embeds_mask"),
                              "negative": kwargs.get("negative_prompt_embeds_mask")}
        self._prompt_lengths = {
            name: kwargs[field].shape[1] for name, field in (
                ("positive", "prompt_embeds"), ("negative", "negative_prompt_embeds")
            )
        }
        if self.trajectory_arm in ("varlen_eager", "masked_eager"):
            self.arena = QwenCacheArena(
                self._prompt_masks, self._prompt_lengths, attention=self.compact_attention,
            )
        result = super().run(*args, **kwargs)
        result.metadata.update(
            trajectory_arm=self.trajectory_arm,
            trajectory_instrumented=self.audit_enabled,
            forced_trajectory=self.forced is not None,
            stable_selector_ties="exact equal FP32 priority: ascending grid index",
            decision_history_dtype=("float32_cfg_shadow" if self.trajectory_arm == "fp32_decision"
                                    else "native_bfloat16_history_fp32_selector"),
            terminal_joint_steps=self.terminal_joint_steps,
            probe_step=self.probe[0] if self.probe is not None else None,
            probe_trace_divergence_step=self.probe[1] if self.probe is not None else None,
            probe_rule=self.probe[2] if self.probe is not None else None,
        )
        return result

    def _selection(self, history):
        if self.step < 8 or self.step == 23 or self.online_policy.active_count is None:
            return None
        return history.select(
            flow_time=self._flow_times[self.step],
            warmup_flow_time=self._warmup_flow_time,
            grid_height=self._grid_shape[0], grid_width=self._grid_shape[1],
            active_count=self.online_policy.active_count,
        )

    def _start_step(self, hidden_states=None):
        history = self.history
        original_velocities = history.velocities
        if self.trajectory_arm == "fp32_decision":
            history.velocities = self.shadow_history
        try:
            super()._start_step(hidden_states)
            proposed = self.reuse_decision
            if self.audit_enabled:
                selection = self._selection(history)
                priority = host(selection.priority) if selection is not None else None
                self._current_audit = dict(
                    step=self.step, proposed_action=self.action, proposed_indices=current_indices(self),
                    budget=asdict(proposed), selector_priority=priority,
                    selector_tie=(tie_boundary(priority, self.online_policy.active_count)
                                  if priority is not None else None),
                    history=[host(value) for value in history.velocities],
                    ages=host(history.ages),
                    latent_before=host(hidden_states[:, :self.generated_tokens]),
                    routing=self.online_policy.route,
                    stable_tie_rule="priority descending, grid index ascending",
                )
        finally:
            history.velocities = original_velocities
        if self.forced is not None:
            row = self.forced[self.step]
            self.action = row["action"]
            self.indices = (torch.tensor(row["indices"], device=hidden_states.device, dtype=torch.long)
                            if self.action == "sparse" else None)
            controller = self.online_policy.controller
            forced = force_decision(proposed, row["committed_budget"])
            controller.steps[-1] = forced
            controller.balance = forced.balance_after
            controller.hit_steps += int(forced.action == "reuse") - int(proposed.action == "reuse")
            self.reuse_decision = forced
            self.trace_device_rows[-1] = (
                self.step, self.action, self._flow_times[self.step],
                None if self.indices is None else self.indices.detach().clone(),
            )
        if self.audit_enabled:
            self._current_audit.update(action=self.action, indices=current_indices(self),
                                       committed_budget=asdict(self.reuse_decision))

    def _shadow_update(self, latents):
        if self.action == "reuse":
            complete = self.shadow_history[-1] * self.reuse_decision.ratio
        else:
            positive = self.branches["positive"].pending.float()
            negative = self.branches["negative"].pending.float()
            cfg = native_cfg_rescale(positive, negative, true_cfg_scale=self._true_cfg_scale)
            if self.action == "sparse":
                complete = self.shadow_history[-1].clone()
                complete.index_copy_(1, self.indices, cfg)
            else:
                complete = cfg
        if complete.shape != latents.shape:
            raise ValueError("FP32 decision shadow differs from the scheduler velocity layout")
        self.shadow_history = (self.shadow_history + [complete])[-2:]

    def _kv_samples(self):
        # Four canonical context rows and eight channels per K/V in each
        # layer. Coalesce into one small transfer per denoising step.
        rows, samples = [], []
        for branch, state in self.branches.items():
            cache = self.arena if self.arena is not None else state.cache
            for layer in range(len(self.pipeline.transformer.transformer_blocks)):
                value = cache.require(branch, layer)
                if value.image_tokens <= 0:
                    raise ValueError("trajectory KV audit lacks native image layout")
                text = value.text_tokens
                positions = [max(0, text - 1), text, text + value.generated_tokens // 2,
                             text + value.image_tokens - 1]
                index = torch.tensor(positions, dtype=torch.long, device=value.key.device)
                samples.extend([tensor[0].index_select(0, index)[:, :2, :8]
                                for tensor in (value.key, value.value)])
                rows.append(dict(branch=branch, layer=layer,
                                 layout=dict(text_tokens=text, image_tokens=value.image_tokens,
                                             generated_tokens=value.generated_tokens,
                                             shape=list(value.key.shape), sample_rows=positions,
                                             packed=self.arena is not None)))
        if not samples:
            return []
        samples = host(torch.stack(samples))
        for i, row in enumerate(rows):
            row.update(key_sample=samples[2*i], value_sample=samples[2*i + 1])
        return rows

    def _scheduler_step(self, noise_pred, timestep, latents, *args, **kwargs):
        if self.trajectory_arm == "fp32_decision":
            self._shadow_update(latents)
        if self.audit_enabled:
            row = self._current_audit
            row.update(positive=host(self.branches["positive"].pending),
                       negative=host(self.branches["negative"].pending),
                       native_pipeline_noise=host(noise_pred), kv=self._kv_samples())
        result = super()._scheduler_step(noise_pred, timestep, latents, *args, **kwargs)
        if self.audit_enabled:
            row.update(velocity=host(self.history.velocities[-1]), latent_after=host(result[0]),
                       ages_after=host(self.history.ages), routing=self.online_policy.route,
                       decision_velocity=(host(self.shadow_history[-1])
                                          if self.trajectory_arm == "fp32_decision" else None))
            self.audit.append(row)
        return result


class TrajectoryDenoiser(TrajectoryHooks, QwenSparseDenoiser):
    def __init__(self, pipeline, config, arm, *, collect=True, force=None, probe=None):
        base_arm = arm.removeprefix("forced_")
        masked = "masked" in base_arm
        joint = base_arm in (
            "varlen_eager", "varlen_graph", "masked_eager", "masked_graph", "fp32_decision",
        )
        super().__init__(
            pipeline, config, mode="ready", freeze_text=True,
            graph=joint, joint_cfg=joint,
            compact_attention="masked" if masked else "varlen",
            online=True,
        )
        if base_arm in ("varlen_eager", "masked_eager"):
            self.graph = False
        self.configure(base_arm, collect=collect, force=force, probe=probe)

    def _switch_to_joint(self):
        # Transfer the calibrated serial cache one layer at a time so two full
        # arenas never coexist. The prospective graph then sees the packed KV.
        arena = QwenCacheArena(
            self._prompt_masks, self._prompt_lengths, attention=self.compact_attention,
        )
        for layer in range(len(self.pipeline.transformer.transformer_blocks)):
            for name, branch_state in self.branches.items():
                source = branch_state.cache.layers.pop((name, layer))
                arena.store(name, layer, source.key, source.value,
                            image_tokens=source.image_tokens, generated_tokens=source.generated_tokens,
                            text_tokens=source.text_tokens)
        self.arena = arena
        self.joint_cfg = True
        self.graph = self.trajectory_arm == "prefix_b1_varlen_graph"

    def _forward(self, branch, **kwargs):
        if self.action == "sparse" and branch == "positive":
            terminal = self.trajectory_arm in (
                "b1_decision_terminal_b2", "b1_decision_terminal_b2_masked",
            ) and self.step == 27
            probe = self.probe is not None and self.step == self.probe[0]
            if terminal or probe:
                if probe and self.audit_enabled:
                    self._current_audit["probe_kv_before"] = self._kv_samples()
                self._switch_to_joint()
                if probe and self.audit_enabled:
                    self._current_audit["probe_packed_kv_before"] = self._kv_samples()
                if terminal:
                    self.terminal_joint_steps.append(self.step)
        return super()._forward(branch, **kwargs)


class TrajectorySerialGraph(TrajectoryHooks, QwenOnlineSerialGraph):
    def __init__(self, pipeline, config, *, collect=True):
        super().__init__(pipeline, config)
        self.configure("serial_graph", collect=collect)


def make_denoiser(model, config, arm, *, collect=True, force=None, probe=None):
    if arm == "serial_graph":
        return TrajectorySerialGraph(model, config, collect=collect)
    return TrajectoryDenoiser(model, config, arm, collect=collect, force=force, probe=probe)
