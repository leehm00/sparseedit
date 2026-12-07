"""Bind one native Qwen graph to fresh numerical state on each session request."""
import torch

from track_h_qwen.frozen.flux.paper_budget import BudgetDecision
from track_h_qwen.frozen.qwen_image.sparseedit_native_pipeline import QwenSparseDenoiser
from track_h_qwen.frozen.qwen_image.sparseedit_native_runtime import QwenCacheArena


class H20QwenDenoiser(QwenSparseDenoiser):
    def __init__(self, pipeline, config, *, variant, forced=None, session=None):
        graph = variant == "graph"
        super().__init__(pipeline, config, mode="ready", freeze_text=True,
                         joint_cfg=variant != "serial", graph=variant != "serial", online=True)
        self.graph = graph
        self.eager_joint = variant == "eager"
        self.forced = forced
        self.session = session
        self.finite = []

    def _transformer_call(self, *args, **kwargs):
        if self.eager_joint or self.session is not None:
            if self.step == -1:
                self.conditions = {}
            if self.step in (-1, 0) and len(self.branch_order) < 2:
                if self.step == 0 and not self.branch_order:
                    masks = {name: value[1] for name, value in self.conditions.items()}
                    lengths = {name: value[0] for name, value in self.conditions.items()}
                    if self.session and "arena" in self.session:
                        self.arena = self.session["arena"]
                        if self.arena.lengths != lengths:
                            raise ValueError("Qwen session prompt lengths changed")
                        for name, mask in masks.items():
                            saved = self.arena.masks[name]
                            if (saved is None) != (mask is None) or mask is not None and not torch.equal(saved, mask):
                                raise ValueError("Qwen session attention mask changed")
                        self.arena._calibrated.clear()
                        self.compact_templates = self.session["templates"]
                        self._graph_pool = self.session["pool"]
                    else:
                        self.arena = QwenCacheArena(masks, lengths)
                elif len(self.branch_order) == (0 if self.step == -1 else 1):
                    self.conditions["positive" if self.step == -1 else "negative"] = (
                        kwargs["encoder_hidden_states"].shape[1], kwargs.get("encoder_hidden_states_mask"),
                    )
        return super()._transformer_call(*args, **kwargs)

    def _start_step(self, hidden_states=None):
        super()._start_step(hidden_states)
        if self.forced is None:
            return
        step, decision = self.forced[self.step]
        self.action = step.action
        self.indices = (torch.as_tensor(step.indices, dtype=torch.long, device=hidden_states.device)
                        if step.action == "sparse" else None)
        controller = self.online_policy.controller
        applied = BudgetDecision(**decision)
        controller.balance = applied.balance_after
        controller.hit_steps += int(applied.action == "reuse") - int(self.reuse_decision.action == "reuse")
        controller.steps[-1] = self.reuse_decision = applied
        self.trace_device_rows[-1] = (self.step, self.action, self._flow_times[self.step], self.indices)

    def _scheduler_step(self, *args, **kwargs):
        result = super()._scheduler_step(*args, **kwargs)
        if self.forced is not None:
            self.finite.append(torch.isfinite(result[0]).all())
        return result

    def release_context(self):
        if self.session is None:
            super().release_context()
        else:
            self.session.update(arena=self.arena, templates=self.compact_templates, pool=self._graph_pool)
