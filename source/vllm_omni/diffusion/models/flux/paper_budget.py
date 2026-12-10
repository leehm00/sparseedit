# SPDX-License-Identifier: Apache-2.0
"""Consumable velocity-deviation budget from full_method/current_v3."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math

import torch


EPSILON = 1e-8
ALPHA = 1.5
PROFILE_BUDGETS = {"aggressive": 0.02, "conservative": 0.01}


@dataclass(frozen=True)
class BudgetDecision:
    step: int
    action: str
    score: float
    balance_before: float
    balance_after: float
    ratio: float | None
    reason: str

    @property
    def compute_transformer(self) -> bool:
        return self.action != "reuse"

    @property
    def accumulate(self) -> float:
        return self.balance_after


class TensorBudgetController:
    """Choose one action from each pre-update latent and two used velocities."""

    def __init__(
        self,
        sigmas,
        *,
        profile_budgets=None,
        budget_scale=1.0,
        max_consecutive_reuse=None,
        fixed_reuse_steps=None,
        disable_refresh=False,
    ):
        scale = float(budget_scale)
        if isinstance(budget_scale, bool) or not math.isfinite(scale) or scale < 0.0:
            raise ValueError("budget_scale must be finite and nonnegative")
        if max_consecutive_reuse is not None and (
            isinstance(max_consecutive_reuse, bool)
            or not isinstance(max_consecutive_reuse, int)
            or max_consecutive_reuse < 0
        ):
            raise ValueError("max_consecutive_reuse must be None or a nonnegative integer")
        base = dict(PROFILE_BUDGETS if profile_budgets is None else profile_budgets)
        if not base or any(
            isinstance(v, bool) or not math.isfinite(float(v)) or float(v) < 0.0
            for v in base.values()
        ):
            raise ValueError("profile_budgets values must be finite and nonnegative")
        self.sigmas = tuple(float(value) for value in sigmas)
        if len(self.sigmas) != 29 or any(not math.isfinite(value) for value in self.sigmas):
            raise ValueError("29 finite normalized native sigmas required")
        if not (0 <= self.sigmas[-1] < self.sigmas[0] <= 1) or any(
            before <= after for before, after in zip(self.sigmas, self.sigmas[1:])
        ):
            raise ValueError("native sigmas must strictly decrease within [0,1]")
        self.ratios = (1.0,) + tuple(1 + self.sigmas[i] - self.sigmas[i - 1] for i in range(1, 28))
        if any(not 0 < ratio <= 1 for ratio in self.ratios):
            raise ValueError("paper scaling factor outside (0,1]")
        self._profile_budgets = {str(k): float(v) * scale for k, v in base.items()}
        self.budget_scale = scale
        self.max_consecutive_reuse = max_consecutive_reuse
        self.consecutive_reuse = 0
        if fixed_reuse_steps is not None:
            steps_list = [int(step_idx) for step_idx in fixed_reuse_steps]
            if any(
                isinstance(step_idx, bool) or not 8 <= step_idx < 28
                for step_idx in fixed_reuse_steps
            ):
                raise ValueError("fixed_reuse_steps entries must be integers in [8, 28)")
            self.fixed_reuse_steps: frozenset[int] | None = frozenset(steps_list)
        else:
            self.fixed_reuse_steps = None
        self.disable_refresh = bool(disable_refresh)
        self._custom_budgets = (profile_budgets is not None) or (scale != 1.0)
        self.initial_budget = self.balance = 0.0
        self.next_step = 0
        self.steps: list[BudgetDecision] = []
        self.profile: str | None = None
        self.hit_steps = 0

    def bind_profile(self, profile: str, *, warmup: int = 8) -> None:
        if warmup not in (4, 6, 8) or self.next_step != warmup or self.profile is not None or profile not in self._profile_budgets:
            raise ValueError(f"single routed profile binding requires completed actual W{warmup}")
        self.profile = profile
        self.initial_budget = self.balance = self._profile_budgets[profile]

    def score(self, step, latent, history) -> float:
        if self.steps[-1].action == "reuse":
            return ALPHA * self.steps[-1].score
        if len(history) < 2:
            raise ValueError("two complete used velocities required")
        older, previous = history[-2:]
        if previous.shape != latent.shape or older.shape != latent.shape:
            raise ValueError("complete history must match latent")
        residual = previous.float() - self.ratios[step - 1] * older.float()
        score = (
            abs(self.sigmas[step + 1] - self.sigmas[step])
            * torch.linalg.vector_norm(residual)
            / (torch.linalg.vector_norm(latent.float()) + EPSILON)
        )
        value = float(score.detach().cpu())
        if not math.isfinite(value) or value < 0:
            raise ValueError("nonfinite reuse score")
        return value

    def decide(self, step, latent, history, *, dense=None, score=None) -> BudgetDecision:
        if type(step) is not int or step != self.next_step or not 0 <= step < 28:
            raise ValueError("controller requires exactly consecutive steps 0..27")
        if dense is None:
            dense = step < 8 if self.disable_refresh else (step < 8 or step == 23)
        if not dense and self.profile is None:
            raise ValueError("paper budget requires a routed profile before sparse execution")
        before = self.balance
        if dense:
            action, score = "dense", 0.0
            reason = "warmup" if self.profile is None else "refresh23" if step == 23 else "refresh"
            self.consecutive_reuse = 0
        elif self.fixed_reuse_steps is not None:
            score = self.score(step, latent, history) if score is None else score
            if step in self.fixed_reuse_steps:
                action, reason = "reuse", "fixed_reuse_schedule"
                self.consecutive_reuse += 1
            else:
                action, reason = "sparse", "fixed_sparse_schedule"
                self.consecutive_reuse = 0
        else:
            score = self.score(step, latent, history) if score is None else score
            if self.max_consecutive_reuse is not None and self.consecutive_reuse >= self.max_consecutive_reuse:
                action, reason = "sparse", "max_consecutive_reuse"
                self.consecutive_reuse = 0
            elif score <= before:
                action, reason = "reuse", "budget_accept"
                self.consecutive_reuse += 1
            else:
                action, reason = "sparse", "budget_exhausted"
                self.consecutive_reuse = 0
        after = before - score if action == "reuse" else self.initial_budget
        result = BudgetDecision(step, action, score, before, after, self.ratios[step] if action == "reuse" else None, reason)
        self.balance = after
        self.next_step += 1
        self.steps.append(result)
        self.hit_steps += int(action == "reuse")
        return result

    def metadata(self):
        body = {
            "schema_version": 1,
            "kind": "paper_consumable_velocity_budget",
            "profile": self.profile,
            "B": self.initial_budget,
            "alpha": ALPHA,
            "epsilon": EPSILON,
            "sigmas": list(self.sigmas),
            "ratios": list(self.ratios),
            "r_definition": "1+sigma_i-sigma_(i-1)",
            "score_arithmetic": "FP32 operands, Frobenius norms over complete generated velocity/latent",
            "velocity_source": "immediate_previous_complete_scheduler_velocity",
            "prediction_cache": "unchanged on reuse; sparse merges into last computed per-position predictions",
            "steps": [asdict(row) for row in self.steps],
            "action_counts": {action: sum(row.action == action for row in self.steps) for action in ("dense", "sparse", "reuse")},
        }
        if (
            self._custom_budgets
            or self.max_consecutive_reuse is not None
            or self.fixed_reuse_steps is not None
            or self.disable_refresh
        ):
            body["budget_scale"] = self.budget_scale
            body["max_consecutive_reuse"] = self.max_consecutive_reuse
            body["fixed_reuse_steps"] = (
                sorted(self.fixed_reuse_steps) if self.fixed_reuse_steps is not None else None
            )
            body["disable_refresh"] = self.disable_refresh
        body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        return body
