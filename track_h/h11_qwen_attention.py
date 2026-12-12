# SPDX-License-Identifier: Apache-2.0
"""Paired Qwen Joint-CFG attention experiments on one H20 per resolution."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import importlib
import json
import os
from random import Random
from statistics import mean

from h8_hopper_followups import _ensure_source_on_path, _scheduler_step_profiler
from hopper_io import write
from run_stage import (
    ASSETS,
    SEED,
    cell,
    check_no_foreign_cuda_process,
    cohort,
    frozen_cases,
    qwen_dense,
    qwen_model,
    qwen_sparse,
    record,
    second_order,
)

VARLEN = "varlen_joint_cfg_b2"
MASKED = "masked_joint_cfg_b2"
FORCED = {MASKED + "_cudnn": "CUDNN_ATTENTION", MASKED + "_efficient": "EFFICIENT_ATTENTION"}
ONLINE = ("online_kb", "online_kb_masked")


@contextmanager
def compact_backend(backend, observations):
    """Restrict SDPA only inside Qwen's compact joint forward, including capture."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from track_h_qwen.native import patch
    from track_h_qwen.frozen.qwen_image.sparseedit_native_runtime import QwenCompactPlan

    def wrap(original):
        def forward(plan, branch):
            if branch != "joint" or (backend and plan.packed):
                raise ValueError("expected Joint-CFG and an SDPA mask for forced backends")
            if not observations:
                arena = plan.arena
                mask = arena.attention_mask
                observations.update(
                    layout=arena.attention,
                    query_tokens=plan.latents.shape[1],
                    text_lengths=dict(arena.lengths),
                    context_lengths=list(arena.context_lengths) if plan.packed else [mask.shape[-1]] * 2,
                    mask_shape=list(mask.shape) if mask is not None else None,
                    mask_stride=list(mask.stride()) if mask is not None else None,
                    dtype=str(plan.latents.dtype),
                )
            with sdpa_kernel(getattr(SDPBackend, backend)) if backend else nullcontext():
                return original(plan, branch)

        return forward

    with patch(QwenCompactPlan, "forward", wrap):
        yield


def trace_id(trace):
    canonical = [(step.action, step.indices) for step in trace.steps]
    return hashlib.sha256(json.dumps(canonical, separators=(",", ":")).encode()).hexdigest()


def _paired_change(reference, candidate):
    """Negative percentages mean lower latency. Resample paired input images."""
    if not reference or len(reference) != len(candidate) or min(reference + candidate) <= 0:
        raise ValueError("positive paired times required")

    def change(indices):
        return 100 * (sum(candidate[i] for i in indices) / sum(reference[i] for i in indices) - 1)

    indices = range(len(reference))
    rng = Random(SEED)
    draws = sorted(change(rng.choices(indices, k=len(indices))) for _ in range(5000))
    return dict(
        reference_ms=mean(reference),
        candidate_ms=mean(candidate),
        delta_ms=mean(b - a for a, b in zip(reference, candidate, strict=True)),
        change_pct=change(indices),
        ci95_pct=[draws[124], draws[4874]],
        candidate_wins=sum(b < a for a, b in zip(reference, candidate, strict=True)),
    )


def paired_results(rows, *, split, reference, candidate, expected, fixed):
    groups = {reference: {}, candidate: {}}
    devices = set()
    for row in rows:
        if row["split"] != split or row["arm"] not in groups:
            continue
        group = groups[row["arm"]]
        source = row["source_id"]
        if not source or source in group:
            raise ValueError("missing or duplicated paired source")
        group[source] = row
        if not row["gpu_uuid"]:
            raise ValueError("missing paired GPU UUID")
        devices.add((row["gpu_uuid"], row["resolution"], row["ratio"]))
    left, right = groups.values()
    if len(devices) != 1 or len(left) != expected or left.keys() != right.keys():
        raise ValueError("requires complete same-UUID, same-resolution, same-budget pairs")
    pairs = [(left[k], right[k]) for k in sorted(left)]
    exact = sum(a["trace_id"] == b["trace_id"] for a, b in pairs)
    if fixed and exact != expected:
        raise ValueError("fixed attention comparison changed actions or indices")
    if any(a["case_tag"] != b["case_tag"] or a["instruction"] != b["instruction"] for a, b in pairs):
        raise ValueError("paired instructions differ")

    def times(field):
        return _paired_change([a[field] for a, b in pairs], [b[field] for a, b in pairs])

    return dict(
        split=split,
        reference=reference,
        candidate=candidate,
        n=expected,
        same_trajectory=exact,
        same_png=sum(a["png_sha256"] == b["png_sha256"] for a, b in pairs),
        request=times("request_wall_ms"),
        sparse=times("sparse_step_ms"),
        full=times("dense_step_ms"),
    )


def _unsupported(exc):
    return any(
        part in str(exc).lower()
        for part in (
            "no available kernel",
            "no viable backend",
            "no execution plans support",
            "cudnn_status_not_supported",
            "no suitable kernel",
            "no matching engine",
        )
    )


def execute_h11(shard, out, model, formal):
    _ensure_source_on_path()
    import torch
    from PIL import Image
    from track_h_qwen.native import patch

    if shard not in ("qwen-attention-768", "qwen-attention-1024"):
        raise ValueError(f"unknown H11 shard {shard}")
    side = int(shard.rsplit("-", 1)[-1])
    out.mkdir(parents=True, exist_ok=True)
    check_no_foreign_cuda_process()
    cal = frozen_cases(ASSETS / "qwen", "calibration")
    held = frozen_cases(ASSETS / "qwen", "test")
    cohort(cal, frozen_cases(ASSETS / "qwen_independent6", "calibration"), held)
    pipeline, identity = qwen_model(torch, model)
    write(out / "model.json", identity)
    module = importlib.import_module(type(pipeline).__module__)
    rows, comparisons, profiles, unsupported = [], [], {}, {}
    options = dict(height=side, width=side, num_inference_steps=28, true_cfg_scale=4.0, guidance_scale=1.0)

    def run(case, image, split, arm, trace=None, *, profile=False):
        backend = FORCED.get(arm)
        kwargs = dict(options, generator=torch.Generator(device="cuda").manual_seed(SEED))
        target = cell(out, side, split, 0.2, 0, case["case_tag"], arm)
        if arm == "dense":
            wall, timing = qwen_dense(torch, pipeline, kwargs, image, case["instruction"], target, False)
        else:
            holder, observed = {}, {}
            profiler = (
                _scheduler_step_profiler(
                    torch,
                    pipeline,
                    target_step=10,
                    label=arm,
                    result_holder=holder,
                )
                if profile
                else nullcontext()
            )
            with compact_backend(backend, observed), profiler:
                wall, timing, actual = qwen_sparse(
                    torch,
                    pipeline,
                    kwargs,
                    image,
                    case["instruction"],
                    target,
                    0.2,
                    MASKED if backend else arm,
                    trace,
                    paired_graph_pool=trace is not None,
                )
            if not observed:
                raise ValueError(f"{arm} did not execute the compact joint path")
            if profile:
                if not holder.get("profile", {}).get("total_cuda_ms"):
                    raise RuntimeError("H11 step 10 has no CUDA kernel evidence")
                profiles[arm] = dict(geometry=observed, requested_sdpa=backend, **holder["profile"])
                return
            timing.update(trace_id=trace_id(actual), geometry=observed, requested_sdpa=backend)
        rows.append(
            record(
                target, case=case, side=side, split=split, ratio=0.2, rep=0, arm=arm, wall=wall, timing=timing, out=out
            )
        )

    with (
        torch.inference_mode(),
        patch(module, "calculate_dimensions", lambda original: lambda _area, r: original(side * side, r)),
    ):
        # All timed calibration requests precede profiling. Every implementation
        # replays the same ready trace, with dense phases left on the native path.
        for i, case in enumerate(cal):
            with Image.open(case["input_path"]) as raw:
                image = raw.convert("RGB").resize((side, side))
            with image:
                witness = out / "witness" / case["case_tag"]
                witness.mkdir(parents=True)
                _, _, trace = qwen_sparse(
                    torch,
                    pipeline,
                    dict(options, generator=torch.Generator(device="cuda").manual_seed(SEED)),
                    image,
                    case["instruction"],
                    witness,
                    0.2,
                    "ready",
                    None,
                )
                if i == 0:
                    first_trace = trace
                for arm in second_order((VARLEN, MASKED, *FORCED), i):
                    if arm in unsupported:
                        continue
                    try:
                        run(case, image, "attention_cal3", arm, trace)
                    except RuntimeError as exc:
                        if arm not in FORCED or not _unsupported(exc):
                            raise
                        unsupported[arm] = str(exc)[:500]
                for arm in second_order(ONLINE, i):
                    run(case, image, "online_cal3", arm)
        for arm in (MASKED, *FORCED):
            if arm not in unsupported:
                comparisons.append(
                    paired_results(
                        rows, split="attention_cal3", reference=VARLEN, candidate=arm, expected=3, fixed=True
                    )
                )
        comparisons.append(
            paired_results(rows, split="online_cal3", reference=ONLINE[0], candidate=ONLINE[1], expected=3, fixed=False)
        )
        if formal:
            for i, case in enumerate(held):
                with Image.open(case["input_path"]) as raw:
                    image = raw.convert("RGB").resize((side, side))
                with image:
                    # Balance AB/BA by source and rotate Dense through all three positions.
                    arms = list(second_order(ONLINE, i))
                    arms.insert(i % 3, "dense")
                    for arm in arms:
                        run(case, image, "online_heldout", arm)
            comparisons.append(
                paired_results(
                    rows, split="online_heldout", reference=ONLINE[0], candidate=ONLINE[1], expected=48, fixed=False
                )
            )

        write(out / "requests.json", rows)
        # Profile fresh requests after all timer measurements, never add them to requests.json.
        with Image.open(cal[0]["input_path"]) as raw:
            image = raw.convert("RGB").resize((side, side))
        with image:
            for arm in (VARLEN, MASKED, *FORCED):
                if arm not in unsupported:
                    run(cal[0], image, "profile", arm, first_trace, profile=True)

    write(out / "kernel_profiles.json", profiles)
    write(
        out / "summary.json",
        dict(
            shard=shard,
            resolution=side,
            formal=formal,
            requests=len(rows),
            gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            comparisons=comparisons,
            unsupported=unsupported,
            attention_kernels={
                arm: [k["name"] for k in p["top_kernels"] if k["category"] == "attention"][:2]
                for arm, p in profiles.items()
            },
        ),
    )
    check_no_foreign_cuda_process()
    return "PASS"
