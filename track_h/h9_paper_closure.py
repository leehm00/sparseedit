# SPDX-License-Identifier: Apache-2.0
"""Stage H9: Paper closure follow-ups (P1 cross-model budget calibration & P2 1024px controlled comparisons)."""

from __future__ import annotations

import gc
import importlib
from pathlib import Path
import time
from typing import Any

from statistics import mean, median
import sys
import time
from typing import Any

from hopper_io import sha, write
from run_stage import (
    ASSETS,
    SEED,
    cell,
    check_no_foreign_cuda_process,
    cohort,
    event_values,
    fixed_mask_identity,
    flux_options,
    frozen_cases,
    model_features,
    native_stats,
    qwen_model,
    qwen_sparse,
    record,
    reuse_values,
    run_flux_case,
    verify_sparse,
)
from h8_hopper_followups import _ensure_source_on_path

H9_SHARDS = (
    "longcat-budget-1024",
    "qwen-budget-1024",
    "ext-heldout-1024",
    "flux-pareto-768",
    "flux-pareto-1024",
    "qwen-traj-masked-768",
    "qwen-traj-masked-1024",
    "selector-late-768",
    "longcat-warm-1024",
)

LONGCAT_BUDGET_ARMS: tuple[tuple[str, float, int | None], ...] = (
    ("online_kb_b010", 0.5, None),
    ("online_kb_b010_m2", 0.5, 2),
    ("online_kb_b005", 0.25, None),
)

QWEN_BUDGET_ARMS: tuple[tuple[str, float], ...] = (
    ("online_kb_b010_masked", 0.5),
    ("online_kb_b005_masked", 0.25),
)

FLUX_PARETO_ARMS: dict[int, tuple[tuple[str, float], ...]] = {
    768: (("online_pad64_b010", 0.5), ("online_pad64_b005", 0.25)),
    1024: (("online_pad64_b010", 0.5),),
}


def run_longcat_budget_1024(out: Path, model: Path, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run LongCat 1024px calibrated velocity-reuse budget sweep on cal3/online_heldout."""
    _ensure_source_on_path()
    import torch
    from PIL import Image
    from h3_runtime import longcat as base
    from vllm_omni.diffusion.models.longcat_image.sparseedit_pipeline import LongCatSparseDenoiser
    from vllm_omni.diffusion.models.longcat_image.sparseedit_runtime import LongCatSparseEditConfig

    side = 1024
    ratio = 0.2
    root = ASSETS / "longcat"
    contract, cal = base.frozen_cases(root, "cal3")
    _, test = base.frozen_cases(root, "formal")
    if len(cal) != 3 or len(test) != 48 or len({row["source_pixel_sha256"] for row in cal + test}) != 51:
        raise ValueError("LongCat requires disjoint three-source calibration and 48-source holdout")
    write(out / "model.json", base.verify_model(model, contract))
    write(out / "environment.json", base.verify_environment(contract))

    split, cases = ("online_heldout", test) if formal else ("cal3", cal)
    rows: list[dict] = []

    with base.open_model(torch, model, contract) as (pipeline, resident):
        write(out / "placement.json", resident)

        # Untimed warmup on cal[0] so held-out requests do not absorb cold compile/allocator overhead.
        warm_dir = out / "warmup" / "longcat_budget"
        warm_dir.mkdir(parents=True, exist_ok=True)
        warm_denoiser = LongCatSparseDenoiser(
            pipeline,
            LongCatSparseEditConfig(ratio=ratio),
            mode="ready",
            graph=True,
            graph_fallback=False,
            online=True,
            online_budget_scale=LONGCAT_BUDGET_ARMS[0][1],
            online_max_consecutive_reuse=LONGCAT_BUDGET_ARMS[0][2],
        )
        with Image.open(cal[0]["input_path"]) as warm_img, torch.inference_mode():
            warm_res = warm_denoiser.run(
                image=warm_img.convert("RGB"),
                prompt=cal[0]["instruction"],
                negative_prompt="",
                num_inference_steps=28,
                guidance_scale=3.5,
                generator=torch.Generator(device="cuda").manual_seed(SEED),
                fixed_trace=None,
            )
            warm_res.output.images[0].save(warm_dir / "warmup.png")
        del warm_denoiser, warm_res
        gc.collect()
        torch.cuda.empty_cache()

        for case in cases:
            for arm, b_scale, max_consec in LONGCAT_BUDGET_ARMS:
                target = cell(out, side, split, ratio, 0, case["case_tag"], arm)
                check_no_foreign_cuda_process()
                torch.cuda.reset_peak_memory_stats()
                denoiser = LongCatSparseDenoiser(
                    pipeline,
                    LongCatSparseEditConfig(ratio=ratio),
                    mode="ready",
                    graph=True,
                    graph_fallback=False,
                    online=True,
                    online_budget_scale=b_scale,
                    online_max_consecutive_reuse=max_consec,
                )
                with Image.open(case["input_path"]) as raw, torch.inference_mode():
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    result = denoiser.run(
                        image=raw.convert("RGB"),
                        prompt=case["instruction"],
                        negative_prompt="",
                        num_inference_steps=28,
                        guidance_scale=3.5,
                        generator=torch.Generator(device="cuda").manual_seed(SEED),
                        fixed_trace=None,
                    )
                    torch.cuda.synchronize()
                    wall = time.perf_counter() - started
                result.output.images[0].save(target / "output.png")
                result.trace.save(target / "trace.json")
                write(target / "execution.json", result.metadata)
                actions = [step.action for step in result.trace.steps]
                verify_sparse(actions, result.metadata, 2)
                capture_steps = set(result.metadata.get("capture_step_indices", ()))
                values = event_values(result.metadata, actions)
                timing = native_stats(
                    result.metadata,
                    actions,
                    values,
                    capture_steps=capture_steps,
                    reuse_values=reuse_values(result.metadata, actions),
                )
                if capture_steps and timing.get("sparse_step_ms") is not None:
                    indexed = dict(zip((i for i, a in enumerate(actions) if a != "reuse"), values))
                    cap_ms = sum(max(0, indexed[s] - timing["sparse_step_ms"]) for s in capture_steps if s in indexed)
                    timing.update(capture_trials=len(capture_steps) * 2, capture_wall_ms=cap_ms)
                else:
                    timing.update(capture_trials=0, capture_wall_ms=0.0)
                del denoiser, result
                gc.collect()
                torch.cuda.empty_cache()
                timing.update(
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                )
                check_no_foreign_cuda_process()
                rows.append(
                    record(
                        target,
                        case=case,
                        side=side,
                        split=split,
                        ratio=ratio,
                        rep=0,
                        arm=arm,
                        wall=wall * 1000.0,
                        timing=timing,
                        out=out,
                    )
                )

    summary = {
        "shard": "longcat-budget-1024",
        "resolution": side,
        "split": split,
        "requests": len(rows),
        "arms": [arm for arm, _, _ in LONGCAT_BUDGET_ARMS],
    }
    return rows, summary


def run_qwen_budget_1024(out: Path, model: Path, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run Qwen 1024px masked calibrated velocity-reuse budget sweep on cal3/online_heldout."""
    _ensure_source_on_path()
    import torch
    from PIL import Image
    from track_h_qwen.native import patch

    side = 1024
    ratio = 0.2
    cal, independent, test = (
        frozen_cases(ASSETS / "qwen", "calibration"),
        frozen_cases(ASSETS / "qwen_independent6", "calibration"),
        frozen_cases(ASSETS / "qwen", "test"),
    )
    cohort(cal, independent, test)
    pipeline, identity = qwen_model(torch, model)
    write(out / "model.json", identity)
    module = importlib.import_module(type(pipeline).__module__)

    split, cases = ("online_heldout", test) if formal else ("cal3", cal)
    rows: list[dict] = []
    options = dict(height=side, width=side, num_inference_steps=28, true_cfg_scale=4.0, guidance_scale=1.0)

    with torch.inference_mode(), patch(
        module, "calculate_dimensions", lambda original: lambda _area, ratio_arg: original(side * side, ratio_arg),
    ):
        warm_dir = out / "warmup" / "qwen_budget"
        warm_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(cal[0]["input_path"]) as warm_raw:
            warm_img = warm_raw.convert("RGB").resize((side, side))
            try:
                qwen_sparse(
                    torch,
                    pipeline,
                    {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)},
                    warm_img,
                    cal[0]["instruction"],
                    warm_dir,
                    ratio,
                    QWEN_BUDGET_ARMS[0][0],
                    None,
                    online_budget_scale=QWEN_BUDGET_ARMS[0][1],
                )
            finally:
                warm_img.close()
        gc.collect()
        torch.cuda.empty_cache()

        for case in cases:
            with Image.open(case["input_path"]) as raw:
                image = raw.convert("RGB").resize((side, side))
            try:
                for arm, b_scale in QWEN_BUDGET_ARMS:
                    target = cell(out, side, split, ratio, 0, case["case_tag"], arm)
                    kwargs = {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)}
                    wall, timing, _ = qwen_sparse(
                        torch,
                        pipeline,
                        kwargs,
                        image,
                        case["instruction"],
                        target,
                        ratio,
                        arm,
                        None,
                        online_budget_scale=b_scale,
                    )
                    rows.append(
                        record(
                            target,
                            case=case,
                            side=side,
                            split=split,
                            ratio=ratio,
                            rep=0,
                            arm=arm,
                            wall=wall,
                            timing=timing,
                            out=out,
                        )
                    )
            finally:
                image.close()

    summary = {
        "shard": "qwen-budget-1024",
        "resolution": side,
        "split": split,
        "requests": len(rows),
        "arms": [arm for arm, _ in QWEN_BUDGET_ARMS],
    }
    return rows, summary


def run_ext_heldout_1024(out: Path, model: Path, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run RegionE (0.04) and TeaCache (0.20) on FLUX 1024px cal3/online_heldout."""
    from h2_runtime.flux_native import native_worker, run_native
    from h7_baselines import (
        _common_worker_kwargs,
        _load_flux_cohort,
        _run_external_arm,
        regione_cfg_options,
        teacache_options,
    )

    cal, _, test = _load_flux_cohort(out, model)
    common = _common_worker_kwargs()
    side = 1024
    split, cases = ("online_heldout", test) if formal else ("cal3", cal)
    rows: list[dict] = []

    with native_worker(model, **common) as worker:
        warm_dir = out / "warmup" / "regione_c004"
        warm_dir.mkdir(parents=True, exist_ok=True)
        method_re, extras_re = regione_cfg_options(0.04)
        run_native(
            worker, cal[0]["input_path"], cal[0]["instruction"], side,
            method_re, extras_re, output=warm_dir / "warmup.png",
        )
        rows.extend(
            _run_external_arm(
                worker, out, side, split, cases, "regione_c004", method_re, extras_re,
                ratio=0.04, reps=(0,),
            )
        )

    method_tea, cache_cfg, extras_tea = teacache_options(0.20)
    with native_worker(model, cache_backend="tea_cache", cache_config=cache_cfg, **common) as tea_worker:
        warm_dir = out / "warmup" / "tea_020"
        warm_dir.mkdir(parents=True, exist_ok=True)
        run_native(
            tea_worker, cal[0]["input_path"], cal[0]["instruction"], side,
            method_tea, extras_tea, output=warm_dir / "warmup.png",
        )
        rows.extend(
            _run_external_arm(
                tea_worker, out, side, split, cases, "tea_020", method_tea, extras_tea,
                ratio=0.20, reps=(0,),
            )
        )

    summary = {
        "shard": "ext-heldout-1024",
        "resolution": side,
        "split": split,
        "requests": len(rows),
        "arms": sorted({r["arm"] for r in rows}),
    }
    return rows, summary


def _run_flux_pareto(out: Path, model: Path, *, side: int, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run SparseEdit online_pad64 with calibrated velocity budgets on FLUX."""
    from h2_runtime.flux_native import native_worker
    from h7_baselines import _common_worker_kwargs, _load_flux_cohort

    cal, _, test = _load_flux_cohort(out, model)
    common = _common_worker_kwargs()
    split, cases = ("online_heldout", test) if formal else ("cal3", cal)
    arms = FLUX_PARETO_ARMS[side]
    _, opts = flux_options(0.2, "online_pad64", None)
    rows: list[dict] = []

    for arm, b_scale in arms:
        with native_worker(
            model,
            paper_budget=True,
            paper_joint=True,
            paper_budget_scale=b_scale,
            **common,
        ) as worker:
            warm_dir = out / "warmup" / f"{arm}_{side}"
            warm_dir.mkdir(parents=True, exist_ok=True)
            run_flux_case(
                worker, warm_dir, cal[0], side, 0.2, arm, None,
                options_override=opts, check_batched_graph=True,
            )
            for case in cases:
                target = cell(out, side, split, 0.2, 0, case["case_tag"], arm)
                wall, timing, _ = run_flux_case(
                    worker, target, case, side, 0.2, arm, None,
                    options_override=opts, check_batched_graph=True,
                )
                rows.append(
                    record(
                        target,
                        case=case,
                        side=side,
                        split=split,
                        ratio=0.2,
                        rep=0,
                        arm=arm,
                        wall=wall,
                        timing=timing,
                        out=out,
                    )
                )

    summary = {
        "shard": f"flux-pareto-{side}",
        "resolution": side,
        "split": split,
        "requests": len(rows),
        "arms": [arm for arm, _ in arms],
    }
    return rows, summary


def _selector_late_options(policy: str, ratio: float = 0.2, *, random_seed: int = SEED) -> dict:
    from h2_runtime.controls import protocol

    options = protocol.options("full", "")
    if policy == "forward_diag":
        mode = "forward"
    elif policy.startswith("late_random_"):
        mode = "late_random"
    else:
        raise ValueError(f"unsupported selector-late policy: {policy}")
    options.update(
        sparseedit_ratio=float(ratio),
        sparseedit_collect_trace=True,
        sparseedit_replay_trace="",
        sparseedit_cfg_execution="serial",
        sparseedit_template_capacity=3,
        sparseedit_avd_enabled=False,
        sparseedit_online_reuse="off",
        sparseedit_paper_mode=mode,
        sparseedit_paper_constant_weight=0.0,
        sparseedit_paper_random_seed=int(random_seed),
        sparseedit_late_random_start_step=18,
    )
    return options


def _bucket_name_for_step(step: int) -> str:
    if 8 <= step <= 13:
        return "early_8_13"
    if 14 <= step <= 22:
        return "mid_14_22"
    return "late_24_27"


def _aggregate_priority_stats(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from collections import defaultdict

    grouped: dict[tuple[str, str, str], list[dict[str, float]]] = defaultdict(list)
    for obs in observations:
        split = str(obs["split"])
        arm = str(obs["arm"])
        step = int(obs["step"])
        stats = obs["stats"]
        grouped[(split, arm, _bucket_name_for_step(step))].append(stats)
        grouped[(split, arm, "all_sparse")].append(stats)
    rows: list[dict[str, Any]] = []
    for (split, arm, bucket), vals in sorted(grouped.items()):
        rows.append(
            {
                "split": split,
                "arm": arm,
                "bucket": bucket,
                "n": len(vals),
                "std_mean": mean(v["std"] for v in vals),
                "std_med": median(v["std"] for v in vals),
                "entropy_norm_mean": mean(v["entropy_norm"] for v in vals),
                "entropy_norm_med": median(v["entropy_norm"] for v in vals),
                "topk_mass_mean": mean(v["topk_mass"] for v in vals),
                "topk_mass_med": median(v["topk_mass"] for v in vals),
                "boundary_margin_mean": mean(v["boundary_margin"] for v in vals),
                "boundary_margin_med": median(v["boundary_margin"] for v in vals),
            }
        )
    return rows


def run_qwen_traj_masked(out: Path, model: Path, *, side: int, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run Qwen SM90 masked fixed_indep6 cohort parity + SM90 dual-lane trajectory diagnostics."""
    _ensure_source_on_path()
    import torch
    from PIL import Image
    from track_h_qwen.frozen.qwen_image.sparseedit_native_runtime import QwenSparseEditConfig
    from track_h_qwen.frozen.qwen_image.sparseedit_native_trace import load_qwen_trace
    from track_h_qwen.native import patch
    from track_h_qwen.qwen_trajectory import make_denoiser, policy_trace_equal

    cal, independent, test = (
        frozen_cases(ASSETS / "qwen", "calibration"),
        frozen_cases(ASSETS / "qwen_independent6", "calibration"),
        frozen_cases(ASSETS / "qwen", "test"),
    )
    cohort(cal, independent, test)
    pipeline, identity = qwen_model(torch, model)
    write(out / "model.json", identity)
    module = importlib.import_module(type(pipeline).__module__)

    rows: list[dict] = []
    ratio = 0.2
    options = dict(height=side, width=side, num_inference_steps=28, true_cfg_scale=4.0, guidance_scale=1.0)
    fixed_split, fixed_cases = ("fixed_indep6", independent) if formal else ("cal3", cal)

    with torch.inference_mode(), patch(
        module, "calculate_dimensions", lambda original: lambda _area, r: original(side * side, r),
    ):
        # Part A: fixed cohort masked_joint_cfg_b2 parity with Table 1 independent6
        for case in fixed_cases:
            tag = case["case_tag"]
            with Image.open(case["input_path"]) as raw:
                image = raw.convert("RGB").resize((side, side))
            try:
                witness = out / "traces" / str(side) / "k20" / tag
                if not witness.exists():
                    witness.mkdir(parents=True)
                    qwen_sparse(
                        torch, pipeline,
                        {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)},
                        image, case["instruction"], witness, ratio, "ready", None,
                    )
                trace = load_qwen_trace(witness / "trace.json")
                target = cell(out, side, fixed_split, ratio, 0, tag, "masked_joint_cfg_b2")
                wall, timing, _ = qwen_sparse(
                    torch, pipeline,
                    {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)},
                    image, case["instruction"], target, ratio, "masked_joint_cfg_b2", trace,
                )
                rows.append(
                    record(
                        target, case=case, side=side, split=fixed_split,
                        ratio=ratio, rep=0, arm="masked_joint_cfg_b2",
                        wall=wall, timing=timing, out=out,
                    )
                )
            finally:
                image.close()

        gc.collect()
        torch.cuda.empty_cache()

        # Part B: SM90 masked dual-lane trajectory consistency on cal3
        traj_free = ("serial_graph", "b1_decision_terminal_b2_masked", "masked_eager", "masked_graph")
        traj_forced = ("forced_masked_eager", "forced_masked_graph")
        images, prepared = {}, {}
        for case in cal:
            tag = case["case_tag"]
            with Image.open(case["input_path"]) as raw:
                images[tag] = raw.convert("RGB").resize((side, side))
            pos = pipeline.encode_prompt(prompt=case["instruction"], image=images[tag], device="cuda")
            neg = pipeline.encode_prompt(prompt=" ", image=images[tag], device="cuda")
            torch.cuda.synchronize()
            prepared[tag] = tuple(
                tuple(t.cpu() if t is not None else None for t in pair)
                for pair in (pos, neg)
            )
            del pos, neg
        gc.collect()
        torch.cuda.empty_cache()

        def run_traj(case, arm: str, *, collect: bool = False, force=None):
            tag = case["case_tag"]
            target = cell(out, side, "h9_trajectory_masked", ratio, 0, tag, arm)
            pos_cpu, neg_cpu = prepared[tag]
            pos = tuple(t.to("cuda") if t is not None else None for t in pos_cpu)
            neg = tuple(t.to("cuda") if t is not None else None for t in neg_cpu)
            runner = make_denoiser(pipeline, QwenSparseEditConfig(ratio=ratio), arm, collect=collect, force=force)
            released = False

            def release_before_decode(original):
                def decode(*args, **kwargs):
                    nonlocal released
                    if runner.step != 27 or runner.branch_order:
                        raise RuntimeError("trajectory released before final scheduler step")
                    released = True
                    runner.release_context()
                    return original(*args, **kwargs)
                return decode

            check_no_foreign_cuda_process()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            try:
                with patch(pipeline.vae, "decode", release_before_decode):
                    result = runner.run(
                        image=images[tag],
                        prompt_embeds=pos[0],
                        prompt_embeds_mask=pos[1],
                        negative_prompt_embeds=neg[0],
                        negative_prompt_embeds_mask=neg[1],
                        height=side,
                        width=side,
                        num_inference_steps=28,
                        true_cfg_scale=4.0,
                        guidance_scale=1.0,
                        generator=torch.Generator(device="cuda").manual_seed(SEED),
                    )
                torch.cuda.synchronize()
                check_no_foreign_cuda_process()
                if not released:
                    raise RuntimeError(f"Qwen masked trajectory arm {arm} did not observe VAE release")
                metadata = result.metadata
                actions = metadata["step_actions"]
                verify_sparse(actions, metadata, 0)
                trace_steps = result.trace.payload()["steps"]
                if force is not None and not policy_trace_equal(force, trace_steps):
                    raise RuntimeError(f"forced masked replay {arm} diverged from baseline trace")
                result.output.images[0].save(target / "output.png")
                result.trace.save(target / "trace.json")
                write(target / "execution.json", metadata)
                capture_steps = metadata.get("capture_step_indices", [])
                values = event_values(metadata, actions)
                timing = native_stats(
                    metadata, actions, values, capture_steps=capture_steps,
                    reuse_values=reuse_values(metadata, actions),
                )
                timing.update(
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    joint_cfg=metadata["joint_cfg"],
                    graph_replays=metadata["graph_replays"],
                    compact_attention=metadata.get("compact_attention"),
                    terminal_joint_steps=metadata.get("terminal_joint_steps", []),
                )
                indexed = dict(zip((i for i, a in enumerate(actions) if a != "reuse"), values))
                wall = metadata["native_request_wall_seconds"] * 1000
                cap_ms = (
                    sum(max(0, indexed[s] - timing["sparse_step_ms"]) for s in capture_steps if s in indexed)
                    if timing.get("sparse_step_ms") is not None
                    else 0.0
                )
                feats = model_features(timing, wall, trials=len(capture_steps), capture_ms=cap_ms)
                row = record(
                    target, case=case, side=side, split="h9_trajectory_masked",
                    ratio=ratio, rep=0, arm=arm, wall=wall, timing=feats, out=out,
                )
                audit_rows = None
                if collect:
                    audit_rows = [
                        {
                            "step": item["step"],
                            "action": item["action"],
                            "indices": item["indices"],
                            "committed_budget": item["committed_budget"],
                            "selector_tie": item["selector_tie"],
                        }
                        for item in runner.audit
                    ]
                return row, trace_steps, audit_rows
            finally:
                del runner, pos, neg
                gc.collect()
                torch.cuda.empty_cache()

        case_summaries: list[dict[str, Any]] = []
        try:
            for case in cal:
                base_row, base_steps, base_audit = run_traj(case, "b1_eager", collect=True)
                rows.append(base_row)
                comparisons: dict[str, Any] = {}
                for arm in (*traj_free, *traj_forced):
                    force = base_audit if arm in traj_forced else None
                    arm_row, arm_steps, _ = run_traj(case, arm, collect=False, force=force)
                    rows.append(arm_row)
                    div_step = next(
                        (
                            step
                            for step, (left, right) in enumerate(zip(base_steps, arm_steps, strict=True))
                            if not policy_trace_equal([left], [right])
                        ),
                        None,
                    )
                    exact_sha = arm_row["png_sha256"] == base_row["png_sha256"]
                    comparisons[arm] = {
                        "trace_equal": div_step is None,
                        "first_divergence_step": div_step,
                        "baseline_tie_at_divergence": (
                            base_audit[div_step]["selector_tie"] if div_step is not None else None
                        ),
                        "exact_sha": exact_sha,
                        "exact_png_sha": exact_sha,
                        "wall_ms": arm_row["request_wall_ms"],
                        "request_wall_ms": arm_row["request_wall_ms"],
                        "sparse_step_ms": arm_row.get("sparse_step_ms"),
                        "speedup_vs_b1_eager": (
                            base_row["request_wall_ms"] / arm_row["request_wall_ms"]
                            if arm_row["request_wall_ms"]
                            else None
                        ),
                    }
                mg = comparisons["masked_graph"]
                tb2 = comparisons["b1_decision_terminal_b2_masked"]
                comparisons["masked_graph_vs_terminal_b2"] = {
                    "wall_speedup": (tb2["wall_ms"] / mg["wall_ms"]) if mg["wall_ms"] else None,
                    "sparse_step_speedup": (
                        tb2["sparse_step_ms"] / mg["sparse_step_ms"]
                        if (tb2.get("sparse_step_ms") and mg.get("sparse_step_ms"))
                        else None
                    ),
                    "exact_sha": mg["exact_sha"],
                }
                case_summaries.append(
                    {
                        "case_tag": case["case_tag"],
                        "b1_eager_wall_ms": base_row["request_wall_ms"],
                        "b1_eager_sparse_step_ms": base_row.get("sparse_step_ms"),
                        "comparisons": comparisons,
                    }
                )
        finally:
            for img in images.values():
                img.close()

    def _agg_arm(arm_name: str) -> dict[str, Any]:
        items = [c["comparisons"][arm_name] for c in case_summaries]
        return {
            "n": len(items),
            "trace_equal_count": sum(1 for x in items if x["trace_equal"]),
            "exact_sha_count": sum(1 for x in items if x["exact_sha"]),
            "mean_wall_ms": mean(x["wall_ms"] for x in items),
            "mean_sparse_step_ms": mean(x["sparse_step_ms"] for x in items if x.get("sparse_step_ms") is not None),
            "mean_speedup_vs_b1_eager": mean(x["speedup_vs_b1_eager"] for x in items if x.get("speedup_vs_b1_eager") is not None),
        }

    aggregate = {
        "b1_eager": {
            "n": len(case_summaries),
            "mean_wall_ms": mean(c["b1_eager_wall_ms"] for c in case_summaries),
            "mean_sparse_step_ms": mean(c["b1_eager_sparse_step_ms"] for c in case_summaries),
        },
        **{arm: _agg_arm(arm) for arm in (*traj_free, *traj_forced)},
        "masked_graph_vs_b1_eager": _agg_arm("masked_graph"),
        "masked_graph_vs_terminal_b2": {
            "n": len(case_summaries),
            "mean_wall_speedup": mean(
                c["comparisons"]["masked_graph_vs_terminal_b2"]["wall_speedup"]
                for c in case_summaries
                if c["comparisons"]["masked_graph_vs_terminal_b2"].get("wall_speedup") is not None
            ),
            "mean_sparse_step_speedup": mean(
                c["comparisons"]["masked_graph_vs_terminal_b2"]["sparse_step_speedup"]
                for c in case_summaries
                if c["comparisons"]["masked_graph_vs_terminal_b2"].get("sparse_step_speedup") is not None
            ),
        },
    }
    write(
        out / "trajectory_masked.json",
        {"resolution": side, "cases": case_summaries, "aggregate": aggregate},
    )
    summary = {
        "shard": f"qwen-traj-masked-{side}",
        "resolution": side,
        "requests": len(rows),
        "trajectory_masked_path": "trajectory_masked.json",
        "arms": sorted({r["arm"] for r in rows}),
    }
    return rows, summary


def run_selector_late_768(out: Path, model: Path, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run FLUX 768px forward_diag vs late_random_110 with 4-CC & FP32 priority score stats."""
    from h2_runtime.flux_native import native_worker
    from h7_baselines import (
        SPARSE_CONNECTIVITY_STEPS,
        _common_worker_kwargs,
        _load_flux_cohort,
        compute_connectivity_summary,
        count_connected_components_2d,
        decode_active_mask_2d,
    )

    cal, independent, test = _load_flux_cohort(out, model)
    splits = [("cal3", cal), ("online_heldout", test)] if formal else [("cal3", cal)]
    all_cohort = cal + independent + test
    cohort_index = {case["case_tag"]: idx for idx, case in enumerate(all_cohort)}

    policies = ("forward_diag", "late_random_110")
    side = 768
    ratio = 0.2
    rows: list[dict] = []
    cc_observations: list[dict[str, Any]] = []
    priority_obs: list[dict[str, Any]] = []

    with native_worker(model, **_common_worker_kwargs()) as worker:
        warm_dir = out / "warmup" / "selector_late"
        warm_dir.mkdir(parents=True, exist_ok=True)
        run_flux_case(
            worker, warm_dir, cal[0], side, ratio, "forward_diag", None,
            options_override=_selector_late_options("forward_diag", ratio),
            check_batched_graph=False,
        )
        for split, cases in splits:
            for case in cases:
                tag = case["case_tag"]
                idx = cohort_index[tag]
                for policy in policies:
                    rand_seed = 110 + 1000003 * idx
                    opts = _selector_late_options(policy, ratio, random_seed=rand_seed)
                    target = cell(out, side, split, ratio, 0, tag, policy)
                    wall, timing, md = run_flux_case(
                        worker, target, case, side, ratio, policy, None,
                        options_override=opts, check_batched_graph=False,
                    )
                    trace = md.get("fixed_mask_trace")
                    if not trace:
                        raise ValueError(f"missing fixed_mask_trace for {policy}@{side}/{tag}")
                    write(target / "trace.json", trace)
                    grid_h = int(trace["config"]["grid_height"])
                    grid_w = int(trace["config"]["grid_width"])
                    for step_row in trace["steps"]:
                        step_idx = int(step_row["step"])
                        if step_idx in SPARSE_CONNECTIVITY_STEPS and step_row.get("phase") == "sparse":
                            mask_2d = decode_active_mask_2d(step_row, grid_h, grid_w)
                            cc_observations.append(
                                {
                                    "selector": policy,
                                    "budget_pct": 20,
                                    "step": step_idx,
                                    "case_tag": tag,
                                    "split": split,
                                    "components": count_connected_components_2d(mask_2d),
                                }
                            )
                    pstats = md.get("priority_stats_by_step") or {}
                    for step_key, stat in pstats.items():
                        priority_obs.append(
                            {"split": split, "arm": policy, "case_tag": tag, "step": int(step_key), "stats": stat}
                        )
                    rows.append(
                        record(
                            target, case=case, side=side, split=split, ratio=ratio, rep=0,
                            arm=policy, wall=wall, timing=timing, out=out,
                        )
                    )

    conn_all = compute_connectivity_summary(cc_observations)
    heldout_obs = [row for row in cc_observations if row["split"] == "online_heldout"]
    conn_heldout = compute_connectivity_summary(heldout_obs) if heldout_obs else None
    score_stats = _aggregate_priority_stats(priority_obs)
    write(out / "connectivity_per_step.json", cc_observations)
    write(out / "connectivity.json", conn_all)
    write(out / "score_stats.json", {"resolution": side, "late_random_start_step": 18, "groups": score_stats})
    summary = {
        "shard": "selector-late-768",
        "resolution": side,
        "policies": list(policies),
        "requests": len(rows),
        "connectivity": conn_all,
        "connectivity_heldout": conn_heldout,
        "score_stats": score_stats,
    }
    return rows, summary


def run_longcat_warm_1024(out: Path, model: Path, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run LongCat 1024px eager ready + cold/hot warm CUDA graph session replay (bit-exact)."""
    _ensure_source_on_path()
    import torch
    from PIL import Image
    from h3_runtime import longcat as base
    from score_h20_v5 import session_summary
    from vllm_omni.diffusion.models.longcat_image.sparseedit_pipeline import LongCatSparseDenoiser
    from vllm_omni.diffusion.models.longcat_image.sparseedit_runtime import LongCatSparseEditConfig

    side = 1024
    ratio = 0.2
    root = ASSETS / "longcat"
    contract, cal = base.frozen_cases(root, "cal3")
    _, test = base.frozen_cases(root, "formal")
    if len(cal) != 3 or len(test) != 48 or len({row["source_pixel_sha256"] for row in cal + test}) != 51:
        raise ValueError("LongCat requires disjoint three-source calibration and 48-source holdout")
    write(out / "model.json", base.verify_model(model, contract))
    write(out / "environment.json", base.verify_environment(contract))

    case = cal[0]
    rows: list[dict] = []
    sessions: list[dict] = []

    def _longcat_timing(denoiser_obj, result):
        actions = [step.action for step in result.trace.steps]
        verify_sparse(actions, result.metadata, 2 if denoiser_obj.graph else 0)
        capture_steps = set(result.metadata.get("capture_step_indices", ()))
        values = event_values(result.metadata, actions)
        timing = native_stats(
            result.metadata,
            actions,
            values,
            capture_steps=capture_steps,
            reuse_values=reuse_values(result.metadata, actions),
        )
        if denoiser_obj.graph and capture_steps and timing.get("sparse_step_ms") is not None:
            indexed = dict(zip((i for i, a in enumerate(actions) if a != "reuse"), values))
            cap_ms = sum(max(0, indexed[s] - timing["sparse_step_ms"]) for s in capture_steps if s in indexed)
            timing.update(capture_trials=len(capture_steps) * 2, capture_wall_ms=cap_ms)
        else:
            timing.update(capture_trials=0, capture_wall_ms=0.0)
        return capture_steps, timing

    with base.open_model(torch, model, contract) as (pipeline, resident):
        write(out / "placement.json", resident)

        # Reference dense
        t_dense = cell(out, side, "warm_longcat_ref", ratio, 0, case["case_tag"], "dense")
        check_no_foreign_cuda_process()
        torch.cuda.reset_peak_memory_stats()
        image_d, wall_d, _, timing_d = base.request(torch, pipeline, case, "dense")
        image_d.save(t_dense / "output.png")
        timing_d.update(
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        check_no_foreign_cuda_process()
        dense_row = record(
            t_dense, case=case, side=side, split="warm_longcat_ref",
            ratio=ratio, rep=0, arm="dense", wall=wall_d * 1000.0, timing=timing_d, out=out,
        )
        rows.append(dense_row)

        # Eager ready baseline + frozen trace witness
        t_ready = cell(out, side, "warm_longcat_ref", ratio, 0, case["case_tag"], "ready")
        ready_denoiser = LongCatSparseDenoiser(
            pipeline, LongCatSparseEditConfig(ratio=ratio), mode="ready", graph=False, graph_fallback=False, online=False,
        )
        check_no_foreign_cuda_process()
        torch.cuda.reset_peak_memory_stats()
        with Image.open(case["input_path"]) as raw, torch.inference_mode():
            torch.cuda.synchronize()
            started = time.perf_counter()
            res_ready = ready_denoiser.run(
                image=raw.convert("RGB"), prompt=case["instruction"], negative_prompt="",
                num_inference_steps=28, guidance_scale=3.5,
                generator=torch.Generator(device="cuda").manual_seed(SEED), fixed_trace=None,
            )
            torch.cuda.synchronize()
            wall_r = time.perf_counter() - started
        res_ready.output.images[0].save(t_ready / "output.png")
        res_ready.trace.save(t_ready / "trace.json")
        write(t_ready / "execution.json", res_ready.metadata)
        _, timing_r = _longcat_timing(ready_denoiser, res_ready)
        timing_r.update(
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        fixed_trace = res_ready.trace
        ready_sha = sha(t_ready / "output.png")
        del ready_denoiser, res_ready
        gc.collect()
        torch.cuda.empty_cache()
        ready_row = record(
            t_ready, case=case, side=side, split="warm_longcat_ref",
            ratio=ratio, rep=0, arm="ready", wall=wall_r * 1000.0, timing=timing_r, out=out,
        )
        rows.append(ready_row)

        # Warm CUDA graph session on one persistent denoiser instance
        total_calls = 4 if formal else 3
        arm_calls: list[dict] = []
        warm_denoiser = LongCatSparseDenoiser(
            pipeline, LongCatSparseEditConfig(ratio=ratio), mode="ready", graph=True, graph_fallback=False, online=False,
        )
        try:
            for rep in range(total_calls):
                if rep > 0:
                    warm_denoiser.reset_for_session_request()
                arm_label = "sparse_graph_cold" if rep == 0 else "sparse_graph_hot"
                target = cell(out, side, "warm_longcat_session", ratio, rep, case["case_tag"], arm_label)
                check_no_foreign_cuda_process()
                torch.cuda.reset_peak_memory_stats()
                with Image.open(case["input_path"]) as raw, torch.inference_mode():
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    res = warm_denoiser.run(
                        image=raw.convert("RGB"), prompt=case["instruction"], negative_prompt="",
                        num_inference_steps=28, guidance_scale=3.5,
                        generator=torch.Generator(device="cuda").manual_seed(SEED),
                        fixed_trace=fixed_trace,
                    )
                    torch.cuda.synchronize()
                    wall_s = time.perf_counter() - started
                if not fixed_mask_identity(res.trace, fixed_trace):
                    raise ValueError("LongCat warm session fixed trace changed")
                res.output.images[0].save(target / "output.png")
                res.trace.save(target / "trace.json")
                write(target / "execution.json", res.metadata)
                out_sha = sha(target / "output.png")
                if out_sha != ready_sha:
                    raise ValueError(
                        f"LongCat warm graph {arm_label} rep={rep} changed output SHA: {out_sha} != {ready_sha}"
                    )
                cap_steps, timing_s = _longcat_timing(warm_denoiser, res)
                if rep == 0 and sorted(cap_steps) != [8]:
                    raise ValueError(f"LongCat cold capture expected at step [8], got {sorted(cap_steps)}")
                if rep > 0 and cap_steps:
                    raise ValueError(f"LongCat hot rep={rep} unexpectedly re-captured at steps {sorted(cap_steps)}")
                del res
                gc.collect()
                torch.cuda.empty_cache()
                timing_s.update(
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                )
                check_no_foreign_cuda_process()
                rec = record(
                    target, case=case, side=side, split="warm_longcat_session",
                    ratio=ratio, rep=rep, arm=arm_label, wall=wall_s * 1000.0, timing=timing_s, out=out,
                )
                rows.append(rec)
                arm_calls.append(rec)
        finally:
            warm_denoiser.graph_buffers.clear()
            for st in warm_denoiser.branches.values():
                st.cache.reset_request()
            del warm_denoiser
            gc.collect()
            torch.cuda.empty_cache()

        cold, *hot = arm_calls
        sess = session_summary(ready_row, cold, hot)
        sess.update(
            model="longcat",
            resolution=side,
            arm="sparse_graph",
            case_tag=case["case_tag"],
            dense_request_wall_ms=dense_row["request_wall_ms"],
            steady_speedup_vs_dense=dense_row["request_wall_ms"] / sess["steady_request_wall_ms"],
            bit_exact=True,
            requests=arm_calls,
        )
        sessions.append(sess)

    write(out / "sessions.json", sessions)
    summary = {
        "shard": "longcat-warm-1024",
        "resolution": side,
        "requests": len(rows),
        "sessions": len(sessions),
        "bit_exact": True,
    }
    return rows, summary


def execute_h9(shard: str, out: Path, model: Path, formal: bool) -> str:
    """Execute one named H9 shard and persist requests.json + summary.json."""
    if shard not in H9_SHARDS:
        raise ValueError(f"unsupported H9 shard: {shard}")
    out.mkdir(parents=True, exist_ok=True)
    check_no_foreign_cuda_process()
    if shard == "longcat-budget-1024":
        rows, summary = run_longcat_budget_1024(out, model, formal)
    elif shard == "qwen-budget-1024":
        rows, summary = run_qwen_budget_1024(out, model, formal)
    elif shard == "ext-heldout-1024":
        rows, summary = run_ext_heldout_1024(out, model, formal)
    elif shard == "flux-pareto-768":
        rows, summary = _run_flux_pareto(out, model, side=768, formal=formal)
    elif shard == "flux-pareto-1024":
        rows, summary = _run_flux_pareto(out, model, side=1024, formal=formal)
    elif shard == "qwen-traj-masked-768":
        rows, summary = run_qwen_traj_masked(out, model, side=768, formal=formal)
    elif shard == "qwen-traj-masked-1024":
        rows, summary = run_qwen_traj_masked(out, model, side=1024, formal=formal)
    elif shard == "selector-late-768":
        rows, summary = run_selector_late_768(out, model, formal)
    elif shard == "longcat-warm-1024":
        rows, summary = run_longcat_warm_1024(out, model, formal)
    else:
        raise ValueError(f"unsupported H9 shard: {shard}")
    check_no_foreign_cuda_process()
    write(out / "requests.json", rows)
    write(out / "summary.json", summary)
    return "PASS"
