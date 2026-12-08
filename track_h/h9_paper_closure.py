# SPDX-License-Identifier: Apache-2.0
"""Stage H9: Paper closure follow-ups (P1 cross-model budget calibration & P2 1024px controlled comparisons)."""

from __future__ import annotations

import gc
import importlib
from pathlib import Path
import time
from typing import Any

from hopper_io import write
from run_stage import (
    ASSETS,
    SEED,
    cell,
    check_no_foreign_cuda_process,
    cohort,
    event_values,
    flux_options,
    frozen_cases,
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
                timing = native_stats(
                    result.metadata,
                    actions,
                    event_values(result.metadata, actions),
                    reuse_values=reuse_values(result.metadata, actions),
                )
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
    else:
        raise ValueError(f"unsupported H9 shard: {shard}")
    check_no_foreign_cuda_process()
    write(out / "requests.json", rows)
    write(out / "summary.json", summary)
    return "PASS"
