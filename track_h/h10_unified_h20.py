# SPDX-License-Identifier: Apache-2.0
"""Stage H10: Unified H20 N=48 attribution, D1 per-layer Top-K, D2 controller, and D3 Selection Regret."""

from __future__ import annotations

import gc
import importlib
from pathlib import Path
from statistics import mean, median
import time
from typing import Any

from hopper_io import write
from h8_hopper_followups import _ensure_source_on_path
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
    native_stats,
    qwen_model,
    qwen_sparse,
    record,
    reuse_values,
    run_flux_case,
    second_order,
    verify_sparse,
)

H10_SHARDS: tuple[str, ...] = (
    "fixed48-flux-768",
    "fixed48-flux-1024",
    "fixed48-qwen-768",
    "fixed48-qwen-1024",
    "fixed48-longcat-1024",
    "perlayer-768",
    "controller-route-768",
    "controller-step-768",
    "regret-grid-flux-768",
    "regret-grid-flux-1024",
    "regret-grid-qwen-768",
    "regret-grid-qwen-1024",
    "regret-grid-longcat-1024",
)

H10_RATIOS: tuple[float, ...] = (0.1, 0.2, 0.35)


def _median_or_none(values: list[float | int]) -> float | None:
    return float(median(values)) if values else None


def _mean_or_none(values: list[float | int]) -> float | None:
    return float(mean(values)) if values else None


def _check_byte_exact_equivalence(
    rows: list[dict[str, Any]],
    *,
    ref_arm: str,
    compare_arms: tuple[str, ...],
) -> dict[str, Any]:
    by_key: dict[tuple[str, int, int, str], dict[str, str]] = {}
    for row in rows:
        key = (
            str(row["split"]),
            int(row["budget_pct"]),
            int(row.get("repetition", 0)),
            str(row["case_tag"]),
        )
        by_key.setdefault(key, {})[str(row["arm"])] = str(row["png_sha256"])

    arms_summary: dict[str, dict[str, Any]] = {}
    for arm in compare_arms:
        total = 0
        matched = 0
        mismatches: list[dict[str, str]] = []
        for (split, budget_pct, _rep, tag), hashes in sorted(by_key.items()):
            if ref_arm not in hashes or arm not in hashes:
                continue
            total += 1
            if hashes[arm] == hashes[ref_arm]:
                matched += 1
            else:
                mismatches.append(
                    {
                        "split": split,
                        "budget_pct": str(budget_pct),
                        "case_tag": tag,
                        "expected_sha256": hashes[ref_arm],
                        "observed_sha256": hashes[arm],
                    }
                )
        arms_summary[arm] = {
            "reference_arm": ref_arm,
            "matched": matched,
            "total": total,
            "all_exact": total > 0 and matched == total == len(by_key),
            "mismatches": mismatches[:10],
        }
    return {
        "reference_arm": ref_arm,
        "arms": arms_summary,
        "all_exact": bool(arms_summary) and all(item["all_exact"] for item in arms_summary.values()),
    }


def _summarize_regret_grid(
    rows: list[dict[str, Any]], sessions: list[dict[str, Any]]
) -> dict[str, Any]:
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((int(row["budget_pct"]), str(row["arm"])), []).append(row)

    cells: list[dict[str, Any]] = []
    for (budget_pct, arm), items in sorted(grouped.items()):
        warm_items = [r for r in items if not r.get("capture_trials")] or items
        walls = [float(r["request_wall_ms"]) for r in warm_items]
        sparse_steps = [
            float(r["sparse_step_ms"]) for r in warm_items if r.get("sparse_step_ms") is not None
        ]
        captures = [
            float(r["capture_wall_ms"]) for r in items if float(r.get("capture_wall_ms") or 0.0) > 0.0
        ]
        cells.append(
            {
                "budget_pct": budget_pct,
                "arm": arm,
                "n_requests": len(items),
                "n_warm": len(warm_items),
                "median_wall_ms": _median_or_none(walls),
                "mean_wall_ms": _mean_or_none(walls),
                "median_sparse_step_ms": _median_or_none(sparse_steps),
                "mean_capture_ms": _mean_or_none(captures) or 0.0,
            }
        )
    return {
        "cells": cells,
        "sessions_count": len(sessions),
        "sessions": [
            {
                k: s[k]
                for k in (
                    "model",
                    "resolution",
                    "arm",
                    "budget_pct",
                    "case_tag",
                    "cold_request_wall_ms",
                    "steady_request_wall_ms",
                    "capture_ms",
                )
                if k in s
            }
            for s in sessions
        ],
    }


def _flux_arm_options(ratio: float, arm: str, trace: Path | None) -> tuple[str, dict[str, Any], bool]:
    if arm == "sparseedit_pack_noproj":
        method, opts = flux_options(ratio, "sparseedit_pack", trace)
        opts["sparseedit_pack_projection"] = False
        return method, opts, False
    if arm == "sparseedit_pack_eager":
        method, opts = flux_options(ratio, "sparseedit_pack", trace)
        opts["sparseedit_runtime_variant"] = "transformed"
        return method, opts, False
    if arm == "sparseedit_pad64_eager":
        method, opts = flux_options(ratio, "sparseedit_pad64", trace)
        opts["sparseedit_runtime_variant"] = "transformed"
        return method, opts, False
    check_batched = arm in ("sparseedit_pack", "sparseedit_pad64", "online_pack", "online_pad64")
    method, opts = flux_options(ratio, arm, trace)
    return method, opts, check_batched


def _flux_trace_for_case(worker: Any, root: Path, out: Path, case: dict, side: int, ratio: float) -> Path:
    tag = case["case_tag"]
    preset = root / "traces" / f"{tag}.json"
    if side == 768 and abs(ratio - 0.2) < 1e-6 and preset.is_file():
        return preset
    witness = out / "witness" / str(side) / f"k{round(ratio * 100):02d}" / tag
    trace_file = witness / "trace.json"
    if not trace_file.is_file():
        witness.mkdir(parents=True, exist_ok=True)
        run_flux_case(worker, witness, case, side, ratio, "trace_witness", None, collect=True)
    return trace_file


def _warm_flux_worker(worker: Any, out: Path, case: dict, side: int, ratio: float, arm: str, trace: Path | None) -> None:
    warm_dir = out / "warmup" / f"{side}_r{round(ratio * 100):02d}_{arm}"
    warm_dir.mkdir(parents=True, exist_ok=True)
    method, opts, check_batched = _flux_arm_options(ratio, arm, trace)
    run_flux_case(
        worker,
        warm_dir,
        case,
        side,
        ratio,
        arm,
        trace,
        options_override=opts,
        method_override=method,
        check_batched_graph=check_batched,
    )


def run_fixed48_flux(out: Path, model: Path, *, side: int, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run U1a FLUX fixed 20% attribution across N=48 (online_heldout) or cal3."""
    from h2_runtime.flux_native import native_worker
    from h7_baselines import _common_worker_kwargs, _load_flux_cohort

    cal, _, test = _load_flux_cohort(out, model)
    cases = test if formal else cal
    split = "online_heldout" if formal else "cal3"
    ratio = 0.2
    arms = ("direct", "standard_fastops", "sparseedit_pack", "sparseedit_pack_noproj", "sparseedit_pad64")
    flux_assets = ASSETS / "flux"
    common = _common_worker_kwargs()
    rows: list[dict] = []

    with native_worker(model, **common) as worker:
        warm_trace = _flux_trace_for_case(worker, flux_assets, out, cal[0], side, ratio)
        for arm in ("sparseedit_pack", "sparseedit_pad64"):
            _warm_flux_worker(worker, out, cal[0], side, ratio, arm, warm_trace)
        for case in cases:
            trace = _flux_trace_for_case(worker, flux_assets, out, case, side, ratio)
            for arm in arms:
                method, opts, check_batched = _flux_arm_options(ratio, arm, trace)
                target = cell(out, side, split, ratio, 0, case["case_tag"], arm)
                wall, timing, _ = run_flux_case(
                    worker,
                    target,
                    case,
                    side,
                    ratio,
                    arm,
                    trace,
                    options_override=opts,
                    method_override=method,
                    check_batched_graph=check_batched,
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

    equiv = _check_byte_exact_equivalence(
        rows,
        ref_arm="direct",
        compare_arms=("standard_fastops", "sparseedit_pack", "sparseedit_pack_noproj"),
    )
    write(out / "equivalence_summary.json", equiv)
    summary = {
        "shard": f"fixed48-flux-{side}",
        "resolution": side,
        "split": split,
        "requests": len(rows),
        "arms": list(arms),
        "equivalence": equiv,
    }
    return rows, summary


def run_regret_grid_flux(out: Path, model: Path, *, side: int, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run D3 FLUX PyGim Selection Regret grid on disjoint independent6 (or cal3)."""
    from h2_runtime.flux_native import native_worker
    from h7_baselines import _common_worker_kwargs, _load_flux_cohort
    from score_h20_v5 import session_summary

    cal, independent, _ = _load_flux_cohort(out, model)
    cases = independent if formal else cal
    split = "regret_indep6" if formal else "regret_cal3"
    common = _common_worker_kwargs()
    flux_assets = ASSETS / "flux"
    eager_arms = ("direct", "standard_fastops", "sparseedit_pack_eager", "sparseedit_pad64_eager")
    graph_arms = ("sparseedit_pack", "sparseedit_pad64")

    rows: list[dict] = []
    sessions: list[dict] = []
    traces: dict[tuple[float, str], Path] = {}

    with native_worker(model, **common) as worker:
        for ratio in H10_RATIOS:
            for case in cases:
                traces[(ratio, case["case_tag"])] = _flux_trace_for_case(
                    worker, flux_assets, out, case, side, ratio
                )
            for case in cases:
                trace = traces[(ratio, case["case_tag"])]
                for arm in eager_arms:
                    method, opts, check_batched = _flux_arm_options(ratio, arm, trace)
                    target = cell(out, side, split, ratio, 0, case["case_tag"], arm)
                    wall, timing, _ = run_flux_case(
                        worker,
                        target,
                        case,
                        side,
                        ratio,
                        arm,
                        trace,
                        options_override=opts,
                        method_override=method,
                        check_batched_graph=check_batched,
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

    for arm in graph_arms:
        eager_ref = f"{arm}_eager"
        eager_lookup = {
            (round(r["budget_pct"]), r["case_tag"]): r
            for r in rows
            if r["arm"] == eager_ref
        }
        for ratio in H10_RATIOS:
            budget_pct = round(ratio * 100)
            with native_worker(model, **common) as worker:
                cold_hot_rows: list[dict] = []
                for idx, case in enumerate(cases):
                    trace = traces[(ratio, case["case_tag"])]
                    method, opts, check_batched = _flux_arm_options(ratio, arm, trace)
                    reps = (0, 1) if idx == 0 else (0,)
                    for rep in reps:
                        target = cell(out, side, split, ratio, rep, case["case_tag"], arm)
                        wall, timing, _ = run_flux_case(
                            worker,
                            target,
                            case,
                            side,
                            ratio,
                            arm,
                            trace,
                            options_override=opts,
                            method_override=method,
                            check_batched_graph=check_batched,
                        )
                        rec = record(
                            target,
                            case=case,
                            side=side,
                            split=split,
                            ratio=ratio,
                            rep=rep,
                            arm=arm,
                            wall=wall,
                            timing=timing,
                            out=out,
                        )
                        rows.append(rec)
                        cold_hot_rows.append(rec)
                if len(cold_hot_rows) >= 2:
                    cold_r, *hot_rs = cold_hot_rows
                    eager_r = eager_lookup[(budget_pct, cases[0]["case_tag"])]
                    sess = session_summary(eager_r, cold_r, hot_rs)
                    sess.update(
                        model="flux",
                        resolution=side,
                        budget_pct=budget_pct,
                        arm=arm,
                        case_tag=cases[0]["case_tag"],
                        capture_ms=cold_r.get("capture_wall_ms"),
                    )
                    sessions.append(sess)

    # Separate online controls for the evaluation cohort.
    if formal:
        with native_worker(model, paper_budget=True, paper_joint=True, **common) as worker:
            for arm in ("online_pack", "online_pad64"):
                for case in cases:
                    target = cell(out, side, split, 0.2, 0, case["case_tag"], arm)
                    wall, timing, _ = run_flux_case(worker, target, case, side, 0.2, arm, None)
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

    write(out / "sessions.json", sessions)
    grid = _summarize_regret_grid(rows, sessions)
    write(out / "regret_grid.json", grid)
    return rows, {
        "shard": f"regret-grid-flux-{side}",
        "resolution": side,
        "split": split,
        "requests": len(rows),
        "sessions": len(sessions),
        "regret_grid_path": "regret_grid.json",
    }


def _close_qwen_session(session: dict[str, Any], torch: Any) -> None:
    for plan in session.get("templates", {}).values():
        plan.graphs.clear()
        plan.outputs.clear()
    if isinstance(session.get("templates"), dict):
        session["templates"].clear()
    if session.get("arena") is not None:
        session["arena"].reset_request()
    session.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_fixed48_qwen(out: Path, model: Path, *, side: int, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run U1b/U4 Qwen SM90 masked cal3 sweep (10/20/35%) and N=48 fixed 20% attribution."""
    import torch
    from h11_qwen_attention import MASKED, VARLEN, trace_id, paired_results
    from PIL import Image
    from track_h_qwen.native import patch
    from track_h_qwen.frozen.qwen_image.sparseedit_native_trace import load_qwen_trace

    cal = frozen_cases(ASSETS / "qwen", "calibration")
    independent = frozen_cases(ASSETS / "qwen_independent6", "calibration")
    test = frozen_cases(ASSETS / "qwen", "test")
    cohort(cal, independent, test)

    pipeline, identity = qwen_model(torch, model)
    write(out / "model.json", identity)
    module = importlib.import_module(type(pipeline).__module__)
    options = dict(height=side, width=side, num_inference_steps=28, true_cfg_scale=4.0, guidance_scale=1.0)
    rows: list[dict] = []

    try:
        with torch.inference_mode(), patch(
            module, "calculate_dimensions", lambda original: lambda _area, r: original(side * side, r)
        ):
            # 1. Expanded H4 cal3 sweep for masked_joint_cfg_b2 across 10%/20%/35%
            for ratio in H10_RATIOS:
                for case in cal:
                    tag = case["case_tag"]
                    witness = out / "traces" / str(side) / f"k{round(ratio * 100):02d}" / tag
                    with Image.open(case["input_path"]) as raw:
                        image = raw.convert("RGB").resize((side, side))
                    try:
                        if not witness.exists():
                            witness.mkdir(parents=True, exist_ok=True)
                            qwen_sparse(
                                torch,
                                pipeline,
                                {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)},
                                image,
                                case["instruction"],
                                witness,
                                ratio,
                                "ready",
                                None,
                            )
                        trace = load_qwen_trace(witness / "trace.json")
                        target = cell(out, side, "cal3", ratio, 0, tag, "masked_joint_cfg_b2")
                        wall, timing, _ = qwen_sparse(
                            torch,
                            pipeline,
                            {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)},
                            image,
                            case["instruction"],
                            target,
                            ratio,
                            "masked_joint_cfg_b2",
                            trace,
                        )
                        rows.append(
                            record(
                                target,
                                case=case,
                                side=side,
                                split="cal3",
                                ratio=ratio,
                                rep=0,
                                arm="masked_joint_cfg_b2",
                                wall=wall,
                                timing=timing,
                                out=out,
                            )
                        )
                    finally:
                        image.close()

            # 2. Full N=48 held-out fixed 20% attribution (when formal=True)
            if formal:
                heldout_arms = ("direct", "ready", "cond_persist_b1", "varlen_joint_cfg_b2", "masked_joint_cfg_b2")
                ratio = 0.2
                for index, case in enumerate(test):
                    tag = case["case_tag"]
                    witness = out / "traces" / str(side) / "k20" / tag
                    with Image.open(case["input_path"]) as raw:
                        image = raw.convert("RGB").resize((side, side))
                    try:
                        if not witness.exists():
                            witness.mkdir(parents=True, exist_ok=True)
                            qwen_sparse(
                                torch,
                                pipeline,
                                {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)},
                                image,
                                case["instruction"],
                                witness,
                                ratio,
                                "ready",
                                None,
                            )
                        trace = load_qwen_trace(witness / "trace.json")
                        for arm in second_order(heldout_arms, index):
                            target = cell(out, side, "online_heldout", ratio, 0, tag, arm)
                            wall, timing, actual = qwen_sparse(
                                torch,
                                pipeline,
                                {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)},
                                image,
                                case["instruction"],
                                target,
                                ratio,
                                arm,
                                trace,
                                paired_graph_pool=arm in (MASKED, VARLEN),
                            )
                            timing["trace_id"] = trace_id(actual)
                            rows.append(
                                record(
                                    target,
                                    case=case,
                                    side=side,
                                    split="online_heldout",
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
    finally:
        del pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    heldout_rows = [r for r in rows if r["split"] == "online_heldout"]
    equiv = (
        _check_byte_exact_equivalence(heldout_rows, ref_arm="direct", compare_arms=("ready",))
        if heldout_rows
        else {"reference_arm": "direct", "arms": {}, "all_exact": True}
    )
    write(out / "equivalence_summary.json", equiv)
    return rows, {
        "shard": f"fixed48-qwen-{side}",
        "resolution": side,
        "requests": len(rows),
        "heldout_requests": len(heldout_rows),
        "comparisons": [paired_results(heldout_rows, split="online_heldout", reference=VARLEN,
                                       candidate=MASKED, expected=48, fixed=True)] if formal else [],
        "equivalence": equiv,
    }


def run_regret_grid_qwen(out: Path, model: Path, *, side: int, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run D3 Qwen Selection Regret grid on disjoint independent6 across (10/20/35%)."""
    import torch
    from PIL import Image
    from score_h20_v5 import session_summary
    from track_h_qwen.native import patch
    from track_h_qwen.frozen.qwen_image.sparseedit_native_trace import load_qwen_trace

    cal = frozen_cases(ASSETS / "qwen", "calibration")
    independent = frozen_cases(ASSETS / "qwen_independent6", "calibration")
    test = frozen_cases(ASSETS / "qwen", "test")
    cohort(cal, independent, test)
    cases = independent if formal else cal
    split = "regret_indep6" if formal else "regret_cal3"

    pipeline, identity = qwen_model(torch, model)
    write(out / "model.json", identity)
    module = importlib.import_module(type(pipeline).__module__)
    options = dict(height=side, width=side, num_inference_steps=28, true_cfg_scale=4.0, guidance_scale=1.0)
    eager_arms = (
        "direct",
        "ready",
        "cond_persist_b1",
        "varlen_joint_cfg_b2_eager",
        "masked_joint_cfg_b2_eager",
    )
    graph_pairs = (
        ("varlen_joint_cfg_b2", "varlen_joint_cfg_b2_eager"),
        ("masked_joint_cfg_b2", "masked_joint_cfg_b2_eager"),
    )

    rows: list[dict] = []
    sessions: list[dict] = []

    try:
        with torch.inference_mode(), patch(
            module, "calculate_dimensions", lambda original: lambda _area, r: original(side * side, r)
        ):
            for ratio in H10_RATIOS:
                budget_pct = round(ratio * 100)
                for case in cases:
                    tag = case["case_tag"]
                    witness = out / "traces" / str(side) / f"k{budget_pct:02d}" / tag
                    with Image.open(case["input_path"]) as raw:
                        image = raw.convert("RGB").resize((side, side))
                    try:
                        if not witness.exists():
                            witness.mkdir(parents=True, exist_ok=True)
                            qwen_sparse(
                                torch,
                                pipeline,
                                {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)},
                                image,
                                case["instruction"],
                                witness,
                                ratio,
                                "ready",
                                None,
                            )
                        trace = load_qwen_trace(witness / "trace.json")
                        eager_rows: dict[str, dict] = {}
                        for arm in eager_arms:
                            target = cell(out, side, split, ratio, 0, tag, arm)
                            wall, timing, _ = qwen_sparse(
                                torch,
                                pipeline,
                                {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)},
                                image,
                                case["instruction"],
                                target,
                                ratio,
                                arm,
                                trace,
                            )
                            rec = record(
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
                            rows.append(rec)
                            eager_rows[arm] = rec

                        for arm, eager_ref in graph_pairs:
                            sess_state: dict[str, Any] = {}
                            call_rows: list[dict] = []
                            try:
                                for rep in (0, 1):
                                    target = cell(out, side, split, ratio, rep, tag, arm)
                                    wall, timing, _ = qwen_sparse(
                                        torch,
                                        pipeline,
                                        {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)},
                                        image,
                                        case["instruction"],
                                        target,
                                        ratio,
                                        arm,
                                        trace,
                                        session=sess_state,
                                    )
                                    rec = record(
                                        target,
                                        case=case,
                                        side=side,
                                        split=split,
                                        ratio=ratio,
                                        rep=rep,
                                        arm=arm,
                                        wall=wall,
                                        timing=timing,
                                        out=out,
                                    )
                                    rows.append(rec)
                                    call_rows.append(rec)
                            finally:
                                _close_qwen_session(sess_state, torch)

                            sess = session_summary(eager_rows[eager_ref], call_rows[0], call_rows[1:])
                            sess.update(
                                model="qwen",
                                resolution=side,
                                budget_pct=budget_pct,
                                arm=arm,
                                case_tag=tag,
                                capture_ms=call_rows[0].get("capture_wall_ms"),
                            )
                            sessions.append(sess)
                    finally:
                        image.close()
    finally:
        del pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write(out / "sessions.json", sessions)
    grid = _summarize_regret_grid(rows, sessions)
    write(out / "regret_grid.json", grid)
    return rows, {
        "shard": f"regret-grid-qwen-{side}",
        "resolution": side,
        "split": split,
        "requests": len(rows),
        "sessions": len(sessions),
        "regret_grid_path": "regret_grid.json",
    }


def _run_longcat_arm(
    torch: Any,
    pipeline: Any,
    case: dict,
    target: Path,
    *,
    ratio: float,
    arm: str,
    fixed_trace: Any,
    denoiser: Any = None,
) -> tuple[float, dict[str, Any], Any]:
    from PIL import Image
    from vllm_omni.diffusion.models.longcat_image.sparseedit_pipeline import LongCatSparseDenoiser
    from vllm_omni.diffusion.models.longcat_image.sparseedit_runtime import LongCatSparseEditConfig

    own_denoiser = denoiser is None
    if own_denoiser:
        denoiser = LongCatSparseDenoiser(
            pipeline,
            LongCatSparseEditConfig(ratio=ratio),
            mode="direct" if arm == "direct" else "ready",
            graph=arm == "sparse_graph",
            graph_fallback=False,
            online=False,
        )
    check_no_foreign_cuda_process()
    torch.cuda.reset_peak_memory_stats()
    try:
        with Image.open(case["input_path"]) as image, torch.inference_mode():
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = denoiser.run(
                image=image.convert("RGB"),
                prompt=case["instruction"],
                negative_prompt="",
                num_inference_steps=28,
                guidance_scale=3.5,
                generator=torch.Generator(device="cuda").manual_seed(SEED),
                fixed_trace=fixed_trace,
            )
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - started
        result.output.images[0].save(target / "output.png")
        result.trace.save(target / "trace.json")
        write(target / "execution.json", result.metadata)
        actions = [step.action for step in result.trace.steps]
        verify_sparse(actions, result.metadata, 2 if denoiser.graph else 0)
        if fixed_trace is not None and not fixed_mask_identity(result.trace, fixed_trace):
            raise ValueError("LongCat fixed trace changed")
        capture_steps = set(result.metadata.get("capture_step_indices", ()))
        values = event_values(result.metadata, actions)
        timing = native_stats(
            result.metadata,
            actions,
            values,
            capture_steps=capture_steps,
            reuse_values=reuse_values(result.metadata, actions),
        )
        if denoiser.graph and capture_steps and timing.get("sparse_step_ms") is not None:
            indexed = dict(zip((i for i, a in enumerate(actions) if a != "reuse"), values))
            cap_ms = sum(max(0, indexed[s] - timing["sparse_step_ms"]) for s in capture_steps if s in indexed)
            timing.update(capture_trials=len(capture_steps) * 2, capture_wall_ms=cap_ms)
        elif denoiser.graph:
            timing.update(capture_trials=0, capture_wall_ms=0.0)
        else:
            timing.update(capture_trials=0, capture_wall_ms=0.0)
        timing.update(
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        check_no_foreign_cuda_process()
        timing.update(
            effective_ratio=result.trace.active_count / result.trace.generated_tokens,
            request_overhead_ms=max(0, wall_s * 1000 - timing["computed_forward_ms"]
                                    - timing["reuse_steps"] * timing["reuse_step_ms"]),
        )
        return wall_s * 1000.0, timing, result.trace
    finally:
        if own_denoiser:
            denoiser.graph_buffers.clear()
            for state in denoiser.branches.values():
                state.cache.reset_request()
            del denoiser
            gc.collect()
            torch.cuda.empty_cache()


def run_fixed48_longcat(out: Path, model: Path, *, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run U1c/U4 LongCat 1024px cal3 sweep (10/20/35%) and N=48 fixed 20% attribution."""
    _ensure_source_on_path()
    import torch
    from h3_runtime import longcat as base

    root = ASSETS / "longcat"
    contract, cal = base.frozen_cases(root, "cal3")
    _, test = base.frozen_cases(root, "formal")
    if len(cal) != 3 or len(test) != 48 or len({row["source_pixel_sha256"] for row in cal + test}) != 51:
        raise ValueError("LongCat requires disjoint three-source calibration and 48-source holdout")
    write(out / "model.json", base.verify_model(model, contract))
    write(out / "environment.json", base.verify_environment(contract))

    rows: list[dict] = []
    with base.open_model(torch, model, contract) as (pipeline, resident):
        write(out / "placement.json", resident)
        for ratio in H10_RATIOS:
            for case in cal:
                fixed = None
                for arm in ("direct", "ready", "sparse_graph"):
                    target = cell(out, 1024, "cal3", ratio, 0, case["case_tag"], arm)
                    wall_ms, timing, trace = _run_longcat_arm(
                        torch, pipeline, case, target, ratio=ratio, arm=arm, fixed_trace=fixed
                    )
                    if fixed is None:
                        fixed = trace
                    rows.append(
                        record(
                            target,
                            case=case,
                            side=1024,
                            split="cal3",
                            ratio=ratio,
                            rep=0,
                            arm=arm,
                            wall=wall_ms,
                            timing=timing,
                            out=out,
                        )
                    )
        if formal:
            for case in test:
                fixed = None
                for arm in ("direct", "ready"):
                    target = cell(out, 1024, "fixed_heldout", 0.2, 0, case["case_tag"], arm)
                    wall_ms, timing, trace = _run_longcat_arm(
                        torch, pipeline, case, target, ratio=0.2, arm=arm, fixed_trace=fixed
                    )
                    if fixed is None:
                        fixed = trace
                    rows.append(
                        record(
                            target,
                            case=case,
                            side=1024,
                            split="fixed_heldout",
                            ratio=0.2,
                            rep=0,
                            arm=arm,
                            wall=wall_ms,
                            timing=timing,
                            out=out,
                        )
                    )

    heldout_rows = [r for r in rows if r["split"] == "fixed_heldout"]
    equiv = (
        _check_byte_exact_equivalence(heldout_rows, ref_arm="direct", compare_arms=("ready",))
        if heldout_rows
        else {"reference_arm": "direct", "arms": {}, "all_exact": True}
    )
    write(out / "equivalence_summary.json", equiv)
    return rows, {
        "shard": "fixed48-longcat-1024",
        "resolution": 1024,
        "requests": len(rows),
        "heldout_requests": len(heldout_rows),
        "equivalence": equiv,
    }


def run_regret_grid_longcat(out: Path, model: Path, *, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run D3 LongCat 1024px Selection Regret grid across (10/20/35%) with cold+hot sparse_graph."""
    _ensure_source_on_path()
    import torch
    from h3_runtime import longcat as base
    from score_h20_v5 import session_summary
    from vllm_omni.diffusion.models.longcat_image.sparseedit_pipeline import LongCatSparseDenoiser
    from vllm_omni.diffusion.models.longcat_image.sparseedit_runtime import LongCatSparseEditConfig

    root = ASSETS / "longcat"
    contract, cal = base.frozen_cases(root, "cal3")
    _, test = base.frozen_cases(root, "formal")
    write(out / "model.json", base.verify_model(model, contract))
    write(out / "environment.json", base.verify_environment(contract))
    cases = test[:6] if formal else cal
    split = "regret_speed6" if formal else "regret_cal3"

    rows: list[dict] = []
    sessions: list[dict] = []

    with base.open_model(torch, model, contract) as (pipeline, resident):
        write(out / "placement.json", resident)
        for ratio in H10_RATIOS:
            budget_pct = round(ratio * 100)
            for case in cases:
                tag = case["case_tag"]
                fixed = None
                ready_row = None
                for arm in ("direct", "ready"):
                    target = cell(out, 1024, split, ratio, 0, tag, arm)
                    wall_ms, timing, trace = _run_longcat_arm(
                        torch, pipeline, case, target, ratio=ratio, arm=arm, fixed_trace=fixed
                    )
                    if fixed is None:
                        fixed = trace
                    rec = record(
                        target,
                        case=case,
                        side=1024,
                        split=split,
                        ratio=ratio,
                        rep=0,
                        arm=arm,
                        wall=wall_ms,
                        timing=timing,
                        out=out,
                    )
                    rows.append(rec)
                    if arm == "ready":
                        ready_row = rec

                warm_denoiser = LongCatSparseDenoiser(
                    pipeline,
                    LongCatSparseEditConfig(ratio=ratio),
                    mode="ready",
                    graph=True,
                    graph_fallback=False,
                    online=False,
                )
                call_rows: list[dict] = []
                try:
                    for rep in (0, 1):
                        if rep > 0:
                            warm_denoiser.reset_for_session_request()
                        target = cell(out, 1024, split, ratio, rep, tag, "sparse_graph")
                        wall_ms, timing, _ = _run_longcat_arm(
                            torch,
                            pipeline,
                            case,
                            target,
                            ratio=ratio,
                            arm="sparse_graph",
                            fixed_trace=fixed,
                            denoiser=warm_denoiser,
                        )
                        rec = record(
                            target,
                            case=case,
                            side=1024,
                            split=split,
                            ratio=ratio,
                            rep=rep,
                            arm="sparse_graph",
                            wall=wall_ms,
                            timing=timing,
                            out=out,
                        )
                        rows.append(rec)
                        call_rows.append(rec)
                finally:
                    warm_denoiser.graph_buffers.clear()
                    for state in warm_denoiser.branches.values():
                        state.cache.reset_request()
                    del warm_denoiser
                    gc.collect()
                    torch.cuda.empty_cache()

                if ready_row is not None and len(call_rows) >= 2:
                    sess = session_summary(ready_row, call_rows[0], call_rows[1:])
                    sess.update(
                        model="longcat",
                        resolution=1024,
                        budget_pct=budget_pct,
                        arm="sparse_graph",
                        case_tag=tag,
                        capture_ms=call_rows[0].get("capture_wall_ms"),
                    )
                    sessions.append(sess)

    write(out / "sessions.json", sessions)
    grid = _summarize_regret_grid(rows, sessions)
    write(out / "regret_grid.json", grid)
    return rows, {
        "shard": "regret-grid-longcat-1024",
        "resolution": 1024,
        "split": split,
        "requests": len(rows),
        "sessions": len(sessions),
        "regret_grid_path": "regret_grid.json",
    }


def _perlayer_options(mode: str, ratio: float = 0.2) -> dict[str, Any]:
    return {
        "flux_acceleration_method": "sparseedit_perlayer",
        "sparseedit_per_layer_mode": mode,
        "sparseedit_ratio": float(ratio),
        "sparseedit_warmup_steps": 8,
        "sparseedit_refresh_interval": 15,
        "sparseedit_return_metadata": True,
    }


def run_perlayer_768(out: Path, model: Path, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run D1 layer-shared vs per-layer raw/annealed Top-K ablation on FLUX 768px."""
    from h2_runtime.flux_native import native_worker
    from h7_baselines import _common_worker_kwargs, _load_flux_cohort

    cal, _, test = _load_flux_cohort(out, model)
    splits = [("cal3", cal), ("online_heldout", test)] if formal else [("cal3", cal)]
    side = 768
    ratio = 0.2
    modes = (
        ("perlayer_layer_shared", "layer_shared"),
        ("perlayer_raw", "per_layer_raw"),
        ("perlayer_annealed", "per_layer_annealed"),
    )
    rows: list[dict] = []

    with native_worker(model, **_common_worker_kwargs()) as worker:
        for split, cases in splits:
            for case in cases:
                for arm, mode in modes:
                    opts = _perlayer_options(mode, ratio)
                    target = cell(out, side, split, ratio, 0, case["case_tag"], arm)
                    wall, timing, md = run_flux_case(
                        worker,
                        target,
                        case,
                        side,
                        ratio,
                        arm,
                        None,
                        options_override=opts,
                        method_override="sparseedit_perlayer",
                        check_batched_graph=False,
                    )
                    if (timing["full_steps"], timing["sparse_steps"], timing["reuse_steps"]) != (9, 19, 0):
                        raise ValueError(
                            f"unexpected per-layer step counts for {arm}: {timing}"
                        )
                    jacc = md.get("jaccard_summary") or {}
                    timing["per_layer_mode"] = mode
                    timing["layer_to_layer_jaccard"] = jacc.get("layer_to_layer_mean")
                    timing["step_to_step_jaccard"] = jacc.get("step_to_step_mean")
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

    arm_summary: dict[str, Any] = {}
    for arm, mode in modes:
        held = [r for r in rows if r["arm"] == arm and (not formal or r["split"] == "online_heldout")]
        arm_summary[arm] = {
            "mode": mode,
            "n": len(held),
            "median_wall_ms": _median_or_none([r["request_wall_ms"] for r in held]),
            "mean_wall_ms": _mean_or_none([r["request_wall_ms"] for r in held]),
            "median_sparse_step_ms": _median_or_none(
                [r["sparse_step_ms"] for r in held if r.get("sparse_step_ms") is not None]
            ),
            "mean_layer_to_layer_jaccard": _mean_or_none(
                [r["layer_to_layer_jaccard"] for r in held if r.get("layer_to_layer_jaccard") is not None]
            ),
            "mean_step_to_step_jaccard": _mean_or_none(
                [r["step_to_step_jaccard"] for r in held if r.get("step_to_step_jaccard") is not None]
            ),
        }
    write(out / "perlayer_summary.json", {"resolution": side, "formal": formal, "arms": arm_summary})
    return rows, {
        "shard": "perlayer-768",
        "resolution": side,
        "requests": len(rows),
        "perlayer_summary_path": "perlayer_summary.json",
        "arms": list(arm_summary),
    }


def _run_flux_fixed_or_online_arms(
    out: Path,
    model: Path,
    *,
    side: int,
    cases: list[dict],
    cal_warmup_case: dict,
    split: str,
    arm_specs: list[dict[str, Any]],
) -> list[dict]:
    from h2_runtime.flux_native import native_worker
    from h7_baselines import _common_worker_kwargs

    common = _common_worker_kwargs()
    rows: list[dict] = []
    for spec in arm_specs:
        arm = spec["arm"]
        ratio = float(spec["ratio"])
        opts = spec["options"]
        check_batched = bool(spec.get("check_batched_graph", False))
        worker_kwargs = spec.get("worker_kwargs", {})
        with native_worker(model, **common, **worker_kwargs) as worker:
            warm_dir = out / "warmup" / f"{side}_{arm}"
            warm_dir.mkdir(parents=True, exist_ok=True)
            run_flux_case(
                worker,
                warm_dir,
                cal_warmup_case,
                side,
                ratio,
                arm,
                None,
                options_override=opts,
                check_batched_graph=check_batched,
            )
            for case in cases:
                target = cell(out, side, split, ratio, 0, case["case_tag"], arm)
                wall, timing, md = run_flux_case(
                    worker,
                    target,
                    case,
                    side,
                    ratio,
                    arm,
                    None,
                    options_override=opts,
                    check_batched_graph=check_batched,
                )
                route_md = md.get("track_a_warmup_route") or {}
                if route_md:
                    timing["routed_profile"] = route_md.get("profile")
                    timing["original_profile"] = route_md.get("original_profile", route_md.get("profile"))
                    timing["routed_k"] = route_md.get("K")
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
    return rows


def run_controller_route_768(out: Path, model: Path, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run D2 Part A request-level routing fixed-profile ablations on FLUX 768px."""
    from h7_baselines import (
        AGGRESSIVE_K_768,
        CONSERVATIVE_K_768,
        _load_flux_cohort,
        ratio_for_k,
        routing_options,
    )

    cal, _, test = _load_flux_cohort(out, model)
    cases = test if formal else cal
    split = "online_heldout" if formal else "cal3"
    _, base_pad64 = flux_options(0.2, "online_pad64", None)
    arm_specs = [
        {
            "arm": "fixed_aggr_konly",
            "ratio": ratio_for_k(AGGRESSIVE_K_768),
            "options": routing_options(AGGRESSIVE_K_768),
            "check_batched_graph": False,
            "worker_kwargs": {},
        },
        {
            "arm": "fixed_cons_konly",
            "ratio": ratio_for_k(CONSERVATIVE_K_768),
            "options": routing_options(CONSERVATIVE_K_768),
            "check_batched_graph": False,
            "worker_kwargs": {},
        },
        {
            "arm": "fixed_aggr_kb",
            "ratio": 0.2,
            "options": dict(base_pad64),
            "check_batched_graph": True,
            "worker_kwargs": {
                "paper_budget": True,
                "paper_joint": True,
                "paper_force_profile": "aggressive",
            },
        },
        {
            "arm": "fixed_cons_kb",
            "ratio": 0.2,
            "options": dict(base_pad64),
            "check_batched_graph": True,
            "worker_kwargs": {
                "paper_budget": True,
                "paper_joint": True,
                "paper_force_profile": "conservative",
            },
        },
    ]
    rows = _run_flux_fixed_or_online_arms(
        out,
        model,
        side=768,
        cases=cases,
        cal_warmup_case=cal[0],
        split=split,
        arm_specs=arm_specs,
    )
    return rows, {
        "shard": "controller-route-768",
        "resolution": 768,
        "split": split,
        "requests": len(rows),
        "arms": [s["arm"] for s in arm_specs],
    }


def run_controller_step_768(out: Path, model: Path, formal: bool) -> tuple[list[dict], dict[str, Any]]:
    """Run D2 Part B step-level dynamic reuse/refresh ablations on FLUX 768px."""
    from h7_baselines import _load_flux_cohort

    cal, _, test = _load_flux_cohort(out, model)
    cases = test if formal else cal
    split = "online_heldout" if formal else "cal3"
    _, base_pad64 = flux_options(0.2, "online_pad64", None)
    no_refresh_opts = {**base_pad64, "sparseedit_refresh_interval": 0}
    arm_specs = [
        {
            "arm": "ctrl_no_reuse",
            "ratio": 0.2,
            "options": dict(base_pad64),
            "check_batched_graph": True,
            "worker_kwargs": {
                "paper_budget": True,
                "paper_joint": True,
                "paper_max_consecutive_reuse": 0,
            },
        },
        {
            "arm": "ctrl_fixed_reuse_stride2",
            "ratio": 0.2,
            "options": dict(base_pad64),
            "check_batched_graph": True,
            "worker_kwargs": {
                "paper_budget": True,
                "paper_joint": True,
                "paper_fixed_reuse_steps": "9,11,13,15,17,19,21,25,27",
            },
        },
        {
            "arm": "ctrl_fixed_reuse_matched",
            "ratio": 0.2,
            "options": dict(base_pad64),
            "check_batched_graph": True,
            "worker_kwargs": {
                "paper_budget": True,
                "paper_joint": True,
                "paper_fixed_reuse_steps": "10,13,16,19,22,26",
            },
        },
        {
            "arm": "ctrl_no_refresh",
            "ratio": 0.2,
            "options": no_refresh_opts,
            "check_batched_graph": True,
            "worker_kwargs": {
                "paper_budget": True,
                "paper_joint": True,
                "paper_no_refresh": True,
            },
        },
    ]
    rows = _run_flux_fixed_or_online_arms(
        out,
        model,
        side=768,
        cases=cases,
        cal_warmup_case=cal[0],
        split=split,
        arm_specs=arm_specs,
    )
    return rows, {
        "shard": "controller-step-768",
        "resolution": 768,
        "split": split,
        "requests": len(rows),
        "arms": [s["arm"] for s in arm_specs],
    }


def execute_h10(shard: str, out: Path, model: Path, formal: bool) -> str:
    """Execute one named H10 shard and persist requests.json + summary.json."""
    if shard not in H10_SHARDS:
        raise ValueError(f"unsupported H10 shard: {shard}")
    out.mkdir(parents=True, exist_ok=True)
    check_no_foreign_cuda_process()

    dispatch = {
        "fixed48-flux-768": lambda: run_fixed48_flux(out, model, side=768, formal=formal),
        "fixed48-flux-1024": lambda: run_fixed48_flux(out, model, side=1024, formal=formal),
        "fixed48-qwen-768": lambda: run_fixed48_qwen(out, model, side=768, formal=formal),
        "fixed48-qwen-1024": lambda: run_fixed48_qwen(out, model, side=1024, formal=formal),
        "fixed48-longcat-1024": lambda: run_fixed48_longcat(out, model, formal=formal),
        "perlayer-768": lambda: run_perlayer_768(out, model, formal),
        "controller-route-768": lambda: run_controller_route_768(out, model, formal),
        "controller-step-768": lambda: run_controller_step_768(out, model, formal),
        "regret-grid-flux-768": lambda: run_regret_grid_flux(out, model, side=768, formal=formal),
        "regret-grid-flux-1024": lambda: run_regret_grid_flux(out, model, side=1024, formal=formal),
        "regret-grid-qwen-768": lambda: run_regret_grid_qwen(out, model, side=768, formal=formal),
        "regret-grid-qwen-1024": lambda: run_regret_grid_qwen(out, model, side=1024, formal=formal),
        "regret-grid-longcat-1024": lambda: run_regret_grid_longcat(out, model, formal=formal),
    }
    # Each D3 calibration uses fresh workers on this shard's locked UUID. The
    # evaluation cases never provide timing constants for their own selection.
    calibration = []
    if formal and shard.startswith("regret-grid-"):
        cal_dir = out / "calibration"
        cal_dir.mkdir()
        family, side = shard.removeprefix("regret-grid-").split("-")
        if family == "longcat":
            cal_rows, _ = run_regret_grid_longcat(cal_dir, model, formal=False)
        else:
            runner = run_regret_grid_flux if family == "flux" else run_regret_grid_qwen
            cal_rows, _ = runner(cal_dir, model, side=int(side), formal=False)
        calibration = [dict(row, png="calibration/" + row["png"]) for row in cal_rows]
        write(cal_dir / "requests.json", cal_rows)
    rows, summary = dispatch[shard]()
    if calibration:
        summary["calibration_requests"] = len(calibration)
        summary["evaluation_requests"] = len(rows)
        rows = calibration + rows
        summary["requests"] = len(rows)
    write(out / "requests.json", rows)
    write(out / "summary.json", summary)
    check_no_foreign_cuda_process()
    return "PASS"
