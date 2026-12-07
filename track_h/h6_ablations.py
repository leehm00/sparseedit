# SPDX-License-Identifier: Apache-2.0
"""H6: Systems & mechanism ablation studies ported cleanly to H20."""

import gc
import importlib
import os
from pathlib import Path
from statistics import mean, median
import sys
import time

from hopper_io import sha, write
from run_stage import (
    ASSETS,
    SEED,
    cell,
    check_no_foreign_cuda_process,
    cohort,
    event_values,
    frozen_cases,
    model_features,
    native_stats,
    qwen_model,
    record,
    reuse_values,
    run_flux_case,
    verify_sparse,
)
from run_track_h import ROOT

CUMULATIVE_MODES = ("direct", "norm", "qkv", "inplace", "context", "fusion", "full")
LAYOUT_2X2_MODES = ("raw_perlayer", "raw_shared", "ready_perlayer", "ready_shared")
ROLE_REFRESH_ARMS = (
    "dense",
    "sparseedit_pack",
    "sparseedit_pad64",
    "pad128",
    "freeze_text_l0",
    "refresh_generated_only",
    "refresh_freeze_at_4",
)
MULTI_BUDGET_SEQUENCE = ((0.1, 0), (0.35, 1), (0.1, 0), (0.2, 2), (0.35, 1), (0.2, 2)) * 2
TRAJECTORY_FREE_ARMS = ("varlen_eager", "varlen_graph", "b1_decision_terminal_b2", "serial_graph")
TRAJECTORY_FORCED_ARMS = ("forced_b1_eager", "forced_varlen_eager", "forced_varlen_graph")


def cumulative_options(mode, ratio, trace):
    """Build FluxKontextAccelerationConfig extra_args for the 7-step attribution ladder."""
    from h2_runtime.controls.run_flux_specialized_runtime import base_extra_args

    variant = {
        "inplace": "inplace",
        "context": "transformed",
        "fusion": "transformed",
        "full": "graph_reuse",
    }.get(mode, "baseline")
    opts = base_extra_args(variant, replay_trace=str(trace) if trace else "", collect_trace=False)
    opts.update(
        sparseedit_ratio=ratio,
        sparseedit_cfg_execution="serial",
        sparseedit_direct_ops="off",
        sparseedit_template_capacity=1,
        sparseedit_layer_fusion=False,
        sparseedit_stage_fusion=False,
        sparseedit_share_condition=False,
        sparseedit_share_positions=False,
        sparseedit_share_joint=False,
        sparseedit_request_position_reuse=False,
        sparseedit_condition_bank_shared=False,
        sparseedit_condition_plan_mode="off",
    )
    if mode in ("direct", "norm"):
        opts["sparseedit_direct_ops"] = "eager" if mode == "direct" else "qkv"
    if mode in ("fusion", "full"):
        opts.update(
            sparseedit_layer_fusion=True,
            sparseedit_stage_fusion=True,
            sparseedit_share_condition=True,
            sparseedit_share_positions=True,
            sparseedit_share_joint=True,
            sparseedit_request_position_reuse=True,
        )
    if mode == "full":
        opts.update(
            sparseedit_condition_plan_mode="reuse",
            sparseedit_template_capacity=3,
            sparseedit_condition_bank_shared=True,
        )
    return opts


def layout_2x2_options(mode, ratio, trace):
    """Build FluxKontextAccelerationConfig extra_args for raw/ready x per-layer/shared."""
    from h2_runtime.controls import protocol

    layout = "raw" if mode.startswith("raw") else "rotated"
    shared = mode.endswith("shared")
    opts = protocol.options("full", str(trace) if trace else "")
    opts.update(
        sparseedit_ratio=ratio,
        sparseedit_collect_trace=False,
        sparseedit_cache_layout=layout,
        sparseedit_cfg_execution="serial",
        sparseedit_template_capacity=1,
        sparseedit_layer_fusion=True,
        sparseedit_stage_fusion=True,
        sparseedit_share_condition=True,
        sparseedit_share_positions=shared,
        sparseedit_share_joint=shared,
        sparseedit_request_position_reuse=shared,
        sparseedit_condition_plan_mode="reuse",
    )
    return opts, layout


def role_refresh_options(arm, trace):
    """Build method and extra_args for FLUX text-prefix L_act and refresh ablations."""
    from h2_runtime.controls import protocol

    if arm == "dense":
        return "dense", {"sparseedit_return_metadata": True}, False
    opts = protocol.options("full", str(trace) if trace else "")
    opts.update(sparseedit_ratio=0.2, sparseedit_collect_trace=False)
    batched = True
    if arm == "sparseedit_pack":
        opts.update(sparseedit_cfg_execution="batched", sparseedit_template_capacity=1, sparseedit_pack_projection=True)
    elif arm == "sparseedit_pad64":
        opts.update(
            sparseedit_cfg_execution="batched",
            sparseedit_template_capacity=1,
            sparseedit_pack_projection=True,
            sparseedit_active_text_tokens=64,
        )
    elif arm == "pad128":
        opts.update(
            sparseedit_cfg_execution="batched",
            sparseedit_template_capacity=1,
            sparseedit_pack_projection=True,
            sparseedit_active_text_tokens=128,
        )
    elif arm == "freeze_text_l0":
        opts.update(
            sparseedit_cfg_execution="batched",
            sparseedit_template_capacity=1,
            sparseedit_pack_projection=True,
            sparseedit_freeze_text=True,
        )
    elif arm == "refresh_generated_only":
        batched = False
        opts.update(sparseedit_cfg_execution="serial", sparseedit_refresh_mode="generated_only")
    elif arm == "refresh_freeze_at_4":
        batched = False
        opts.update(
            sparseedit_cfg_execution="serial",
            sparseedit_refresh_mode="generated_only",
            sparseedit_warmup_ref_freeze_step=4,
        )
    else:
        raise ValueError(f"unknown FLUX role/refresh arm: {arm}")
    return "sparseedit", opts, batched


def multi_budget_options(policy, ratio, trace):
    """Build FluxKontextAccelerationConfig extra_args for 12-req 3-budget alternating sequence."""
    from h2_runtime.controls import protocol

    opts = protocol.options("full", str(trace) if trace else "")
    opts.update(
        sparseedit_ratio=ratio,
        sparseedit_collect_trace=False,
        sparseedit_cfg_execution="serial",
    )
    if policy == "singleton":
        opts.update(sparseedit_template_capacity=1, sparseedit_condition_bank_shared=False)
    elif policy == "demand_cap2":
        opts.update(sparseedit_template_capacity=2, sparseedit_condition_bank_shared=True)
    elif policy == "demand_cap3":
        opts.update(sparseedit_template_capacity=3, sparseedit_condition_bank_shared=True)
    elif policy == "eager_prewarm":
        opts.update(
            sparseedit_template_capacity=3,
            sparseedit_condition_bank_shared=True,
            sparseedit_prewarm_ratios=[0.1, 0.2, 0.35],
            sparseedit_prewarm_boundary="startup",
        )
    else:
        raise ValueError(f"unknown multi-budget session policy: {policy}")
    return opts


def _flux_witness_trace(worker, root, out, case, side, ratio):
    trace = root / "traces" / f"{case['case_tag']}.json"
    if side == 768 and abs(ratio - 0.2) < 1e-8 and trace.is_file():
        return trace
    witness = out / "witness" / str(side) / f"k{round(ratio * 100):02d}" / case["case_tag"]
    if not witness.exists():
        witness.mkdir(parents=True)
        run_flux_case(worker, witness, case, side, ratio, "trace_witness", None, collect=True)
    return witness / "trace.json"


def run_selector_microbench(side):
    """Measure isolated paper_selector + SpecializedExecutionPlan packing on CUDA BF16 tensors."""
    source_str = str(ROOT / "source")
    if source_str not in sys.path:
        sys.path.insert(0, source_str)

    import torch
    from vllm_omni.diffusion.models.flux.acceleration import gather_ids, gather_tokens
    from vllm_omni.diffusion.models.flux.flux_pipeline_mixin import FluxPipelineMixin
    from vllm_omni.diffusion.models.flux.paper_selector import select_paper_mask, select_paper_tokens
    from vllm_omni.diffusion.models.flux.specialized_plan import SpecializedExecutionPlan

    gh = gw = side // 16
    n = gh * gw
    c = 64
    device = torch.device("cuda")
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    previous = torch.randn((1, n, c), generator=gen, device=device, dtype=torch.bfloat16)
    older = torch.randn((1, n, c), generator=gen, device=device, dtype=torch.bfloat16)
    latents = torch.randn((1, n, c), generator=gen, device=device, dtype=torch.bfloat16)
    age = torch.randint(0, 6, (1, n), generator=gen, device=device, dtype=torch.int64)
    ids = FluxPipelineMixin._prepare_latent_image_ids(gh, gw, device, torch.bfloat16)

    records = []
    try:
        for budget_pct in (10, 20, 35):
            k = int(n * budget_pct / 100)
            for endpoint in ("full", "direct"):
                plan = None
                if endpoint == "full":
                    plan = SpecializedExecutionPlan(
                        variant="graph_reuse",
                        generated_token_count=n,
                        reference_token_count=n,
                        active_token_count=k,
                        latent_channels=c,
                        dtype=torch.bfloat16,
                        device=device,
                        generated_ids=ids,
                        fuse_stage=True,
                    )
                try:
                    def step_fn():
                        if endpoint == "full":
                            mask, priority, indices = select_paper_tokens(
                                previous, older, age, k, gh, gw, local_weight=0.5
                            )
                            packed_idx, packed_latents, packed_ids = plan.bind_sparse(latents, indices)
                            return mask, priority, packed_idx, packed_latents, packed_ids
                        mask, priority = select_paper_mask(
                            previous, older, age, k, gh, gw, local_weight=0.5
                        )
                        indices = mask.nonzero(as_tuple=False)[:, 1].reshape(1, k)
                        return mask, priority, indices, gather_tokens(latents, indices), gather_ids(ids, indices)

                    for _ in range(5):
                        out = step_fn()
                        del out
                    torch.cuda.synchronize()
                    base_alloc = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    host_ms, stream_ms = [], []
                    start_ev = torch.cuda.Event(enable_timing=True)
                    end_ev = torch.cuda.Event(enable_timing=True)
                    for _ in range(30):
                        t0 = time.perf_counter_ns()
                        start_ev.record()
                        out = step_fn()
                        end_ev.record()
                        end_ev.synchronize()
                        t1 = time.perf_counter_ns()
                        host_ms.append((t1 - t0) / 1e6)
                        stream_ms.append(float(start_ev.elapsed_time(end_ev)))
                        del out
                    peak_delta = max(0, int(torch.cuda.max_memory_allocated()) - int(base_alloc))
                    records.append(
                        {
                            "resolution": side,
                            "budget_pct": budget_pct,
                            "tokens": n,
                            "active_tokens": k,
                            "endpoint": endpoint,
                            "stage_backend": plan.stage_backend if plan is not None else "direct_gather",
                            "median_host_ms": median(host_ms),
                            "mean_host_ms": mean(host_ms),
                            "median_stream_ms": median(stream_ms),
                            "mean_stream_ms": mean(stream_ms),
                            "incremental_peak_allocated_bytes": peak_delta,
                        }
                    )
                finally:
                    if plan is not None:
                        plan.release()
    finally:
        del previous, older, latents, age, ids
        gc.collect()
        torch.cuda.empty_cache()
    return {"resolution": side, "warmup_iters": 5, "measured_iters": 30, "records": records}


def run_flux_systems(out, model, *, side, formal=False):
    """Run all H6 FLUX system ablations (cumulative, 2x2, role/refresh, 12-req, microbench)."""
    from h2_runtime.flux_native import load_bundle, native_worker, verify_model

    root = ASSETS / "flux"
    bundle = load_bundle(root)
    cal = frozen_cases(root, "calibration")
    independent = frozen_cases(ASSETS / "flux_independent6", "calibration")
    test = frozen_cases(root, "test")
    cohort(cal, independent, test)
    write(out / "model.json", verify_model(model, bundle))

    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    common = dict(
        gpu_uuid=uuid,
        profile=True,
        stage_memory=True,
        source_root=ROOT / "source",
        encoder_residency="resident",
    )
    rows = []
    budgets = (0.1, 0.2, 0.35) if side == 768 else (0.2,)

    # Sub-experiments A, B, and C share the baseline serial/batched single-template worker.
    with native_worker(model, **common) as worker:
        # A. 7-step cumulative component breakdown
        for ratio in budgets:
            for case in cal:
                trace = _flux_witness_trace(worker, root, out, case, side, ratio)
                for mode in CUMULATIVE_MODES:
                    target = cell(out, side, "h6_cumulative", ratio, 0, case["case_tag"], mode)
                    opts = cumulative_options(mode, ratio, trace)
                    wall, timing, _ = run_flux_case(
                        worker, target, case, side, ratio, mode, trace,
                        options_override=opts, check_batched_graph=False,
                    )
                    rows.append(
                        record(
                            target, case=case, side=side, split="h6_cumulative",
                            ratio=ratio, rep=0, arm=mode, wall=wall, timing=timing, out=out,
                        )
                    )

        # B. Same-graph raw vs ready x per-layer vs shared (2x2)
        import numpy as np
        from PIL import Image

        for ratio in budgets:
            for case in cal:
                trace = _flux_witness_trace(worker, root, out, case, side, ratio)
                layout_shas = {}
                layout_paths = {}
                for mode in LAYOUT_2X2_MODES:
                    target = cell(out, side, "h6_layout_2x2", ratio, 0, case["case_tag"], mode)
                    opts, layout = layout_2x2_options(mode, ratio, trace)
                    wall, timing, md = run_flux_case(
                        worker, target, case, side, ratio, mode, trace,
                        options_override=opts, check_batched_graph=False,
                    )
                    summary = md["summary"]
                    if not summary["graph_active"] or summary["graph_fallback"]:
                        raise ValueError(f"H6 layout 2x2 {mode} failed CUDA graph capture")
                    if summary["specialized_cache_mode"] != layout:
                        raise ValueError(
                            f"H6 layout 2x2 {mode} cache mode {summary['specialized_cache_mode']} != {layout}"
                        )
                    png_hash = sha(target / "output.png")
                    if layout in layout_shas:
                        if png_hash != layout_shas[layout]:
                            raise ValueError(
                                f"H6 layout 2x2 {mode} diverged within {layout} layout for {case['case_tag']}"
                            )
                    else:
                        layout_shas[layout] = png_hash
                        layout_paths[layout] = target / "output.png"
                    timing["layout_exact_sha"] = True
                    if layout == "rotated" and "raw" in layout_paths:
                        with Image.open(layout_paths["raw"]) as a_img, Image.open(layout_paths["rotated"]) as b_img:
                            diff = np.abs(
                                np.asarray(a_img, dtype=np.int16) - np.asarray(b_img, dtype=np.int16)
                            )
                        max_diff = int(diff.max())
                        mean_diff = float(diff.mean())
                        if max_diff > 1 or mean_diff > 0.05:
                            raise ValueError(
                                f"H6 layout 2x2 {mode} vs raw exceeded 1-LSB bound: "
                                f"max_abs_diff={max_diff} mean_abs_diff={mean_diff:.6f}"
                            )
                        timing["raw_vs_ready_max_abs_diff"] = max_diff
                        timing["raw_vs_ready_mean_abs_diff"] = mean_diff
                    rows.append(
                        record(
                            target, case=case, side=side, split="h6_layout_2x2",
                            ratio=ratio, rep=0, arm=mode, wall=wall, timing=timing, out=out,
                        )
                    )

        # C. Role boundary & refresh ablations (cal3 in cal3 mode; cal9 in formal mode)
        role_cases = cal + independent if formal else cal
        for case in role_cases:
            trace = _flux_witness_trace(worker, root, out, case, side, 0.2)
            for arm in ROLE_REFRESH_ARMS:
                target = cell(out, side, "h6_role_refresh", 0.2, 0, case["case_tag"], arm)
                method, opts, batched = role_refresh_options(arm, trace)
                wall, timing, md = run_flux_case(
                    worker, target, case, side, 0.2, arm, None if arm == "dense" else trace,
                    options_override=opts, method_override=method, check_batched_graph=batched,
                )
                if arm in ("refresh_generated_only", "refresh_freeze_at_4"):
                    gen_steps = [r["step"] for r in md["step_records"] if r.get("generated_only_calibration")]
                    expected_gen = [4, 5, 6, 7, 23] if arm == "refresh_freeze_at_4" else [23]
                    if gen_steps != expected_gen:
                        raise ValueError(f"H6 {arm} generated_only steps {gen_steps} != {expected_gen}")
                rows.append(
                    record(
                        target, case=case, side=side, split="h6_role_refresh",
                        ratio=0.2, rep=0, arm=arm, wall=wall, timing=timing, out=out,
                    )
                )

        # Pre-generate 12-req witness traces while the single-template worker is still active.
        seq_traces = {
            (ratio, idx): _flux_witness_trace(worker, root, out, cal[idx], side, ratio)
            for ratio, idx in sorted(set(MULTI_BUDGET_SEQUENCE))
        }

    # D. 12-request 3-budget alternating sequence across cache lifecycle policies
    policy_summaries = {}
    for policy in ("singleton", "demand_cap2", "demand_cap3", "eager_prewarm"):
        session_env = "singleton" if policy == "singleton" else "demand"
        policy_rows = []
        with native_worker(model, session=session_env, **common) as worker:
            for seq_idx, (ratio, case_idx) in enumerate(MULTI_BUDGET_SEQUENCE):
                case = cal[case_idx]
                trace = seq_traces[(ratio, case_idx)]
                arm_label = f"{policy}_s{seq_idx:02d}"
                target = cell(out, side, "h6_multi_budget_12req", ratio, seq_idx, case["case_tag"], arm_label)
                opts = multi_budget_options(policy, ratio, trace)
                wall, timing, md = run_flux_case(
                    worker, target, case, side, ratio, arm_label, trace,
                    options_override=opts, check_batched_graph=False,
                )
                pool = md["run_config"]["graph"]["template_reuse"]["pool"]
                policy_rows.append(
                    {
                        "seq_index": seq_idx,
                        "ratio": ratio,
                        "case_tag": case["case_tag"],
                        "request_wall_ms": wall,
                        "capture_steps": md["timing"].get("capture_step_indices", []),
                        "pool": pool,
                    }
                )
                rows.append(
                    record(
                        target, case=case, side=side, split="h6_multi_budget_12req",
                        ratio=ratio, rep=seq_idx, arm=policy, wall=wall, timing=timing, out=out,
                    )
                )
        policy_summaries[policy] = {
            "total_wall_ms": sum(r["request_wall_ms"] for r in policy_rows),
            "total_captures": sum(len(r["capture_steps"]) for r in policy_rows),
            "final_pool": policy_rows[-1]["pool"],
            "requests": policy_rows,
        }
    write(out / "multi_budget_12req.json", {"resolution": side, "policies": policy_summaries})

    # E. Isolated selector + pack microbenchmark (GPU clear after closing native_worker)
    microbench = run_selector_microbench(side)
    write(out / "selector_microbench.json", microbench)
    write(out / "requests.json", rows)
    write(
        out / "summary.json",
        {
            "shard": f"flux-{side}",
            "resolution": side,
            "formal": formal,
            "request_count": len(rows),
            "multi_budget_12req_path": "multi_budget_12req.json",
            "selector_microbench_path": "selector_microbench.json",
        },
    )
    return "PASS"


def run_qwen_trajectory(out, model, *, side=768, formal=False):
    """Run H6 Qwen C1 trajectory consistency diagnostic (varlen_eager, b1_decision_terminal_b2, etc.)."""
    del formal
    source_str = str(ROOT / "source")
    if source_str not in sys.path:
        sys.path.insert(0, source_str)

    import torch
    from PIL import Image
    from track_h_qwen.frozen.qwen_image.sparseedit_native_runtime import QwenSparseEditConfig
    from track_h_qwen.native import patch
    from track_h_qwen.qwen_trajectory import make_denoiser, policy_trace_equal

    cal = frozen_cases(ASSETS / "qwen", "calibration")
    independent = frozen_cases(ASSETS / "qwen_independent6", "calibration")
    test = frozen_cases(ASSETS / "qwen", "test")
    cohort(cal, independent, test)

    pipeline, identity = qwen_model(torch, model)
    write(out / "model.json", identity)
    module = importlib.import_module(type(pipeline).__module__)

    rows = []
    summaries = []
    with torch.inference_mode():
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

        def run_one(case, arm, *, collect=False, force=None):
            tag = case["case_tag"]
            target = cell(out, side, "h6_trajectory", 0.2, 0, tag, arm)
            pos_cpu, neg_cpu = prepared[tag]
            pos = tuple(t.to("cuda") if t is not None else None for t in pos_cpu)
            neg = tuple(t.to("cuda") if t is not None else None for t in neg_cpu)
            runner = make_denoiser(pipeline, QwenSparseEditConfig(ratio=0.2), arm, collect=collect, force=force)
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
                    raise RuntimeError(f"Qwen trajectory arm {arm} did not observe VAE release")
                metadata = result.metadata
                actions = metadata["step_actions"]
                verify_sparse(actions, metadata, 0)
                trace_steps = result.trace.payload()["steps"]
                if force is not None and not policy_trace_equal(force, trace_steps):
                    raise RuntimeError(f"forced replay {arm} diverged from baseline trace")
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
                cap_ms = sum(max(0, indexed[s] - timing["sparse_step_ms"]) for s in capture_steps)
                feats = model_features(timing, wall, trials=len(capture_steps), capture_ms=cap_ms)
                row = record(
                    target, case=case, side=side, split="h6_trajectory",
                    ratio=0.2, rep=0, arm=arm, wall=wall, timing=feats, out=out,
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

        with patch(module, "calculate_dimensions", lambda fn: lambda _area, ratio: fn(side * side, ratio)):
            try:
                for case in cal:
                    base_row, base_steps, base_audit = run_one(case, "b1_eager", collect=True)
                    rows.append(base_row)
                    comparisons = {}
                    for arm in (*TRAJECTORY_FREE_ARMS, *TRAJECTORY_FORCED_ARMS):
                        force = base_audit if arm in TRAJECTORY_FORCED_ARMS else None
                        arm_row, arm_steps, _ = run_one(case, arm, collect=False, force=force)
                        rows.append(arm_row)
                        div_step = next(
                            (
                                step
                                for step, (left, right) in enumerate(zip(base_steps, arm_steps, strict=True))
                                if not policy_trace_equal([left], [right])
                            ),
                            None,
                        )
                        comparisons[arm] = {
                            "trace_equal": div_step is None,
                            "first_divergence_step": div_step,
                            "baseline_tie_at_divergence": (
                                base_audit[div_step]["selector_tie"] if div_step is not None else None
                            ),
                            "exact_png_sha": arm_row["png_sha256"] == base_row["png_sha256"],
                            "request_wall_ms": arm_row["request_wall_ms"],
                        }
                    summaries.append({"case_tag": case["case_tag"], "comparisons": comparisons})
            finally:
                for img in images.values():
                    img.close()

    write(out / "trajectory_summary.json", {"resolution": side, "cases": summaries})
    write(out / "requests.json", rows)
    write(
        out / "summary.json",
        {
            "shard": "qwen-768",
            "resolution": side,
            "request_count": len(rows),
            "trajectory_summary_path": "trajectory_summary.json",
        },
    )
    return "PASS"


def execute_h6(shard, out, model, formal):
    """Execute one named H6 shard."""
    if shard == "qwen-768":
        return run_qwen_trajectory(out, model, side=768, formal=formal)
    if shard == "flux-768":
        return run_flux_systems(out, model, side=768, formal=formal)
    if shard == "flux-1024":
        return run_flux_systems(out, model, side=1024, formal=formal)
    raise ValueError(f"unsupported H6 shard: {shard}")
