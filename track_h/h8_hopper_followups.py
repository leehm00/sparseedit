# SPDX-License-Identifier: Apache-2.0
"""Stage H8: Hopper SM90 diagnostics and follow-up experiments E1-E5."""

from __future__ import annotations

from contextlib import contextmanager
import gc
import importlib
import json
import os
from pathlib import Path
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
    frozen_cases,
    model_features,
    native_stats,
    qwen_model,
    qwen_session_case,
    qwen_sparse,
    record,
    reuse_values,
    run_flux_case,
    second_order,
    verify_sparse,
)
from run_track_h import ROOT

H8_SHARDS = (
    "selector-a-768",
    "selector-b-768",
    "ext-heldout-768",
    "routing-heldout-768",
    "qwen-masked-768",
    "qwen-masked-1024",
    "flux-warm-1536",
    "diag-qwen-1024",
    "diag-flux-1024",
    "diag-longcat-1024",
)

SELECTOR_POLICIES_A = ("forward", "reverse", "blend_05")
SELECTOR_POLICIES_B = ("point", "neighborhood", "random_110")
SELECTOR_H8_RATIO = 0.2
DIAG_RATIO = 0.2
WARM_1536_RATIO = 0.2
PROBE_BACKENDS = ("TORCH_SDPA", "CUDNN_ATTN", "FLASH_ATTN")


def _ensure_source_on_path() -> None:
    src = str(ROOT / "source")
    if src not in sys.path:
        sys.path.insert(0, src)


def selector_options_h8(policy: str, ratio: float = SELECTOR_H8_RATIO, *, random_seed: int = SEED) -> dict:
    """Return closed-loop online SparseEdit options for H8 selector ablations."""
    from h2_runtime.controls import protocol

    mapping = {
        "forward": ("forward", 0.0),
        "reverse": ("reverse", 0.0),
        "point": ("constant", 0.0),
        "neighborhood": ("constant", 1.0),
        "blend_05": ("constant", 0.5),
    }
    if policy in mapping:
        mode, weight = mapping[policy]
    elif policy.startswith("random_"):
        mode, weight = "random", 0.0
    else:
        raise ValueError(f"unsupported H8 selector policy: {policy}")

    options = protocol.options("full", "")
    options.update(
        sparseedit_ratio=float(ratio),
        sparseedit_collect_trace=True,
        sparseedit_replay_trace="",
        sparseedit_cfg_execution="serial",
        sparseedit_template_capacity=3,
        sparseedit_avd_enabled=False,
        sparseedit_online_reuse="off",
        sparseedit_paper_mode=mode,
        sparseedit_paper_constant_weight=weight,
        sparseedit_paper_random_seed=int(random_seed),
    )
    return options


def _run_selector_shard(shard: str, policies: tuple[str, ...], out: Path, model: Path, *, side: int, formal: bool):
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

    rows: list[dict] = []
    cc_observations: list[dict] = []
    ratio = SELECTOR_H8_RATIO

    with native_worker(model, **_common_worker_kwargs()) as worker:
        warm_dir = out / "warmup" / f"r{round(ratio * 100):02d}"
        warm_dir.mkdir(parents=True, exist_ok=True)
        run_flux_case(
            worker, warm_dir, cal[0], side, ratio, policies[0], None,
            options_override=selector_options_h8(policies[0], ratio),
            check_batched_graph=False,
        )
        for split, cases in splits:
            for case in cases:
                tag = case["case_tag"]
                idx = cohort_index[tag]
                for policy in policies:
                    base_seed = int(policy.split("_")[1]) if policy.startswith("random_") else SEED
                    rand_seed = base_seed + 1000003 * idx
                    opts = selector_options_h8(policy, ratio, random_seed=rand_seed)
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
                    rows.append(
                        record(
                            target, case=case, side=side, split=split, ratio=ratio, rep=0,
                            arm=policy, wall=wall, timing=timing, out=out,
                        )
                    )

    conn_all = compute_connectivity_summary(cc_observations)
    heldout_obs = [row for row in cc_observations if row["split"] == "online_heldout"]
    conn_heldout = compute_connectivity_summary(heldout_obs) if heldout_obs else None
    write(out / "connectivity_per_step.json", cc_observations)
    write(out / "connectivity.json", conn_all)
    summary = {
        "shard": shard,
        "resolution": side,
        "policies": list(policies),
        "requests": len(rows),
        "observations": len(cc_observations),
        "connectivity": conn_all,
        "connectivity_heldout": conn_heldout,
    }
    return rows, summary


def run_ext_heldout_768(out: Path, model: Path, formal: bool):
    """Run RegionE (0.04) and TeaCache (0.20) on held-out 48 sources (or cal3 in cal3 mode)."""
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
    side = 768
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
        "shard": "ext-heldout-768",
        "resolution": side,
        "split": split,
        "requests": len(rows),
        "arms": sorted({r["arm"] for r in rows}),
    }
    return rows, summary


def run_routing_heldout_768(out: Path, model: Path, formal: bool):
    """Run K-only routing and fixed_middle on cal3 + online_heldout at 768px."""
    from collections import Counter
    from h2_runtime.flux_native import native_worker
    from h7_baselines import (
        AGGRESSIVE_K_768,
        _common_worker_kwargs,
        _load_flux_cohort,
        ratio_for_k,
        routing_options,
    )

    cal, _, test = _load_flux_cohort(out, model)
    common = _common_worker_kwargs()
    side = 768
    rows: list[dict] = []
    routed_cal3: dict[str, int] = {}
    routed_heldout: dict[str, int] = {}

    with native_worker(model, route=True, session="demand", **common) as worker:
        warm_dir = out / "warmup" / "konly_route"
        warm_dir.mkdir(parents=True, exist_ok=True)
        run_flux_case(
            worker, warm_dir, cal[0], side, 0.2, "konly_route", None,
            options_override=routing_options(AGGRESSIVE_K_768), check_batched_graph=False,
        )
        cal_route_split = "cal3"
        route_splits = [("cal3", cal), ("online_heldout", test)] if formal else [(cal_route_split, cal)]
        for split, cases in route_splits:
            for case in cases:
                target = cell(out, side, split, 0.2, 0, case["case_tag"], "konly_route")
                wall, timing, md = run_flux_case(
                    worker, target, case, side, 0.2, "konly_route", None,
                    options_override=routing_options(AGGRESSIVE_K_768), check_batched_graph=False,
                )
                route_md = md.get("track_a_warmup_route") or {}
                routed_k = int(route_md.get("K") or md["run_config"]["active_token_count"])
                timing["routed_k"] = routed_k
                timing["route_profile"] = route_md.get("profile")
                if split == "cal3":
                    routed_cal3[case["case_tag"]] = routed_k
                else:
                    routed_heldout[case["case_tag"]] = routed_k
                rows.append(
                    record(
                        target, case=case, side=side, split=split, ratio=0.2, rep=0,
                        arm="konly_route", wall=wall, timing=timing, out=out,
                    )
                )

    cal_ks = [routed_cal3[case["case_tag"]] for case in cal]
    k_mid = max(1, sum(cal_ks) // len(cal_ks))
    r_mid = ratio_for_k(k_mid)
    cal_aggr_frac = sum(1 for k in cal_ks if k == AGGRESSIVE_K_768) / len(cal_ks)

    with native_worker(model, **common) as worker:
        warm_dir = out / "warmup" / "fixed_middle"
        warm_dir.mkdir(parents=True, exist_ok=True)
        run_flux_case(
            worker, warm_dir, cal[0], side, r_mid, "fixed_middle", None,
            options_override=routing_options(k_mid), check_batched_graph=False,
        )
        mid_split, mid_cases = ("online_heldout", test) if formal else ("cal3", cal)
        for case in mid_cases:
            target = cell(out, side, mid_split, r_mid, 0, case["case_tag"], "fixed_middle")
            wall, timing, _ = run_flux_case(
                worker, target, case, side, r_mid, "fixed_middle", None,
                options_override=routing_options(k_mid), check_batched_graph=False,
            )
            timing["assigned_k"] = k_mid
            rows.append(
                record(
                    target, case=case, side=side, split=mid_split, ratio=r_mid, rep=0,
                    arm="fixed_middle", wall=wall, timing=timing, out=out,
                )
            )

    routing_summary = {
        "shard": "routing-heldout-768",
        "cal3_routed_ks": routed_cal3,
        "k_mid": k_mid,
        "r_mid": r_mid,
        "cal_aggressive_fraction": cal_aggr_frac,
        "heldout_routed_counts": dict(sorted(Counter(routed_heldout.values()).items())),
        "requests": len(rows),
    }
    write(out / "routing_summary.json", routing_summary)
    return rows, routing_summary


def run_qwen_masked(out: Path, model: Path, *, side: int, formal: bool):
    """Run E2 Hopper-native masked Qwen controls, online_kb_masked, and warm sessions."""
    _ensure_source_on_path()
    import torch
    from PIL import Image
    from track_h_qwen.native import patch
    from track_h_qwen.frozen.qwen_image.sparseedit_native_trace import load_qwen_trace
    from run_stage import qwen_dense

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
    sessions: list[dict] = []
    sets: list[tuple[str, float, list[dict], list[str]]] = [
        ("cal3", 0.1, cal, ["masked_joint_cfg_b2"]),
        ("cal3", 0.2, cal, ["dense", "masked_joint_cfg_b2"]),
        ("cal3", 0.35, cal, ["masked_joint_cfg_b2"]),
        ("online_cal3", 0.2, cal, ["online_serial", "online_kb_masked"]),
    ]
    if formal:
        sets.append(("online_heldout", 0.2, test, ["online_kb_masked"]))

    with torch.inference_mode(), patch(
        module, "calculate_dimensions", lambda original: lambda _area, ratio: original(side * side, ratio),
    ):
        for split, ratio, cases, arms in sets:
            for case in cases:
                tag = case["case_tag"]
                with Image.open(case["input_path"]) as raw:
                    image = raw.convert("RGB").resize((side, side))
                try:
                    options = dict(height=side, width=side, num_inference_steps=28, true_cfg_scale=4.0, guidance_scale=1.0)
                    trace = None
                    if not split.startswith("online"):
                        witness = out / "traces" / str(side) / f"k{round(ratio * 100):02d}" / tag
                        if not witness.exists():
                            witness.mkdir(parents=True)
                            qwen_sparse(
                                torch, pipeline,
                                {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)},
                                image, case["instruction"], witness, ratio, "ready", None,
                            )
                        trace = load_qwen_trace(witness / "trace.json")
                    for arm in arms:
                        target = cell(out, side, split, ratio, 0, tag, arm)
                        kwargs = {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)}
                        if arm == "dense":
                            wall, timing = qwen_dense(torch, pipeline, kwargs, image, case["instruction"], target, False)
                        else:
                            wall, timing, _ = qwen_sparse(
                                torch, pipeline, kwargs, image, case["instruction"], target, ratio, arm, trace,
                            )
                        rows.append(
                            record(target, case=case, side=side, split=split, ratio=ratio, rep=0, arm=arm, wall=wall, timing=timing, out=out)
                        )
                finally:
                    image.close()

        for case in cal:
            sessions.append(
                qwen_session_case(
                    torch, pipeline, out, side, case, compact_attention="masked", root_subdir="sessions",
                )
            )
    write(out / "sessions.json", sessions)
    summary = {
        "shard": f"qwen-masked-{side}",
        "resolution": side,
        "requests": len(rows),
        "sessions": len(sessions),
        "arms": sorted({r["arm"] for r in rows}),
    }
    return rows, summary


def run_flux_warm_1536(out: Path, model: Path, formal: bool):
    """Run E3 FLUX 1536px cold+hot session replay for sparseedit_pack and sparseedit_pad64."""
    from h2_runtime.flux_native import native_worker
    from h7_baselines import _common_worker_kwargs, _load_flux_cohort
    from score_h20_v5 import session_summary

    cal, _, _ = _load_flux_cohort(out, model)
    case = cal[0]
    side = 1536
    ratio = WARM_1536_RATIO
    common = _common_worker_kwargs()
    rows: list[dict] = []
    sessions: list[dict] = []

    with native_worker(model, **common) as worker:
        witness = out / "witness" / str(side) / "k20" / case["case_tag"]
        witness.mkdir(parents=True, exist_ok=True)
        run_flux_case(worker, witness, case, side, ratio, "trace_witness", None, collect=True)
        trace = witness / "trace.json"

        t_dense = cell(out, side, "warm1536_ref", ratio, 0, case["case_tag"], "dense")
        w_d, st_d, _ = run_flux_case(worker, t_dense, case, side, ratio, "dense", None)
        dense_row = record(t_dense, case=case, side=side, split="warm1536_ref", ratio=ratio, rep=0, arm="dense", wall=w_d, timing=st_d, out=out)
        rows.append(dense_row)

        t_fast = cell(out, side, "warm1536_ref", ratio, 0, case["case_tag"], "standard_fastops")
        w_f, st_f, _ = run_flux_case(worker, t_fast, case, side, ratio, "standard_fastops", trace)
        fast_row = record(t_fast, case=case, side=side, split="warm1536_ref", ratio=ratio, rep=0, arm="standard_fastops", wall=w_f, timing=st_f, out=out)
        rows.append(fast_row)

    total_calls = 4 if formal else 3
    for arm in ("sparseedit_pack", "sparseedit_pad64"):
        with native_worker(model, **common) as worker:
            arm_calls: list[dict] = []
            for rep in range(total_calls):
                arm_label = f"{arm}_cold" if rep == 0 else f"{arm}_hot"
                target = cell(out, side, "warm1536_session", ratio, rep, case["case_tag"], arm_label)
                wall, timing, _ = run_flux_case(worker, target, case, side, ratio, arm, trace)
                rec = record(
                    target, case=case, side=side, split="warm1536_session", ratio=ratio,
                    rep=rep, arm=arm_label, wall=wall, timing=timing, out=out,
                )
                rows.append(rec)
                arm_calls.append(rec)
        cold, *hot = arm_calls
        if not cold["capture_trials"] or any(row["capture_trials"] for row in hot):
            raise ValueError(f"FLUX 1536px {arm} session did not observe cold capture followed by hot reuse")
        shas = {row["png_sha256"] for row in arm_calls}
        if len(shas) != 1:
            raise ValueError(f"FLUX 1536px {arm} hot graph reuse changed a same-seed output")
        sess = session_summary(fast_row, cold, hot)
        sess.update(
            model="flux",
            resolution=side,
            arm=arm,
            case_tag=case["case_tag"],
            dense_request_wall_ms=dense_row["request_wall_ms"],
            steady_speedup_vs_dense=dense_row["request_wall_ms"] / sess["steady_request_wall_ms"],
            bit_exact=True,
            requests=arm_calls,
        )
        sessions.append(sess)

    write(out / "sessions.json", sessions)
    summary = {"shard": "flux-warm-1536", "resolution": side, "requests": len(rows), "sessions": len(sessions)}
    return rows, summary


@contextmanager
def _scheduler_step_profiler(torch, pipeline, *, target_step: int, label: str, result_holder: dict):
    """Profile exactly step ``target_step`` by bracketing pipeline.scheduler.step calls."""
    from vllm_omni.diffusion.models.flux.step_profiler import summarize_torch_profiler

    step_counter = 0
    active_prof = None
    orig_step = pipeline.scheduler.step

    def wrapped_step(*args, **kwargs):
        nonlocal step_counter, active_prof
        cur_step = step_counter
        out = orig_step(*args, **kwargs)
        if cur_step == target_step - 1 and active_prof is None:
            torch.cuda.synchronize()
            active_prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
            )
            active_prof.__enter__()
        elif cur_step == target_step and active_prof is not None:
            torch.cuda.synchronize()
            prof = active_prof
            active_prof = None
            prof.__exit__(None, None, None)
            result_holder["profile"] = summarize_torch_profiler(prof, top_k=25, label=label, step=target_step)
        step_counter += 1
        return out

    pipeline.scheduler.step = wrapped_step
    try:
        yield
    finally:
        if active_prof is not None:
            try:
                active_prof.__exit__(*sys.exc_info())
            finally:
                active_prof = None
        pipeline.scheduler.step = orig_step


def _bench_cuda_fn(torch, fn, *, warmup: int = 5, iters: int = 20) -> dict[str, Any]:
    for _ in range(warmup):
        out = fn()
        del out
    torch.cuda.synchronize()
    times: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        times.append(float(start.elapsed_time(end)))
        del out
    return {"median_ms": median(times), "mean_ms": mean(times), "iters": iters}


def _run_hopper_sm90_microbench(torch) -> dict[str, Any]:
    """Run isolated SM90 attention/graph/QKV microbenchmarks on the active H20 card."""
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    fa_versions: dict[str, Any] = {}
    for pkg in ("flash_attn", "flash_attn_interface"):
        try:
            mod = importlib.import_module(pkg)
            fa_versions[pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            fa_versions[pkg] = None

    env_info = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if hasattr(torch.backends, "cudnn") else None,
        "device_name": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "flash_packages": fa_versions,
    }

    attn_results: list[dict[str, Any]] = []
    configs = [
        ("qwen_1024_unmasked", 2, 24, 819, 8320, 128, False),
        ("qwen_1024_masked", 2, 24, 819, 8320, 128, True),
        ("flux_1024_b1", 1, 24, 819, 8704, 128, False),
        ("flux_1024_b2", 2, 24, 819, 8704, 128, False),
        ("longcat_1024_b1", 1, 24, 819, 8192, 128, False),
    ]
    backends = ("DEFAULT", "CUDNN_ATTENTION", "FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH")
    for shape_name, b, h, sq, skv, d, with_mask in configs:
        q = torch.randn((b, h, sq, d), device="cuda", dtype=torch.bfloat16)
        k = torch.randn((b, h, skv, d), device="cuda", dtype=torch.bfloat16)
        v = torch.randn((b, h, skv, d), device="cuda", dtype=torch.bfloat16)
        mask = None
        if with_mask:
            mask = torch.ones((b, 1, 1, skv), device="cuda", dtype=torch.bool)
            mask[0, :, :, 64:128] = False
            mask[1, :, :, 32:128] = False
        for backend in backends:
            ctx = (
                (lambda: sdpa_kernel([getattr(SDPBackend, backend)]))
                if backend != "DEFAULT"
                else (lambda: _null_cm())
            )
            try:
                with ctx():
                    F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                torch.cuda.synchronize()
            except Exception as exc:
                attn_results.append(
                    {"shape": shape_name, "backend": backend, "mode": "eager", "status": "UNSUPPORTED", "error": str(exc)[:120]}
                )
                continue

            iters = 5 if backend == "MATH" else 20

            def call_sdpa():
                with ctx():
                    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

            eager_stat = _bench_cuda_fn(torch, call_sdpa, warmup=3, iters=iters)
            attn_results.append({"shape": shape_name, "backend": backend, "mode": "eager", "status": "PASS", **eager_stat})

            for gmode in ("graph_default", "graph_side"):
                g = stream = pool = out_buf = None
                try:
                    if gmode == "graph_default":
                        for _ in range(2):
                            call_sdpa()
                        torch.cuda.synchronize()
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            out_buf = call_sdpa()
                    else:
                        stream = torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            for _ in range(2):
                                call_sdpa()
                        torch.cuda.current_stream().wait_stream(stream)
                        pool = torch.cuda.graph_pool_handle()
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=stream, pool=pool):
                            out_buf = call_sdpa()
                        torch.cuda.current_stream().wait_stream(stream)
                    torch.cuda.synchronize()
                    stat = _bench_cuda_fn(torch, g.replay, warmup=3, iters=iters)
                    attn_results.append({"shape": shape_name, "backend": backend, "mode": gmode, "status": "PASS", **stat})
                except Exception as exc:
                    attn_results.append(
                        {"shape": shape_name, "backend": backend, "mode": gmode, "status": "ERROR", "error": str(exc)[:120]}
                    )
                finally:
                    del g, stream, pool, out_buf
                    gc.collect()
                    torch.cuda.empty_cache()
        del q, k, v, mask
        gc.collect()
        torch.cuda.empty_cache()

    # Packed varlen _flash_attention_forward reference matching Qwen 1024 B=2
    try:
        q_p = torch.randn((2 * 819, 24, 128), device="cuda", dtype=torch.bfloat16)
        k_p = torch.randn((16500, 24, 128), device="cuda", dtype=torch.bfloat16)
        v_p = torch.randn((16500, 24, 128), device="cuda", dtype=torch.bfloat16)
        cu_q = torch.tensor([0, 819, 1638], device="cuda", dtype=torch.int32)
        cu_k = torch.tensor([0, 8260, 16500], device="cuda", dtype=torch.int32)

        def call_varlen():
            return torch.ops.aten._flash_attention_forward(
                q_p, k_p, v_p, cu_q, cu_k, 819, 8260, 0.0, False, False,
            )[0]

        stat_e = _bench_cuda_fn(torch, call_varlen, warmup=3, iters=20)
        attn_results.append({"shape": "qwen_1024_varlen_fa2", "backend": "ATEN_FA2_VARLEN", "mode": "eager", "status": "PASS", **stat_e})
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                call_varlen()
        torch.cuda.current_stream().wait_stream(stream)
        pool = torch.cuda.graph_pool_handle()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream, pool=pool):
            out_p = call_varlen()
        torch.cuda.current_stream().wait_stream(stream)
        stat_g = _bench_cuda_fn(torch, g.replay, warmup=3, iters=20)
        attn_results.append({"shape": "qwen_1024_varlen_fa2", "backend": "ATEN_FA2_VARLEN", "mode": "graph_side", "status": "PASS", **stat_g})
        del q_p, k_p, v_p, cu_q, cu_k, g, stream, pool, out_p
        torch.cuda.empty_cache()
    except Exception as exc:
        attn_results.append({"shape": "qwen_1024_varlen_fa2", "backend": "ATEN_FA2_VARLEN", "mode": "eager", "status": "ERROR", "error": str(exc)[:120]})

    # QKV GEMM + RMSNorm microbench
    qkv_results: list[dict[str, Any]] = []
    d_model = 3072
    w_packed = torch.randn((3 * d_model, d_model), device="cuda", dtype=torch.bfloat16)
    b_packed = torch.randn((3 * d_model,), device="cuda", dtype=torch.bfloat16)
    wq, wk, wv = w_packed.split(d_model, dim=0)
    bq, bk, bv = b_packed.split(d_model, dim=0)
    wq, wk, wv = wq.contiguous(), wk.contiguous(), wv.contiguous()
    norm_w = torch.ones((128,), device="cuda", dtype=torch.bfloat16)

    def rms_norm_128(t):
        f = t.float()
        return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-6)).to(t.dtype) * norm_w

    for m_tok in (460, 819, 1638):
        x = torch.randn((1, m_tok, d_model), device="cuda", dtype=torch.bfloat16)

        def op_packed():
            qkv = F.linear(x, w_packed, b_packed)
            q, k, v = qkv.split(d_model, dim=-1)
            q = rms_norm_128(q.unflatten(-1, (24, 128)))
            k = rms_norm_128(k.unflatten(-1, (24, 128)))
            return q, k, v

        def op_split():
            q = rms_norm_128(F.linear(x, wq, bq).unflatten(-1, (24, 128)))
            k = rms_norm_128(F.linear(x, wk, bk).unflatten(-1, (24, 128)))
            v = F.linear(x, wv, bv).unflatten(-1, (24, 128))
            return q, k, v

        for variant_name, op_fn in (("packed_9216", op_packed), ("split_3x3072", op_split)):
            qkv_results.append({"m": m_tok, "variant": variant_name, "mode": "eager", **_bench_cuda_fn(torch, op_fn, warmup=5, iters=30)})
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    op_fn()
            torch.cuda.current_stream().wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                out_op = op_fn()
            torch.cuda.current_stream().wait_stream(stream)
            qkv_results.append({"m": m_tok, "variant": variant_name, "mode": "graph_side", **_bench_cuda_fn(torch, g.replay, warmup=5, iters=30)})
            del g, stream, out_op
        del x
        gc.collect()
        torch.cuda.empty_cache()
    del w_packed, b_packed, wq, wk, wv, bq, bk, bv, norm_w
    gc.collect()
    torch.cuda.empty_cache()

    return {"environment": env_info, "attention": attn_results, "qkv_gemm": qkv_results}


@contextmanager
def _null_cm():
    yield None


def run_diag_qwen_1024(out: Path, model: Path, formal: bool):
    """Run E1a Qwen 1024px step-10 CUDA kernel breakdown and Hopper SM90 microbenchmark."""
    del formal
    _ensure_source_on_path()
    import torch
    from PIL import Image
    from track_h_qwen.native import patch
    from track_h_qwen.frozen.qwen_image.sparseedit_native_trace import load_qwen_trace
    from run_stage import qwen_dense

    cal = frozen_cases(ASSETS / "qwen", "calibration")
    cohort(cal, frozen_cases(ASSETS / "qwen_independent6", "calibration"), frozen_cases(ASSETS / "qwen", "test"))
    case = cal[0]
    side = 1024
    ratio = DIAG_RATIO

    pipeline, identity = qwen_model(torch, model)
    write(out / "model.json", identity)
    module = importlib.import_module(type(pipeline).__module__)

    rows: list[dict] = []
    kernel_profiles: dict[str, Any] = {}

    with torch.inference_mode(), patch(
        module, "calculate_dimensions", lambda original: lambda _area, r: original(side * side, r),
    ), Image.open(case["input_path"]) as raw:
        image = raw.convert("RGB").resize((side, side))
        try:
            options = dict(height=side, width=side, num_inference_steps=28, true_cfg_scale=4.0, guidance_scale=1.0)
            witness = out / "witness" / str(side) / "k20" / case["case_tag"]
            witness.mkdir(parents=True, exist_ok=True)
            qwen_sparse(
                torch, pipeline,
                {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)},
                image, case["instruction"], witness, ratio, "ready", None,
            )
            trace = load_qwen_trace(witness / "trace.json")

            for arm in ("dense", "dense_graph", "cond_persist_b1", "varlen_joint_cfg_b2", "masked_joint_cfg_b2"):
                target = cell(out, side, "diag_qwen", ratio, 0, case["case_tag"], arm)
                kwargs = {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)}
                holder: dict[str, Any] = {}
                with _scheduler_step_profiler(torch, pipeline, target_step=10, label=f"qwen_{arm}", result_holder=holder):
                    if arm in ("dense", "dense_graph"):
                        wall, timing = qwen_dense(torch, pipeline, kwargs, image, case["instruction"], target, arm == "dense_graph")
                    else:
                        wall, timing, _ = qwen_sparse(torch, pipeline, kwargs, image, case["instruction"], target, ratio, arm, trace)
                rows.append(record(target, case=case, side=side, split="diag_qwen", ratio=ratio, rep=0, arm=arm, wall=wall, timing=timing, out=out))
                if "profile" not in holder:
                    raise RuntimeError(f"diag-qwen-1024 did not capture step-10 profile for {arm}")
                kernel_profiles[arm] = holder["profile"]
        finally:
            image.close()

    del pipeline
    gc.collect()
    torch.cuda.empty_cache()

    microbench = _run_hopper_sm90_microbench(torch)
    write(out / "kernel_profiles.json", {"resolution": side, "step": 10, "profiles": kernel_profiles})
    write(out / "hopper_microbench.json", microbench)
    summary = {
        "shard": "diag-qwen-1024",
        "resolution": side,
        "requests": len(rows),
        "kernel_profiles": kernel_profiles,
        "hopper_microbench": microbench,
    }
    return rows, summary


def run_diag_flux_1024(out: Path, model: Path, formal: bool):
    """Run E1b FLUX 1024px step-10 CUDA kernel profiling and attention backend probe."""
    del formal
    from h2_runtime.flux_native import native_worker
    from h6_ablations import cumulative_options
    from h7_baselines import _common_worker_kwargs, _load_flux_cohort

    cal, _, _ = _load_flux_cohort(out, model)
    case = cal[0]
    side = 1024
    ratio = DIAG_RATIO
    common = _common_worker_kwargs()

    witness = out / "witness" / str(side) / "k20" / case["case_tag"]
    witness.mkdir(parents=True, exist_ok=True)
    with native_worker(model, **common) as worker:
        run_flux_case(worker, witness, case, side, ratio, "trace_witness", None, collect=True)
    trace = witness / "trace.json"

    rows: list[dict] = []
    kernel_profiles: dict[str, Any] = {}
    prof_dir = out / "profiles"
    prof_dir.mkdir(parents=True, exist_ok=True)

    with native_worker(model, profile_step=10, profile_dir=prof_dir, **common) as worker:
        seen: set[Path] = set()
        t_d = cell(out, side, "diag_flux", ratio, 0, case["case_tag"], "dense")
        w_d, st_d, _ = run_flux_case(worker, t_d, case, side, ratio, "dense", None)
        rows.append(record(t_d, case=case, side=side, split="diag_flux", ratio=ratio, rep=0, arm="dense", wall=w_d, timing=st_d, out=out))
        new_files = sorted(set(prof_dir.glob("req_*_step10.json")) - seen)
        if not new_files:
            raise RuntimeError("diag-flux-1024 did not capture step-10 profile for dense")
        seen.update(new_files)
        kernel_profiles["dense"] = json.loads(new_files[-1].read_text(encoding="utf-8"))

        for mode in ("norm", "qkv", "fusion", "full"):
            target = cell(out, side, "diag_flux", ratio, 0, case["case_tag"], mode)
            opts = cumulative_options(mode, ratio, trace)
            wall, timing, _ = run_flux_case(worker, target, case, side, ratio, mode, trace, options_override=opts, check_batched_graph=False)
            rows.append(record(target, case=case, side=side, split="diag_flux", ratio=ratio, rep=0, arm=mode, wall=wall, timing=timing, out=out))
            new_files = sorted(set(prof_dir.glob("req_*_step10.json")) - seen)
            if not new_files:
                raise RuntimeError(f"diag-flux-1024 did not capture step-10 profile for {mode}")
            seen.update(new_files)
            kernel_profiles[mode] = json.loads(new_files[-1].read_text(encoding="utf-8"))

        for arm in ("sparseedit_pack", "sparseedit_pad64"):
            target = cell(out, side, "diag_flux", ratio, 0, case["case_tag"], arm)
            wall, timing, _ = run_flux_case(worker, target, case, side, ratio, arm, trace)
            rows.append(record(target, case=case, side=side, split="diag_flux", ratio=ratio, rep=0, arm=arm, wall=wall, timing=timing, out=out))
            new_files = sorted(set(prof_dir.glob("req_*_step10.json")) - seen)
            if not new_files:
                raise RuntimeError(f"diag-flux-1024 did not capture step-10 profile for {arm}")
            seen.update(new_files)
            kernel_profiles[arm] = json.loads(new_files[-1].read_text(encoding="utf-8"))

    prof_dg_dir = out / "profiles_dg"
    prof_dg_dir.mkdir(parents=True, exist_ok=True)
    with native_worker(model, dense_graph=True, profile_step=10, profile_dir=prof_dg_dir, **common) as worker:
        warm_dg = out / "warmup_dg"
        warm_dg.mkdir(parents=True, exist_ok=True)
        run_flux_case(worker, warm_dg, case, side, ratio, "dense_graph", None)
        seen_dg = set(prof_dg_dir.glob("req_*_step10.json"))
        t_dg = cell(out, side, "diag_flux", ratio, 0, case["case_tag"], "dense_graph")
        w_dg, st_dg, _ = run_flux_case(worker, t_dg, case, side, ratio, "dense_graph", None)
        rows.append(record(t_dg, case=case, side=side, split="diag_flux", ratio=ratio, rep=0, arm="dense_graph", wall=w_dg, timing=st_dg, out=out))
        new_dg = sorted(set(prof_dg_dir.glob("req_*_step10.json")) - seen_dg)
        if not new_dg:
            raise RuntimeError("diag-flux-1024 did not capture step-10 profile for dense_graph")
        kernel_profiles["dense_graph"] = json.loads(new_dg[-1].read_text(encoding="utf-8"))

    # Part 2: Attention backend probe (TORCH_SDPA, CUDNN_ATTN, FLASH_ATTN)
    backend_probe: list[dict[str, Any]] = []
    for backend in PROBE_BACKENDS:
        probe_dir = out / "backend_probe" / backend
        probe_dir.mkdir(parents=True, exist_ok=True)
        try:
            with native_worker(model, attention_backend=backend, **common) as worker:
                for arm in ("dense", "fusion", "full", "sparseedit_pad64"):
                    arm_dir = probe_dir / arm
                    arm_dir.mkdir(parents=True, exist_ok=True)
                    if arm in ("fusion", "full"):
                        wall, st, _ = run_flux_case(
                            worker, arm_dir, case, side, ratio, arm, trace,
                            options_override=cumulative_options(arm, ratio, trace),
                            check_batched_graph=False,
                        )
                    else:
                        wall, st, _ = run_flux_case(
                            worker, arm_dir, case, side, ratio, arm, None if arm == "dense" else trace,
                        )
                    backend_probe.append(
                        {
                            "backend": backend,
                            "arm": arm,
                            "status": "PASS",
                            "wall_ms": wall,
                            "dense_step_ms": st.get("dense_step_ms"),
                            "sparse_step_ms": st.get("sparse_step_ms"),
                            "png_sha256": sha(arm_dir / "output.png"),
                        }
                    )
        except Exception as exc:
            backend_probe.append(
                {
                    "backend": backend,
                    "arm": "ALL",
                    "status": "SKIPPED_OR_ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    write(out / "kernel_profiles.json", {"resolution": side, "step": 10, "profiles": kernel_profiles})
    write(out / "attention_backend_probe.json", {"resolution": side, "probe": backend_probe})
    summary = {
        "shard": "diag-flux-1024",
        "resolution": side,
        "requests": len(rows),
        "kernel_profiles": kernel_profiles,
        "attention_backend_probe": backend_probe,
    }
    return rows, summary


def run_diag_longcat_1024(out: Path, model: Path, formal: bool):
    """Run E1c LongCat 1024px step-10 profiling & default-stream vs side-stream graph capture."""
    del formal
    _ensure_source_on_path()
    import torch
    from PIL import Image
    from h3_runtime import longcat as base
    from vllm_omni.diffusion.models.longcat_image.sparseedit_buffers import LongCatStableBuffers
    from vllm_omni.diffusion.models.longcat_image.sparseedit_pipeline import LongCatSparseDenoiser
    from vllm_omni.diffusion.models.longcat_image.sparseedit_runtime import LongCatSparseEditConfig

    contract, cal = base.frozen_cases(ASSETS / "longcat", "cal3")
    case = cal[0]
    side = 1024
    ratio = DIAG_RATIO
    write(out / "model.json", base.verify_model(model, contract))
    write(out / "environment.json", base.verify_environment(contract))

    rows: list[dict] = []
    kernel_profiles: dict[str, Any] = {}
    orig_capture = LongCatStableBuffers.capture

    def sidestream_capture(self_buf, forward, *, warmup_trials=2, allow_fallback=False):
        if self_buf.latents.device.type != "cuda":
            raise RuntimeError("CUDA graph capture requires CUDA stable buffers")
        try:
            stream = torch.cuda.Stream(device=self_buf.latents.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(warmup_trials):
                    forward()
            torch.cuda.current_stream().wait_stream(stream)
            pool = torch.cuda.graph_pool_handle()
            self_buf.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self_buf.graph, stream=stream, pool=pool):
                self_buf.graph_output = forward()
            torch.cuda.current_stream().wait_stream(stream)
        except Exception:
            self_buf.graph = None
            self_buf.graph_output = None
            if not allow_fallback:
                raise

    with base.open_model(torch, model, contract) as (pipeline, placement):
        write(out / "placement.json", placement)
        fixed_trace = None
        ready_sha = None
        for arm in ("ready", "dense", "dense_graph", "sparse_graph", "sparse_graph_sidestream"):
            target = cell(out, side, "diag_longcat", ratio, 0, case["case_tag"], arm)
            check_no_foreign_cuda_process()
            torch.cuda.reset_peak_memory_stats()
            holder: dict[str, Any] = {}
            with _scheduler_step_profiler(torch, pipeline, target_step=10, label=f"longcat_{arm}", result_holder=holder):
                if arm in ("dense", "dense_graph"):
                    image, wall, _, timing = base.request(torch, pipeline, case, arm)
                    image.save(target / "output.png")
                    wall_ms = wall * 1000.0
                else:
                    use_graph = arm in ("sparse_graph", "sparse_graph_sidestream")
                    if arm == "sparse_graph_sidestream":
                        LongCatStableBuffers.capture = sidestream_capture
                    try:
                        denoiser = LongCatSparseDenoiser(
                            pipeline,
                            LongCatSparseEditConfig(ratio=ratio),
                            mode="ready",
                            graph=use_graph,
                            graph_fallback=False,
                            online=False,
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
                                fixed_trace=fixed_trace,
                            )
                            torch.cuda.synchronize()
                            wall_ms = (time.perf_counter() - started) * 1000.0
                    finally:
                        LongCatStableBuffers.capture = orig_capture
                    result.output.images[0].save(target / "output.png")
                    result.trace.save(target / "trace.json")
                    write(target / "execution.json", result.metadata)
                    actions = [step.action for step in result.trace.steps]
                    verify_sparse(actions, result.metadata, 2 if use_graph else 0)
                    if fixed_trace is None:
                        fixed_trace = result.trace
                        ready_sha = sha(target / "output.png")
                    timing = native_stats(
                        result.metadata, actions, event_values(result.metadata, actions),
                        reuse_values=reuse_values(result.metadata, actions),
                    )
                    if arm == "sparse_graph_sidestream" and ready_sha is not None:
                        timing["ready_exact_sha"] = sha(target / "output.png") == ready_sha
                    del denoiser, result
            gc.collect()
            torch.cuda.empty_cache()
            timing.update(
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            )
            check_no_foreign_cuda_process()
            rows.append(
                record(target, case=case, side=side, split="diag_longcat", ratio=ratio, rep=0, arm=arm, wall=wall_ms, timing=timing, out=out)
            )
            if "profile" not in holder:
                raise RuntimeError(f"diag-longcat-1024 did not capture step-10 profile for {arm}")
            kernel_profiles[arm] = holder["profile"]

    write(out / "kernel_profiles.json", {"resolution": side, "step": 10, "profiles": kernel_profiles})
    summary = {
        "shard": "diag-longcat-1024",
        "resolution": side,
        "requests": len(rows),
        "kernel_profiles": kernel_profiles,
    }
    return rows, summary


def execute_h8(shard: str, out: Path, model: Path, formal: bool) -> str:
    """Execute one named H8 shard and persist requests.json + summary.json."""
    if shard not in H8_SHARDS:
        raise ValueError(f"unsupported H8 shard: {shard}")
    out.mkdir(parents=True, exist_ok=True)
    check_no_foreign_cuda_process()
    if shard == "selector-a-768":
        rows, summary = _run_selector_shard(shard, SELECTOR_POLICIES_A, out, model, side=768, formal=formal)
    elif shard == "selector-b-768":
        rows, summary = _run_selector_shard(shard, SELECTOR_POLICIES_B, out, model, side=768, formal=formal)
    elif shard == "ext-heldout-768":
        rows, summary = run_ext_heldout_768(out, model, formal)
    elif shard == "routing-heldout-768":
        rows, summary = run_routing_heldout_768(out, model, formal)
    elif shard == "qwen-masked-768":
        rows, summary = run_qwen_masked(out, model, side=768, formal=formal)
    elif shard == "qwen-masked-1024":
        rows, summary = run_qwen_masked(out, model, side=1024, formal=formal)
    elif shard == "flux-warm-1536":
        rows, summary = run_flux_warm_1536(out, model, formal)
    elif shard == "diag-qwen-1024":
        rows, summary = run_diag_qwen_1024(out, model, formal)
    elif shard == "diag-flux-1024":
        rows, summary = run_diag_flux_1024(out, model, formal)
    elif shard == "diag-longcat-1024":
        rows, summary = run_diag_longcat_1024(out, model, formal)
    else:
        raise ValueError(f"unsupported H8 shard: {shard}")
    check_no_foreign_cuda_process()
    write(out / "requests.json", rows)
    write(out / "summary.json", summary)
    return "PASS"
