#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure resident single-model requests on the UUID assigned by Track H."""
import argparse
import atexit
from datetime import datetime, timezone
import faulthandler
import gc
import importlib
import json
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
import time
import traceback

from hopper_io import hashes, sha, write
from run_track_h import ROOT, STAGES
sys.path.insert(0, str(ROOT / "scripts"))

ASSETS = Path(os.environ.get("SPARSEEDIT_H20_ASSETS", ROOT / "assets"))
RATIOS = (0.1, 0.2, 0.35)
SEED = 110
FULL_STEPS = tuple(range(8)) + (23,)
FLUX_CAP = {"sparseedit_pack": None, "sparseedit_pad64": 64, "online_pack": None, "online_pad64": 64}


def read(path):
    return json.loads(path.read_text())


def cell(out, side, split, ratio, rep, tag, arm):
    path = out / str(side) / split / f"k{round(100 * ratio):02d}" / f"rep{rep}" / tag / arm
    path.mkdir(parents=True)
    return path


def record(path, *, case, side, split, ratio, rep, arm, wall, timing, out):
    row = dict(
        source_id=case["source_pixel_sha256"], case_tag=case["case_tag"], resolution=side,
        split=split, ratio=ratio, repetition=rep, arm=arm, request_wall_ms=wall,
        png=str((path / "output.png").relative_to(out)), png_sha256=sha(path / "output.png"),
        instruction=case["instruction"], gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"], **timing,
    )
    row["budget_pct"] = round(100 * ratio)
    write(path / "record.json", row)
    print(side, split, ratio, rep, case["case_tag"], arm, wall, flush=True)
    return row


def frozen_cases(bundle, group):
    rows = read(bundle / "bundle.json")["cases"][group]
    return [dict(row, input_path=bundle / "inputs" / row["input_filename"],
                 input_sha256=row["prepared_sha256"]) for row in rows]


def cohort(cal, independent, heldout):
    for group, size in ((cal, 3), (independent, 6), (heldout, 48)):
        if len(group) != size:
            raise ValueError(f"expected {size} frozen cases, observed {len(group)}")
        for case in group:
            if sha(case["input_path"]) != case["input_sha256"]:
                raise ValueError(f"frozen input differs for {case['case_tag']}")
    for key in ("source_pixel_sha256", "case_tag"):
        if len({row[key] for row in cal + independent + heldout}) != 57:
            raise ValueError(f"cal3, independent6 and holdout must be disjoint by {key}")


def check_no_foreign_cuda_process():
    devices = subprocess.check_output(
        ["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"], text=True, timeout=30,
    )
    foreign = {int(pid) for pid in devices.splitlines() if pid.strip()} - {os.getpid()}
    if foreign:
        raise RuntimeError(f"foreign CUDA processes share the selected H20: {sorted(foreign)}")


def step_stats(actions, values, *, capture_steps=(), reuse_values=()):
    if len(actions) != 28 or set(actions) - {"full", "sparse", "reuse"}:
        raise ValueError("invalid 28-step device trace")
    computed = tuple(action for action in actions if action != "reuse")
    if len(computed) != len(values):
        raise ValueError("CUDA event count differs from the executed forwards")
    full = [value for action, value in zip(computed, values) if action == "full"]
    all_sparse = [
        (step, value)
        for step, value in zip((i for i, action in enumerate(actions) if action != "reuse"), values)
        if actions[step] == "sparse"
    ]
    steady_sparse = [value for step, value in all_sparse if step not in capture_steps]
    if not full:
        raise ValueError("request omitted full denoising steps")
    return dict(full_steps=len(full), sparse_steps=len(all_sparse), reuse_steps=actions.count("reuse"),
                dense_step_ms=mean(full),
                sparse_step_ms=mean(steady_sparse) if steady_sparse else (
                    mean(value for _, value in all_sparse) if all_sparse else None
                ),
                reuse_step_ms=mean(reuse_values) if reuse_values else 0,
                computed_forward_ms=sum(values))


def native_stats(metadata, actions, values, **kwargs):
    data = step_stats(actions, values, **kwargs)
    if metadata.get("graph_fallbacks"):
        raise ValueError("native sparse graph reported a fallback")
    return data


def event_values(metadata, actions):
    values = {
        int(row["name"].split(":", 1)[0][4:]): row["milliseconds"]
        for row in metadata["device_events"] if row["name"].startswith("step")
    }
    return [values[i] for i, action in enumerate(actions) if action != "reuse"]


def reuse_values(metadata, actions):
    return [row["milliseconds"] for row in metadata["device_events"]
            if re.match(r"step\d+:", row["name"])
            and actions[int(row["name"].split(":", 1)[0][4:])] == "reuse"]


def model_features(stats, wall, *, trials, capture_ms):
    spare = max(0, wall - stats["computed_forward_ms"] - stats["reuse_step_ms"] * stats["reuse_steps"])
    stats.update(capture_trials=trials, capture_wall_ms=capture_ms,
                 request_overhead_ms=spare)
    return stats


def verify_sparse(actions, metadata, expected):
    if tuple(i for i, action in enumerate(actions) if action == "full") != FULL_STEPS:
        raise ValueError("SparseEdit fixed warmup/refresh schedule changed")
    if expected and sum(metadata["graph_replays"].values()) != actions.count("sparse") * expected:
        raise ValueError("unexpected sparse graph replay count")


def fixed_mask_identity(current, expected):
    return [(a.action, a.indices) for a in current.steps] == [(b.action, b.indices) for b in expected.steps]


def second_order(items, repetition):
    return items if repetition % 2 == 0 else items[::-1]


def verify_qwen_model_files(path):
    for line in (ROOT / "config/qwen_model.sha256").read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        rel = Path(name).as_posix()
        if rel == "configuration.json":
            continue
        if sha(path / rel) != checksum:
            raise ValueError(f"Qwen checkpoint file differs: {rel}")


def qwen_model(torch, path):
    from track_h_qwen.native import load_pipeline

    verify_qwen_model_files(path)
    return load_pipeline(torch, path)


def qwen_dense(torch, pipeline, options, image, prompt, path, graph):
    from track_h_qwen.native import patch

    calls = 0
    graphs, events = {}, []

    def decorate(original):
        def forward(**kwargs):
            nonlocal calls
            branch = calls % 2
            if branch == 0:
                start = torch.cuda.Event(enable_timing=True)
                start.record()
                events.append([start])
            if graph:
                if branch not in graphs:
                    static = dict(kwargs)
                    for key in ("hidden_states", "timestep"):
                        static[key] = kwargs[key].clone()
                    stream = torch.cuda.Stream()
                    current = torch.cuda.current_stream()
                    stream.wait_stream(current)
                    with torch.cuda.stream(stream):
                        original(**static)
                    current.wait_stream(stream)
                    replay = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(replay, stream=stream):
                        output = original(**static)
                    graphs[branch] = (static, replay, output)
                static, replay, output = graphs[branch]
                for key in ("hidden_states", "timestep"):
                    static[key].copy_(kwargs[key])
                replay.replay()
            else:
                output = original(**kwargs)
            if branch == 1:
                end = torch.cuda.Event(enable_timing=True)
                end.record()
                events[-1].append(end)
            calls += 1
            return output

        return forward

    def release_before_decode(original):
        def decode(*args, **kwargs):
            if graphs:
                graphs.clear()
                torch.cuda.empty_cache()
            return original(*args, **kwargs)
        return decode

    check_no_foreign_cuda_process()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with patch(pipeline.transformer, "forward", decorate), patch(pipeline.vae, "decode", release_before_decode):
        try:
            result = pipeline(image=image, prompt=prompt, negative_prompt=" ", **options)
        finally:
            graphs.clear()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - start) * 1000
    if calls != 56:
        raise ValueError(f"expected 56 dense forwards, observed {calls}")
    check_no_foreign_cuda_process()
    result.images[0].save(path / "output.png")
    del result
    gc.collect()
    torch.cuda.empty_cache()
    steps = [start.elapsed_time(end) for start, end in events]
    return wall, {**step_stats(["full"] * 28, steps),
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def qwen_sparse(
    torch, pipeline, options, image, prompt, path, ratio, arm, trace,
    *, forced=None, session=None, paired_graph_pool=False,
    online_budget_scale: float = 1.0, online_max_consecutive_reuse: int | None = None,
):
    from track_h_qwen.native import patch
    from track_h_qwen.frozen.qwen_image.sparseedit_native_pipeline import QwenSparseDenoiser
    from track_h_qwen.frozen.qwen_image.sparseedit_native_runtime import QwenSparseEditConfig

    online = arm.startswith("online_kb") or arm in (
        "online_serial",
        "forced_graph", "forced_graph_masked", "forced_eager", "forced_eager_masked", "forced_serial",
    )
    eager_joint_arm = arm in ("varlen_joint_cfg_b2_eager", "masked_joint_cfg_b2_eager")
    joint = arm.startswith("online_kb") or eager_joint_arm or arm in (
        "varlen_joint_cfg_b2", "masked_joint_cfg_b2",
        "forced_graph", "forced_graph_masked", "forced_eager", "forced_eager_masked",
    )
    graph = joint and not eager_joint_arm and arm not in ("forced_eager", "forced_eager_masked")
    compact_attention = "masked" if (
        arm.endswith("_masked") or arm.startswith("masked_joint_cfg_b2")
        or arm in ("online_kb_masked", "forced_graph_masked", "forced_eager_masked")
    ) else "varlen"
    config = QwenSparseEditConfig(ratio=ratio)
    mode = "direct" if arm == "direct" else "ready"
    use_h20_denoiser = online or eager_joint_arm or (
        arm in ("varlen_joint_cfg_b2", "masked_joint_cfg_b2") and session is not None
    )
    if use_h20_denoiser:
        from qwen_session import H20QwenDenoiser

        variant = "graph" if graph else "eager" if joint else "serial"
        online_kwargs = {}
        if online_budget_scale != 1.0:
            online_kwargs["online_budget_scale"] = online_budget_scale
        if online_max_consecutive_reuse is not None:
            online_kwargs["online_max_consecutive_reuse"] = online_max_consecutive_reuse
        if not online:
            online_kwargs["online"] = False
        denoiser = H20QwenDenoiser(
            pipeline, config, variant=variant, forced=forced, session=session,
            compact_attention=compact_attention, **online_kwargs,
        )
    else:
        denoiser = QwenSparseDenoiser(pipeline, config, mode=mode, freeze_text=joint or arm == "cond_persist_b1",
                                      graph=graph, joint_cfg=joint, compact_attention=compact_attention)
    if paired_graph_pool:
        if not graph or online or session is not None:
            raise ValueError("paired graph pool requires an independent fixed joint graph")
        denoiser._graph_pool = torch.cuda.graph_pool_handle()

    def release_before_decode(original):
        def decode(*args, **kwargs):
            if denoiser.step != 27 or denoiser.branch_order:
                raise ValueError("cache release preceded the final scheduler step")
            denoiser.release_context()
            if session is None:
                gc.collect()
            torch.cuda.empty_cache()
            return original(*args, **kwargs)
        return decode

    check_no_foreign_cuda_process()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with patch(pipeline.vae, "decode", release_before_decode):
        result = denoiser.run(image=image, prompt=prompt, negative_prompt=" ", fixed_trace=trace, **options)
    check_no_foreign_cuda_process()
    metadata = result.metadata
    if trace and not fixed_mask_identity(result.trace, trace):
        raise ValueError("Qwen fixed trace changed")
    if forced is not None:
        expected = [(step.action, step.indices) for step, _ in forced]
        if expected != [(step.action, step.indices) for step in result.trace.steps]:
            raise ValueError("Qwen forced replay changed indices or actions")
        if len(denoiser.finite) != 28 or not torch.stack(denoiser.finite).all().item():
            raise ValueError("Qwen forced replay produced nonfinite latents")
    actions = metadata["step_actions"]
    verify_sparse(actions, metadata, 0)
    if metadata["joint_cfg"] is not joint or metadata["graph_requested"] is not graph:
        raise ValueError(f"Qwen CFG or graph execution differs for {arm}")
    sparse_steps = actions.count("sparse")
    replays = metadata["graph_replays"]
    if graph:
        expected = {"joint": sparse_steps}
        require_pool = compact_attention == "varlen" or online or paired_graph_pool
        if metadata["compact_attention"] != compact_attention or (
            require_pool and not metadata["shared_graph_pool"]
        ):
            raise ValueError(
                f"Qwen {arm} attention or shared pool differs: "
                f"compact_attention={metadata['compact_attention']!r} "
                f"shared_graph_pool={metadata.get('shared_graph_pool')!r}"
            )
    else:
        expected = dict.fromkeys(replays, 0)
    if replays != expected:
        raise ValueError(f"Qwen graph replay counts differ for {arm}: {replays} != {expected}")
    result.output.images[0].save(path / "output.png")
    result.trace.save(path / "trace.json")
    write(path / "execution.json", metadata)
    capture_steps = metadata.get("capture_step_indices", [])
    values = event_values(metadata, actions)
    timing = native_stats(metadata, actions, values, capture_steps=capture_steps,
                          reuse_values=reuse_values(metadata, actions))
    timing.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  effective_ratio=result.trace.active_count / result.trace.generated_tokens,
                  joint_cfg=metadata["joint_cfg"], graph_replays=replays, arithmetic=metadata["arithmetic"],
                  compact_attention=metadata.get("compact_attention"), shared_graph_pool=metadata.get("shared_graph_pool"),
                  generated_tokens=result.trace.generated_tokens,
                  reference_tokens=metadata.get("reference_tokens"), text_tokens=metadata.get("text_tokens"),
                  trace_path=path.joinpath("trace.json").name, forced_replay=forced is not None)
    indexed = dict(zip((i for i, action in enumerate(actions) if action != "reuse"), values))
    wall = metadata["native_request_wall_seconds"] * 1000
    measured_capture_ms = sum(max(0, indexed[step] - timing["sparse_step_ms"]) for step in capture_steps)
    trace_out = result.trace
    if session is None:
        del denoiser, result
        gc.collect()
        torch.cuda.empty_cache()
    return wall, model_features(timing, wall, trials=len(capture_steps),
                                capture_ms=measured_capture_ms), trace_out


def qwen(out, model, formal, resolutions):
    import torch
    from PIL import Image
    from track_h_qwen.native import patch
    from track_h_qwen.frozen.qwen_image.sparseedit_native_trace import load_qwen_trace

    cal, independent, test = (
        frozen_cases(ASSETS / "qwen", "calibration"),
        frozen_cases(ASSETS / "qwen_independent6", "calibration"),
        frozen_cases(ASSETS / "qwen", "test"),
    )
    cohort(cal, independent, test)
    pipeline, identity = qwen_model(torch, model)
    write(out / "model.json", identity)
    module = importlib.import_module(type(pipeline).__module__)
    rows = []
    sessions = []
    sets = [("cal3", ratio, cal, 1) for ratio in RATIOS]
    sets.append(("online_cal3", .2, cal, 1))
    if formal:
        sets.extend([("fixed_indep6", .2, independent, 1), ("online_heldout", .2, test, 1)])
    for side in resolutions:
      with torch.inference_mode(), patch(module, "calculate_dimensions",
                                          lambda original: lambda _area, ratio: original(side * side, ratio)):
        for split, ratio, cases, reps in sets:
            if split.startswith("online"):
                arms = [*STAGES["H1"]["online_arms"], "online_serial"]
            elif ratio == .1:
                arms = ["direct", "cond_persist_b1", "varlen_joint_cfg_b2"]
            elif ratio != .2:
                arms = ["direct", "varlen_joint_cfg_b2"]
            elif split == "cal3":
                arms = [*STAGES["H1"]["fixed_arms"], "masked_joint_cfg_b2"]
            else:
                arms = STAGES["H1"]["fixed_arms"]
            for rep in range(reps):
                for case in second_order(cases, rep):
                    tag = case["case_tag"]
                    with Image.open(case["input_path"]) as raw:
                        image = raw.convert("RGB").resize((side, side))
                    options = dict(height=side, width=side, num_inference_steps=28, true_cfg_scale=4.0,
                                   guidance_scale=1.0)
                    witness = out / "traces" / str(side) / f"k{round(ratio*100):02d}" / tag
                    trace = None
                    if not split.startswith("online") and not witness.exists():
                        witness.mkdir(parents=True)
                        qwen_sparse(
                            torch, pipeline, {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)},
                            image, case["instruction"], witness, ratio, "ready", None,
                        )
                    if not split.startswith("online"):
                        trace = load_qwen_trace(witness / "trace.json")
                    split_rows = []
                    for arm in second_order(arms, rep):
                        target = cell(out, side, split, ratio, rep, tag, arm)
                        kwargs = {**options, "generator": torch.Generator(device="cuda").manual_seed(SEED)}
                        if arm in ("dense", "dense_graph"):
                            wall, timing = qwen_dense(torch, pipeline, kwargs, image, case["instruction"],
                                                      target, arm == "dense_graph")
                        else:
                            wall, timing, _ = qwen_sparse(
                                torch, pipeline, kwargs, image, case["instruction"], target, ratio, arm, trace,
                            )
                        split_rows.append(record(target, case=case, side=side, split=split, ratio=ratio, rep=rep,
                                                 arm=arm, wall=wall, timing=timing, out=out))
                    rows.extend(split_rows)
                    image.close()
            checkpoint(out, f"{side}_{split}_k{round(ratio*100):02d}_coverage.json",
                       {"cases": len(cases), "repetitions": reps})
        for case in cal:
            sessions.append(qwen_session_case(torch, pipeline, out, side, case))
    write(out / "sessions.json", sessions)
    return rows


def _verify_qwen_session_outputs(root, observed):
    hot_shas = {observed[name]["png_sha256"] for name in ("hot1", "hot2", "hot3")}
    if len(hot_shas) != 1:
        details = {name: observed[name]["png_sha256"] for name in ("hot1", "hot2", "hot3")}
        raise ValueError(f"Qwen hot graph reuse changed a same-seed output across hot runs: {details}")
    if observed["cold"]["png_sha256"] == observed["hot1"]["png_sha256"]:
        return {
            "hot_bit_exact": True,
            "cold_hot_exact_sha": True,
            "cold_hot_max_abs_diff": 0,
            "cold_hot_mean_abs_diff": 0.0,
            "cold_hot_nonzero_channels": 0,
        }
    import numpy as np
    from PIL import Image

    with Image.open(root / "cold" / "output.png") as cold_img, Image.open(root / "hot1" / "output.png") as hot_img:
        diff = np.abs(np.asarray(cold_img, dtype=np.int16) - np.asarray(hot_img, dtype=np.int16))
    max_diff = int(diff.max())
    mean_diff = float(diff.mean())
    nonzero = int((diff > 0).sum())
    if max_diff > 1 or mean_diff > 0.05:
        raise ValueError(
            f"Qwen graph reuse changed a same-seed output: cold={observed['cold']['png_sha256'][:12]} "
            f"hot1={observed['hot1']['png_sha256'][:12]} max_abs_diff={max_diff} "
            f"mean_abs_diff={mean_diff:.6f} nonzero={nonzero}/{diff.size}"
        )
    print(
        f"[H1] Note: Qwen cold vs hot1 differed by 1-LSB rounding "
        f"(max_abs_diff={max_diff}, mean_abs_diff={mean_diff:.6f}, nonzero={nonzero}/{diff.size}); "
        "hot1==hot2==hot3 are bit-exact",
        file=sys.stderr,
        flush=True,
    )
    return {
        "hot_bit_exact": True,
        "cold_hot_exact_sha": False,
        "cold_hot_max_abs_diff": max_diff,
        "cold_hot_mean_abs_diff": mean_diff,
        "cold_hot_nonzero_channels": nonzero,
    }


def qwen_session_case(
    torch, pipeline, out, side, case, *, compact_attention="varlen", root_subdir="sessions", serial_dir=None,
):
    from PIL import Image
    from score_h20_v5 import session_summary
    from track_h_qwen.frozen.qwen_image.sparseedit_native_trace import load_qwen_trace

    if compact_attention not in ("varlen", "masked"):
        raise ValueError(f"unsupported Qwen session compact_attention: {compact_attention!r}")
    root = out / root_subdir / str(side) / case["case_tag"]
    observed = {}
    eager_arm = "forced_eager_masked" if compact_attention == "masked" else "forced_eager"
    graph_arm = "forced_graph_masked" if compact_attention == "masked" else "forced_graph"
    with Image.open(case["input_path"]) as raw, raw.convert("RGB").resize((side, side)) as image:
        session = {}
        try:
            def run(name, arm, *, forced=None, use_session=False):
                target = root / name
                target.mkdir(parents=True)
                kwargs = dict(height=side, width=side, num_inference_steps=28, true_cfg_scale=4.0, guidance_scale=1.0,
                              generator=torch.Generator(device="cuda").manual_seed(SEED))
                wall, timing, trace = qwen_sparse(torch, pipeline, kwargs, image, case["instruction"], target,
                                                  .2, arm, None, forced=forced, session=session if use_session else None)
                observed[name] = {"request_wall_ms": wall, "png_sha256": sha(target / "output.png"), **timing}
                return trace, read(target / "execution.json")

            serial_path = (
                Path(serial_dir)
                if serial_dir is not None
                else out / str(side) / "online_cal3/k20/rep0" / case["case_tag"] / "online_serial"
            )
            serial_trace = load_qwen_trace(serial_path / "trace.json")
            decisions = read(serial_path / "execution.json")["budget"]["steps"]
            forced = list(zip(serial_trace.steps, decisions, strict=True))
            serial, _ = run("forced_serial", "forced_serial", forced=forced)
            eager, _ = run("forced_eager", eager_arm, forced=forced)
            cold, _ = run("cold", graph_arm, forced=forced, use_session=True)
            hot = [run(f"hot{index}", graph_arm, forced=forced, use_session=True)[0]
                   for index in range(1, 4)]
            if not all(fixed_mask_identity(applied, serial) for applied in (eager, cold, *hot)):
                raise ValueError("Qwen forced cold/warm traces differ from their serial reference")
            output_check = _verify_qwen_session_outputs(root, observed)
        finally:
            for plan in session.get("templates", {}).values():
                plan.graphs.clear()
                plan.outputs.clear()
            if isinstance(session.get("templates"), dict):
                session["templates"].clear()
            if session.get("arena") is not None:
                session["arena"].reset_request()
            session.clear()
            gc.collect()
            torch.cuda.empty_cache()
    summary = session_summary(observed["forced_eager"], observed["cold"], [observed[f"hot{i}"] for i in range(1, 4)])
    return {"model": "qwen", "resolution": side, "source_id": case["source_pixel_sha256"],
            "case_tag": case["case_tag"],
            "arm": "online_kb_masked" if compact_attention == "masked" else "online_kb",
            "compact_attention": compact_attention,
            "protocol": "forced matched online trajectory",
            "correctness": {"trace_equal": True, "finite": True, **output_check, "paths": {
                name: str((root / name / "output.png").relative_to(out)) for name in ("forced_serial", "cold")
            }}, "requests": observed, **summary}


def checkpoint(out, name, value):
    write(out / name, value)


def flux_options(ratio, arm, trace, *, collect=False):
    from h2_runtime.controls import protocol

    if arm in ("dense", "dense_graph"):
        return "dense", {"sparseedit_return_metadata": True}
    native = {"direct": "direct_eager", "standard_fastops": "standard_fastops_eager",
              "trace_witness": "direct_eager"}.get(arm, "full")
    options = protocol.options(native, trace or "")
    options.update(sparseedit_ratio=ratio, sparseedit_collect_trace=collect)
    if arm in FLUX_CAP:
        online = arm.startswith("online")
        options.update(
            sparseedit_cfg_execution="budget" if online else "batched",
            sparseedit_template_capacity=3 if online else 1,
            sparseedit_pack_projection=True,
        )
        cap = FLUX_CAP[arm]
        if cap is not None:
            options["sparseedit_active_text_tokens"] = cap
    if arm == "online_serial":
        options["sparseedit_template_capacity"] = 2
    return "sparseedit", options


def run_flux_case(
    worker, target, case, side, ratio, arm, trace, *,
    collect=False, options_override=None, method_override=None, check_batched_graph=None,
):
    from h2_runtime.flux_native import run_native, validate_trace

    if options_override is not None:
        method = method_override or "sparseedit"
        options = dict(options_override)
    else:
        method, options = flux_options(ratio, arm, trace, collect=collect)
    batched_check = (arm in FLUX_CAP) if check_batched_graph is None else bool(check_batched_graph)
    result = run_native(worker, case["input_path"], case["instruction"], side, method, options,
                        output=target / "output.png")
    metadata = result["runtime_metadata"]
    write(target / "execution.json", metadata)
    wall = result["request_wall_seconds"] * 1000
    encoder_residency_ok = True
    if "encoder_residency" in metadata:
        ledger = metadata["encoder_residency"]
        if ledger["mode"] != "resident" or not ledger["encoder_cuda_resident_during_denoise"]:
            raise ValueError("FLUX encoders left CUDA residency")
        encoder_residency_ok = True
    measured_memory = metadata.get("complete_request_peak_memory", {})
    memory = dict(
        peak_allocated_bytes=measured_memory.get("max_memory_allocated"),
        peak_reserved_bytes=measured_memory.get("max_memory_reserved"),
    )
    if collect:
        payload = validate_trace(metadata["fixed_mask_trace"], side, ratio)
        write(target / "trace.json", payload)
    if arm == "dense_graph":
        dg = metadata.get("dense_graph") or {}
        if dg.get("active") is not True or dg.get("request_replays") != {"positive": 28, "negative": 28}:
            raise ValueError(f"FLUX dense_graph did not replay 28 positive and 28 negative steps: {dg}")
        return wall, {
            "full_steps": 28,
            "sparse_steps": 0,
            "reuse_steps": 0,
            "dense_graph_captured": bool(dg.get("request_captured")),
            "wall_ms": wall,
            "encoder_residency_ok": encoder_residency_ok,
            **memory,
        }, metadata
    if arm == "dense" or method == "dense":
        if metadata["summary"]["dense_steps"] != 28:
            raise ValueError("FLUX Dense omitted full steps")
        dense_timing = metadata.get("timing") or {}
        denoise_s = dense_timing.get("denoise_device_seconds")
        if denoise_s is None:
            denoise_s = dense_timing.get("denoise_wall_seconds")
        return wall, {
            "full_steps": 28,
            "sparse_steps": 0,
            "reuse_steps": 0,
            "wall_ms": wall,
            "denoise_ms": (1000.0 * float(denoise_s)) if denoise_s is not None else None,
            "encoder_residency_ok": encoder_residency_ok,
            **memory,
        }, metadata
    steps = metadata["step_records"]
    actions = ["reuse" if not row["transformer_computed"] else "sparse" if row["is_sparse_step"]
               else "full" for row in steps]
    if arm.startswith("online") or "online" in arm:
        write(target / "trace.json", {"steps": [
            {"action": action, "indices": row.get("indices") or []}
            for action, row in zip(actions, steps, strict=True)
        ]})
    timing = metadata["timing"]
    capture_steps = set(timing.get("capture_step_indices", ()))
    if not capture_steps:
        capture_steps = {i for i, row in enumerate(steps) if row.get("graph_captured")}
    values = [1000 * val for val in timing["step_forward_device_seconds"]]
    cfg = metadata["run_config"]
    graph = cfg.get("graph")
    summary_meta = metadata.get("summary") or {}
    if not capture_steps and isinstance(graph, dict) and any(
        branch.get("warmup_trials") for branch in (graph.get("branches") or {}).values()
    ) and "sparse" in actions:
        capture_steps = {actions.index("sparse")}
        total_trials = sum(
            int(branch.get("warmup_trials") or 0)
            for branch in (graph.get("branches") or {}).values()
        )
        if (
            graph.get("variant_graphs")
            and summary_meta.get("kernel_opt_mode") == "two_stage_pooled_bg"
            and int(summary_meta.get("pooled_bg_stage2_full_kv_steps") or 0) > 0
            and total_trials >= 4
            and "sparse" in actions[24:]
        ):
            capture_steps.add(24 + actions[24:].index("sparse"))
    stats = native_stats(metadata, actions, values, capture_steps=capture_steps)
    stats.update(memory)
    if trace:
        expected = read(trace)
        if [(row["phase"], row.get("indices")) for row in steps] != [
            (row["phase"], row.get("indices")) for row in expected["steps"]
        ]:
            raise ValueError("FLUX fixed trace changed")
    if batched_check:
        if not isinstance(graph, dict):
            raise ValueError("FLUX Joint-CFG graph metadata is missing")
        if graph.get("cfg_execution") != "batched" or graph.get("total_replays") != stats["sparse_steps"]:
            raise ValueError(
                f"FLUX Joint-CFG graph scope differs: cfg={graph.get('cfg_execution')!r}, "
                f"total_replays={graph.get('total_replays')}, sparse_steps={stats['sparse_steps']}"
            )
        if not cfg["single_stream_pack_projection"]:
            raise ValueError("FLUX graph did not use pack_projection")
        if cfg["cfg_execution_plan"]["kv_allocation"] != "shared_B2_base_with_disjoint_serial_views":
            raise ValueError("FLUX did not bind both CFG branches to the shared cache")
        pool_meta = ((graph.get("template_reuse") or {}).get("pool") or {})
        if not pool_meta.get("shared_graph_pool"):
            raise ValueError("FLUX did not bind the shared graph pool")
    if batched_check or (isinstance(graph, dict) and graph.get("branches")):
        branches = tuple(graph["branches"].values())
        reuse = [1000 * val for val in timing.get("reuse_device_seconds", ())]
        capture_ms = 1000 * sum(b.get("preparation_seconds", 0) for b in branches)
        trials = sum(b.get("warmup_trials", 0) for b in branches)
        by_step = dict(zip((i for i, action in enumerate(actions) if action != "reuse"), values))
        capture_in_forward = (
            sum(max(0, by_step[step] - stats["sparse_step_ms"]) for step in capture_steps if step in by_step)
            if stats["sparse_step_ms"] is not None
            else 0
        )
        overhead = max(0, wall - stats["computed_forward_ms"] - sum(reuse)
                       - max(0, capture_ms - capture_in_forward))
        stats.update(
            capture_trials=trials,
            capture_wall_ms=capture_ms,
            reuse_step_ms=mean(reuse) if reuse else 0,
            request_overhead_ms=overhead,
        )
    if batched_check:
        stats.update(
            effective_ratio=cfg["active_token_count"] / cfg["generated_token_count"],
            generated_tokens=cfg["generated_token_count"],
            reference_tokens=cfg.get("reference_token_count"),
            text_tokens=cfg["active_text_prefix"]["full_text_tokens"],
            active_text_tokens=cfg["active_text_prefix"]["sparse_text_tokens"],
        )
    by_step_ms = dict(zip((i for i, action in enumerate(actions) if action != "reuse"), values))
    stage1_steps = [
        by_step_ms[s]
        for s in range(min(23, len(actions)))
        if actions[s] == "sparse" and s not in capture_steps and s in by_step_ms
    ]
    stage2_steps = [
        by_step_ms[s]
        for s in range(24, len(actions))
        if actions[s] == "sparse" and s not in capture_steps and s in by_step_ms
    ]
    denoise_s = timing.get("denoise_device_seconds")
    if denoise_s is None:
        denoise_s = timing.get("denoise_wall_seconds")
    stats.update(
        wall_ms=wall,
        denoise_ms=(1000.0 * float(denoise_s)) if denoise_s is not None else None,
        stage1_steady_step_ms=mean(stage1_steps) if stage1_steps else None,
        stage2_steady_step_ms=mean(stage2_steps) if stage2_steps else None,
        kernel_opt_mode=summary_meta.get("kernel_opt_mode", "off"),
        tile_align_k=bool(summary_meta.get("tile_align_k", False)),
        active_2x2_tile_frac=summary_meta.get("active_2x2_tile_frac"),
        pooled_bg_gate_passed=summary_meta.get("pooled_bg_gate_passed"),
        pooled_bg_active_steps=int(summary_meta.get("pooled_bg_active_steps") or 0),
        pooled_bg_fallback_steps=int(summary_meta.get("pooled_bg_fallback_steps") or 0),
        pooled_bg_stage2_full_kv_steps=int(summary_meta.get("pooled_bg_stage2_full_kv_steps") or 0),
        pooled_bg_n_kv_eff=summary_meta.get("pooled_bg_n_kv_eff"),
        actual_backends=list(summary_meta.get("actual_backends") or ()),
        encoder_residency_ok=encoder_residency_ok,
    )
    return wall, stats, metadata


def flux_idle(out, model, uuid, cases, side):
    from h2_runtime.flux_native import native_worker, run_native
    from h2_runtime.controls import protocol

    def prewarm(engine, ticket, response_returned_ns):
        responses = engine.collective_rpc(
            method="track_a_post_response_prewarm", timeout=60, args=(ticket, response_returned_ns), stage_ids=[0],
        )
        result = responses[0][0]
        if result["ticket"] != ticket or result["response_returned_ns"] != response_returned_ns:
            raise ValueError("prewarm ticket failed to bind to its response")
        return {**result, "rpc_reply_received_ns": time.perf_counter_ns()}

    with native_worker(model, gpu_uuid=uuid, route=True, session="idle_prewarm",
                       source_root=ROOT / "source", encoder_residency="resident") as worker:
        destination = out / "idle_prewarm" / str(side)
        destination.mkdir(parents=True)
        options = protocol.options("full", "")
        options["sparseedit_collect_trace"] = False
        results = []
        prewarm_block_s = 0.0
        for index, case in enumerate(cases):
            image = destination / f"{index}.png"
            result = run_native(worker, case["input_path"], case["instruction"], side, "sparseedit", options,
                                output=image)
            returned = time.perf_counter_ns()
            row = dict(case_tag=case["case_tag"], request_wall_ms=result["request_wall_seconds"] * 1000,
                       response_returned_ns=returned, prewarm_block_s=prewarm_block_s, png_sha256=sha(image))
            metadata = result["runtime_metadata"]
            session = metadata["track_a_session"]
            ticket = session.get("post_response_prewarm_ticket")
            prewarm_block_s = 0.0
            if ticket and index + 1 < len(cases):
                arrival = returned + 2_000_000_000
                idle = prewarm(worker.omni.engine, ticket, returned)
                reply = idle["rpc_reply_received_ns"]
                prewarm_block_s = max(0, reply - arrival) / 1e9
                row.update(next_arrival_ns=arrival, prewarm=idle, next_prewarm_block_s=prewarm_block_s)
                remaining = arrival - time.perf_counter_ns()
                if remaining > 0:
                    time.sleep(remaining / 1e9)
            results.append(row)
        observations = [r["next_prewarm_block_s"] for r in results if "prewarm" in r]
        summary = dict(status="PASS" if observations and max(observations) == 0 else "FAIL",
                       resolution=side, idle_window_s=2, rows=results)
        write(destination / "summary.json", summary)
        if summary["status"] != "PASS":
            print(
                f"[H2] idle_prewarm FAIL at {side}px: observations={observations} "
                f"(summary={destination / 'summary.json'})",
                file=sys.stderr,
                flush=True,
            )
        return summary


def flux(out, model, formal, resolutions):
    from h2_runtime.flux_native import load_bundle, native_worker, verify_model

    root = ASSETS / "flux"
    bundle = load_bundle(root)
    cal, independent, test = (
        frozen_cases(root, "calibration"), frozen_cases(ASSETS / "flux_independent6", "calibration"),
        frozen_cases(root, "test"),
    )
    cohort(cal, independent, test)
    write(out / "model.json", verify_model(model, bundle))
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    plan = STAGES["H2"]
    common = dict(gpu_uuid=uuid, profile=True, stage_memory=True, source_root=ROOT / "source",
                  encoder_residency="resident")
    rows = []
    sessions = []
    for side in resolutions:
        with native_worker(model, **common) as worker:
            budgets = RATIOS if side in plan["online_resolutions"] else (.2,)
            sets = [("cal3", ratio, cal, 1) for ratio in budgets]
            if formal:
                sets.append(("fixed_indep6", .2, independent, 1))
            for split, ratio, cases, reps in sets:
                if split == "cal3" and ratio != .2:
                    arms = ["direct", "sparseedit_pack", "sparseedit_pad64"]
                elif ratio == .2:
                    arms = plan["fixed_arms"]
                else:
                    arms = ["sparseedit_pack", "sparseedit_pad64"]
                for rep in range(reps):
                    for case in second_order(cases, rep):
                        tag = case["case_tag"]
                        trace = root / "traces" / f"{tag}.json"
                        if side != 768 or ratio != .2 or not trace.is_file():
                            witness = out / "witness" / str(side) / f"k{round(ratio*100):02d}" / tag
                            if not witness.exists():
                                witness.mkdir(parents=True)
                                run_flux_case(worker, witness, case, side, ratio, "trace_witness",
                                              None, collect=True)
                            trace = witness / "trace.json"
                        for arm in second_order(arms, rep):
                            target = cell(out, side, split, ratio, rep, tag, arm)
                            wall, timing, _ = run_flux_case(worker, target, case, side, ratio, arm, trace)
                            rows.append(record(target, case=case, side=side, split=split, ratio=ratio, rep=rep,
                                               arm=arm, wall=wall, timing=timing, out=out))
        with native_worker(model, dense_graph=True, **common) as worker:
            warmup_target = out / "warmup_dense_graph" / str(side)
            warmup_target.mkdir(parents=True, exist_ok=True)
            run_flux_case(worker, warmup_target, cal[0], side, .2, "dense_graph", None)
            for case in cal:
                target = cell(out, side, "cal3", .2, 0, case["case_tag"], "dense_graph")
                wall, timing, _ = run_flux_case(worker, target, case, side, .2, "dense_graph", None)
                rows.append(record(target, case=case, side=side, split="cal3", ratio=.2, rep=0,
                                   arm="dense_graph", wall=wall, timing=timing, out=out))
        if side in plan["online_resolutions"]:
            with native_worker(model, paper_budget=True, paper_joint=True, **common) as worker:
                online_sets = [("online_cal3", cal, 1)]
                if formal:
                    online_sets.append(("online_heldout", test, 1))
                for split, cases, reps in online_sets:
                    for rep in range(reps):
                        for case in second_order(cases, rep):
                            for arm in second_order(plan["online_arms"], rep):
                                target = cell(out, side, split, .2, rep, case["case_tag"], arm)
                                wall, timing, _ = run_flux_case(worker, target, case, side, .2, arm, None)
                                rows.append(record(target, case=case, side=side, split=split, ratio=.2,
                                                   rep=rep, arm=arm, wall=wall, timing=timing, out=out))
            for arm in ("online_pack", "online_pad64"):
                with native_worker(model, paper_budget=True, paper_joint=True, **common) as worker:
                    requests = []
                    for rep in range(4):
                        target = out / "sessions" / str(side) / arm / f"request{rep}"
                        target.mkdir(parents=True)
                        wall, timing, _ = run_flux_case(worker, target, cal[0], side, .2, arm, None)
                        requests.append({"request_wall_ms": wall, "png_sha256": sha(target / "output.png"), **timing})
                    cold, *hot = requests
                    if not cold["capture_trials"] or any(row["capture_trials"] for row in hot):
                        raise ValueError("FLUX session did not observe one cold capture followed by hot reuse")
                    if len({row["png_sha256"] for row in requests}) != 1:
                        raise ValueError("FLUX graph reuse changed a same-seed output")
                    sessions.append(dict(model="flux", resolution=side, arm=arm, case_tag=cal[0]["case_tag"],
                                         cold_request_wall_ms=cold["request_wall_ms"],
                                         steady_request_wall_ms=mean(row["request_wall_ms"] for row in hot),
                                         capture_ms=cold["capture_wall_ms"], requests=requests))
            with native_worker(model, paper_budget=True, **common) as worker:
                for split, cases, reps in online_sets:
                    for rep in range(reps):
                        for case in second_order(cases, rep):
                            target = cell(out, side, split, .2, rep, case["case_tag"], "online_serial")
                            wall, timing, _ = run_flux_case(worker, target, case, side, .2, "online_serial", None)
                            rows.append(record(target, case=case, side=side, split=split, ratio=.2, rep=rep,
                                               arm="online_serial", wall=wall, timing=timing, out=out))
    write(out / "sessions.json", sessions)
    write(out / "requests.json", rows)
    idle = [flux_idle(out, model, uuid, cal, side) for side in resolutions
            if side in plan["idle_prewarm_resolutions"]]
    if any(row["status"] != "PASS" for row in idle):
        return "FAIL"
    return "PASS"


def longcat(out, model, formal):
    import torch
    from PIL import Image
    from h3_runtime import longcat as base
    from vllm_omni.diffusion.models.longcat_image.sparseedit_pipeline import LongCatSparseDenoiser
    from vllm_omni.diffusion.models.longcat_image.sparseedit_runtime import LongCatSparseEditConfig

    root = ASSETS / "longcat"
    contract, cal = base.frozen_cases(root, "cal3")
    _, test = base.frozen_cases(root, "formal")
    if len(cal) != 3 or len(test) != 48 or len({row["source_pixel_sha256"] for row in cal + test}) != 51:
        raise ValueError("LongCat requires disjoint three-source calibration and 48-source holdout")
    write(out / "model.json", base.verify_model(model, contract))
    write(out / "environment.json", base.verify_environment(contract))
    rows = []
    sets = [
        ("cal3", .2, cal, 1, STAGES["H3"]["fixed_arms"]),
        ("cal3", .1, cal, 1, ["direct", "sparse_graph"]),
        ("cal3", .35, cal, 1, ["direct", "sparse_graph"]),
        ("online_cal3", .2, cal, 1, STAGES["H3"]["online_arms"]),
    ]
    if formal:
        sets.extend([
            ("fixed_speed6", .2, test[:6], 1, STAGES["H3"]["fixed_arms"]),
            ("online_heldout", .2, test, 1, STAGES["H3"]["online_arms"]),
        ])
    with base.open_model(torch, model, contract) as (pipeline, resident):
        write(out / "placement.json", resident)
        for split, ratio, cases, reps, arms in sets:
            online = split.startswith("online")
            for rep in range(reps):
                for case in second_order(cases, rep):
                    fixed = None
                    digests = set()
                    for arm in arms:
                        target = cell(out, 1024, split, ratio, rep, case["case_tag"], arm)
                        check_no_foreign_cuda_process()
                        torch.cuda.reset_peak_memory_stats()
                        if arm.startswith("dense"):
                            image, wall, _, timing = base.request(torch, pipeline, case, arm)
                            image.save(target / "output.png")
                        else:
                            denoiser = LongCatSparseDenoiser(
                                pipeline, LongCatSparseEditConfig(ratio=ratio),
                                mode="direct" if arm == "direct" else "ready",
                                graph=arm in ("sparse_graph", "online_kb"), graph_fallback=False, online=online,
                            )
                            with Image.open(case["input_path"]) as image, torch.inference_mode():
                                torch.cuda.synchronize()
                                started = time.perf_counter()
                                result = denoiser.run(
                                    image=image.convert("RGB"), prompt=case["instruction"], negative_prompt="",
                                    num_inference_steps=28, guidance_scale=3.5,
                                    generator=torch.Generator(device="cuda").manual_seed(SEED), fixed_trace=fixed,
                                )
                                torch.cuda.synchronize()
                                wall = time.perf_counter() - started
                            result.output.images[0].save(target / "output.png")
                            result.trace.save(target / "trace.json")
                            write(target / "execution.json", result.metadata)
                            actions = [step.action for step in result.trace.steps]
                            verify_sparse(actions, result.metadata, 2 if denoiser.graph else 0)
                            if fixed and not fixed_mask_identity(result.trace, fixed):
                                raise ValueError("LongCat fixed trace changed")
                            fixed = result.trace
                            capture_steps = set(result.metadata.get("capture_step_indices", ()))
                            values = event_values(result.metadata, actions)
                            timing = native_stats(
                                result.metadata, actions, values,
                                capture_steps=capture_steps,
                                reuse_values=reuse_values(result.metadata, actions),
                            )
                            if denoiser.graph and capture_steps and timing.get("sparse_step_ms") is not None:
                                indexed = dict(zip((i for i, a in enumerate(actions) if a != "reuse"), values))
                                cap_ms = sum(max(0, indexed[s] - timing["sparse_step_ms"]) for s in capture_steps if s in indexed)
                                timing.update(capture_trials=len(capture_steps) * 2, capture_wall_ms=cap_ms)
                            elif denoiser.graph:
                                timing.update(capture_trials=0, capture_wall_ms=0.0)
                            digests.add(sha(target / "output.png"))
                            timing.update(
                                effective_ratio=result.trace.active_count / result.trace.generated_tokens,
                                request_overhead_ms=max(0, wall * 1000 - timing["computed_forward_ms"]
                                                        - timing["reuse_steps"] * timing["reuse_step_ms"]),
                            )
                        timing.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
                        check_no_foreign_cuda_process()
                        rows.append(record(target, case=case, side=1024, split=split, ratio=ratio, rep=rep,
                                           arm=arm, wall=wall * 1000, timing=timing, out=out))
                    if not online and len(digests) != 1:
                        raise ValueError("paired LongCat sparse controls differ at the PNG level")
    return rows


def _execute_shard(stage, shard_key, out, model_path, formal):
    """Run one sharded Track H sub-experiment by stage name."""
    if stage == "H6":
        from h6_ablations import execute_h6

        return execute_h6(shard_key, out, model_path, formal)
    if stage == "H7":
        from h7_baselines import execute_h7

        return execute_h7(shard_key, out, model_path, formal)
    if stage == "H8":
        from h8_hopper_followups import execute_h8

        return execute_h8(shard_key, out, model_path, formal)
    if stage == "H9":
        from h9_paper_closure import execute_h9

        return execute_h9(shard_key, out, model_path, formal)
    if stage == "H11":
        from h11_qwen_attention import execute_h11

        return execute_h11(shard_key, out, model_path, formal)
    if stage == "H12":
        from h12_spatial_kernels import execute_h12

        return execute_h12(shard_key, out, model_path, formal)
    from h10_unified_h20 import execute_h10

    return execute_h10(shard_key, out, model_path, formal)


def execute(args, out):
    if "shards" in STAGES.get(args.stage, {}):
        entries = STAGES[args.stage]["shards"]
        if args.shard is not None:
            entry = next(e for e in entries if e["key"] == args.shard)
            model_path = (
                args.model
                or (
                    args.qwen_model if entry["model"] == "qwen"
                    else args.longcat_model if entry["model"] == "longcat"
                    else args.flux_model
                )
            )
            if model_path is None:
                raise ValueError(f"{args.stage} shard {args.shard} requires --model")
            return _execute_shard(args.stage, entry["key"], out, model_path, args.mode == "formal")

        from gpu_pool import _rewrite_session_entry

        rows, sessions, summaries = [], [], {}
        for entry in entries:
            if args.resolution is not None and entry["resolution"] != args.resolution:
                continue
            model_path = (
                args.qwen_model if entry["model"] == "qwen"
                else args.longcat_model if entry["model"] == "longcat"
                else (args.flux_model or args.model)
            )
            if model_path is None:
                raise ValueError(f"{args.stage} shard {entry['key']} requires model path")
            shard_out = out / "shards" / entry["key"]
            status = _execute_shard(args.stage, entry["key"], shard_out, model_path, args.mode == "formal")
            if status != "PASS":
                return status
            rel = Path("shards") / entry["key"]
            req_path = shard_out / "requests.json"
            if req_path.is_file():
                for row in read(req_path):
                    rows.append({**row, "png": (rel / row["png"]).as_posix()})
            sess_path = shard_out / "sessions.json"
            if sess_path.is_file():
                for entry_sess in read(sess_path):
                    sessions.append(_rewrite_session_entry(entry_sess, rel))
            sum_path = shard_out / "summary.json"
            if sum_path.is_file():
                summaries[entry["key"]] = read(sum_path)
        write(out / "requests.json", rows)
        if sessions:
            write(out / "sessions.json", sessions)
        if summaries:
            write(out / "summary.json", summaries)
        return "PASS"

    resolutions = ([args.resolution] if args.resolution is not None
                   else STAGES[args.stage]["resolutions"])
    if args.stage == "H1":
        write(out / "requests.json", qwen(out, args.model, args.mode == "formal", resolutions))
    elif args.stage == "H2":
        return flux(out, args.model, args.mode == "formal", resolutions)
    elif args.stage == "H3":
        write(out / "requests.json", longcat(out, args.model, args.mode == "formal"))
    else:
        sys.path.insert(0, str(ROOT / "scripts"))
        from score_h20_v5 import score_h4

        verdict = score_h4(args.output, ROOT / "config/roofline_summary_v2.json")
        write(out / "prediction.json", verdict)
        return verdict["status"]
    return "PASS"


def main():
    from h20 import patch_multiprocess_resource_tracker

    faulthandler.enable(all_threads=True)
    atexit.register(patch_multiprocess_resource_tracker)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "H5"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--qwen-model", type=Path)
    parser.add_argument("--flux-model", type=Path)
    parser.add_argument("--longcat-model", type=Path)
    parser.add_argument("--mode", required=True, choices=("cal3", "formal"))
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--shard")
    parser.add_argument("--stage-dir", type=Path)
    args = parser.parse_args()
    if args.stage == "H5":
        from ncu_step import run

        status = run(
            args.model, args.stage_dir or args.output / args.stage, os.environ.copy(),
            flux_model=args.flux_model,
        )
        return 0 if status in ("PASS", "SKIPPED") else 1
    scope = STAGES[args.stage].copy()
    if "shards" in scope and args.shard is not None:
        matched = [entry for entry in scope["shards"] if entry["key"] == args.shard]
        if not matched:
            parser.error(f"unsupported shard {args.shard} for {args.stage}")
        entry = matched[0]
        if args.resolution is not None and args.resolution != entry["resolution"]:
            parser.error("shard resolution does not match --resolution")
        scope["shard"] = entry["key"]
        scope["resolutions"] = [entry["resolution"]]
        scope["model"] = entry["model"]
    elif args.resolution is not None:
        if args.resolution not in scope["resolutions"] or args.stage == "H4":
            parser.error("unsupported stage resolution")
        scope["resolutions"] = [args.resolution]
        for key in ("online_resolutions", "idle_prewarm_resolutions"):
            if key in scope:
                scope[key] = [side for side in scope[key] if side == args.resolution]
    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES") or None
    if args.stage != "H4" and not gpu_uuid:
        raise RuntimeError(f"Stage {args.stage} requires a bound CUDA_VISIBLE_DEVICES GPU UUID")
    out = args.stage_dir or args.output / args.stage
    out.mkdir(parents=True)
    receipt = dict(phase=args.stage, status="FAILED", declared_scope=scope,
                   started_utc=datetime.now(timezone.utc).isoformat(),
                   gpu_uuid=gpu_uuid,
                   package_manifest_sha256=sha(ROOT / "package_manifest.json"))
    begin = time.perf_counter()
    try:
        receipt["status"] = execute(args, out)
    except Exception:
        receipt["traceback"] = traceback.format_exc()
        print(receipt["traceback"], file=sys.stderr)
    if args.stage != "H4" and not (out / "requests.json").is_file():
        write(out / "requests.json", [read(path) for path in sorted(out.glob("[0-9]*/**/record.json"))])
    (out / "review.md").write_text(
        f"# Stage {args.stage}\n\nStatus `{receipt['status']}`. "
        "The completion receipt binds the device and every output artifact.\n"
    )
    receipt.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                   synchronized_wall_seconds=time.perf_counter() - begin, output_sha256=hashes(out))
    write(out / "completion.json", receipt)
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
