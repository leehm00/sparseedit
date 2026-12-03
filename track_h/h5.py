#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Optional two-card serial Qwen pipeline and FLUX CFG comparison."""

import argparse
import gc
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
from io import BytesIO
import os
from pathlib import Path
from statistics import mean
from threading import Lock
import sys
import time
import traceback
from types import SimpleNamespace

from hopper_io import hashes, sha, write

ROOT = Path(__file__).resolve().parent


def selected_pair(indices, devices):
    if len(indices) < 2 or len(set(indices)) != len(indices):
        raise ValueError("H5 requires two distinct physical GPU indices")
    if any(index not in devices for index in indices[:2]):
        raise ValueError("both H5 devices must be visible full Hopper GPUs")
    return tuple(devices[index] for index in indices[:2])


def device_guard(torch, uuids):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != ",".join(uuids) or torch.cuda.device_count() != 2:
        raise ValueError("H5 requires exactly the two inherited CUDA UUIDs")
    devices = []
    for ordinal, expected in enumerate(uuids):
        props = torch.cuda.get_device_properties(ordinal)
        actual = str(props.uuid)
        if not actual.startswith("GPU-"):
            actual = "GPU-" + actual
        if actual.lower() != expected.lower() or props.major != 9:
            raise ValueError("H5 logical/physical GPU mapping differs")
        devices.append({"uuid": actual, "model": props.name, "memory_bytes": props.total_memory})
    return devices


def synchronize_pair(torch):
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)


def flux_cfg(config, output):
    from h2_runtime import flux_native as flux
    from h2_runtime.controls.run_flux_specialized_runtime import NativeWorker

    assets = Path(config["assets"]) / "flux"
    bundle = flux.load_bundle(assets)
    model = Path(config["models"]["flux"])
    model_hashes = flux.verify_model(model, bundle)
    cases = bundle["cases"]["calibration"]
    cadence = config.get("warmup_full_steps")
    side = 1536
    prior = list(sys.path)
    sys.path.insert(0, str(flux.RUNTIME_SOURCE))
    os.environ["PYTHONPATH"] = os.pathsep.join([str(flux.RUNTIME_SOURCE), os.environ.get("PYTHONPATH", "")])
    os.environ["SPARSEEDIT_TRACK_A_DEVICE_LEDGER"] = "1"
    os.environ["SPARSEEDIT_TRACK_A_FORMAL_MEMORY"] = "1"
    rows = []
    try:
        worker = NativeWorker(SimpleNamespace(model=model, cfg_parallel_size=2))
        try:
            arms = ("fresh_dense", "sparseedit_cfg_parallel")
            for rep, order in enumerate((arms, arms[::-1])):
                source_order = cases if rep == 0 else cases[::-1]
                for arm in order:
                    if arm == "fresh_dense":
                        method, options = flux.request_options(arm, side=side)
                    else:
                        method, options = flux.request_options("full", side=side)
                        options["sparseedit_distributed_cfg"] = True
                        options["sparseedit_collect_trace"] = False
                        if cadence is not None:
                            options["sparseedit_warmup_full_steps"] = cadence
                    for index, case in enumerate([source_order[0], *source_order]):
                        source = assets / "inputs" / case["input_filename"]
                        if sha(source) != case["prepared_sha256"]:
                            raise ValueError("H5 FLUX source SHA-256 differs")
                        dest = output / "flux_cfg" / arm / f"rep{rep}" / f"{index:02d}"
                        png = dest / "output.png" if index else None
                        with worker.pil_image.open(source) as opened, opened.convert("RGB").resize((side, side)) as img:
                            result = worker.run(img, case["instruction"], method=method, extra_args=options,
                                                seed=110, height=side, width=side, output_path=png)
                        md = result["runtime_metadata"]
                        if arm != "fresh_dense":
                            steps = md["step_records"]
                            if (len(steps) != 28 or any(step["cfg_branch_count"] != 2 for step in steps)
                                    or any(step.get("distributed_cfg_local_branch") != "positive" for step in steps)
                                    or md["run_config"]["graph"]["total_replays"] != 19):
                                raise ValueError("FLUX CFG distributed branch or graph replay witness failed")
                        else:
                            steps = []
                        if not index:
                            continue
                        record = {
                            "model": "flux", "resolution": side, "partition": "calibration", "status": "PASS",
                            "arm": arm, "source_id": case["source_pixel_sha256"], "case_tag": case["case_tag"],
                            "instruction": case["instruction"], "input_sha256": case["prepared_sha256"],
                            "repetition": rep, "seed": 110, "request_wall_s": result["request_wall_seconds"],
                            "output_sha256": sha(png), "graph": md.get("run_config", {}).get("graph"),
                            "timing": md.get("timing"), "gpu_uuids": config["gpu_uuids"],
                        }
                        write(dest / "manifest.json", record)
                        if steps:
                            write(dest / "step_records.json", steps)
                        rows.append(record)
        finally:
            worker.close()
    finally:
        sys.path[:] = prior
    means = {arm: mean(r["request_wall_s"] for r in rows if r["arm"] == arm) for arm in arms}
    return {"status": "PASS", "model_sha256": model_hashes, "mean_wall_s": means,
            "same_card_count_speedup": means[arms[0]] / means[arms[1]], "requests": rows}


def qwen_stage(config, output):
    import torch
    from PIL import Image
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit import calculate_dimensions
    from track_h_qwen.contracts import PROTOCOL, inventory, model_identity
    from track_h_qwen.native import load_pipeline, patch
    from track_h_qwen.frozen.qwen_image.sparseedit_native_buffers import QwenStableBuffers
    from track_h_qwen.frozen.qwen_image.sparseedit_native_pipeline import QwenSparseDenoiser
    from track_h_qwen.frozen.qwen_image.sparseedit_native_runtime import QwenSparseEditConfig
    from track_h_qwen.contracts import validate_graph

    assets = Path(config["assets"]) / "h1"
    model = Path(config["models"]["qwen"])
    cases = inventory(config["run_mode"], assets)["primary"][:12]
    if len({case["source_pixel_sha256"] for case in cases}) != len(cases):
        raise ValueError("H5 stage stream requires distinct frozen sources")
    model_hashes = model_identity(model, assets)
    pipe, runtime = load_pipeline(torch, model)
    pipe.transformer.to("cuda:1")

    class DenoiserDevice(type(pipe)):
        @property
        def _execution_device(self):
            return torch.device("cuda:1")

    pipe.__class__ = DenoiserDevice
    original_prompt = pipe.encode_prompt
    original_vae = pipe._encode_vae_image
    vae_lock = Lock()
    capture_lock = Lock()
    stage_device = torch.device("cuda:0")
    denoiser = torch.device("cuda:1")

    def prepare(case):
        arrived = time.perf_counter()
        raw = case["input_path"].read_bytes()
        if hashlib.sha256(raw).hexdigest() != case["input_sha256"]:
            raise ValueError("H5 Qwen source SHA-256 differs")
        with Image.open(BytesIO(raw)) as opened:
            image = opened.convert("RGB")
        with capture_lock, torch.inference_mode(), torch.cuda.device(stage_device):
            width, height, _ = calculate_dimensions(1024 * 1024, image.width / image.height)
            prompt_image = pipe.image_processor.resize(image, height, width)
            processed = pipe.image_processor.preprocess(prompt_image, height, width).unsqueeze(2)
            prompt_arguments = dict(image=prompt_image, device=stage_device, num_images_per_prompt=1,
                                    max_sequence_length=512)
            positive = original_prompt(prompt=case["prompt"], **prompt_arguments)
            negative = original_prompt(prompt=PROTOCOL["negative_prompt"], **prompt_arguments)
            with vae_lock:
                image_latent = original_vae(processed.to(device=stage_device, dtype=positive[0].dtype), None)
            torch.cuda.synchronize(stage_device)
        return image, positive, negative, image_latent, arrived, time.perf_counter()

    def consume(case, prepared, arm, ordinal, launch_next=None):
        image, pos, neg, image_latent, arrived, ready = prepared
        start = time.perf_counter()
        index = iter((pos, neg))

        def cached_prompt(**kwargs):
            return tuple(t.to(denoiser) if t is not None else None for t in next(index))

        def decode_wrapper(original):
            def decode(tensor, *args, **kwargs):
                with vae_lock:
                    return original(tensor.to(stage_device), *args, **kwargs)
            return decode

        def capture_wrapper(original):
            def capture(*args, **kwargs):
                with capture_lock:
                    return original(*args, **kwargs)
            return capture

        def forward_wrapper(original):
            def forward(**kwargs):
                if launch_next is not None:
                    launch_next()
                return original(**kwargs)
            return forward

        with ExitStack() as stack:
            stack.enter_context(torch.inference_mode())
            stack.enter_context(torch.cuda.device(denoiser))
            stack.enter_context(patch(pipe, "encode_prompt", lambda _: cached_prompt))
            stack.enter_context(patch(pipe, "_encode_vae_image", lambda _: lambda **kw: image_latent.to(denoiser)))
            stack.enter_context(patch(pipe.vae, "decode", decode_wrapper))
            stack.enter_context(patch(pipe.transformer, "forward", forward_wrapper))
            stack.enter_context(patch(QwenStableBuffers, "capture", capture_wrapper))
            denoising_config = QwenSparseEditConfig(
                ratio=.2, warmup_full_steps=config.get("warmup_full_steps"),
            )
            request = QwenSparseDenoiser(pipe, denoising_config, mode="ready", graph=True).run(
                image=image, prompt=case["prompt"], negative_prompt=PROTOCOL["negative_prompt"],
                height=1024, width=1024, guidance_scale=PROTOCOL["guidance_scale"],
                true_cfg_scale=PROTOCOL["true_cfg_scale"], num_inference_steps=28,
                generator=torch.Generator(device=denoiser).manual_seed(PROTOCOL["seed"]),
            )
            png = request.output.images[0]
            synchronize_pair(torch)
        done = time.perf_counter()
        dest = output / "qwen_stage" / arm / f"{ordinal:02d}"
        validate_graph(request.metadata, requested=True)
        dest.mkdir(parents=True)
        png.save(dest / "output.png")
        request.trace.save(dest / "actions.json")
        result = {
            "model": "qwen", "resolution": 1024, "status": "PASS", "arm": arm, "warmup": arm == "warmup",
            "case_tag": case["case_id"], "instruction": case["prompt"], "source_id": case["source_pixel_sha256"],
            "input_sha256": case["input_sha256"], "output_sha256": sha(dest / "output.png"), "repetition": 0,
            "request_wall_s": done - arrived, "preparation_wall_s": ready - arrived,
            "trace_sha256": sha(dest / "actions.json"), "runtime": request.metadata,
            "denoise_decode_wall_s": done - start, "gpu_uuids": config["gpu_uuids"],
            "prepare_started_monotonic_s": arrived, "prepare_finished_monotonic_s": ready,
            "denoise_started_monotonic_s": start, "denoise_finished_monotonic_s": done,
        }
        write(dest / "manifest.json", result)
        return result

    series = {}
    # Warm both GPU contexts and model kernels before measuring the serial stream.
    warmup = consume(cases[0], prepare(cases[0]), "warmup", 0)
    for arm in ("serial_split", "pipelined_split"):
        start = time.perf_counter()
        rows = []
        if arm == "serial_split":
            for index, case in enumerate(cases):
                rows.append(consume(case, prepare(case), arm, index))
        else:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(prepare, cases[0])
                for index, case in enumerate(cases):
                    current = future.result()
                    following = None

                    def submit_next():
                        nonlocal following
                        if following is None and index + 1 < len(cases):
                            following = pool.submit(prepare, cases[index + 1])

                    rows.append(consume(case, current, arm, index, launch_next=submit_next))
                    future = following
        series[arm] = {"stream_wall_s": time.perf_counter() - start, "requests": rows}
    a, b = (series[key] for key in ("serial_split", "pipelined_split"))
    pairs = list(zip(a["requests"], b["requests"], strict=True))
    matches = sum((left["trace_sha256"], left["output_sha256"]) == (right["trace_sha256"], right["output_sha256"])
                  for left, right in pairs)
    hidden = sum(
        max(0.0, min(cur["denoise_finished_monotonic_s"], nxt["prepare_finished_monotonic_s"])
            - max(cur["denoise_started_monotonic_s"], nxt["prepare_started_monotonic_s"]))
        for cur, nxt in zip(b["requests"], b["requests"][1:])
    )
    return dict(
        status="PASS" if matches == len(cases) else "FAIL", matching_pngs=matches, expected_pngs=len(cases),
        model_sha256=model_hashes, runtime=runtime, serial_stream_speedup=a["stream_wall_s"] / b["stream_wall_s"],
        hidden_preparation_wall_s=hidden, series=series, warmup_wall_s=warmup["request_wall_s"],
    )


def main(argv=None):
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir()
    config = json.loads(args.config.read_text())
    receipt = dict(phase="H5", status="FAIL", gpu_uuids=config["gpu_uuids"], source_sha256=sha(Path(__file__)))
    try:
        import torch

        from h5_qwen_cfg import qwen_cfg

        receipt["devices"] = device_guard(torch, config["gpu_uuids"])
        phases = (("qwen_stage", qwen_stage), ("qwen_cfg", qwen_cfg), ("flux_cfg", flux_cfg))
        for name, phase in phases:
            try:
                receipt[name] = phase(config, args.output)
            except Exception:
                receipt[name] = {"status": "FAIL", "traceback": traceback.format_exc()}
                print(receipt[name]["traceback"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        outcomes = [receipt[name]["status"] for name, _ in phases]
        if all(status == "PASS" for status in outcomes):
            receipt["status"] = "PASS"
        elif any(status == "PASS" for status in outcomes):
            receipt["status"] = "PARTIAL"
    except Exception:
        receipt["traceback"] = traceback.format_exc()
    finally:
        notes = ["# H5 双卡审查", "", f"状态 {receipt['status']}。", ""]
        for key in ("qwen_stage", "qwen_cfg", "flux_cfg"):
            if key in receipt:
                result = receipt[key]
                notes.append(f"- {key} {result['status']}")
        (args.output / "review.md").write_text("\n".join(notes) + "\n")
        write(args.output / "completion.json", {**receipt, "output_sha256": hashes(args.output)})
    return 0 if receipt["status"] in ("PASS", "PARTIAL") else 1


if __name__ == "__main__":
    raise SystemExit(main())
