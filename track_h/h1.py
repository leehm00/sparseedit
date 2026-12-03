#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the resident Qwen-Image-Edit measurement matrix for Track H1."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

from track_h_qwen.contracts import (
    GPU_UUID,
    PROTOCOL,
    ROOT,
    SessionCache,
    digest_json,
    frozen_json,
    inventory,
    latency_observation,
    model_identity,
    require,
    sha_file,
    timing_summary,
    validate_session_pair,
    verify_artifact,
    write_json,
)
from track_h_qwen.native import (
    admission_comparison, load_pipeline, native_request, prepared_input, resident_placement, select_gpu,
)
from track_h_qwen.schedule import (
    CALIBRATION_BUDGETS, MEASUREMENT_ARMS, calibration_jobs, heldout_jobs, host_pipeline,
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def source_identity():
    sources = [Path(__file__).resolve(), *(ROOT / "track_h_qwen").rglob("*.py")]
    return {path.relative_to(ROOT).as_posix(): sha_file(path) for path in sorted(sources)}


class Run:
    def __init__(self, config, output):
        self.output = output
        self.config = config
        self.encoder_memory_requests = []
        self.receipt = {
            "schema_version": 1,
            "phase": "H1",
            "status": "FAILED",
            "execution_status": "FAILED",
            "started_at": utc_now(),
            "protocol": PROTOCOL,
            "requests": [],
            "numerical_admission": [],
            "coverage_gaps": [
                {"arm": "Full-JointCFG", "reason": "within_request_B2_port_unavailable"},
                {"arm": "online_K+B", "reason": "qwen_variable_capacity_budget_controller_unavailable"},
            ],
        }

    def request(self, torch, pipeline, case, arm, *, mode, budget=None, trace=None, producer=None,
                graph=False, admission=False, cache=None, session_index=None, prompt=None, repetition=None,
                warmup_full_steps=None, prepared_image=None, deferred_index=None, encoder_residency=None):
        rows = self.receipt["requests"] if encoder_residency is None else self.encoder_memory_requests
        index = len(rows) if deferred_index is None else deferred_index
        folder = "requests" if encoder_residency is None else "encoder_memory_requests"
        relative = Path(folder) / f"{index:04d}_{case['case_id']}_{arm}"
        directory = self.output / relative
        directory.mkdir(parents=True, exist_ok=False)
        session = session_index is not None
        if cache is not None:
            cache.begin((case["source_pixel_sha256"], PROTOCOL["height"], PROTOCOL["width"], PROTOCOL["dtype"]))
        timing_role = "measurement"
        if arm == "warmup":
            timing_role = "warmup"
        elif admission:
            timing_role = "admission"
        elif trace is None and budget is not None:
            timing_role = "trajectory_producer"
        elif encoder_residency is not None:
            timing_role = "encoder_memory_calibration"
        details = {
            "case_id": case["case_id"],
            "split": case["split"],
            "input_filename": Path(case["image"]).name,
            "input_sha256": case["input_sha256"],
            "source_pixel_sha256": case["source_pixel_sha256"],
            "prompt_sha256": digest_json(case["prompt"] if prompt is None else prompt),
            "instruction": case["prompt"] if prompt is None else prompt,
            "model_sha256": self.receipt["model"]["runtime_file_sha256"],
            "protocol_sha256": digest_json(PROTOCOL),
            "budget_percent": budget,
            "arm": arm,
            "repetition": repetition,
            "model": "qwen",
            "resolution": PROTOCOL["height"],
            "warmup": arm == "warmup",
            "session_instruction_index": session_index,
            "timing_role": timing_role,
        }
        identity = {key: details[key] for key in ("case_id", "input_sha256", "source_pixel_sha256", "prompt_sha256",
                                                 "model_sha256", "protocol_sha256", "budget_percent")}
        if trace is not None:
            require(trace.identity == identity, "fixed trajectory identity differs")
            require(producer is not None, "fixed trajectory lacks source receipt")
            verify_artifact(self.output, producer["action_trace_path"], producer["action_trace_sha256"])
            details["fixed_trajectory_source"] = {
                "manifest_path": producer["manifest_path"], "manifest_sha256": producer["manifest_sha256"],
                "action_trace_path": producer["action_trace_path"], "action_trace_sha256": producer["action_trace_sha256"],
            }
        self.receipt["active_request"] = {"case_id": case["case_id"], "arm": arm, "repetition": repetition}
        image, measured, executed, states = native_request(
            torch, pipeline, case, mode=mode, budget=budget, graph=graph, trace=trace, cache=cache,
            session=session, prompt=prompt, admission=admission, identity=identity,
            source_hashes=self.receipt["source_sha256"], warmup_full_steps=warmup_full_steps,
            prepared_image=prepared_image, encoder_residency=encoder_residency,
        )
        def persist():
            if executed is None:
                write_json(directory / "actions.json", {
                    "identity": identity,
                    "steps": [{"step": step, "action": "full"} for step in range(PROTOCOL["steps"])],
                })
            else:
                executed.save(directory / "actions.json")
            with image:
                image.save(directory / "output.png", format="PNG")
            manifest = {
                "status": "PASS", **details, **measured,
                "output_path": (relative / "output.png").as_posix(),
                "output_sha256": sha_file(directory / "output.png"),
                "action_trace_path": (relative / "actions.json").as_posix(),
                "action_trace_sha256": sha_file(directory / "actions.json"),
            }
            write_json(directory / "manifest.json", manifest)
            return {
                **manifest, "manifest_path": (relative / "manifest.json").as_posix(),
                "manifest_sha256": sha_file(directory / "manifest.json"),
            }

        if deferred_index is not None:
            self.receipt.pop("active_request")
            return persist, executed, states
        row = persist()
        rows.append(row)
        self.receipt.pop("active_request")
        print(f"H1 {index:04d} {arm} {case['case_id']} {row['request_wall_seconds']:.3f}s", flush=True)
        return row, executed, states

    def run_jobs(self, torch, pipeline, jobs):
        from track_h_qwen.frozen.qwen_image.sparseedit_native_trace import load_qwen_trace

        producers = {}
        bound_key, bound_trace = None, None
        admission_rows = {}
        for job in jobs:
            key = (job.case["case_id"], job.budget)
            producer = producers.get(key)
            is_producer = job.arm.startswith("direct_collect")
            if job.budget is not None and not is_producer:
                require(producer is not None, "fixed sparse job is missing its producer")
                if bound_key != key:
                    source = verify_artifact(self.output, producer["action_trace_path"], producer["action_trace_sha256"])
                    bound_key, bound_trace = key, load_qwen_trace(source)
            row, executed, states = self.request(
                torch, pipeline, job.case, job.arm, mode=job.mode, budget=job.budget, graph=job.graph,
                trace=bound_trace if producer is not None else None, producer=producer,
                admission=job.admission, repetition=job.repetition, warmup_full_steps=job.warmup_full_steps,
            )
            if is_producer:
                require(producer is None, "fixed trajectory producer ran twice")
                producers[key] = row
                bound_key, bound_trace = key, executed
            if job.admission:
                admission_rows[job.arm] = row, states
                if job.graph:
                    self.admit(torch, job.case, job.budget, admission_rows)
                    admission_rows.clear()

    def admit(self, torch, case, budget, rows):
        direct_row, direct = rows[f"admit_direct{budget}"]
        eager_row, eager = rows[f"admit_ready{budget}"]
        graph_row, graph = rows[f"admit_graph{budget}"]
        comparisons = {}
        for name, reference, candidate, left, right in (
            ("direct_vs_ready", direct_row, eager_row, direct, eager),
            ("direct_vs_graph", direct_row, graph_row, direct, graph),
            ("ready_vs_graph", eager_row, graph_row, eager, graph),
        ):
            comparisons[name] = {
                **admission_comparison(torch, left, right),
                "reference_manifest_path": reference["manifest_path"],
                "reference_manifest_sha256": reference["manifest_sha256"],
                "candidate_manifest_path": candidate["manifest_path"],
                "candidate_manifest_sha256": candidate["manifest_sha256"],
            }
        status = "PASS" if all(item["passed"] for item in comparisons.values()) else "FAIL"
        path = f"admission-{budget}.json"
        write_json(self.output / path, {
            "case_id": case["case_id"], "budget_percent": budget, "comparisons": comparisons, "status": status,
        })
        self.receipt["numerical_admission"].append({
            "path": path, "sha256": sha_file(self.output / path), "status": status,
        })
        require(status == "PASS", f"Qwen fixed-capacity numerical admission failed for K={budget}%")

    def publish_calibration(self, cases):
        rows = self.receipt["requests"]
        observations = [value for row in rows if (value := latency_observation(row)) is not None]
        expected = {
            (case["source_pixel_sha256"], budget / 100, arm)
            for case in cases for budget in CALIBRATION_BUDGETS for arm, _, _ in MEASUREMENT_ARMS
        }
        observed = {(row["source_id"], row["ratio"], row["runtime"]) for row in observations}
        require(observed == expected and len(observations) == len(expected), "H1 H4 calibration cells differ")
        path = self.output / "latency_observations.jsonl"
        temporary = path.with_suffix(".jsonl.tmp")
        with temporary.open("x", encoding="utf-8") as stream:
            for row in observations:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        temporary.replace(path)
        self.receipt["latency_observations"] = {
            "path": path.name, "sha256": sha_file(path), "rows": len(observations), "scope": "calibration_only",
        }

    def encoder_memory_calibration(self, torch, pipeline, cases):
        from track_h_qwen.frozen.qwen_image.sparseedit_native_trace import load_qwen_trace

        budget = 20
        producers = {row["case_id"]: row for row in self.receipt["requests"]
                     if row["split"] == "calibration" and row["arm"] == f"direct_collect{budget}"}
        pairs = []
        expected = []
        fields = ("positive_prompt", "negative_prompt", "reference_latents", "final_euler_latents")
        for index, case in enumerate(cases):
            producer = producers[case["case_id"]]
            trace_path = verify_artifact(self.output, producer["action_trace_path"], producer["action_trace_sha256"])
            trace = load_qwen_trace(trace_path)
            order = ("resident", "decoupled") if index % 2 == 0 else ("decoupled", "resident")
            rows = {}
            for residency in order:
                arm = f"encoder_{residency}"
                expected.append((case["case_id"], arm, 0))
                rows[residency], _, _ = self.request(
                    torch, pipeline, case, arm, mode="ready", budget=budget, trace=trace, producer=producer,
                    repetition=0, encoder_residency=residency,
                )
            resident, decoupled = rows["resident"], rows["decoupled"]
            checks = {field: bool(resident["conditioning"].get(field))
                      and resident["conditioning"][field] == decoupled["conditioning"].get(field) for field in fields}
            checks["output_png"] = resident["output_sha256"] == decoupled["output_sha256"]
            checks["action_trace"] = resident["action_trace_sha256"] == decoupled["action_trace_sha256"]
            resident_peak = resident["encoder_memory"]["phases"]["denoise"]["peak"]
            decoupled_peak = decoupled["encoder_memory"]["phases"]["denoise"]["peak"]
            pairs.append({
                "case_id": case["case_id"], "source_pixel_sha256": case["source_pixel_sha256"],
                "arm_execution_order": order,
                "arms": {residency: {
                    "manifest_path": row["manifest_path"], "manifest_sha256": row["manifest_sha256"],
                    **row["encoder_memory"],
                } for residency, row in rows.items()},
                "denoise_peak_saved_bytes": {field: resident_peak[field] - decoupled_peak[field]
                                             for field in ("allocated_bytes", "reserved_bytes")},
                "parity": {"passed": all(checks.values()), "exact_sha256": checks},
            })

        self.validate_requests(self.encoder_memory_requests, expected)
        status = "PASS" if pairs and all(pair["parity"]["passed"] for pair in pairs) else "FAIL"
        path = self.output / "encoder_memory_calibration.json"
        write_json(path, {
            "schema_version": 1, "status": status, "scope": "calibration_only", "model": PROTOCOL["model"],
            "resolution": PROTOCOL["height"], "seed": PROTOCOL["seed"],
            "denoiser": "SparseEdit Ready Eager", "budget_percent": budget,
            "allocator": "PyTorch CUDA allocated and reserved bytes with synchronized phase peaks",
            "pre_denoise_scope": "native request entry to encoder transition, including both CFG encodes and VAE reference encode",
            "denoise_scope": "first DiT forward through final Euler commit, with the peak reset after the encoder transition",
            "encoder_transition_scope": "Qwen2.5-VL moves to CPU in the decoupled arm. Both arms trim unused CUDA cache.",
            "request_peak_scope": "native request including the encoder transition and ending before encoder restoration",
            "pairs": pairs,
        })
        self.receipt["encoder_memory_calibration"] = {
            "path": path.name, "sha256": sha_file(path), "status": status, "pairs": len(pairs),
        }
        verify_artifact(self.output, path.name, self.receipt["encoder_memory_calibration"]["sha256"])
        require(status == "PASS", "Qwen encoder memory calibration failed exact same-seed parity")

    def session(self, torch, pipeline, cases, prompts):
        cache = SessionCache()
        pipeline_cache = SessionCache()
        checks = []
        streams = []
        for index, case in enumerate(cases):
            start = perf_counter()
            refs = self.session_arm(torch, pipeline, case, prompts, None)
            uncached_stream = perf_counter() - start
            start = perf_counter()
            candidates = self.session_arm(torch, pipeline, case, prompts, cache)
            cached_stream = perf_counter() - start
            start = perf_counter()
            pipelined = self.session_arm(torch, pipeline, case, prompts, pipeline_cache, overlapped=True)
            pipelined_stream = perf_counter() - start
            streams.append(dict(
                source_pixel_sha256=case["source_pixel_sha256"], uncached_wall_s=uncached_stream,
                cached_wall_s=cached_stream, cached_host_pipeline_wall_s=pipelined_stream,
            ))
            for step, (ref, candidate, staged) in enumerate(zip(refs, candidates, pipelined, strict=True)):
                validate_session_pair(ref, candidate, expect_hit=step > 0)
                validate_session_pair(ref, staged, expect_hit=step > 0)
                checks.append({
                    "source_pixel_sha256": case["source_pixel_sha256"],
                    "instruction_index": step,
                    "vision_hit_count": sum(candidate["cache_events"]["vision"]),
                    "vae_hit_count": sum(candidate["cache_events"]["vae"]),
                    "uncached_wall_s": ref["request_wall_seconds"],
                    "cached_wall_s": candidate["request_wall_seconds"],
                    "vision_tower_seconds_saved": sum(
                        row["cuda_seconds"] for row in ref["segments"] if row["segment"] == "vision_tower"
                    ) - sum(
                        row["cuda_seconds"] for row in candidate["segments"] if row["segment"] == "vision_tower"
                    ),
                    "reference_vae_seconds_saved": (
                        ref["device_ledger_seconds"]["reference_vae_encode"]
                        - candidate["device_ledger_seconds"]["reference_vae_encode"]
                    ),
                    "uncached_manifest": ref["manifest_path"],
                    "uncached_manifest_sha256": ref["manifest_sha256"],
                    "cached_manifest": candidate["manifest_path"],
                    "cached_manifest_sha256": candidate["manifest_sha256"],
                    "host_pipeline_wall_s": staged["request_wall_seconds"],
                    "host_pipeline_manifest": staged["manifest_path"],
                    "host_pipeline_manifest_sha256": staged["manifest_sha256"],
                    "sequence": index,
                    "exact_conditioning_and_png": True,
                })
        path = "session_parity.json"
        write_json(self.output / path, checks)
        self.receipt["session_parity"] = {
            "path": path,
            "sha256": sha_file(self.output / path),
            "vision_features_reused": True,
            "reference_vae_latents_reused": True,
            "language_model_forward": "full_multimodal_forward_per_cfg_branch",
            "vision_cache_hits": sum(row["vision_hit_count"] for row in checks),
            "reference_vae_cache_hits": sum(row["vae_hit_count"] for row in checks),
            "total_uncached_wall_s": sum(row["uncached_wall_s"] for row in checks),
            "total_cached_wall_s": sum(row["cached_wall_s"] for row in checks),
            "stream_wall_s_by_source": streams,
            "host_pipeline_stream_speedup": sum(row["cached_wall_s"] for row in streams)
                / sum(row["cached_host_pipeline_wall_s"] for row in streams),
            "vision_tower_seconds_saved": sum(row["vision_tower_seconds_saved"] for row in checks),
            "reference_vae_seconds_saved": sum(row["reference_vae_seconds_saved"] for row in checks),
        }

    def session_arm(self, torch, pipeline, case, prompts, cache, *, overlapped=False):
        if overlapped:
            first_index = len(self.receipt["requests"])

            def denoise(item, prepared):
                step, prompt = item
                pending, _, _ = self.request(
                    torch, pipeline, case, f"l3_host_pipeline_{step}", mode="dense", cache=cache,
                    session_index=step, prompt=prompt, repetition=0, prepared_image=prepared,
                    deferred_index=first_index + step,
                )
                return pending

            rows = host_pipeline(list(enumerate(prompts)), lambda _: prepared_input(case), denoise,
                                 lambda pending: pending())
            self.receipt["requests"].extend(rows)
            return rows
        name = "l3_cached" if cache is not None else "l3_uncached"
        rows = []
        for step, prompt in enumerate(prompts):
            row, _, _ = self.request(torch, pipeline, case, f"{name}_{step}", mode="dense",
                                     cache=cache, session_index=step, prompt=prompt, repetition=0)
            rows.append(row)
        return rows

    def execute(self):
        raw_config = self.config.read_bytes()
        self.receipt["config_sha256"] = hashlib.sha256(raw_config).hexdigest()
        config = json.loads(raw_config)
        mode, gpu_uuid = config["run_mode"], config["gpu_uuid"]
        self.receipt.update(run_mode=mode, gpu_uuid=gpu_uuid)
        require(mode in ("cal3", "formal"), "H1 run_mode must be cal3 or formal")
        require(isinstance(gpu_uuid, str) and GPU_UUID.fullmatch(gpu_uuid), "gpu_uuid must be a full NVIDIA GPU UUID")
        require(os.environ.get("CUDA_VISIBLE_DEVICES", "").lower() == gpu_uuid.lower(),
                "suite must bind exactly one visible GPU UUID via CUDA_VISIBLE_DEVICES")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        import torch

        self.receipt["gpu"] = select_gpu(torch, gpu_uuid)
        assets = Path(config.get("assets", ROOT / "payload_data")) / "h1"
        cases = inventory(mode, assets)
        model = Path(config["models"]["qwen"])
        self.receipt["model"] = model_identity(model, assets)
        self.receipt["source_sha256"] = source_identity()
        pipeline, runtime = load_pipeline(torch, model)
        self.receipt["native_runtime"] = runtime
        from track_h_qwen.schedule import with_semi_warmup

        cadence = config.get("warmup_full_steps")
        calibration = with_semi_warmup(calibration_jobs(cases["calibration"]), cadence)
        formal = with_semi_warmup(heldout_jobs(cases["primary"]), cadence) if mode == "formal" else []
        self.receipt["coverage"] = {
            "frozen_calibration_sources": len(cases["calibration"]),
            "frozen_heldout_sources": len(cases["primary"]) if formal else 0,
            "heldout_repetitions": 2 if formal else 0,
            "calibration_budgets_percent": sorted(CALIBRATION_BUDGETS),
            "additional_capacity_probe_budget_percent": 40,
            "session_sources": len(cases["session"]),
            "session_instructions_per_source": 4 if formal else 0,
            "coverage_counts_are_targets": True,
        }
        self.receipt["ordering"] = {
            "calibration": "warmup, dense cal3, fixed-budget producer, admission, and measurement",
            "formal": "cal3, heldout producers, mirrored source and arm passes, then S2 session",
        }

        self.run_jobs(torch, pipeline, calibration)
        self.validate_requests(self.receipt["requests"], [job.identity for job in calibration])
        for receipt in self.receipt["numerical_admission"]:
            verify_artifact(self.output, receipt["path"], receipt["sha256"])
        self.publish_calibration(cases["calibration"])

        if formal:
            start = len(self.receipt["requests"])
            self.run_jobs(torch, pipeline, formal)
            self.validate_requests(self.receipt["requests"][start:], [job.identity for job in formal])
            prompts = frozen_json(assets, "session_prompts.json")
            require(len(prompts) == len(set(prompts)) == 4, "S2 requires four distinct frozen instructions")
            start = len(self.receipt["requests"])
            self.session(torch, pipeline, cases["session"], prompts)
            expected = [
                (case["case_id"], f"l3_{variant}_{step}", 0)
                for case in cases["session"] for variant in ("uncached", "cached", "host_pipeline") for step in range(4)
            ]
            self.validate_requests(self.receipt["requests"][start:], expected)
            parity = self.receipt["session_parity"]
            verify_artifact(self.output, parity["path"], parity["sha256"])

        self.encoder_memory_calibration(torch, pipeline, cases["calibration"])
        require(resident_placement(pipeline, torch.bfloat16) == runtime["parameter_placement"],
                "resident placement changed during measurements")
        self.receipt["coverage"].pop("coverage_counts_are_targets")
        self.receipt["execution_status"] = "PASS"
        self.receipt["status"] = "PARTIAL"

    def validate_requests(self, rows, identities):
        from PIL import Image

        actual = [(r["case_id"], r["arm"], r["repetition"]) for r in rows]
        require(actual == identities, "H1 request matrix differs from target schedule")
        for row in rows:
            path = verify_artifact(self.output, row["manifest_path"], row["manifest_sha256"])
            manifest = json.loads(path.read_text())
            require(manifest == {k: v for k, v in row.items() if k not in ("manifest_path", "manifest_sha256")},
                    "H1 request receipt manifest differs")
            output = verify_artifact(self.output, row["output_path"], row["output_sha256"])
            with Image.open(output) as image:
                require(image.format == "PNG" and image.size == (1024, 1024), "H1 output PNG has wrong format or size")
                image.verify()
            verify_artifact(self.output, row["action_trace_path"], row["action_trace_sha256"])
            totals = timing_summary(
                row["segments"], dense=row["budget_percent"] is None, include_device_ledger=True,
            )
            require(all(row[key] == value for key, value in totals.items()), "H1 aggregate step timings differ")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "completion.json").exists() or (args.output / "requests").exists():
        parser.error("H1 output already contains a run")
    lock = args.output / ".h1-run"
    lock.touch(exist_ok=False)
    run = Run(args.config, args.output)
    try:
        run.execute()
    except Exception as error:
        run.receipt["error"] = {"type": type(error).__name__, "message": str(error)}
        traceback.print_exc()
    finally:
        run.receipt["finished_at"] = utc_now()
        write_json(args.output / "completion.json", run.receipt)
        lock.unlink()
    return 0 if run.receipt["execution_status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
