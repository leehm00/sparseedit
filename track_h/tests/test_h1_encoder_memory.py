# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h1
from track_h_qwen import native
from track_h_qwen.frozen.qwen_image.sparseedit_native_trace import QwenFixedMaskTrace, QwenTraceStep


class Allocator:
    """Model CUDA peak counters, retaining reserved space until empty_cache."""

    def __init__(self):
        self.allocated = 400
        self.reserved = 900
        self.clock = 0
        self.reset_peak_memory_stats()

    def synchronize(self):
        pass

    def Event(self, *, enable_timing):
        def record():
            self.clock += 1
            event.time = self.clock

        event = SimpleNamespace(record=record, elapsed_time=lambda end: end.time - event.time)
        return event

    def reset_peak_memory_stats(self):
        self.max_allocated = self.allocated
        self.max_reserved = self.reserved

    def empty_cache(self):
        self.reserved = self.allocated + 16

    def memory_allocated(self):
        return self.allocated

    def memory_reserved(self):
        return self.reserved

    def max_memory_allocated(self):
        return self.max_allocated

    def max_memory_reserved(self):
        return self.max_reserved

    def transient(self, allocated, reserved):
        self.reserved = max(self.reserved, reserved)
        self.max_allocated = max(self.max_allocated, allocated)
        self.max_reserved = max(self.max_reserved, self.reserved)


class DeviceTensor:
    def __init__(self, value, *, size=1):
        self.value = torch.full((1, size), value, dtype=torch.bfloat16)
        self.device = "cuda:0"
        self.dtype = self.value.dtype
        self.shape = self.value.shape

    def detach(self):
        return self.value.detach()

    def numel(self):
        return self.value.numel()

    def element_size(self):
        return self.value.element_size()


class Component:
    def __init__(self, cuda):
        self.cuda = cuda
        self.weight = DeviceTensor(0, size=60)
        self.moves = []

    def named_modules(self):
        return [("", self)]

    def named_parameters(self):
        return [("weight", self.weight)]

    def named_buffers(self):
        return []

    def to(self, device):
        self.moves.append(device)
        assert device != self.weight.device
        self.weight.device = device
        self.cuda.allocated += -120 if device == "cpu" else 120


class NativePipeline:
    def __init__(self, cuda):
        self.cuda = cuda
        self.text_encoder = Component(cuda)
        self.transformer = Component(cuda)
        self.transformer.forward = self.forward
        self.vae = Component(cuda)
        self.vae.decode = self.decode
        self.scheduler = SimpleNamespace(step=lambda step: (DeviceTensor(step),))
        self.events = []

    def encode_prompt(self, prompt):
        self.events.append(("encode", self.text_encoder.weight.device))
        self.cuda.transient(750, 920)
        return DeviceTensor(len(prompt)), None

    def _encode_vae_image(self, image, generator):
        self.events.append(("reference", self.vae.weight.device))
        return DeviceTensor(4)

    def forward(self, **kwargs):
        self.events.append(("denoise", self.text_encoder.weight.device))
        self.cuda.transient(self.cuda.allocated + 220, self.cuda.allocated + 320)

    def decode(self, latents):
        self.events.append(("decode", self.vae.weight.device))
        self.cuda.transient(self.cuda.allocated + 410, self.cuda.allocated + 510)
        return Image.new("RGB", (1024, 1024))

    def __call__(self, *, image, prompt, negative_prompt, num_inference_steps, generator, **kwargs):
        positive, _ = self.encode_prompt(prompt)
        negative, _ = self.encode_prompt(negative_prompt)
        assert generator.seed == 110
        self._encode_vae_image(DeviceTensor(0), generator)
        for step in range(num_inference_steps):
            for condition in (positive, negative):
                self.transformer.forward(hidden_states=DeviceTensor(0), encoder_hidden_states=condition)
            latents, = self.scheduler.step(step)
        return SimpleNamespace(images=[self.vae.decode(latents)])


class Generator:
    def __init__(self, *, device):
        assert device == "cuda:0"

    def manual_seed(self, seed):
        self.seed = seed
        return self


def test_native_request_samples_pre_denoise_and_denoise_memory_with_encoder_placement():
    cuda = Allocator()
    pipeline = NativePipeline(cuda)
    runtime = SimpleNamespace(cuda=cuda, Generator=Generator, no_grad=torch.no_grad,
                              bfloat16=torch.bfloat16, uint8=torch.uint8)
    case = {"input_sha256": "source", "prompt": "edit"}

    resident, decoupled = [
        native.native_request(
            runtime, pipeline, case, mode="dense", encoder_residency=arm,
            prepared_image=("source", Image.new("RGB", (8, 8))),
        )[1] for arm in ("resident", "decoupled")
    ]

    phase = lambda row, name: row["encoder_memory"]["phases"][name]
    assert phase(resident, "pre_denoise")["peak"] == {"allocated_bytes": 750, "reserved_bytes": 920}
    assert phase(decoupled, "pre_denoise")["peak"] == phase(resident, "pre_denoise")["peak"]
    assert phase(resident, "denoise")["peak"] == {"allocated_bytes": 620, "reserved_bytes": 720}
    assert phase(decoupled, "denoise")["peak"] == {"allocated_bytes": 500, "reserved_bytes": 600}
    assert phase(decoupled, "denoise")["entry"] == {"allocated_bytes": 280, "reserved_bytes": 296}
    assert phase(decoupled, "denoise")["peak_increase"] == {"allocated_bytes": 220, "reserved_bytes": 304}
    assert phase(resident, "post_denoise")["peak"]["allocated_bytes"] == 810
    assert phase(decoupled, "post_denoise")["peak"]["allocated_bytes"] == 690
    assert resident["peak_cuda_allocated_bytes"] == 810
    assert decoupled["peak_cuda_allocated_bytes"] == 750
    assert decoupled["peak_cuda_reserved_bytes"] == 920
    assert resident["conditioning"] == decoupled["conditioning"]
    assert set(decoupled["conditioning"]) == {"positive_prompt", "negative_prompt",
                                               "reference_latents", "final_euler_latents"}
    assert decoupled["conditioning"]["positive_prompt"][1] is None
    assert all(pipeline.events[index] == ("encode", "cuda:0") for index in (0, 1, 60, 61))
    assert pipeline.events[3:59] == [("denoise", "cuda:0")] * 56
    assert pipeline.events[63:119] == [("denoise", "cpu")] * 56
    assert pipeline.text_encoder.moves == ["cpu", "cuda:0"]
    assert pipeline.transformer.moves == pipeline.vae.moves == []


def test_encoder_is_restored_if_native_denoising_fails():
    cuda = Allocator()
    pipeline = NativePipeline(cuda)
    runtime = SimpleNamespace(cuda=cuda, Generator=Generator, no_grad=torch.no_grad, bfloat16=torch.bfloat16)

    def fail(**kwargs):
        assert pipeline.text_encoder.weight.device == "cpu"
        raise RuntimeError("denoising failure")

    pipeline.transformer.forward = fail
    with pytest.raises(RuntimeError, match="denoising failure"):
        native.native_request(
            runtime, pipeline, {"input_sha256": "source", "prompt": "edit"}, mode="dense",
            encoder_residency="decoupled", prepared_image=("source", Image.new("RGB", (8, 8))),
        )

    assert pipeline.text_encoder.weight.device == "cuda:0"
    assert pipeline.transformer.forward is fail


@pytest.mark.parametrize("mismatch", [False, True])
def test_memory_calibration_keeps_paired_sparse_runs_out_of_h1_rows(tmp_path, monkeypatch, mismatch):
    run = h1.Run(tmp_path / "unused.json", tmp_path)
    run.receipt.update(model={"runtime_file_sha256": "model"}, source_sha256={})
    cases = [{"case_id": str(i), "split": "calibration", "image": f"{i}.png", "prompt": "edit",
              "input_sha256": f"image{i}", "source_pixel_sha256": f"pixels{i}"} for i in range(3)]
    calls = []

    def native_request(_torch, _pipeline, case, *, mode, budget, trace, identity, encoder_residency=None, **kwargs):
        row = {"request_wall_seconds": 1.0}
        if trace is None:
            steps = [
                QwenTraceStep(i, "full", list(range(5))) if i < 8 or i == 23
                else QwenTraceStep(i, "sparse", [int(case["case_id"])])
                for i in range(28)
            ]
            trace = QwenFixedMaskTrace.create(generated_tokens=5, active_count=1, steps=steps, identity=identity)
        else:
            assert mode == "ready" and budget == 20 and trace.steps[8].indices == [int(case["case_id"])]
            calls.append((case["case_id"], encoder_residency))
            peak = {"allocated_bytes": 620, "reserved_bytes": 720} if encoder_residency == "resident" else {
                "allocated_bytes": 500, "reserved_bytes": 600,
            }
            row.update(encoder_memory={"phases": {"denoise": {"peak": peak}}}, conditioning={
                "positive_prompt": ["a", "b"], "negative_prompt": ["c", "d"],
                "reference_latents": ["e"], "final_euler_latents": ["f"],
            })
            if mismatch and case["case_id"] == "2" and encoder_residency == "decoupled":
                row["conditioning"]["final_euler_latents"] = ["changed final latent"]
            row["segments"] = [
                {"segment": name, "cuda_seconds": 0.0}
                for name in ("vl_encode", "vl_encode", "reference_vae_encode", "vae_decode")
            ] + [
                {"segment": "denoise_step", "step": step.step, "action": step.action, "cuda_seconds": 0.0}
                for step in trace.steps
            ]
            row.update(h1.timing_summary(row["segments"], dense=False, include_device_ledger=True))
        return Image.new("RGB", (1024, 1024)), row, trace, None

    monkeypatch.setattr(h1, "native_request", native_request)
    for case in cases:
        run.request(None, None, case, "direct_collect20", mode="direct", budget=20)
    producer_rows = list(run.receipt["requests"])

    if mismatch:
        with pytest.raises(ValueError, match="same-seed parity"):
            run.encoder_memory_calibration(None, None, cases)
    else:
        run.encoder_memory_calibration(None, None, cases)

    assert run.receipt["requests"] == producer_rows
    assert calls == [("0", "resident"), ("0", "decoupled"), ("1", "decoupled"),
                     ("1", "resident"), ("2", "resident"), ("2", "decoupled")]
    artifact = run.receipt["encoder_memory_calibration"]
    evidence = json.loads((tmp_path / artifact["path"]).read_text())
    assert evidence["status"] == ("FAIL" if mismatch else "PASS")
    assert len(evidence["pairs"]) == 3
    assert all(pair["denoise_peak_saved_bytes"] == {"allocated_bytes": 120, "reserved_bytes": 120}
               for pair in evidence["pairs"])
    assert [pair["parity"]["passed"] for pair in evidence["pairs"]] == [True, True, not mismatch]
    assert evidence["pairs"][2]["parity"]["exact_sha256"]["final_euler_latents"] == (not mismatch)
    assert len(list((tmp_path / "encoder_memory_requests").glob("*/manifest.json"))) == 6
