# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
import sys
from threading import Event, get_ident
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h5_qwen_cfg import CFGPair, dense_request, request_schedule, sparse_request
from track_h_qwen.native import patch


def paired_calls():
    common = {
        "hidden_states": torch.arange(12).reshape(1, 4, 3),
        "timestep": torch.ones(1),
        "guidance": None,
        "img_shapes": [[(1, 1, 2), (1, 1, 2)]],
        "attention_kwargs": {},
        "return_dict": False,
    }
    positive = (torch.full((1, 2, 3), 2), torch.ones((1, 2), dtype=torch.bool))
    negative = (torch.full((1, 1, 3), -1), None)
    return common, positive, negative


def model_call(common, condition):
    embeddings, mask = condition
    return {**common, "encoder_hidden_states": embeddings, "encoder_hidden_states_mask": mask}


def cpu_pair(pool, synchronized=None, negative_model=None):
    gpu = SimpleNamespace(
        device=lambda _: nullcontext(),
        current_stream=lambda device: device,
        stream=lambda _: nullcontext(),
        synchronize=lambda ordinal: synchronized.append(ordinal) if synchronized is not None else None,
    )
    runtime = SimpleNamespace(cuda=gpu, no_grad=torch.no_grad, is_tensor=torch.is_tensor, device=torch.device)
    model = negative_model or SimpleNamespace(cache_context=lambda label: nullcontext() if label == "uncond" else None)
    pair = CFGPair(runtime, pool, model)
    pair.primary = pair.secondary = torch.device("cpu")
    return pair


def test_concurrent_pair_preserves_branch_conditioning_and_generated_rows():
    common, positive, negative = paired_calls()
    started, finish = Event(), Event()
    main = get_ident()
    indices = torch.tensor([1])

    def negative_forward(call, selected):
        assert get_ident() != main
        assert not torch.is_grad_enabled()
        assert torch.equal(call["encoder_hidden_states"], negative[0])
        assert call["encoder_hidden_states_mask"] is None
        assert torch.equal(selected, indices)
        started.set()
        assert finish.wait(2)
        return -call["hidden_states"]

    def positive_forward(call):
        assert get_ident() == main and started.wait(2)
        assert call["encoder_hidden_states"] is positive[0]
        finish.set()
        return call["hidden_states"]

    with ThreadPoolExecutor(max_workers=1) as pool:
        pair = cpu_pair(pool)
        encode = pair.observe_prompt(lambda branch: positive if branch == "positive" else negative)
        assert encode("positive") is positive
        assert encode("negative") is negative
        pos = pair.start(model_call(common, positive), positive_forward, negative_forward,
                         generated_tokens=2, active_indices=indices)
        # Diffusers builds the timestep tensor independently for each branch.
        neg = pair.collect(model_call({**common, "timestep": common["timestep"].clone()}, negative))
        assert pair.parallel_steps == 1 and pair.serial_capture_steps == 0

    assert torch.equal(pos, common["hidden_states"])
    assert torch.equal(neg, -common["hidden_states"][:, :2])


def test_first_sparse_capture_waits_for_positive_before_negative():
    common, positive, negative = paired_calls()
    events = []

    def positive_forward(call):
        assert events == []
        events.append("positive")
        return call["hidden_states"]

    def negative_forward(call, _):
        assert events == ["positive", torch.device("cpu")]
        events.append("negative")
        return call["hidden_states"]

    def submit(call, *args):
        class DeferredFuture(Future):
            def result(self, timeout=None):
                if not self.done():
                    self.set_result(call(*args))
                return super().result(timeout)

        return DeferredFuture()

    pair = cpu_pair(SimpleNamespace(submit=submit), events)
    pair.conditions.extend((positive, negative))
    pair.start(model_call(common, positive), positive_forward, negative_forward,
               generated_tokens=2, serial_capture=True)
    assert pair.future.done()
    assert events == ["positive", torch.device("cpu"), "negative"]
    with pytest.raises(ValueError, match="negative condition"):
        pair.collect(model_call(common, positive))
    pair.collect(model_call(common, negative))
    assert pair.parallel_steps == 0 and pair.serial_capture_steps == 1


def test_request_schedule_balances_arm_and_source_order_with_separate_warmups():
    requests = list(request_schedule(["source0", "source1"]))
    assert requests == [
        (0, "fresh_dense", 0, "source0"),
        (0, "fresh_dense", 1, "source0"),
        (0, "fresh_dense", 2, "source1"),
        (0, "sparseedit_cfg_parallel", 0, "source0"),
        (0, "sparseedit_cfg_parallel", 1, "source0"),
        (0, "sparseedit_cfg_parallel", 2, "source1"),
        (1, "sparseedit_cfg_parallel", 0, "source1"),
        (1, "sparseedit_cfg_parallel", 1, "source1"),
        (1, "sparseedit_cfg_parallel", 2, "source0"),
        (1, "fresh_dense", 0, "source1"),
        (1, "fresh_dense", 1, "source1"),
        (1, "fresh_dense", 2, "source0"),
    ]


def test_graph_capture_uses_the_buffer_device_stream(monkeypatch):
    from track_h_qwen.frozen.qwen_image import sparseedit_native_buffers as buffers

    captures = []

    class Stream:
        def __init__(self, *, device):
            self.device = device

        def wait_stream(self, _):
            pass

    @contextmanager
    def graph(_, *, stream=None):
        captures.append(None if stream is None else stream.device)
        yield

    cuda = SimpleNamespace(
        Stream=Stream, current_stream=lambda: Stream(device=None), stream=lambda _: nullcontext(),
        CUDAGraph=object, graph=graph,
    )
    monkeypatch.setattr(buffers, "torch", SimpleNamespace(cuda=cuda))
    devices = torch.device("cuda:0"), torch.device("cuda:1")
    for device in devices:
        buffer = object.__new__(buffers.QwenStableBuffers)
        buffer.latents = SimpleNamespace(device=device)
        buffer.capture_count = 0
        buffer.capture(lambda: "prediction")
        assert buffer.graph_output == "prediction" and buffer.capture_count == 1

    assert captures == list(devices)


@pytest.fixture
def tiny_native_qwen():
    pytest.importorskip("diffusers", minversion="0.38.0")
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPipeline, QwenImageTransformer2DModel
    from PIL import Image

    class TinyPipeline:
        __call__ = QwenImageEditPipeline.__call__
        _execution_device = torch.device("cpu")
        vae_scale_factor = 128
        attention_kwargs = QwenImageEditPipeline.attention_kwargs
        interrupt = QwenImageEditPipeline.interrupt
        image_processor = SimpleNamespace(resize=lambda image, *_: image,
                                          preprocess=lambda *_: torch.empty(1, 3, 4, 4))

        def __init__(self, transformer):
            self.transformer = transformer
            self.scheduler = FlowMatchEulerDiscreteScheduler()

        def check_inputs(self, *_, **__):
            pass

        def prepare_latents(self, *_):
            rng = torch.Generator().manual_seed(42)
            return torch.randn(1, 4, 8, generator=rng), torch.randn(1, 16, 8, generator=rng)

        def encode_prompt(self, *, prompt, **_):
            if prompt == "negative":
                return torch.tensor([[[-1., .3, .1]]]), None
            return torch.tensor([[[1., 0., 0.], [0., 1., 0.]]]), torch.ones((1, 2), dtype=torch.bool)

        def progress_bar(self, **_):
            return nullcontext(SimpleNamespace(update=lambda: None))

        def maybe_free_model_hooks(self):
            pass

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        model = QwenImageTransformer2DModel(
            in_channels=8, out_channels=2, num_layers=1, num_attention_heads=1, attention_head_dim=8,
            joint_attention_dim=3, axes_dims_rope=(2, 2, 4),
        ).eval()
    kwargs = {
        "image": Image.new("RGB", (4, 4)), "prompt": "positive", "negative_prompt": "negative",
        "height": 512, "width": 512, "num_inference_steps": 28, "guidance_scale": None,
        "true_cfg_scale": 4., "output_type": "latent",
    }
    return TinyPipeline, model, kwargs


def test_dense_cfg_matches_pinned_native_arithmetic(tiny_native_qwen):
    pipeline_type, model, kwargs = tiny_native_qwen
    pipeline = pipeline_type(deepcopy(model))
    native_output = pipeline(**kwargs).images[0]
    with ThreadPoolExecutor(max_workers=1) as pool:
        pair = cpu_pair(pool, negative_model=deepcopy(model))
        with patch(pipeline, "encode_prompt", pair.observe_prompt):
            output = dense_request(pipeline, pair, kwargs)

    assert pair.witness()["branch_calls"] == {"positive": 28, "negative": 28}
    torch.testing.assert_close(output, native_output, atol=0, rtol=0)


def test_parallel_sparse_matches_native_schedule_and_velocity(tiny_native_qwen, monkeypatch):
    from track_h_qwen.frozen.qwen_image.sparseedit_native_buffers import QwenStableBuffers
    from track_h_qwen.frozen.qwen_image.sparseedit_native_pipeline import QwenSparseDenoiser
    from track_h_qwen.frozen.qwen_image.sparseedit_native_runtime import QwenSparseEditConfig

    def eager_capture(self, forward):
        self.graph = forward
        self.capture_count += 1

    monkeypatch.setattr(QwenStableBuffers, "capture", eager_capture)
    monkeypatch.setattr(QwenStableBuffers, "replay", lambda self: self.graph())
    pipeline_type, model, kwargs = tiny_native_qwen
    cadence = (0, 4, 7)
    config = QwenSparseEditConfig(warmup_full_steps=cadence)
    native = QwenSparseDenoiser(pipeline_type(deepcopy(model)), config, mode="ready", graph=True).run(**kwargs)
    pipeline = pipeline_type(deepcopy(model))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pair = cpu_pair(pool, negative_model=deepcopy(model))
        with patch(pipeline, "encode_prompt", pair.observe_prompt):
            output, metadata, trace = sparse_request(pipeline, pair, kwargs, cadence)

    assert pair.witness()["parallel_launch_steps"] == 27
    assert metadata["reference_full_step_indices"] == [0, 4, 7, 23]
    assert trace.payload()["steps"] == native.trace.payload()["steps"]
    torch.testing.assert_close(output, native.output.images[0], atol=0, rtol=0)
