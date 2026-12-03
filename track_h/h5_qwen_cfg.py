# SPDX-License-Identifier: Apache-2.0
"""Dual-device Qwen Dense and SparseEdit CFG with the native edit pipeline."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import hashlib
from math import prod
from pathlib import Path
from statistics import mean, median
import time
from types import SimpleNamespace

from hopper_io import sha, write
from track_h_qwen.contracts import PROTOCOL, inventory, model_identity, require, validate_graph
from track_h_qwen.native import load_pipeline, patch, request_kwargs

ARMS = ("fresh_dense", "sparseedit_cfg_parallel")


def request_schedule(cases):
    for repetition, (arms, sources) in enumerate(((ARMS, cases), (ARMS[::-1], cases[::-1]))):
        for arm in arms:
            for ordinal, case in enumerate((sources[0], *sources)):
                yield repetition, arm, ordinal, case


class CFGPair:
    """Launch unconditional work before the native conditional forward returns."""

    def __init__(self, torch, pool, negative_model):
        self.torch = torch
        self.pool = pool
        self.negative_model = negative_model
        self.primary = torch.device("cuda:0")
        self.secondary = torch.device("cuda:1")
        self.conditions = []
        self.secondary_condition = None
        self.future = None
        self.positive_call = None
        self.parallel_steps = 0
        self.serial_capture_steps = 0
        self.input_copy_bytes = 0
        self.output_copy_bytes = 0

    def observe_prompt(self, original):
        def encode(*args, **kwargs):
            require(len(self.conditions) < 2, "Qwen CFG received more than two conditions")
            value = original(*args, **kwargs)
            self.conditions.append(value)
            return value

        return encode

    @staticmethod
    def _matches_condition(call, condition):
        return (call["encoder_hidden_states"] is condition[0]
                and call["encoder_hidden_states_mask"] is condition[1])

    def _input(self, value):
        if self.torch.is_tensor(value):
            require(value.device == self.primary, "Qwen CFG input left the primary device")
            self.input_copy_bytes += value.numel() * value.element_size()
            return value.to(self.secondary, non_blocking=True)
        return value

    def _negative(self, forward, call, indices, generated_tokens, primary_stream, secondary_stream):
        # The copy must order against the producer's and consumer's streams even
        # though PyTorch tracks the current stream separately in each thread.
        with (
            self.torch.cuda.stream(primary_stream),
            self.torch.cuda.stream(secondary_stream),
            self.torch.cuda.device(self.secondary),
            self.torch.no_grad(),
            self.negative_model.cache_context("uncond"),
        ):
            prediction = forward(call, indices)
            require(prediction.device == self.secondary and prediction.ndim == 3,
                    "unconditional Qwen output has unexpected device or rank")
            generated = prediction[:, :generated_tokens].contiguous()
            self.output_copy_bytes += generated.numel() * generated.element_size()
            return generated.to(self.primary, non_blocking=True)

    def start(self, call, positive, negative, *, generated_tokens, active_indices=None, serial_capture=False):
        require(self.future is None, "previous Qwen unconditional forward was not collected")
        require(len(self.conditions) == 2 and self._matches_condition(call, self.conditions[0]),
                "native Qwen CFG did not supply the captured positive condition")
        require(call["hidden_states"].shape[0] == 1 and call["return_dict"] is False
                and not call["attention_kwargs"], "Qwen CFG requires the frozen native batch-one call")
        if self.secondary_condition is None:
            self.secondary_condition = tuple(self._input(value) for value in self.conditions[1])
        text, mask = self.secondary_condition
        remote_call = {
            **call,
            "hidden_states": self._input(call["hidden_states"]),
            "timestep": self._input(call["timestep"]),
            "guidance": self._input(call["guidance"]),
            "encoder_hidden_states": text,
            "encoder_hidden_states_mask": mask,
            "attention_kwargs": {},
        }
        indices = self._input(active_indices)
        # Multi-device graph captures share the process-wide CUDA capture state.
        if serial_capture:
            prediction = positive(call)
            self.torch.cuda.synchronize(self.primary)
        self.positive_call = call
        primary_stream = self.torch.cuda.current_stream(self.primary)
        secondary_stream = self.torch.cuda.current_stream(self.secondary)
        self.future = self.pool.submit(
            self._negative, negative, remote_call, indices, generated_tokens, primary_stream, secondary_stream,
        )
        if serial_capture:
            # The native pipeline builds a new timestep tensor for the second
            # call, so the remote capture must end before returning to it.
            self.future.result()
            self.serial_capture_steps += 1
        else:
            prediction = positive(call)
            self.parallel_steps += 1
        return prediction

    def collect(self, call):
        require(self.future is not None, "native Qwen CFG has no outstanding unconditional forward")
        require(self._matches_condition(call, self.conditions[1]),
                "native Qwen CFG did not supply the captured negative condition")
        positive = self.positive_call
        require(call.keys() == positive.keys()
                and all(call[name] is positive[name] for name in ("hidden_states", "guidance", "img_shapes"))
                and call["timestep"].shape == positive["timestep"].shape
                and call["timestep"].dtype == positive["timestep"].dtype
                and call["timestep"].device == positive["timestep"].device
                and not call["attention_kwargs"] and call["return_dict"] is False,
                "native Qwen CFG inputs changed between the paired branch calls")
        result = self.future.result()
        self.future = self.positive_call = None
        return result

    def witness(self):
        steps = self.parallel_steps + self.serial_capture_steps
        require(self.future is None and steps == PROTOCOL["steps"], "incomplete Qwen CFG execution")
        return {
            "branch_calls": {"positive": steps, "negative": steps},
            "branch_devices": {"positive": str(self.primary), "negative": str(self.secondary)},
            "parallel_launch_steps": self.parallel_steps,
            "serial_capture_steps": self.serial_capture_steps,
            "cross_gpu_input_bytes": self.input_copy_bytes,
            "cross_gpu_output_bytes": self.output_copy_bytes,
        }


class TimedPipeline:
    """Time one native pipeline invocation through both device completions."""

    def __init__(self, pipeline, synchronize):
        self.pipeline = pipeline
        self.synchronize = synchronize
        self.wall_s = None

    def __getattr__(self, name):
        return getattr(self.pipeline, name)

    def __call__(self, **kwargs):
        self.synchronize()
        start = time.perf_counter()
        output = self.pipeline(**kwargs)
        self.synchronize()
        self.wall_s = time.perf_counter() - start
        return output


def dense_request(pipeline, pair, kwargs):
    def wrap(original):
        def forward(**call):
            if pair.future is not None:
                return (pair.collect(call),)
            generated_tokens = prod(call["img_shapes"][0][0])
            prediction = pair.start(
                call, lambda local: original(**local)[0],
                lambda remote, _: pair.negative_model(**remote)[0], generated_tokens=generated_tokens,
            )
            return (prediction,)

        return forward

    with patch(pipeline.transformer, "forward", wrap):
        return pipeline(**kwargs).images[0]


def sparse_request(pipeline, pair, kwargs, cadence):
    from track_h_qwen.frozen.qwen_image.sparseedit_native_pipeline import QwenSparseDenoiser
    from track_h_qwen.frozen.qwen_image.sparseedit_native_runtime import QwenSparseEditConfig

    config = QwenSparseEditConfig(ratio=.2, warmup_full_steps=cadence)
    secondary = QwenSparseDenoiser(SimpleNamespace(transformer=pair.negative_model), config, mode="ready", graph=True)
    secondary._original_transformer_forward = pair.negative_model.forward

    class ParallelDenoiser(QwenSparseDenoiser):
        def _forward(self, branch, **call):
            if branch == "negative":
                prediction = pair.collect(call)
                self.branches["negative"].pending = prediction
                self.true_cfg_calls += 1
                self.graph_replays["negative"] = secondary.graph_replays["negative"]
                if "negative" in secondary.graph_buffers:
                    self.graph_buffers["negative"] = secondary.graph_buffers["negative"]
                return prediction

            def negative_forward(remote, indices):
                secondary.step = self.step
                secondary.action = self.action
                secondary.indices = indices
                secondary.generated_tokens = self.generated_tokens
                secondary.full_img_shapes = self.full_img_shapes
                return secondary._forward("negative", **remote)

            primary_forward = super()._forward
            return pair.start(
                call, lambda local: primary_forward("positive", **local), negative_forward,
                generated_tokens=self.generated_tokens, active_indices=self.indices,
                serial_capture=self.action == "sparse" and "positive" not in self.graph_buffers,
            )

    denoiser = ParallelDenoiser(pipeline, config, mode="ready", graph=True)
    denoiser.branches["negative"] = secondary.branches["negative"]
    result = denoiser.run(**kwargs)
    validate_graph(result.metadata, requested=True)
    require(result.metadata["true_cfg_calls"] == 2 * PROTOCOL["steps"], "incomplete sparse Qwen CFG execution")
    require(not any(result.metadata["sparse_auxiliary_transfers"].values())
            and not result.metadata["native_block_transfers"], "Qwen CFG KV or block inputs left a branch device")
    for branch, device in (("positive", pair.primary), ("negative", pair.secondary)):
        cache = denoiser.branches[branch].cache
        require(cache.layers and all(layer.key.device == layer.value.device == device
                                    for layer in cache.layers.values()), f"Qwen {branch} KV residency differs")
    return result.output.images[0], result.metadata, result.trace


def qwen_cfg(config, output):
    import torch
    from PIL import Image

    assets = Path(config["assets"]) / "h1"
    # The optional H5b comparator uses the same small calibration cohort in each run mode.
    cases = inventory("cal3", assets)["calibration"]
    model = Path(config["models"]["qwen"])
    cadence = config.get("warmup_full_steps")
    if cadence is not None:
        cadence = tuple(cadence)
    model_hashes = model_identity(model, assets)
    torch.cuda.set_device(0)
    pipeline, loaded = load_pipeline(torch, model)
    primary_transformer = pipeline.transformer
    negative_model = type(primary_transformer).from_pretrained(
        model / "transformer", torch_dtype=torch.bfloat16, local_files_only=True,
        use_safetensors=True, low_cpu_mem_usage=True,
    ).to("cuda:1").eval()
    require(not getattr(negative_model, "hf_device_map", None)
            and not any(getattr(module, "_hf_hook", None) for module in negative_model.modules())
            and all(str(value.device) == "cuda:1" and value.dtype == torch.bfloat16
                    for value in negative_model.parameters())
            and all(str(value.device) == "cuda:1" for value in negative_model.buffers()),
            "negative Qwen transformer is not BF16-resident on cuda:1")

    def synchronize():
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

    requests = []
    warmups = []
    with ThreadPoolExecutor(max_workers=1) as pool, torch.no_grad(), torch.cuda.device(0):
        for repetition, arm, index, case in request_schedule(cases):
            raw = case["input_path"].read_bytes()
            require(hashlib.sha256(raw).hexdigest() == case["input_sha256"], "Qwen CFG input SHA-256 differs")
            with Image.open(BytesIO(raw)) as opened:
                image = opened.convert("RGB")
            kwargs = request_kwargs(torch, case, image, None)
            pair = CFGPair(torch, pool, negative_model)
            timed = TimedPipeline(pipeline, synchronize)
            torch.cuda.reset_peak_memory_stats(0)
            torch.cuda.reset_peak_memory_stats(1)
            runtime = None
            trace = None
            with patch(pipeline, "encode_prompt", pair.observe_prompt):
                if arm == ARMS[0]:
                    png = dense_request(timed, pair, kwargs)
                else:
                    png, runtime, trace = sparse_request(timed, pair, kwargs, cadence)
            witness = pair.witness()
            require(png.size == (PROTOCOL["width"], PROTOCOL["height"]), "Qwen CFG output resolution differs")
            require(witness["serial_capture_steps"] == (0 if trace is None else 1),
                    "Qwen CFG capture serialization count differs")
            row = {
                "model": "qwen", "resolution": PROTOCOL["height"], "partition": "calibration", "status": "PASS",
                "arm": arm, "source_id": case["source_pixel_sha256"], "case_tag": case["case_id"],
                "instruction": case["prompt"], "input_sha256": case["input_sha256"], "repetition": repetition,
                "seed": PROTOCOL["seed"], "request_wall_s": timed.wall_s, "warmup": index == 0,
                "gpu_uuids": config["gpu_uuids"], "cfg_execution": witness, "runtime": runtime,
                "peak_allocated_bytes": [torch.cuda.max_memory_allocated(i) for i in (0, 1)],
                "peak_reserved_bytes": [torch.cuda.max_memory_reserved(i) for i in (0, 1)],
            }
            if index == 0:
                warmups.append(row)
                continue
            directory = output / "qwen_cfg" / arm / f"rep{repetition}" / f"{index:02d}"
            directory.mkdir(parents=True)
            png.save(directory / "output.png", format="PNG")
            row["output_sha256"] = sha(directory / "output.png")
            if trace is not None:
                trace.save(directory / "actions.json")
                row["trace_sha256"] = sha(directory / "actions.json")
            write(directory / "manifest.json", row)
            requests.append(row)

    timings = {arm: [row["request_wall_s"] for row in requests if row["arm"] == arm] for arm in ARMS}
    means = {arm: mean(wall) for arm, wall in timings.items()}
    return {
        "status": "PASS", "source_sha256": sha(Path(__file__)),
        "model_sha256": model_hashes, "pipeline_load": loaded,
        "mean_wall_s": means, "median_wall_s": {arm: median(wall) for arm, wall in timings.items()},
        "same_card_count_speedup": means[ARMS[0]] / means[ARMS[1]], "requests": requests, "warmups": warmups,
        "warmup_full_steps": cadence, "batch_size": PROTOCOL["batch_size"], "active_ratio": .2,
        "timing_scope": "native_pipeline_preprocessing_conditioning_denoising_decode_and_postprocessing_synchronized_on_both_gpus",
        "transport": "nonblocking_cuda_tensor_copy",
        "peer_access": [torch.cuda.can_device_access_peer(0, 1), torch.cuda.can_device_access_peer(1, 0)],
        "negative_transformer_parameter_bytes": sum(value.numel() * value.element_size()
                                                    for value in negative_model.parameters()),
    }
