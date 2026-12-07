# SPDX-License-Identifier: Apache-2.0
"""Resident Qwen model placement and loading."""
from contextlib import contextmanager
import hashlib
from importlib import metadata
import inspect
from pathlib import Path
import time

DEVICE = "cuda:0"

def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def resident_placement(pipeline, dtype, *, encoder_device=DEVICE):
    require(not getattr(pipeline, "_all_hooks", None) and not getattr(pipeline, "hf_device_map", None),
            "pipeline has offload hooks or a dispatch device map")
    placement = {}
    for name in ("transformer", "text_encoder", "vae"):
        device = encoder_device if name == "text_encoder" else DEVICE
        model = getattr(pipeline, name)
        require(not getattr(model, "hf_device_map", None), f"{name} has an offload device map")
        for path, mod in model.named_modules():
            require(not getattr(mod, "_hf_hook", None), f"{name}.{path} has an offload hook")
        parameter_bytes = 0
        for path, tensor in model.named_parameters():
            require(str(tensor.device) == device, f"{name}.{path} is not resident on {device}")
            require(tensor.dtype == dtype, f"{name}.{path} has unexpected parameter dtype {tensor.dtype}")
            parameter_bytes += tensor.numel() * tensor.element_size()
        require(parameter_bytes > 0, f"{name} has no resident parameters")
        for path, tensor in model.named_buffers():
            require(str(tensor.device) == device, f"{name}.{path} buffer is not resident on {device}")
        placement[name] = {"device": device, "dtype": str(dtype), "parameter_bytes": parameter_bytes}
    return placement


def load_pipeline(torch, directory):
    # These releases contain the native call sites used by the frozen SparseEdit adapter.
    required = {"diffusers": "0.38.0", "transformers": "5.5.3"}
    versions = {package: metadata.version(package) for package in required}
    require(versions == required, f"Qwen native ABI requires {required}, found {versions}")

    from diffusers import QwenImageEditPipeline

    start = time.perf_counter()
    pipeline = QwenImageEditPipeline.from_pretrained(
        directory, torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True,
        low_cpu_mem_usage=True,
    )
    pipeline.to(device=DEVICE, dtype=torch.bfloat16)
    pipeline.set_progress_bar_config(disable=True)
    torch.cuda.synchronize()
    placement = resident_placement(pipeline, torch.bfloat16)
    classes = (type(pipeline), type(pipeline.transformer), type(pipeline.text_encoder), type(pipeline.vae))
    paths = {cls.__module__: inspect.getfile(cls) for cls in classes}
    return pipeline, {
        "parameter_placement": placement,
        "load_wall_seconds": time.perf_counter() - start,
        "libraries": versions,
        "installed_model_code_sha256": {module: sha_file(path) for module, path in paths.items()},
    }


@contextmanager
def patch(obj, name, build_wrapper):
    original = getattr(obj, name)
    setattr(obj, name, build_wrapper(original))
    try:
        yield
    finally:
        setattr(obj, name, original)
