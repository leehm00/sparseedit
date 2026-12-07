# SPDX-License-Identifier: Apache-2.0
"""Resident Qwen model placement and loading."""
from contextlib import contextmanager
import hashlib
from importlib import metadata
import inspect
from pathlib import Path
import re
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


def _version_tuple(text):
    parts = []
    for part in text.split("+", 1)[0].split("."):
        match = re.match(r"(\d+)", part)
        if not match:
            break
        parts.append(int(match.group(1)))
    return tuple(parts)


def verify_qwen_abi_versions():
    # These releases contain the native call sites used by the frozen SparseEdit adapter.
    diffusers_version = metadata.version("diffusers").split("+", 1)[0]
    transformers_version = metadata.version("transformers").split("+", 1)[0]
    versions = {"diffusers": diffusers_version, "transformers": transformers_version}
    tf_tuple = _version_tuple(transformers_version)
    require(
        diffusers_version == "0.38.0" and tf_tuple[:1] == (5,) and tf_tuple >= (5, 5, 3),
        f"Qwen native ABI requires diffusers==0.38.0 and transformers>=5.5.3,<6, found {versions}",
    )
    return versions


def load_pipeline(torch, directory):
    versions = verify_qwen_abi_versions()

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
