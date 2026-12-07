# SPDX-License-Identifier: Apache-2.0
"""Defaults and device admission for the historical H20 server."""

import csv
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from uuid import uuid4


def patch_multiprocess_resource_tracker():
    """Avoid Python 3.12 RLock._recursion_count AttributeError in multiprocess."""
    rt = sys.modules.get("multiprocess.resource_tracker")
    if rt is None:
        return False
    tracker = getattr(rt, "_resource_tracker", None)
    tracker_cls = getattr(rt, "ResourceTracker", None)
    if tracker_cls is None:
        return False
    lock = getattr(tracker, "_lock", None) if tracker is not None else None
    if lock is not None and hasattr(lock, "_recursion_count"):
        return False
    if tracker is None and hasattr(threading.RLock(), "_recursion_count"):
        return False

    def _safe_stop_locked(
        self,
        close=os.close,
        waitpid=os.waitpid,
        waitstatus_to_exitcode=getattr(os, "waitstatus_to_exitcode", None),
    ):
        lock_obj = getattr(self, "_lock", None)
        if lock_obj is not None and hasattr(lock_obj, "_recursion_count"):
            if lock_obj._recursion_count() > 1:
                return self._reentrant_call_error()
        if self._fd is None or self._pid is None:
            return
        close(self._fd)
        self._fd = None
        waitpid(self._pid, 0)
        self._pid = None

    tracker_cls._stop_locked = _safe_stop_locked
    return True


DATA = Path("/data7/homie")
GEDIT = DATA / "datasets/GEdit-Bench"
RESULTS = DATA / "data/flux/results/flux-kontext/sparseedit-track-h"
ATTENTION_BACKEND = "TORCH_SDPA"
MODELS = {
    "flux": DATA / "models/FLUX.1-Kontext-dev",
    "longcat": DATA / "models/LongCat-Image-Edit",
    "qwen": DATA / "models/Qwen-Image-Edit",
}


def new_output():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return RESULTS / f"track-h-{stamp}-{uuid4().hex[:8]}"


def _masked_uuids(selection, devices, ordinals):
    visible = set()
    for token in selection.split(","):
        token = token.strip()
        if token.isdecimal():
            if ordinals is None:
                raise ValueError("numeric CUDA_VISIBLE_DEVICES requires CUDA_DEVICE_ORDER=PCI_BUS_ID or a UUID mask")
            if int(token) not in ordinals:
                break
            visible.add(ordinals[int(token)])
        elif token.startswith("GPU-"):
            matches = [uuid for uuid in devices if uuid.startswith(token)]
            if len(matches) != 1:
                break
            visible.add(matches[0])
        else:
            break
    return visible


def candidate_uuids(inventory, env):
    devices = {}
    for index, uuid, model, bus, mig in csv.reader(inventory.splitlines(), skipinitialspace=True):
        if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid):
            raise ValueError("GPU discovery requires full physical UUIDs")
        devices[uuid] = (int(index), model, bus, mig)
    allowed = set(devices)
    nvidia = env.get("NVIDIA_VISIBLE_DEVICES", "all")
    if nvidia != "all":
        physical = {info[0]: uuid for uuid, info in devices.items()}
        allowed &= _masked_uuids(nvidia, devices, physical)
    if "CUDA_VISIBLE_DEVICES" in env:
        cuda_ordinals = None
        if env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
            by_bus = sorted(allowed, key=lambda uuid: devices[uuid][2])
            cuda_ordinals = dict(enumerate(by_bus))
        allowed &= _masked_uuids(env["CUDA_VISIBLE_DEVICES"], allowed, cuda_ordinals)
    return [uuid for uuid, (_, model, _, mig) in sorted(devices.items(), key=lambda item: item[1][0])
            if uuid in allowed and re.search(r"\bH20\b", model) and mig in ("Disabled", "[N/A]", "N/A")]


def available_devices():
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id,mig.mode.current", "--format=csv,noheader"],
        text=True,
    )
    eligible = set(candidate_uuids(inventory, os.environ))
    return {int(index): uuid for index, uuid, *_ in csv.reader(inventory.splitlines(), skipinitialspace=True)
            if uuid in eligible}


def available_uuids():
    return [uuid for _, uuid in sorted(available_devices().items())]


def environment():
    packages = {}
    for name in ("torch", "vllm", "triton", "diffusers", "transformers", "Pillow", "datasets", "pyarrow"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": sys.executable, "python_version": sys.version.split()[0], "packages": packages,
            "attention_backend": ATTENTION_BACKEND}


def cuda_probe(uuid, output):
    code = """\
import json
import os
import torch

if torch.cuda.device_count() != 1 or not torch.cuda.is_available():
    raise RuntimeError("H20 preflight requires exactly one visible CUDA device")
device = torch.cuda.get_device_properties(0)
actual_uuid = "GPU-" + str(device.uuid).removeprefix("GPU-")
if actual_uuid.lower() != os.environ["CUDA_VISIBLE_DEVICES"].lower() or device.major != 9:
    raise RuntimeError(f"unexpected CUDA device {device.name} {actual_uuid}")
q = torch.ones((1, 1, 64, 64), device="cuda:0", dtype=torch.bfloat16)
value = torch.nn.functional.scaled_dot_product_attention(q, q, q)
torch.cuda.synchronize()
if not torch.equal(value, q):
    raise RuntimeError("BF16 SDPA smoke result differs from the reference")
print(json.dumps({"gpu_uuid": actual_uuid, "torch": torch.__version__,
                  "torch_cuda": torch.version.cuda, "capability": [device.major, device.minor]}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code], text=True, capture_output=True, timeout=120,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "DIFFUSION_ATTENTION_BACKEND": ATTENTION_BACKEND},
    )
    output.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"H20 CUDA/BF16 SDPA preflight failed. See {output}")
    return json.loads(result.stdout.splitlines()[-1])
