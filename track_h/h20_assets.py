# SPDX-License-Identifier: Apache-2.0
"""Rebuild the exact Track H PNG inputs from the local GEdit-Bench snapshot."""

from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import tempfile

from hopper_io import MANIFEST, sha, verified_assets

METADATA = Path(__file__).resolve().parent / "frozen_assets_v2"
MANIFEST_SHA256 = "1c4bb218aeefad1d2051344dc1ff7ea20bb0e2a9a4125ad8737d8059fbf34055"
ARCHIVE = "track_h_assets_v2.tar.gz"


@contextmanager
def pinned_assets(path, scratch):
    with verified_assets(path, scratch) as (assets, identity):
        if identity["manifest_sha256"] != MANIFEST_SHA256:
            raise ValueError(f"Track H v2 asset manifest SHA-256 differs for {path}")
        yield assets, identity


def prepared_png(source):
    from PIL import Image

    image = source.convert("RGB")
    w, h = image.size
    side = 1024
    scale = max(w, h)
    size = (round(w * side / scale), round(h * side / scale))
    prepared = Image.new("RGB", (side, side), "white")
    prepared.paste(image.resize(size, Image.Resampling.LANCZOS), ((side - size[0]) // 2, (side - size[1]) // 2))
    result = BytesIO()
    prepared.save(result, format="PNG")
    return result.getvalue()


def png_from_dataset(path, cases):
    if not path.is_dir():
        raise FileNotFoundError(f"GEdit-Bench is missing at {path}")
    try:
        from datasets import load_from_disk
    except ImportError as exc:
        raise RuntimeError("GEdit-Bench preparation needs datasets and PyArrow in the Oracle environment") from exc

    data = load_from_disk(str(path), keep_in_memory=False).select_columns(["key", "input_image"])
    for digest, case in cases.items():
        row = data[case["dataset_index"]]
        if row["key"] != case["key"]:
            raise ValueError(f"GEdit-Bench row {case['dataset_index']} has a different key")
        yield digest, prepared_png(row["input_image"])


def build_payload(metadata, destination, pins, read_png):
    for name, digest in pins.items():
        if not name.endswith(".png"):
            source = metadata / name
            if sha(source) != digest:
                raise ValueError(f"Track H frozen metadata SHA-256 differs for {name}")
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)
    flux = json.loads((destination / "flux/bundle.json").read_text())["cases"]
    h1 = json.loads((destination / "h1/cohort_bindings.json").read_text())["cases"]
    rows = [row for split in flux.values() for row in split]
    rows.extend(case["frozen_row"] for split in h1.values() for case in split)
    by_digest = {row["prepared_sha256"]: row for row in rows}
    images = {}
    for name, digest in pins.items():
        if name.endswith(".png"):
            images.setdefault(digest, []).append(name)
    expected = {digest: by_digest[digest] for digest in images}
    for digest, png in read_png(expected):
        if hashlib.sha256(png).hexdigest() != digest:
            row = expected[digest]
            raise ValueError(f"frozen PNG SHA-256 differs for GEdit-Bench row {row['dataset_index']}")
        for name in images.pop(digest):
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png)
    if images:
        raise ValueError(f"GEdit-Bench did not supply {len(images)} frozen PNG digests")
    shutil.copyfile(metadata / MANIFEST, destination / MANIFEST)


@contextmanager
def prepared_assets(dataset, scratch):
    track_h = METADATA.parent
    for path in (track_h / "payload_data", track_h / ARCHIVE, track_h.parent / ARCHIVE, dataset.parent / ARCHIVE):
        if path.exists():
            with pinned_assets(path, scratch) as (root, identity):
                yield root, {**identity, "origin": str(path)}
            return

    if sha(METADATA / MANIFEST) != MANIFEST_SHA256:
        raise ValueError("committed Track H v2 asset manifest SHA-256 differs")
    pins = json.loads((METADATA / MANIFEST).read_bytes())["files"]
    with tempfile.TemporaryDirectory(dir=scratch, prefix=".sparseedit-h20-assets-") as temp:
        root = Path(temp)
        try:
            build_payload(METADATA, root, pins, lambda cases: png_from_dataset(dataset, cases))
        except (OSError, ValueError, RuntimeError) as exc:
            raise RuntimeError(
                f"Could not prepare the frozen Track H inputs from {dataset}. "
                f"Put the original {ARCHIVE} in the checkout root to use the archive."
            ) from exc
        with pinned_assets(root, scratch) as (assets, identity):
            yield assets, {**identity, "origin": "GEdit-Bench", "dataset_path": str(dataset)}
