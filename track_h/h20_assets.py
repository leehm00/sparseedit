# SPDX-License-Identifier: Apache-2.0
"""Build the pinned Track H v5 images from an offline GEdit-Bench snapshot."""

from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from hopper_io import sha

DEFAULT_DATASET = Path("/data7/homie/datasets/GEdit-Bench")


def asset_png(name):
    path = Path(name)
    return path.parts[0] == "assets" and path.suffix == ".png"


def prepared_png(source):
    from PIL import Image

    image = source.convert("RGB")
    w, h = image.size
    keep = max(w, h)
    size = (round(w * 1024 / keep), round(h * 1024 / keep))
    prepared = Image.new("RGB", (1024, 1024), "white")
    prepared.paste(image.resize(size, Image.Resampling.LANCZOS), ((1024 - size[0]) // 2, (1024 - size[1]) // 2))
    result = BytesIO()
    prepared.save(result, format="PNG")
    return result.getvalue()


@contextmanager
def prepared_assets(root, dataset, supplied=None):
    manifest = json.loads((root / "package_manifest.json").read_text())["files"]
    metadata = root / "assets"
    paths = {Path(name).relative_to("assets"): digest
             for name, digest in manifest.items() if Path(name).parts[0] == "assets"}
    images = {path: digest for path, digest in paths.items() if path.suffix == ".png"}
    if supplied or all((metadata / path).is_file() for path in images):
        assets = supplied.resolve() if supplied else metadata
        for path, digest in paths.items():
            if not (assets / path).is_file() or sha(assets / path) != digest:
                raise ValueError(f"frozen asset differs: {assets / path}")
        yield assets, {"origin": "assets", "path": str(assets), "png_files": len(images)}
        return

    if not dataset.is_dir():
        raise FileNotFoundError(f"GEdit-Bench snapshot missing at {dataset}. Use --dataset or --assets.")
    try:
        from datasets import load_from_disk
    except ImportError as exc:
        raise RuntimeError("Track H needs datasets, PyArrow and Pillow to rebuild the frozen PNGs.") from exc
    data = load_from_disk(str(dataset), keep_in_memory=False).select_columns(["key", "input_image"])
    rows = {
        case["prepared_sha256"]: (case["dataset_index"], case["key"])
        for bundle in metadata.glob("*/bundle.json")
        for cases in json.loads(bundle.read_text())["cases"].values()
        for case in cases
    }
    by_digest = {}
    for path, digest in images.items():
        by_digest.setdefault(digest, []).append(path)
    with TemporaryDirectory(prefix="sparseedit-h20-v5-") as scratch:
        assets = Path(scratch) / "assets"
        shutil.copytree(metadata, assets)
        for digest, destinations in by_digest.items():
            index, key = rows[digest]
            row = data[index]
            if row["key"] != key:
                raise ValueError(f"GEdit-Bench row {index} differs from the frozen key. Use --assets.")
            png = prepared_png(row["input_image"])
            if hashlib.sha256(png).hexdigest() != digest:
                raise ValueError(f"Frozen PNG SHA-256 differs for GEdit-Bench row {index}. Use --assets.")
            for relative in destinations:
                path = assets / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(png)
        yield assets, {"origin": "GEdit-Bench", "path": str(dataset.resolve()), "png_files": len(images),
                       "unique_images": len(by_digest)}
