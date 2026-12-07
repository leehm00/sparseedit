# SPDX-License-Identifier: Apache-2.0
"""Build the pinned Track H v5 images from an offline GEdit-Bench snapshot."""

from contextlib import ExitStack, closing, contextmanager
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


def _arrow_shard_paths(dataset):
    state_path = dataset / "state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        paths = [
            dataset / entry["filename"]
            for entry in state.get("_data_files", [])
            if isinstance(entry, dict) and entry.get("filename")
        ]
        if paths and all(path.is_file() for path in paths):
            return paths
    return sorted(dataset.glob("data-*.arrow"))


@contextmanager
def _open_gedit_rows(dataset):
    shards = _arrow_shard_paths(dataset)
    if shards:
        try:
            import pyarrow as pa
            import pyarrow.ipc as ipc
            from PIL import Image
        except ImportError:
            pa = None
        if pa is not None:
            with ExitStack() as stack:
                tables = []
                for shard in shards:
                    src = stack.enter_context(pa.memory_map(str(shard), "r"))
                    try:
                        table = ipc.open_stream(src).read_all()
                    except pa.ArrowInvalid:
                        src.seek(0)
                        table = ipc.open_file(src).read_all()
                    tables.append(table.select(["key", "input_image"]))
                full = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
                keys = full["key"]
                images = full["input_image"]

                def get_row(index):
                    row_key = keys[index].as_py()
                    cell = images[index].as_py()
                    if isinstance(cell, dict):
                        if cell.get("bytes") is not None:
                            raw = cell["bytes"]
                        elif cell.get("path"):
                            img_path = Path(cell["path"])
                            if not img_path.is_absolute():
                                img_path = dataset / img_path
                            raw = img_path.read_bytes()
                        else:
                            raise ValueError(f"GEdit-Bench row {index} missing image bytes and path")
                    elif isinstance(cell, (bytes, bytearray, memoryview)):
                        raw = bytes(cell)
                    else:
                        raise ValueError(f"Unsupported GEdit-Bench image cell type: {type(cell).__name__}")
                    return row_key, Image.open(BytesIO(raw))

                yield get_row
                return

    try:
        from datasets import load_from_disk
    except ImportError as exc:
        raise RuntimeError(
            "Track H needs PyArrow and Pillow (or datasets) to rebuild the frozen PNGs."
        ) from exc
    from h20 import patch_multiprocess_resource_tracker

    patch_multiprocess_resource_tracker()
    data = load_from_disk(str(dataset), keep_in_memory=False).select_columns(["key", "input_image"])

    def get_datasets_row(index):
        row = data[index]
        return row["key"], closing(row["input_image"])

    yield get_datasets_row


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
    rows = {
        case["prepared_sha256"]: (case["dataset_index"], case["key"])
        for bundle in metadata.glob("*/bundle.json")
        for cases in json.loads(bundle.read_text())["cases"].values()
        for case in cases
    }
    by_digest = {}
    for path, digest in images.items():
        by_digest.setdefault(digest, []).append(path)
    with _open_gedit_rows(dataset) as get_row, TemporaryDirectory(prefix="sparseedit-h20-v5-") as scratch:
        assets = Path(scratch) / "assets"
        shutil.copytree(metadata, assets)
        for digest, destinations in by_digest.items():
            index, key = rows[digest]
            row_key, image_ctx = get_row(index)
            with image_ctx as input_image:
                if row_key != key:
                    raise ValueError(f"GEdit-Bench row {index} differs from the frozen key. Use --assets.")
                png = prepared_png(input_image)
            if hashlib.sha256(png).hexdigest() != digest:
                raise ValueError(f"Frozen PNG SHA-256 differs for GEdit-Bench row {index}. Use --assets.")
            for relative in destinations:
                path = assets / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(png)
        yield assets, {"origin": "GEdit-Bench", "path": str(dataset.resolve()), "png_files": len(images),
                       "unique_images": len(by_digest)}
