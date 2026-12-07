# SPDX-License-Identifier: Apache-2.0
import hashlib
from io import BytesIO
import json
import sys
import types

import pytest

import h20
import h20_assets
from h2_runtime import flux_native
from h3_runtime import longcat
import run_stage
import run_track_h


def test_checkout_verifies_git_metadata_and_deferred_images(tmp_path, monkeypatch):
    monkeypatch.setattr(run_track_h, "ROOT", tmp_path)
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/track-h-v5")
    (tmp_path / "README.md").write_text("v5")
    manifest = {
        "kind": "track-h-single-gpu-v5",
        "files": {
            "README.md": hashlib.sha256(b"v5").hexdigest(),
            "assets/longcat/cases/00/input.png": hashlib.sha256(b"image").hexdigest(),
        },
    }
    (tmp_path / "package_manifest.json").write_text(json.dumps(manifest))
    assert run_track_h.inspect_package() == hashlib.sha256(
        (tmp_path / "package_manifest.json").read_bytes()
    ).hexdigest()
    (tmp_path / "README.md").write_text("changed")
    with pytest.raises(ValueError, match="README.md"):
        run_track_h.inspect_package()


def test_patch_multiprocess_resource_tracker_handles_missing_recursion_count(monkeypatch):
    class FakeResourceTracker:
        def __init__(self):
            self._lock = object()
            self._fd = None
            self._pid = None

        def _stop_locked(self):
            if self._lock._recursion_count() > 1:
                raise AssertionError("unreachable")

    fake_mod = types.ModuleType("multiprocess.resource_tracker")
    fake_mod.ResourceTracker = FakeResourceTracker
    tracker = FakeResourceTracker()
    fake_mod._resource_tracker = tracker

    monkeypatch.setitem(sys.modules, "multiprocess.resource_tracker", fake_mod)
    assert h20.patch_multiprocess_resource_tracker() is True

    # Idle tracker returns cleanly without accessing _recursion_count.
    tracker._stop_locked()

    # Active tracker closes fd and reaps pid cleanly.
    closed, waited = [], []
    tracker._fd = 42
    tracker._pid = 999
    tracker._stop_locked(close=closed.append, waitpid=lambda pid, opts: waited.append((pid, opts)))
    assert closed == [42]
    assert waited == [(999, 0)]
    assert tracker._fd is None
    assert tracker._pid is None


def test_prepared_assets_reads_arrow_without_importing_datasets(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    ipc = pytest.importorskip("pyarrow.ipc")
    Image = pytest.importorskip("PIL.Image")

    monkeypatch.setitem(sys.modules, "datasets", None)
    monkeypatch.setitem(sys.modules, "multiprocess", None)
    monkeypatch.setitem(sys.modules, "multiprocess.resource_tracker", None)

    buf = BytesIO()
    with Image.new("RGB", (32, 24), (10, 20, 30)) as source:
        source.save(buf, format="PNG")
    raw_bytes = buf.getvalue()
    with Image.open(BytesIO(raw_bytes)) as opened:
        expected_png = h20_assets.prepared_png(opened)
    expected_sha = hashlib.sha256(expected_png).hexdigest()

    dataset_dir = tmp_path / "gedit"
    dataset_dir.mkdir()
    arrow_path = dataset_dir / "data-00000-of-00001.arrow"
    table = pa.table(
        {
            "key": pa.array(["sample-key"], type=pa.string()),
            "input_image": pa.array(
                [{"bytes": raw_bytes, "path": "sample.png"}],
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
        }
    )
    with pa.OSFile(str(arrow_path), "wb") as sink, ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    (dataset_dir / "state.json").write_text(
        json.dumps({"_data_files": [{"filename": arrow_path.name}]})
    )

    pkg_root = tmp_path / "pkg"
    bundle_path = pkg_root / "assets/qwen/bundle.json"
    bundle_path.parent.mkdir(parents=True)
    bundle_path.write_text(
        json.dumps(
            {
                "cases": {
                    "calibration": [
                        {"dataset_index": 0, "key": "sample-key", "prepared_sha256": expected_sha}
                    ]
                }
            }
        )
    )
    manifest = {
        "kind": "track-h-single-gpu-v5",
        "files": {
            "assets/qwen/bundle.json": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
            "assets/qwen/inputs/sample.png": expected_sha,
        },
    }
    (pkg_root / "package_manifest.json").write_text(json.dumps(manifest))

    with h20_assets.prepared_assets(pkg_root, dataset_dir) as (assets_dir, identity):
        assert identity == {
            "origin": "GEdit-Bench",
            "path": str(dataset_dir.resolve()),
            "png_files": 1,
            "unique_images": 1,
        }
        rebuilt = assets_dir / "qwen/inputs/sample.png"
        assert rebuilt.is_file()
        assert hashlib.sha256(rebuilt.read_bytes()).hexdigest() == expected_sha


def test_model_verifiers_accept_huggingface_layout_without_configuration_json(tmp_path, monkeypatch):
    def write_file_sha(path, content):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return hashlib.sha256(content).hexdigest()

    # H1 (Qwen)
    qwen_pkg_root = tmp_path / "qwen_pkg"
    (qwen_pkg_root / "config").mkdir(parents=True)
    qwen_dir = tmp_path / "qwen_model"
    qwen_idx_sha = write_file_sha(qwen_dir / "model_index.json", b'{"_class_name":"QwenImageEditPipeline"}')
    qwen_tr_sha = write_file_sha(qwen_dir / "transformer/config.json", b'{"dim":64}')
    (qwen_pkg_root / "config/qwen_model.sha256").write_text(
        f"{'0' * 64}  ./configuration.json\n"
        f"{qwen_idx_sha}  ./model_index.json\n"
        f"{qwen_tr_sha}  ./transformer/config.json\n"
    )
    monkeypatch.setattr(run_stage, "ROOT", qwen_pkg_root)
    run_stage.verify_qwen_model_files(qwen_dir)
    (qwen_dir / "transformer/config.json").write_bytes(b'{"dim":128}')
    with pytest.raises(ValueError, match="transformer/config.json"):
        run_stage.verify_qwen_model_files(qwen_dir)

    # H2 (FLUX)
    flux_dir = tmp_path / "flux_model"
    flux_idx_sha = write_file_sha(flux_dir / "model_index.json", b'{"_class_name":"FluxKontextPipeline"}')
    flux_tr_sha = write_file_sha(flux_dir / "transformer/config.json", b'{"layers":19}')
    bundle = {
        "model_hashes": {
            "configuration.json": "0" * 64,
            "model_index.json": flux_idx_sha,
            "transformer/config.json": flux_tr_sha,
        }
    }
    verified_flux = flux_native.verify_model(flux_dir, bundle)
    assert "configuration.json" not in verified_flux
    assert set(verified_flux) == {"model_index.json", "transformer/config.json"}
    (flux_dir / "transformer/config.json").write_bytes(b'{"layers":0}')
    with pytest.raises(ValueError, match="transformer/config.json"):
        flux_native.verify_model(flux_dir, bundle)

    # H3 (LongCat)
    longcat_dir = tmp_path / "longcat_model"
    lc_idx_sha = write_file_sha(
        longcat_dir / "model_index.json", b'{"_class_name":"LongCatImageEditPipeline"}'
    )
    lc_tr_sha = write_file_sha(longcat_dir / "transformer/config.json", b'{"layers":10}')
    cohort = {
        "model": {
            "family": "LongCatImageEditPipeline",
            "files": {
                "configuration.json": "0" * 64,
                "config.json": "1" * 64,
                "model_index.json": lc_idx_sha,
                "transformer/config.json": lc_tr_sha,
            },
        }
    }
    longcat.verify_model(longcat_dir, cohort)
    (longcat_dir / "config.json").write_bytes(b"bad")
    with pytest.raises(ValueError, match="config.json"):
        longcat.verify_model(longcat_dir, cohort)
    (longcat_dir / "config.json").unlink()
    (longcat_dir / "transformer/config.json").write_bytes(b'{"layers":99}')
    with pytest.raises(ValueError, match="transformer/config.json"):
        longcat.verify_model(longcat_dir, cohort)
