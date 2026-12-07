# SPDX-License-Identifier: Apache-2.0
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import threading
import time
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
    lc_w_sha = write_file_sha(
        longcat_dir / "transformer/diffusion_pytorch_model.safetensors", b"weights"
    )
    lc_tok_sha = write_file_sha(
        longcat_dir / "text_processor/tokenizer.json", b'{"version":"1.0"}'
    )
    write_file_sha(longcat_dir / "text_processor/vocab.json", b'{"hello": 1}')
    cohort = {
        "model": {
            "family": "LongCatImageEditPipeline",
            "files": {
                "configuration.json": "0" * 64,
                "config.json": "1" * 64,
                "model_index.json": lc_idx_sha,
                "text_processor/vocab.json": "2" * 64,
                "text_processor/tokenizer.json": lc_tok_sha,
                "transformer/config.json": lc_tr_sha,
                "transformer/diffusion_pytorch_model.safetensors": lc_w_sha,
            },
        }
    }
    verified_lc = longcat.verify_model(longcat_dir, cohort)
    assert verified_lc["tokenizer_digest_differences"]["text_processor/vocab.json"]["expected"] == "2" * 64

    # Empty legacy BPE vocab.json is allowed when sibling tokenizer.json is valid.
    (longcat_dir / "text_processor/vocab.json").write_bytes(b"")
    verified_empty = longcat.verify_model(longcat_dir, cohort)
    assert verified_empty["tokenizer_digest_differences"]["text_processor/vocab.json"]["status"] == "empty"

    # Missing legacy BPE vocab.json is allowed when sibling tokenizer.json is valid.
    (longcat_dir / "text_processor/vocab.json").unlink()
    verified_missing = longcat.verify_model(longcat_dir, cohort)
    assert verified_missing["tokenizer_digest_differences"]["text_processor/vocab.json"]["status"] == "missing"

    # Missing/empty vocab.json fails when sibling tokenizer.json is missing.
    (longcat_dir / "text_processor/tokenizer.json").unlink()
    with pytest.raises(ValueError, match="sibling tokenizer.json is invalid"):
        longcat.verify_model(longcat_dir, cohort)
    (longcat_dir / "text_processor/tokenizer.json").write_bytes(b'{"version":"1.0"}')

    (longcat_dir / "text_processor/vocab.json").write_bytes(
        b"version https://git-lfs.github.com/spec/v1\n"
    )
    with pytest.raises(ValueError, match="vocab.json"):
        longcat.verify_model(longcat_dir, cohort)
    (longcat_dir / "text_processor/vocab.json").write_bytes(b'{"hello": 1}')
    (longcat_dir / "config.json").write_bytes(b"bad")
    with pytest.raises(ValueError, match="config.json"):
        longcat.verify_model(longcat_dir, cohort)
    (longcat_dir / "config.json").unlink()
    (longcat_dir / "transformer/diffusion_pytorch_model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="diffusion_pytorch_model.safetensors"):
        longcat.verify_model(longcat_dir, cohort)


def test_step_stats_keeps_total_sparse_count_while_excluding_capture_from_steady_ms():
    actions = ["full"] * 8 + ["sparse"] * 15 + ["full"] + ["sparse"] * 4
    values = [100.0 if i == 8 else 20.0 if action == "sparse" else 50.0 for i, action in enumerate(actions)]
    stats = run_stage.step_stats(actions, values, capture_steps={8})
    assert stats["full_steps"] == 9
    assert stats["sparse_steps"] == 19
    assert stats["reuse_steps"] == 0
    assert stats["full_steps"] + stats["sparse_steps"] + stats["reuse_steps"] == 28
    assert stats["sparse_step_ms"] == pytest.approx(20.0)


def test_transformers_5x_compatibility_for_qwen_and_longcat(tmp_path, monkeypatch):
    from track_h_qwen import native as qwen_native

    versions = {"diffusers": "0.38.0", "transformers": "5.15.0"}
    monkeypatch.setattr(qwen_native.metadata, "version", lambda pkg: versions[pkg])
    assert qwen_native.verify_qwen_abi_versions() == versions

    monkeypatch.setattr(
        qwen_native.metadata,
        "version",
        lambda pkg: {"diffusers": "0.38.0", "transformers": "4.57.0"}[pkg],
    )
    with pytest.raises(ValueError, match="Qwen native ABI"):
        qwen_native.verify_qwen_abi_versions()

    monkeypatch.setattr(
        qwen_native.metadata,
        "version",
        lambda pkg: {"diffusers": "0.37.0", "transformers": "5.15.0"}[pkg],
    )
    with pytest.raises(ValueError, match="Qwen native ABI"):
        qwen_native.verify_qwen_abi_versions()

    pkg_dir = tmp_path / "diffusers"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("")
    src_file = pkg_dir / "models/embeddings.py"
    src_file.parent.mkdir(parents=True)
    src_file.write_bytes(b"embeddings")
    src_hash = hashlib.sha256(b"embeddings").hexdigest()
    cohort = {
        "environment": {
            "versions": {"diffusers": "0.38.0", "torch": "2.11.0", "transformers": "5.5.3"},
            "source_hashes": {"models/embeddings.py": src_hash},
        }
    }
    monkeypatch.setattr(longcat, "find_spec", lambda _name: types.SimpleNamespace(origin=str(pkg_dir / "__init__.py")))
    env_versions = {"diffusers": "0.38.0", "torch": "2.11.0+cu129", "transformers": "5.15.0"}
    monkeypatch.setattr(longcat, "version", lambda name: env_versions[name])
    actual = longcat.verify_environment(cohort)
    assert actual["versions"]["transformers"] == "5.15.0"

    bad_diffusers = {"diffusers": "0.39.0", "torch": "2.11.0+cu129", "transformers": "5.15.0"}
    monkeypatch.setattr(longcat, "version", lambda name: bad_diffusers[name])
    with pytest.raises(ValueError, match="LongCat environment"):
        longcat.verify_environment(cohort)

    monkeypatch.setattr(longcat, "version", lambda name: env_versions[name])
    src_file.write_bytes(b"modified")
    with pytest.raises(ValueError, match="LongCat environment"):
        longcat.verify_environment(cohort)


def test_diffusion_worker_result_mq_lock_and_async_timeout(monkeypatch):
    source_dir = str(Path(__file__).resolve().parents[2] / "source")
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)

    from vllm_omni.diffusion import diffusion_engine as de
    from vllm_omni.diffusion.data import AsyncOutputKind, DiffusionOutput
    from vllm_omni.diffusion.worker import diffusion_worker as dw

    assert de._ASYNC_OUTPUT_TIMEOUT >= 300.0

    proc = object.__new__(dw.WorkerProc)
    proc.od_config = types.SimpleNamespace(step_execution=False)
    proc._result_mq_lock = threading.Lock()

    events = []

    class FakeResultMQ:
        def enqueue(self, payload):
            events.append(("mq", payload.kind, payload.async_output_id))

    class OrderCheckingQueue:
        def put(self, item):
            assert events == [("mq", AsyncOutputKind.COMPUTE_DONE, item[1])]
            events.append(("queue", item[1]))

    proc.result_mq = FakeResultMQ()
    proc._async_output_queue = OrderCheckingQueue()
    monkeypatch.setattr(dw.current_omni_platform, "record_device_event", lambda: None)

    proc._return_result(DiffusionOutput(output=None), rpc_id="rpc-1")
    assert [e[0] for e in events] == ["mq", "queue"]

    probe = threading.Lock()
    overlap = False
    delivered = []

    class ContentionCheckingMQ:
        def enqueue(self, payload):
            nonlocal overlap
            if not probe.acquire(blocking=False):
                overlap = True
                delivered.append(payload)
                return
            try:
                time.sleep(0.005)
                delivered.append(payload)
            finally:
                probe.release()

    proc.result_mq = ContentionCheckingMQ()

    def worker(worker_id):
        for step in range(4):
            proc._enqueue_result((worker_id, step))

    threads = [threading.Thread(target=worker, args=(idx,)) for idx in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not overlap
    assert len(delivered) == 24
