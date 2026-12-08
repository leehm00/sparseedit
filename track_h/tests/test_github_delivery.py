# SPDX-License-Identifier: Apache-2.0
import hashlib
from io import BytesIO
import json
from pathlib import Path
import queue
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

    import torch

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)

    def fail_all_gather(*_args, **_kwargs):
        raise AssertionError("all_gather_object should not run when world_size == 1")

    monkeypatch.setattr(torch.distributed, "all_gather_object", fail_all_gather)
    assert proc._gather_rpc_rank_statuses({"ok": True}) == [{"ok": True}]


def test_multiproc_executor_result_pump_no_toctou_race(monkeypatch):
    source_dir = str(Path(__file__).resolve().parents[2] / "source")
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)

    from vllm_omni.diffusion.data import AsyncDiffusionOutput, AsyncOutputKind, DiffusionOutput
    from vllm_omni.diffusion.executor import multiproc_executor as me

    executor = object.__new__(me.MultiprocDiffusionExecutor)
    executor._futures_lock = threading.RLock()
    executor._output_futures = {}
    executor._completed_outputs = {}
    executor._batch_split_map = {}
    executor._rpc_futures = {}
    executor._sync_result_buffer = queue.Queue()
    executor._pump_stop = threading.Event()
    executor._is_failed = False

    timeouts = []
    messages = [
        AsyncDiffusionOutput(
            kind=AsyncOutputKind.OUTPUT_READY,
            async_output_id="aid-1",
            output=DiffusionOutput(output="ok"),
        )
    ]

    class FakeResultMQ:
        def dequeue(self, timeout=None):
            timeouts.append(timeout)
            if messages:
                return messages.pop(0)
            executor._pump_stop.set()
            raise TimeoutError

    executor._result_mq = FakeResultMQ()

    holder = {}
    registered = threading.Event()
    waiter_errors = []

    def waiter_worker():
        try:
            holder["fut"] = executor.wait_output_ready("aid-1")
        except BaseException as exc:  # pragma: no cover - defensive capture
            waiter_errors.append(exc)
        finally:
            registered.set()

    wait_thread = threading.Thread(target=waiter_worker)

    def racing_unpack(_output):
        # Force wait_output_ready() to run while unpack happens outside _futures_lock.
        wait_thread.start()
        assert registered.wait(timeout=2.0)

    monkeypatch.setattr(me, "unpack_diffusion_output_shm", racing_unpack)

    executor._result_pump()
    wait_thread.join(timeout=2.0)

    assert not waiter_errors
    assert all(t is not None and t <= 0.05 for t in timeouts)
    assert holder["fut"].result(timeout=2.0).output == "ok"
    assert "aid-1" not in executor._completed_outputs
    assert "aid-1" not in executor._output_futures


def test_qwen_session_output_check_enforces_hot_bit_exact_and_1lsb_cold_bound(tmp_path):
    import numpy as np
    from PIL import Image

    def write_case(arrays):
        root = tmp_path / "case"
        observed = {}
        for name, arr in arrays.items():
            out_path = root / name / "output.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr, mode="RGB").save(out_path)
            observed[name] = {"png_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest()}
        return root, observed

    base = np.full((16, 16, 3), 100, dtype=np.uint8)
    root, observed = write_case({"cold": base, "hot1": base, "hot2": base, "hot3": base})
    exact = run_stage._verify_qwen_session_outputs(root, observed)
    assert exact == {
        "hot_bit_exact": True,
        "cold_hot_exact_sha": True,
        "cold_hot_max_abs_diff": 0,
        "cold_hot_mean_abs_diff": 0.0,
        "cold_hot_nonzero_channels": 0,
    }

    cold_lsb = base.copy()
    cold_lsb[0, 0, :3] = 101
    cold_lsb[0, 1, 0] = 99
    root, observed = write_case({"cold": cold_lsb, "hot1": base, "hot2": base, "hot3": base})
    lsb = run_stage._verify_qwen_session_outputs(root, observed)
    assert lsb["hot_bit_exact"] is True
    assert lsb["cold_hot_exact_sha"] is False
    assert lsb["cold_hot_max_abs_diff"] == 1
    assert lsb["cold_hot_nonzero_channels"] == 4

    hot_drift = base.copy()
    hot_drift[0, 0, 0] = 101
    root, observed = write_case({"cold": base, "hot1": base, "hot2": hot_drift, "hot3": base})
    with pytest.raises(ValueError, match="hot graph reuse"):
        run_stage._verify_qwen_session_outputs(root, observed)

    cold_big = base.copy()
    cold_big[0, 0, 0] = 102
    root, observed = write_case({"cold": cold_big, "hot1": base, "hot2": base, "hot3": base})
    with pytest.raises(ValueError, match="max_abs_diff=2"):
        run_stage._verify_qwen_session_outputs(root, observed)


def test_failure_excerpt_skips_resource_tracker_warning_noise(tmp_path, monkeypatch):
    log_path = tmp_path / "H2-768.log"
    log_path.write_text(
        "Traceback (most recent call last):\n"
        "RuntimeError: Orchestrator initialization failed:\n"
        "/usr/lib/python3.12/multiprocessing/resource_tracker.py:224: UserWarning: "
        "resource_tracker: There appear to be 5 leaked shared_memory objects to clean up at shutdown\n"
        "warnings.warn('resource_tracker: There appear to be %d '\n"
    )
    excerpt, summary = run_track_h._failure_excerpt(log_path)
    assert "RuntimeError: Orchestrator initialization failed:" in excerpt
    assert summary == "RuntimeError: Orchestrator initialization failed:"

    _, tb_summary = run_track_h._failure_excerpt(
        log_path,
        {"traceback": "Traceback (most recent call last):\nValueError: boom\n"},
    )
    assert tb_summary == "ValueError: boom"
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    env = run_track_h._stage_env(tmp_path, "GPU-abc")
    assert env["TOKENIZERS_PARALLELISM"] == "false"
    assert env["PYTHONFAULTHANDLER"] == "1"
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
    assert run_track_h._stage_env(tmp_path, "GPU-abc")["OPENBLAS_NUM_THREADS"] == "4"


def test_h20_qwen_denoiser_session_bind_and_release_cleanup(monkeypatch):
    import torch
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source"))
    import qwen_session

    monkeypatch.setattr(qwen_session.QwenSparseDenoiser, "_transformer_call", lambda self, *a, **kw: "ok")

    def fake_cache():
        return SimpleNamespace(resets=0, reset_request=None)

    def bind_reset(cache):
        def _reset():
            cache.resets += 1

        cache.reset_request = _reset
        return cache

    # 1. Cold step-1 arena creation resets request branch caches once.
    denoiser = object.__new__(qwen_session.H20QwenDenoiser)
    denoiser.session = {}
    denoiser.eager_joint = False
    denoiser.arena = None
    denoiser.compact_templates = {"k": "v"}
    denoiser._graph_pool = "pool0"
    denoiser.graph_buffers = {"buf": 1}
    denoiser._joint_prediction = "pred"
    denoiser.conditions = {}
    denoiser.history = SimpleNamespace(velocities=[1, 2])
    pos_cache, neg_cache = bind_reset(fake_cache()), bind_reset(fake_cache())
    denoiser.branches = {
        "positive": SimpleNamespace(cache=pos_cache, pending="p"),
        "negative": SimpleNamespace(cache=neg_cache, pending="n"),
    }

    pos_mask = torch.ones((1, 4), dtype=torch.bool)
    neg_mask = torch.ones((1, 3), dtype=torch.bool)
    denoiser.step, denoiser.branch_order = -1, []
    assert denoiser._transformer_call(
        encoder_hidden_states=torch.zeros(1, 4, 2),
        encoder_hidden_states_mask=pos_mask,
    ) == "ok"
    denoiser.step, denoiser.branch_order = 0, ["positive"]
    assert denoiser._transformer_call(
        encoder_hidden_states=torch.zeros(1, 3, 2),
        encoder_hidden_states_mask=neg_mask,
    ) == "ok"
    denoiser.step, denoiser.branch_order = 0, []
    assert denoiser._transformer_call(
        encoder_hidden_states=torch.zeros(1, 4, 2),
        encoder_hidden_states_mask=pos_mask,
    ) == "ok"
    assert pos_cache.resets == 1 and neg_cache.resets == 1
    assert denoiser.arena is not None

    denoiser.release_context()
    assert denoiser.graph_buffers == {}
    assert denoiser._joint_prediction is None
    assert denoiser.conditions == {}
    assert denoiser.branches["positive"].pending is None
    assert denoiser.branches["negative"].pending is None
    assert denoiser.history.velocities == []
    assert pos_cache.resets == 2 and neg_cache.resets == 2
    assert set(denoiser.session) == {"arena", "templates", "pool"}

    # 2. Hot step-0 binds session arena/templates/pool and step-0 negative branch validates masks.
    denoiser.session["arena"]._calibrated.add(0)
    hot = object.__new__(qwen_session.H20QwenDenoiser)
    hot.session = denoiser.session
    hot.eager_joint = False
    hot.arena = None
    hot.compact_templates = {}
    hot._graph_pool = None
    hot.step, hot.branch_order = -1, []
    assert hot._transformer_call(
        encoder_hidden_states=torch.zeros(1, 4, 2),
        encoder_hidden_states_mask=pos_mask,
    ) == "ok"
    assert hot.arena is denoiser.session["arena"]
    assert hot.arena._calibrated == set()
    assert hot.compact_templates == {"k": "v"}
    assert hot._graph_pool == "pool0"

    hot.step, hot.branch_order = 0, ["positive"]
    assert hot._transformer_call(
        encoder_hidden_states=torch.zeros(1, 3, 2),
        encoder_hidden_states_mask=neg_mask,
    ) == "ok"

    hot.step, hot.branch_order = 0, ["positive"]
    with pytest.raises(ValueError, match="attention mask changed"):
        hot._transformer_call(
            encoder_hidden_states=torch.zeros(1, 3, 2),
            encoder_hidden_states_mask=torch.zeros((1, 3), dtype=torch.bool),
        )


def test_flux_acceleration_config_covers_all_h6_and_h7_modes():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source"))
    from vllm_omni.diffusion.models.flux.acceleration import FluxKontextAccelerationConfig
    import h6_ablations
    import h7_baselines

    def validate(method, opts):
        payload = dict(opts)
        payload.setdefault("flux_acceleration_method", method)
        return FluxKontextAccelerationConfig.from_extra_args(payload, num_inference_steps=28)

    for mode in h6_ablations.CUMULATIVE_MODES:
        assert validate("sparseedit", h6_ablations.cumulative_options(mode, 0.2, "")).method == "sparseedit"
    for mode in h6_ablations.LAYOUT_2X2_MODES:
        opts, _ = h6_ablations.layout_2x2_options(mode, 0.2, "")
        assert validate("sparseedit", opts).method == "sparseedit"
    for arm in h6_ablations.ROLE_REFRESH_ARMS:
        method, opts, _ = h6_ablations.role_refresh_options(arm, "")
        assert validate(method, opts).method == method
    for pol in ("singleton", "demand_cap2", "demand_cap3", "eager_prewarm"):
        assert validate("sparseedit", h6_ablations.multi_budget_options(pol, 0.2, "")).method == "sparseedit"

    for thr in h7_baselines.TEACACHE_THRESHOLDS:
        method, _, opts = h7_baselines.teacache_options(thr)
        assert validate(method, opts).method == "tea_cache"
    for r in h7_baselines.TOCA_RATIOS:
        method, opts = h7_baselines.toca_options(r)
        assert validate(method, opts).method == "toca"
    for r in h7_baselines.RAS_RATIOS:
        method, opts = h7_baselines.ras_cfg_options(r)
        cfg = validate(method, opts)
        assert cfg.method == "ras_cfg_compose" and cfg.cfg_ports_version == "serial_v1"
    for thr in h7_baselines.REGIONE_THRESHOLDS:
        method, opts = h7_baselines.regione_cfg_options(thr)
        cfg = validate(method, opts)
        assert cfg.method == "regione_cfg_isolated" and cfg.cfg_ports_version == "serial_v1"
    assert validate("sparseedit", h7_baselines.routing_options(460)).method == "sparseedit"
    for pol in h7_baselines.SELECTOR_POLICIES:
        assert validate("sparseedit", h7_baselines.selector_options(pol, 0.2)).method == "sparseedit"
    method, dense_opts = run_stage.flux_options(0.2, "dense_graph", None)
    assert method == "dense" and dense_opts["sparseedit_return_metadata"] is True


def test_qwen_online_serial_and_trajectory_modules_importable():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source"))
    import sparseedit_qwen_online_serial
    from track_h_qwen import qwen_trajectory

    assert sparseedit_qwen_online_serial.QwenOnlineSerialGraph.arithmetic == "unpadded_native_serial_graph"
    a = [{"action": "sparse", "indices": [1, 3]}, {"action": "full", "indices": []}]
    b = [{"action": "sparse", "indices": [1, 4]}, {"action": "full", "indices": []}]
    assert qwen_trajectory.policy_trace_equal(a, a) is True
    assert qwen_trajectory.policy_trace_equal(a, b) is False


def test_h7_connectivity_and_routing_helpers():
    import base64
    import numpy as np
    import h7_baselines

    mask = np.array(
        [
            [1, 1, 0, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [1, 0, 0, 0],
        ],
        dtype=bool,
    )
    # 4-connected components: {(0,0),(0,1),(1,1)}, {(1,3)}, {(2,2)}, {(3,0)} -> 4 components.
    assert h7_baselines.count_connected_components_2d(mask) == 4
    assert h7_baselines.count_connected_components_2d(np.zeros((4, 4), dtype=bool)) == 0
    try:
        from scipy import ndimage  # type: ignore
    except ImportError:
        ndimage = None
    if ndimage is not None:
        rng = np.random.default_rng(110)
        structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
        for _ in range(10):
            sample = rng.random((16, 16)) < 0.25
            assert h7_baselines.count_connected_components_2d(sample) == int(ndimage.label(sample, structure=structure)[1])

    # Bit-packed MSB decode matches protocol.py bitorder and indices decode.
    packed = bytes([0b11000100, 0b00001000])
    decoded_b64 = h7_baselines.decode_active_mask_2d(
        {"active_mask_b64": base64.b64encode(packed).decode(), "active_token_count": 4}, 4, 4
    )
    decoded_idx = h7_baselines.decode_active_mask_2d({"indices": [0, 1, 5, 12], "active_token_count": 4}, 4, 4)
    assert np.array_equal(decoded_b64, decoded_idx)

    summary = h7_baselines.compute_connectivity_summary(
        [
            {"selector": "forward", "budget_pct": 20, "step": 8, "case_tag": "a", "components": 10},
            {"selector": "forward", "budget_pct": 20, "step": 8, "case_tag": "b", "components": 20},
            {"selector": "forward", "budget_pct": 20, "step": 8, "case_tag": "c", "components": 30},
        ]
    )
    assert summary["per_step"][0]["median"] == 20.0
    assert summary["per_step"][0]["q1"] == 15.0
    assert summary["per_step"][0]["q3"] == 25.0
    assert summary["per_step"][0]["iqr"] == 10.0

    cases = [{"case_tag": f"c{i}"} for i in range(6)]
    assign = h7_baselines.deterministic_assignment(cases, aggressive_count=2)
    assert assign == h7_baselines.deterministic_assignment(cases, aggressive_count=2)
    assert sum(1 for v in assign.values() if v == 460) == 2
    assert sum(1 for v in assign.values() if v == 921) == 4
    assert h7_baselines.ratio_for_k(460, 2304) == pytest.approx(460 / 2304)

    ext = h7_baselines.external_baseline_stats(
        "regione_cfg_isolated",
        {
            "runtime_metadata": {
                "complete_request_peak_memory": {"max_memory_allocated": 123, "max_memory_reserved": 456},
                "diagnostics": [
                    {"execution": "full"},
                    {"execution": "local_compute"},
                    {"execution": "avd_reuse"},
                    {"execution": "avd_reuse"},
                ],
                "cfg_port_identity": {"port": "regione_cfg_isolated"},
            }
        },
    )
    assert ext["full_steps"] == 1 and ext["sparse_steps"] == 1 and ext["reuse_steps"] == 2
    assert ext["peak_allocated_bytes"] == 123


def test_qwen_sparse_preserves_shared_graph_pool_metadata_until_run_returns(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source"))
    from track_h_qwen.frozen.qwen_image import sparseedit_native_pipeline

    monkeypatch.setattr(run_stage, "check_no_foreign_cuda_process", lambda: None)
    img = Image.new("RGB", (8, 8))
    actions = ["full" if i in run_stage.FULL_STEPS else "sparse" for i in range(28)]

    class FakeTrace:
        active_count = 10
        generated_tokens = 50
        steps = [SimpleNamespace(action=a, indices=[] if a == "full" else [0]) for a in actions]

        def save(self, out_path):
            out_path.write_text("{}\n")

    class FakeDenoiser:
        def __init__(self, pipeline, config, *, mode, freeze_text, graph, joint_cfg, compact_attention="varlen"):
            self.pipeline = pipeline
            self.graph = graph
            self.joint_cfg = joint_cfg
            self.compact_attention = compact_attention
            self._graph_pool = ("pool", 1) if (graph and compact_attention == "varlen") else None
            self.step = 27
            self.branch_order = []
            self.released = False

        def release_context(self):
            self.released = True

        def run(self, **kwargs):
            # Diffusers runs VAE decode before QwenSparseDenoiser.run() builds metadata.
            assert self.pipeline.vae.decode("latents") == "decoded"
            assert self.released is True
            sparse_steps = actions.count("sparse")
            metadata = {
                "step_actions": actions,
                "joint_cfg": self.joint_cfg,
                "graph_requested": self.graph,
                "compact_attention": self.compact_attention,
                "shared_graph_pool": self._graph_pool is not None,
                "graph_replays": {"joint": sparse_steps} if self.graph else {},
                "capture_step_indices": [8] if self.graph else [],
                "device_events": [
                    {"name": f"step{i}:op", "milliseconds": 2.0 if i == 8 else 1.0}
                    for i in range(28)
                ],
                "native_request_wall_seconds": 0.1,
                "arithmetic": f"{self.compact_attention}_joint_cfg_b2",
                "reference_tokens": 50,
                "text_tokens": 10,
            }
            return SimpleNamespace(
                output=SimpleNamespace(images=[img]),
                trace=FakeTrace(),
                metadata=metadata,
            )

    monkeypatch.setattr(sparseedit_native_pipeline, "QwenSparseDenoiser", FakeDenoiser)

    empty_calls = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            synchronize=lambda: None,
            reset_peak_memory_stats=lambda: None,
            empty_cache=lambda: empty_calls.append(1),
            max_memory_allocated=lambda: 1234,
            max_memory_reserved=lambda: 5678,
        )
    )
    fake_pipeline = SimpleNamespace(vae=SimpleNamespace(decode=lambda *_a, **_kw: "decoded"))

    for arm, expected_attn, expected_pool in (
        ("varlen_joint_cfg_b2", "varlen", True),
        ("masked_joint_cfg_b2", "masked", False),
    ):
        case_dir = tmp_path / arm
        case_dir.mkdir(parents=True)
        _, timing, _ = run_stage.qwen_sparse(
            fake_torch, fake_pipeline, {}, img, "edit prompt", case_dir, 0.2, arm, None
        )
        assert timing["compact_attention"] == expected_attn
        assert timing["shared_graph_pool"] is expected_pool
        saved = json.loads((case_dir / "execution.json").read_text())
        assert saved["shared_graph_pool"] is expected_pool
    assert len(empty_calls) >= 4


def test_h6_and_h7_lazy_import_hygiene():
    import subprocess

    track_dir = str(Path(__file__).resolve().parents[1])
    script = (
        "import json, sys\n"
        f"sys.path.insert(0, {track_dir!r})\n"
        "import h6_ablations, h7_baselines\n"
        "print(json.dumps({m: (m in sys.modules) for m in ('numpy', 'scipy', 'torch')}))\n"
    )
    output = subprocess.check_output([sys.executable, "-c", script], text=True)
    assert json.loads(output) == {"numpy": False, "scipy": False, "torch": False}


def test_slimmed_option1_schedule_and_h4_single_rep_compatibility():
    import h7_baselines

    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import score_h20_v5

    assert h7_baselines.H7_SHARDS == ("teacache-toca-768", "ras-regione-768", "routing-768")
    cal = [{"source_pixel_sha256": f"cal{i}", "case_tag": f"c{i}"} for i in range(3)]
    ind = [{"source_pixel_sha256": f"ind{i}", "case_tag": f"i{i}"} for i in range(6)]
    test = [{"source_pixel_sha256": f"test{i}", "case_tag": f"t{i}"} for i in range(48)]
    cal_splits = h7_baselines._eval_splits(cal, ind, test, False)
    formal_splits = h7_baselines._eval_splits(cal, ind, test, True)
    assert [(name, len(grp)) for name, grp in cal_splits] == [("cal3", 3)]
    assert [(name, len(grp)) for name, grp in formal_splits] == [("cal3", 3), ("independent", 6)]

    # Verify H4 score_h20_v5 accepts 48-source x 1-rep online_heldout matrix cleanly.
    gpu = {"gpu_uuid": "GPU-calibration"}
    cal_rows = [
        dict(
            **gpu,
            source_id=f"cal{i}",
            ratio=budget / 100,
            budget_pct=budget,
            sparse_ms=100 + budget,
            dense_ms=250,
            outside_ms=150,
            reuse_ms=1,
            capture_dispatch_ms=0,
        )
        for budget in (10, 20, 35)
        for i in range(3)
    ]
    holdout_1rep = [
        dict(
            **gpu,
            source_id=f"test{i}",
            ratio=0.2,
            wall_ms=3967,
            dense_steps=9,
            sparse_steps=12,
            reuse_steps=7,
            graph_trial_steps=1,
            repetition=0,
        )
        for i in range(48)
    ]
    result = score_h20_v5.predict_group(cal_rows, holdout_1rep)
    assert result["status"] == "PASS"
    assert result["validation"]["mape_pct"] == pytest.approx(0)


def test_summarize_h20_run_covers_all_stages_and_psnr(tmp_path):
    import numpy as np
    from PIL import Image

    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import summarize_h20_run as summ

    run_dir = tmp_path / "full_run"
    (run_dir / "H1").mkdir(parents=True)
    (run_dir / "H2" / "shards" / "768" / "idle_prewarm" / "768").mkdir(parents=True)
    (run_dir / "H3").mkdir(parents=True)
    (run_dir / "H4").mkdir(parents=True)
    (run_dir / "H5" / "direct").mkdir(parents=True)
    (run_dir / "H6" / "shards" / "qwen-768").mkdir(parents=True)
    (run_dir / "H6" / "shards" / "flux-768").mkdir(parents=True)
    (run_dir / "H7" / "shards" / "routing-768").mkdir(parents=True)
    (run_dir / "H7" / "shards" / "teacache-toca-768").mkdir(parents=True)

    base = np.full((16, 16, 3), 120, dtype=np.uint8)
    diff1 = base.copy()
    diff1[0, 0, 0] = 121

    def save_png(rel_root: Path, rel: str, arr: np.ndarray) -> tuple[str, str]:
        target = rel_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGB").save(target)
        return rel, hashlib.sha256(target.read_bytes()).hexdigest()

    (run_dir / "report.json").write_text(json.dumps({
        "kind": "sparseedit-track-h-gpu-pool-v5",
        "status": "PASS",
        "started_utc": "2026-12-07T00:00:00+00:00",
        "finished_utc": "2026-12-07T00:10:00+00:00",
        "wall_seconds": 600.0,
        "plan": {"run_mode": "formal", "package_manifest_sha256": "abc123"},
        "devices": {"0": {"index": 0, "name": "NVIDIA H20", "total_mib": 97871, "driver": "550.0", "uuid": "GPU-0"}},
        "workloads": {"H1-768": {"status": "PASS", "physical_gpu_index": 0, "wall_seconds": 50.0}},
    }))

    p1d, h1d = save_png(run_dir / "H1", "768/dense.png", base)
    p1s, h1s = save_png(run_dir / "H1", "768/varlen.png", diff1)
    (run_dir / "H1" / "requests.json").write_text(json.dumps([
        dict(resolution=768, split="cal3", ratio=0.2, repetition=0, source_id="s0", case_tag="c0",
             arm="dense", request_wall_ms=1000.0, full_steps=28, sparse_steps=0, reuse_steps=0,
             dense_step_ms=30.0, peak_allocated_bytes=10 * (1024**3), peak_reserved_bytes=12 * (1024**3),
             png=p1d, png_sha256=h1d),
        dict(resolution=768, split="cal3", ratio=0.2, repetition=0, source_id="s0", case_tag="c0",
             arm="varlen_joint_cfg_b2", request_wall_ms=500.0, full_steps=9, sparse_steps=19, reuse_steps=0,
             dense_step_ms=30.0, sparse_step_ms=10.0, capture_wall_ms=20.0,
             peak_allocated_bytes=5 * (1024**3), peak_reserved_bytes=6 * (1024**3),
             png=p1s, png_sha256=h1s),
    ]))
    (run_dir / "H1" / "sessions.json").write_text(json.dumps([
        dict(resolution=768, case_tag="c0", cold_request_wall_ms=700.0, steady_request_wall_ms=480.0,
             capture_ms=120.0, r_star=3, measured_r_star=3,
             requests={"forced_eager": {"request_wall_ms": 600.0}},
             correctness={"hot_bit_exact": True, "cold_hot_max_abs_diff": 0})
    ]))

    p2d, h2d = save_png(run_dir / "H2", "768/dense.png", base)
    (run_dir / "H2" / "requests.json").write_text(json.dumps([
        dict(resolution=768, split="fixed_indep6", ratio=0.2, repetition=0, source_id="s1", case_tag="c1",
             arm="dense", request_wall_ms=800.0, full_steps=28, sparse_steps=0, reuse_steps=0,
             png=p2d, png_sha256=h2d),
    ]))
    (run_dir / "H2" / "sessions.json").write_text(json.dumps([
        dict(resolution=768, arm="online_pack", case_tag="c0", cold_request_wall_ms=500.0,
             steady_request_wall_ms=400.0, capture_ms=90.0,
             requests=[{"png_sha256": "aaa"}, {"png_sha256": "aaa"}])
    ]))
    (run_dir / "H2" / "shards" / "768" / "idle_prewarm" / "768" / "summary.json").write_text(json.dumps({
        "status": "PASS", "resolution": 768, "idle_window_s": 2,
        "rows": [{"request_wall_ms": 400.0, "next_prewarm_block_s": 0.0,
                  "prewarm": {"host_seconds": 0.5, "device_seconds": 0.4, "prepared_counts": [460]}}],
    }))

    (run_dir / "H3" / "requests.json").write_text(json.dumps([
        dict(resolution=1024, split="cal3", ratio=0.2, repetition=0, source_id="s2", case_tag="c2",
             arm="dense", request_wall_ms=900.0, full_steps=28, sparse_steps=0, reuse_steps=0, png_sha256="x")
    ]))
    (run_dir / "H4" / "prediction.json").write_text(json.dumps({
        "status": "PASS", "threshold_mape_pct": 5, "gpu_uuids": ["GPU-0"],
        "groups": {
            "flux_768:online_pack": {
                "status": "PASS",
                "calibration": {"alpha_ms": 5.0, "beta_ms": 12.0, "r_squared": 0.99,
                                "constants": {"dense_ms": 20.0, "outside_ms": 80.0, "reuse_ms": 1.0}},
                "validation": {"source_count": 48, "mape_pct": 1.8, "mape_ci95_pct": [1.5, 2.1],
                               "rmse_ms": 45.0, "rmse_ci95_ms": [35.0, 55.0]},
                "regimes": [{"budget_pct": 20, "h20_sparse_step_ms": 7.4,
                             "A40": {"arithmetic_intensity_flops_per_byte": 195.0, "regime": "bandwidth-coupled"},
                             "H20": {"arithmetic_intensity_flops_per_byte": 195.0, "regime": "compute-dominant"},
                             "crosses_ridge": True}],
            }
        },
    }))
    (run_dir / "H5" / "completion.json").write_text(json.dumps({"status": "PASS", "arms": {"direct": "PASS"}}))
    (run_dir / "H5" / "direct" / "metrics.csv").write_text(
        '"ID","Metric Name","Metric Unit","Metric Value"\n'
        '"0","dram__bytes_read.sum","byte","1,024"\n'
    )

    # Sharded H6 (fallback without top-level H6/requests.json)
    (run_dir / "H6" / "shards" / "qwen-768" / "trajectory_summary.json").write_text(json.dumps({
        "resolution": 768,
        "cases": [{"case_tag": "c0", "comparisons": {
            "varlen_graph": {"trace_equal": True, "first_divergence_step": None, "exact_png_sha": True, "request_wall_ms": 450.0}
        }}],
    }))
    (run_dir / "H6" / "shards" / "flux-768" / "multi_budget_12req.json").write_text(json.dumps({
        "resolution": 768,
        "policies": {"eager_prewarm": {"total_wall_ms": 3000.0, "total_captures": 3,
                                       "final_pool": {"hits": 9, "misses": 3, "evictions": 0, "unique_kv_bytes": 2 * (1024**3)}}},
    }))
    (run_dir / "H6" / "shards" / "flux-768" / "selector_microbench.json").write_text(json.dumps({
        "resolution": 768,
        "records": [{"resolution": 768, "budget_pct": 20, "endpoint": "full", "stage_backend": "triton",
                     "median_host_ms": 0.25, "median_stream_ms": 0.12, "incremental_peak_allocated_bytes": 1024**2}],
    }))

    # Sharded H7 TeaCache paired against H2 dense on (independent -> fixed_indep6, source_id="s1")
    p7t, h7t = save_png(run_dir / "H7" / "shards" / "teacache-toca-768", "768/tea.png", base)
    (run_dir / "H7" / "shards" / "teacache-toca-768" / "requests.json").write_text(json.dumps([
        dict(resolution=768, split="independent", ratio=0.2, repetition=0, source_id="s1", case_tag="c1",
             arm="tea_020", request_wall_ms=400.0, full_steps=18, sparse_steps=0, reuse_steps=10,
             png=p7t, png_sha256=h7t)
    ]))
    (run_dir / "H7" / "shards" / "routing-768" / "routing_summary.json").write_text(json.dumps({
        "k_mid": 690, "cal_aggressive_fraction": 0.333, "cal3_routed_ks": {"c0": 460},
    }))

    json_out = tmp_path / "summary.json"
    assert summ.main([str(run_dir), "--json-out", str(json_out), "--quiet"]) == 0
    md_text = (run_dir / "paper_summary.md").read_text(encoding="utf-8")
    for heading in (
        "## 1. Run Overview",
        "## 2. Main Speed, Memory & Paired Dense Quality",
        "## 3. Sessions & Idle Prewarm",
        "## 4. H4 Transfer & Roofline",
        "## 5. H6 Systems & Mechanism Ablations",
        "## 6. H7 External Baselines & Routing",
        "## 7. H5 Nsight Compute",
    ):
        assert heading in md_text
    assert "dram__bytes_read.sum" in md_text
    assert "1,024" not in md_text  # formatted numerically as 1024.00
    assert "varlen_joint_cfg_b2" in md_text
    assert "d<=1" in md_text  # H1 1-LSB PSNR reported
    assert "tea_020" in md_text and "1/1 exact" in md_text  # H7 paired with H2 dense

    # Partial run directory with only H1 shard succeeds cleanly
    partial = tmp_path / "partial_run"
    (partial / "H1" / "shards" / "768").mkdir(parents=True)
    (partial / "H1" / "shards" / "768" / "requests.json").write_text(json.dumps([
        dict(resolution=768, split="cal3", ratio=0.2, repetition=0, source_id="s0", case_tag="c0",
             arm="direct", request_wall_ms=750.0, full_steps=9, sparse_steps=19, reuse_steps=0)
    ]))
    assert summ.main([str(partial), "--no-write", "--quiet"]) == 0


def test_h8_plan_and_default_stages_unchanged():
    import subprocess

    repo_root = Path(__file__).resolve().parents[2]
    default_plan = json.loads(subprocess.check_output(
        ["bash", str(repo_root / "track_h/run_h20.sh"), "--dry-run"], text=True,
    ))
    assert list(default_plan["stages"]) == ["H1", "H2", "H3", "H4", "H6", "H7"]
    assert "H8" not in default_plan["stages"]

    h8_plan = json.loads(subprocess.check_output(
        ["bash", str(repo_root / "track_h/run_h20.sh"), "--stages", "H8", "--gpus", "0,1,2,3,4,5,6,7", "--dry-run"],
        text=True,
    ))
    assert list(h8_plan["stages"]) == ["H8"]
    assert [job["name"] for job in h8_plan["workloads"]] == [
        "H8-selector-a-768",
        "H8-selector-b-768",
        "H8-ext-heldout-768",
        "H8-routing-heldout-768",
        "H8-qwen-masked-1024",
        "H8-flux-warm-1536",
        "H8-qwen-masked-768",
        "H8-diag-flux-1024",
        "H8-diag-qwen-1024",
        "H8-diag-longcat-1024",
    ]


def test_h8_lazy_import_hygiene():
    import subprocess

    repo_root = Path(__file__).resolve().parents[2]
    profiler_path = str(repo_root / "source/vllm_omni/diffusion/models/flux/step_profiler.py")
    script = (
        "import importlib.util, json, sys\n"
        f"sys.path.insert(0, {str(repo_root / 'track_h')!r})\n"
        "import h8_hopper_followups\n"
        f"spec = importlib.util.spec_from_file_location('step_profiler_isolated', {profiler_path!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "print(json.dumps({m: (m in sys.modules) for m in ('numpy', 'scipy', 'torch')}))\n"
    )
    output = subprocess.check_output([sys.executable, "-c", script], text=True)
    assert json.loads(output) == {"numpy": False, "scipy": False, "torch": False}


def test_h8_options_and_qwen_masked_pool(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import torch
    from PIL import Image

    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "source"))
    from vllm_omni.diffusion.models.flux.acceleration import FluxKontextAccelerationConfig
    from vllm_omni.diffusion.models.flux import step_profiler
    import h8_hopper_followups
    import qwen_session

    for pol in (*h8_hopper_followups.SELECTOR_POLICIES_A, *h8_hopper_followups.SELECTOR_POLICIES_B):
        opts = h8_hopper_followups.selector_options_h8(pol, 0.2)
        payload = {**opts, "flux_acceleration_method": "sparseedit"}
        cfg = FluxKontextAccelerationConfig.from_extra_args(payload, num_inference_steps=28)
        assert cfg.method == "sparseedit"
        if pol == "blend_05":
            assert cfg.sparseedit_paper_mode == "constant"
            assert cfg.sparseedit_paper_constant_weight == pytest.approx(0.5)

    # Check step_profiler no-op when unset + kernel categorization + summary
    monkeypatch.delenv("SPARSEEDIT_PROFILE_STEP", raising=False)
    monkeypatch.delenv("SPARSEEDIT_PROFILE_DIR", raising=False)
    with step_profiler.flux_step_profiler_context(10, label="noop") as ctx:
        assert ctx is None
    assert step_profiler.categorize_cuda_kernel("cudnn_attn_fwd") == "attention"
    assert step_profiler.categorize_cuda_kernel("nvjet_tst_128x64") == "gemm_cublas"
    assert step_profiler.categorize_cuda_kernel("rms_norm_kernel") == "norm_rope_elemwise"
    assert step_profiler.categorize_cuda_kernel("CatArrayBatchedCopy") == "copy_scatter_gather"
    assert step_profiler.categorize_cuda_kernel("custom_my_op") == "other"
    fake_prof = SimpleNamespace(
        key_averages=lambda: [
            SimpleNamespace(
                key="cudnn_attn_fwd",
                device_type=torch.autograd.DeviceType.CUDA,
                self_device_time_total=2000.0,
                self_cpu_time_total=0.0,
                count=10,
            ),
            SimpleNamespace(
                key="nvjet_gemm",
                device_type=torch.autograd.DeviceType.CUDA,
                self_device_time_total=1000.0,
                self_cpu_time_total=0.0,
                count=20,
            ),
            SimpleNamespace(
                key="aten::mm",
                device_type=torch.autograd.DeviceType.CPU,
                self_device_time_total=0.0,
                self_cpu_time_total=500.0,
                count=20,
            ),
        ]
    )
    prof_sum = step_profiler.summarize_torch_profiler(fake_prof, top_k=5, label="unit", step=10)
    assert prof_sum["total_cuda_ms"] == pytest.approx(3.0)
    assert prof_sum["categories_ms"]["attention"] == pytest.approx(2.0)
    assert prof_sum["categories_ms"]["gemm_cublas"] == pytest.approx(1.0)
    assert prof_sum["total_cpu_ms"] == pytest.approx(0.5)

    # Verify H20QwenDenoiser propagates compact_attention="masked" and qwen_sparse enforces pool for online_kb_masked
    actions = ["full" if i in run_stage.FULL_STEPS else "sparse" for i in range(28)]

    class FakeTrace:
        active_count = 10
        generated_tokens = 50
        steps = [SimpleNamespace(action=a, indices=[] if a == "full" else [0]) for a in actions]

        def save(self, out_path):
            out_path.write_text("{}\n")

    class FakeH20Denoiser:
        def __init__(self, pipeline, config, *, variant, forced=None, session=None, compact_attention="varlen"):
            self.pipeline = pipeline
            self.graph = variant == "graph"
            self.joint_cfg = variant != "serial"
            self.compact_attention = compact_attention
            self._graph_pool = ("pool", 1) if self.graph else None
            self.step = 27
            self.branch_order = []

        def release_context(self):
            pass

        def run(self, **kwargs):
            self.pipeline.vae.decode("latents")
            sparse_steps = actions.count("sparse")
            return SimpleNamespace(
                output=SimpleNamespace(images=[Image.new("RGB", (8, 8))]),
                trace=FakeTrace(),
                metadata={
                    "step_actions": actions,
                    "joint_cfg": self.joint_cfg,
                    "graph_requested": self.graph,
                    "compact_attention": self.compact_attention,
                    "shared_graph_pool": self._graph_pool is not None,
                    "graph_replays": {"joint": sparse_steps} if self.graph else {},
                    "capture_step_indices": [8] if self.graph else [],
                    "device_events": [{"name": f"step{i}:op", "milliseconds": 1.0} for i in range(28)],
                    "native_request_wall_seconds": 0.1,
                    "arithmetic": f"{self.compact_attention}_joint_cfg_b2",
                    "reference_tokens": 50,
                    "text_tokens": 10,
                },
            )

    monkeypatch.setattr(qwen_session, "H20QwenDenoiser", FakeH20Denoiser)
    monkeypatch.setattr(run_stage, "check_no_foreign_cuda_process", lambda: None)
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            synchronize=lambda: None,
            reset_peak_memory_stats=lambda: None,
            empty_cache=lambda: None,
            max_memory_allocated=lambda: 100,
            max_memory_reserved=lambda: 200,
        )
    )
    fake_pipeline = SimpleNamespace(vae=SimpleNamespace(decode=lambda *_a, **_kw: "ok"))
    img = Image.new("RGB", (8, 8))
    for arm in ("online_kb_masked", "forced_graph_masked"):
        case_dir = tmp_path / arm
        case_dir.mkdir()
        _, timing, _ = run_stage.qwen_sparse(fake_torch, fake_pipeline, {}, img, "edit", case_dir, 0.2, arm, None)
        assert timing["compact_attention"] == "masked"
        assert timing["shared_graph_pool"] is True


def test_summarize_h20_run_h8_ref_run_ssim_jaccard_and_task_strat(tmp_path):
    import numpy as np
    from PIL import Image

    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import summarize_h20_run as summ

    ref_dir = tmp_path / "ref_run"
    h8_run = tmp_path / "h8_run"
    (ref_dir / "H1").mkdir(parents=True)
    (ref_dir / "H2").mkdir(parents=True)
    for shard in (
        "diag-qwen-1024", "diag-flux-1024", "diag-longcat-1024",
        "qwen-masked-768", "flux-warm-1536", "selector-a-768",
        "selector-b-768", "ext-heldout-768", "routing-heldout-768",
    ):
        (h8_run / "H8" / "shards" / shard).mkdir(parents=True)

    base = np.full((24, 24, 3), 120, dtype=np.uint8)
    pert = base.copy()
    pert[0:4, 0:4, 0] = 123

    def save_png(root: Path, rel: str, arr: np.ndarray) -> tuple[str, str]:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGB").save(p)
        return rel, hashlib.sha256(p.read_bytes()).hexdigest()

    # Reference H1 & H2 dense + online rows across 2 task types
    p_h1_d, h_h1_d = save_png(ref_dir / "H1", "768/dense_bg.png", base)
    p_h1_o, h_h1_o = save_png(ref_dir / "H1", "768/kb_bg.png", pert)
    (ref_dir / "H1" / "requests.json").write_text(json.dumps([
        dict(resolution=768, split="online_heldout", ratio=0.2, repetition=0, source_id="s_bg",
             case_tag="background_change_aaa", arm="dense", request_wall_ms=1000.0, full_steps=28,
             sparse_steps=0, reuse_steps=0, png=p_h1_d, png_sha256=h_h1_d),
        dict(resolution=768, split="online_heldout", ratio=0.2, repetition=0, source_id="s_bg",
             case_tag="background_change_aaa", arm="online_kb", request_wall_ms=400.0, full_steps=9,
             sparse_steps=19, reuse_steps=0, png=p_h1_o, png_sha256=h_h1_o),
    ]))

    p_h2_d1, h_h2_d1 = save_png(ref_dir / "H2", "768/dense_bg.png", base)
    p_h2_d2, h_h2_d2 = save_png(ref_dir / "H2", "768/dense_col.png", base)
    p_h2_o1, h_h2_o1 = save_png(ref_dir / "H2", "768/pad_bg.png", pert)
    (ref_dir / "H2" / "requests.json").write_text(json.dumps([
        dict(resolution=768, split="online_heldout", ratio=0.2, repetition=0, source_id="s_bg",
             case_tag="background_change_aaa", arm="dense", request_wall_ms=800.0, full_steps=28,
             sparse_steps=0, reuse_steps=0, png=p_h2_d1, png_sha256=h_h2_d1),
        dict(resolution=768, split="online_heldout", ratio=0.2, repetition=0, source_id="s_col",
             case_tag="color_alter_bbb", arm="dense", request_wall_ms=820.0, full_steps=28,
             sparse_steps=0, reuse_steps=0, png=p_h2_d2, png_sha256=h_h2_d2),
        dict(resolution=768, split="online_heldout", ratio=0.2, repetition=0, source_id="s_bg",
             case_tag="background_change_aaa", arm="online_pad64", request_wall_ms=300.0, full_steps=9,
             sparse_steps=11, reuse_steps=8, png=p_h2_o1, png_sha256=h_h2_o1),
    ]))

    # H8 Qwen masked with cal3 (9 rows) + online_heldout + sessions
    qm_dir = h8_run / "H8" / "shards" / "qwen-masked-768"
    qm_rows = []
    for b_pct in (10, 20, 35):
        for i in range(3):
            pq, hq = save_png(qm_dir, f"cal3/k{b_pct}/c{i}/output.png", pert)
            qm_rows.append(dict(
                resolution=768, split="cal3", ratio=b_pct / 100.0, effective_ratio=b_pct / 100.0,
                repetition=0, source_id=f"cal{i}", case_tag=f"cal_{i}", arm="masked_joint_cfg_b2",
                request_wall_ms=500.0 + b_pct, dense_step_ms=40.0, sparse_step_ms=10.0 + b_pct * 0.1,
                reuse_step_ms=0.0, request_overhead_ms=100.0, capture_trials=1, capture_wall_ms=20.0,
                full_steps=9, sparse_steps=19, reuse_steps=0, gpu_uuid="GPU-0", png=pq, png_sha256=hq,
            ))
    pq_h, hq_h = save_png(qm_dir, "heldout/output.png", pert)
    qm_rows.append(dict(
        resolution=768, split="online_heldout", ratio=0.2, effective_ratio=0.2, repetition=0,
        source_id="s_bg", case_tag="background_change_aaa", arm="online_kb_masked",
        request_wall_ms=380.0, dense_step_ms=40.0, sparse_step_ms=12.0, reuse_step_ms=0.0,
        request_overhead_ms=100.0, capture_trials=1, capture_wall_ms=20.0, full_steps=9, sparse_steps=19,
        reuse_steps=0, gpu_uuid="GPU-0", png=pq_h, png_sha256=hq_h,
    ))
    (qm_dir / "requests.json").write_text(json.dumps(qm_rows))
    (qm_dir / "sessions.json").write_text(json.dumps([
        dict(model="qwen", resolution=768, arm="online_kb_masked", case_tag="background_change_aaa",
             cold_request_wall_ms=450.0, steady_request_wall_ms=360.0, capture_ms=90.0,
             r_star=3, measured_r_star=2, requests={"forced_eager": {"request_wall_ms": 420.0}},
             correctness={"hot_bit_exact": True, "cold_hot_max_abs_diff": 0})
    ]))

    # E1 profiles + microbench + backend probe
    dq_dir = h8_run / "H8" / "shards" / "diag-qwen-1024"
    (dq_dir / "kernel_profiles.json").write_text(json.dumps({
        "resolution": 1024, "step": 10,
        "profiles": {"masked_joint_cfg_b2": {
            "total_cuda_ms": 10.0,
            "categories_ms": {"attention": 6.0, "gemm_cublas": 3.0, "norm_rope_elemwise": 0.5, "copy_scatter_gather": 0.5, "other": 0.0},
            "categories_pct": {"attention": 60.0, "gemm_cublas": 30.0, "norm_rope_elemwise": 5.0, "copy_scatter_gather": 5.0, "other": 0.0},
            "top_kernels": [{"name": "cudnn_attn_fwd", "category": "attention", "self_cuda_ms": 6.0, "pct_cuda": 60.0, "count": 60}],
        }},
    }))
    (dq_dir / "hopper_microbench.json").write_text(json.dumps({
        "environment": {"torch_version": "2.6", "cuda_version": "12.4", "cudnn_version": 90500, "device_name": "NVIDIA H20", "flash_packages": {}},
        "attention": [
            {"shape": "qwen_1024_masked", "backend": "CUDNN_ATTENTION", "mode": "eager", "status": "PASS", "median_ms": 1.2},
            {"shape": "qwen_1024_masked", "backend": "CUDNN_ATTENTION", "mode": "graph_side", "status": "PASS", "median_ms": 1.1},
        ],
        "qkv_gemm": [
            {"m": 819, "variant": "packed_9216", "mode": "eager", "median_ms": 0.15},
            {"m": 819, "variant": "packed_9216", "mode": "graph_side", "median_ms": 0.14},
        ],
    }))
    (h8_run / "H8" / "shards" / "diag-flux-1024" / "attention_backend_probe.json").write_text(json.dumps({
        "resolution": 1024,
        "probe": [{"backend": "TORCH_SDPA", "arm": "full", "status": "PASS", "wall_ms": 1500.0, "dense_step_ms": 40.0, "sparse_step_ms": 15.0, "png_sha256": "abc"}],
    }))
    (h8_run / "H8" / "shards" / "diag-longcat-1024" / "requests.json").write_text(json.dumps([
        dict(resolution=1024, split="diag_longcat", ratio=0.2, repetition=0, source_id="s_lc", case_tag="c_lc",
             arm="sparse_graph_sidestream", request_wall_ms=2200.0, full_steps=9, sparse_steps=19, reuse_steps=0,
             png="x.png", png_sha256="x")
    ]))

    # E3 FLUX 1536 warm replay
    w15_dir = h8_run / "H8" / "shards" / "flux-warm-1536"
    (w15_dir / "sessions.json").write_text(json.dumps([
        dict(model="flux", resolution=1536, arm="sparseedit_pad64", case_tag="c0",
             dense_request_wall_ms=3000.0, cold_request_wall_ms=1300.0, steady_request_wall_ms=1050.0,
             capture_ms=250.0, steady_speedup_vs_dense=2.86, r_star=2, measured_r_star=1, bit_exact=True)
    ]))

    # E4 Selector traces + 4-CC
    sa_dir = h8_run / "H8" / "shards" / "selector-a-768"
    sb_dir = h8_run / "H8" / "shards" / "selector-b-768"
    pf, hf = save_png(sa_dir, "heldout/forward/output.png", pert)
    (sa_dir / "heldout/forward/trace.json").write_text(json.dumps({"steps": [
        {"step": 8, "phase": "sparse", "indices": [0, 1, 2, 3]},
        {"step": 25, "phase": "sparse", "indices": [0, 1, 4, 5]},
    ]}))
    (sa_dir / "requests.json").write_text(json.dumps([
        dict(resolution=768, split="online_heldout", ratio=0.2, repetition=0, source_id="s_bg",
             case_tag="background_change_aaa", arm="forward", request_wall_ms=310.0,
             full_steps=9, sparse_steps=19, reuse_steps=0, png=pf, png_sha256=hf),
    ]))
    (sa_dir / "connectivity_per_step.json").write_text(json.dumps([
        {"selector": "forward", "budget_pct": 20, "step": 8, "case_tag": "background_change_aaa", "split": "online_heldout", "components": 12},
        {"selector": "forward", "budget_pct": 20, "step": 25, "case_tag": "background_change_aaa", "split": "online_heldout", "components": 80},
    ]))

    pr, hr = save_png(sb_dir, "heldout/random_110/output.png", pert)
    (sb_dir / "heldout/random_110/trace.json").write_text(json.dumps({"steps": [
        {"step": 8, "phase": "sparse", "indices": [0, 2, 6, 7]},
        {"step": 25, "phase": "sparse", "indices": [0, 1, 4, 5]},
    ]}))
    (sb_dir / "requests.json").write_text(json.dumps([
        dict(resolution=768, split="online_heldout", ratio=0.2, repetition=0, source_id="s_col",
             case_tag="color_alter_bbb", arm="random_110", request_wall_ms=320.0,
             full_steps=9, sparse_steps=19, reuse_steps=0, png=pr, png_sha256=hr),
        dict(resolution=768, split="online_heldout", ratio=0.2, repetition=0, source_id="s_bg",
             case_tag="background_change_aaa", arm="random_110", request_wall_ms=315.0,
             full_steps=9, sparse_steps=19, reuse_steps=0, png=pr, png_sha256=hr),
    ]))
    (sb_dir / "connectivity_per_step.json").write_text(json.dumps([
        {"selector": "random_110", "budget_pct": 20, "step": 8, "case_tag": "background_change_aaa", "split": "online_heldout", "components": 100},
    ]))

    # E5 ext-heldout + routing-heldout
    eh_dir = h8_run / "H8" / "shards" / "ext-heldout-768"
    pe, he = save_png(eh_dir, "heldout/tea_020/output.png", pert)
    (eh_dir / "requests.json").write_text(json.dumps([
        dict(resolution=768, split="online_heldout", ratio=0.2, repetition=0, source_id="s_bg",
             case_tag="background_change_aaa", arm="tea_020", request_wall_ms=520.0,
             full_steps=18, sparse_steps=0, reuse_steps=10, png=pe, png_sha256=he),
    ]))
    rh_dir = h8_run / "H8" / "shards" / "routing-heldout-768"
    (rh_dir / "routing_summary.json").write_text(json.dumps({
        "k_mid": 613, "cal3_routed_ks": {"cal_0": 921}, "heldout_routed_counts": {"460": 30, "921": 18},
    }))

    json_out = tmp_path / "h8_summary.json"
    assert summ.main([str(h8_run), "--ref-run", str(ref_dir), "--json-out", str(json_out), "--quiet"]) == 0
    md_text = (h8_run / "paper_summary.md").read_text(encoding="utf-8")
    for expected in (
        "## 8. H8 Hopper Diagnostics & Follow-ups",
        "### 8.1 E1 Step-10 Kernel Breakdown",
        "### 8.2 E2 Qwen Hopper-Native Masked",
        "H4 Transfer Check (Qwen Masked",
        "qwen_768:online_kb_masked",
        "### 8.3 E3 FLUX 1536px Warm Session Replay",
        "### 8.4 E4 Selector Ablations",
        "Active Mask Jaccard Overlap",
        "### 8.5 E5 External Baselines & Routing",
        "### 8.6 Per-Task-Type Stratified Breakdown",
        "background_change",
        "color_alter",
        "ssim=",
    ):
        assert expected in md_text, f"missing {expected!r} in paper_summary.md"
