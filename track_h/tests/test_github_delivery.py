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


def test_checkout_allows_runtime_artifacts_and_hashes_manifest(tmp_path, monkeypatch, capsys):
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
    expected_sha = hashlib.sha256((tmp_path / "package_manifest.json").read_bytes()).hexdigest()
    assert run_track_h.inspect_package() == expected_sha

    (tmp_path / "README.md").write_text("changed")
    (tmp_path / "scripts" / "__pycache__").mkdir(parents=True)
    (tmp_path / "scripts" / "__pycache__" / "score_h20_v5.cpython-313.pyc").write_bytes(b"pyc")
    (tmp_path / "table1_clip_report").mkdir(parents=True)
    (tmp_path / "table1_clip_report" / "table1_clip_summary.md").write_text("# report\n")

    assert run_track_h.inspect_package() == expected_sha
    assert run_track_h.main(["--gpus", "0,1", "--stages", "H9", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["package_manifest_sha256"] == expected_sha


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
    fake_torch.cuda.graph_pool_handle = lambda: ("pool", 2)
    for arm in ("masked_joint_cfg_b2", "varlen_joint_cfg_b2"):
        target = tmp_path / f"paired_{arm}"
        target.mkdir()
        _, timing, _ = run_stage.qwen_sparse(
            fake_torch, fake_pipeline, {}, img, "edit prompt", target, .2, arm, FakeTrace(),
            paired_graph_pool=True,
        )
        assert timing["shared_graph_pool"]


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
    for i in range(3):
        qm_rows.append(dict(
            resolution=768, split="online_cal3", ratio=0.2, effective_ratio=0.2, repetition=0,
            source_id=f"cal{i}", case_tag=f"cal_{i}", arm="online_kb_masked",
            request_wall_ms=565.87, dense_step_ms=40.0, sparse_step_ms=12.0, reuse_step_ms=0.17,
            request_overhead_ms=100.0, capture_trials=1, capture_wall_ms=20.0,
            full_steps=9, sparse_steps=7, reuse_steps=12, gpu_uuid="GPU-0", png=pq_h, png_sha256=hq_h,
        ))
    for j in range(48):
        src_id = "s_bg" if j == 0 else f"s_extra_{j:02d}"
        c_tag = "background_change_aaa" if j == 0 else f"background_change_{j:03d}"
        qm_rows.append(dict(
            resolution=768, split="online_heldout", ratio=0.2, effective_ratio=0.2, repetition=0,
            source_id=src_id, case_tag=c_tag, arm="online_kb_masked",
            request_wall_ms=565.87, dense_step_ms=40.0, sparse_step_ms=12.0, reuse_step_ms=0.17,
            request_overhead_ms=100.0, capture_trials=1, capture_wall_ms=20.0, full_steps=9, sparse_steps=7,
            reuse_steps=12, gpu_uuid="GPU-0", png=pq_h, png_sha256=hq_h,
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

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    h4_q768 = payload["H8"]["E2_h4_masked"]["qwen_768:online_kb_masked"]
    assert h4_q768["status"] == "PASS"
    assert h4_q768["calibration"]["constants"]["reuse_ms"] == pytest.approx(0.17)
    qwen_strat_arms = {e["arm"] for e in payload["H8"]["E5_task_stratification"]["H8_Qwen_Masked"]}
    flux_strat_arms = {e["arm"] for e in payload["H8"]["E5_task_stratification"]["H8_FLUX_768"]}
    assert "online_kb_masked" in qwen_strat_arms
    assert "online_kb_masked" not in flux_strat_arms
    assert {"forward", "random_110", "tea_020", "online_pad64"} <= flux_strat_arms


def test_score_table1_clip_math_and_sha256_verification(tmp_path):
    import numpy as np

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import score_table1_clip_h20 as clip_t1

    # 1. All 48 cells present in TABLE1_TARGETS
    expected_cells = {
        (m, b, a)
        for m in clip_t1.MODELS
        for b in clip_t1.BENCHMARKS
        for a in clip_t1.METHODS
    }
    assert set(clip_t1.TABLE1_TARGETS) == expected_cells

    # 2. Normalization, cosine metrics, and deterministic seed-110 bootstrap
    scores = clip_t1.metric_scores([3.0, 4.0], [3.0, 4.0], [6.0, 8.0], [0.0, 5.0])
    assert scores["preservation"] == pytest.approx(1.0)
    assert scores["dense_fidelity"] == pytest.approx(1.0)
    assert scores["text_alignment"] == pytest.approx(0.8)

    b1 = clip_t1.bootstrap_mean([0.1, 0.2, 0.3, -0.05], resamples=500, seed=110)
    b2 = clip_t1.bootstrap_mean([0.1, 0.2, 0.3, -0.05], resamples=500, seed=110)
    assert b1 == b2
    assert b1["negative_cases"] == 1
    assert b1["CI95"][0] <= b1["mean"] <= b1["CI95"][1]

    # 3. verify_clip_model_dir checks architecture, preprocessor config, and SHA-256
    clip_dir = tmp_path / "clip-vit-base-patch32"
    clip_dir.mkdir()
    (clip_dir / "config.json").write_text(json.dumps({
        "model_type": "clip",
        "projection_dim": 512,
        "vision_config": {"patch_size": 32, "hidden_size": 768, "image_size": 224},
        "text_config": {"hidden_size": 512, "max_position_embeddings": 77},
    }))
    (clip_dir / "preprocessor_config.json").write_text(json.dumps(clip_t1.EXPECTED_PREPROCESSOR))
    for fn in ("tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "pytorch_model.bin"):
        (clip_dir / fn).write_bytes(b"stub")

    spec = clip_t1.verify_clip_model_dir(clip_dir)
    assert spec["ready"] is True
    assert spec["exact_frozen_match"] is False
    assert spec["matched_pinned_files"] == 0
    assert len(spec["mismatched_hashes"]) >= 7

    # Missing weights marks ready=False
    (clip_dir / "pytorch_model.bin").unlink()
    assert clip_t1.verify_clip_model_dir(clip_dir)["ready"] is False


def test_score_table1_clip_discovery_all_schemas(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import score_table1_clip_h20 as clip_t1

    def write_png(path: Path, rgb: tuple[int, int, int]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.full((16, 16, 3), rgb, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(path)
        return path

    data_root = tmp_path / "data"
    kontext_ds = tmp_path / "datasets/kontext-bench"
    (kontext_ds / "test/images").mkdir(parents=True)
    src_k0 = write_png(kontext_ds / "test/images/0000.png", (40, 40, 200))
    (kontext_ds / "test/metadata.jsonl").write_text(
        json.dumps({
            "file_name": "images/0000.png",
            "instruction": "Turn the sky bright orange at sunset",
            "category": "Instruction Editing - Global",
            "key": "global_0000_00",
            "image_idx": "0000",
            "prompt_idx": "00",
        }) + "\n"
    )

    # Schema B: FLUX GEdit sweep
    flux_g = data_root / "flux_kontext_gedit_broad"
    (flux_g / "shared/no_model").mkdir(parents=True)
    src_g0 = write_png(flux_g / "shared/no_model/source_images/background_change_0001.png", (30, 180, 30))
    (flux_g / "shared/no_model/cases.jsonl").write_text(json.dumps({
        "category_slug": "background_change",
        "case_tag": "background_change_0001",
        "key": "0001",
        "instruction": "Change background to snowy mountains",
        "image_path": str(src_g0),
    }) + "\n")
    fg_dense = write_png(flux_g / "runs/dense/default/dense/background_change/background_change_0001/output.png", (100, 120, 140))
    fg_se = write_png(flux_g / "runs/sparseedit/s1/sparseedit/background_change/background_change_0001/output.png", (105, 125, 145))
    (flux_g / "sweep_manifest.json").write_text(json.dumps({
        "configs": [
            {"config_id": "dense_default", "method": "dense", "variant_id": "default", "output_root": str(flux_g / "runs/dense/default")},
            {"config_id": "sparseedit_s1", "method": "sparseedit", "variant_id": "s1", "output_root": str(flux_g / "runs/sparseedit/s1")},
        ]
    }))
    (flux_g / "dense_pair_eval").mkdir()
    (flux_g / "dense_pair_eval/pair_metrics.csv").write_text(
        "config_id,method,variant_id,category,case_tag,dense_seconds,candidate_seconds,case_speedup,psnr,ssim,lpips,dense_path,candidate_path\n"
        f"sparseedit_s1,sparseedit,s1,background_change,background_change_0001,83.76,32.72,2.56,35.168,0.955,0.029,{fg_dense},{fg_se}\n"
    )
    (flux_g / "dense_pair_eval/config_summary.csv").write_text(
        "config_id,method,variant_id,mean_psnr,mean_ssim,mean_lpips,mean_candidate_seconds,total_speedup\n"
        "sparseedit_s1,sparseedit,s1,35.168,0.955,0.029,32.72,2.560\n"
    )

    # Schema C: FLUX Kontext SparseEdit replay
    flux_k = data_root / "flux_kontext_sparseedit_replay"
    (flux_k / "control").mkdir(parents=True)
    (flux_k / "control/cases.jsonl").write_text(json.dumps({
        "category_slug": "instruction_editing_global",
        "case_tag": "global_0000_00",
        "instruction": "Turn the sky bright orange at sunset",
    }) + "\n")
    fk_dense = write_png(flux_k / "runs/dense/instruction_editing_global/global_0000_00/output.png", (90, 110, 130))
    fk_grid = write_png(flux_k / "runs/grid/g1/instruction_editing_global/global_0000_00/output.png", (92, 112, 132))
    (flux_k / "metrics").mkdir()
    (flux_k / "metrics/pair_metrics.csv").write_text(
        "config_id,profile_id,case_tag,category_slug,source_key,dense_seconds,candidate_seconds,psnr,ssim,lpips,dense_path,candidate_path\n"
        f"g1,g1,global_0000_00,instruction_editing_global,0000,83.77,36.81,33.221,0.948,0.051,{fk_dense},{fk_grid}\n"
    )
    (flux_k / "offline_route_analysis/routes/structure_3_rank").mkdir(parents=True)
    (flux_k / "offline_route_analysis/routes/structure_3_rank/route_test_rows.csv").write_text(
        "profile_id,case_tag,category_slug,lpips,psnr,ssim,candidate_seconds,dense_seconds,candidate_path,dense_path\n"
        f"g1,global_0000_00,instruction_editing_global,0.051,33.221,0.948,36.81,83.77,{fk_grid},{fk_dense}\n"
    )

    # Schema A1: Qwen Kontext supported sweep
    qk_sup = data_root / "kontext_all_baselines_28step_full/qwen_cfgon"
    (qk_sup / "dense/no_model").mkdir(parents=True)
    (qk_sup / "dense/no_model/selected_cases.jsonl").write_text(json.dumps({
        "key": "global_0000_00",
        "category_slug": "instruction_editing_global",
        "instruction": "Turn the sky bright orange at sunset",
        "image_path": str(src_k0),
    }) + "\n")
    qk_d = write_png(qk_sup / "dense/baseline/instruction_editing_global/global_0000_00/baseline/baseline.png", (110, 80, 70))
    qk_tc = write_png(qk_sup / "teacache/tea_rel0p2/instruction_editing_global/global_0000_00/teacache/teacache.png", (114, 82, 72))
    (qk_sup / "summary").mkdir()
    (qk_sup / "summary/rows.csv").write_text(
        "method,config_id,category_slug,case_tag,lpips_vs_dense,psnr_vs_dense,ssim_vs_dense,e2e_time_sec,baseline_e2e_time_sec,baseline_image_path,final_image_path\n"
        f"dense,dense,instruction_editing_global,global_0000_00,0.0,inf,1.0,109.91,109.91,{qk_d},{qk_d}\n"
        f"teacache,tea_rel0p2,instruction_editing_global,global_0000_00,0.067,27.917,0.917,57.70,109.91,{qk_d},{qk_tc}\n"
    )

    # Schema A2: LongCat Kontext SparseEdit replay (selected_rows WITHOUT final_image_path!)
    lc_rep = data_root / "longcat_kontext_sparseedit_avd_28step_replay/cfg_on"
    (lc_rep / "shared_metric_baseline/no_model").mkdir(parents=True)
    (lc_rep / "shared_metric_baseline/no_model/selected_cases.jsonl").write_text(json.dumps({
        "key": "global_0000_00",
        "category_slug": "instruction_editing_global",
        "instruction": "Turn the sky bright orange at sunset",
    }) + "\n")
    lc_d = write_png(lc_rep / "shared_metric_baseline/frontier/ratio_1p0/instruction_editing_global/global_0000_00/baseline/baseline.png", (50, 90, 120))
    lc_se = write_png(lc_rep / "grid_noavd_f4/frontier/ratio_0p35/instruction_editing_global/global_0000_00/sparseedit/sparseedit.png", (54, 92, 122))
    (lc_rep / "offline_route_analysis_10ratio").mkdir()
    (lc_rep / "offline_route_analysis_10ratio/case_profile_rows.csv").write_text(
        "category_slug,case_tag,profile_id,variant_label,ratio,lpips_vs_baseline,psnr_vs_baseline,ssim_vs_baseline,time_sec,estimated_baseline_time_sec,baseline_image_path,final_image_path\n"
        f"instruction_editing_global,global_0000_00,grid_noavd_f4__sparseedit__ratio_0p35,grid_noavd_f4,0.35,0.050,30.342,0.933,26.91,49.16,{lc_d},{lc_se}\n"
    )
    (lc_rep / "full_dataset_replay/selected_rows").mkdir(parents=True)
    (lc_rep / "full_dataset_replay/full_replay_summary.csv").write_text(
        "policy,kind,case_count,mean_psnr,mean_ssim,mean_lpips,mean_time_sec,aggregate_speedup\n"
        "base__structure_3_rank,warmup_route,1,30.342,0.933,0.050,26.91,1.827\n"
    )
    (lc_rep / "full_dataset_replay/selected_rows/base__structure_3_rank.csv").write_text(
        "category_slug,case_tag,profile_id,ratio,variant_label,lpips_vs_baseline,psnr_vs_baseline,ssim_vs_baseline,time_sec,estimated_baseline_time_sec,baseline_image_path\n"
        f"instruction_editing_global,global_0000_00,grid_noavd_f4__sparseedit__ratio_0p35,0.35,grid_noavd_f4,0.050,30.342,0.933,26.91,49.16,{lc_d}\n"
    )

    # Schema A3: Qwen GEdit cache sweep
    qg = data_root / "gedit_cfg4_native_baselines_28_full"
    (qg / "no_model").mkdir(parents=True)
    (qg / "no_model/selected_cases.jsonl").write_text(json.dumps({
        "case_tag": "background_change_0001",
        "key": "0001",
        "category_slug": "background_change",
        "instruction": "Change background to snowy mountains",
        "image_path": str(src_g0),
    }) + "\n")
    qg_d = write_png(qg / "baseline/background_change_0001/baseline.png", (70, 70, 70))
    qg_re = write_png(qg / "regione/background_change_0001/regione.png", (73, 72, 71))
    (qg / "gedit_frontier_strategy_rows.csv").write_text(
        "strategy_name,config_id,category_slug,case_tag,lpips_vs_baseline,psnr_vs_baseline,ssim_vs_baseline,time_sec,estimated_baseline_time_sec,baseline_image_path,final_image_path\n"
        f"regione,refresh_12,background_change,background_change_0001,0.041,29.355,0.979,49.57,109.85,{qg_d},{qg_re}\n"
    )

    # Schema D: Track H v5 run
    th_run = tmp_path / "h20-v5-run"
    th_d = write_png(th_run / "H1/768/dense.png", (80, 100, 120))
    th_k = write_png(th_run / "H1/768/kb.png", (84, 102, 121))
    (th_run / "H1/requests.json").write_text(json.dumps([
        {
            "resolution": 768, "split": "online_heldout", "ratio": 0.2, "repetition": 0,
            "source_id": "src0", "case_tag": "background_change_0001", "arm": "dense",
            "instruction": "Change background to snowy mountains", "request_wall_ms": 1000.0,
            "png": "768/dense.png",
        },
        {
            "resolution": 768, "split": "online_heldout", "ratio": 0.2, "repetition": 0,
            "source_id": "src0", "case_tag": "background_change_0001", "arm": "online_kb",
            "instruction": "Change background to snowy mountains", "request_wall_ms": 400.0,
            "png": "768/kb.png",
        },
    ]))

    # 1. Test --discover mode (without requiring CLIP weights)
    out_disc = tmp_path / "out_disc"
    rc = clip_t1.main([
        "--discover",
        "--data-root", str(data_root),
        "--kontext-dataset", str(kontext_ds),
        "--gedit-dataset", str(tmp_path / "no_gedit"),
        "--clip-model", str(tmp_path / "no_clip"),
        "--output-dir", str(out_disc),
        "--quiet",
    ])
    assert rc == 0
    disc_json = json.loads((out_disc / "table1_clip_discovery.json").read_text())
    assert disc_json["matched_cells"]["FLUX.1 Kontext Dev|GEdit-Bench|SparseEdit"][0]["config_id"] == "sparseedit_s1"
    assert disc_json["matched_cells"]["FLUX.1 Kontext Dev|KontextBench|SparseEdit"][0]["config_id"] == "route__structure_3_rank"
    assert disc_json["matched_cells"]["Qwen-Image-Edit|KontextBench|TeaCache"][0]["config_id"] == "tea_rel0p2"
    assert disc_json["matched_cells"]["LongCat-Image-Edit|KontextBench|SparseEdit"][0]["config_id"] == "base__structure_3_rank"
    assert disc_json["matched_cells"]["Qwen-Image-Edit|GEdit-Bench|RegionE"][0]["config_id"] == "refresh_12"
    assert disc_json["matched_cells"]["Qwen-Image-Edit|GEdit-Bench|Dense"][0]["existing_candidate_pngs"] == 1

    # 2. Test full scoring with stubbed FrozenCLIPScorer
    fake_clip = tmp_path / "fake_clip"
    fake_clip.mkdir()
    monkeypatch.setattr(
        clip_t1,
        "discover_clip_model_dir",
        lambda explicit=None: ({"id": clip_t1.ENCODER_ID, "local_dir": str(fake_clip), "ready": True, "exact_frozen_match": True, "matched_pinned_files": 8, "total_pinned_files": 8, "mismatched_hashes": [], "weight_format": "pytorch_model.bin"}, [str(fake_clip)]),
    )

    class _FakeScorer:
        def __init__(self, spec, *, device="auto", batch_size=None, cpu_threads=4):
            self.device = "cpu"
            self.batch_size = 4
            self.identity = {
                "encoder_id": clip_t1.ENCODER_ID,
                "local_dir": str(fake_clip),
                "exact_frozen_match": True,
                "matched_pinned_files": 8,
                "total_pinned_files": 8,
                "mismatched_hashes": [],
                "weight_format": "pytorch_model.bin",
                "device": "cpu",
                "dtype": "float32",
                "attn_implementation": "eager",
                "allow_tf32": False,
                "processor_classes": {"image": "FakeImg", "text": "FakeTok"},
                "model_class": "FakeCLIP",
                "versions": {"torch": "2.x", "transformers": "5.x"},
            }

        def ensure_cached(self, cache, *, image_paths, in_memory_images, texts):
            for digest, p in image_paths.items():
                if digest in cache.images:
                    cache.image_hits += 1
                    continue
                cache.image_misses += 1
                arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64).mean(axis=(0, 1))
                vec = np.zeros(8, dtype=np.float64)
                vec[:3] = arr + 1.0
                cache.images[digest] = clip_t1.normalize_features(vec)
            for txt in set(texts):
                if txt in cache.texts:
                    cache.text_hits += 1
                    continue
                cache.text_misses += 1
                vec = np.zeros(8, dtype=np.float64)
                vec[:3] = np.array([100.0 + len(txt), 90.0, 80.0])
                cache.texts[txt] = (clip_t1.normalize_features(vec), len(txt.split()))

    monkeypatch.setattr(clip_t1, "FrozenCLIPScorer", _FakeScorer)

    out_score = tmp_path / "out_score"
    cache_dir = tmp_path / "emb_cache"
    rc = clip_t1.main([
        "--data-root", str(data_root),
        "--kontext-dataset", str(kontext_ds),
        "--track-h-run", str(th_run),
        "--gedit-dataset", str(tmp_path / "no_gedit"),
        "--cache-dir", str(cache_dir),
        "--output-dir", str(out_score),
        "--write-rows",
        "--quiet",
    ])
    assert rc == 0
    summary = json.loads((out_score / "table1_clip_summary.json").read_text())
    groups = summary["groups"]
    assert any(g["method"] == "SparseEdit" and g["benchmark"] == "GEdit-Bench" and g["n_pairs"] == 1 for g in groups)
    assert any(g["method"] == "SparseEdit" and g["benchmark"] == "KontextBench" and g["model"] == "LongCat-Image-Edit" and g["n_pairs"] == 1 for g in groups)
    assert any(g["schema"] == "track_h_v5" and "online_kb" in g["config_id"] and g["n_pairs"] == 1 for g in groups)
    dense_g = [g for g in groups if g["method"] == "Dense" and g["n_pairs"] > 0]
    assert dense_g and all(g["clip_d"]["mean"] == pytest.approx(1.0) for g in dense_g)
    sparse_g = [g for g in groups if g["method"] == "SparseEdit"]
    assert all(g["clip_i"] is not None and g["clip_t"] is not None and g["delta_clip_t_vs_dense"] is not None for g in sparse_g)
    assert (out_score / "table1_clip_rows.csv").is_file()
    md = (out_score / "table1_clip_summary.md").read_text()
    assert "## 3. Paper Table 1 Frozen CLIP Semantic Quality" in md
    assert "## 4. Track H v5 / H8 Frozen CLIP Summary" in md
    assert (cache_dir / "image_embeddings.npz").is_file()

    # Second run reuses persistent cache
    out_score2 = tmp_path / "out_score2"
    rc2 = clip_t1.main([
        "--data-root", str(data_root),
        "--kontext-dataset", str(kontext_ds),
        "--gedit-dataset", str(tmp_path / "no_gedit"),
        "--cache-dir", str(cache_dir),
        "--output-dir", str(out_score2),
        "--quiet",
    ])
    assert rc2 == 0
    summary2 = json.loads((out_score2 / "table1_clip_summary.json").read_text())
    assert summary2["cache_stats"]["image_hits"] > 0 and summary2["cache_stats"]["image_misses"] == 0


def test_score_table1_clip_missing_model_graceful_exit(tmp_path, capsys, monkeypatch):
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import score_table1_clip_h20 as clip_t1

    monkeypatch.setattr(clip_t1, "discover_clip_model_dir", lambda explicit=None: (None, ["/missing/clip"]))
    out_dir = tmp_path / "out_missing"
    rc = clip_t1.main([
        "--data-root", str(tmp_path / "empty_data"),
        "--output-dir", str(out_dir),
        "--quiet",
    ])
    assert rc == 2
    assert (out_dir / "table1_clip_discovery.md").is_file()
    err = capsys.readouterr().err
    assert "openai/clip-vit-base-patch32" in err
    assert "pytorch_model.bin" in err


def test_score_table1_clip_cache_backends_and_supported_frontier_fallback(tmp_path):
    import numpy as np
    from PIL import Image

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import score_table1_clip_h20 as clip_t1

    def write_png(path: Path, rgb: tuple[int, int, int]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.full((16, 16, 3), rgb, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(path)
        return path

    # 1. Debug name filters exact basenames smoke / dense_one_case while keeping normal names
    assert clip_t1._is_debug_name("smoke") is True
    assert clip_t1._is_debug_name("dense_one_case") is True
    assert clip_t1._is_debug_name("gedit_qwen_edit_cache_scan_cfgoff_small") is True
    assert clip_t1._is_debug_name("kontext_all_baselines_28step_full") is False

    data_root = tmp_path / "data"

    # 2. baseline_cache_backends_rows.csv with backend column under n28/baseline_cache_backend_accuracy/
    qg_backends = data_root / "gedit_28_baseline_methods_full"
    (qg_backends / "n28/baseline/no_model").mkdir(parents=True)
    (qg_backends / "n28/baseline/no_model/selected_cases.jsonl").write_text(json.dumps({
        "case_tag": "background_change_0001", "key": "0001", "category_slug": "background_change",
        "instruction": "Change background",
    }) + "\n")
    qb_dense = write_png(qg_backends / "n28/baseline/frontier/ratio_1p0/background_change/background_change_0001/baseline/baseline.png", (50, 50, 50))
    qb_cd = write_png(qg_backends / "n28/cachedit/res0p16/background_change_0001/cachedit.png", (52, 50, 50))
    qb_tc = write_png(qg_backends / "n28/teacache/rel0p30/background_change_0001/teacache.png", (53, 50, 50))
    qb_toca = write_png(qg_backends / "n28/toca/fr0p05/background_change_0001/toca.png", (54, 50, 50))
    (qg_backends / "n28/baseline_cache_backend_accuracy").mkdir(parents=True)
    (qg_backends / "n28/baseline_cache_backend_accuracy/baseline_cache_backends_rows.csv").write_text(
        "backend,case_tag,group_name,category_slug,baseline_time_sec,backend_time_sec,speedup_vs_baseline,backend_psnr,backend_ssim,backend_lpips,baseline_image_path,backend_image_path\n"
        f"cachedit,background_change_0001,res0p16,background_change,109.85,57.69,1.904,30.299,0.901,0.097,{qb_dense},{qb_cd}\n"
        f"teacache,background_change_0001,rel0p30,background_change,109.85,57.06,1.925,31.766,0.969,0.050,{qb_dense},{qb_tc}\n"
        f"toca_dit,background_change_0001,fr0p05,background_change,109.85,81.13,1.354,25.956,0.919,0.075,{qb_dense},{qb_toca}\n"
    )

    # 3. longcat_five_method_rows.csv with multiple distinct labels sharing the same profile
    lc_g = data_root / "longcat_gedit_remaining_baselines_28step_cfgon_current_broad_v1"
    (lc_g / "no_model").mkdir(parents=True)
    (lc_g / "no_model/selected_cases.jsonl").write_text(json.dumps({
        "case_tag": "background_change_0001", "category_slug": "background_change", "instruction": "Change background",
    }) + "\n")
    lc_gd = write_png(lc_g / "dense/background_change_0001/baseline.png", (60, 60, 60))
    lc_se_bad = write_png(lc_g / "spotedit/bad/spotedit.png", (80, 60, 60))
    lc_se_good = write_png(lc_g / "spotedit/good/spotedit.png", (62, 60, 60))
    (lc_g / "longcat_five_method_rows.csv").write_text(
        "method,label,case_id,strategy,profile,case_tag,category_slug,lpips_vs_dense,psnr_vs_dense,ssim_vs_dense,method_e2e_time_sec,baseline_e2e_time_sec,baseline_image_path,method_image_path\n"
        f"SpotEdit,spot_aggr,SpotEdit_spot_aggr,spotedit_paper,paper,background_change_0001,background_change,0.130,24.0,0.950,25.0,49.19,{lc_gd},{lc_se_bad}\n"
        f"SpotEdit,spot_target,SpotEdit_spot_target,spotedit_paper,paper,background_change_0001,background_change,0.056,28.712,0.984,32.23,49.19,{lc_gd},{lc_se_good}\n"
    )

    # 4. Direct frontier/ fallback under kontext_all_baselines_28step_full/longcat_cfgon (no summary/rows.csv)
    lc_k = data_root / "kontext_all_baselines_28step_full/longcat_cfgon"
    (lc_k / "dense/no_model").mkdir(parents=True)
    (lc_k / "dense/no_model/selected_cases.jsonl").write_text(json.dumps({
        "key": "global_0000_00", "category_slug": "instruction_editing_global", "instruction": "Turn sky orange",
    }) + "\n")
    write_png(lc_k / "dense/baseline/instruction_editing_global/global_0000_00/baseline/baseline.png", (70, 70, 70))
    write_png(lc_k / "cachedit/baseline/frontier/ratio_1p0/instruction_editing_global/global_0000_00/baseline/baseline.png", (71, 70, 70))
    write_png(lc_k / "teacache/baseline/rel0p15/frontier/ratio_1p0/instruction_editing_global/global_0000_00/baseline/baseline.png", (72, 70, 70))
    write_png(lc_k / "spotedit/default/frontier/ratio_1p0/instruction_editing_global/global_0000_00/spotedit_paper/spotedit_paper.png", (73, 70, 70))

    # 5. Bounded FLUX walk finds deep exhaustive sweep and skips smoke/
    flux_ex = data_root / "flux/results/flux-kontext/kontext/true_cfg_off/exhaustive"
    (flux_ex / "shared/no_model").mkdir(parents=True)
    (flux_ex / "shared/no_model/cases.jsonl").write_text(json.dumps({
        "category_slug": "instruction_editing_global", "case_tag": "global_0000_00", "instruction": "Turn sky orange",
    }) + "\n")
    fx_d = write_png(flux_ex / "runs/dense/default/dense/instruction_editing_global/global_0000_00/output.png", (80, 80, 80))
    fx_cd = write_png(flux_ex / "runs/cache_dit/r1/cache_dit/instruction_editing_global/global_0000_00/output.png", (81, 80, 80))
    (flux_ex / "sweep_manifest.json").write_text(json.dumps({
        "dataset_format": "kontext_jsonl",
        "configs": [
            {"config_id": "dense_default", "method": "dense", "variant_id": "default", "output_root": str(flux_ex / "runs/dense/default")},
            {"config_id": "cache_dit_r1", "method": "cache_dit", "variant_id": "r1", "output_root": str(flux_ex / "runs/cache_dit/r1")},
        ],
    }))
    flux_smoke = data_root / "flux/results/flux-kontext/gedit/true_cfg_off/smoke"
    flux_smoke.mkdir(parents=True)
    (flux_smoke / "sweep_manifest.json").write_text(json.dumps({"configs": []}))

    discovered = clip_t1.discover_run_directories(data_root, [])
    assert flux_ex.resolve() in discovered
    assert flux_smoke.resolve() not in discovered

    out_disc = tmp_path / "disc_out"
    rc = clip_t1.main([
        "--discover",
        "--data-root", str(data_root),
        "--clip-model", str(tmp_path / "no_clip"),
        "--output-dir", str(out_disc),
        "--quiet",
    ])
    assert rc == 0
    disc_json = json.loads((out_disc / "table1_clip_discovery.json").read_text())["matched_cells"]
    assert disc_json["Qwen-Image-Edit|GEdit-Bench|Cache-DiT"][0]["config_id"] == "n28/cachedit__res0p16"
    assert disc_json["Qwen-Image-Edit|GEdit-Bench|TeaCache"][0]["config_id"] == "n28/teacache__rel0p30"
    assert disc_json["Qwen-Image-Edit|GEdit-Bench|ToCa"][0]["config_id"] == "n28/toca_dit__fr0p05"
    assert disc_json["LongCat-Image-Edit|GEdit-Bench|SpotEdit"][0]["config_id"] == "spot_target"
    assert disc_json["LongCat-Image-Edit|KontextBench|Cache-DiT"][0]["existing_candidate_pngs"] == 1
    assert disc_json["LongCat-Image-Edit|KontextBench|TeaCache"][0]["existing_candidate_pngs"] == 1
    assert disc_json["LongCat-Image-Edit|KontextBench|SpotEdit"][0]["existing_candidate_pngs"] == 1
    assert disc_json["FLUX.1 Kontext Dev|KontextBench|Cache-DiT"][0]["config_id"] == "cache_dit_r1"
    md = (out_disc / "table1_clip_discovery.md").read_text()
    assert "## 5. Discovered Historical Run Directories" in md
    assert "Methods (#Configs)" in md
    assert "flux/results/flux-kontext/kontext/true_cfg_off/exhaustive" in md


def test_score_table1_clip_track_h_model_inference_and_cfg_degenerate_ranking(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import score_table1_clip_h20 as clip_t1

    def write_png(path: Path, rgb: tuple[int, int, int]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.full((16, 16, 3), rgb, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(path)
        return path

    data_root = tmp_path / "data"

    # 1. Track H + H8 nested under `flux/results/flux-kontext/sparseedit-track-h/...` (path contains "flux")
    ref_run = data_root / "flux/results/flux-kontext/sparseedit-track-h/h20-v5-ref"
    h8_run = data_root / "flux/results/flux-kontext/sparseedit-track-h/h20-v5-h8"
    q_ref = write_png(ref_run / "H1/768/dense_q.png", (40, 50, 60))
    f_ref = write_png(ref_run / "H2/768/dense_f.png", (70, 80, 90))
    l_ref = write_png(ref_run / "H3/1024/dense_l.png", (100, 110, 120))
    for st, res, png in (("H1", 768, "768/dense_q.png"), ("H2", 768, "768/dense_f.png"), ("H3", 1024, "1024/dense_l.png")):
        (ref_run / st / "requests.json").write_text(json.dumps([
            {
                "resolution": res, "split": "online_heldout", "ratio": 0.2, "repetition": 0,
                "source_id": "s0", "case_tag": "background_change_0001", "arm": "dense",
                "instruction": "Change background", "png": png,
            }
        ]))
    write_png(h8_run / "H8/shards/qwen-masked-768/heldout/out.png", (42, 50, 60))
    write_png(h8_run / "H8/shards/qwen-masked-768/cal3/dense.png", (40, 50, 60))
    write_png(h8_run / "H8/shards/selector-a-768/heldout/fwd.png", (72, 80, 90))
    write_png(h8_run / "H8/shards/diag-longcat-1024/diag/lc.png", (102, 110, 120))
    (h8_run / "H8/requests.json").write_text(json.dumps([
        {
            "resolution": 768, "split": "cal3", "ratio": 0.2, "repetition": 0,
            "source_id": "cal0", "case_tag": "background_change_cal0", "arm": "dense",
            "instruction": "Change background", "png": "shards/qwen-masked-768/cal3/dense.png",
        },
        {
            "resolution": 768, "split": "online_heldout", "ratio": 0.2, "repetition": 0,
            "source_id": "s0", "case_tag": "background_change_0001", "arm": "online_kb_masked",
            "instruction": "Change background", "png": "shards/qwen-masked-768/heldout/out.png",
        },
        {
            "resolution": 768, "split": "online_heldout", "ratio": 0.2, "repetition": 0,
            "source_id": "s0", "case_tag": "background_change_0001", "arm": "forward",
            "instruction": "Change background", "png": "shards/selector-a-768/heldout/fwd.png",
        },
        {
            "resolution": 1024, "split": "diag_longcat", "ratio": 0.2, "repetition": 0,
            "source_id": "s0", "case_tag": "background_change_0001", "arm": "sparse_graph_sidestream",
            "instruction": "Change background", "png": "shards/diag-longcat-1024/diag/lc.png",
        },
    ]))

    # Automatic discovery ignores sparseedit-track-h
    (ref_run / "H2/sweep_manifest.json").write_text(json.dumps({"configs": []}))
    auto_dirs = clip_t1.discover_run_directories(data_root, [])
    assert not any("sparseedit-track-h" in d.parts for d in auto_dirs)

    th_configs = clip_t1._parse_schema_d_track_h(
        h8_run, ref_run_dir=ref_run, assets_dir=tmp_path / "no_assets", gedit_dataset=None,
    )
    by_arm = {c.config_id.rsplit("|", 1)[-1]: c for c in th_configs}
    assert by_arm["online_kb_masked"].model == "Qwen-Image-Edit"
    assert by_arm["forward"].model == "FLUX.1 Kontext Dev"
    assert by_arm["sparse_graph_sidestream"].model == "LongCat-Image-Edit"
    assert by_arm["online_kb_masked"].load_rows()[0].dense_path == q_ref.resolve()
    assert by_arm["forward"].load_rows()[0].dense_path == f_ref.resolve()
    assert by_arm["sparse_graph_sidestream"].load_rows()[0].dense_path == l_ref.resolve()

    # 2. Degenerate dense-copy frontier penalty (rel0p05 == dense vs rel0p20 != dense) & --prefer-cfg cfg_on
    lc_on = data_root / "kontext_all_baselines_28step_full/longcat_cfgon"
    lc_off = data_root / "kontext_all_baselines_28step_full/longcat_cfgoff"
    for root_dir in (lc_on, lc_off):
        (root_dir / "dense/no_model").mkdir(parents=True)
        (root_dir / "dense/no_model/selected_cases.jsonl").write_text(json.dumps({
            "key": "global_0000_00", "category_slug": "instruction_editing_global", "instruction": "Turn sky orange",
        }) + "\n")
    write_png(lc_on / "dense/baseline/instruction_editing_global/global_0000_00/baseline/baseline.png", (70, 70, 70))
    write_png(lc_on / "teacache/rel0p05/frontier/ratio_1p0/instruction_editing_global/global_0000_00/baseline/baseline.png", (70, 70, 70))
    write_png(lc_on / "teacache/rel0p20/frontier/ratio_1p0/instruction_editing_global/global_0000_00/baseline/baseline.png", (75, 70, 70))
    write_png(lc_on / "regione/default/frontier/ratio_1p0/instruction_editing_global/global_0000_00/regione/regione.png", (74, 70, 70))
    write_png(lc_off / "dense/baseline/instruction_editing_global/global_0000_00/baseline/baseline.png", (80, 80, 80))
    write_png(lc_off / "regione/default/frontier/ratio_1p0/instruction_editing_global/global_0000_00/regione/regione.png", (84, 80, 80))

    disc_dirs = clip_t1.discover_run_directories(data_root, [])
    parsed = clip_t1.parse_all_configs(disc_dirs)
    matched_on = clip_t1.match_table1_candidates(parsed, top_k=2, prefer_cfg="cfg_on")
    tc_cands = matched_on[("LongCat-Image-Edit", "KontextBench", "TeaCache")]
    assert "rel0p20" in tc_cands[0].config_id
    assert "degenerate_dense_copy" in tc_cands[1].notes
    re_cands = matched_on[("LongCat-Image-Edit", "KontextBench", "RegionE")]
    assert re_cands[0].cfg_mode == "cfg_on"
    assert len(re_cands) == 2 and re_cands[1].cfg_mode == "cfg_off"

    # Verify CLI --discover --prefer-cfg cfg_on --top-k-per-cell 2 renders both ranks cleanly
    out_disc = tmp_path / "disc_cfgon"
    rc = clip_t1.main([
        "--discover",
        "--data-root", str(data_root),
        "--prefer-cfg", "cfg_on",
        "--top-k-per-cell", "2",
        "--clip-model", str(tmp_path / "no_clip"),
        "--output-dir", str(out_disc),
        "--quiet",
    ])
    assert rc == 0
    md_disc = (out_disc / "table1_clip_discovery.md").read_text()
    assert "#1: regione/default/frontier/ratio_1p0/regione" in md_disc
    assert "#2: regione/default/frontier/ratio_1p0/regione" in md_disc

    # Verify pure --track-h-run + --stage-filter + --split-filter + graceful missing-LPIPS warning
    fake_clip = tmp_path / "fake_clip_th"
    fake_clip.mkdir()
    monkeypatch.setattr(
        clip_t1,
        "discover_clip_model_dir",
        lambda explicit=None: ({
            "id": clip_t1.ENCODER_ID, "local_dir": str(fake_clip), "ready": True, "exact_frozen_match": True,
            "matched_pinned_files": 8, "total_pinned_files": 8, "mismatched_hashes": [], "weight_format": "pytorch_model.bin",
        }, [str(fake_clip)]),
    )

    class _FakeCLIPScorer:
        def __init__(self, spec, *, device="auto", batch_size=None, cpu_threads=4):
            self.device = "cpu"
            self.batch_size = 4
            self.identity = {
                "encoder_id": clip_t1.ENCODER_ID, "local_dir": str(fake_clip), "exact_frozen_match": True,
                "matched_pinned_files": 8, "total_pinned_files": 8, "mismatched_hashes": [],
                "weight_format": "pytorch_model.bin", "device": "cpu", "dtype": "float32",
                "attn_implementation": "eager", "allow_tf32": False,
                "processor_classes": {"image": "FakeImg", "text": "FakeTok"},
                "model_class": "FakeCLIP", "versions": {"torch": "2.x", "transformers": "5.x"},
            }

        def ensure_cached(self, cache, *, image_paths, in_memory_images, texts):
            for digest, p in image_paths.items():
                if digest not in cache.images:
                    cache.image_misses += 1
                    arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64).mean(axis=(0, 1))
                    vec = np.zeros(8, dtype=np.float64)
                    vec[:3] = arr + 1.0
                    cache.images[digest] = clip_t1.normalize_features(vec)
            for txt in set(texts):
                if txt not in cache.texts:
                    cache.text_misses += 1
                    vec = np.zeros(8, dtype=np.float64)
                    vec[:3] = np.array([100.0 + len(txt), 90.0, 80.0])
                    cache.texts[txt] = (clip_t1.normalize_features(vec), len(txt.split()))

    monkeypatch.setattr(clip_t1, "FrozenCLIPScorer", _FakeCLIPScorer)
    out_th = tmp_path / "out_th_only"
    rc_th = clip_t1.main([
        "--track-h-run", str(h8_run),
        "--track-h-ref-run", str(ref_run),
        "--stage-filter", "H8",
        "--split-filter", "online_heldout",
        "--compute-lpips",
        "--lpips-alex-weights", str(tmp_path / "missing_alex.pth"),
        "--gedit-dataset", str(tmp_path / "no_gedit"),
        "--kontext-dataset", str(tmp_path / "no_kontext"),
        "--output-dir", str(out_th),
        "--quiet",
    ])
    assert rc_th == 0
    md_th = (out_th / "table1_clip_summary.md").read_text()
    assert "## 2. Historical Paper Table 1 Disk Coverage" not in md_th
    assert "## 4. Track H v5 / H8 Frozen CLIP Summary" in md_th
    assert "| LPIPS↓ |" in md_th
    assert "## 6. Warnings" in md_th
    th_json = json.loads((out_th / "table1_clip_summary.json").read_text())
    assert th_json["lpips_status"].startswith("UNAVAILABLE_OFFLINE")
    th_models = {g["config_id"]: g["model"] for g in th_json["groups"]}
    assert th_models == {
        "H8|r768|online_heldout|k20|online_kb_masked": "Qwen-Image-Edit",
        "H8|r768|online_heldout|k20|forward": "FLUX.1 Kontext Dev",
    }


def test_score_table1_clip_offline_lpips_parity_and_fallback(tmp_path, monkeypatch):
    import importlib.util
    import numpy as np
    from PIL import Image

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import score_table1_clip_h20 as clip_t1

    # 1. Missing weights graceful discovery & error
    monkeypatch.delenv("TORCH_HOME", raising=False)
    missing_path = tmp_path / "missing_alexnet.pth"
    with pytest.raises(FileNotFoundError):
        clip_t1.OfflineLPIPSScorer(missing_path, device="cpu")
    p_found, searched = clip_t1.discover_lpips_alex_weights(missing_path)
    assert searched and searched[0] == str(missing_path)

    if importlib.util.find_spec("lpips") is None or importlib.util.find_spec("torchvision") is None:
        pytest.skip("lpips or torchvision unavailable in environment")
    if p_found is None:
        pytest.skip("alexnet-owt-7be5be79.pth not cached locally for offline LPIPS parity test")

    import lpips
    import torch

    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    rng = np.random.default_rng(7)
    arr_a = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    arr_b = np.clip(arr_a.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    Image.fromarray(arr_a, mode="RGB").save(img_a)
    Image.fromarray(arr_b, mode="RGB").save(img_b)

    offline = clip_t1.OfflineLPIPSScorer(p_found, device="cpu")
    assert offline.score_pair_paths(img_a, img_a) == 0.0
    val_off = offline.score_pair_paths(img_b, img_a)

    ref_net = lpips.LPIPS(net="alex", pretrained=True, verbose=False).eval()
    ta = torch.from_numpy(arr_a.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
    tb = torch.from_numpy(arr_b.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        val_ref = float(ref_net(tb, ta).item())
    assert val_off > 0.0
    assert abs(val_off - val_ref) < 1e-6


def test_calibrated_budget_controller_scaling_and_max_consecutive_reuse():
    from track_h_qwen.frozen.flux.paper_budget import TensorBudgetController as QwenBudget
    from vllm_omni.diffusion.models.flux.paper_budget import TensorBudgetController as FluxBudget
    from track_h_qwen.frozen.qwen_image.sparseedit_native_scheduler import QwenOnlinePolicy
    import torch

    assert QwenBudget is not None
    sigmas = [1.0 - i / 28.0 for i in range(29)]

    # Default controller metadata sha256 must remain unchanged & identical across both copies
    q_def = QwenBudget(sigmas)
    f_def = FluxBudget(sigmas)
    for step in range(8):
        lat = torch.ones(1, 16, 8)
        hist = [torch.ones(1, 16, 8), torch.ones(1, 16, 8)] if step >= 2 else []
        q_def.decide(step, lat, hist)
        f_def.decide(step, lat, hist)
    q_def.bind_profile("aggressive")
    f_def.bind_profile("aggressive")
    q_def.decide(8, torch.ones(1, 16, 8), [torch.ones(1, 16, 8)] * 2, score=0.005)
    f_def.decide(8, torch.ones(1, 16, 8), [torch.ones(1, 16, 8)] * 2, score=0.005)
    m_q = q_def.metadata()
    m_f = f_def.metadata()
    assert m_q["sha256"] == m_f["sha256"]
    assert "budget_scale" not in m_q
    assert "max_consecutive_reuse" not in m_q

    # Calibrated policy: half budget + max_consecutive_reuse=2 cap
    policy = QwenOnlinePolicy(sigmas, budget_scale=0.5, max_consecutive_reuse=2)
    ctrl = policy.controller
    for step in range(8):
        ctrl.decide(step, torch.ones(1, 16, 8), [])
    ctrl.bind_profile("aggressive")
    assert abs(ctrl.initial_budget - 0.010) < 1e-12

    lat = torch.ones(1, 16, 8)
    hist = [torch.ones(1, 16, 8), torch.ones(1, 16, 8)]
    d8 = ctrl.decide(8, lat, hist, score=0.0005)
    d9 = ctrl.decide(9, lat, hist, score=0.0005)
    d10 = ctrl.decide(10, lat, hist, score=0.0005)
    assert (d8.action, d9.action, d10.action) == ("reuse", "reuse", "sparse")
    assert d10.reason == "max_consecutive_reuse"
    m_cal = ctrl.metadata()
    assert m_cal["budget_scale"] == 0.5
    assert m_cal["max_consecutive_reuse"] == 2


def test_h9_registration_summary_and_clip_parsing(tmp_path):
    from PIL import Image
    import gpu_pool
    import h9_paper_closure as h9
    import run_track_h

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import summarize_h20_run as summ
    import score_table1_clip_h20 as clip_t1

    assert "H9" in run_track_h.STAGES
    assert "H9" not in run_track_h.DEFAULT_STAGES
    pool_jobs = gpu_pool.workloads({"H9": run_track_h.STAGES["H9"]}, False)
    assert [j["shard_key"] for j in pool_jobs] == [
        "ext-heldout-1024",
        "qwen-budget-1024",
        "longcat-budget-1024",
        "qwen-traj-masked-1024",
        "qwen-traj-masked-768",
        "longcat-warm-1024",
        "flux-pareto-1024",
        "selector-late-768",
        "flux-pareto-768",
    ]
    assert set(h9.H9_SHARDS) == {j["shard_key"] for j in pool_jobs}

    def _save_solid(p: Path, color: tuple[int, int, int]) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), color).save(p)

    ref_run = tmp_path / "ref_run"
    for st, res, arm, col in (
        ("H1", 1024, "dense", (10, 20, 30)),
        ("H1", 1024, "online_kb", (12, 20, 30)),
        ("H2", 768, "dense", (40, 50, 60)),
        ("H2", 768, "online_pad64", (42, 50, 60)),
        ("H2", 1024, "dense", (70, 80, 90)),
        ("H2", 1024, "online_pad64", (72, 80, 90)),
        ("H3", 1024, "dense", (100, 110, 120)),
        ("H3", 1024, "online_kb", (102, 110, 120)),
    ):
        png_rel = f"r{res}/{arm}/color_alter_001.png"
        _save_solid(ref_run / st / png_rel, col)
        row = {
            "case_tag": "color_alter_001",
            "source_id": "src_001",
            "instruction": "make the car blue",
            "resolution": res,
            "split": "online_heldout",
            "ratio": 0.2,
            "repetition": 0,
            "arm": arm,
            "png": png_rel,
            "request_wall_ms": 20000.0,
            "dense_step_ms": 1000.0,
            "sparse_step_ms": 300.0,
            "full_steps": 9 if arm != "dense" else 28,
            "sparse_steps": 8 if arm != "dense" else 0,
            "reuse_steps": 11 if arm != "dense" else 0,
        }
        req_file = ref_run / st / "requests.json"
        existing = json.loads(req_file.read_text()) if req_file.is_file() else []
        existing.append(row)
        req_file.parent.mkdir(parents=True, exist_ok=True)
        req_file.write_text(json.dumps(existing))

    h9_run = tmp_path / "h9_run"
    h9_specs = [
        ("longcat-budget-1024", 1024, "online_kb_b010", (101, 110, 120)),
        ("longcat-budget-1024", 1024, "online_kb_b010_m2", (100, 111, 120)),
        ("qwen-budget-1024", 1024, "online_kb_b010_masked", (11, 20, 30)),
        ("ext-heldout-1024", 1024, "regione_c004", (71, 80, 90)),
        ("flux-pareto-1024", 1024, "online_pad64_b010", (73, 80, 90)),
        ("flux-pareto-768", 768, "online_pad64_b005", (41, 50, 60)),
    ]
    all_h9_rows = []
    for shard_k, res, arm, col in h9_specs:
        rel_in_shard = f"{res}/{arm}/color_alter_001.png"
        _save_solid(h9_run / "H9" / "shards" / shard_k / rel_in_shard, col)
        row = {
            "case_tag": "color_alter_001",
            "source_id": "src_001",
            "instruction": "make the car blue",
            "resolution": res,
            "split": "online_heldout",
            "ratio": 0.04 if arm == "regione_c004" else 0.2,
            "repetition": 0,
            "arm": arm,
            "png": f"shards/{shard_k}/{rel_in_shard}",
            "request_wall_ms": 18000.0,
            "dense_step_ms": 1000.0,
            "sparse_step_ms": 280.0,
            "full_steps": 9,
            "sparse_steps": 12,
            "reuse_steps": 7,
        }
        sreq = h9_run / "H9" / "shards" / shard_k / "requests.json"
        slist = json.loads(sreq.read_text()) if sreq.is_file() else []
        slist.append({**row, "png": rel_in_shard})
        sreq.parent.mkdir(parents=True, exist_ok=True)
        sreq.write_text(json.dumps(slist))
        all_h9_rows.append(row)
    (h9_run / "H9" / "requests.json").write_text(json.dumps(all_h9_rows))

    md, payload = summ.summarize_run(h9_run, ref_run=ref_run, enable_psnr=True)
    assert "## 9. H9 Budget Calibration & 1024px Controlled Comparison" in md
    assert "### 9.1 LongCat 1024px Budget Calibration" in md
    assert "### 9.2 Qwen 1024px Masked Budget Calibration" in md
    assert "### 9.3 FLUX 1024px & 768px External Baselines & Pareto" in md
    assert "### 9.7 Per-Task-Type Stratified Breakdown" in md
    assert "online_kb_b010" in {r["arm"] for r in payload["H9"]["H9_longcat_budget"]}
    assert "online_kb_b010_masked" in {r["arm"] for r in payload["H9"]["H9_qwen_budget"]}
    assert "regione_c004" in {r["arm"] for r in payload["H9"]["H9_flux_baselines_pareto"]}

    parsed = clip_t1._parse_schema_d_track_h(
        h9_run,
        ref_run_dir=ref_run,
        assets_dir=tmp_path / "no_assets",
        gedit_dataset=None,
    )
    by_id = {c.config_id: c for c in parsed}
    assert by_id["H9|r1024|online_heldout|k20|online_kb_b010"].model == "LongCat-Image-Edit"
    assert by_id["H9|r1024|online_heldout|k20|online_kb_b010_masked"].model == "Qwen-Image-Edit"
    assert by_id["H9|r1024|online_heldout|k20|online_pad64_b010"].model == "FLUX.1 Kontext Dev"
    assert by_id["H9|r1024|online_heldout|k04|regione_c004"].model == "FLUX.1 Kontext Dev"
    lc_rows = by_id["H9|r1024|online_heldout|k20|online_kb_b010"].load_rows()
    assert lc_rows[0].dense_path == (ref_run / "H3/r1024/dense/color_alter_001.png").resolve()


def test_score_viescore_h20_protocol_discovery_cache_and_sharding(tmp_path, monkeypatch):
    import math
    from PIL import Image

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import score_viescore_h20 as vie

    # 1. Exact official prompt, dimension calculation, math, and strict parser (no random guesses)
    sc_p = vie.build_sc_prompt("Make the sky sunset orange")
    assert "Editing instruction: Make the sky sunset orange" in sc_p
    assert "output score = [score1, score2]" in sc_p
    assert "output score = [naturalness, artifacts]" in vie.build_pq_prompt()
    assert vie.calculate_dimensions(512 * 512, 1.0) == (512, 512, 512 * 512)
    assert vie.compute_viescore_metrics([8, 6], [9, 7]) == (6.0, 7.0, math.sqrt(42.0))

    assert vie.parse_viescore_output('||V^=^V||\n{"score": [9, 7], "reasoning": "ok"}\n||V^=^V||')["score"] == [9.0, 7.0]
    assert vie.parse_viescore_output('Sure:\n```json\n{"score": [8, 10], "reasoning": "good"}\n```')["score"] == [8.0, 10.0]
    assert vie.parse_viescore_output("[7, 8]")["score"] == [7.0, 8.0]
    assert vie.parse_viescore_output("This response has no score at all.") is None
    assert vie.parse_viescore_output('{"score": [12, 5]}') is None  # out of [0, 10]

    # 2. Offline Diffusers LongCat-Image-Edit/{text_encoder,tokenizer} VLM discovery
    lc_dir = tmp_path / "LongCat-Image-Edit"
    (lc_dir / "text_encoder").mkdir(parents=True)
    (lc_dir / "tokenizer").mkdir(parents=True)
    (lc_dir / "text_encoder" / "config.json").write_text(
        json.dumps({"model_type": "qwen2_5_vl", "architectures": ["Qwen2_5_VLForConditionalGeneration"], "hidden_size": 3584})
    )
    (lc_dir / "text_encoder" / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"lm_head.weight": "model-00005.safetensors"}})
    )
    (lc_dir / "tokenizer" / "preprocessor_config.json").write_text("{}")
    (lc_dir / "tokenizer" / "tokenizer_config.json").write_text("{}")
    spec, searched = vie.discover_vlm_model(lc_dir)
    assert spec is not None and spec["ready"] is True
    assert spec["model_dir"] == str((lc_dir / "text_encoder").resolve())
    assert spec["processor_dir"] == str((lc_dir / "tokenizer").resolve())
    assert spec["lm_head_present"] is True

    # 3. End-to-end 2-shard run + CPU aggregate-only merge with paired Dense bootstrap CI
    assets_dir = tmp_path / "assets"
    in_dir = assets_dir / "flux" / "inputs"
    in_dir.mkdir(parents=True)
    bundle_cases = []
    run_dir = tmp_path / "th_run"
    rows = []
    for idx, cat in enumerate(("color_alter", "style_change")):
        tag = f"{cat}_00{idx}"
        in_p = in_dir / f"src_{idx}.png"
        Image.new("RGB", (32, 32), (20 * (idx + 1), 30, 40)).save(in_p)
        bundle_cases.append({"case_tag": tag, "input_filename": in_p.name, "instruction": f"edit {cat}"})
        for arm, col in (("dense", (100 + idx * 10, 50, 50)), ("online_pad64", (200 + idx * 10, 50, 50))):
            out_p = run_dir / "H2" / "r768" / arm / f"{tag}.png"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), col).save(out_p)
            rows.append({
                "case_tag": tag,
                "source_id": f"src_{idx}",
                "instruction": f"edit {cat}",
                "resolution": 768,
                "split": "online_heldout",
                "ratio": 0.2,
                "repetition": 0,
                "arm": arm,
                "png": f"r768/{arm}/{tag}.png",
            })
    (assets_dir / "flux" / "bundle.json").write_text(json.dumps({"cases": {"test": bundle_cases}}))
    (run_dir / "H2" / "requests.json").write_text(json.dumps(rows))

    class _FakeVLMScorer:
        def __init__(self, v_spec, **_kw):
            self.vlm_spec = v_spec
            self.identity = {"backend": "fake", "dtype": "bfloat16"}
            self.calls = 0

        def score_pair(self, src_im, ed_im, instruction):
            self.calls += 1
            r = ed_im.convert("RGB").getpixel((0, 0))[0]
            sc = [9.0, 9.0] if r >= 180 else [8.0, 8.0]
            pq = [9.0, 9.0] if r >= 180 else [8.0, 8.0]
            return {
                "sc_scores": sc, "pq_scores": pq,
                "sc": min(sc), "pq": min(pq), "o": math.sqrt(min(sc) * min(pq)),
                "sc_raw": json.dumps({"score": sc}), "pq_raw": json.dumps({"score": pq}),
                "parse_error": False,
            }

    monkeypatch.setattr(vie, "OfflineQwen25VLScorer", _FakeVLMScorer)
    c0 = tmp_path / "shard0.jsonl"
    c1 = tmp_path / "shard1.jsonl"
    for s_idx, c_path in ((0, c0), (1, c1)):
        rc = vie.main([
            "--vlm-model", str(lc_dir),
            "--track-h-run", str(run_dir),
            "--assets-dir", str(assets_dir),
            "--gedit-dataset", str(tmp_path / "no_gedit"),
            "--kontext-dataset", str(tmp_path / "no_kontext"),
            "--shard-index", str(s_idx),
            "--num-shards", "2",
            "--cache-file", str(c_path),
            "--output-dir", str(tmp_path / f"out_s{s_idx}"),
            "--quiet",
        ])
        assert rc == 0

    agg_out = tmp_path / "agg_out"
    rc_agg = vie.main([
        "--track-h-run", str(run_dir),
        "--assets-dir", str(assets_dir),
        "--gedit-dataset", str(tmp_path / "no_gedit"),
        "--kontext-dataset", str(tmp_path / "no_kontext"),
        "--aggregate-only",
        "--merge-cache", str(c0),
        "--merge-cache", str(c1),
        "--per-task",
        "--write-rows",
        "--output-dir", str(agg_out),
        "--quiet",
    ])
    assert rc_agg == 0
    agg_json = json.loads((agg_out / "viescore_summary.json").read_text())
    by_arm = {g["config_id"]: g for g in agg_json["groups"]}
    dense_g = by_arm["H2|r768|online_heldout|k20|dense"]
    sparse_g = by_arm["H2|r768|online_heldout|k20|online_pad64"]
    assert (dense_g["n_scored"], dense_g["parse_errors"], dense_g["missing_cache"], dense_g["o"]["mean"]) == (2, 0, 0, 8.0)
    assert (sparse_g["n_scored"], sparse_g["parse_errors"], sparse_g["missing_cache"], sparse_g["o"]["mean"]) == (2, 0, 0, 9.0)
    assert abs(sparse_g["delta_o_vs_dense"]["mean"] - 1.0) < 1e-9
    assert sorted(sparse_g["per_task"].keys()) == ["color_alter", "style_change"]
    assert (agg_out / "viescore_rows.csv").is_file()
    viescore_md = (agg_out / "viescore_report.md").read_text(encoding="utf-8")
    assert "### Local (8 cats) vs Global (3 cats)" in viescore_md
    assert "### Per-Category Breakdown" in viescore_md

    # Partial cache (only shard 0) must surface missing_cache without misclassifying as parse_errors
    part_out = tmp_path / "part_out"
    assert vie.main([
        "--track-h-run", str(run_dir),
        "--assets-dir", str(assets_dir),
        "--gedit-dataset", str(tmp_path / "no_gedit"),
        "--kontext-dataset", str(tmp_path / "no_kontext"),
        "--aggregate-only",
        "--merge-cache", str(c0),
        "--output-dir", str(part_out),
        "--quiet",
    ]) == 0
    part_json = json.loads((part_out / "viescore_summary.json").read_text())
    assert sum(g["parse_errors"] for g in part_json["groups"]) == 0
    assert sum(g["missing_cache"] for g in part_json["groups"]) == 2






def test_h9_closure_shards_9_4_to_9_7_summary(tmp_path: Path) -> None:
    import json
    from PIL import Image
    import summarize_h20_run as summ

    ref_run = tmp_path / "ref"
    run_dir = tmp_path / "run"

    def _mk_png(path: Path, color: tuple[int, int, int]) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), color).save(path)
        return "0" * 64

    def _rec(
        stage_dir: Path,
        rel_png: str,
        *,
        model: str,
        res: int,
        split: str,
        ratio: float,
        arm: str,
        case_tag: str,
        wall: float,
        sparse_step: float,
        color: tuple[int, int, int] = (10, 20, 30),
    ) -> dict:
        _mk_png(stage_dir / rel_png, color)
        return {
            "model": model,
            "resolution": res,
            "split": split,
            "ratio": ratio,
            "repetition": 0,
            "arm": arm,
            "case_tag": case_tag,
            "source_id": case_tag,
            "request_wall_ms": wall,
            "sparse_step_ms": sparse_step,
            "capture_wall_ms": 0.0,
            "capture_trials": 0,
            "peak_allocated_bytes": 1024 ** 3,
            "png": rel_png,
            "png_sha256": f"{arm}_{case_tag}",
        }

    h1_ref = ref_run / "H1"
    h1_ref.mkdir(parents=True)
    (h1_ref / "requests.json").write_text(json.dumps([
        _rec(h1_ref, "r768/cal3/dense/color_alter_001.png", model="qwen", res=768, split="cal3", ratio=0.2, arm="dense", case_tag="color_alter_001", wall=10000.0, sparse_step=350.0),
        _rec(h1_ref, "r768/cal3/cpb1/color_alter_001.png", model="qwen", res=768, split="cal3", ratio=0.2, arm="cond_persist_b1", case_tag="color_alter_001", wall=8000.0, sparse_step=250.0),
        _rec(h1_ref, "r768/oh/dense/color_alter_001.png", model="qwen", res=768, split="online_heldout", ratio=0.2, arm="dense", case_tag="color_alter_001", wall=10000.0, sparse_step=350.0),
        _rec(h1_ref, "r768/oh/dense/style_change_001.png", model="qwen", res=768, split="online_heldout", ratio=0.2, arm="dense", case_tag="style_change_001", wall=10000.0, sparse_step=350.0),
    ]))
    h2_ref = ref_run / "H2"
    h2_ref.mkdir(parents=True)
    (h2_ref / "requests.json").write_text(json.dumps([
        _rec(h2_ref, "r768/oh/dense/color_alter_001.png", model="flux", res=768, split="online_heldout", ratio=0.2, arm="dense", case_tag="color_alter_001", wall=8000.0, sparse_step=280.0),
        _rec(h2_ref, "r768/oh/dense/style_change_001.png", model="flux", res=768, split="online_heldout", ratio=0.2, arm="dense", case_tag="style_change_001", wall=8000.0, sparse_step=280.0),
    ]))
    h3_ref = ref_run / "H3"
    h3_ref.mkdir(parents=True)
    (h3_ref / "requests.json").write_text(json.dumps([
        _rec(h3_ref, "r1024/oh/dense/color_alter_001.png", model="longcat", res=1024, split="online_heldout", ratio=0.2, arm="dense", case_tag="color_alter_001", wall=12000.0, sparse_step=400.0),
    ]))

    h9_dir = run_dir / "H9"
    h9_dir.mkdir(parents=True)
    (h9_dir / "requests.json").write_text(json.dumps([
        _rec(h9_dir, "qwen/fixed/color_alter_001.png", model="qwen", res=768, split="fixed_indep6", ratio=0.2, arm="masked_joint_cfg_b2", case_tag="color_alter_001", wall=4500.0, sparse_step=120.0),
        _rec(h9_dir, "flux/pareto/color_alter_001.png", model="flux", res=768, split="online_heldout", ratio=0.2, arm="regione_c004", case_tag="color_alter_001", wall=4100.0, sparse_step=112.0),
        _rec(h9_dir, "flux/pareto/style_change_001.png", model="flux", res=768, split="online_heldout", ratio=0.2, arm="regione_c004", case_tag="style_change_001", wall=4100.0, sparse_step=112.0),
        _rec(h9_dir, "flux/late/color_alter_001.png", model="flux", res=768, split="online_heldout", ratio=0.2, arm="late_random_110", case_tag="color_alter_001", wall=4000.0, sparse_step=110.0),
        _rec(h9_dir, "flux/late/style_change_001.png", model="flux", res=768, split="online_heldout", ratio=0.2, arm="late_random_110", case_tag="style_change_001", wall=4000.0, sparse_step=110.0),
        _rec(h9_dir, "longcat/warm/color_alter_001.png", model="longcat", res=1024, split="warm_longcat_session", ratio=0.2, arm="sparse_graph", case_tag="color_alter_001", wall=4200.0, sparse_step=115.0),
        _rec(h9_dir, "longcat/warm/dense/color_alter_001.png", model="longcat", res=1024, split="warm_longcat_session", ratio=0.2, arm="dense", case_tag="color_alter_001", wall=12000.0, sparse_step=400.0),
    ]))

    t_dir = h9_dir / "shards" / "qwen-traj-masked-1024"
    t_dir.mkdir(parents=True)
    (t_dir / "trajectory_masked.json").write_text(json.dumps({
        "resolution": 1024,
        "aggregate": {
            "b1_eager": {"n": 2, "mean_wall_ms": 9000.0, "mean_sparse_step_ms": 300.0},
            "masked_graph": {
                "n": 2, "trace_equal_count": 2, "exact_sha_count": 0,
                "mean_wall_ms": 4500.0, "mean_sparse_step_ms": 110.0, "mean_speedup_vs_b1_eager": 2.0,
            },
            "masked_graph_vs_terminal_b2": {"n": 2, "mean_sparse_step_speedup": 2.1, "mean_wall_speedup": 1.8},
        },
    }))

    s_dir = h9_dir / "shards" / "selector-late-768"
    s_dir.mkdir(parents=True)
    (s_dir / "connectivity_per_step.json").write_text(json.dumps([
        {"split": "online_heldout", "selector": "forward", "step": 10, "components": 12},
        {"split": "online_heldout", "selector": "late_random_110", "step": 20, "components": 48},
    ]))
    (s_dir / "score_stats.json").write_text(json.dumps({
        "resolution": 768,
        "late_random_start_step": 18,
        "groups": [
            {
                "split": "online_heldout", "arm": "late_random_110", "bucket": "step_8_17",
                "n": 10, "std_mean": 0.1234, "entropy_norm_mean": 0.9123,
                "topk_mass_mean": 0.3456, "boundary_margin_mean": 0.01234,
            }
        ],
    }))

    w_dir = h9_dir / "shards" / "longcat-warm-1024"
    w_dir.mkdir(parents=True)
    (w_dir / "sessions.json").write_text(json.dumps([{
        "model": "longcat",
        "resolution": 1024,
        "arm": "sparse_graph",
        "case_tag": "color_alter_001",
        "dense_request_wall_ms": 12000.0,
        "eager_request_wall_ms": 5800.0,
        "cold_request_wall_ms": 9500.0,
        "steady_request_wall_ms": 4200.0,
        "capture_ms": 5300.0,
        "steady_speedup_vs_dense": 2.86,
        "r_star": 2,
        "measured_r_star": 2,
        "bit_exact": True,
    }]))

    md, payload = summ.summarize_run(run_dir, ref_run=ref_run, enable_psnr=False)
    for heading in (
        "### 9.4 Qwen SM90 Fixed Cohort (indep6) & Dual-Lane Trajectory (768px & 1024px)",
        "### 9.5 FLUX 768px Late-Random Selector & Priority Score Concentration",
        "### 9.6 LongCat 1024px Warm Graph Session Replay",
        "### 9.7 Per-Task-Type Stratified Breakdown (GEdit-Bench 11 Categories)",
        "#### Local (8 cats) vs Global (3 cats) Rollup",
    ):
        assert heading in md
    for key in (
        "H9_qwen_fixed_indep6",
        "H9_qwen_trajectory_masked",
        "H9_selector_late",
        "H9_score_stats",
        "H9_longcat_warm_sessions",
        "H9_longcat_warm_requests",
        "H9_task_stratification",
    ):
        assert key in payload["H9"]


def test_longcat_warm_reset_and_flux_capture_step_exclusion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from types import SimpleNamespace
    import torch
    from PIL import Image
    import h2_runtime.flux_native as flux_native
    import run_stage
    from vllm_omni.diffusion.models.longcat_image.sparseedit_pipeline import LongCatSparseDenoiser
    from vllm_omni.diffusion.models.longcat_image.sparseedit_runtime import LongCatSparseEditConfig

    d = LongCatSparseDenoiser.__new__(LongCatSparseDenoiser)
    d.config = LongCatSparseEditConfig(ratio=0.2)
    d.mode = "ready"
    d.online = False
    d.step = 27
    d.capture_step_indices = {8}
    d.step_records = [{"step": 8}]
    d._current_step_timing = {"step": 8}
    d._flow_times = [0.9, 0.8]
    d._fixed_indices = torch.tensor([0, 1])
    d.online_policy = object()
    buf_sentinel = {"positive": object()}
    d.graph_buffers = buf_sentinel
    full_ids = torch.arange(6).reshape(2, 3)
    ids_ptr = full_ids.data_ptr()
    d.full_img_ids = full_ids
    cache_calls: list[str] = []

    class _DummyCache:
        def reset_request(self) -> None:
            cache_calls.append("reset")

    dummy_cache = _DummyCache()
    d.branches = {"positive": SimpleNamespace(cache=dummy_cache, cond=object())}
    d.reset_for_session_request()

    assert d.graph_buffers is buf_sentinel
    assert d.branches["positive"].cache is dummy_cache
    assert cache_calls == []
    assert d.full_img_ids.data_ptr() == ids_ptr
    assert d.step == -1
    assert d.capture_step_indices == set()
    assert d._flow_times is None
    assert d._fixed_indices is None
    assert d.online_policy is None

    d.mode = "inplace"
    d.reset_for_session_request()
    assert cache_calls == ["reset"]

    src_p = tmp_path / "src.png"
    Image.new("RGB", (32, 32), (1, 2, 3)).save(src_p)
    case = {"case_tag": "c1", "source_id": "c1", "input_path": str(src_p), "instruction": "edit"}

    stub_meta = {
        "complete_request_peak_memory": {"max_memory_allocated": 100, "max_memory_reserved": 200},
        "step_records": [
            (
                {"step": s, "phase": "full", "transformer_computed": True, "is_sparse_step": False}
                if (s < 8 or s == 23)
                else {"step": s, "phase": "sparse", "transformer_computed": True, "is_sparse_step": True, "indices": [0, 1]}
            )
            for s in range(28)
        ],
        "timing": {
            "step_forward_device_seconds": [
                0.05 if (s < 8 or s == 23) else (0.50 if s == 8 else 0.02)
                for s in range(28)
            ]
        },
        "run_config": {
            "graph": {
                "branches": {
                    "positive": {"warmup_trials": 2, "preparation_seconds": 0.24},
                    "negative": {"warmup_trials": 2, "preparation_seconds": 0.24},
                }
            }
        },
    }
    monkeypatch.setattr(
        flux_native,
        "run_native",
        lambda _w, _in, _inst, _side, _m, _opt, *, output: (
            Path(output).parent.mkdir(parents=True, exist_ok=True),
            Image.new("RGB", (32, 32), (4, 5, 6)).save(output),
            {"request_wall_seconds": 1.31, "runtime_metadata": stub_meta},
        )[-1],
    )
    out_cold = tmp_path / "cold"
    out_cold.mkdir()
    _w_c, st_cold, _m_c = run_stage.run_flux_case(
        None, out_cold, case, 768, 0.2, "sparseedit_pad64", None, check_batched_graph=False,
    )
    assert st_cold["capture_trials"] == 4
    assert st_cold["capture_wall_ms"] == pytest.approx(480.0)
    assert st_cold["sparse_step_ms"] == pytest.approx(20.0)

    stub_meta["timing"]["step_forward_device_seconds"] = [
        0.05 if (s < 8 or s == 23) else 0.02 for s in range(28)
    ]
    stub_meta["run_config"]["graph"]["branches"] = {
        "positive": {"warmup_trials": 0, "preparation_seconds": 0.0},
        "negative": {"warmup_trials": 0, "preparation_seconds": 0.0},
    }
    out_warm = tmp_path / "warm"
    out_warm.mkdir()
    _w_w, st_warm, _m_w = run_stage.run_flux_case(
        None, out_warm, case, 768, 0.2, "sparseedit_pad64", None, check_batched_graph=False,
    )
    assert st_warm["capture_trials"] == 0
    assert st_warm["capture_wall_ms"] == pytest.approx(0.0)
    assert st_warm["sparse_step_ms"] == pytest.approx(20.0)


def test_flux_late_random_and_priority_stats() -> None:
    import math
    import torch
    from vllm_omni.diffusion.models.flux.acceleration import FluxKontextAccelerationConfig
    import vllm_omni.diffusion.models.flux.paper_selector_runtime as psr

    cfg = FluxKontextAccelerationConfig(
        sparseedit_paper_mode="late_random",
        sparseedit_late_random_start_step=18,
    )
    cfg_fwd = FluxKontextAccelerationConfig(
        sparseedit_paper_mode="forward",
    )
    assert cfg.sparseedit_paper_mode == "late_random"
    assert cfg.sparseedit_late_random_start_step == 18
    assert psr._is_random_step(cfg, 17) is False
    assert psr._is_random_step(cfg, 18) is True
    assert psr._is_random_step(cfg_fwd, 18) is False
    assert psr._weight_for_step(cfg, step=10, flow_time=0.5, warmup_flow_time=0.9) == pytest.approx(
        psr._weight_for_step(cfg_fwd, step=10, flow_time=0.5, warmup_flow_time=0.9)
    )
    assert psr._weight_for_step(cfg, step=18, flow_time=0.5, warmup_flow_time=0.9) == pytest.approx(0.0)

    prio = torch.tensor([[1.0, 2.0, 5.0, 10.0]], dtype=torch.float32)
    active = torch.tensor([[2, 3]], dtype=torch.long)
    stats = psr._priority_distribution_stats(prio, active)
    assert set(stats) == {"std", "entropy_norm", "topk_mass", "boundary_margin"}
    assert all(math.isfinite(float(v)) for v in stats.values())
    assert stats["boundary_margin"] == pytest.approx(3.0)
    assert 0.0 <= stats["entropy_norm"] <= 1.0


def test_qwen_trajectory_masked_arms() -> None:
    from types import SimpleNamespace
    import torch
    import track_h_qwen.qwen_trajectory as qt
    from track_h_qwen.frozen.qwen_image.sparseedit_native_runtime import (
        QwenLayerKV,
        QwenSparseEditConfig,
        QwenSparseKVCache,
    )

    pipeline = SimpleNamespace(transformer=SimpleNamespace(transformer_blocks=[object(), object()]))
    cfg = QwenSparseEditConfig(ratio=0.2)
    for arm, exp_graph in (
        ("masked_eager", False),
        ("masked_graph", True),
        ("forced_masked_eager", False),
        ("forced_masked_graph", True),
        ("b1_decision_terminal_b2_masked", False),
    ):
        d = qt.TrajectoryDenoiser(pipeline, cfg, arm)
        assert d.compact_attention == "masked"
        assert d.graph is exp_graph

    d_term = qt.TrajectoryDenoiser(pipeline, cfg, "b1_decision_terminal_b2_masked")
    d_term._prompt_masks = {
        "positive": torch.tensor([True, True]),
        "negative": torch.tensor([True]),
    }
    d_term._prompt_lengths = {"positive": 2, "negative": 1}
    d_term.branches = {b: SimpleNamespace(cache=QwenSparseKVCache("direct")) for b in ("positive", "negative")}
    for layer in range(2):
        for b, txt_t in (("positive", 2), ("negative", 1)):
            k = torch.zeros((1, txt_t + 2, 4, 8), dtype=torch.bfloat16)
            v = torch.zeros((1, txt_t + 2, 4, 8), dtype=torch.bfloat16)
            d_term.branches[b].cache.layers[(b, layer)] = QwenLayerKV(
                key=k, value=v, image_tokens=2, generated_tokens=2, text_tokens=txt_t,
            )
    d_term._switch_to_joint()
    assert d_term.arena is not None
    assert d_term.arena.attention == "masked"
    assert d_term.joint_cfg is True


def test_ncu_step_targets_perm_skip_and_h5_rollup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import shutil
    import subprocess
    import sys
    from types import SimpleNamespace
    import ncu_step
    import run_track_h
    import summarize_h20_run as summ

    assert len(ncu_step.QWEN_NCU_TARGETS) == 6
    assert len(ncu_step.FLUX_NCU_TARGETS) == 3

    help_proc = subprocess.run(
        [sys.executable, str(Path(run_track_h.__file__).resolve()), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--flux-model" in help_proc.stdout

    flux_dir = tmp_path / "flux_m"
    flux_dir.mkdir()
    calls: list[list[str]] = []

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/local/cuda/bin/ncu")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, stdout=None, **_kw: (
            calls.append(list(cmd)),
            stdout.write("==ERROR== ERR_NVGPUCTRPERM: permission denied\n") if stdout else None,
            SimpleNamespace(returncode=1),
        )[-1],
    )
    out_ncu = tmp_path / "h5_out"
    status = ncu_step.run(tmp_path / "qwen_m", out_ncu, {"CUDA_VISIBLE_DEVICES": "GPU-0"}, flux_model=flux_dir)
    assert status == "SKIPPED"
    assert len(calls) == 1

    run_dir = tmp_path / "run_h5"
    arm_dir = run_dir / "H5" / "qwen_k20_masked_joint_cfg_b2"
    arm_dir.mkdir(parents=True)
    gib = 1024.0 ** 3
    (run_dir / "H5" / "completion.json").write_text(json.dumps({
        "status": "PASS",
        "arms": {"qwen_k20_masked_joint_cfg_b2": "PASS"},
    }))
    (arm_dir / "metrics.csv").write_text(
        '"ID","Metric Name","Metric Value"\n'
        f'"0","dram__bytes_read.sum","{2.0 * gib}"\n'
        f'"0","dram__bytes_write.sum","{1.0 * gib}"\n'
        '"0","sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed","42.50"\n'
        '"0","sm__cycles_active.avg.pct_of_peak_sustained_elapsed","71.25"\n',
        encoding="utf-8",
    )
    h5_data, h5_md = summ._summarize_h5(run_dir)
    assert h5_data["kernel_counts"]["qwen_k20_masked_joint_cfg_b2"] == 1
    assert "### 7.1 Hardware Counter Rollup (Step 10)" in h5_md
    assert "2.000" in h5_md
    assert "3.000" in h5_md
    assert "42.50" in h5_md


def test_clip_offline_ssim_exact_stratify_and_qwen_serial_parity(tmp_path: Path) -> None:
    import json
    from PIL import Image
    import score_table1_clip_h20 as sc

    p_a = tmp_path / "a.png"
    p_b = tmp_path / "b.png"
    p_c = tmp_path / "c.png"
    Image.new("RGB", (32, 32), (80, 90, 100)).save(p_a)
    Image.new("RGB", (32, 32), (80, 90, 100)).save(p_b)
    Image.new("RGB", (32, 32), (200, 30, 40)).save(p_c)

    ssim_eq, is_eq = sc._compute_pair_ssim_and_exact(p_a, p_b)
    assert (ssim_eq, is_eq) == (1.0, True)
    ssim_diff, is_diff = sc._compute_pair_ssim_and_exact(p_a, p_c)
    assert is_diff is False
    assert ssim_diff < 1.0

    sg = sc.ScoredGroup(
        label="H8|r768|online_heldout|k20|online_kb_masked",
        model="Qwen-Image-Edit",
        benchmark="GEdit-Bench",
        method="online_kb_masked",
        cfg_mode="track_h_v5",
        config_id="H8|r768|online_heldout|k20|online_kb_masked",
        schema="track_h_v5",
        run_dir=str(tmp_path),
        n_pairs=2,
        n_with_input=2,
        missing_output=0,
        missing_dense=0,
        missing_input=0,
        missing_text=0,
        truncated_texts=0,
        lpips=0.1,
        psnr=25.0,
        ssim=0.9,
        latency_s=4.0,
        speedup=2.0,
        clip_i={"mean": 0.89},
        clip_d={"mean": 0.98},
        clip_t={"mean": 0.25},
        delta_clip_t_vs_dense={"mean": -0.001, "CI95": [-0.002, 0.0]},
        delta_clip_i_vs_dense={"mean": -0.002, "CI95": [-0.003, 0.0]},
        exact_images=0,
        per_case_rows=[
            {"category": "color_alter", "lpips": 0.08, "ssim": 0.92, "clip_d": 0.99, "clip_t": 0.25, "dense_clip_t": 0.251},
            {"category": "style_change", "lpips": 0.12, "ssim": 0.88, "clip_d": 0.97, "clip_t": 0.25, "dense_clip_t": 0.251},
        ],
    )
    strat = sc.compute_track_h_task_stratification([sg])
    assert any(r["scope"] == "regime" and r["bucket"] == "Local (8 cats)" for r in strat)
    assert any(r["scope"] == "regime" and r["bucket"] == "Global (3 cats)" for r in strat)
    assert any(r["scope"] == "category" and r["bucket"] == "style_change" for r in strat)

    m_dir = tmp_path / "masked" / "case1"
    s_dir = tmp_path / "serial" / "case1"
    m_dir.mkdir(parents=True)
    s_dir.mkdir(parents=True)
    m_png, s_png = m_dir / "output.png", s_dir / "output.png"
    Image.new("RGB", (32, 32), (80, 90, 100)).save(m_png)
    Image.new("RGB", (32, 32), (82, 90, 100)).save(s_png)
    (m_dir / "trace.json").write_text(json.dumps({"steps": [{"step": i, "indices": [0, 1]} for i in range(15)]}))
    (s_dir / "trace.json").write_text(json.dumps({
        "steps": [{"step": i, "indices": [0, 2] if i == 12 else [0, 1]} for i in range(15)],
    }))

    cfg_m = sc.CandidateConfig(
        schema="track_h_v5", run_dir=tmp_path, model="Qwen-Image-Edit", benchmark="GEdit-Bench",
        method="online_kb_masked", cfg_mode="track_h_v5", config_id="H8|r768|online_heldout|k20|online_kb_masked",
        row_loader=lambda: [sc.CandidateRow(case_tag="case1", category="color_alter", output_path=m_png, dense_path=None, source_id="case1")],
    )
    cfg_s = sc.CandidateConfig(
        schema="track_h_v5", run_dir=tmp_path, model="Qwen-Image-Edit", benchmark="GEdit-Bench",
        method="online_serial", cfg_mode="track_h_v5", config_id="H1|r768|online_heldout|k20|online_serial",
        row_loader=lambda: [sc.CandidateRow(case_tag="case1", category="color_alter", output_path=s_png, dense_path=None, source_id="case1")],
    )
    parity = sc.compute_qwen_masked_vs_serial_parity([cfg_m, cfg_s], scored_groups=[], lpips_scorer=None)
    assert len(parity) == 1
    assert parity[0]["trace_checked"] == 1
    assert parity[0]["trace_diverged"] == 1
    assert parity[0]["first_div_step_median"] == 12
    assert parity[0]["exact_n"] == 0
    assert 0.0 <= parity[0]["ssim_vs_serial"] <= 1.0

    md = sc.render_markdown_report(
        discover_only=False, data_root=tmp_path, clip_spec=None, searched_clip_paths=[],
        scorer_identity=None, parity_info=None, cache_stats=None,
        meta_index=sc.BenchmarkMetadataIndex(None, None), discovered_dirs=[], all_configs=[cfg_m, cfg_s],
        matched_table1={}, scored_groups=[sg], elapsed_s=0.1, show_table1_coverage=False,
        task_stratification=strat, qwen_serial_parity=parity,
    )
    assert "### Local (8 cats) vs Global (3 cats)" in md
    assert "## 4d. Qwen SM90 Masked vs Serial Trajectory & Quality Parity" in md
