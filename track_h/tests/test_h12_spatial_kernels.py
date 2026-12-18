# SPDX-License-Identifier: Apache-2.0
"""CPU unit and integration tests for Stage H12 (FLUX Spatial Kernels + Coupling)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

import gpu_pool
import h12_spatial_kernels as h12
from h2_runtime import flux_native
import run_stage
import run_track_h
import score_h20_unified_tables as unified
import score_table1_clip_h20 as clip_scorer
import summarize_h20_run as summarizer


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_h12_stage_registration_shards_and_dry_run(tmp_path, monkeypatch, capsys) -> None:
    assert "H12" in run_track_h.STAGES
    assert "H12" not in run_track_h.DEFAULT_STAGES

    h12_spec = run_track_h.STAGES["H12"]
    shard_keys = [entry["key"] for entry in h12_spec["shards"]]
    assert shard_keys == list(h12.H12_SHARDS)
    for entry in h12_spec["shards"]:
        assert f"H12-{entry['key']}" in gpu_pool.WORKLOAD_PRIORITY
        assert entry["model"] == "flux"

    stages, selected = run_track_h.filter_stage_shards(["H12"], ["flux-spatial-1024"])
    assert stages == ["H12"]
    jobs = gpu_pool.workloads(selected, include_ncu=False)
    assert [(j["name"], j["model"], j["resolution"]) for j in jobs] == [
        ("H12-flux-spatial-1024", "flux", 1024)
    ]

    assert run_track_h.main(["--stages", "H12", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert [e["key"] for e in plan["stages"]["H12"]["shards"]] == list(h12.H12_SHARDS)


def test_h12_arm_specs_tile_alignment_and_acceleration_config(monkeypatch) -> None:
    from vllm_omni.diffusion.models.flux.acceleration import FluxKontextAccelerationConfig
    from vllm_omni.diffusion.models.flux.kernel_opt_hooks import align_active_count

    assert align_active_count(460, 64, 2304, 64) == 448
    assert align_active_count(819, 64, 4096, 64) == 832
    assert align_active_count(819, 512, 4096, 64) == 832
    assert align_active_count(1843, 64, 9216, 64) == 1856

    specs_768 = h12._build_h12_arm_specs(768)
    assert [s["arm"] for s in specs_768] == [
        "dense",
        "base_k460",
        "fused_qk_k448",
        "two_stage_pooled_bg_k448",
        "two_stage_pooled_bg_online",
    ]
    specs_1024 = h12._build_h12_arm_specs(1024)
    assert [s["arm"] for s in specs_1024] == [
        "dense",
        "base_k819",
        "fused_qk_k832",
        "two_stage_pooled_bg_k832",
        "two_stage_pooled_bg_online",
        "base_k819_pack",
        "fused_qk_k832_pack",
        "two_stage_pooled_bg_k832_pack",
        "two_stage_pooled_bg_online_pack",
    ]
    specs_1536 = h12._build_h12_arm_specs(1536)
    assert [s["arm"] for s in specs_1536] == [
        "dense",
        "base_k1843",
        "fused_qk_k1856",
        "two_stage_pooled_bg_k1856",
    ]
    assert any(s["online"] for s in specs_768)
    assert any(s["online"] for s in specs_1024)
    assert not any(s["online"] for s in specs_1536)

    # Backward compatibility when new options are omitted
    default_cfg = FluxKontextAccelerationConfig.from_extra_args(
        {"flux_acceleration_method": "sparseedit"}, num_inference_steps=28
    )
    assert default_cfg.sparseedit_kernel_opt_mode == "off"
    assert default_cfg.sparseedit_tile_align_k is False

    for spec in specs_1024:
        if spec["method"] != "sparseedit":
            continue
        if spec["online"]:
            monkeypatch.setenv("SPARSEEDIT_TRACK_A_PAPER_BUDGET", "1")
            monkeypatch.setenv("SPARSEEDIT_TRACK_A_PAPER_JOINT_CFG", "1")
        else:
            monkeypatch.delenv("SPARSEEDIT_TRACK_A_PAPER_BUDGET", raising=False)
            monkeypatch.delenv("SPARSEEDIT_TRACK_A_PAPER_JOINT_CFG", raising=False)
        cfg = FluxKontextAccelerationConfig.from_extra_args(
            spec["options"], num_inference_steps=28
        )
        assert cfg.sparseedit_kernel_opt_mode in ("off", "fused_qk", "two_stage_pooled_bg")


def test_flux_native_worker_forwards_kernel_opt_env(monkeypatch) -> None:
    from h2_runtime.controls import run_flux_specialized_runtime as rt

    captured_env: dict[str, str] = {}

    class FakeWorker:
        def __init__(self, args) -> None:
            for key in (
                "SPARSEEDIT_KERNEL_OPT_MODE",
                "SPARSEEDIT_TILE_ALIGN_K",
                "SPARSEEDIT_POOLED_BG_GATE_THRESHOLD",
                "SPARSEEDIT_POOLED_BG_MAX_ACTIVE_RATIO",
            ):
                if key in os.environ:
                    captured_env[key] = os.environ[key]

        def close(self) -> None:
            return None

    monkeypatch.setattr(flux_native, "verify_gpu", lambda *a, **kw: {"gpu_uuid": "GPU-1"})
    monkeypatch.setattr(rt, "NativeWorker", FakeWorker)

    with flux_native.native_worker(
        "/tmp/fake_flux",
        gpu_uuid="GPU-1",
        kernel_opt_mode="two_stage_pooled_bg",
        tile_align_k=True,
        pooled_bg_gate_threshold=0.45,
        pooled_bg_max_active_ratio=0.25,
    ):
        pass

    assert captured_env == {
        "SPARSEEDIT_KERNEL_OPT_MODE": "two_stage_pooled_bg",
        "SPARSEEDIT_TILE_ALIGN_K": "1",
        "SPARSEEDIT_POOLED_BG_GATE_THRESHOLD": "0.45",
        "SPARSEEDIT_POOLED_BG_MAX_ACTIVE_RATIO": "0.25",
    }

    captured_env.clear()
    with flux_native.native_worker("/tmp/fake_flux", gpu_uuid="GPU-1"):
        pass
    assert captured_env == {}


def test_run_flux_case_handles_variant_graphs_and_two_stage_captures(tmp_path, monkeypatch) -> None:
    image = tmp_path / "input.png"
    Image.new("RGB", (16, 16), (1, 2, 3)).save(image)
    out_dir = tmp_path / "case_out"
    out_dir.mkdir()

    # Step 8 (Stage 1 capture = 500ms), steps 9..22 (Stage 1 steady = 10ms),
    # step 23 (refresh = 50ms), step 24 (Stage 2 capture = 400ms), steps 25..27 (Stage 2 steady = 16ms)
    step_seconds = []
    step_records = []
    for i in range(28):
        if i < 8:
            step_seconds.append(0.05)
            step_records.append({"phase": "warmup", "transformer_computed": True, "is_sparse_step": False})
        elif i == 23:
            step_seconds.append(0.05)
            step_records.append({"phase": "refresh_full", "transformer_computed": True, "is_sparse_step": False})
        elif i == 8:
            step_seconds.append(0.50)
            step_records.append({"phase": "sparse", "transformer_computed": True, "is_sparse_step": True, "indices": [1, 2]})
        elif i == 24:
            step_seconds.append(0.40)
            step_records.append({"phase": "sparse", "transformer_computed": True, "is_sparse_step": True, "indices": [1, 2]})
        elif i < 23:
            step_seconds.append(0.01)
            step_records.append({"phase": "sparse", "transformer_computed": True, "is_sparse_step": True, "indices": [1, 2]})
        else:
            step_seconds.append(0.016)
            step_records.append({"phase": "sparse", "transformer_computed": True, "is_sparse_step": True, "indices": [1, 2]})

    fake_metadata = {
        "encoder_residency": {"mode": "resident", "encoder_cuda_resident_during_denoise": True},
        "complete_request_peak_memory": {"max_memory_allocated": 1024**3, "max_memory_reserved": 2 * 1024**3},
        "step_records": step_records,
        "timing": {
            "denoise_device_seconds": 1.6,
            "step_forward_device_seconds": step_seconds,
            "reuse_device_seconds": [],
        },
        "run_config": {
            "active_token_count": 832,
            "generated_token_count": 4096,
            "reference_token_count": 4096,
            "single_stream_pack_projection": True,
            "active_text_prefix": {"full_text_tokens": 512, "sparse_text_tokens": 512},
            "cfg_execution_plan": {"kv_allocation": "shared_B2_base_with_disjoint_serial_views"},
            "graph": {
                "cfg_execution": "batched",
                "total_replays": 19,
                "variant_graphs": {
                    "('pooled_bg', 832, 3424)": {"replays": 15, "graph_active": True, "fallback": False},
                    "default": {"replays": 4, "graph_active": True, "fallback": False},
                },
                "branches": {
                    "positive": {"warmup_trials": 4, "preparation_seconds": 0.8},
                },
                "template_reuse": {"pool": {"shared_graph_pool": True}},
            },
        },
        "summary": {
            "kernel_opt_mode": "two_stage_pooled_bg",
            "tile_align_k": True,
            "active_2x2_tile_frac": 0.25,
            "pooled_bg_gate_passed": True,
            "pooled_bg_active_steps": 15,
            "pooled_bg_fallback_steps": 0,
            "pooled_bg_stage2_full_kv_steps": 4,
            "pooled_bg_n_kv_eff": 3424,
            "actual_backends": ["triton_fused_qk_rope_scatter", "triton_pooled_bg_fa"],
        },
    }

    def fake_run_native(worker, image_path, instruction, side, method, extras, output=None):
        Image.new("RGB", (16, 16), (4, 5, 6)).save(output)
        return {"request_wall_seconds": 2.0, "runtime_metadata": fake_metadata}

    monkeypatch.setattr("h2_runtime.flux_native.run_native", fake_run_native)

    case = {"input_path": image, "instruction": "edit", "case_tag": "c0", "source_pixel_sha256": "s0"}
    wall, stats, _ = run_stage.run_flux_case(
        SimpleNamespace(),
        out_dir,
        case,
        1024,
        0.2,
        "two_stage_pooled_bg_online_pack",
        None,
        options_override={"sparseedit_kernel_opt_mode": "two_stage_pooled_bg"},
        method_override="sparseedit",
        check_batched_graph=True,
    )
    assert wall == pytest.approx(2000.0)
    assert (out_dir / "trace.json").is_file()
    assert stats["stage1_steady_step_ms"] == pytest.approx(10.0)
    assert stats["stage2_steady_step_ms"] == pytest.approx(16.0)
    assert stats["kernel_opt_mode"] == "two_stage_pooled_bg"
    assert stats["tile_align_k"] is True
    assert stats["pooled_bg_gate_passed"] is True
    assert stats["pooled_bg_n_kv_eff"] == 3424
    assert stats["encoder_residency_ok"] is True


def test_inplace_arena_invariants_morphologies_and_stratification() -> None:
    from vllm_omni.diffusion.models.flux.kernel_opt_hooks import PooledBgSegmentState, align_active_count

    for side, l_act, expected_k in ((768, 64, 448), (1024, 64, 832), (1024, 512, 832), (1536, 64, 1856)):
        g = side // 16
        n_img = g * g
        k_aligned = align_active_count(int(n_img * 0.2), l_act, n_img, 64)
        assert k_aligned == expected_k
        state = PooledBgSegmentState(
            batch_size=2,
            text_tokens=512,
            generated_tokens=n_img,
            grid_h=g,
            grid_w=g,
            num_kv_heads=24,
            head_dim=128,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )
        assert state.n_arena_used <= state.n_full

        coh = h12.generate_morphology_mask("early_coherent", g, g, k_aligned)
        rnd = h12.generate_morphology_mask("uniform_random", g, g, k_aligned)
        assert coh.numel() == k_aligned and len(set(coh.tolist())) == k_aligned
        assert rnd.numel() == k_aligned and len(set(rnd.tolist())) == k_aligned
        frac_coh = state.compute_active_2x2_tile_frac(coh)
        frac_rnd = state.compute_active_2x2_tile_frac(rnd)
        assert frac_coh <= h12.H12_GATE_THRESHOLD
        assert frac_rnd > frac_coh

    # Stratified 1536px cohort picks balanced across 11 categories
    categories = [f"cat_{i:02d}" for i in range(11)]
    fake_test = [
        {"case_tag": f"t_{i}", "category_slug": categories[i % 11]}
        for i in range(48)
    ]
    chosen_12 = h12.select_stratified_cases(fake_test, 12)
    assert len(chosen_12) == 12
    assert len({c["category_slug"] for c in chosen_12}) == 11


def test_offline_portability_no_gemini_references() -> None:
    forbidden = "/home/homie/" + ".gemini"
    for folder in ("track_h", "scripts", "source"):
        root = REPO_ROOT / folder
        for path in root.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix in (".py", ".sh", ".md", ".json"):
                text = path.read_text(encoding="utf-8", errors="ignore")
                assert forbidden not in text, f"Forbidden path found in {path}"


def test_h12_scorers_handle_e2e_and_microbench(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-H12")
    run_dir = tmp_path / "run_h12"
    h12_dir = run_dir / "H12"
    mb_dir = h12_dir / "shards" / "flux-spatial-microbench"
    mb_dir.mkdir(parents=True)
    (mb_dir / "requests.json").write_text("[]\n", encoding="utf-8")
    (mb_dir / "summary.json").write_text(
        json.dumps(
            {
                "kind": "flux_spatial_microbench",
                "shard": "flux-spatial-microbench",
                "resolution": 1024,
                "morphologies": [
                    {
                        "resolution": 1024,
                        "layout": "pad64",
                        "morphology": "early_coherent",
                        "active_2x2_tile_frac": 0.25,
                        "gate_passed": True,
                        "base_full_sdpa_ms": 18.0,
                        "triton_full_fa_ms": 14.0,
                        "regime1_fused_qk_ms": 13.0,
                        "regime2_pooled_bg_ms": 8.0,
                        "gated_effective_step_ms": 9.2,
                        "speedup_vs_sdpa": 1.96,
                        "speedup_vs_triton_fa": 1.52,
                        "ptr_stable": True,
                        "parity_cos_sim": 0.99995,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    e2e_dir = h12_dir / "shards" / "flux-spatial-768"
    e2e_rows = []
    for i in range(2):
        case = {"case_tag": f"c{i}", "source_pixel_sha256": f"src{i}", "instruction": "edit"}
        for arm, wall, mode, align, gate, s1, s2 in (
            ("dense", 4000.0, "off", False, None, None, None),
            ("base_k460", 2000.0, "off", False, None, 14.0, 14.0),
            ("two_stage_pooled_bg_k448", 1500.0, "two_stage_pooled_bg", True, True, 9.0, 13.0),
        ):
            target = run_stage.cell(e2e_dir, 768, "online_heldout", 0.2, 0, case["case_tag"], arm)
            Image.new("RGB", (8, 8), (i * 10, 20, 30)).save(target / "output.png")
            timing = {
                "full_steps": 28 if arm == "dense" else 9,
                "sparse_steps": 0 if arm == "dense" else 19,
                "reuse_steps": 0,
                "dense_step_ms": 100.0,
                "sparse_step_ms": 14.0 if arm == "base_k460" else 9.8 if arm != "dense" else None,
                "reuse_step_ms": 0.0,
                "stage1_steady_step_ms": s1,
                "stage2_steady_step_ms": s2,
                "denoise_ms": wall * 0.8,
                "wall_ms": wall,
                "kernel_opt_mode": mode,
                "tile_align_k": align,
                "active_2x2_tile_frac": 0.25 if gate is not None else None,
                "pooled_bg_gate_passed": gate,
                "pooled_bg_active_steps": 15 if gate else 0,
                "pooled_bg_fallback_steps": 0,
                "pooled_bg_stage2_full_kv_steps": 4 if gate else 0,
                "pooled_bg_n_kv_eff": 1912 if gate else None,
                "actual_backends": ["triton_pooled_bg_fa"] if gate else [],
                "peak_allocated_bytes": 1024**3,
                "peak_reserved_bytes": 2 * 1024**3,
                "encoder_residency_ok": True,
            }
            e2e_rows.append(
                run_stage.record(
                    target,
                    case=case,
                    side=768,
                    split="online_heldout",
                    ratio=0.2,
                    rep=0,
                    arm=arm,
                    wall=wall,
                    timing=timing,
                    out=e2e_dir,
                )
            )
    (e2e_dir / "requests.json").write_text(json.dumps(e2e_rows), encoding="utf-8")

    md, payload = summarizer.summarize_run(run_dir, enable_psnr=True)
    assert "## 12. H12 FLUX Spatial Kernels" in md
    assert payload["H12"]["microbench"]
    assert payload["H12"]["spatial_coupling"]

    report = unified.build_unified_report([run_dir])
    assert len(report["h12_spatial"]["requests"]) == 3
    assert len(report["h12_spatial"]["microbench"]) == 1
    unified_md = unified.render_markdown(report)
    assert "## 6. H12 FLUX Spatial Kernels" in unified_md

    # CLIP parser handles H12 E2E + empty microbench cleanly without crashing
    assets_dir = tmp_path / "assets"
    (assets_dir / "flux" / "inputs").mkdir(parents=True)
    (assets_dir / "flux" / "bundle.json").write_text(
        json.dumps(
            {
                "cases": {
                    "calibration": [],
                    "test": [
                        {
                            "case_tag": f"c{i}",
                            "source_pixel_sha256": f"src{i}",
                            "input_filename": f"src{i}.png",
                            "instruction": "edit",
                            "category_slug": "color_alter",
                        }
                        for i in range(2)
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    for i in range(2):
        Image.new("RGB", (8, 8), (1, 2, 3)).save(assets_dir / "flux" / "inputs" / f"src{i}.png")
    cfgs = clip_scorer._parse_schema_d_track_h(
        run_dir, ref_run_dir=None, assets_dir=assets_dir, gedit_dataset=None
    )
    assert any(c.config_id.startswith("H12|r768|online_heldout|k20|") for c in cfgs)
    assert all(c.model == "FLUX.1 Kontext Dev" for c in cfgs)


def test_moving_coherent_morphology_and_2x2_stationarity() -> None:
    from vllm_omni.diffusion.models.flux.kernel_opt_hooks import PooledBgSegmentState

    assert "moving_coherent" in h12.MICROBENCH_MORPHOLOGIES
    assert len(h12.MICROBENCH_MORPHOLOGIES) == 6
    g, k = 64, 832
    st = PooledBgSegmentState(
        batch_size=2,
        text_tokens=512,
        generated_tokens=g * g,
        grid_h=g,
        grid_w=g,
        num_kv_heads=24,
        head_dim=128,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )
    early_idx = h12.generate_morphology_mask("early_coherent", g, g, k)
    moving_idx = h12.generate_morphology_mask("moving_coherent", g, g, k)
    static_idx = h12.generate_morphology_mask("static_scatter", g, g, k)
    rnd_idx = h12.generate_morphology_mask("uniform_random", g, g, k)

    assert moving_idx.numel() == k and len(set(moving_idx.tolist())) == k
    assert st.compute_active_2x2_tile_frac(moving_idx) <= h12.H12_GATE_THRESHOLD
    flip_early, stat_early = h12._evaluate_morphology_stationarity("early_coherent", early_idx, g, g, k)
    flip_moving, stat_moving = h12._evaluate_morphology_stationarity("moving_coherent", moving_idx, g, g, k)
    flip_static, stat_static = h12._evaluate_morphology_stationarity("static_scatter", static_idx, g, g, k)
    flip_rnd, stat_rnd = h12._evaluate_morphology_stationarity("uniform_random", rnd_idx, g, g, k)

    assert flip_early == 0.0 and stat_early is True
    assert flip_moving > 0.0 and stat_moving is False
    assert flip_static == 0.0 and stat_static is True
    assert st.compute_active_2x2_tile_frac(static_idx) > h12.H12_GATE_THRESHOLD
    assert flip_rnd > 0.0 and stat_rnd is False


def test_acmmm_minimal_cohort_layouts_dense_flags_and_dry_run(monkeypatch) -> None:
    bundle = json.loads((REPO_ROOT / "assets" / "flux" / "bundle.json").read_text(encoding="utf-8"))
    cal = bundle["cases"]["calibration"]
    test = bundle["cases"]["test"]

    monkeypatch.setenv("SPARSEEDIT_H12_COHORT_PROFILE", "acmmm_minimal")
    cases_1024, split_1024 = h12.select_h12_e2e_cases(cal, test, side=1024, formal=True)
    assert split_1024 == "online_heldout"
    assert len(cases_1024) == 6
    cats_1024 = [c["category_slug"] for c in cases_1024]
    assert cats_1024 == [
        "background_change",
        "material_alter",
        "style_change",
        "subject_remove",
        "subject_replace",
        "text_change",
    ]

    cases_1536, split_1536 = h12.select_h12_e2e_cases(cal, test, side=1536, formal=True)
    assert split_1536 == "online_heldout"
    assert [c["category_slug"] for c in cases_1536] == [
        "material_alter",
        "subject_remove",
        "subject_replace",
    ]

    monkeypatch.setenv("SPARSEEDIT_H12_CASE_INDICES", "0,5,9")
    manual_cases, _ = h12.select_h12_e2e_cases(cal, test, side=1024, formal=True)
    assert [c["case_tag"] for c in manual_cases] == [test[0]["case_tag"], test[5]["case_tag"], test[9]["case_tag"]]
    monkeypatch.delenv("SPARSEEDIT_H12_CASE_INDICES", raising=False)

    monkeypatch.setenv("SPARSEEDIT_H12_LAYOUTS", "pad64")
    specs_1024 = h12._build_h12_arm_specs(1024)
    assert all(s["layout"] in ("dense", "pad64") for s in specs_1024)
    assert [s["arm"] for s in specs_1024] == [
        "dense",
        "base_k819",
        "fused_qk_k832",
        "two_stage_pooled_bg_k832",
        "two_stage_pooled_bg_online",
    ]

    monkeypatch.setenv("SPARSEEDIT_H12_1536_INCLUDE_DENSE", "0")
    specs_1536 = h12._build_h12_arm_specs(1536)
    assert [s["arm"] for s in specs_1536] == [
        "base_k1843",
        "fused_qk_k1856",
        "two_stage_pooled_bg_k1856",
    ]
    assert [s["arm"] for s in h12._build_h12_arm_specs(1024)][0] == "dense"

    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "track_h" / "run_h20_acmmm.sh"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["run_mode"] == "formal"
    assert [e["key"] for e in plan["stages"]["H12"]["shards"]] == [
        "flux-spatial-microbench",
        "flux-spatial-1024",
        "flux-spatial-1536",
    ]


def test_h12_scorers_handle_cudnn_moving_coherent_and_no_dense(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-H12")
    run_dir = tmp_path / "run_h12_cudnn"
    mb_dir = run_dir / "H12" / "shards" / "flux-spatial-microbench"
    mb_dir.mkdir(parents=True)
    (mb_dir / "requests.json").write_text("[]\n", encoding="utf-8")
    (mb_dir / "summary.json").write_text(
        json.dumps(
            {
                "kind": "flux_spatial_microbench",
                "shard": "flux-spatial-microbench",
                "resolution": 1024,
                "cudnn_supported": True,
                "morphologies": [
                    {
                        "resolution": 1024,
                        "layout": "pad64",
                        "morphology": "moving_coherent",
                        "active_2x2_tile_frac": 0.22,
                        "bg_flip_rate": 0.34,
                        "temporal_stationary": False,
                        "spatial_gate_passed": True,
                        "gate_passed": False,
                        "base_full_sdpa_ms": 18.0,
                        "base_full_cudnn_ms": 15.0,
                        "triton_full_fa_ms": 14.0,
                        "regime1_fused_qk_ms": 13.0,
                        "regime1_fused_cudnn_ms": 11.5,
                        "regime2_pooled_bg_ms": 8.0,
                        "repack_every_step_ms": 20.5,
                        "gated_effective_step_ms": 13.0,
                        "speedup_vs_sdpa": 1.38,
                        "speedup_vs_cudnn_sdpa": 1.15,
                        "speedup_vs_triton_fa": 1.08,
                        "ptr_stable": True,
                        "parity_cos_sim": 0.99995,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    e2e_dir = run_dir / "H12" / "shards" / "flux-spatial-1536"
    target = run_stage.cell(e2e_dir, 1536, "online_heldout", 0.2, 0, "c0", "fused_qk_k1856")
    Image.new("RGB", (8, 8), (10, 20, 30)).save(target / "output.png")
    e2e_rows = [
        run_stage.record(
            target,
            case={"case_tag": "c0", "source_pixel_sha256": "src0", "instruction": "edit"},
            side=1536,
            split="online_heldout",
            ratio=0.2,
            rep=0,
            arm="fused_qk_k1856",
            wall=2500.0,
            timing={
                "full_steps": 9,
                "sparse_steps": 19,
                "reuse_steps": 0,
                "dense_step_ms": 150.0,
                "sparse_step_ms": 30.0,
                "reuse_step_ms": 0.0,
                "stage1_steady_step_ms": 30.0,
                "stage2_steady_step_ms": 30.0,
                "denoise_ms": 2000.0,
                "wall_ms": 2500.0,
                "kernel_opt_mode": "fused_qk",
                "tile_align_k": True,
                "peak_allocated_bytes": 1024**3,
                "peak_reserved_bytes": 2 * 1024**3,
                "encoder_residency_ok": True,
            },
            out=e2e_dir,
        )
    ]
    (e2e_dir / "requests.json").write_text(json.dumps(e2e_rows), encoding="utf-8")

    md, payload = summarizer.summarize_run(run_dir, enable_psnr=False)
    assert "moving_coherent" in md
    assert "cudnn_ms" in md
    assert payload["H12"]["requests"][0]["arm"] == "fused_qk_k1856"

    report = unified.build_unified_report([run_dir])
    assert report["h12_spatial"]["requests"][0]["speedup_vs_dense"] is None
    unified_md = unified.render_markdown(report)
    assert "vsCuDNN" in unified_md and "1.15x" in unified_md


def test_analyze_h20_gate_coverage_on_synthetic_traces(tmp_path) -> None:
    import sys

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import analyze_h20_gate_coverage as cov

    run_dir = tmp_path / "run_cov"
    h2_dir = run_dir / "H2"
    rows = []
    # Case 0: local coherent patch (tight 16x16 corner on 64x64 grid = 1024px, ~6.25% tile frac)
    c0_dir = h2_dir / "1024" / "online_heldout" / "k20" / "rep0" / "subject_remove_0" / "online_pad64"
    c0_dir.mkdir(parents=True)
    coherent_idx = [r * 64 + c for r in range(16) for c in range(16)] + [0] * 0
    # exact K=819 ~ 20% using a compact 28x30 patch (28*30=840 -> 819)
    coherent_idx = [r * 64 + c for r in range(28) for c in range(30)][:819]
    late_idx = [(i * 5) % 4096 for i in range(819)]
    steps_0 = (
        [{"action": "full", "indices": []} for _ in range(8)]
        + [{"action": "sparse", "indices": coherent_idx} for _ in range(15)]
        + [{"action": "full", "indices": []}]
        + [{"action": "sparse", "indices": late_idx} for _ in range(4)]
    )
    (c0_dir / "trace.json").write_text(json.dumps({"steps": steps_0}), encoding="utf-8")
    (c0_dir / "output.png").write_bytes(b"png")
    rows.append(
        {
            "resolution": 1024,
            "split": "online_heldout",
            "arm": "online_pad64",
            "case_tag": "subject_remove_0",
            "category_slug": "subject_remove",
            "source_id": "s0",
            "request_wall_ms": 30000.0,
            "sparse_steps": 10,
            "sparse_step_ms": 325.0,
            "png": str((c0_dir / "output.png").relative_to(h2_dir)),
        }
    )

    # Case 1: global scattered pattern failing 2x2 gate
    c1_dir = h2_dir / "1024" / "online_heldout" / "k20" / "rep0" / "style_change_1" / "online_pad64"
    c1_dir.mkdir(parents=True)
    steps_1 = (
        [{"action": "full", "indices": []} for _ in range(8)]
        + [{"action": "sparse", "indices": late_idx} for _ in range(15)]
        + [{"action": "full", "indices": []}]
        + [{"action": "sparse", "indices": late_idx} for _ in range(4)]
    )
    (c1_dir / "trace.json").write_text(json.dumps({"steps": steps_1}), encoding="utf-8")
    (c1_dir / "output.png").write_bytes(b"png")
    rows.append(
        {
            "resolution": 1024,
            "split": "online_heldout",
            "arm": "online_pad64",
            "case_tag": "style_change_1",
            "category_slug": "style_change",
            "source_id": "s1",
            "request_wall_ms": 33000.0,
            "sparse_steps": 12,
            "sparse_step_ms": 330.0,
            "png": str((c1_dir / "output.png").relative_to(h2_dir)),
        }
    )
    (h2_dir / "requests.json").write_text(json.dumps(rows), encoding="utf-8")

    out_dir = tmp_path / "cov_out"
    assert cov.main(["--run-dir", str(run_dir), "--stage", "H2", "--output", str(out_dir), "--quiet"]) == 0
    payload = json.loads((out_dir / "gate_coverage_report.json").read_text(encoding="utf-8"))
    assert payload["total_traces"] == 2
    by_scope = {g["scope"]: g for g in payload["groups"]}
    assert by_scope["all"]["gate_pass_count"] == 1
    assert by_scope["all"]["gate_pass_rate"] == pytest.approx(0.5)
    assert by_scope["local"]["gate_pass_rate"] == pytest.approx(1.0)
    assert by_scope["global"]["gate_pass_rate"] == pytest.approx(0.0)
    assert payload["amdahl_bounds"]
    md_cov = (out_dir / "gate_coverage_report.md").read_text(encoding="utf-8")
    assert "Generalized Amdahl E2E Speedup Ceiling" in md_cov


def test_h12_conservative_budget_tile_align_and_template_iter() -> None:
    from vllm_omni.diffusion.models.flux.cfg_execution import choose_cfg_execution
    from vllm_omni.diffusion.models.flux.kernel_opt_hooks import align_active_count
    from vllm_omni.diffusion.models.flux.specialized_template import SparseForwardTemplate

    for side in (768, 1024):
        count = (side // 16) ** 2
        max_k = (2 * count) // 5
        cons_k = (2 * count) // 5
        for l_act in (64, 512):
            aligned_k = align_active_count(cons_k, l_act, count, align=64, max_k=max_k)
            assert 1 <= aligned_k <= max_k
            assert (l_act + aligned_k) % 64 == 0
            cfg_mode, _ = choose_cfg_execution(
                "budget",
                text_tokens=512,
                active_tokens=aligned_k,
                min_query_rows=1024,
                compatible=True,
                generated_tokens=count,
            )
            assert cfg_mode == "batched"

    assert align_active_count(1638, 64, 4096, 64, max_k=1638) == 1600
    assert align_active_count(1638, 512, 4096, 64, max_k=1638) == 1600

    tpl = SparseForwardTemplate(signature=("test",), graphs="main", variant_graphs={"a": "v1", "b": "v2"})
    assert list(tpl.iter_graph_states()) == ["main", "v1", "v2"]


def test_h12_unified_tables_dense_precedence_and_same_device() -> None:
    # 1. H12 dense always beats H2 dense (even on same card / same case_tag)
    h12_dense_row = {
        "_model": "flux",
        "resolution": 1024,
        "split": "online_heldout",
        "arm": "dense",
        "case_tag": "c0",
        "source_id": "src0",
        "gpu_uuid": "GPU-H12-A",
        "request_wall_ms": 4000.0,
    }
    h12_sparse_row = {
        "_model": "flux",
        "resolution": 1024,
        "split": "online_heldout",
        "arm": "two_stage_pooled_bg_k832",
        "case_tag": "c0",
        "source_id": "src0",
        "gpu_uuid": "GPU-H12-A",
        "request_wall_ms": 2000.0,
    }
    h2_dense_row = {
        "_model": "flux",
        "resolution": 1024,
        "split": "online_heldout",
        "arm": "dense",
        "case_tag": "c0",
        "source_id": "src0",
        "gpu_uuid": "GPU-H12-A",
        "request_wall_ms": 9999.0,
    }
    issues: list[str] = []
    res = unified.compute_h12_spatial_tables(
        {"stages": {"H12": [h12_dense_row, h12_sparse_row], "H2": [h2_dense_row]}, "h12_artifacts": {}},
        issues,
    )
    assert not issues
    by_arm = {r["arm"]: r for r in res["requests"]}
    assert by_arm["two_stage_pooled_bg_k832"]["speedup_vs_dense"] == pytest.approx(4000.0 / 2000.0)

    # 2. Mixed-device within an arm group or cross-device dense pairing emits an unavailable issue
    mixed_sparse = dict(h12_sparse_row, gpu_uuid="GPU-H12-B")
    issues_mixed_grp: list[str] = []
    res_mixed_grp = unified.compute_h12_spatial_tables(
        {"stages": {"H12": [h12_dense_row, h12_sparse_row, mixed_sparse], "H2": []}, "h12_artifacts": {}},
        issues_mixed_grp,
    )
    assert any("unavailable" in msg for msg in issues_mixed_grp)
    assert all(r["arm"] != "two_stage_pooled_bg_k832" for r in res_mixed_grp["requests"])

    # Cross-device dense pairing (arm on GPU-B, dense only on GPU-A)
    issues_cross_dense: list[str] = []
    res_cross_dense = unified.compute_h12_spatial_tables(
        {"stages": {"H12": [mixed_sparse], "H2": [h2_dense_row]}, "h12_artifacts": {}},
        issues_cross_dense,
    )
    assert any("unavailable" in msg for msg in issues_cross_dense)
    assert res_cross_dense["requests"][0]["speedup_vs_dense"] is None


def test_h12_zero_approx_arm_filter_and_acmmm_script_defaults(monkeypatch) -> None:
    monkeypatch.setenv("SPARSEEDIT_H12_INCLUDE_POOLED_BG", "0")
    assert [s["arm"] for s in h12._build_h12_arm_specs(768)] == [
        "dense",
        "base_k460",
        "fused_qk_k448",
    ]
    monkeypatch.setenv("SPARSEEDIT_H12_LAYOUTS", "pad64")
    assert [s["arm"] for s in h12._build_h12_arm_specs(1024)] == [
        "dense",
        "base_k819",
        "fused_qk_k832",
    ]
    monkeypatch.setenv("SPARSEEDIT_H12_1536_INCLUDE_DENSE", "0")
    assert [s["arm"] for s in h12._build_h12_arm_specs(1536)] == [
        "base_k1843",
        "fused_qk_k1856",
    ]

    # Verify default environment exports in run_h20_acmmm.sh
    script_text = (REPO_ROOT / "track_h" / "run_h20_acmmm.sh").read_text(encoding="utf-8")
    assert "SPARSEEDIT_H12_INCLUDE_POOLED_BG:-0" in script_text
    assert "SPARSEEDIT_H12_MICROBENCH_MODE:-zero_approx" in script_text

    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "track_h" / "run_h20_acmmm.sh"), "--dry-run", "--skip-1536-dense"],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["run_mode"] == "formal"
    assert [e["key"] for e in plan["stages"]["H12"]["shards"]] == [
        "flux-spatial-microbench",
        "flux-spatial-1024",
        "flux-spatial-1536",
    ]


def test_h12_scorers_handle_zero_approx_fused_op_and_prep_microbench(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-H12")
    run_dir = tmp_path / "run_h12_zero_approx"
    mb_dir = run_dir / "H12" / "shards" / "flux-spatial-microbench"
    mb_dir.mkdir(parents=True)
    (mb_dir / "requests.json").write_text("[]\n", encoding="utf-8")
    (mb_dir / "summary.json").write_text(
        json.dumps(
            {
                "kind": "flux_spatial_microbench",
                "shard": "flux-spatial-microbench",
                "resolution": 1024,
                "microbench_mode": "zero_approx",
                "morphologies": [],
                "fused_qk_op_bench": [
                    {
                        "resolution": 1024,
                        "layout": "pad64",
                        "k_aligned": 832,
                        "unfused_qk_op_ms": 15.6,
                        "fused_qk_op_ms": 4.9,
                        "fused_qk_op_speedup": 3.18,
                        "act_full_cudnn_ms": 98.0,
                        "regime1_fused_cudnn_ms": 86.0,
                        "combined_speedup_cudnn": 1.14,
                        "act_full_sdpa_ms": 104.0,
                        "regime1_fused_qk_ms": 91.0,
                        "combined_speedup_flash": 1.14,
                    }
                ],
                "prep_bench": [
                    {
                        "resolution": 768,
                        "n_tok": 2304,
                        "k_tok": 448,
                        "num_layers": 57,
                        "shared_1x_cg_ms": 0.40,
                        "per_layer_57x_1gs_cg_ms": 22.0,
                        "speedup_1gs_cg": 55.0,
                        "per_layer_57x_2gs_cg_ms": 26.8,
                        "speedup_2gs_cg": 67.0,
                        "shared_1x_mask_cg_ms": 0.41,
                        "per_layer_57x_2gs_mask_cg_ms": 27.0,
                        "speedup_2gs_mask_cg": 65.85,
                        "shared_1x_eager_ms": 0.45,
                        "per_layer_57x_1gs_eager_transfer_ms": 28.0,
                        "speedup_1gs_eager_transfer": 62.22,
                        "per_layer_57x_2gs_eager_transfer_ms": 32.0,
                        "speedup_2gs_eager_transfer": 71.11,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    e2e_dir = run_dir / "H12" / "shards" / "flux-spatial-1024"
    e2e_rows = []
    case = {"case_tag": "c0", "source_pixel_sha256": "src0", "instruction": "edit"}
    for arm, wall, mode, align, s_ms in (
        ("dense", 80000.0, "off", False, None),
        ("base_k819", 35000.0, "off", False, 320.0),
        ("fused_qk_k832", 31500.0, "fused_qk", True, 290.0),
    ):
        target = run_stage.cell(e2e_dir, 1024, "online_heldout", 0.2, 0, case["case_tag"], arm)
        Image.new("RGB", (8, 8), (10, 20, 30)).save(target / "output.png")
        timing = {
            "full_steps": 28 if arm == "dense" else 9,
            "sparse_steps": 0 if arm == "dense" else 19,
            "reuse_steps": 0,
            "dense_step_ms": 2800.0,
            "sparse_step_ms": s_ms,
            "reuse_step_ms": 0.0,
            "stage1_steady_step_ms": s_ms,
            "stage2_steady_step_ms": s_ms,
            "denoise_ms": wall * 0.9,
            "wall_ms": wall,
            "kernel_opt_mode": mode,
            "tile_align_k": align,
            "peak_allocated_bytes": 1024**3,
            "peak_reserved_bytes": 2 * 1024**3,
            "encoder_residency_ok": True,
        }
        e2e_rows.append(
            run_stage.record(
                target,
                case=case,
                side=1024,
                split="online_heldout",
                ratio=0.2,
                rep=0,
                arm=arm,
                wall=wall,
                timing=timing,
                out=e2e_dir,
            )
        )
    (e2e_dir / "requests.json").write_text(json.dumps(e2e_rows), encoding="utf-8")

    md, payload = summarizer.summarize_run(run_dir, enable_psnr=False)
    assert "### 12.3 " not in md
    assert "### 12.4 H12 57-Layer Standalone Fused QK+RoPE+KV" in md
    assert "### 12.5 H12 57-Layer Shared Plan vs Per-Layer Prep" in md
    assert len(payload["H12"]["fused_qk_op_bench"]) == 1
    assert len(payload["H12"]["prep_bench"]) == 1

    report = unified.build_unified_report([run_dir])
    assert len(report["h12_spatial"]["requests"]) == 3
    assert len(report["h12_spatial"]["fused_qk_op_bench"]) == 1
    assert len(report["h12_spatial"]["prep_bench"]) == 1
    unified_md = unified.render_markdown(report)
    assert "### 6.2 " not in unified_md
    assert "### 6.3 H12 57-Layer Standalone Fused QK+RoPE+KV Microbenchmark" in unified_md
    assert "### 6.4 H12 57-Layer Shared Plan vs Per-Layer Prep Microbenchmark" in unified_md
    assert "3.18x" in unified_md
    assert "55.00x" in unified_md
