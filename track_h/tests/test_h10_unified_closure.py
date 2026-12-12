# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Track H H10 unified H20 attribution, D1/D2/D3, NCU fallback, and scorers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn


def test_h10_stage_definition_and_shard_filtering(tmp_path: Path) -> None:
    import gpu_pool
    import run_track_h

    h10 = run_track_h.STAGES["H10"]
    shards = h10["shards"]
    assert len(shards) == 13
    for entry in shards:
        name = f"H10-{entry['key']}"
        assert name in gpu_pool.WORKLOAD_PRIORITY
        assert entry["resolution"] in (768, 1024)
        assert entry["model"] in ("flux", "qwen", "longcat")

    requested = [
        "qwen-traj-masked-768",
        "qwen-traj-masked-1024",
        "selector-late-768",
        "longcat-warm-1024",
        *[entry["key"] for entry in shards],
    ]
    filtered_stages, selected_stages = run_track_h.filter_stage_shards(["H9", "H10"], requested)
    assert filtered_stages == ["H9", "H10"]
    assert len(selected_stages["H9"]["shards"]) == 4
    assert len(selected_stages["H10"]["shards"]) == 13

    jobs = gpu_pool.workloads(selected_stages, include_ncu=True)
    assert len(jobs) == 18
    assert jobs[-1]["stage"] == "H5" or any(j["stage"] == "H5" for j in jobs)

    with pytest.raises(ValueError, match="unknown or unselected shard"):
        run_track_h.filter_stage_shards(["H10"], ["nonexistent-shard"])


def test_perlayer_config_and_token_selection() -> None:
    from vllm_omni.diffusion.models.flux.acceleration import FluxKontextAccelerationConfig
    from vllm_omni.diffusion.models.flux.per_layer_topk import (
        PER_LAYER_MODES,
        FluxPerLayerTopKState,
        select_per_layer_tokens,
    )
    from vllm_omni.diffusion.models.flux.acceleration import FluxSparseKVCache

    for mode in PER_LAYER_MODES:
        cfg = FluxKontextAccelerationConfig.from_extra_args(
            {
                "flux_acceleration_method": "sparseedit_perlayer",
                "sparseedit_per_layer_mode": mode,
                "sparseedit_ratio": 0.2,
                "sparseedit_warmup_steps": 8,
                "sparseedit_refresh_interval": 15,
            },
            num_inference_steps=28,
        )
        assert cfg.uses_custom_transformer_path
        md = cfg.to_metadata()
        assert md["sparseedit_per_layer_mode"] == mode
        assert md["sparseedit_ratio"] == 0.2

    with pytest.raises(ValueError, match="sparseedit_per_layer_mode"):
        FluxKontextAccelerationConfig(
            method="sparseedit_perlayer",
            sparseedit_per_layer_mode="invalid_mode",
        )

    cur = torch.zeros((1, 16, 8), dtype=torch.float32)
    prev = torch.zeros((1, 16, 8), dtype=torch.float32)
    cur[0, 5] = 4.0
    cur[0, 10] = 3.0
    cur[0, 2] = 2.0
    idx_raw, _ = select_per_layer_tokens(
        cur, prev, active_count=3, mode="per_layer_raw", grid_height=4, grid_width=4
    )
    assert idx_raw.tolist() == [[2, 5, 10]]

    idx_ann, _ = select_per_layer_tokens(
        cur, prev, active_count=3, mode="per_layer_annealed", step=27, grid_height=4, grid_width=4
    )
    assert idx_ann.shape == (1, 3)

    state = FluxPerLayerTopKState(
        mode="per_layer_raw",
        kv_cache=FluxSparseKVCache(),
        generated_token_count=16,
        reference_token_count=16,
        active_count=3,
        grid_height=4,
        grid_width=4,
        num_dual_layers=2,
        num_single_layers=2,
    )
    state.begin_step(8, kv_action="update_active")
    state.prev_hidden[("dual", 0)] = torch.zeros((1, 16, 8))
    state.prev_hidden[("dual", 1)] = torch.ones((1, 16, 8)) * 0.5
    h0 = torch.zeros((1, 16, 8))
    h0[0, :3] = 2.0
    h1 = torch.zeros((1, 16, 8))
    h1[0, 10:13] = 5.0
    assert state.select_layer_indices("dual", 0, h0).tolist() == [[0, 1, 2]]
    assert state.select_layer_indices("dual", 1, h1).tolist() == [[10, 11, 12]]
    jacc = state.jaccard_summary()
    assert jacc["layer_pairs"] == 1
    assert jacc["layer_to_layer_mean"] == 0.0


def test_diffuse_per_layer_topk_28_steps_cfg_and_jaccard() -> None:
    from vllm_omni.diffusion.models.flux.acceleration import (
        FluxKontextAccelerationConfig,
        with_acceleration_context,
    )
    from vllm_omni.diffusion.models.flux.per_layer_topk import (
        FluxPerLayerTopKState,
        diffuse_flux_per_layer_topk,
        forward_per_layer_blocks,
        resolve_perlayer_image_kv,
    )

    class _MiniBlock(nn.Module):
        def __init__(self, dim: int, layer_bias: float) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(layer_bias))
            self.proj = nn.Linear(dim, dim, bias=False)
            nn.init.eye_(self.proj.weight)

        def forward(
            self,
            *,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            temb: torch.Tensor,
            image_rotary_emb=None,
            joint_attention_kwargs=None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del temb, image_rotary_emb
            state: FluxPerLayerTopKState = joint_attention_kwargs["_flux_acceleration_context"]
            stream, layer_idx = state.resolve_layer()
            # Project lightweight synthetic K/V for image tokens (+ text for single stream)
            img_kv = self.proj(hidden_states).unsqueeze(2)  # [B, S_img, 1, D]
            if stream == "single":
                text_kv = self.proj(encoder_hidden_states).unsqueeze(2)
                kv = torch.cat([text_kv, img_kv], dim=1)
                combined_in = torch.cat([encoder_hidden_states, hidden_states], dim=1)
                k_out, _ = resolve_perlayer_image_kv(
                    kv, kv, hidden_states=combined_in, encoder_hidden_states=None, context=state
                )
                assert k_out.shape[1] == encoder_hidden_states.shape[1] + state.full_image_token_count
            else:
                k_out, _ = resolve_perlayer_image_kv(
                    img_kv, img_kv, hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, context=state
                )
                assert k_out.shape[1] == state.full_image_token_count
            # Inject layer-dependent signal so raw per-layer selection naturally diverges across depths
            pos_factor = (torch.arange(hidden_states.shape[1], device=hidden_states.device).float() + 1.0)[None, :, None]
            updated = hidden_states + 0.05 * self.scale * torch.sin(pos_factor * 0.3) + 0.02 * self.proj(hidden_states)
            return encoder_hidden_states * 0.99, updated

    class _MiniTransformer(nn.Module):
        def __init__(self, dim: int = 8) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([_MiniBlock(dim, 1.0), _MiniBlock(dim, 2.5)])
            self.single_transformer_blocks = nn.ModuleList([_MiniBlock(dim, -1.5), _MiniBlock(dim, 3.0)])

        def forward(
            self,
            *,
            hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            guidance: torch.Tensor | None,
            pooled_projections: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            txt_ids: torch.Tensor,
            img_ids: torch.Tensor,
            joint_attention_kwargs=None,
            return_dict: bool = False,
        ) -> torch.Tensor:
            del guidance, pooled_projections, return_dict
            state: FluxPerLayerTopKState = joint_attention_kwargs["_flux_acceleration_context"]
            state.set_text_rows(txt_ids.shape[0], txt_ids.device)
            full_cnt = txt_ids.shape[0] + state.full_image_token_count
            state.full_rotary_emb = (
                torch.ones((full_cnt, hidden_states.shape[-1])),
                torch.zeros((full_cnt, hidden_states.shape[-1])),
            )
            temb = timestep.unsqueeze(-1).expand(-1, hidden_states.shape[-1])
            rotary = None if state.needs_per_layer_residual_stream and state.kv_action == "update_active" else (
                torch.ones((txt_ids.shape[0] + img_ids.shape[0], hidden_states.shape[-1])),
                torch.zeros((txt_ids.shape[0] + img_ids.shape[0], hidden_states.shape[-1])),
            )
            _enc, out_h = forward_per_layer_blocks(
                self, hidden_states, encoder_hidden_states, temb, rotary, joint_attention_kwargs, state
            )
            return out_h * 0.1

    class _DummyScheduler:
        def set_begin_index(self, idx: int) -> None:
            self.begin = idx

    class _MiniPipeline:
        def __init__(self) -> None:
            self.vae_scale_factor = 8
            self.joint_attention_kwargs = None
            self.transformer = _MiniTransformer()
            self.scheduler = _DummyScheduler()

        def predict_noise(self, **kwargs):
            return self.transformer(**kwargs)

        def combine_cfg_noise(self, pos, neg, scale, cfg_normalize=False):
            del cfg_normalize
            return neg + scale * (pos - neg)

        def scheduler_step_maybe_with_cfg(self, noise_pred, t, latents, do_true_cfg):
            del do_true_cfg
            return latents - 0.01 * (t / 1000.0) * noise_pred

    timesteps = torch.linspace(1000.0, 40.0, 28)
    for mode in ("layer_shared", "per_layer_raw", "per_layer_annealed"):
        for do_cfg in (False, True):
            pipe = _MiniPipeline()
            cfg = FluxKontextAccelerationConfig(
                method="sparseedit_perlayer",
                sparseedit_per_layer_mode=mode,
                sparseedit_ratio=0.25,
                sparseedit_warmup_steps=8,
                sparseedit_refresh_interval=15,
            )
            gen = torch.Generator().manual_seed(42)
            latents = torch.randn((1, 16, 8), generator=gen)
            image_latents = torch.randn((1, 16, 8), generator=gen)
            latent_ids = torch.zeros((32, 3))
            text_ids = torch.zeros((6, 3))
            prompt_embeds = torch.randn((1, 6, 8), generator=gen)
            out = diffuse_flux_per_layer_topk(
                pipe,
                config=cfg,
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=torch.zeros((1, 8)),
                negative_prompt_embeds=prompt_embeds * 0.5 if do_cfg else None,
                negative_pooled_prompt_embeds=torch.zeros((1, 8)) if do_cfg else None,
                latents=latents,
                image_latents=image_latents,
                latent_ids=latent_ids,
                text_ids=text_ids,
                negative_text_ids=text_ids if do_cfg else None,
                timesteps=timesteps,
                do_true_cfg=do_cfg,
                guidance=None,
                true_cfg_scale=4.0 if do_cfg else 1.0,
                height=64,
                width=64,
            )
            assert out.shape == (1, 16, 8)
            assert torch.isfinite(out).all()
            md = pipe._last_flux_acceleration_metadata
            assert (md["summary"]["dense_steps"], md["summary"]["sparse_steps"], md["summary"]["reuse_steps"]) == (9, 19, 0)
            jacc = md["jaccard_summary"]
            if mode == "layer_shared":
                assert jacc["layer_to_layer_mean"] == pytest.approx(1.0)
            else:
                assert 0.0 <= jacc["layer_to_layer_mean"] <= 1.0
                assert 0.0 <= jacc["step_to_step_mean"] <= 1.0


def test_tensor_budget_controller_d2_modes() -> None:
    from vllm_omni.diffusion.models.flux.paper_budget import TensorBudgetController

    sigmas = [1.0 - i / 28.0 for i in range(29)]
    lat = torch.ones((1, 16, 4))
    hist = [torch.ones((1, 16, 4)), torch.ones((1, 16, 4)) * 1.001]

    # 1. max_consecutive_reuse = 0 disables reuse completely (9/19/0)
    c_no_reuse = TensorBudgetController(sigmas, max_consecutive_reuse=0)
    for step in range(28):
        if step == 8:
            c_no_reuse.bind_profile("aggressive", warmup=8)
        dec = c_no_reuse.decide(step, lat, hist)
        assert dec.action != "reuse"
    assert c_no_reuse.metadata()["action_counts"] == {"dense": 9, "sparse": 19, "reuse": 0}

    # 2. fixed_reuse_steps explicitly controls reuse steps
    fixed_steps = (9, 11, 13, 15, 17, 19, 21, 25, 27)
    c_fixed = TensorBudgetController(sigmas, fixed_reuse_steps=fixed_steps)
    actions = []
    for step in range(28):
        if step == 8:
            c_fixed.bind_profile("aggressive", warmup=8)
        actions.append(c_fixed.decide(step, lat, hist).action)
    assert tuple(i for i, a in enumerate(actions) if a == "reuse") == fixed_steps
    assert c_fixed.metadata()["action_counts"] == {"dense": 9, "sparse": 10, "reuse": 9}

    # 3. disable_refresh turns step 23 sparse/reuse instead of dense (dense=8)
    c_no_ref = TensorBudgetController(sigmas, disable_refresh=True, max_consecutive_reuse=0)
    for step in range(28):
        if step == 8:
            c_no_ref.bind_profile("conservative", warmup=8)
        c_no_ref.decide(step, lat, hist)
    assert c_no_ref.metadata()["action_counts"] == {"dense": 8, "sparse": 20, "reuse": 0}
    assert c_no_ref.metadata()["disable_refresh"] is True


def test_qwen_eager_fixed_trace_routing_and_ncu_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ncu_step
    import run_stage

    assert len(ncu_step.ALL_FLUX_NCU_TARGETS) == 5
    method, opts, check_b = ncu_step._flux_case_options("sparseedit_pack_noproj", 0.2, Path("/tmp/t.json"))
    assert method == "sparseedit"
    assert opts["sparseedit_pack_projection"] is False
    assert check_b is False

    # Force fallback mode without CUDA to test fallback metadata & json wiring cleanly
    monkeypatch.setattr("shutil.which", lambda _name: None)
    monkeypatch.setattr(
        ncu_step,
        "_collect_torch_profiler_fallback",
        lambda targets, model, flux_model, out, env: (
            (out / "torch_profiler_fallback.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "kind": "h5_torch_profiler_fallback",
                        "step": 10,
                        "targets": [t[0] for t in targets],
                        "profiles": {
                            t[0]: {
                                "cuda_time_total_ms": 12.5,
                                "cpu_time_total_ms": 14.0,
                                "top_ops": [{"name": "flash_attn_fwd"}, {"name": "aten::mm"}],
                            }
                            for t in targets
                        },
                    }
                ),
                encoding="utf-8",
            ),
            {t[0]: "PASS" for t in targets},
        )[-1],
    )
    flux_dir = tmp_path / "flux_m"
    flux_dir.mkdir()
    h5_out = tmp_path / "H5"
    status = ncu_step.run(
        tmp_path / "qwen_m", h5_out, {"CUDA_VISIBLE_DEVICES": "GPU-0"}, flux_model=flux_dir, fallback_mode="force"
    )
    assert status == "PASS"
    comp = json.loads((h5_out / "completion.json").read_text())
    assert comp["fallback_mode"] == "torch_profiler"
    assert len(comp["arms"]) == 11

    # Verify masked_joint_cfg_b2_eager routes through H20QwenDenoiser with online=False, variant="eager"
    seen_init = {}

    class _FakeH20QwenDenoiser:
        step = 27
        branch_order: list = []

        def __init__(self, pipeline, config, **kwargs):
            seen_init.update(kwargs)
            self.graph = kwargs["variant"] == "graph"
            self.joint_cfg = True

        def release_context(self):
            pass

        def run(self, **kwargs):
            del kwargs
            raise StopIteration("stop after init check")

    from contextlib import nullcontext
    import qwen_session
    import track_h_qwen.native as native_mod

    monkeypatch.setattr(qwen_session, "H20QwenDenoiser", _FakeH20QwenDenoiser)
    monkeypatch.setattr(run_stage, "check_no_foreign_cuda_process", lambda: None)
    monkeypatch.setattr(native_mod, "patch", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    fake_pipe = SimpleNamespace(vae=SimpleNamespace(decode=lambda *a, **kw: None))
    with pytest.raises(StopIteration):
        run_stage.qwen_sparse(
            torch,
            fake_pipe,
            {},
            None,
            "edit",
            tmp_path,
            0.2,
            "masked_joint_cfg_b2_eager",
            None,
        )
    assert seen_init["variant"] == "eager"
    assert seen_init["compact_attention"] == "masked"
    assert seen_init["online"] is False


def test_h10_unified_tables_summarize_and_clip_discovery(tmp_path: Path) -> None:
    from PIL import Image
    import score_h20_unified_tables as unified
    import score_table1_clip_h20 as sc
    import summarize_h20_run as summ

    run_ref = tmp_path / "run_ref"
    run_h10 = tmp_path / "run_h10"

    def _mk_png(path: Path, rgb: tuple[int, int, int]) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), rgb).save(path)
        import hashlib

        return hashlib.sha256(path.read_bytes()).hexdigest()

    # Create synthetic H2/FLUX reference (dense cal3 + online_heldout) and H10 shards
    tags = ["tag_0", "tag_1", "tag_2"]
    h2_rows = []
    for idx, tag in enumerate(tags):
        p_d = run_ref / "H2" / "768" / "online_heldout" / tag / "dense.png"
        sha_d = _mk_png(p_d, (20 + idx, 40, 60))
        h2_rows.append(
            {
                "case_tag": tag,
                "source_id": f"src_{idx}",
                "gpu_uuid": "GPU-0",
                "resolution": 768,
                "split": "online_heldout",
                "ratio": 1.0,
                "effective_ratio": 1.0,
                "budget_pct": 100,
                "repetition": 0,
                "arm": "dense",
                "request_wall_ms": 42000.0,
                "computed_forward_ms": 40000.0,
                "request_overhead_ms": 2000.0,
                "full_steps": 28,
                "sparse_steps": 0,
                "reuse_steps": 0,
                "sparse_step_ms": 1500.0,
                "dense_step_ms": 1500.0,
                "reuse_step_ms": 0.0,
                "capture_trials": 0,
                "capture_wall_ms": 0.0,
                "png": str(p_d.relative_to(run_ref / "H2")),
                "png_sha256": sha_d,
            }
        )
        # Also online_pad64 in H2 for D2 comparison
        p_o = run_ref / "H2" / "768" / "online_heldout" / tag / "online_pad64.png"
        sha_o = _mk_png(p_o, (21 + idx, 40, 60))
        h2_rows.append(
            {
                **h2_rows[-1],
                "arm": "online_pad64",
                "ratio": 0.2,
                "effective_ratio": 0.2,
                "budget_pct": 20,
                "request_wall_ms": 13500.0,
                "computed_forward_ms": 12800.0,
                "request_overhead_ms": 700.0,
                "full_steps": 9,
                "sparse_steps": 13,
                "reuse_steps": 6,
                "sparse_step_ms": 182.0,
                "png": str(p_o.relative_to(run_ref / "H2")),
                "png_sha256": sha_o,
            }
        )
    (run_ref / "H2").mkdir(parents=True, exist_ok=True)
    (run_ref / "H2" / "requests.json").write_text(json.dumps(h2_rows), encoding="utf-8")
    (run_ref / "H2" / "completion.json").write_text(json.dumps({"status": "PASS", "gpu_uuid": "GPU-0"}))

    # Populate H10 shards: fixed48-flux-768, perlayer-768, regret-grid-qwen-768, regret-grid-longcat-1024
    f48_dir = run_h10 / "H10" / "shards" / "fixed48-flux-768"
    f48_rows = []
    for idx, tag in enumerate(tags):
        p_dir = f48_dir / "768" / "online_heldout" / tag / "direct.png"
        sha_dir = _mk_png(p_dir, (50 + idx, 80, 100))
        p_pack = f48_dir / "768" / "online_heldout" / tag / "pack.png"
        sha_pack = _mk_png(p_pack, (50 + idx, 80, 100))
        for arm, p_path, p_sha, wall, comp in (
            ("direct", p_dir, sha_dir, 23000.0, 22000.0),
            ("sparseedit_pack", p_pack, sha_pack, 20000.0, 19000.0),
        ):
            f48_rows.append(
                {
                    "case_tag": tag,
                    "source_id": f"src_{idx}",
                    "gpu_uuid": "GPU-0",
                    "resolution": 768,
                    "split": "online_heldout",
                    "ratio": 0.2,
                    "effective_ratio": 0.2,
                    "budget_pct": 20,
                    "repetition": 0,
                    "arm": arm,
                    "request_wall_ms": wall,
                    "computed_forward_ms": comp,
                    "request_overhead_ms": wall - comp,
                    "full_steps": 9,
                    "sparse_steps": 19,
                    "reuse_steps": 0,
                    "sparse_step_ms": 285.0 if arm == "sparseedit_pack" else 425.0,
                    "dense_step_ms": 1650.0,
                    "reuse_step_ms": 0.0,
                    "capture_trials": 0,
                    "capture_wall_ms": 0.0,
                    "png": str(p_path.relative_to(f48_dir)),
                    "png_sha256": p_sha,
                }
            )
    (f48_dir / "requests.json").write_text(json.dumps(f48_rows), encoding="utf-8")
    (f48_dir / "equivalence_summary.json").write_text(
        json.dumps(
            {
                "reference_arm": "direct",
                "arms": {"sparseedit_pack": {"matched": 3, "total": 3, "all_exact": True}},
                "all_exact": True,
            }
        ),
        encoding="utf-8",
    )

    # H10 perlayer-768
    pl_dir = run_h10 / "H10" / "shards" / "perlayer-768"
    pl_rows = []
    for arm, wall, jacc in (
        ("perlayer_layer_shared", 22500.0, 1.0),
        ("perlayer_raw", 26800.0, 0.34),
        ("perlayer_annealed", 27100.0, 0.48),
    ):
        p_pl = pl_dir / "768" / "online_heldout" / "tag_0" / f"{arm}.png"
        sha_pl = _mk_png(p_pl, (60, 70, 80))
        pl_rows.append(
            {
                "case_tag": "tag_0",
                "source_id": "src_0",
                "gpu_uuid": "GPU-0",
                "resolution": 768,
                "split": "online_heldout",
                "ratio": 0.2,
                "effective_ratio": 0.2,
                "budget_pct": 20,
                "repetition": 0,
                "arm": arm,
                "request_wall_ms": wall,
                "computed_forward_ms": wall - 500.0,
                "request_overhead_ms": 500.0,
                "full_steps": 9,
                "sparse_steps": 19,
                "reuse_steps": 0,
                "sparse_step_ms": wall / 30.0,
                "dense_step_ms": 1650.0,
                "reuse_step_ms": 0.0,
                "capture_trials": 0,
                "capture_wall_ms": 0.0,
                "layer_to_layer_jaccard": jacc,
                "step_to_step_jaccard": jacc,
                "png": str(p_pl.relative_to(pl_dir)),
                "png_sha256": sha_pl,
            }
        )
    (pl_dir / "requests.json").write_text(json.dumps(pl_rows), encoding="utf-8")
    (pl_dir / "perlayer_summary.json").write_text(
        json.dumps(
            {
                "resolution": 768,
                "formal": True,
                "arms": {
                    "perlayer_layer_shared": {"n": 1, "median_wall_ms": 22500.0, "median_sparse_step_ms": 750.0, "mean_layer_to_layer_jaccard": 1.0, "mean_step_to_step_jaccard": 1.0},
                    "perlayer_raw": {"n": 1, "median_wall_ms": 26800.0, "median_sparse_step_ms": 893.0, "mean_layer_to_layer_jaccard": 0.34, "mean_step_to_step_jaccard": 0.34},
                },
            }
        ),
        encoding="utf-8",
    )

    # H10 regret-grid-qwen-768: eager is faster at R=1 because graph has cold capture tax 4000ms,
    # whereas graphed masked_joint_cfg_b2 wins at R=12!
    rq_dir = run_h10 / "H10" / "shards" / "regret-grid-qwen-768"
    rq_rows = []
    for arm, rep, wall, cap, ct in (
        ("ready", 0, 23000.0, 0.0, 0),
        ("masked_joint_cfg_b2_eager", 0, 19500.0, 0.0, 0),
        ("masked_joint_cfg_b2", 0, 22500.0, 4000.0, 2),
        ("masked_joint_cfg_b2", 1, 18500.0, 0.0, 0),
        ("varlen_joint_cfg_b2", 0, 23500.0, 4000.0, 2),
        ("varlen_joint_cfg_b2", 1, 19600.0, 0.0, 0),
    ):
        p_rq = rq_dir / "768" / "regret_indep6" / "tag_0" / f"{arm}_r{rep}.png"
        sha_rq = _mk_png(p_rq, (10, 20, 30))
        rq_rows.append(
            {
                "case_tag": "tag_0",
                "source_id": "src_0",
                "gpu_uuid": "GPU-0",
                "resolution": 768,
                "split": "regret_indep6",
                "ratio": 0.2,
                "effective_ratio": 0.2,
                "budget_pct": 20,
                "repetition": rep,
                "arm": arm,
                "request_wall_ms": wall,
                "computed_forward_ms": wall - cap - 300.0,
                "request_overhead_ms": 300.0,
                "full_steps": 9,
                "sparse_steps": 19,
                "reuse_steps": 0,
                "sparse_step_ms": 150.0,
                "dense_step_ms": 1600.0,
                "reuse_step_ms": 0.0,
                "capture_trials": ct,
                "capture_wall_ms": cap,
                "png": str(p_rq.relative_to(rq_dir)),
                "png_sha256": sha_rq,
            }
        )
    rq_rows = [
        dict(row, source_id=f"{split}_{idx}", case_tag=f"{split}_{idx}", split=split)
        for split, size in (("regret_cal3", 3), ("regret_indep6", 6))
        for idx in range(size)
        for row in rq_rows
    ]
    (rq_dir / "requests.json").write_text(json.dumps(rq_rows), encoding="utf-8")
    (rq_dir / "regret_grid.json").write_text(
        json.dumps({"cells": [{"budget_pct": 20, "arm": "masked_joint_cfg_b2", "n_warm": 1, "median_wall_ms": 18500.0}]}),
        encoding="utf-8",
    )

    # Also test H5 torch_profiler_fallback rendering in summarize_h20_run.py
    h5_dir = run_h10 / "H5"
    h5_dir.mkdir(parents=True)
    (h5_dir / "completion.json").write_text(json.dumps({"status": "PASS", "fallback_mode": "torch_profiler", "arms": {"flux_k20_pack": "PASS"}}))
    (h5_dir / "torch_profiler_fallback.json").write_text(
        json.dumps({"profiles": {"flux_k20_pack": {"cuda_time_total_ms": 145.2, "cpu_time_total_ms": 150.0, "top_ops": [{"name": "gemm"}]}}})
    )

    report = unified.build_unified_report([run_ref, run_h10])
    md_unified = unified.render_markdown(report)
    assert "## 1. H20 3-Model Fixed-Trace N=48 Attribution" in md_unified
    assert "## 4. PyGim-Style Discrete Selection Regret" in md_unified
    assert report["layer1_equivalence"][0]["matched"] == 3
    r1 = next(x for x in report["selection_regret"] if x["horizon_R"] == 1)
    r12 = next(x for x in report["selection_regret"] if x["horizon_R"] == 12)
    assert r1["oracle_best_arm"] == "masked_joint_cfg_b2_eager"
    assert r1["model_selected_arm"] == "masked_joint_cfg_b2_eager"
    assert r1["model_regret"] == pytest.approx(0.0)
    assert r1["simple_heuristic_regret"] > 0.1
    assert r12["oracle_best_arm"] == "masked_joint_cfg_b2"
    assert r12["model_selected_arm"] == "masked_joint_cfg_b2"
    assert r12["model_regret"] == pytest.approx(0.0)

    summary_md, summary_payload = summ.summarize_run(run_h10, ref_run=run_ref, enable_psnr=True)
    assert "### 7.3 Step-10 torch.profiler Fallback Rollup" in summary_md
    assert "## 10. H10 Unified H20 Attribution" in summary_md
    assert summary_payload["H10"]["H10_flux_requests"]

    # Verify CLIP scorer H10 parsing & model inference
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    configs = sc._parse_schema_d_track_h(
        run_h10,
        ref_run_dir=run_ref,
        assets_dir=assets_dir,
        gedit_dataset=None,
    )
    by_id = {c.config_id: c for c in configs}
    assert "H10|r768|online_heldout|k20|sparseedit_pack" in by_id
    assert by_id["H10|r768|online_heldout|k20|sparseedit_pack"].model == "FLUX.1 Kontext Dev"
    assert by_id["H10|r768|regret_indep6|k20|masked_joint_cfg_b2"].model == "Qwen-Image-Edit"
    loaded_rows = by_id["H10|r768|online_heldout|k20|sparseedit_pack"].load_rows()
    assert len(loaded_rows) == 3
    assert all(r.dense_path is not None and r.dense_path.is_file() for r in loaded_rows)
