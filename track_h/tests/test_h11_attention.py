# SPDX-License-Identifier: Apache-2.0
"""H20 scoring and Qwen backend controls, without model weights."""

import json
from types import SimpleNamespace

import pytest
import torch

import gpu_pool
import h10_unified_h20 as h10
import h11_qwen_attention as h11
import run_stage
import run_track_h
import score_h20_unified_tables as unified


def test_h11_plan_and_single_shard():
    assert "H11" not in run_track_h.DEFAULT_STAGES
    _, selected = run_track_h.filter_stage_shards(["H11"], ["qwen-attention-1024"])
    jobs = gpu_pool.workloads(selected, include_ncu=False)
    assert [(job["name"], job["model"]) for job in jobs] == [("H11-qwen-attention-1024", "qwen")]


def test_real_record_flows_to_equivalence_and_regret_grid(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1")
    case = dict(case_tag="tag", source_pixel_sha256="s1", instruction="edit")
    rows = []
    for arm in ("direct", "ready"):
        target = run_stage.cell(tmp_path, 768, "online_heldout", 0.2, 0, "tag", arm)
        (target / "output.png").write_bytes(b"png")
        rows.append(
            run_stage.record(
                target,
                case=case,
                side=768,
                split="online_heldout",
                ratio=0.2,
                rep=0,
                arm=arm,
                wall=15,
                timing={},
                out=tmp_path,
            )
        )
    assert h10._check_byte_exact_equivalence(rows, ref_arm="direct", compare_arms=("ready",))["all_exact"]
    assert h10._summarize_regret_grid(rows, [])["cells"][0]["budget_pct"] == 20


def timing(i, arm, split, ratio=0.2):
    return dict(
        _model="qwen",
        resolution=768,
        source_id=str(i),
        case_tag=str(i),
        gpu_uuid="GPU-1",
        instruction="edit",
        ratio=ratio,
        effective_ratio=ratio,
        budget_pct=round(100 * ratio),
        repetition=0,
        arm=arm,
        split=split,
        capture_trials=0,
        capture_wall_ms=0,
        trace_id="abc",
        png_sha256="def",
        sparse_step_ms=30 + ratio * 600,
        dense_step_ms=1600,
        reuse_step_ms=0.1,
        full_steps=9,
        sparse_steps=7,
        reuse_steps=12,
        request_overhead_ms=100,
        request_wall_ms=15551.2,
    )


def test_prediction_uses_matching_stage_uuid_and_real_calibration_schema():
    fixed = [timing(i, h11.MASKED, "cal3", ratio) for ratio in (0.1, 0.2, 0.35) for i in range(3)]
    held = [timing(i, "online_kb_masked", "online_cal3" if i < 3 else "online_heldout") for i in range(51)]
    merged = dict(stages={"H8": fixed + held, "H10": [dict(r, gpu_uuid="GPU-3") for r in fixed]})
    (result,) = unified.compute_expanded_h4_prediction(merged)
    assert result["mape_pct"] == pytest.approx(0)
    assert result["n_cal"] == 9 and result["n_heldout"] == 48
    held[-1]["gpu_uuid"] = "GPU-2"
    issues = []
    assert not unified.compute_expanded_h4_prediction(merged, issues)
    assert "UUID" in issues[0]


def test_regret_selection_is_blind_to_evaluation_and_tax_is_step_intercept():
    rows = [
        dict(
            timing(i, arm, "regret_cal3" if i < 3 else "regret_indep6", ratio),
            request_wall_ms=100 if (i < 3) == (arm == "ready") else 200,
        )
        for ratio in (0.1, 0.2, 0.35)
        for i in range(9)
        for arm in ("direct", "ready")
    ]
    merged = dict(stages={"H10": rows})
    assert {r["r_tax_pct"] for r in unified.compute_step_fits(merged)} == {5.0}
    scores = unified.compute_selection_regret(merged)
    assert len(scores) == 15
    assert all(
        r["model_selected_arm"] == "ready" and r["oracle_best_arm"] == "direct" and r["model_regret"] == 1
        for r in scores
    )
    rows[0]["source_id"] = rows[1]["source_id"] = "8"
    with pytest.raises(ValueError, match="overlap"):
        unified.compute_selection_regret(merged)


def test_paired_request_and_step_estimates_and_guards():
    rows = [timing(i, arm, "test") for i in range(3) for arm in h11.ONLINE]
    for row in rows[1::2]:
        row["sparse_step_ms"] *= 0.8
        row["request_wall_ms"] *= 0.99

    def compare(fixed=False):
        return h11.paired_results(
            rows, split="test", reference=h11.ONLINE[0], candidate=h11.ONLINE[1], expected=3, fixed=fixed
        )

    result = compare()
    assert result["sparse"]["change_pct"] == pytest.approx(-20)
    assert result["request"]["ci95_pct"] == pytest.approx([-1, -1])
    rows[0]["trace_id"] = "xyz"
    assert compare()["same_trajectory"] == 2
    with pytest.raises(ValueError, match="fixed attention"):
        compare(fixed=True)
    rows[-1]["gpu_uuid"] = "GPU-2"
    with pytest.raises(ValueError, match="same-UUID"):
        compare()
    rows.pop()
    with pytest.raises(ValueError, match="complete"):
        compare()


@pytest.mark.parametrize("formal", [False, True])
def test_h11_runner_and_reports(tmp_path, monkeypatch, formal):
    from contextlib import nullcontext
    from PIL import Image
    import summarize_h20_run as summary
    import score_table1_clip_h20 as scorer
    from track_h_qwen.frozen.qwen_image.sparseedit_native_runtime import QwenCompactPlan

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1")
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 92000)
    image = tmp_path / "input.png"
    Image.new("RGB", (4, 4)).save(image)

    def frozen(bundle, group):
        indices = range(3, 51) if group == "test" else range(51, 57) if "independent" in str(bundle) else range(3)
        return [
            dict(
                case_tag=str(i),
                input_path=image,
                source_pixel_sha256=str(i),
                input_sha256=run_stage.sha(image),
                instruction="edit",
            )
            for i in indices
        ]

    def stats(target):
        (target / "output.png").write_bytes(image.read_bytes())
        return {
            k: v
            for k, v in timing(0, "", "").items()
            if k != "request_wall_ms" and (k.endswith(("_ms", "_steps")) or k == "capture_trials")
        }

    def fake_sparse(torch, pipeline, kwargs, image, prompt, target, ratio, arm, trace, *, paired_graph_pool=False):
        assert paired_graph_pool == (trace is not None)
        if target.name.endswith("_cudnn"):
            raise RuntimeError("No available kernel. Aborting execution.")
        if arm != "ready":
            packed = arm in (h11.VARLEN, "online_kb")
            arena = SimpleNamespace(
                attention="varlen" if packed else "masked",
                attention_mask=None if packed else torch.ones(1),
                lengths={},
                context_lengths=(),
            )
            QwenCompactPlan.forward(SimpleNamespace(arena=arena, packed=packed, latents=torch.ones(2, 3)), "joint")
        return 16000, stats(target), SimpleNamespace(steps=[SimpleNamespace(action="sparse", indices=[1])])

    def fake_profile(*args, result_holder, **kwargs):
        result_holder["profile"] = dict(total_cuda_ms=1, top_kernels=[dict(category="attention", name="fmha")])
        return nullcontext()

    monkeypatch.setattr(h11, "frozen_cases", frozen)
    monkeypatch.setattr(h11, "check_no_foreign_cuda_process", lambda: None)
    monkeypatch.setattr(h11, "qwen_model", lambda *args: (SimpleNamespace(), {}))
    monkeypatch.setattr(
        h11, "importlib", SimpleNamespace(import_module=lambda _: SimpleNamespace(calculate_dimensions=None))
    )
    monkeypatch.setattr(h11, "_scheduler_step_profiler", fake_profile)
    monkeypatch.setattr(h11, "qwen_sparse", fake_sparse)
    monkeypatch.setattr(h11, "qwen_dense", lambda *args: (48000, stats(args[-2])))
    monkeypatch.setattr(torch, "Generator", lambda **kw: SimpleNamespace(manual_seed=lambda seed: None))
    monkeypatch.setattr(QwenCompactPlan, "forward", lambda plan, branch: None)
    shard = "qwen-attention-768"
    out = tmp_path / "H11" / "shards" / shard
    assert run_stage._execute_shard("H11", shard, out, tmp_path, formal) == "PASS"
    rows = json.loads((out / "requests.json").read_text())
    assert len(rows) == 15 + (144 if formal else 0)
    assert all(r["split"] != "profile" for r in rows)
    if formal:
        assert all(
            sum(row["arm"] == arm for row in rows if row["split"] == "online_heldout") == 48
            for arm in (*h11.ONLINE, "dense")
        )
    data, md = summary._summarize_h11(tmp_path, enable_psnr=False)
    assert "UNSUPPORTED" in md and "fmha" in md and data["shards"][shard]["formal"] == formal
    configs = scorer._parse_schema_d_track_h(tmp_path, ref_run_dir=None, assets_dir=tmp_path, gedit_dataset=None)
    assert configs and all(c.model == "Qwen-Image-Edit" for c in configs)
    if formal:
        cfg = next(c for c in configs if c.config_id == "H11|r768|online_heldout|k20|online_kb_masked")
        assert all(r.dense_path.is_file() for r in cfg.load_rows())
        report = unified.build_unified_report([tmp_path])
        assert len(report["online_main"]) == 2
        assert {r["speedup"] for r in report["online_main"]} == {3.0}
        assert "qwen-attention-768" in unified.render_markdown(report)


def test_main_table_rejects_cross_card_and_missing_dense():
    rows = [timing(i, arm, "online_heldout") for i in range(48) for arm in ("dense", *h11.ONLINE)]
    rows[0]["gpu_uuid"] = "GPU-2"
    issues = []
    assert not unified.online_main_table({"stages": {"H11": rows}}, issues)
    assert len(issues) == 2
    rows.pop(0)
    assert not unified.online_main_table({"stages": {"H11": rows}}, issues)
    assert "48 unique" in issues[-1]
