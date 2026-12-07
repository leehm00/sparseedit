"""Exercise v5's GPU-free launch plan and H4 leakage gates."""
import importlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
TRACK = ROOT / "h20_v5_staging/track_h"
if not TRACK.exists():
    ROOT = Path(__file__).resolve().parents[2]
    TRACK = ROOT / "track_h"
sys.path[:0] = [str(TRACK), str(ROOT / "scripts"), str(ROOT / "source")]


def test_h20_dry_run_covers_all_requested_arms():
    plan = json.loads(subprocess.check_output(
        ["bash", str(TRACK / "run_h20.sh"), "--dry-run"], text=True,
    ))
    assert plan["hardware"]["gpu_count"] == 1
    h1, h2, h3, h4 = (plan["stages"][stage] for stage in ("H1", "H2", "H3", "H4"))
    assert h1["resolutions"] == h2["online_resolutions"] == h2["idle_prewarm_resolutions"] == [768, 1024]
    assert h1["fixed_arms"] == [
        "dense", "dense_graph", "direct", "ready", "cond_persist_b1", "varlen_joint_cfg_b2",
    ]
    assert h1["sparse_cfg"]["varlen_joint_cfg_b2"] == h1["sparse_cfg"]["online_kb"]
    assert h2["resolutions"] == [768, 1024, 1536]
    assert h2["fixed_arms"] == ["dense", "direct", "standard_fastops", "sparseedit_pack", "sparseedit_pad64"]
    assert h2["online_arms"] == ["dense", "online_pack", "online_pad64"]
    assert h3["online_arms"] == ["dense", "online_kb"]
    assert h4["models"] == ["flux", "qwen"]
    assert h4["calibration_budgets_pct"] == [10, 20, 35]


def test_flux_launch_options_keep_both_optimization_layers():
    stage = importlib.import_module("run_stage")
    for arm, cap, mode in [
        ("sparseedit_pack", None, "batched"), ("sparseedit_pad64", 64, "batched"),
        ("online_pack", None, "budget"), ("online_pad64", 64, "budget"),
    ]:
        _, flags = stage.flux_options(.2, arm, "trace.json" if mode == "batched" else None)
        assert flags.get("sparseedit_active_text_tokens") == cap
        assert flags["sparseedit_cfg_execution"] == mode
        assert flags["sparseedit_template_capacity"] == (3 if mode == "budget" else 1)
        assert flags["sparseedit_pack_projection"] is True


def test_h4_rejects_foreign_uuid():
    scorer = importlib.import_module("score_h20_v5")
    with pytest.raises(ValueError, match="UUID"):
        scorer.check_session_devices(["GPU-a", "GPU-b"])


def test_trajectory_and_amortization_use_measured_session():
    scorer = importlib.import_module("score_h20_v5")
    first = [dict(action="sparse", indices=[1, 2]), dict(action="reuse", indices=[])]
    second = [dict(action="sparse", indices=[2, 3]), dict(action="reuse", indices=[])]
    assert scorer.trajectory_difference(first, second)["first_divergence_step"] == 0
    flops = dict(request_wall_ms=1000, sparse_step_ms=20, sparse_steps=10)
    cold = dict(request_wall_ms=1070, sparse_step_ms=15, capture_wall_ms=120, capture_trials=1)
    hot = dict(request_wall_ms=950, sparse_step_ms=15, capture_wall_ms=0, capture_trials=0)
    session = scorer.session_summary(flops, cold, [hot, hot])
    assert session["r_star"] == 3
    assert session["measured_r_star"] == 3
    assert session["steady_request_wall_ms"] == 950
    assert session["cold_request_wall_ms"] == 1070


def test_online_quality_uses_dense_clip_and_exploratory_serial_lpips():
    scorer = importlib.import_module("score_h20_v5")
    rows = [dict(source_id="a", lpips_dense=.0019, clip_online=.24, clip_dense=.2405,
                 lpips_serial=.013)]
    verdict = scorer.online_quality_gate(rows)
    assert verdict["status"] == "PASS"
    assert verdict["exploratory_serial"]["status"] == "FAIL"
    rows[0]["clip_online"] = .239
    assert scorer.online_quality_gate(rows)["status"] == "FAIL"


def test_h4_predicts_with_counts_and_cal3_only():
    scorer = importlib.import_module("score_h20_v5")
    gpu = {"gpu_uuid": "GPU-calibration"}
    cal = [
        dict(**gpu, source_id=f"cal{index}", ratio=budget / 100, budget_pct=budget,
             sparse_ms=100 + budget, dense_ms=250, outside_ms=150, reuse_ms=1,
             capture_dispatch_ms=0)
        for budget in (10, 20, 35) for index in range(3)
    ]
    holdout = [
        dict(**gpu, source_id=f"test{index}", ratio=.2, wall_ms=3967,
             dense_steps=9, sparse_steps=12, reuse_steps=7, graph_trial_steps=1)
        for index in range(48)
    ]
    result = scorer.predict_group(cal, holdout)
    assert result["validation"]["mape_pct"] == pytest.approx(0)
    holdout[0]["source_id"] = "cal0"
    with pytest.raises(ValueError, match="overlap|disjoint|leak"):
        scorer.predict_group(cal, holdout)
