# SPDX-License-Identifier: Apache-2.0
import h2
import pytest


def test_h2_primary_arms_are_stable_with_opt_in_int8():
    assert h2.main_table_arms({}) == (
        "fresh_dense", "direct_eager", "standard_fastops_eager", "full", "joint_cfg", "encoder_disaggregated",
    )
    assert h2.main_table_arms({"include_int8_tradeoff": True}) == h2.main_table_arms({})


def test_h2_adds_only_the_explicit_frozen_warmup_cadence():
    assert h2.main_table_arms({"warmup_full_steps": [0, 4, 7]})[-1] == "semi_warmup_joint_cfg"
    with pytest.raises(ValueError, match="warmup"):
        h2.main_table_arms({"warmup_full_steps": [0, 4, 6]})



def test_encoder_memory_summary_requires_paired_pixels_and_measures_actual_denoise_savings():
    rows = [
        {"arm": "full", "partition": "calibration", "height": 1024, "active_ratio": .2, "case_tag": "tag",
         "status": "PASS", "repetition": 0, "output_sha256": "same", "request_wall_s": 20.0,
         "encoder_residency": {"peak_denoise_allocated_bytes": 100, "peak_denoise_reserved_bytes": 120}},
        {"arm": "encoder_disaggregated", "partition": "calibration", "height": 1024, "active_ratio": .2,
         "case_tag": "tag", "status": "PASS", "repetition": 0, "output_sha256": "same", "request_wall_s": 22.0,
         "encoder_residency": {"peak_denoise_allocated_bytes": 70, "peak_denoise_reserved_bytes": 80}},
    ]
    summary = h2.encoder_residency_summary(rows)["partition/calibration/1024/k20"]
    assert summary["allocated_savings_bytes"] == 30
    assert summary["reserved_savings_bytes"] == 40
    assert summary["same_pngs"] == summary["pairs"] == 1
    assert summary["resident_wall_s"] == 20.0
    rows[1]["output_sha256"] = "different"
    assert h2.encoder_residency_summary(rows)["partition/calibration/1024/k20"]["same_pngs"] == 0
