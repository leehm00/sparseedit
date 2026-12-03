# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from track_h_qwen.contracts import timing_summary
from track_h_qwen.schedule import Job


def test_qwen_ledger_reconciles_six_disjoint_segments():
    rows = [
        dict(segment="vl_encode", cuda_seconds=2),
        dict(segment="vl_encode", cuda_seconds=3),
        dict(segment="reference_vae_encode", cuda_seconds=4),
        dict(segment="vae_decode", cuda_seconds=5),
        dict(segment="vision_tower", cuda_seconds=1),
    ]
    rows.extend(
        dict(segment="denoise_step", step=i, action="full" if i < 8 or i == 23 else "sparse", cuda_seconds=1)
        for i in range(28)
    )
    assert timing_summary(rows, dense=False, include_device_ledger=True)["device_ledger_seconds"] == {
        "vl_encode": 5, "reference_vae_encode": 4, "warmup": 8,
        "sparse": 19, "refresh": 1, "vae_decode": 5,
    }


def test_qwen_semi_schedule_preserves_fixed_trace_producer_and_repetition():
    from track_h_qwen.schedule import with_semi_warmup

    case = {"case_id": "source"}
    baseline = Job(case, "full_sparsegraph20", "ready", 20, True, 1)
    admission = Job(case, "admit_graph20", "ready", 20, True, None, True)
    jobs = with_semi_warmup([admission, baseline], (0, 4, 7))
    assert jobs[:2] == [admission, baseline]
    assert jobs[2].identity == ("source", "semi_warmup_graph20", 1)
    assert jobs[2].budget == 20 and jobs[2].graph
    assert jobs[2].warmup_full_steps == (0, 4, 7)


def test_qwen_cadence_retains_warmup_and_refresh_schedule():
    pytest.importorskip("diffusers")
    from track_h_qwen.frozen.qwen_image.sparseedit_native_runtime import QwenSparseEditConfig

    cfg = QwenSparseEditConfig(warmup_full_steps=(0, 4, 7))
    assert cfg.semi_warmup_steps == {1, 2, 3, 5, 6}
    assert cfg.dense_steps == {*range(8), 23}
    with pytest.raises(ValueError, match="warmup"):
        QwenSparseEditConfig(warmup_full_steps=(0, 4, 6))
