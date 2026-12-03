# SPDX-License-Identifier: Apache-2.0
import h2
import pytest


def test_h2_primary_arms_are_stable_with_opt_in_int8():
    assert h2.main_table_arms({}) == (
        "fresh_dense", "direct_eager", "standard_fastops_eager", "full", "joint_cfg",
    )
    assert h2.main_table_arms({"include_int8_tradeoff": True}) == h2.main_table_arms({})


def test_h2_adds_only_the_explicit_frozen_warmup_cadence():
    assert h2.main_table_arms({"warmup_full_steps": [0, 4, 7]})[-1] == "semi_warmup_joint_cfg"
    with pytest.raises(ValueError, match="warmup"):
        h2.main_table_arms({"warmup_full_steps": [0, 4, 6]})
