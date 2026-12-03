# SPDX-License-Identifier: Apache-2.0
import pytest

import run_track_h


def test_h5_uses_two_requested_devices_in_cli_order():
    from h5 import selected_pair

    assert selected_pair((7, 4, 6), {4: "uuid4", 6: "uuid6", 7: "uuid7"}) == ("uuid7", "uuid4")
    with pytest.raises(ValueError, match="two"):
        selected_pair((7,), {7: "uuid7"})
    with pytest.raises(ValueError, match="visible"):
        selected_pair((7, 4), {7: "uuid7"})


def test_h5_default_h20_matrix_retains_h1_to_h4():
    assert run_track_h.selected_stages(("H5", "H1")) == ("H1", "H5")
    assert run_track_h.DEFAULT_STAGES == ("H1", "H2", "H3", "H4")
