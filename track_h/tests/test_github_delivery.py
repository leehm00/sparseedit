# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest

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
