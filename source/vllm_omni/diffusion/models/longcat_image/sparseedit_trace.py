# SPDX-License-Identifier: Apache-2.0
"""Strict model-specific fixed-mask/action traces for LongCat experiments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TRACE_KIND = "longcat_sparseedit_fixed_mask_trace"
TRACE_SCHEMA_VERSION = 1


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class TraceStep:
    step: int
    action: str
    indices: list[int]
    flow_time: float | None = None


@dataclass
class FixedMaskTrace:
    model_family: str
    generated_tokens: int
    active_count: int
    steps: list[TraceStep]
    identity: dict[str, Any]
    source_hashes: dict[str, str]

    @classmethod
    def create(cls, *, model_family: str, generated_tokens: int, active_count: int, steps: list[TraceStep], identity=None, source_hashes=None):
        trace = cls(model_family, generated_tokens, active_count, steps, dict(identity or {}), dict(source_hashes or {}))
        trace.validate()
        return trace

    def validate(self) -> None:
        if self.model_family != "longcat-image-edit":
            raise ValueError("fixed-mask trace must be LongCat-specific; FLUX traces are rejected")
        if self.generated_tokens <= 0 or not 0 < self.active_count <= self.generated_tokens:
            raise ValueError("invalid LongCat generated/active token counts")
        if len(self.steps) != 28:
            raise ValueError("LongCat trace must contain exactly 28 actions")
        if [row.step for row in self.steps] != list(range(len(self.steps))):
            raise ValueError("trace steps must be contiguous and ordered")
        for row in self.steps:
            if row.action not in ("full", "sparse", "reuse"):
                raise ValueError("trace action must be full, sparse or reuse")
            expected = {"full": self.generated_tokens, "sparse": self.active_count, "reuse": 0}[row.action]
            if len(row.indices) != expected or sorted(set(row.indices)) != row.indices:
                raise ValueError(f"malformed trace indices at step {row.step}")
            if row.indices and (row.indices[0] < 0 or row.indices[-1] >= self.generated_tokens):
                raise ValueError(f"out-of-range trace indices at step {row.step}")
            if row.action == "full" and row.indices != list(range(self.generated_tokens)):
                raise ValueError("full trace steps must cover every generated token")
            if row.action == "sparse" and len(row.indices) != self.active_count:
                raise ValueError("sparse trace count does not match frozen active_count")
        expected_full = set(range(8)) | {23}
        actual_full = {row.step for row in self.steps if row.action == "full"}
        if actual_full not in (expected_full, set(range(28))):
            raise ValueError("LongCat trace must use W8/refresh23 or force-dense actions")

    def payload(self) -> dict[str, Any]:
        return {
            "kind": TRACE_KIND, "schema_version": TRACE_SCHEMA_VERSION,
            "model_family": self.model_family, "generated_tokens": self.generated_tokens,
            "active_count": self.active_count, "steps": [asdict(row) for row in self.steps],
            "identity": self.identity, "source_hashes": self.source_hashes,
        }

    def save(self, path: str | Path) -> None:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(canonical_json(self.payload()) + "\n", encoding="utf-8")
        temporary.replace(path)


def load_trace(path: str | Path, *, expected_identity: dict[str, Any] | None = None) -> FixedMaskTrace:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("kind") != TRACE_KIND or payload.get("schema_version") != TRACE_SCHEMA_VERSION:
            raise ValueError("not a supported LongCat SparseEdit trace")
        trace = FixedMaskTrace(
            model_family=payload["model_family"], generated_tokens=payload["generated_tokens"],
            active_count=payload["active_count"], steps=[TraceStep(**row) for row in payload["steps"]],
            identity=payload.get("identity", {}), source_hashes=payload.get("source_hashes", {}),
        )
        trace.validate()
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"malformed LongCat trace: {path}") from error
    if expected_identity is not None:
        for key, value in expected_identity.items():
            if trace.identity.get(key) != value:
                raise ValueError(f"LongCat trace identity mismatch for {key}")
    return trace


__all__ = ["FixedMaskTrace", "TRACE_KIND", "TraceStep", "canonical_json", "load_trace", "sha256_file"]
