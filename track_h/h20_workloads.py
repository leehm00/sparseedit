# SPDX-License-Identifier: Apache-2.0
"""Partition Track H by complete model/resolution comparisons."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Workload:
    name: str
    stages: tuple[str, ...]
    config: dict


# Put the largest estimated workloads first. Each GPU runs its assigned list
# serially, including calibration and held-out requests for each H4 comparison.
WORKLOADS = (
    ("flux-768", ("H2", "H3", "H4"), 768, True),
    ("flux-1536", ("H2", "H4"), 1536, False),
    ("flux-1024", ("H2", "H3", "H4"), 1024, True),
    ("qwen-1024", ("H1", "H3", "H4"), None, True),
    ("longcat-1024", ("H3",), None, True),
)


def parse_indices(value):
    tokens = [token.strip() for token in value.split(",")]
    if any(not re.fullmatch(r"[0-9]+", token) for token in tokens):
        raise ValueError("use comma-separated physical GPU indices, for example 4,5,6,7")
    indices = tuple(map(int, tokens))
    if len(indices) != len(set(indices)):
        raise ValueError("physical GPU indices must be distinct")
    return indices


def assign_workloads(indices, stages):
    available = []
    for name, supports, side, panel in WORKLOADS:
        selected = tuple(stage for stage in supports if stage in stages)
        if not selected or selected == ("H4",):
            continue
        config = {}
        if side and "H2" in selected:
            config["h2_sides"] = [side]
        if panel and "H3" in selected:
            config["h3_panel"] = name
        available.append(Workload(name, selected, config))
    assignments = {}
    for i, work in enumerate(available):
        assignments.setdefault(indices[i % len(indices)], []).append(work)
    for workloads in assignments.values():
        workloads.sort(key=lambda work: "H1" not in work.stages)
    return assignments
