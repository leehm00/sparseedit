#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-GPU offline analyzer for H20 trace coverage gates and Amdahl E2E bounds."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any

LOCAL_CATEGORIES = frozenset(
    {
        "color_alter",
        "material_alter",
        "motion_change",
        "ps_human",
        "subject_add",
        "subject_remove",
        "subject_replace",
    }
)
TEXT_CATEGORIES = frozenset({"text_change"})
GLOBAL_CATEGORIES = frozenset(
    {
        "background_change",
        "style_change",
        "tone_transfer",
        "instruction_editing_global",
    }
)


def classify_edit_scope(category_slug: str | None) -> str:
    cat = str(category_slug or "").strip().lower()
    if cat in TEXT_CATEGORIES:
        return "text"
    if cat in LOCAL_CATEGORIES:
        return "local"
    if cat in GLOBAL_CATEGORIES:
        return "global"
    return "unknown"


def compute_trace_step_geometry(indices: list[int], grid_h: int, grid_w: int) -> dict[str, float | int]:
    """Compute exact 2x2 and 4x4 background fractions on a packed latent grid."""
    n_img = int(grid_h) * int(grid_w)
    th, tw = int(grid_h) // 2, int(grid_w) // 2
    fh, fw = int(grid_h) // 4, int(grid_w) // 4
    active_2x2: set[tuple[int, int]] = set()
    active_4x4: set[tuple[int, int]] = set()
    unique_idx = {int(i) for i in indices if 0 <= int(i) < n_img}
    for idx in unique_idx:
        r, c = divmod(idx, int(grid_w))
        active_2x2.add((r // 2, c // 2))
        if fh > 0 and fw > 0:
            active_4x4.add((r // 4, c // 4))

    t_total = th * tw
    f_total = fh * fw
    tile_frac = (len(active_2x2) / t_total) if t_total > 0 else 1.0
    pure_2x2 = 1.0 - tile_frac
    pure_4x4 = (1.0 - len(active_4x4) / f_total) if f_total > 0 else 0.0
    t_fine = max(1, t_total // 3)
    t_pool = t_total - t_fine
    n_full = 512 + 2 * n_img
    n_kv_eff = 512 + 8 * t_fine + 2 * t_pool
    return {
        "k_active": len(unique_idx),
        "active_ratio": (len(unique_idx) / n_img) if n_img > 0 else 0.0,
        "active_2x2_tile_frac": tile_frac,
        "pure_2x2_bg_frac": pure_2x2,
        "pure_4x4_bg_frac": pure_4x4,
        "n_kv_eff": n_kv_eff,
        "n_full": n_full,
        "n_kv_eff_ratio": (n_kv_eff / n_full) if n_full > 0 else 1.0,
        "active_2x2_tiles": active_2x2,  # stripped before JSON serialization
    }


def _compute_tile_set_flip_rate(a: set[tuple[int, int]], b: set[tuple[int, int]], th: int, tw: int) -> float:
    t_total = th * tw
    if t_total <= 0:
        return 0.0
    return len(a ^ b) / t_total


def analyze_trace_payload(
    trace: dict[str, Any],
    *,
    grid_h: int,
    grid_w: int,
    threshold: float = 0.45,
    max_active_ratio: float = 0.25,
    refresh_step: int = 23,
) -> dict[str, Any]:
    """Analyze a single request trace.json for Stage-1 gate pass rate and Stage 1->2 morphology."""
    steps = trace.get("steps") or []
    s1_geoms: list[dict[str, Any]] = []
    s2_geoms: list[dict[str, Any]] = []
    s1_flips: list[float] = []
    prev_s1_tiles: set[tuple[int, int]] | None = None
    th, tw = int(grid_h) // 2, int(grid_w) // 2

    for step_idx, step in enumerate(steps):
        kind = str(step.get("action") or step.get("phase") or "").lower()
        indices = step.get("indices") or []
        if "sparse" not in kind or not indices:
            continue
        geom = compute_trace_step_geometry(indices, grid_h, grid_w)
        if step_idx < refresh_step:
            tiles = geom.pop("active_2x2_tiles")
            if prev_s1_tiles is not None:
                s1_flips.append(_compute_tile_set_flip_rate(prev_s1_tiles, tiles, th, tw))
            prev_s1_tiles = tiles
            s1_geoms.append(geom)
        else:
            geom.pop("active_2x2_tiles", None)
            s2_geoms.append(geom)

    if not s1_geoms:
        return {
            "has_stage1_sparse": False,
            "gate_passed": False,
            "first_active_2x2_tile_frac": None,
            "first_active_ratio": None,
            "stage1_pure_4x4_mean": None,
            "stage2_pure_4x4_mean": mean(g["pure_4x4_bg_frac"] for g in s2_geoms) if s2_geoms else None,
            "stage1_bg_flip_mean": None,
            "n_kv_eff_ratio": None,
        }

    first = s1_geoms[0]
    gate_passed = bool(
        first["active_ratio"] <= max_active_ratio and first["active_2x2_tile_frac"] <= threshold
    )
    return {
        "has_stage1_sparse": True,
        "gate_passed": gate_passed,
        "first_active_2x2_tile_frac": float(first["active_2x2_tile_frac"]),
        "first_active_ratio": float(first["active_ratio"]),
        "stage1_pure_4x4_mean": float(mean(g["pure_4x4_bg_frac"] for g in s1_geoms)),
        "stage2_pure_4x4_mean": float(mean(g["pure_4x4_bg_frac"] for g in s2_geoms)) if s2_geoms else None,
        "stage1_bg_flip_mean": float(mean(s1_flips)) if s1_flips else 0.0,
        "n_kv_eff_ratio": float(first["n_kv_eff_ratio"]),
        "stage1_sparse_steps": len(s1_geoms),
        "stage2_sparse_steps": len(s2_geoms),
    }


def _collect_request_rows(
    run_dir: Path,
    *,
    stage_filter: str | None = None,
    split_filter: str | None = None,
    arm_filter: str | None = None,
) -> list[tuple[Path, dict[str, Any]]]:
    collected: list[tuple[Path, dict[str, Any]]] = []
    stages = [stage_filter] if stage_filter else ["H1", "H2", "H3", "H6", "H7", "H8", "H9", "H10", "H11", "H12"]
    for stage in stages:
        sdir = run_dir / stage
        if not sdir.is_dir():
            continue
        req_files = [sdir / "requests.json"] if (sdir / "requests.json").is_file() else sorted(sdir.glob("shards/*/requests.json"))
        for rfile in req_files:
            rows = json.loads(rfile.read_text(encoding="utf-8"))
            for row in rows:
                arm = str(row.get("arm") or "")
                split = str(row.get("split") or "")
                if arm in ("dense", "dense_graph"):
                    continue
                if arm_filter and arm != arm_filter:
                    continue
                if split_filter and split != split_filter:
                    continue
                copied = dict(row)
                copied.setdefault("_stage", stage)
                collected.append((rfile.parent, copied))
    return collected


def _load_category_map(assets_dir: Path | None) -> dict[str, str]:
    if not assets_dir or not assets_dir.is_dir():
        return {}
    mapping: dict[str, str] = {}
    for bpath in sorted(assets_dir.glob("*/bundle.json")):
        data = json.loads(bpath.read_text(encoding="utf-8"))
        for grp in (data.get("cases") or {}).values():
            for c in grp:
                cat = c.get("category_slug") or c.get("category")
                if cat:
                    if c.get("case_tag"):
                        mapping[str(c["case_tag"])] = str(cat)
                    if c.get("source_pixel_sha256"):
                        mapping[str(c["source_pixel_sha256"])] = str(cat)
    return mapping


def _amdahl_projection_rows(
    wall_ms: float,
    sparse_compute_ms: float,
    attn_share: float,
) -> list[dict[str, float]]:
    if wall_ms <= 0.0 or sparse_compute_ms <= 0.0:
        return []
    sparse_frac = min(1.0, sparse_compute_ms / wall_ms)
    floor_frac = 1.0 - sparse_frac
    out: list[dict[str, float]] = []
    for attn_spd in (1.2, 1.4, 1.6, 1.8, 2.0):
        sparse_step_spd = 1.0 / ((1.0 - attn_share) + attn_share / attn_spd)
        e2e_spd = 1.0 / (floor_frac + sparse_frac / sparse_step_spd)
        out.append(
            {
                "attn_speedup": attn_spd,
                "sparse_step_speedup": sparse_step_spd,
                "e2e_speedup": e2e_spd,
                "e2e_gain_pct": 100.0 * (e2e_spd - 1.0),
            }
        )
    return out


def analyze_run(
    run_dir: Path,
    *,
    stage_filter: str | None = None,
    split_filter: str | None = None,
    arm_filter: str | None = None,
    assets_dir: Path | None = None,
    threshold: float = 0.45,
    max_active_ratio: float = 0.25,
) -> dict[str, Any]:
    cat_map = _load_category_map(assets_dir)
    rows_with_base = _collect_request_rows(
        run_dir,
        stage_filter=stage_filter,
        split_filter=split_filter,
        arm_filter=arm_filter,
    )

    records: list[dict[str, Any]] = []
    for base_dir, row in rows_with_base:
        res = int(row.get("resolution") or 0)
        if res <= 0:
            continue
        grid_h = grid_w = res // 16
        trace_path: Path | None = None
        if row.get("png"):
            cand = (base_dir / str(row["png"])).with_name("trace.json")
            if cand.is_file():
                trace_path = cand
        if trace_path is None and row.get("trace_path"):
            cand = base_dir / str(row["trace_path"])
            if cand.is_file():
                trace_path = cand
        if trace_path is None:
            continue

        trace_data = json.loads(trace_path.read_text(encoding="utf-8"))
        metrics = analyze_trace_payload(
            trace_data,
            grid_h=grid_h,
            grid_w=grid_w,
            threshold=threshold,
            max_active_ratio=max_active_ratio,
        )
        if not metrics["has_stage1_sparse"]:
            continue

        cat = (
            row.get("category_slug")
            or row.get("category")
            or cat_map.get(str(row.get("case_tag") or ""))
            or cat_map.get(str(row.get("source_id") or ""))
        )
        scope = classify_edit_scope(cat)
        wall_ms = float(row.get("request_wall_ms") or row.get("wall_ms") or 0.0)
        sparse_steps = float(row.get("sparse_steps") or 0.0)
        sparse_step_ms = float(row.get("sparse_step_ms") or 0.0)
        records.append(
            {
                "stage": row.get("_stage"),
                "resolution": res,
                "split": row.get("split"),
                "arm": row.get("arm"),
                "case_tag": row.get("case_tag") or row.get("source_id"),
                "category_slug": cat,
                "scope": scope,
                "wall_ms": wall_ms,
                "sparse_compute_ms": sparse_steps * sparse_step_ms,
                **metrics,
            }
        )

    grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(int(rec["resolution"]), str(rec["arm"]), "all")].append(rec)
        grouped[(int(rec["resolution"]), str(rec["arm"]), str(rec["scope"]))].append(rec)

    summary_groups: list[dict[str, Any]] = []
    for (res, arm, scope), grp in sorted(grouped.items()):
        passed = sum(1 for r in grp if r["gate_passed"])
        tile_vals = [float(r["first_active_2x2_tile_frac"]) for r in grp if r["first_active_2x2_tile_frac"] is not None]
        s1_4x4 = [float(r["stage1_pure_4x4_mean"]) for r in grp if r["stage1_pure_4x4_mean"] is not None]
        s2_4x4 = [float(r["stage2_pure_4x4_mean"]) for r in grp if r["stage2_pure_4x4_mean"] is not None]
        flips = [float(r["stage1_bg_flip_mean"]) for r in grp if r["stage1_bg_flip_mean"] is not None]
        nkv_ratios = [float(r["n_kv_eff_ratio"]) for r in grp if r["n_kv_eff_ratio"] is not None]
        summary_groups.append(
            {
                "resolution": res,
                "arm": arm,
                "scope": scope,
                "n": len(grp),
                "gate_pass_count": passed,
                "gate_pass_rate": passed / len(grp),
                "mean_active_2x2_tile_frac": mean(tile_vals) if tile_vals else None,
                "median_active_2x2_tile_frac": median(tile_vals) if tile_vals else None,
                "mean_stage1_pure_4x4": mean(s1_4x4) if s1_4x4 else None,
                "mean_stage2_pure_4x4": mean(s2_4x4) if s2_4x4 else None,
                "mean_stage1_bg_flip": mean(flips) if flips else None,
                "mean_n_kv_eff_ratio": mean(nkv_ratios) if nkv_ratios else None,
            }
        )

    amdahl_by_group: list[dict[str, Any]] = []
    by_res_arm: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec["wall_ms"] > 0 and rec["sparse_compute_ms"] > 0:
            by_res_arm[(int(rec["resolution"]), str(rec["arm"]))].append(rec)
    default_attn_share = {768: 0.25, 1024: 0.443, 1536: 0.55}
    for (res, arm), grp in sorted(by_res_arm.items()):
        w = mean(r["wall_ms"] for r in grp)
        sp = mean(r["sparse_compute_ms"] for r in grp)
        share = default_attn_share.get(res, 0.443)
        amdahl_by_group.append(
            {
                "resolution": res,
                "arm": arm,
                "n": len(grp),
                "mean_wall_ms": w,
                "mean_sparse_compute_ms": sp,
                "sparse_wall_share": sp / w,
                "assumed_attn_share": share,
                "projections": _amdahl_projection_rows(w, sp, share),
            }
        )

    return {
        "kind": "h20_gate_coverage_analysis",
        "run_dir": str(run_dir),
        "threshold": threshold,
        "max_active_ratio": max_active_ratio,
        "total_traces": len(records),
        "groups": summary_groups,
        "amdahl_bounds": amdahl_by_group,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# H20 Historical Trace Coverage Gate & Amdahl Bound Analysis",
        "",
        f"- Run dir: `{report['run_dir']}`",
        f"- Gate: `active_ratio <= {report['max_active_ratio']}` and `active_2x2_tile_frac <= {report['threshold']}`",
        f"- Traces analyzed: `{report['total_traces']}`",
        "",
        "## 1. Gate Pass Rate & Spatial Evolution by Scope",
        "",
        "| Res | Arm | Scope | N | Pass | PassRate | MeanTileFrac | MedTileFrac | S1 Pure4x4 | S2 Pure4x4 | S1 Flip | N_kv_eff |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(val: float | None, digits: int = 3, suffix: str = "") -> str:
        return f"{val:.{digits}f}{suffix}" if val is not None else "-"

    for g in report["groups"]:
        lines.append(
            f"| {g['resolution']} | {g['arm']} | {g['scope']} | {g['n']} | "
            f"{g['gate_pass_count']}/{g['n']} | {100.0 * g['gate_pass_rate']:.1f}% | "
            f"{fmt(g['mean_active_2x2_tile_frac'])} | {fmt(g['median_active_2x2_tile_frac'])} | "
            f"{fmt(g['mean_stage1_pure_4x4'])} | {fmt(g['mean_stage2_pure_4x4'])} | "
            f"{fmt(g['mean_stage1_bg_flip'])} | {fmt(g['mean_n_kv_eff_ratio'])} |"
        )

    if report["amdahl_bounds"]:
        lines.extend(
            [
                "",
                "## 2. Generalized Amdahl E2E Speedup Ceiling from Observed Trace Timings",
                "",
                "| Res | Arm | N | MeanWall(ms) | SparseCompute(ms) | SparseShare | AttnShare | AttnSpd | StepSpd | E2E Spd | E2E Gain |",
                "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for entry in report["amdahl_bounds"]:
            for p in entry["projections"]:
                lines.append(
                    f"| {entry['resolution']} | {entry['arm']} | {entry['n']} | "
                    f"{entry['mean_wall_ms']:.1f} | {entry['mean_sparse_compute_ms']:.1f} | "
                    f"{100.0 * entry['sparse_wall_share']:.1f}% | {100.0 * entry['assumed_attn_share']:.1f}% | "
                    f"{p['attn_speedup']:.1f}x | {p['sparse_step_speedup']:.2f}x | "
                    f"{p['e2e_speedup']:.3f}x | +{p['e2e_gain_pct']:.2f}% |"
                )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing H20 run directory with requests.json and trace.json")
    parser.add_argument("--stage", default=None, help="Optional stage filter (e.g. H2 or H12)")
    parser.add_argument("--split", default=None, help="Optional split filter (e.g. online_heldout)")
    parser.add_argument("--arm", default=None, help="Optional arm filter (e.g. online_pad64)")
    parser.add_argument("--assets-dir", type=Path, default=None, help="Optional assets dir for category_slug lookup")
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--max-active-ratio", type=float, default=0.25)
    parser.add_argument("--output", type=Path, default=None, help="Output directory (defaults to <run-dir>/gate_coverage)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    run_dir = args.run_dir.resolve()
    out_dir = (args.output or (run_dir / "gate_coverage")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report = analyze_run(
        run_dir,
        stage_filter=args.stage,
        split_filter=args.split,
        arm_filter=args.arm,
        assets_dir=args.assets_dir.resolve() if args.assets_dir else None,
        threshold=args.threshold,
        max_active_ratio=args.max_active_ratio,
    )
    md = render_markdown(report)
    (out_dir / "gate_coverage_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "gate_coverage_report.md").write_text(md, encoding="utf-8")
    if not args.quiet:
        print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
