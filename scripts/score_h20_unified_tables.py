#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Aggregate Track H H1-H11 runs into unified H20 paper tables and PyGim Selection Regret analysis."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from roofline_calibration import calibrate_runs, same_device
from score_h20_v5 import (  # noqa: E402
    base_features,
    fixed_features,
    online_features,
    predict_group,
)

REGRET_HORIZONS: tuple[int, ...] = (1, 2, 3, 6, 12)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _median_or_none(values: list[float]) -> float | None:
    return float(median(values)) if values else None


def _mean_or_none(values: list[float]) -> float | None:
    return float(mean(values)) if values else None


def _fmt(val: float | None, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}{suffix}"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_No data available._\n"
    sep = ["---"] * len(headers)
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out) + "\n"


def _infer_row_model(stage: str, row: dict[str, Any]) -> str:
    if stage in ("H1", "H11"):
        return "qwen"
    if stage in ("H2", "H7", "H12"):
        return "flux"
    if stage == "H3":
        return "longcat"
    png_l = str(row.get("png") or "").lower()
    shard_l = str(row.get("_shard") or "").lower()
    split_l = str(row.get("split") or "").lower()
    arm_l = str(row.get("arm") or "").lower()
    if (
        "longcat" in png_l
        or "longcat" in shard_l
        or "longcat" in split_l
        or split_l in ("fixed_heldout", "regret_speed6")
        or arm_l.startswith("sparse_graph")
        or (arm_l == "ready" and "qwen" not in png_l and "qwen" not in shard_l)
    ):
        return "longcat"
    if (
        "qwen" in png_l
        or "qwen" in shard_l
        or "qwen" in split_l
        or arm_l.startswith(("masked_joint_cfg_b2", "varlen_joint_cfg_b2", "online_kb"))
        or arm_l in ("cond_persist_b1", "ready")
    ):
        return "qwen"
    return "flux"


def load_merged_runs(run_dirs: list[Path]) -> dict[str, Any]:
    """Load and merge H1-H11 request rows, sessions, and H10 summary files across run directories."""
    stage_rows: dict[str, dict[tuple, dict[str, Any]]] = defaultdict(dict)
    sessions_by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    h10_artifacts: dict[str, dict[str, Any]] = {}
    h12_artifacts: dict[str, dict[str, Any]] = {}
    attention = {}

    for rdir in run_dirs:
        if not rdir.is_dir():
            continue
        for stage in ("H1", "H2", "H3", "H6", "H7", "H8", "H9", "H10", "H11", "H12"):
            sdir = rdir / stage
            if not sdir.is_dir():
                continue
            top_req = sdir / "requests.json"
            if top_req.is_file():
                sources = [(None, top_req)]
            else:
                sources = [(p.parent, p) for p in sorted(sdir.glob("shards/*/requests.json"))]

            for shard_dir, req_path in sources:
                shard_name = shard_dir.name if shard_dir is not None else None
                for row in _read_json(req_path):
                    copied = dict(row)
                    copied["_stage"] = stage
                    copied["_run_dir"] = str(rdir)
                    if shard_name is not None:
                        copied["_shard"] = shard_name
                    elif str(copied.get("png", "")).startswith("shards/"):
                        copied["_shard"] = Path(copied["png"]).parts[1]
                    copied["_model"] = _infer_row_model(stage, copied)
                    copied.setdefault("budget_pct", round(100 * copied.get("ratio", 0)))
                    if stage == "H3" and not copied["arm"].startswith("dense"):
                        # Older H3 receipts store the effective budget in the adjacent trace.
                        trace = (req_path.parent / copied.get("png", "missing/output.png")).with_name("trace.json")
                        if "effective_ratio" not in copied and trace.is_file():
                            shape = _read_json(trace)
                            copied["effective_ratio"] = shape["active_count"] / shape["generated_tokens"]
                        if "request_overhead_ms" not in copied and "computed_forward_ms" in copied:
                            copied["request_overhead_ms"] = max(
                                0, copied["request_wall_ms"] - copied["computed_forward_ms"]
                                - copied["reuse_steps"] * copied.get("reuse_step_ms", 0)
                            )
                    key = (
                        copied["_model"],
                        int(copied.get("resolution") or 0),
                        str(copied.get("split") or ""),
                        int(copied.get("budget_pct") or round(100 * float(copied.get("ratio") or 0.0))),
                        int(copied.get("repetition") or 0),
                        str(copied.get("case_tag") or copied.get("source_id") or ""),
                        str(copied.get("arm") or ""),
                    )
                    stage_rows[stage][key] = copied

            sess_sources = (
                [sdir / "sessions.json"]
                if (sdir / "sessions.json").is_file()
                else sorted(sdir.glob("shards/*/sessions.json"))
            )
            for spath in sess_sources:
                data = _read_json(spath)
                if isinstance(data, list):
                    sessions_by_stage[stage].extend(data)

            if stage in ("H10", "H11"):
                for path in sorted(sdir.glob("shards/*qwen*/summary.json")):
                    summary = _read_json(path)
                    if summary.get("comparisons"):
                        attention[path.parent.name] = summary["comparisons"]
            if stage == "H10":
                for fname in ("equivalence_summary.json", "perlayer_summary.json", "regret_grid.json"):
                    for fpath in sorted(sdir.glob(f"shards/*/{fname}")):
                        key = f"{fpath.parent.name}/{fname}"
                        h10_artifacts[key] = _read_json(fpath)
            if stage == "H12":
                for fpath in sorted(sdir.glob("shards/*/summary.json")):
                    h12_artifacts[fpath.parent.name] = _read_json(fpath)
                top_sum = sdir / "summary.json"
                if top_sum.is_file() and not h12_artifacts:
                    data = _read_json(top_sum)
                    if isinstance(data, dict):
                        h12_artifacts.update(data)

    all_rows_by_stage = {st: list(mapping.values()) for st, mapping in stage_rows.items()}
    return {
        "run_dirs": [str(p) for p in run_dirs],
        "stages": all_rows_by_stage,
        "sessions": dict(sessions_by_stage),
        "h10_artifacts": h10_artifacts,
        "h12_artifacts": h12_artifacts,
        "attention": attention,
    }


def _dense_lookup_by_case(rows: list[dict[str, Any]]) -> dict[tuple[str, int, str], dict[str, Any]]:
    lookup: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in rows:
        if str(row.get("arm")) == "dense":
            key = (str(row["_model"]), int(row["resolution"]), str(row.get("case_tag") or row.get("source_id") or ""))
            lookup[key] = row
    return lookup


def online_main_table(merged, issues):
    """Use source-paired wall times, including graph capture, on one GPU per group."""
    table = []
    for stage, model, arms in (("H2", "flux", ("online_pack", "online_pad64")),
                               ("H3", "longcat", ("online_kb",)),
                               ("H11", "qwen", ("online_kb", "online_kb_masked"))):
        for side in ([1024] if model == "longcat" else [768, 1024]):
            rows = [r for r in merged["stages"].get(stage, [])
                    if r["resolution"] == side and r["split"] == "online_heldout"]
            if not rows:
                continue
            dense = {r["source_id"]: r for r in rows if r["arm"] == "dense"}
            for arm in arms:
                items = [r for r in rows if r["arm"] == arm]
                try:
                    uuid = same_device(items + list(dense.values()))
                    if (len(dense) != 48 or len(items) != 48 or set(dense) != {r["source_id"] for r in items}
                            or any(dense[r["source_id"]]["case_tag"] != r["case_tag"] for r in items)):
                        raise ValueError("expected 48 unique Dense pairs")
                except ValueError as exc:
                    issues.append(f"{stage} {side} {arm} unavailable ({exc})")
                    continue
                baseline = mean(r["request_wall_ms"] for r in dense.values())
                wall = mean(r["request_wall_ms"] for r in items)
                table.append(dict(stage=stage, model=model, resolution=side, arm=arm, n=len(items),
                                  gpu_uuid=uuid, mean_dense_ms=baseline, mean_request_ms=wall,
                                  speedup=baseline/wall,
                                  full_share_pct=100 * mean(r["full_steps"]*r["dense_step_ms"] for r in items) / wall))
    return table


def compute_fixed48_attribution(merged: dict[str, Any], *, a40_baseline: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Compute H20 3-model fixed-trace N=48 attribution and Fig. 2 fixed-tax breakdown."""
    dense_map = _dense_lookup_by_case([
        r for st in ("H1", "H2", "H3") for r in merged["stages"].get(st, [])
        if r["split"] == "online_heldout"
    ])
    h10_rows = merged["stages"].get("H10", [])
    target_splits = {"online_heldout", "fixed_heldout"}

    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in h10_rows:
        if not row.get("_shard", "").startswith("fixed48-"):
            continue
        if str(row.get("split")) in target_splits and int(row["budget_pct"]) == 20:
            grouped[(str(row["_model"]), int(row["resolution"]), str(row["arm"]))].append(row)

    results: list[dict[str, Any]] = []
    for (model, res, arm), items in sorted(grouped.items()):
        walls = [float(r["request_wall_ms"]) for r in items]
        sparse_ms = [float(r["sparse_step_ms"]) for r in items if r.get("sparse_step_ms") is not None]
        taxes: list[float] = []
        r_taxes: list[float] = []
        speedups: list[float] = []
        for r in items:
            w = float(r["request_wall_ms"])
            comp = float(r.get("computed_forward_ms") or 0.0)
            reuse = float(r.get("reuse_steps") or 0.0) * float(r.get("reuse_step_ms") or 0.0)
            if comp > 0.0:
                tax = max(0.0, w - comp - reuse)
                taxes.append(tax)
                if w > 0:
                    r_taxes.append(tax / w)
            d_row = dense_map.get((model, res, str(r.get("case_tag") or r.get("source_id") or "")))
            if d_row and d_row["source_id"] == r["source_id"] and w > 0:
                speedups.append(float(d_row["request_wall_ms"]) / w)

        entry = {
            "model": model,
            "resolution": res,
            "arm": arm,
            "n": len(items),
            "median_wall_ms": _median_or_none(walls),
            "mean_wall_ms": _mean_or_none(walls),
            "median_sparse_step_ms": _median_or_none(sparse_ms),
            "mean_sparse_step_ms": _mean_or_none(sparse_ms),
            "n_dense_pairs": len(speedups),
            "median_overhead_ms": _median_or_none(taxes),
            "median_overhead_pct": (100.0 * median(r_taxes)) if r_taxes else None,
            "median_speedup_vs_dense": _median_or_none(speedups) if len(speedups) == len(items) else None,
        }
        if a40_baseline:
            a40_key = f"{model}_{res}_{arm}"
            if a40_key in a40_baseline:
                entry["a40_wall_ms"] = a40_baseline[a40_key].get("wall_ms")
        results.append(entry)
    return results


def compute_equivalence_table(merged: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect Layer 1 48/48 byte-exact PNG equivalence summaries."""
    out: list[dict[str, Any]] = []
    for artifact_key, payload in sorted(merged["h10_artifacts"].items()):
        if not artifact_key.endswith("/equivalence_summary.json"):
            continue
        shard = artifact_key.split("/", 1)[0]
        ref_arm = payload.get("reference_arm", "direct")
        for arm, stats in sorted((payload.get("arms") or {}).items()):
            out.append(
                {
                    "shard": shard,
                    "reference_arm": ref_arm,
                    "arm": arm,
                    "matched": int(stats.get("matched", 0)),
                    "total": int(stats.get("total", 0)),
                    "all_exact": bool(stats.get("all_exact", False)),
                }
            )
    return out


def compute_step_fits(merged):
    """Fit t_sparse = alpha + beta * r on the three calibration sources only."""
    rows = [r for r in merged["stages"].get("H10", [])
            if r["split"] == "regret_cal3" and not r["arm"].startswith("online_")
            and not r.get("capture_trials")]
    out = []
    for (model, res, arm), items in sorted(_group_by(
        rows, lambda r: (r["_model"], r["resolution"], r["arm"])
    ).items()):
        if len({r["source_id"] for r in items}) != 3 or len(items) != 9:
            continue
        fit = calibrate_runs([
            dict(source_id=r["source_id"], gpu_uuid=r["gpu_uuid"], budget_pct=r["budget_pct"],
                 ratio=r.get("effective_ratio", r["ratio"]), sparse_ms=r["sparse_step_ms"])
            for r in items
        ])
        alpha, beta = fit["alpha_ms"], fit["beta_ms"]
        physical = alpha >= 0 and beta > 0
        out.append(dict(model=model, resolution=res, arm=arm, alpha_ms=alpha, beta_ms=beta,
                        r_squared=fit["r_squared"], r_tax_pct=100 * alpha / beta if physical else None,
                        fixed_share_at_20_pct=100 * alpha / (alpha + .2 * beta) if physical else None,
                        gpu_uuid=fit["gpu_uuid"], points=fit["points"]))
    return out


def compute_expanded_h4_prediction(merged, issues=None):
    """Fit and evaluate within the original stage, resolution and GPU UUID."""
    specs = [
        ("H2", "flux", "sparseedit_pack", "online_pack"),
        ("H2", "flux", "sparseedit_pad64", "online_pad64"),
        ("H1", "qwen", "varlen_joint_cfg_b2", "online_kb"),
        ("H8", "qwen", "masked_joint_cfg_b2", "online_kb_masked"),
        ("H3", "longcat", "sparse_graph", "online_kb"),
    ]
    out = []
    for stage, model, fixed_arm, online_arm in specs:
        for res in ([1024] if model == "longcat" else [768, 1024]):
            rows = [r for r in merged["stages"].get(stage, [])
                    if r["_model"] == model and int(r["resolution"]) == res]
            fixed = [r for r in rows if r["split"] == "cal3" and r["arm"] == fixed_arm]
            held = [r for r in rows if r["split"] == "online_heldout" and r["arm"] == online_arm]
            if not (fixed or held):
                continue
            group = f"{model}_{res}_{fixed_arm}->{online_arm}"
            try:
                reuse = [base_features(r) | {"reuse_ms": r["reuse_step_ms"]} for r in rows
                         if r["split"] == "online_cal3" and r["arm"] == online_arm and r["reuse_steps"]]
                if not held:
                    raise ValueError("missing online_heldout")
                pred = predict_group([fixed_features(r) for r in fixed], [online_features(r) for r in held], reuse)
            except (KeyError, ValueError) as exc:
                if issues is None:
                    raise
                issues.append(f"{stage} {group} unavailable ({exc})")
                continue
            cal, val = pred["calibration"], pred["validation"]
            measured = mean(x["observed_ms"] for x in val["predictions"])
            predicted = mean(x["predicted_ms"] for x in val["predictions"])
            out.append(dict(group=group, model=model, resolution=res, fixed_arm=fixed_arm, online_arm=online_arm,
                            n_cal=len(fixed), n_heldout=len(held), gpu_uuid=cal["gpu_uuid"],
                            alpha_ms=cal["alpha_ms"], beta_ms=cal["beta_ms"],
                            outside_ms=cal["constants"]["outside_ms"],
                            mean_predicted_ms=predicted, mean_measured_ms=measured,
                            bias_pct=100 * (predicted / measured - 1), mape_pct=val["mape_pct"],
                            mape_ci95_pct=val["mape_ci95_pct"], status=pred["status"]))
    return out


def _amortized_ms(rows, horizon):
    # Match the cold request to its own hot repeat. FLUX has one cold pair per
    # budget, Qwen and LongCat have one pair per source.
    hot = {r["source_id"]: r["request_wall_ms"] for r in rows if not r.get("capture_trials")}
    cold = [r for r in rows if r.get("capture_trials")]
    if not hot or any(r["source_id"] not in hot for r in cold):
        raise ValueError("incomplete cold/hot pair")
    extra = median(r["request_wall_ms"] - hot[r["source_id"]] for r in cold) if cold else 0
    return median(hot.values()) + extra / horizon


def compute_selection_regret(merged, issues=None):
    """Choose on disjoint cal3 and measure on six evaluation sources."""
    rows = [r for r in merged["stages"].get("H10", [])
            if r["split"].startswith("regret_") and not r["arm"].startswith("online_")]
    cells = _group_by(rows, lambda r: (r["_model"], int(r["resolution"]), int(r["budget_pct"])))

    eager_defaults = {
        "flux": ("standard_fastops", "direct"),
        "qwen": ("ready", "direct"),
        "longcat": ("ready", "direct"),
    }
    static_graph_defaults = {
        "flux": ("sparseedit_pack",),
        "qwen": ("varlen_joint_cfg_b2",),
        "longcat": ("sparse_graph",),
    }
    heuristic_fastest_step = {
        "flux": ("sparseedit_pad64", "sparseedit_pack"),
        "qwen": ("masked_joint_cfg_b2", "varlen_joint_cfg_b2"),
        "longcat": ("sparse_graph", "ready"),
    }

    out: list[dict[str, Any]] = []
    for (model, res, budget_pct), items in sorted(cells.items()):
        by_arm = _group_by([r for r in items if r["split"] != "regret_cal3"], lambda r: r["arm"])
        if not by_arm:
            continue
        cal = _group_by([r for r in items if r["split"] == "regret_cal3"], lambda r: r["arm"])
        try:
            same_device(items)
            if len(by_arm) < 2 or set(by_arm) != set(cal):
                raise ValueError("missing matching regret_cal3 candidates")
            def sources(group, expected):
                sets = [{r["source_id"] for r in records} for records in group.values()]
                if len(sets[0]) != expected or any(s != sets[0] for s in sets):
                    raise ValueError(f"expected {expected} paired sources per candidate")
                return sets[0]
            if sources(cal, 3) & sources(by_arm, 6):
                raise ValueError("calibration and evaluation overlap")
            for group in (cal, by_arm):
                for records in group.values():
                    _amortized_ms(records, 1)
        except ValueError as exc:
            if issues is None:
                raise
            issues.append(f"D3 {model} {res} k{budget_pct} unavailable ({exc})")
            continue
        for horizon in REGRET_HORIZONS:
            pred_scores = {arm: _amortized_ms(cal[arm], horizon) for arm in sorted(cal)}
            meas_scores = {arm: _amortized_ms(by_arm[arm], horizon) for arm in sorted(by_arm)}
            oracle_arm = min(meas_scores, key=lambda a: meas_scores[a])
            model_arm = min(pred_scores, key=lambda a: pred_scores[a])
            oracle_ms = meas_scores[oracle_arm]
            model_ms = meas_scores[model_arm]

            def _pick_default(prefs: tuple[str, ...]) -> tuple[str | None, float | None]:
                for p in prefs:
                    if p in meas_scores:
                        return p, meas_scores[p]
                return None, None

            eager_arm, eager_ms = _pick_default(eager_defaults.get(model, ()))
            sm80_arm, sm80_ms = _pick_default(static_graph_defaults.get(model, ()))
            heur_arm, heur_ms = _pick_default(heuristic_fastest_step.get(model, ()))

            def _regret(val: float | None) -> float | None:
                if val is None or oracle_ms <= 0:
                    return None
                return (val / oracle_ms) - 1.0

            out.append(
                {
                    "model": model,
                    "resolution": res,
                    "budget_pct": budget_pct,
                    "horizon_R": horizon,
                    "oracle_best_arm": oracle_arm,
                    "oracle_best_ms": oracle_ms,
                    "model_selected_arm": model_arm,
                    "model_selected_ms": model_ms,
                    "model_regret": _regret(model_ms),
                    "fixed_eager_arm": eager_arm,
                    "fixed_eager_ms": eager_ms,
                    "fixed_eager_regret": _regret(eager_ms),
                    "fixed_sm80_graph_arm": sm80_arm,
                    "fixed_sm80_graph_ms": sm80_ms,
                    "fixed_sm80_graph_regret": _regret(sm80_ms),
                    "simple_heuristic_arm": heur_arm,
                    "simple_heuristic_ms": heur_ms,
                    "simple_heuristic_regret": _regret(heur_ms),
                }
            )
    return out


def compute_d1_d2_tables(merged: dict[str, Any]) -> dict[str, Any]:
    """Summarize D1 per-layer Top-K and D2 request/step controller ablations."""
    dense_map = _dense_lookup_by_case(merged["stages"].get("H2", []))
    h10_rows = merged["stages"].get("H10", [])

    def _summarize_arm_list(rows: list[dict[str, Any]], *, extra_fields: tuple[str, ...] = ()) -> list[dict[str, Any]]:
        grouped = _group_by(rows, lambda r: (str(r.get("split")), str(r["arm"])))
        summary = []
        for (split, arm), items in sorted(grouped.items()):
            walls = [float(r["request_wall_ms"]) for r in items]
            sparse_ms = [float(r["sparse_step_ms"]) for r in items if r.get("sparse_step_ms") is not None]
            speedups = [
                float(dense_map[("flux", int(r["resolution"]), str(r["case_tag"]))]["request_wall_ms"]) / float(r["request_wall_ms"])
                for r in items
                if ("flux", int(r["resolution"]), str(r["case_tag"])) in dense_map and float(r["request_wall_ms"]) > 0
            ]
            row_out: dict[str, Any] = {
                "split": split,
                "arm": arm,
                "n": len(items),
                "median_wall_ms": _median_or_none(walls),
                "median_sparse_step_ms": _median_or_none(sparse_ms),
                "median_full_steps": _median_or_none([float(r["full_steps"]) for r in items]),
                "median_sparse_steps": _median_or_none([float(r["sparse_steps"]) for r in items]),
                "median_reuse_steps": _median_or_none([float(r["reuse_steps"]) for r in items]),
                "median_speedup_vs_dense": _median_or_none(speedups) if len(speedups) == len(items) else None,
            }
            for field in extra_fields:
                vals = [float(r[field]) for r in items if r.get(field) is not None]
                row_out[f"mean_{field}"] = _mean_or_none(vals)
            summary.append(row_out)
        return summary

    d1_rows = [r for r in h10_rows if str(r.get("arm") or "").startswith("perlayer_")]
    d2_route_rows = [
        r for r in h10_rows
        if str(r.get("arm") or "") in ("fixed_aggr_konly", "fixed_cons_konly", "fixed_aggr_kb", "fixed_cons_kb")
    ]
    d2_step_rows = [
        r for r in h10_rows
        if str(r.get("arm") or "").startswith("ctrl_")
    ]
    # Include adaptive online_pad64 / online_pack from H2 if present at FLUX 768 online_heldout
    adaptive_pad64 = [
        r for r in merged["stages"].get("H2", [])
        if int(r.get("resolution") or 0) == 768
        and str(r.get("split")) == "online_heldout"
        and str(r.get("arm")) == "online_pad64"
    ]
    return {
        "d1_perlayer": _summarize_arm_list(
            d1_rows, extra_fields=("layer_to_layer_jaccard", "step_to_step_jaccard")
        ),
        "d2_route": _summarize_arm_list(d2_route_rows + adaptive_pad64),
        "d2_step": _summarize_arm_list(d2_step_rows + adaptive_pad64),
    }


def _group_by(items: list[dict[str, Any]], key_fn) -> dict[Any, list[dict[str, Any]]]:
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        groups[key_fn(item)].append(item)
    return dict(groups)


def compute_h12_spatial_tables(
    merged: dict[str, Any],
    issues: list[str] | None = None,
) -> dict[str, Any]:
    """Summarize H12 FLUX spatial kernel E2E requests and SM90 microbenchmark tables."""
    h12_rows = merged["stages"].get("H12", [])
    h2_dense = [r for r in merged["stages"].get("H2", []) if r.get("arm") == "dense"]
    dense_map = _dense_lookup_by_case(h2_dense + h12_rows)
    grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in h12_rows:
        grouped[(int(row.get("resolution") or 0), str(row.get("split") or ""), str(row.get("arm") or ""))].append(row)

    requests_summary: list[dict[str, Any]] = []
    for (res, split, arm), grp in sorted(grouped.items()):
        try:
            gpu_uuid = same_device(grp)
        except (ValueError, KeyError) as exc:
            if issues is not None:
                issues.append(f"H12 {res} {split} {arm} unavailable ({exc})")
            continue
        walls = [float(r["request_wall_ms"]) for r in grp]
        denoises = [float(r["denoise_ms"]) for r in grp if r.get("denoise_ms") is not None]
        sparse_ms = [float(r["sparse_step_ms"]) for r in grp if r.get("sparse_step_ms") is not None]
        s1_ms = [float(r["stage1_steady_step_ms"]) for r in grp if r.get("stage1_steady_step_ms") is not None]
        s2_ms = [float(r["stage2_steady_step_ms"]) for r in grp if r.get("stage2_steady_step_ms") is not None]
        tile_fracs = [float(r["active_2x2_tile_frac"]) for r in grp if r.get("active_2x2_tile_frac") is not None]
        gate_vals = [bool(r["pooled_bg_gate_passed"]) for r in grp if r.get("pooled_bg_gate_passed") is not None]
        act_steps = [float(r["pooled_bg_active_steps"]) for r in grp if r.get("pooled_bg_active_steps") is not None]
        fb_steps = [float(r["pooled_bg_fallback_steps"]) for r in grp if r.get("pooled_bg_fallback_steps") is not None]
        s2_steps = [float(r["pooled_bg_stage2_full_kv_steps"]) for r in grp if r.get("pooled_bg_stage2_full_kv_steps") is not None]
        allocs = [float(r["peak_allocated_bytes"]) for r in grp if r.get("peak_allocated_bytes") is not None]
        resvs = [float(r["peak_reserved_bytes"]) for r in grp if r.get("peak_reserved_bytes") is not None]
        pairs = [
            (dense_map[("flux", res, str(r.get("case_tag") or r.get("source_id") or ""))], r)
            for r in grp
            if ("flux", res, str(r.get("case_tag") or r.get("source_id") or "")) in dense_map
        ]
        if arm == "dense":
            speedup = 1.0
        elif pairs:
            try:
                same_device([d for d, _ in pairs], expected=gpu_uuid)
            except (ValueError, KeyError) as exc:
                if issues is not None:
                    issues.append(f"H12 {res} {split} {arm} unavailable ({exc})")
                speedup = None
            else:
                speedup = mean(float(d["request_wall_ms"]) for d, _ in pairs) / mean(
                    float(c["request_wall_ms"]) for _, c in pairs
                )
        else:
            speedup = None
        requests_summary.append({
            "resolution": res,
            "split": split,
            "arm": arm,
            "n": len(grp),
            "gpu_uuid": gpu_uuid,
            "kernel_opt_mode": str(grp[0].get("kernel_opt_mode") or "off"),
            "tile_align_k": bool(grp[0].get("tile_align_k", False)),
            "mean_wall_ms": _mean_or_none(walls),
            "median_wall_ms": _median_or_none(walls),
            "median_denoise_ms": _median_or_none(denoises),
            "median_sparse_step_ms": _median_or_none(sparse_ms),
            "stage1_steady_step_ms": _mean_or_none(s1_ms),
            "stage2_steady_step_ms": _mean_or_none(s2_ms),
            "speedup_vs_dense": speedup,
            "gate_pass_rate": (sum(1 for g in gate_vals if g) / len(gate_vals)) if gate_vals else None,
            "mean_active_2x2_tile_frac": _mean_or_none(tile_fracs),
            "pooled_bg_active_steps": _mean_or_none(act_steps),
            "pooled_bg_fallback_steps": _mean_or_none(fb_steps),
            "pooled_bg_stage2_full_kv_steps": _mean_or_none(s2_steps),
            "peak_allocated_gib": (max(allocs) / (1024.0 ** 3)) if allocs else None,
            "peak_reserved_gib": (max(resvs) / (1024.0 ** 3)) if resvs else None,
        })

    microbench_rows: list[dict[str, Any]] = []
    fused_qk_rows: list[dict[str, Any]] = []
    prep_rows: list[dict[str, Any]] = []
    for _shard, payload in sorted((merged.get("h12_artifacts") or {}).items()):
        if not isinstance(payload, dict):
            continue
        if payload.get("morphologies"):
            microbench_rows.extend(payload["morphologies"])
        if payload.get("fused_qk_op_bench"):
            fused_qk_rows.extend(payload["fused_qk_op_bench"])
        if payload.get("prep_bench"):
            prep_rows.extend(payload["prep_bench"])
    return {
        "requests": requests_summary,
        "microbench": microbench_rows,
        "fused_qk_op_bench": fused_qk_rows,
        "prep_bench": prep_rows,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render unified H20 tables report as structured Markdown."""
    lines = [
        "# Track H Unified H20 Analysis & SIGMETRICS Tables",
        "",
        f"Run directories {', '.join(f'`{d}`' for d in report['provenance']['run_dirs'])}",
        "",
    ]

    lines.append("## Online H20 requests (48 paired sources per row)\n")
    lines.append(_md_table(
        ["Stage", "Model", "Res", "Arm", "Mean Dense(ms)", "Mean request(ms)", "Ratio of means", "Full step share"],
        [[r["stage"], r["model"], str(r["resolution"]), r["arm"], _fmt(r["mean_dense_ms"], 1),
          _fmt(r["mean_request_ms"], 1), _fmt(r["speedup"], 3, "x"), _fmt(r["full_share_pct"], 2, "%")]
         for r in report["online_main"]]))
    lines.append("## Qwen paired changes relative to varlen (negative means faster)\n")
    def change(values):
        low, high = values["ci95_pct"]
        return f"{values['change_pct']:+.2f}% [{low:+.2f}, {high:+.2f}]"

    lines.append(_md_table(
        ["Shard", "Protocol", "Candidate", "N", "Identical traces", "Sparse step (95% CI)", "Request (95% CI)"],
        [[shard, "fixed 20%" if shard.startswith("fixed48") else pair["split"], pair["candidate"],
          str(pair["n"]), str(pair["same_trajectory"]), change(pair["sparse"]), change(pair["request"])]
         for shard, pairs in sorted(report["attention"].items()) for pair in pairs]))
    lines.append("## 1. H20 3-Model Fixed-Trace N=48 Attribution & Fixed-Tax Decomposition\n")
    t1_rows = [
        [
            r["model"], str(r["resolution"]), r["arm"], str(r["n"]),
            _fmt(r["median_wall_ms"], 1), _fmt(r["median_sparse_step_ms"], 1),
            _fmt(r["median_overhead_ms"], 1), _fmt(r["median_overhead_pct"], 1, "%"),
            str(r["n_dense_pairs"]), _fmt(r["median_speedup_vs_dense"], 2, "x"),
        ]
        for r in report["fixed48_attribution"]
    ]
    lines.append(_md_table(
        ["Model", "Res", "Arm", "N", "MedWall(ms)", "MedSparse(ms)", "Residual(ms)", "Residual(%)", "Dense pairs", "MedSpeedup"],
        t1_rows,
    ))

    lines.append("\n### 1.1 Steady sparse-step fits on cal3 at 10%, 20% and 35%\n")
    lines.append(_md_table(
        ["Model", "Res", "Arm", "alpha(ms)", "beta(ms)", "R²", "r_tax", "Fixed share at 20%"],
        [[r["model"], str(r["resolution"]), r["arm"], _fmt(r["alpha_ms"], 2), _fmt(r["beta_ms"], 2),
          _fmt(r["r_squared"], 4), _fmt(r["r_tax_pct"], 2, "%"), _fmt(r["fixed_share_at_20_pct"], 2, "%")]
         for r in report["step_fits"]]))
    lines.append("\n## 2. Layer 1 Byte-Exact Equivalence Verification\n")
    t2_rows = [
        [r["shard"], r["reference_arm"], r["arm"], f"{r['matched']}/{r['total']}", "INCOMPLETE" if r["total"] != 48 else "PASS" if r["all_exact"] else "FAIL"]
        for r in report["layer1_equivalence"]
    ]
    lines.append(_md_table(["Shard", "RefArm", "Arm", "Exact", "Status"], t2_rows))

    lines.append("\n## 3. Expanded H4 Analytical Cost Model Validation (cal3 -> online_heldout)\n")
    t3_rows = [
        [
            r["group"], str(r["n_cal"]), str(r["n_heldout"]),
            _fmt(r["alpha_ms"], 1), _fmt(r["beta_ms"], 1),
            _fmt(r["mean_predicted_ms"], 1), _fmt(r["mean_measured_ms"], 1),
            _fmt(r["bias_pct"], 2, "%"), _fmt(r["mape_pct"], 2, "%"),
            " – ".join(_fmt(v, 2, "%") for v in r["mape_ci95_pct"]), r["status"],
        ]
        for r in report["h4_expanded"]
    ]
    lines.append(_md_table(
        ["Group", "N_cal", "N_eval", "alpha(ms)", "beta(ms)", "Pred(ms)", "Meas(ms)", "Bias", "MAPE", "95% CI", "Status"],
        t3_rows,
    ))

    lines.append("\n## 4. PyGim-Style Discrete Selection Regret Across Session Horizons R\n")
    t4_rows = [
        [
            r["model"], str(r["resolution"]), f"{r['budget_pct']}%", str(r["horizon_R"]),
            f"{r['oracle_best_arm']} ({_fmt(r['oracle_best_ms'], 0)})",
            f"{r['model_selected_arm']} ({_fmt(r['model_selected_ms'], 0)})",
            _fmt(100.0 * r["model_regret"] if r["model_regret"] is not None else None, 2, "%"),
            f"{r['fixed_eager_arm']} ({_fmt(100.0 * r['fixed_eager_regret'] if r['fixed_eager_regret'] is not None else None, 2, '%')})" if r["fixed_eager_arm"] else "-",
            f"{r['fixed_sm80_graph_arm']} ({_fmt(100.0 * r['fixed_sm80_graph_regret'] if r['fixed_sm80_graph_regret'] is not None else None, 2, '%')})" if r["fixed_sm80_graph_arm"] else "-",
            f"{r['simple_heuristic_arm']} ({_fmt(100.0 * r['simple_heuristic_regret'] if r['simple_heuristic_regret'] is not None else None, 2, '%')})" if r["simple_heuristic_arm"] else "-",
        ]
        for r in report["selection_regret"]
    ]
    lines.append(_md_table(
        ["Model", "Res", "K", "R", "MeasuredBest", "ModelSelected", "ModelRegret", "FixedEager(Reg)", "FixedSM80(Reg)", "Heuristic(Reg)"],
        t4_rows,
    ))

    d1_d2 = report["d1_d2"]
    lines.append("\n## 5. D1 Per-Layer Top-K & D2 Controller Ablations (FLUX 768px)\n")
    lines.append("### 5.1 D1 Per-Layer vs Layer-Shared Top-K\n")
    d1_rows = [
        [
            r["split"], r["arm"], str(r["n"]),
            _fmt(r["median_wall_ms"], 1), _fmt(r["median_sparse_step_ms"], 1),
            f"{_fmt(r['median_full_steps'], 0)}/{_fmt(r['median_sparse_steps'], 0)}/{_fmt(r['median_reuse_steps'], 0)}",
            _fmt(r.get("mean_layer_to_layer_jaccard"), 3),
            _fmt(r.get("mean_step_to_step_jaccard"), 3),
        ]
        for r in d1_d2["d1_perlayer"]
    ]
    lines.append(_md_table(["Split", "Arm", "N", "MedWall(ms)", "MedSparse(ms)", "D/S/R", "LayerJacc", "StepJacc"], d1_rows))

    lines.append("\n### 5.2 D2 Request-Level Routing Ablation\n")
    d2r_rows = [
        [
            r["split"], r["arm"], str(r["n"]),
            _fmt(r["median_wall_ms"], 1), _fmt(r["median_sparse_step_ms"], 1),
            f"{_fmt(r['median_full_steps'], 0)}/{_fmt(r['median_sparse_steps'], 0)}/{_fmt(r['median_reuse_steps'], 0)}",
            _fmt(r["median_speedup_vs_dense"], 2, "x"),
        ]
        for r in d1_d2["d2_route"]
    ]
    lines.append(_md_table(["Split", "Arm", "N", "MedWall(ms)", "MedSparse(ms)", "D/S/R", "MedSpeedup"], d2r_rows))

    lines.append("\n### 5.3 D2 Step-Level Controller Ablation\n")
    d2s_rows = [
        [
            r["split"], r["arm"], str(r["n"]),
            _fmt(r["median_wall_ms"], 1), _fmt(r["median_sparse_step_ms"], 1),
            f"{_fmt(r['median_full_steps'], 0)}/{_fmt(r['median_sparse_steps'], 0)}/{_fmt(r['median_reuse_steps'], 0)}",
            _fmt(r["median_speedup_vs_dense"], 2, "x"),
        ]
        for r in d1_d2["d2_step"]
    ]
    lines.append(_md_table(["Split", "Arm", "N", "MedWall(ms)", "MedSparse(ms)", "D/S/R", "MedSpeedup"], d2s_rows))

    h12 = report.get("h12_spatial") or {}
    if h12.get("requests") or h12.get("microbench") or h12.get("fused_qk_op_bench") or h12.get("prep_bench"):
        lines.append("\n## 6. H12 FLUX Spatial Kernels & Structural-to-System Coupling\n")
        if h12.get("requests"):
            lines.append("### 6.1 H12 End-to-End FLUX Requests\n")
            lines.append(_md_table(
                ["Res", "Split", "Arm", "N", "Mode", "AlignK", "MeanWall(ms)", "MedDenoise(ms)",
                 "MedSparse(ms)", "Stage1(ms)", "Stage2(ms)", "Speedup", "GatePass", "TileFrac", "Alloc(GiB)"],
                [
                    [
                        str(r["resolution"]), r["split"], r["arm"], str(r["n"]), r["kernel_opt_mode"],
                        "Y" if r["tile_align_k"] else "N",
                        _fmt(r["mean_wall_ms"], 1), _fmt(r["median_denoise_ms"], 1),
                        _fmt(r["median_sparse_step_ms"], 2), _fmt(r["stage1_steady_step_ms"], 2),
                        _fmt(r["stage2_steady_step_ms"], 2), _fmt(r["speedup_vs_dense"], 2, "x"),
                        _fmt(100.0 * r["gate_pass_rate"] if r["gate_pass_rate"] is not None else None, 1, "%"),
                        _fmt(r["mean_active_2x2_tile_frac"], 3), _fmt(r["peak_allocated_gib"], 2),
                    ]
                    for r in h12["requests"]
                ],
            ))
        if h12.get("microbench"):
            lines.append("### 6.2 H12 57-Layer SM90 Spatial Microbenchmark\n")
            lines.append(_md_table(
                ["Res", "Layout", "Morphology", "TileFrac", "Flip", "Gate", "SDPA(ms)", "cuDNN(ms)", "TritonFA(ms)",
                 "Reg1(ms)", "Reg2(ms)", "Repack(ms)", "GatedEff(ms)", "vsSDPA", "vsCuDNN", "vsTriFA"],
                [
                    [
                        str(m.get("resolution", "-")), str(m.get("layout", "-")), str(m.get("morphology", "-")),
                        _fmt(m.get("active_2x2_tile_frac"), 3),
                        _fmt(m.get("bg_flip_rate"), 3),
                        "PASS" if m.get("gate_passed") else "FALLBACK",
                        _fmt(m.get("base_full_sdpa_ms"), 2), _fmt(m.get("base_full_cudnn_ms"), 2),
                        _fmt(m.get("triton_full_fa_ms"), 2),
                        _fmt(m.get("regime1_fused_qk_ms"), 2), _fmt(m.get("regime2_pooled_bg_ms"), 2),
                        _fmt(m.get("repack_every_step_ms"), 2),
                        _fmt(m.get("gated_effective_step_ms"), 2),
                        _fmt(m.get("speedup_vs_sdpa"), 2, "x"),
                        _fmt(m.get("speedup_vs_cudnn_sdpa"), 2, "x"),
                        _fmt(m.get("speedup_vs_triton_fa"), 2, "x"),
                    ]
                    for m in h12["microbench"]
                ],
            ))
        if h12.get("fused_qk_op_bench"):
            lines.append("### 6.3 H12 57-Layer Standalone Fused QK+RoPE+KV Microbenchmark\n")
            lines.append(_md_table(
                ["Res", "Layout", "K", "UnfusedOp(ms)", "FusedOp(ms)", "OpSpeedup",
                 "Act+cuDNN(ms)", "Fused+cuDNN(ms)", "vsAct(cuDNN)", "Act+Flash(ms)", "Fused+Flash(ms)"],
                [
                    [
                        str(r.get("resolution", "-")),
                        str(r.get("layout", "-")),
                        str(r.get("k_aligned", "-")),
                        _fmt(r.get("unfused_qk_op_ms"), 2),
                        _fmt(r.get("fused_qk_op_ms"), 2),
                        _fmt(r.get("fused_qk_op_speedup"), 2, "x"),
                        _fmt(r.get("act_full_cudnn_ms"), 2),
                        _fmt(r.get("regime1_fused_cudnn_ms"), 2),
                        _fmt(r.get("combined_speedup_cudnn"), 2, "x"),
                        _fmt(r.get("act_full_sdpa_ms"), 2),
                        _fmt(r.get("regime1_fused_qk_ms"), 2),
                    ]
                    for r in h12["fused_qk_op_bench"]
                ],
            ))
        if h12.get("prep_bench"):
            lines.append("### 6.4 H12 57-Layer Shared Plan vs Per-Layer Prep Microbenchmark\n")
            lines.append(_md_table(
                ["Res", "K", "Shared1xCG(ms)", "PerLayer57x1GS_CG(ms)", "Speedup1GS",
                 "PerLayer57x2GS_CG(ms)", "Speedup2GS", "SharedEager(ms)", "PerLayer2GSEager(ms)", "SpeedupEager"],
                [
                    [
                        str(p.get("resolution", "-")),
                        str(p.get("k_tok", "-")),
                        _fmt(p.get("shared_1x_cg_ms"), 3),
                        _fmt(p.get("per_layer_57x_1gs_cg_ms"), 3),
                        _fmt(p.get("speedup_1gs_cg"), 2, "x"),
                        _fmt(p.get("per_layer_57x_2gs_cg_ms"), 3),
                        _fmt(p.get("speedup_2gs_cg"), 2, "x"),
                        _fmt(p.get("shared_1x_eager_ms"), 3),
                        _fmt(p.get("per_layer_57x_2gs_eager_transfer_ms"), 3),
                        _fmt(p.get("speedup_2gs_eager_transfer"), 2, "x"),
                    ]
                    for p in h12["prep_bench"]
                ],
            ))

    if report["unavailable"]:
        lines.append("## Unavailable estimates\n")
        lines.extend("- " + issue for issue in report["unavailable"])
    return "\n".join(lines) + "\n"


def build_unified_report(
    run_dirs: list[Path],
    *,
    a40_baseline_path: Path | None = None,
) -> dict[str, Any]:
    merged = load_merged_runs(run_dirs)
    a40_data = _read_json(a40_baseline_path) if a40_baseline_path and a40_baseline_path.is_file() else None
    issues = []
    return {
        "schema_version": 2,
        "unavailable": issues,
        "step_fits": compute_step_fits(merged),
        "online_main": online_main_table(merged, issues),
        "attention": merged["attention"],
        "kind": "h20_unified_tables",
        "provenance": {
            "run_dirs": merged["run_dirs"],
            "row_counts_by_stage": {st: len(rows) for st, rows in merged["stages"].items()},
            "sessions_by_stage": {st: len(sess) for st, sess in merged["sessions"].items()},
        },
        "fixed48_attribution": compute_fixed48_attribution(merged, a40_baseline=a40_data),
        "layer1_equivalence": compute_equivalence_table(merged),
        "h4_expanded": compute_expanded_h4_prediction(merged, issues),
        "selection_regret": compute_selection_regret(merged, issues),
        "d1_d2": compute_d1_d2_tables(merged),
        "h12_spatial": compute_h12_spatial_tables(merged, issues),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", type=Path, nargs="+", required=True, help="Track H H20 run directories (in chronological order)")
    parser.add_argument("--output", type=Path, default=None, help="Output directory for JSON and Markdown tables")
    parser.add_argument("--a40-baseline", type=Path, default=None, help="Optional A40 summary JSON for cross-generation columns")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    run_dirs = [p.resolve() for p in args.run_dirs]
    out_dir = (args.output or (run_dirs[-1] / "h20_unified_tables")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    report = build_unified_report(run_dirs, a40_baseline_path=args.a40_baseline)
    md = render_markdown(report)
    (out_dir / "h20_unified_tables.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "h20_unified_tables.md").write_text(md, encoding="utf-8")
    if not args.quiet:
        print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
