#!/usr/bin/env python3
"""Aggregate Track H H1-H10 runs into unified H20 paper tables and PyGim Selection Regret analysis."""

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
    if stage == "H1":
        return "qwen"
    if stage in ("H2", "H7"):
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
    """Load and merge H1-H10 request rows, sessions, and H10 summary files across run directories."""
    stage_rows: dict[str, dict[tuple, dict[str, Any]]] = defaultdict(dict)
    sessions_by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    h10_artifacts: dict[str, dict[str, Any]] = {}

    for rdir in run_dirs:
        if not rdir.is_dir():
            continue
        for stage in ("H1", "H2", "H3", "H6", "H7", "H8", "H9", "H10"):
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
                    copied["_model"] = _infer_row_model(stage, copied)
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

            if stage == "H10":
                for fname in ("equivalence_summary.json", "perlayer_summary.json", "regret_grid.json"):
                    for fpath in sorted(sdir.glob(f"shards/*/{fname}")):
                        key = f"{fpath.parent.name}/{fname}"
                        h10_artifacts[key] = _read_json(fpath)

    all_rows_by_stage = {st: list(mapping.values()) for st, mapping in stage_rows.items()}
    return {
        "run_dirs": [str(p) for p in run_dirs],
        "stages": all_rows_by_stage,
        "sessions": dict(sessions_by_stage),
        "h10_artifacts": h10_artifacts,
    }


def _dense_lookup_by_case(rows: list[dict[str, Any]]) -> dict[tuple[str, int, str], dict[str, Any]]:
    lookup: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in rows:
        if str(row.get("arm")) == "dense":
            key = (str(row["_model"]), int(row["resolution"]), str(row.get("case_tag") or row.get("source_id") or ""))
            lookup[key] = row
    return lookup


def compute_fixed48_attribution(merged: dict[str, Any], *, a40_baseline: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Compute H20 3-model fixed-trace N=48 attribution and Fig. 2 fixed-tax breakdown."""
    all_rows = [r for lst in merged["stages"].values() for r in lst]
    dense_map = _dense_lookup_by_case(all_rows)
    h10_rows = merged["stages"].get("H10", [])
    target_splits = {"online_heldout", "fixed_heldout"}

    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in h10_rows:
        if str(row.get("split")) in target_splits and int(row.get("budget_pct", 20)) == 20:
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
            if d_row and w > 0:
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
            "median_tax_ms": _median_or_none(taxes),
            "median_r_tax_pct": (100.0 * median(r_taxes)) if r_taxes else None,
            "median_speedup_vs_dense": _median_or_none(speedups),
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


def compute_expanded_h4_prediction(merged: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluate cal3-calibrated cost model predictions on disjoint N=48 held-out arms."""
    by_stage = merged["stages"]
    all_rows = [r for lst in by_stage.values() for r in lst]

    def _rows_for(model: str, res: int, split: str, arm: str) -> list[dict[str, Any]]:
        return [
            r for r in all_rows
            if r["_model"] == model
            and int(r["resolution"]) == res
            and str(r.get("split")) == split
            and str(r.get("arm")) == arm
        ]

    specs = [
        ("flux", 768, "sparseedit_pack", "online_pack"),
        ("flux", 768, "sparseedit_pad64", "online_pad64"),
        ("flux", 1024, "sparseedit_pack", "online_pack"),
        ("flux", 1024, "sparseedit_pad64", "online_pad64"),
        ("qwen", 768, "varlen_joint_cfg_b2", "online_kb"),
        ("qwen", 1024, "varlen_joint_cfg_b2", "online_kb"),
        ("qwen", 768, "masked_joint_cfg_b2", "online_kb_masked"),
        ("qwen", 1024, "masked_joint_cfg_b2", "online_kb_masked"),
        ("longcat", 1024, "ready", "online_kb"),
        ("longcat", 1024, "sparse_graph", "online_kb"),
    ]
    out: list[dict[str, Any]] = []
    for model, res, fixed_arm, online_arm in specs:
        fixed_cal = _rows_for(model, res, "cal3", fixed_arm)
        holdout = _rows_for(model, res, "online_heldout", online_arm)
        if not fixed_cal or not holdout:
            continue
        # Reuse step timing calibrated strictly on online_cal3
        reuse_cal = [
            base_features(r) | {"reuse_ms": r["reuse_step_ms"]}
            for r in _rows_for(model, res, "online_cal3", online_arm)
            if int(r.get("reuse_steps") or 0) > 0
        ]
        try:
            pred = predict_group(
                [fixed_features(r) for r in fixed_cal],
                [online_features(r) for r in holdout],
                reuse_cal,
            )
        except Exception:
            continue
        cal = pred["calibration"]
        val = pred["validation"]
        out.append(
            {
                "group": f"{model}_{res}_{fixed_arm}->{online_arm}",
                "model": model,
                "resolution": res,
                "fixed_arm": fixed_arm,
                "online_arm": online_arm,
                "n_cal": len(fixed_cal),
                "n_heldout": len(holdout),
                "tau_pre_ms": cal["tau_pre"],
                "rho_step_ms": cal["rho_step"],
                "alpha_outside_ms": cal["alpha_outside"],
                "mean_predicted_ms": val["mean_predicted_ms"],
                "mean_measured_ms": val["mean_measured_ms"],
                "bias_pct": val["bias_pct"],
                "mape_pct": val["mape_pct"],
                "status": val.get("status"),
            }
        )
    return out


def _estimate_candidate_amortized_ms(
    cand_rows: list[dict[str, Any]],
    *,
    cal_capture_ms: float | None = None,
    horizon: int,
) -> tuple[float | None, float | None]:
    """Return (measured_amortized_ms, analytical_predicted_ms) for candidate arm over session length R."""
    if not cand_rows:
        return None, None
    cold_rows = [r for r in cand_rows if int(r.get("repetition") or 0) == 0 and float(r.get("capture_trials") or 0) > 0]
    warm_rows = [r for r in cand_rows if float(r.get("capture_trials") or 0) == 0]
    if not warm_rows:
        warm_rows = cand_rows

    warm_ms = float(median(float(r["request_wall_ms"]) for r in warm_rows))
    if cold_rows:
        cold_ms = float(median(float(r["request_wall_ms"]) for r in cold_rows))
        meas_cap = float(median(float(r.get("capture_wall_ms") or max(0.0, cold_ms - warm_ms)) for r in cold_rows))
    else:
        cold_ms = warm_ms
        meas_cap = 0.0

    # Measured out-of-sample amortized latency across R requests
    meas_r = (cold_ms + (horizon - 1) * warm_ms) / horizon

    # Analytical cost estimate from step timing + capture tax
    comp_med = median(float(r.get("computed_forward_ms") or warm_ms) for r in warm_rows)
    out_med = median(float(r.get("request_overhead_ms") or 0.0) for r in warm_rows)
    reuse_med = median(float(r.get("reuse_steps") or 0.0) * float(r.get("reuse_step_ms") or 0.0) for r in warm_rows)
    pred_warm = comp_med + out_med + reuse_med
    cap_cost = cal_capture_ms if cal_capture_ms is not None else meas_cap
    pred_r = pred_warm + (cap_cost / horizon if cold_rows or (cal_capture_ms and cal_capture_ms > 0) else 0.0)
    return meas_r, pred_r


def compute_selection_regret(merged: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute PyGim-style discrete configuration Selection Regret across session horizons R."""
    all_rows = [r for lst in merged["stages"].values() for r in lst]
    regret_rows = [
        r for r in all_rows
        if str(r.get("split") or "").startswith("regret_")
    ]
    cal_rows = [
        r for r in all_rows
        if str(r.get("split") or "") == "cal3"
    ]
    cal_capture_by_arm: dict[tuple[str, int, str], float] = {}
    for (model, res, arm), items in _group_by(cal_rows, lambda r: (str(r["_model"]), int(r["resolution"]), str(r["arm"]))).items():
        caps = [float(r.get("capture_wall_ms") or 0.0) for r in items if float(r.get("capture_trials") or 0) > 0]
        if caps:
            cal_capture_by_arm[(model, res, arm)] = float(median(caps))

    cells = _group_by(
        regret_rows,
        lambda r: (str(r["_model"]), int(r["resolution"]), int(r.get("budget_pct") or round(100 * float(r.get("ratio") or 0.0)))),
    )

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
        by_arm = _group_by(items, lambda r: str(r["arm"]))
        # Exclude online dynamic routing rows from the fixed-trace candidate grid
        candidate_arms = [arm for arm in sorted(by_arm) if not arm.startswith("online_")]
        if len(candidate_arms) < 2:
            continue

        for horizon in REGRET_HORIZONS:
            meas_scores: dict[str, float] = {}
            pred_scores: dict[str, float] = {}
            for arm in candidate_arms:
                meas_r, pred_r = _estimate_candidate_amortized_ms(
                    by_arm[arm],
                    cal_capture_ms=cal_capture_by_arm.get((model, res, arm)),
                    horizon=horizon,
                )
                if meas_r is not None and pred_r is not None:
                    meas_scores[arm] = meas_r
                    pred_scores[arm] = pred_r
            if len(meas_scores) < 2:
                continue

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
    all_rows = [r for lst in merged["stages"].values() for r in lst]
    dense_map = _dense_lookup_by_case(all_rows)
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
                "median_speedup_vs_dense": _median_or_none(speedups),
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


def render_markdown(report: dict[str, Any]) -> str:
    """Render unified H20 tables report as structured Markdown."""
    lines = [
        "# Track H Unified H20 Analysis & SIGMETRICS Tables",
        "",
        f"Run dirs: {', '.join(f'`{d}`' for d in report['provenance']['run_dirs'])}",
        "",
    ]

    lines.append("## 1. H20 3-Model Fixed-Trace N=48 Attribution & Fixed-Tax Decomposition\n")
    t1_rows = [
        [
            r["model"], str(r["resolution"]), r["arm"], str(r["n"]),
            _fmt(r["median_wall_ms"], 1), _fmt(r["median_sparse_step_ms"], 1),
            _fmt(r["median_tax_ms"], 1), _fmt(r["median_r_tax_pct"], 1, "%"),
            _fmt(r["median_speedup_vs_dense"], 2, "x"),
        ]
        for r in report["fixed48_attribution"]
    ]
    lines.append(_md_table(
        ["Model", "Res", "Arm", "N", "MedWall(ms)", "MedSparse(ms)", "MedTax(ms)", "r_tax", "MedSpeedup"],
        t1_rows,
    ))

    lines.append("\n## 2. Layer 1 Byte-Exact Equivalence Verification\n")
    t2_rows = [
        [r["shard"], r["reference_arm"], r["arm"], f"{r['matched']}/{r['total']}", "PASS" if r["all_exact"] else "FAIL"]
        for r in report["layer1_equivalence"]
    ]
    lines.append(_md_table(["Shard", "RefArm", "Arm", "Exact", "Status"], t2_rows))

    lines.append("\n## 3. Expanded H4 Analytical Cost Model Validation (cal3 -> online_heldout)\n")
    t3_rows = [
        [
            r["group"], str(r["n_cal"]), str(r["n_heldout"]),
            _fmt(r["tau_pre_ms"], 1), _fmt(r["rho_step_ms"], 1),
            _fmt(r["mean_predicted_ms"], 1), _fmt(r["mean_measured_ms"], 1),
            _fmt(r["bias_pct"], 2, "%"), _fmt(r["mape_pct"], 2, "%"),
        ]
        for r in report["h4_expanded"]
    ]
    lines.append(_md_table(
        ["Group", "N_cal", "N_eval", "tau_pre(ms)", "rho_step(ms)", "Pred(ms)", "Meas(ms)", "Bias", "MAPE"],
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

    return "\n".join(lines) + "\n"


def build_unified_report(
    run_dirs: list[Path],
    *,
    a40_baseline_path: Path | None = None,
) -> dict[str, Any]:
    merged = load_merged_runs(run_dirs)
    a40_data = _read_json(a40_baseline_path) if a40_baseline_path and a40_baseline_path.is_file() else None
    return {
        "schema_version": 1,
        "kind": "h20_unified_tables",
        "provenance": {
            "run_dirs": merged["run_dirs"],
            "row_counts_by_stage": {st: len(rows) for st, rows in merged["stages"].items()},
            "sessions_by_stage": {st: len(sess) for st, sess in merged["sessions"].items()},
        },
        "fixed48_attribution": compute_fixed48_attribution(merged, a40_baseline=a40_data),
        "layer1_equivalence": compute_equivalence_table(merged),
        "h4_expanded": compute_expanded_h4_prediction(merged),
        "selection_regret": compute_selection_regret(merged),
        "d1_d2": compute_d1_d2_tables(merged),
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
