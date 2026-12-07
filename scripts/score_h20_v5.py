#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate returned H20 receipts and score the frozen cal3/held-out partition."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from roofline_accounting import account_geometry
from roofline_calibration import calibrate_runs, hardware_regime, validate_online_runs

ROOT = Path(__file__).resolve().parent.parent
ROOFLINE_NAME = "roofline_summary_v2.json"
DEFAULT_ROOFLINE = ROOT / "config" / ROOFLINE_NAME
if not DEFAULT_ROOFLINE.is_file():
    DEFAULT_ROOFLINE = ROOT / "artifacts/c3_roofline_and_regime" / ROOFLINE_NAME
PATHS = {
    "H1": {"qwen": [("varlen_joint_cfg_b2", "online_kb", "frozen_text_varlen_joint")]},
    "H2": {"flux": [
        ("sparseedit_pack", "online_pack", "dynamic_text_joint"),
        ("sparseedit_pad64", "online_pad64", "prefix64_joint"),
    ]},
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_receipt(path):
    root = path.parent.resolve()
    receipt = read(path)
    for name, digest in receipt["output_sha256"].items():
        artifact = (root / name).resolve()
        if not artifact.is_relative_to(root) or sha(artifact) != digest:
            raise ValueError(f"Returned receipt checksum differs: {name}")
    return receipt


def check_session_devices(uuids):
    devices = set(uuids)
    if len(devices) != 1 or not next(iter(devices)):
        raise ValueError("All H20 groups must share one physical GPU UUID")
    return devices.pop()


def trajectory_difference(reference, candidate):
    changed = []
    for step, (left, right) in enumerate(zip(reference, candidate, strict=True)):
        a, b = set(left["indices"]), set(right["indices"])
        if left["action"] != right["action"] or a != b:
            changed.append(dict(step=step, reference_action=left["action"], candidate_action=right["action"],
                                index_jaccard=len(a & b) / len(a | b) if a or b else 1))
    return dict(first_divergence_step=changed[0]["step"] if changed else None, changes=changed)


def session_summary(eager, cold, hot):
    if not hot or cold["capture_trials"] <= 0 or any(row["capture_trials"] for row in hot):
        raise ValueError("A session needs an observed cold capture and capture-free warm requests")
    hot_step = median(row["sparse_step_ms"] for row in hot)
    hot_wall = median(row["request_wall_ms"] for row in hot)
    saving = eager["sparse_step_ms"] - hot_step
    request_saving = eager["request_wall_ms"] - hot_wall
    capture = cold["capture_wall_ms"]
    empirical_overhead = max(0, cold["request_wall_ms"] - hot_wall)
    return dict(
        cold_request_wall_ms=cold["request_wall_ms"], steady_request_wall_ms=hot_wall,
        eager_request_wall_ms=eager["request_wall_ms"], capture_ms=capture, sparse_step_saving_ms=saving,
        r_star=max(1, math.ceil(capture / (eager["sparse_steps"] * saving))) if saving > 0 else None,
        measured_r_star=max(1, math.ceil(empirical_overhead / request_saving)) if request_saving > 0 else None,
        observed_hot_requests=len(hot),
        cumulative_measured_graph_ms=[cold["request_wall_ms"] + sum(row["request_wall_ms"] for row in hot[:i])
                                      for i in range(len(hot) + 1)],
    )


def online_quality_gate(rows):
    if not rows:
        raise ValueError("Online quality requires paired Dense outputs")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source_id"]].append(row)
    sources = []
    for source_id, group in sorted(grouped.items()):
        serial = [row["lpips_serial"] for row in group if row.get("lpips_serial") is not None]
        sources.append(dict(source_id=source_id,
                            delta_lpips=mean(row["lpips_dense"] for row in group),
                            delta_clip=mean(row["clip_online"] - row["clip_dense"] for row in group),
                            lpips_serial=mean(serial) if serial else None))
    lpips = mean(row["delta_lpips"] for row in sources)
    clip = mean(row["delta_clip"] for row in sources)
    serial = [row["lpips_serial"] for row in sources if row["lpips_serial"] is not None]
    values = [value for row in sources for value in (row["delta_lpips"], row["delta_clip"], row["lpips_serial"])
              if value is not None]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Online quality must contain finite scores")
    return dict(status="PASS" if lpips <= .002 and clip >= -.001 else "FAIL",
                delta_lpips=lpips, delta_clip=clip,
                exploratory_serial=dict(status="PASS" if serial and mean(serial) <= .010 else
                                        "FAIL" if serial else "UNAVAILABLE", threshold=.010,
                                        mean_lpips=mean(serial) if serial else None),
                by_source=sources)


def predict_group(calibration, holdout, reuse=()):
    cal_sources = {row["source_id"] for row in calibration}
    if len(cal_sources) != 3 or {row["source_id"] for row in reuse} - cal_sources:
        raise ValueError("Hardware constants require the same three cal3 sources")
    frequencies = Counter(row["source_id"] for row in holdout)
    cells = {(row["source_id"], row.get("repetition", 0)) for row in holdout}
    expected_reps = {row.get("repetition", 0) for row in holdout}
    if len(cells) != len(holdout) or set(frequencies.values()) != {len(expected_reps)}:
        raise ValueError("Held-out repetitions must form a balanced source matrix")
    fit = calibrate_runs(calibration, reuse_records=reuse)
    result = validate_online_runs(fit, holdout)
    return {"status": "PASS" if result["mape_target_met"] else "FAIL",
            "calibration": fit, "validation": result}


def base_features(row):
    return {field: row[field] for field in ("source_id", "gpu_uuid")} | {"ratio": row["effective_ratio"]}


def fixed_features(row):
    trials = row["capture_trials"]
    sparse_ms = row["sparse_step_ms"]
    return base_features(row) | {
        "budget_pct": round(100 * row["ratio"]), "sparse_ms": sparse_ms,
        "dense_ms": row["dense_step_ms"], "outside_ms": row["request_overhead_ms"],
        "capture_dispatch_ms": max(0, row["capture_wall_ms"] - trials * sparse_ms) if trials else 0,
    }


def online_features(row):
    return base_features(row) | {
        "wall_ms": row["request_wall_ms"], "dense_steps": row["full_steps"],
        "sparse_steps": row["sparse_steps"], "reuse_steps": row["reuse_steps"],
        "graph_trial_steps": row["capture_trials"], "repetition": row["repetition"], "num_steps": 28,
    }


def regimes(dimensions, profile, fixed):
    results = []
    for budget in (10, 20, 35):
        rows = [row for row in fixed if round(100 * row["ratio"]) == budget]
        tallies = []
        for row in rows:
            geometry = dict(dimensions, generated_tokens=row["generated_tokens"],
                            reference_tokens=row.get("reference_tokens") or dimensions["reference_tokens"])
            text = row.get("text_tokens")
            if isinstance(text, int):
                text = (text, text)
            active_text = row.get("active_text_tokens")
            if isinstance(active_text, int):
                active_text = (active_text, active_text)
            ledger = account_geometry(
                geometry, profile=profile, active_generated=round(row["effective_ratio"] * geometry["generated_tokens"]),
                text_lengths=text, active_text=active_text,
            )
            tallies.append((ledger["sparse"]["total_flops"], ledger["sparse"]["hbm_min_bytes"]))
        flops, bytes_ = (median(column) for column in zip(*tallies))
        a40 = hardware_regime(flops, bytes_, hardware="A40")
        h20 = hardware_regime(flops, bytes_, hardware="H20")
        results.append({
            "budget_pct": budget, "flops": flops, "hbm_min_bytes": bytes_,
            "h20_sparse_step_ms": median(row["sparse_step_ms"] for row in rows),
            "A40": a40, "H20": h20, "crosses_ridge": a40["regime"] != h20["regime"],
        })
    return results


def stage_group_uuid(directory, stage, side, bindings):
    if "shards" in stage:
        shard_info = stage["shards"][str(side)]
        shard_completion = (directory / shard_info["path"]).resolve()
        if not shard_completion.is_relative_to(directory.resolve()) or sha(shard_completion) != shard_info["sha256"]:
            raise ValueError(f"Shard receipt checksum differs: {directory.name}-{side}")
        shard_receipt = verify_receipt(shard_completion)
        if shard_receipt.get("status") != "PASS" or shard_receipt.get("declared_scope", {}).get("resolutions") != [side]:
            raise ValueError(f"Shard receipt scope or status invalid: {directory.name}-{side}")
        bindings[f"{directory.name}-{side}"] = shard_info["sha256"]
        return check_session_devices([shard_info["gpu_uuid"], shard_receipt["gpu_uuid"]])
    return check_session_devices([stage["gpu_uuid"]])


def score_h4(root, roofline):
    try:
        c3 = read(roofline)
        groups, bindings, group_devices = {}, {"a40_roofline": sha(roofline)}, {}
        sharded = False
        for phase, models in PATHS.items():
            directory = root / phase
            stage = verify_receipt(directory / "completion.json")
            bindings[phase] = sha(directory / "completion.json")
            if "shards" in stage:
                sharded = True
            all_rows = read(directory / "requests.json")
            for model, paths in models.items():
                for side in (768, 1024):
                    expected_uuid = stage_group_uuid(directory, stage, side, bindings)
                    rows = [row for row in all_rows if row["resolution"] == side]
                    if not rows:
                        raise ValueError(f"Missing {phase} rows for resolution {side}")
                    group_uuid = check_session_devices([expected_uuid, *(row["gpu_uuid"] for row in rows)])
                    model_id = f"{model}_{side}"
                    group_devices[model_id] = group_uuid
                    for fixed_arm, online_arm, profile in paths:
                        fixed = [row for row in rows if (row["split"], row["arm"]) == ("cal3", fixed_arm)]
                        holdout = [row for row in rows if (row["split"], row["arm"]) == ("online_heldout", online_arm)]
                        reuse = [
                            base_features(row) | {"reuse_ms": row["reuse_step_ms"]}
                            for row in rows if (row["split"], row["arm"]) == ("online_cal3", online_arm)
                            and row["reuse_steps"] > 0
                        ]
                        result = predict_group([fixed_features(row) for row in fixed],
                                               [online_features(row) for row in holdout], reuse)
                        result["regimes"] = regimes(c3["model_dimensions"][model_id], profile, fixed)
                        result["a40_affine_fits"] = {
                            key: value for key, value in c3["final_affine_fits"].items() if key.startswith(f"{model_id}:")
                        }
                        result["gpu_uuid"] = group_uuid
                        groups[f"{model_id}:{online_arm}"] = result
        unique_uuids = sorted(set(group_devices.values()))
        if not sharded:
            single_uuid = check_session_devices(list(group_devices.values()))
        else:
            single_uuid = unique_uuids[0] if len(unique_uuids) == 1 else None
        return {"status": "PASS" if all(v["status"] == "PASS" for v in groups.values()) else "FAIL",
                "protocol": "Hopper-calibrated transfer",
                "gpu_uuid": single_uuid, "gpu_uuids": unique_uuids,
                "group_gpu_uuids": group_devices, "threshold_mape_pct": 5,
                "groups": groups, "input_sha256": bindings}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"status": "BLOCKED", "reason": str(error)}


def phase_summary(directory):
    stage = read(directory / "completion.json")
    rows = read(directory / "requests.json")
    groups, dense = defaultdict(list), {}
    for row in rows:
        cell = (row["resolution"], row["split"], row["ratio"])
        groups[(*cell, row["arm"])].append(row)
        if row["arm"] == "dense":
            dense[(*cell, row["source_id"], row["repetition"])] = row
    summary = []
    for (side, split, ratio, arm), group in sorted(groups.items()):
        paired = [
            (dense[(side, split, ratio, row["source_id"], row["repetition"])], row) for row in group
            if (side, split, ratio, row["source_id"], row["repetition"]) in dense
        ]
        sparse_ms = [row["sparse_step_ms"] for row in group if row.get("sparse_step_ms")]
        summary.append(dict(
            resolution=side, split=split, ratio=ratio, arm=arm, samples=len(group),
            median_request_ms=median(row["request_wall_ms"] for row in group),
            median_sparse_step_ms=median(sparse_ms) if sparse_ms else None,
            dense_paired_requests=len(paired),
            median_dense_speedup=median(ref["request_wall_ms"] / row["request_wall_ms"] for ref, row in paired)
            if paired else None,
            exact_dense_png_pairs=sum(ref["png_sha256"] == row["png_sha256"] for ref, row in paired),
        ))
    sessions = directory / "sessions.json"
    return {"status": stage["status"], "rows": summary, "sessions": read(sessions) if sessions.exists() else [],
            "completion_sha256": sha(directory / "completion.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--roofline", type=Path, default=DEFAULT_ROOFLINE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quality-evidence", type=Path)
    parser.add_argument("--assets", type=Path, default=ROOT / "assets")
    args = parser.parse_args()
    session = args.run / "completion.json"
    verify_receipt(session)
    output = {path.parent.name: phase_summary(path.parent)
              for path in sorted(args.run.glob("H[123]/completion.json"))}
    output.update(H4=score_h4(args.run, args.roofline), session_completion_sha256=sha(session))
    if args.quality_evidence:
        from quality_h20_v5 import score_quality

        cache = args.output.with_name(args.output.stem + "_metric_cache")
        output["quality"] = score_quality(args.run.resolve(), args.assets.resolve(),
                                          args.quality_evidence.resolve(), cache)
        gates = [gate for stage in output["quality"]["stages"].values()
                 for gate in stage["online_gates"] if gate["split"] == "online_heldout"]
        output["online_quality_status"] = (
            "PASS" if gates and all(gate["status"] == "PASS" and len(gate["by_source"]) == 48 for gate in gates)
            else "FAIL" if gates else "UNAVAILABLE"
        )
    else:
        output["online_quality_status"] = "UNAVAILABLE"
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0 if output["H4"]["status"] == "PASS" and output["online_quality_status"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
