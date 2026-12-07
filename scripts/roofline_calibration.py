"""Measure hardware regimes and predict held-out requests from fixed runs."""

from collections import defaultdict
from math import isfinite, sqrt
from random import Random
from statistics import mean


HARDWARE = {
    "A40": {"peak_bf16_tflops": 149.7, "peak_bandwidth_gb_s": 696},
    "H20": {"peak_bf16_tflops": 148.0, "peak_bandwidth_gb_s": 4000},
}


def number(value, field, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{field} must be {'positive' if positive else 'nonnegative'}")
    return value


def effective_ratio(row):
    ratio = number(row["ratio"], "ratio", positive=True)
    if ratio > 1:
        raise ValueError("Effective generated ratio must be at most 1")
    return ratio


def hardware_regime(flops, hbm_bytes, *, hardware):
    specs = HARDWARE[hardware]
    flops = number(flops, "FLOPs", positive=True)
    hbm_bytes = number(hbm_bytes, "HBM bytes", positive=True)
    compute = specs["peak_bf16_tflops"] * 1e12
    bandwidth = specs["peak_bandwidth_gb_s"] * 1e9
    intensity, ridge = flops / hbm_bytes, compute / bandwidth
    compute_ms, hbm_ms = 1000 * flops / compute, 1000 * hbm_bytes / bandwidth
    return {
        "hardware": hardware, **specs, "ridge_flops_per_byte": ridge,
        "arithmetic_intensity_flops_per_byte": intensity,
        "regime": "compute-dominant" if intensity >= ridge else "bandwidth-coupled",
        "peak_compute_floor_ms": compute_ms, "peak_hbm_floor_ms": hbm_ms,
        "peak_roof_floor_ms": max(compute_ms, hbm_ms),
    }


def same_device(records, *, expected=None):
    uuids = {row["gpu_uuid"] for row in records}
    if len(uuids) != 1 or not all(uuids) or (expected is not None and uuids != {expected}):
        raise ValueError("A calibration/validation path requires one matching GPU UUID")
    return uuids.pop()


def optional_mean(records, key, *, positive=False):
    values = [number(row[key], key, positive=positive) for row in records if row.get(key) is not None]
    if not values:
        return None
    if len(values) != len(records):
        raise ValueError(f"Calibration partially supplies {key}")
    return mean(values)


def reuse_constant(records):
    explicit = [number(row["reuse_ms"], "reuse_ms") for row in records if row.get("reuse_ms") is not None]
    if explicit:
        return mean(explicit)
    measured = [(number(row["reuse_total_ms"], "reuse_total_ms"), row["reuse_steps"])
                for row in records if row.get("reuse_total_ms") is not None and row.get("reuse_steps", 0) > 0]
    if measured:
        return sum(ms for ms, _ in measured) / sum(steps for _, steps in measured)
    return None


def calibrate_runs(records, *, budgets=(10, 20, 35), reuse_records=()):
    records, reuse_records = list(records), list(reuse_records)
    gpu_uuid = same_device(records)
    if reuse_records:
        same_device(reuse_records, expected=gpu_uuid)
    groups = defaultdict(lambda: defaultdict(list))
    for row in records:
        groups[row["budget_pct"]][row["source_id"]].append(
            (effective_ratio(row), number(row["sparse_ms"], "sparse_ms", positive=True))
        )
    if len(budgets) < 2 or set(groups) != set(budgets):
        raise ValueError(f"Expected fixed calibration budgets {sorted(budgets)}, found {sorted(groups)}")
    source_ids = set(groups[budgets[0]])
    if not all(source_ids == set(sources) for sources in groups.values()) or not all(source_ids):
        raise ValueError("Calibration sources must be paired across fixed budgets")
    points = []
    for budget in sorted(budgets):
        sources = groups[budget]
        points.append({
            "budget_pct": budget, "source_count": len(sources),
            "ratio": mean(mean(x for x, _ in obs) for obs in sources.values()),
            "observed_ms": mean(mean(y for _, y in obs) for obs in sources.values()),
        })
    ratios, observed = [p["ratio"] for p in points], [p["observed_ms"] for p in points]
    if len(set(ratios)) != len(points):
        raise ValueError("Each fixed budget requires a distinct effective ratio")
    x_bar, y_bar = mean(ratios), mean(observed)
    beta = sum((x - x_bar) * (y - y_bar) for x, y in zip(ratios, observed)) / sum(
        (x - x_bar) ** 2 for x in ratios
    )
    alpha = y_bar - beta * x_bar
    predictions = [alpha + beta * ratio for ratio in ratios]
    residual = sum((y - prediction) ** 2 for y, prediction in zip(observed, predictions))
    total = sum((y - y_bar) ** 2 for y in observed)
    explicit_capture = optional_mean(records, "capture_dispatch_ms")
    capture = explicit_capture
    trial = []
    if capture is None:
        trial = [
            max(0, number(row["first_sparse_ms"], "first_sparse_ms", positive=True)
                - (1 + number(row["graph_trial_steps"], "graph_trial_steps")) * row["sparse_ms"])
            for row in records if row.get("first_sparse_ms") is not None and row.get("graph_trial_steps", 0) > 0
        ]
        capture = mean(trial) if trial else 0.0
    reuse = reuse_constant(records)
    reuse_source = "fixed_calibration" if reuse is not None else None
    constant_source_ids = set()
    if reuse is None and reuse_records:
        reuse = reuse_constant(reuse_records)
        if reuse is not None:
            reuse_source = "independent_reuse_calibration"
            constant_source_ids.update(row["source_id"] for row in reuse_records)
    return {
        "status": "fit", "gpu_uuid": gpu_uuid, "source_ids": sorted(source_ids),
        "point_count": len(records), "ratios": ratios, "observed_ms": observed,
        "points": points, "predicted_ms": predictions, "alpha_ms": alpha, "beta_ms": beta,
        "r_squared": 1 - residual / total if total else 1.0,
        "mape_pct": 100 * mean(abs(y - p) / y for y, p in zip(observed, predictions)),
        "constants": {
            "dense_ms": optional_mean(records, "dense_ms", positive=True),
            "outside_ms": optional_mean(records, "outside_ms"),
            "capture_dispatch_ms": capture, "reuse_ms": reuse,
        },
        "constant_protocol": {
            "dense_and_outside": "fixed_calibration",
            "capture_dispatch": ("fixed_explicit" if explicit_capture is not None else
                                 "fixed_first_sparse_residual" if trial else "zero_unmeasured"),
            "reuse": reuse_source, "reuse_source_ids": sorted(constant_source_ids),
        },
    }


def action_count(row, name):
    count = number(row[name], name)
    if not isinstance(count, int):
        raise ValueError(f"{name} must be an integer")
    return count


def validate_online_runs(calibration, records, *, expected_sources=48, mape_target_pct=5, draws=5000, seed=110):
    records = list(records)
    if not records:
        return {"status": "no_independent_online_receipts"}
    same_device(records, expected=calibration["gpu_uuid"])
    sources = {row["source_id"] for row in records}
    training = set(calibration["source_ids"]) | set(calibration["constant_protocol"]["reuse_source_ids"])
    if sources & training:
        raise ValueError(f"Calibration/validation source overlap: {sorted(sources & training)}")
    if not all(sources) or len(sources) != expected_sources:
        raise ValueError(f"Expected {expected_sources} distinct online sources, found {len(sources)}")
    constants = calibration["constants"]
    if constants["dense_ms"] is None or constants["outside_ms"] is None:
        raise ValueError("Prediction requires dense and outside-loop timing from fixed calibration")
    grouped = defaultdict(list)
    predictions = []
    for row in records:
        ratio = effective_ratio(row)
        sparse_ms = calibration["alpha_ms"] + calibration["beta_ms"] * ratio
        number(sparse_ms, "predicted sparse_ms", positive=True)
        dense = action_count(row, "dense_steps")
        sparse = action_count(row, "sparse_steps")
        reuse = action_count(row, "reuse_steps")
        trial = number(row.get("graph_trial_steps", 0), "graph_trial_steps")
        if row.get("num_steps") is not None and dense + sparse + reuse != row["num_steps"]:
            raise ValueError("Online action counts must sum to num_steps")
        if reuse and constants["reuse_ms"] is None:
            raise ValueError("Prediction has reuse actions and requires an independent reuse timing")
        observed_ms = number(row["wall_ms"], "wall_ms", positive=True)
        predicted_ms = (constants["outside_ms"] + dense * constants["dense_ms"]
                        + (sparse + trial) * sparse_ms + reuse * (constants["reuse_ms"] or 0)
                        + (constants["capture_dispatch_ms"] if trial else 0))
        error = observed_ms - predicted_ms
        grouped[row["source_id"]].append((100 * abs(error) / observed_ms, error ** 2))
        predictions.append({
            "source_id": row["source_id"], "repetition": row.get("repetition"),
            "observed_ms": observed_ms, "predicted_ms": predicted_ms, "ratio": ratio,
            "dense_steps": dense, "sparse_steps": sparse, "reuse_steps": reuse, "graph_trial_steps": trial,
            "outside_calibration_ratio_range": not min(calibration["ratios"]) <= ratio <= max(calibration["ratios"]),
        })
    scores = [(mean(value[0] for value in grouped[key]), mean(value[1] for value in grouped[key]))
              for key in sorted(grouped)]
    mape = mean(score[0] for score in scores)
    rmse = sqrt(mean(score[1] for score in scores))
    if draws < 1:
        raise ValueError("Bootstrap requires at least one draw")
    rng = Random(seed)
    mapes, rmses = [], []
    for _ in range(draws):
        sample = rng.choices(scores, k=len(scores))
        mapes.append(mean(score[0] for score in sample))
        rmses.append(sqrt(mean(score[1] for score in sample)))
    return {
        "status": "validated", "source_count": len(sources), "request_count": len(records),
        "mape_pct": mape, "rmse_ms": rmse, "mape_target_pct": mape_target_pct,
        "mape_target_met": mape < mape_target_pct, "predictions": predictions,
        "mape_ci95_pct": percentile_interval(mapes), "rmse_ci95_ms": percentile_interval(rmses),
        "bootstrap": {"unit": "source", "draws": draws, "seed": seed},
    }


def percentile_interval(values):
    ordered = sorted(values)
    return [ordered[int((len(values) - 1) * q)] for q in (0.025, 0.975)]
