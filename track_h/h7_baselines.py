"""Stage H7: H20 external baselines, K-only vs K+B routing, and online selector ablations."""

from __future__ import annotations

from collections import deque
import base64
import hashlib
import os
from statistics import mean
from typing import Any

from run_stage import (
    ASSETS,
    SEED,
    cell,
    check_no_foreign_cuda_process,
    cohort,
    frozen_cases,
    record,
    run_flux_case,
    second_order,
    write,
)
from run_track_h import ROOT

H7_SHARDS = (
    "teacache-toca-768",
    "ras-regione-768",
    "routing-768",
    "selector-768",
    "selector-1024",
)
TEACACHE_THRESHOLDS = (0.10, 0.20, 0.30)
TOCA_RATIOS = (0.05, 0.10, 0.20)
RAS_RATIOS = (0.125, 0.25, 0.50)
REGIONE_THRESHOLDS = (0.02, 0.04, 0.08)

ROUTING_N_768 = 2304
AGGRESSIVE_K_768 = 460
CONSERVATIVE_K_768 = 921

SELECTOR_POLICIES = (
    "forward",
    "reverse",
    "point",
    "neighborhood",
    "random_110",
    "random_111",
    "random_112",
)
SELECTOR_RATIOS = (0.1, 0.2, 0.35)
SPARSE_CONNECTIVITY_STEPS = (*range(8, 23), *range(24, 28))


def ratio_for_k(k: int, generated_tokens: int = ROUTING_N_768) -> float:
    """Return the exact float ratio corresponding to k active tokens out of generated_tokens."""
    if generated_tokens <= 0 or not 0 < k <= generated_tokens:
        raise ValueError(f"invalid k={k} for generated_tokens={generated_tokens}")
    return k / generated_tokens


def deterministic_assignment(
    cases: list[dict],
    *,
    aggressive_k: int = AGGRESSIVE_K_768,
    conservative_k: int = CONSERVATIVE_K_768,
    aggressive_count: int = 0,
    seed: int = SEED,
) -> dict[str, int]:
    """Assign each case_tag deterministically to aggressive_k or conservative_k by SHA-256 rank."""
    if not 0 <= aggressive_count <= len(cases):
        raise ValueError(f"aggressive_count={aggressive_count} outside [0, {len(cases)}]")
    ordered = sorted(
        cases,
        key=lambda case: (
            hashlib.sha256(f"routing-assignment-v1:{seed}:{case['case_tag']}".encode("utf-8")).hexdigest(),
            case["case_tag"],
        ),
    )
    return {
        case["case_tag"]: (aggressive_k if idx < aggressive_count else conservative_k)
        for idx, case in enumerate(ordered)
    }


def count_connected_components_2d(mask: Any) -> int:
    """Count 4-neighbor connected components in a 2D boolean mask."""
    import numpy as np

    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D mask, got shape={arr.shape}")
    if not np.any(arr):
        return 0

    height, width = arr.shape
    visited = np.zeros_like(arr, dtype=bool)
    components = 0
    for r0, c0 in zip(*np.nonzero(arr), strict=True):
        r0_i, c0_i = int(r0), int(c0)
        if visited[r0_i, c0_i]:
            continue
        components += 1
        visited[r0_i, c0_i] = True
        queue: deque[tuple[int, int]] = deque(((r0_i, c0_i),))
        while queue:
            r, c = queue.popleft()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < height and 0 <= nc < width and arr[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True
                    queue.append((nr, nc))
    return components


def decode_active_mask_2d(step: dict, grid_height: int, grid_width: int) -> Any:
    """Decode a step record's sparse active token mask into a (grid_height, grid_width) bool array."""
    import numpy as np

    count = grid_height * grid_width
    if step.get("active_mask_b64"):
        packed = base64.b64decode(step["active_mask_b64"], validate=True)
        expected_bytes = (count + 7) // 8
        if len(packed) != expected_bytes:
            raise ValueError(f"packed mask bytes={len(packed)} expected={expected_bytes}")
        bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="big")[:count]
        mask = bits.reshape(grid_height, grid_width).astype(bool)
    elif step.get("indices") is not None:
        mask = np.zeros(count, dtype=bool)
        for idx in step["indices"]:
            if not 0 <= int(idx) < count:
                raise ValueError(f"mask index {idx} out of bounds for count={count}")
            mask[int(idx)] = True
        mask = mask.reshape(grid_height, grid_width)
    else:
        raise ValueError("sparse step lacks both active_mask_b64 and indices")
    if "active_token_count" in step and int(mask.sum()) != int(step["active_token_count"]):
        raise ValueError(
            f"decoded mask sum={int(mask.sum())} != active_token_count={step['active_token_count']}"
        )
    return mask


def compute_connectivity_summary(observations: list[dict]) -> dict:
    """Compute per-(selector, budget_pct, step) quartiles/IQR and per-selector overall stats."""
    import numpy as np

    by_step: dict[tuple[str, int, int], list[int]] = {}
    by_policy: dict[tuple[str, int], list[int]] = {}
    for row in observations:
        key_step = (str(row["selector"]), int(row["budget_pct"]), int(row["step"]))
        key_pol = (str(row["selector"]), int(row["budget_pct"]))
        cc = int(row["components"])
        by_step.setdefault(key_step, []).append(cc)
        by_policy.setdefault(key_pol, []).append(cc)

    per_step = []
    for (selector, budget_pct, step), vals in sorted(by_step.items()):
        q1, med, q3 = (float(x) for x in np.percentile(vals, [25.0, 50.0, 75.0]))
        per_step.append(
            {
                "selector": selector,
                "budget_pct": budget_pct,
                "step": step,
                "n_requests": len(vals),
                "q1": q1,
                "median": med,
                "q3": q3,
                "iqr": q3 - q1,
                "mean": float(mean(vals)),
            }
        )

    overall = []
    for (selector, budget_pct), vals in sorted(by_policy.items()):
        q1, med, q3 = (float(x) for x in np.percentile(vals, [25.0, 50.0, 75.0]))
        overall.append(
            {
                "selector": selector,
                "budget_pct": budget_pct,
                "n_observations": len(vals),
                "q1": q1,
                "median": med,
                "q3": q3,
                "iqr": q3 - q1,
                "mean": float(mean(vals)),
            }
        )
    return {"per_step": per_step, "overall": overall}


def teacache_options(rel_l1_thresh: float) -> tuple[str, dict, dict]:
    """Return (method, worker_cache_config, extra_args) for TeaCache at rel_l1_thresh."""
    thr = float(rel_l1_thresh)
    return (
        "tea_cache",
        {"rel_l1_thresh": thr},
        {"rel_l1_thresh": thr, "sparseedit_return_metadata": True},
    )


def toca_options(fresh_ratio: float) -> tuple[str, dict]:
    """Return (method, extra_args) for ToCa at toca_fresh_ratio."""
    return (
        "toca",
        {
            "toca_fresh_ratio": float(fresh_ratio),
            "toca_fresh_threshold": 4,
            "toca_ratio_scheduler": "ToCa-ddim50",
            "toca_score_mode": "cache_frequency",
            "toca_soft_fresh_weight": 0.25,
            "toca_spatial_bonus_ratio": 0.6,
            "toca_spatial_grid_size": 2,
            "toca_token_scope": "generated",
            "sparseedit_return_metadata": True,
        },
    )


def ras_cfg_options(target_ratio: float) -> tuple[str, dict]:
    """Return (method, extra_args) for true-CFG RAS port at target_ratio."""
    return (
        "ras_cfg_compose",
        {
            "cfg_ports_version": "serial_v1",
            "sparseedit_return_metadata": True,
            "ras_ratio_schedule": "linear",
            "ras_step_ratios": None,
            "ras_k": 0.1,
            "ras_selective_start_step": 4,
            "ras_dense_steps": [12, 20],
            "ras_score_direction": "high_std",
            "ras_selection_rounding": "ceil",
            "ras_target_ratio": float(target_ratio),
        },
    )


def regione_cfg_options(cache_threshold: float) -> tuple[str, dict]:
    """Return (method, extra_args) for true-CFG RegionE port at cache_threshold."""
    return (
        "regione_cfg_isolated",
        {
            "cfg_ports_version": "serial_v1",
            "sparseedit_return_metadata": True,
            "regione_warmup_step": 6,
            "regione_post_step": 2,
            "regione_refresh_steps": [16],
            "regione_partition_threshold": 0.93,
            "regione_erosion_dilation": True,
            "regione_enable_avd": True,
            "regione_cache_threshold": float(cache_threshold),
        },
    )


def routing_options(k: int, *, generated_tokens: int = ROUTING_N_768) -> dict:
    """Return serial full-runtime SparseEdit options for exact active token count k."""
    from h2_runtime.controls import protocol

    options = protocol.options("full", "")
    options.update(
        sparseedit_ratio=ratio_for_k(k, generated_tokens),
        sparseedit_collect_trace=False,
        sparseedit_cfg_execution="serial",
        sparseedit_template_capacity=3,
        sparseedit_avd_enabled=False,
        sparseedit_online_reuse="off",
    )
    return options


def selector_options(policy: str, ratio: float, *, random_seed: int = SEED) -> dict:
    """Return online closed-loop SparseEdit options for selector policy ablation."""
    from h2_runtime.controls import protocol

    if policy not in SELECTOR_POLICIES:
        raise ValueError(f"unsupported selector policy: {policy}")
    if policy == "forward":
        mode, weight = "forward", 0.0
    elif policy == "reverse":
        mode, weight = "reverse", 0.0
    elif policy == "point":
        mode, weight = "constant", 0.0
    elif policy == "neighborhood":
        mode, weight = "constant", 1.0
    else:
        mode, weight = "random", 0.0

    options = protocol.options("full", "")
    options.update(
        sparseedit_ratio=float(ratio),
        sparseedit_collect_trace=True,
        sparseedit_replay_trace="",
        sparseedit_cfg_execution="serial",
        sparseedit_template_capacity=3,
        sparseedit_avd_enabled=False,
        sparseedit_online_reuse="off",
        sparseedit_paper_mode=mode,
        sparseedit_paper_constant_weight=weight,
        sparseedit_paper_random_seed=int(random_seed),
    )
    return options


def external_baseline_stats(method: str, result: dict) -> dict:
    """Extract uniform timing, memory, and step breakdown metrics from an external baseline result."""
    metadata = result.get("runtime_metadata") or {}
    measured_memory = metadata.get("complete_request_peak_memory") or result.get("memory") or {}
    diagnostics = metadata.get("diagnostics") or []
    summary = metadata.get("summary") or {}
    stats: dict = {
        "method": method,
        "peak_allocated_bytes": measured_memory.get("max_memory_allocated"),
        "peak_reserved_bytes": measured_memory.get("max_memory_reserved"),
    }
    if method == "dense":
        stats.update(
            full_steps=int(summary.get("dense_steps", 28)),
            sparse_steps=0,
            reuse_steps=0,
        )
    elif method == "tea_cache":
        stats.update(
            full_steps=int(summary.get("dense_steps", 28)),
            sparse_steps=int(summary.get("sparse_steps", 0)),
            reuse_steps=int(summary.get("avd_hit_steps", 0)),
        )
    elif method == "toca":
        pos = [row for row in diagnostics if row.get("cfg_branch", "positive") == "positive"]
        stats.update(diagnostic_steps=len(pos))
    elif method == "ras_cfg_compose":
        pos = [row.get("branches", {}).get("positive", {}) for row in diagnostics]
        full_steps = sum(1 for row in pos if row.get("kv_action") == "store_full")
        sparse_steps = sum(1 for row in pos if row.get("kv_action") == "update_active")
        stats.update(full_steps=full_steps, sparse_steps=sparse_steps, reuse_steps=0)
    elif method == "regione_cfg_isolated":
        full_steps = sum(1 for row in diagnostics if row.get("execution") == "full")
        sparse_steps = sum(1 for row in diagnostics if row.get("execution") == "local_compute")
        reuse_steps = sum(1 for row in diagnostics if row.get("execution") == "avd_reuse")
        stats.update(full_steps=full_steps, sparse_steps=sparse_steps, reuse_steps=reuse_steps)
    pipeline_timing = metadata.get("pipeline_timing")
    if pipeline_timing:
        stats["pipeline_timing"] = pipeline_timing
    if metadata.get("cfg_port_identity"):
        stats["cfg_port_identity"] = metadata["cfg_port_identity"]
    return stats


def _common_worker_kwargs() -> dict:
    return dict(
        gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
        profile=True,
        stage_memory=True,
        source_root=ROOT / "source",
        encoder_residency="resident",
    )


def _load_flux_cohort(out, model) -> tuple[list[dict], list[dict], list[dict]]:
    from h2_runtime.flux_native import load_bundle, verify_model

    root = ASSETS / "flux"
    bundle = load_bundle(root)
    cal = frozen_cases(root, "calibration")
    independent = frozen_cases(ASSETS / "flux_independent6", "calibration")
    test = frozen_cases(root, "test")
    cohort(cal, independent, test)
    write(out / "model.json", verify_model(model, bundle))
    return cal, independent, test


def _eval_splits(
    cal: list[dict], independent: list[dict], test: list[dict], formal: bool
) -> list[tuple[str, list[dict]]]:
    if not formal:
        return [("cal3", cal)]
    return [("cal3", cal), ("independent", independent), ("heldout", test)]


def _run_external_arm(
    worker,
    out,
    side: int,
    split: str,
    cases: list[dict],
    arm: str,
    method: str,
    extras: dict,
    *,
    ratio: float,
    reps: tuple[int, ...],
) -> list[dict]:
    from h2_runtime.flux_native import run_native

    rows = []
    for rep in reps:
        for case in second_order(cases, rep):
            target = cell(out, side, split, ratio, rep, case["case_tag"], arm)
            result = run_native(
                worker,
                case["input_path"],
                case["instruction"],
                side,
                method,
                extras,
                output=target / "output.png",
            )
            metadata = result.get("runtime_metadata") or {}
            write(target / "execution.json", metadata)
            wall_ms = float(result["request_wall_seconds"]) * 1000.0
            timing = external_baseline_stats(method, result)
            rows.append(
                record(
                    target,
                    case=case,
                    side=side,
                    split=split,
                    ratio=ratio,
                    rep=rep,
                    arm=arm,
                    wall=wall_ms,
                    timing=timing,
                    out=out,
                )
            )
    return rows


def run_teacache_toca(out, model, formal: bool) -> tuple[list[dict], dict]:
    """Run dense reference, TeaCache (0.10/0.20/0.30), and ToCa (0.05/0.10/0.20) at 768px."""
    from h2_runtime.flux_native import native_worker, run_native

    cal, independent, test = _load_flux_cohort(out, model)
    common = _common_worker_kwargs()
    side = 768
    splits = _eval_splits(cal, independent, test, formal)
    reps = (0, 1) if formal else (0,)
    rows: list[dict] = []

    with native_worker(model, **common) as worker:
        cal0 = cal[0]
        warm_dir = out / "warmup" / "dense_toca"
        warm_dir.mkdir(parents=True, exist_ok=True)
        run_native(
            worker, cal0["input_path"], cal0["instruction"], side, "dense",
            {"sparseedit_return_metadata": True}, output=warm_dir / "dense.png",
        )
        _, toca_warm_extras = toca_options(TOCA_RATIOS[0])
        run_native(
            worker, cal0["input_path"], cal0["instruction"], side, "toca",
            toca_warm_extras, output=warm_dir / "toca.png",
        )

        for split, cases in splits:
            rows.extend(
                _run_external_arm(
                    worker, out, side, split, cases, "dense", "dense",
                    {"sparseedit_return_metadata": True}, ratio=1.0, reps=reps,
                )
            )
            for fresh in TOCA_RATIOS:
                arm = f"toca_{int(round(fresh * 100)):03d}"
                method, extras = toca_options(fresh)
                rows.extend(
                    _run_external_arm(
                        worker, out, side, split, cases, arm, method, extras,
                        ratio=fresh, reps=reps,
                    )
                )

    for thr in TEACACHE_THRESHOLDS:
        arm = f"tea_{int(round(thr * 100)):03d}"
        method, cache_cfg, extras = teacache_options(thr)
        with native_worker(
            model, cache_backend="tea_cache", cache_config=cache_cfg, **common
        ) as tea_worker:
            warm_dir = out / "warmup" / arm
            warm_dir.mkdir(parents=True, exist_ok=True)
            run_native(
                tea_worker, cal[0]["input_path"], cal[0]["instruction"], side,
                method, extras, output=warm_dir / "tea.png",
            )
            for split, cases in splits:
                rows.extend(
                    _run_external_arm(
                        tea_worker, out, side, split, cases, arm, method, extras,
                        ratio=thr, reps=reps,
                    )
                )

    summary = {
        "shard": "teacache-toca-768",
        "requests": len(rows),
        "arms": sorted({r["arm"] for r in rows}),
    }
    return rows, summary


def run_ras_regione(out, model, formal: bool) -> tuple[list[dict], dict]:
    """Run matched true-CFG RAS (0.125/0.25/0.50) and RegionE (0.02/0.04/0.08) ports at 768px."""
    from h2_runtime.flux_native import native_worker, run_native

    cal, independent, test = _load_flux_cohort(out, model)
    common = _common_worker_kwargs()
    side = 768
    splits = _eval_splits(cal, independent, test, formal)
    reps = (0, 1) if formal else (0,)
    rows: list[dict] = []

    with native_worker(model, **common) as worker:
        warm_dir = out / "warmup" / "ras_regione"
        warm_dir.mkdir(parents=True, exist_ok=True)
        run_native(
            worker, cal[0]["input_path"], cal[0]["instruction"], side,
            *ras_cfg_options(RAS_RATIOS[0]), output=warm_dir / "ras.png",
        )
        run_native(
            worker, cal[0]["input_path"], cal[0]["instruction"], side,
            *regione_cfg_options(REGIONE_THRESHOLDS[0]), output=warm_dir / "regione.png",
        )

        for split, cases in splits:
            for ras_ratio in RAS_RATIOS:
                arm = f"ras_r{str(ras_ratio).replace('.', '')}"
                method, extras = ras_cfg_options(ras_ratio)
                rows.extend(
                    _run_external_arm(
                        worker, out, side, split, cases, arm, method, extras,
                        ratio=ras_ratio, reps=reps,
                    )
                )
            for thr in REGIONE_THRESHOLDS:
                arm = f"regione_c{int(round(thr * 100)):03d}"
                method, extras = regione_cfg_options(thr)
                rows.extend(
                    _run_external_arm(
                        worker, out, side, split, cases, arm, method, extras,
                        ratio=thr, reps=reps,
                    )
                )

    summary = {
        "shard": "ras-regione-768",
        "requests": len(rows),
        "arms": sorted({r["arm"] for r in rows}),
    }
    return rows, summary


def run_routing_768(out, model, formal: bool) -> tuple[list[dict], dict]:
    """Run K-only vs Joint K+B routing vs fixed-budget/deterministic controls at 768px."""
    from h2_runtime.flux_native import native_worker

    cal, independent, test = _load_flux_cohort(out, model)
    common = _common_worker_kwargs()
    side = 768
    splits = _eval_splits(cal, independent, test, formal)
    reps = (0, 1) if formal else (0,)
    rows: list[dict] = []
    routed_choices: dict[str, int] = {}

    # 1. konly_route (demand session + route=True) - run cal3 first to calibrate k_mid & aggressive share
    with native_worker(model, route=True, session="demand", **common) as worker:
        warm_dir = out / "warmup" / "konly_route"
        warm_dir.mkdir(parents=True, exist_ok=True)
        run_flux_case(
            worker, warm_dir, cal[0], side, 0.2, "konly_route", None,
            options_override=routing_options(AGGRESSIVE_K_768), check_batched_graph=False,
        )
        for split, cases in splits:
            for rep in reps:
                for case in second_order(cases, rep):
                    target = cell(out, side, split, 0.2, rep, case["case_tag"], "konly_route")
                    wall, timing, md = run_flux_case(
                        worker, target, case, side, 0.2, "konly_route", None,
                        options_override=routing_options(AGGRESSIVE_K_768), check_batched_graph=False,
                    )
                    route_md = md.get("track_a_warmup_route") or {}
                    routed_k = int(route_md.get("K") or md["run_config"]["active_token_count"])
                    timing["routed_k"] = routed_k
                    timing["route_profile"] = route_md.get("profile")
                    if split == "cal3" and rep == 0:
                        routed_choices[case["case_tag"]] = routed_k
                    rows.append(
                        record(
                            target, case=case, side=side, split=split, ratio=0.2, rep=rep,
                            arm="konly_route", wall=wall, timing=timing, out=out,
                        )
                    )

    cal_ks = [routed_choices[case["case_tag"]] for case in cal]
    k_mid = max(1, sum(cal_ks) // len(cal_ks))
    cal_aggressive_frac = sum(1 for k in cal_ks if k == AGGRESSIVE_K_768) / len(cal_ks)

    # 2. joint_kb (paper_budget=True, paper_joint=False, demand session)
    with native_worker(model, paper_budget=True, paper_joint=False, session="demand", **common) as worker:
        warm_dir = out / "warmup" / "joint_kb"
        warm_dir.mkdir(parents=True, exist_ok=True)
        run_flux_case(
            worker, warm_dir, cal[0], side, 0.2, "joint_kb", None,
            options_override=routing_options(AGGRESSIVE_K_768), check_batched_graph=False,
        )
        for split, cases in splits:
            for rep in reps:
                for case in second_order(cases, rep):
                    target = cell(out, side, split, 0.2, rep, case["case_tag"], "joint_kb")
                    wall, timing, _ = run_flux_case(
                        worker, target, case, side, 0.2, "joint_kb", None,
                        options_override=routing_options(AGGRESSIVE_K_768), check_batched_graph=False,
                    )
                    rows.append(
                        record(
                            target, case=case, side=side, split=split, ratio=0.2, rep=rep,
                            arm="joint_kb", wall=wall, timing=timing, out=out,
                        )
                    )

    # 3. Fixed controls + deterministic assignment + dense in one non-routing native worker
    fixed_arms = (
        ("fixed_aggressive", AGGRESSIVE_K_768),
        ("fixed_conservative", CONSERVATIVE_K_768),
        ("fixed_middle", k_mid),
    )
    with native_worker(model, **common) as worker:
        warm_dir = out / "warmup" / "routing_fixed"
        (warm_dir / "dense").mkdir(parents=True, exist_ok=True)
        run_flux_case(worker, warm_dir / "dense", cal[0], side, 1.0, "dense", None)
        for arm_name, k_val in fixed_arms:
            (warm_dir / arm_name).mkdir(parents=True, exist_ok=True)
            run_flux_case(
                worker, warm_dir / arm_name, cal[0], side, ratio_for_k(k_val), arm_name, None,
                options_override=routing_options(k_val), check_batched_graph=False,
            )

        for split, cases in splits:
            agg_cnt = int(round(cal_aggressive_frac * len(cases)))
            assign_map = deterministic_assignment(cases, aggressive_count=agg_cnt, seed=SEED)
            for rep in reps:
                for case in second_order(cases, rep):
                    tag = case["case_tag"]
                    t_dense = cell(out, side, split, 1.0, rep, tag, "dense")
                    w_d, st_d, _ = run_flux_case(worker, t_dense, case, side, 1.0, "dense", None)
                    rows.append(
                        record(t_dense, case=case, side=side, split=split, ratio=1.0, rep=rep, arm="dense",
                               wall=w_d, timing=st_d, out=out)
                    )
                    for arm_name, k_val in (*fixed_arms, ("assignment", assign_map[tag])):
                        r_val = ratio_for_k(k_val)
                        target = cell(out, side, split, r_val, rep, tag, arm_name)
                        wall, timing, _ = run_flux_case(
                            worker, target, case, side, r_val, arm_name, None,
                            options_override=routing_options(k_val), check_batched_graph=False,
                        )
                        timing["assigned_k"] = k_val
                        rows.append(
                            record(target, case=case, side=side, split=split, ratio=r_val, rep=rep, arm=arm_name,
                                   wall=wall, timing=timing, out=out)
                        )

    routing_summary = {
        "shard": "routing-768",
        "cal3_routed_ks": routed_choices,
        "k_mid": k_mid,
        "cal_aggressive_fraction": cal_aggressive_frac,
        "requests": len(rows),
    }
    write(out / "routing_summary.json", routing_summary)
    return rows, routing_summary


def run_selector(out, model, side: int, formal: bool) -> tuple[list[dict], dict]:
    """Run closed-loop online selector ablations and compute 4-connected component curves."""
    from h2_runtime.flux_native import native_worker

    cal, independent, test = _load_flux_cohort(out, model)
    common = _common_worker_kwargs()
    splits = _eval_splits(cal, independent, test, formal)
    all_cohort = cal + independent + test
    cohort_index = {case["case_tag"]: idx for idx, case in enumerate(all_cohort)}

    rows: list[dict] = []
    cc_observations: list[dict] = []

    with native_worker(model, **common) as worker:
        for ratio in SELECTOR_RATIOS:
            warm_dir = out / "warmup" / f"r{round(ratio * 100):02d}"
            warm_dir.mkdir(parents=True, exist_ok=True)
            run_flux_case(
                worker, warm_dir, cal[0], side, ratio, "forward", None,
                options_override=selector_options("forward", ratio),
                check_batched_graph=False,
            )

        for split, cases in splits:
            for ratio in SELECTOR_RATIOS:
                pct = round(ratio * 100)
                for case in cases:
                    tag = case["case_tag"]
                    idx = cohort_index[tag]
                    for policy in SELECTOR_POLICIES:
                        base_seed = int(policy.split("_")[1]) if policy.startswith("random_") else SEED
                        rand_seed = base_seed + 1000003 * idx
                        opts = selector_options(policy, ratio, random_seed=rand_seed)
                        target = cell(out, side, split, ratio, 0, tag, policy)
                        wall, timing, md = run_flux_case(
                            worker, target, case, side, ratio, policy, None,
                            options_override=opts, check_batched_graph=False,
                        )
                        trace = md.get("fixed_mask_trace")
                        if not trace:
                            raise ValueError(f"missing fixed_mask_trace for {policy}@{side}/{tag}")
                        write(target / "trace.json", trace)
                        grid_h = int(trace["config"]["grid_height"])
                        grid_w = int(trace["config"]["grid_width"])
                        for step_row in trace["steps"]:
                            step_idx = int(step_row["step"])
                            if step_idx in SPARSE_CONNECTIVITY_STEPS and step_row.get("phase") == "sparse":
                                mask_2d = decode_active_mask_2d(step_row, grid_h, grid_w)
                                cc_observations.append(
                                    {
                                        "selector": policy,
                                        "budget_pct": pct,
                                        "step": step_idx,
                                        "case_tag": tag,
                                        "split": split,
                                        "components": count_connected_components_2d(mask_2d),
                                    }
                                )
                        rows.append(
                            record(
                                target, case=case, side=side, split=split, ratio=ratio, rep=0,
                                arm=policy, wall=wall, timing=timing, out=out,
                            )
                        )

    conn_summary = compute_connectivity_summary(cc_observations)
    write(out / "connectivity_per_step.json", cc_observations)
    write(out / "connectivity.json", conn_summary)
    summary = {
        "shard": f"selector-{side}",
        "resolution": side,
        "requests": len(rows),
        "observations": len(cc_observations),
        "connectivity": conn_summary,
    }
    return rows, summary


def execute_h7(shard: str, out, model, formal: bool) -> str:
    """Execute one named H7 shard and persist requests.json + summary.json."""
    if shard not in H7_SHARDS:
        raise ValueError(f"unsupported H7 shard: {shard}")
    out.mkdir(parents=True, exist_ok=True)
    check_no_foreign_cuda_process()
    if shard == "teacache-toca-768":
        rows, summary = run_teacache_toca(out, model, formal)
    elif shard == "ras-regione-768":
        rows, summary = run_ras_regione(out, model, formal)
    elif shard == "routing-768":
        rows, summary = run_routing_768(out, model, formal)
    elif shard == "selector-768":
        rows, summary = run_selector(out, model, 768, formal)
    else:
        rows, summary = run_selector(out, model, 1024, formal)
    check_no_foreign_cuda_process()
    write(out / "requests.json", rows)
    write(out / "summary.json", summary)
    return "PASS"
