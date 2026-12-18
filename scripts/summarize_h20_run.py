#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize a Track H v5 H20 run directory into one compact copy-pasteable report."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
import sys
from typing import Any


GIB = 1024.0 ** 3
MIB = 1024.0 ** 2


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _fmt_num(val: float | int | None, digits: int = 1, default: str = "-") -> str:
    if val is None:
        return default
    if isinstance(val, bool):
        return "Y" if val else "N"
    fval = float(val)
    if not math.isfinite(fval):
        return "inf" if fval > 0 else default
    return f"{fval:.{digits}f}"


def _fmt_gib(num_bytes: float | int | None) -> str:
    if num_bytes is None:
        return "-"
    return f"{float(num_bytes) / GIB:.2f}"


def _fmt_ci(bounds: list[float] | None, digits: int = 2) -> str:
    if not bounds or len(bounds) != 2:
        return "-"
    return f"[{bounds[0]:.{digits}f}, {bounds[1]:.{digits}f}]"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_(no data)_\n"
    widths = [max(len(h), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    fmt = lambda cells: "| " + " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells)) + " |"
    return "\n".join([fmt(headers), sep, *(fmt(r) for r in rows)]) + "\n"


def _load_stage_rows(run_dir: Path, stage: str) -> list[dict]:
    """Load requests.json for a stage, falling back to shard manifests for partial runs."""
    stage_dir = run_dir / stage
    if not stage_dir.is_dir():
        return []
    combined = stage_dir / "requests.json"
    if combined.is_file():
        rows = _read_json(combined)
        for row in rows:
            png_rel = row.get("png")
            row["_png_abs"] = str((stage_dir / png_rel).resolve()) if png_rel else None
        return rows

    rows = []
    for req_path in sorted(stage_dir.glob("shards/*/requests.json")):
        shard_dir = req_path.parent
        rel_prefix = shard_dir.relative_to(stage_dir)
        for row in _read_json(req_path):
            png_rel = row.get("png")
            copied = dict(row)
            if png_rel:
                copied["png"] = (rel_prefix / png_rel).as_posix()
                copied["_png_abs"] = str((shard_dir / png_rel).resolve())
            else:
                copied["_png_abs"] = None
            rows.append(copied)
    return rows


def _load_stage_sessions(run_dir: Path, stage: str) -> list[dict]:
    stage_dir = run_dir / stage
    if not stage_dir.is_dir():
        return []
    combined = stage_dir / "sessions.json"
    if combined.is_file():
        return _read_json(combined)
    sessions = []
    for path in sorted(stage_dir.glob("shards/*/sessions.json")):
        sessions.extend(_read_json(path))
    return sessions


def _find_json_files(run_dir: Path, stage: str, filename: str) -> list[tuple[str, dict]]:
    stage_dir = run_dir / stage
    if not stage_dir.is_dir():
        return []
    found: list[tuple[str, dict]] = []
    for shard_file in sorted(stage_dir.glob(f"shards/*/{filename}")):
        found.append((shard_file.parent.name, _read_json(shard_file)))
    top = stage_dir / filename
    if top.is_file() and not found:
        found.append((stage, _read_json(top)))
    return found


def _gaussian_1d(np_mod: Any, size: int = 11, sigma: float = 1.5) -> Any:
    coords = np_mod.arange(size, dtype=np_mod.float64) - (size - 1) / 2.0
    g = np_mod.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    return g / g.sum()


def _convolve_sep_valid(np_mod: Any, img: Any, kernel: Any) -> Any:
    k = len(kernel)
    if img.shape[0] < k or img.shape[1] < k:
        return np_mod.mean(img, axis=(0, 1), keepdims=True)
    h_lim = img.shape[1] - k + 1
    horiz = np_mod.zeros((img.shape[0], h_lim, img.shape[2]), dtype=np_mod.float64)
    for i, w in enumerate(kernel):
        horiz += float(w) * img[:, i : i + h_lim, :]
    v_lim = img.shape[0] - k + 1
    vert = np_mod.zeros((v_lim, h_lim, img.shape[2]), dtype=np_mod.float64)
    for i, w in enumerate(kernel):
        vert += float(w) * horiz[i : i + v_lim, :, :]
    return vert


def _compute_ssim_rgb(np_mod: Any, a: Any, b: Any) -> float:
    kernel = _gaussian_1d(np_mod, 11, 1.5)
    stack = np_mod.concatenate([a, b, a * a, b * b, a * b], axis=2)
    blurred = _convolve_sep_valid(np_mod, stack, kernel)
    c = a.shape[2]
    ux = blurred[..., :c]
    uy = blurred[..., c : 2 * c]
    exx = blurred[..., 2 * c : 3 * c]
    eyy = blurred[..., 3 * c : 4 * c]
    exy = blurred[..., 4 * c : 5 * c]
    sxx = np_mod.maximum(0.0, exx - ux * ux)
    syy = np_mod.maximum(0.0, eyy - uy * uy)
    sxy = exy - ux * uy
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    num = (2.0 * ux * uy + c1) * (2.0 * sxy + c2)
    den = (ux * ux + uy * uy + c1) * (sxx + syy + c2)
    return float(np_mod.mean(num / den))


def _image_pair_metrics(pairs: list[tuple[dict, dict]], *, enable_psnr: bool) -> dict:
    """Compute SHA equality and optional PIL+numpy pixel/PSNR/SSIM metrics for paired (ref, cand) rows."""
    exact_sha = sum(
        1 for ref, row in pairs if ref.get("png_sha256") and ref.get("png_sha256") == row.get("png_sha256")
    )
    info: dict[str, Any] = {
        "paired": len(pairs),
        "exact_sha": exact_sha,
        "checked_images": 0,
        "max_abs_diff": None,
        "mean_abs_diff": None,
        "median_psnr_db": None,
        "min_psnr_db": None,
        "median_ssim": None,
        "min_ssim": None,
    }
    if not enable_psnr or not pairs:
        return info

    existing = [
        (Path(ref["_png_abs"]), Path(row["_png_abs"]))
        for ref, row in pairs
        if ref.get("_png_abs") and row.get("_png_abs")
        and Path(ref["_png_abs"]).is_file() and Path(row["_png_abs"]).is_file()
    ]
    if not existing:
        return info

    import numpy as np
    from PIL import Image

    max_diffs: list[int] = []
    mean_diffs: list[float] = []
    psnrs: list[float] = []
    ssims: list[float] = []
    for ref_path, cand_path in existing:
        if ref_path.read_bytes() == cand_path.read_bytes():
            max_diffs.append(0)
            mean_diffs.append(0.0)
            psnrs.append(float("inf"))
            ssims.append(1.0)
            continue
        with Image.open(ref_path) as ref_img, Image.open(cand_path) as cand_img:
            a = np.asarray(ref_img.convert("RGB"), dtype=np.float64)
            b = np.asarray(cand_img.convert("RGB"), dtype=np.float64)
        diff = np.abs(a - b)
        max_diffs.append(int(diff.max()))
        mean_diffs.append(float(diff.mean()))
        mse = float(np.mean((a - b) ** 2))
        psnrs.append(float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse))
        ssims.append(_compute_ssim_rgb(np, a, b))

    finite_psnrs = [p for p in psnrs if math.isfinite(p)]
    info.update(
        checked_images=len(existing),
        max_abs_diff=max(max_diffs),
        mean_abs_diff=mean(mean_diffs),
        median_psnr_db=median(finite_psnrs) if finite_psnrs else float("inf"),
        min_psnr_db=min(finite_psnrs) if finite_psnrs else float("inf"),
        median_ssim=median(ssims) if ssims else None,
        min_ssim=min(ssims) if ssims else None,
    )
    return info


def _format_quality_cell(q: dict) -> str:
    if not q["paired"]:
        return "-"
    if q["exact_sha"] == q["paired"] and (q["max_abs_diff"] in (None, 0)):
        return f"{q['exact_sha']}/{q['paired']} exact"
    parts = [f"{q['exact_sha']}/{q['paired']}"]
    if q["max_abs_diff"] is not None:
        parts.append(f"d<={q['max_abs_diff']}")
    if q["median_psnr_db"] is not None:
        psnr_str = "inf" if not math.isfinite(q["median_psnr_db"]) else f"{q['median_psnr_db']:.1f}dB"
        parts.append(psnr_str)
    if q.get("median_ssim") is not None:
        parts.append(f"ssim={q['median_ssim']:.3f}")
    return " ".join(parts)


def _summarize_request_groups(
    rows: list[dict],
    *,
    ref_lookup_exact: dict[tuple, dict],
    ref_lookup_fallback: dict[tuple, dict] | None = None,
    enable_psnr: bool = True,
) -> list[dict]:
    grouped: dict[tuple[int, str, int, str], list[dict]] = defaultdict(list)
    for row in rows:
        k_pct = round(100 * float(row["ratio"]))
        grouped[(int(row["resolution"]), str(row["split"]), k_pct, str(row["arm"]))].append(row)

    summary = []
    for (side, split, k_pct, arm), grp in sorted(grouped.items()):
        walls = [float(r["request_wall_ms"]) for r in grp if r.get("request_wall_ms") is not None]
        dense_steps_ms = [float(r["dense_step_ms"]) for r in grp if r.get("dense_step_ms") is not None]
        sparse_steps_ms = [float(r["sparse_step_ms"]) for r in grp if r.get("sparse_step_ms") is not None]
        reuse_steps_ms = [float(r["reuse_step_ms"]) for r in grp if r.get("reuse_step_ms") is not None and r.get("reuse_steps")]
        cap_ms = [float(r["capture_wall_ms"]) for r in grp if r.get("capture_wall_ms") is not None]
        alloc_b = [int(r["peak_allocated_bytes"]) for r in grp if r.get("peak_allocated_bytes") is not None]
        resv_b = [int(r["peak_reserved_bytes"]) for r in grp if r.get("peak_reserved_bytes") is not None]

        pairs: list[tuple[dict, dict]] = []
        used_fallback = False
        for r in grp:
            key = (int(r["resolution"]), str(r["split"]), round(float(r["ratio"]), 6), str(r["source_id"]), int(r.get("repetition", 0)))
            ref = ref_lookup_exact.get(key)
            if ref is None and ref_lookup_fallback is not None:
                fb_key = (int(r["resolution"]), str(r["split"]), str(r["source_id"]), int(r.get("repetition", 0)))
                ref = ref_lookup_fallback.get(fb_key)
                if ref is None:
                    # Also allow matching by (res, source_id) when split names differ (e.g. H7 independent vs fixed_indep6).
                    fb_split = {"independent": "fixed_indep6", "warm1536_session": "warm1536_ref"}.get(
                        r.get("split"), r.get("split")
                    )
                    ref = ref_lookup_fallback.get((int(r["resolution"]), str(fb_split), str(r["source_id"]), 0))
                if ref is not None:
                    used_fallback = True
            if ref is not None and ref is not r:
                pairs.append((ref, r))

        speedups = [
            float(ref["request_wall_ms"]) / float(r["request_wall_ms"])
            for ref, r in pairs
            if ref.get("request_wall_ms") and r.get("request_wall_ms")
        ]
        qual = _image_pair_metrics(pairs, enable_psnr=enable_psnr)
        f_cnt = [r.get("full_steps") for r in grp if r.get("full_steps") is not None]
        s_cnt = [r.get("sparse_steps") for r in grp if r.get("sparse_steps") is not None]
        r_cnt = [r.get("reuse_steps") for r in grp if r.get("reuse_steps") is not None]

        summary.append(
            {
                "resolution": side,
                "split": split,
                "budget_pct": k_pct,
                "arm": arm,
                "n": len(grp),
                "mean_ms": mean(walls) if walls else None,
                "median_ms": median(walls) if walls else None,
                "p95_ms": _percentile(walls, 95.0),
                "dense_step_ms": median(dense_steps_ms) if dense_steps_ms else None,
                "sparse_step_ms": median(sparse_steps_ms) if sparse_steps_ms else None,
                "reuse_step_ms": median(reuse_steps_ms) if reuse_steps_ms else None,
                "full_steps_med": median(f_cnt) if f_cnt else None,
                "sparse_steps_med": median(s_cnt) if s_cnt else None,
                "reuse_steps_med": median(r_cnt) if r_cnt else None,
                "speedup_median": median(speedups) if speedups else None,
                "speedup_fallback": used_fallback,
                "peak_allocated_bytes": max(alloc_b) if alloc_b else None,
                "peak_reserved_bytes": max(resv_b) if resv_b else None,
                "capture_ms_max": max(cap_ms) if cap_ms else None,
                "quality": qual,
            }
        )
    return summary


def _build_dense_lookups(rows: list[dict], *, ref_arms: tuple[str, ...] = ("dense",)) -> tuple[dict, dict]:
    exact: dict[tuple, dict] = {}
    fallback: dict[tuple, dict] = {}
    for arm in ref_arms:
        for r in rows:
            if r.get("arm") != arm:
                continue
            k_ex = (int(r["resolution"]), str(r["split"]), round(float(r["ratio"]), 6), str(r["source_id"]), int(r.get("repetition", 0)))
            k_fb = (int(r["resolution"]), str(r["split"]), str(r["source_id"]), int(r.get("repetition", 0)))
            exact.setdefault(k_ex, r)
            fallback.setdefault(k_fb, r)
    return exact, fallback


def _render_request_table(rows: list[dict], summary_rows: list[dict], ref_label: str = "dense") -> str:
    del rows
    headers = [
        "res", "split", "k%", "arm", "n", "mean_ms", "med_ms", "p95_ms",
        "dense_s", "sparse_s", "reuse_s", "F/S/R", f"spd/{ref_label}",
        "allocG", "resvG", "cap_ms", "quality_vs_ref",
    ]
    table_rows = []
    for r in summary_rows:
        f_str = _fmt_num(r["full_steps_med"], 0, "-")
        s_str = _fmt_num(r["sparse_steps_med"], 0, "-")
        u_str = _fmt_num(r["reuse_steps_med"], 0, "-")
        spd = _fmt_num(r["speedup_median"], 2)
        if spd != "-" and r["speedup_fallback"]:
            spd = f"{spd}*"
        table_rows.append([
            str(r["resolution"]),
            r["split"],
            str(r["budget_pct"]),
            r["arm"],
            str(r["n"]),
            _fmt_num(r["mean_ms"], 1),
            _fmt_num(r["median_ms"], 1),
            _fmt_num(r["p95_ms"], 1),
            _fmt_num(r["dense_step_ms"], 2),
            _fmt_num(r["sparse_step_ms"], 2),
            _fmt_num(r["reuse_step_ms"], 2),
            f"{f_str}/{s_str}/{u_str}",
            spd,
            _fmt_gib(r["peak_allocated_bytes"]),
            _fmt_gib(r["peak_reserved_bytes"]),
            _fmt_num(r["capture_ms_max"], 1),
            _format_quality_cell(r["quality"]),
        ])
    return _md_table(headers, table_rows)


def _summarize_overview(run_dir: Path) -> tuple[dict, str]:
    report_path = run_dir / "report.json"
    comp_path = run_dir / "completion.json"
    data = _read_json(report_path) if report_path.is_file() else (_read_json(comp_path) if comp_path.is_file() else {})
    lines = ["## 1. Run Overview", ""]
    plan = data.get("plan", {})
    meta_rows = [
        ["run_dir", str(run_dir)],
        ["kind", str(data.get("kind", "unknown"))],
        ["status", str(data.get("status", "UNKNOWN"))],
        ["run_mode", str(plan.get("run_mode", "unknown"))],
        ["started_utc", str(data.get("started_utc", "-"))],
        ["finished_utc", str(data.get("finished_utc", "-"))],
        ["wall_seconds", _fmt_num(data.get("wall_seconds"), 1)],
        ["manifest_sha256", str(plan.get("package_manifest_sha256", "-"))[:16]],
    ]
    lines.append(_md_table(["field", "value"], meta_rows))

    devices = data.get("devices") or {}
    if devices:
        dev_rows = [
            [
                str(d.get("index", idx)),
                str(d.get("name", "-")),
                str(d.get("total_mib", "-")),
                str(d.get("driver", "-")),
                str(d.get("uuid", "-")),
            ]
            for idx, d in sorted(devices.items(), key=lambda kv: int(kv[0]))
        ]
        lines.append("### GPUs\n" + _md_table(["idx", "name", "total_MiB", "driver", "uuid"], dev_rows))

    workloads = data.get("workloads") or {}
    if workloads:
        wl_rows = [
            [
                name,
                str(info.get("status", "-")),
                str(info.get("physical_gpu_index", "-")),
                _fmt_num(info.get("wall_seconds"), 1),
                str(info.get("error_summary", "") or "-")[:60],
            ]
            for name, info in workloads.items()
        ]
        lines.append("### Workloads\n" + _md_table(["workload", "status", "gpu", "wall_s", "error_summary"], wl_rows))
    else:
        completions = sorted(run_dir.glob("H*/completion.json")) + sorted(run_dir.glob("H*/shards/*/completion.json"))
        if completions:
            wl_rows = []
            for p in completions:
                c = _read_json(p)
                wl_rows.append([
                    str(p.relative_to(run_dir).parent),
                    str(c.get("status", "-")),
                    str(c.get("gpu_uuid", "-"))[:18],
                    _fmt_num(c.get("synchronized_wall_seconds"), 1),
                    "-",
                ])
            lines.append("### Observed Completions\n" + _md_table(["path", "status", "gpu_uuid", "wall_s", "error"], wl_rows))
    return data, "\n".join(lines) + "\n"


def _summarize_sessions_and_prewarm(run_dir: Path) -> tuple[dict, str]:
    h1_sess = _load_stage_sessions(run_dir, "H1")
    h2_sess = _load_stage_sessions(run_dir, "H2")
    idle_files: list[Path] = sorted(
        list((run_dir / "H2").glob("shards/*/idle_prewarm/*/summary.json"))
        + list((run_dir / "H2").glob("idle_prewarm/*/summary.json"))
    )
    idle_summaries = [_read_json(p) for p in idle_files]
    out_data = {"H1": h1_sess, "H2": h2_sess, "idle_prewarm": idle_summaries}
    lines = ["## 3. Sessions & Idle Prewarm (H1, H2)", ""]
    if h1_sess:
        h1_rows = []
        for s in h1_sess:
            reqs = s.get("requests") or {}
            eager = (reqs.get("forced_eager") or {}).get("request_wall_ms")
            corr = s.get("correctness") or {}
            h1_rows.append([
                str(s.get("resolution", "-")),
                str(s.get("case_tag", "-")),
                _fmt_num(eager, 1),
                _fmt_num(s.get("cold_request_wall_ms"), 1),
                _fmt_num(s.get("steady_request_wall_ms"), 1),
                _fmt_num(s.get("capture_ms"), 1),
                _fmt_num(s.get("r_star"), 0),
                _fmt_num(s.get("measured_r_star"), 0),
                _fmt_num(corr.get("hot_bit_exact")),
                _fmt_num(corr.get("cold_hot_max_abs_diff"), 0),
            ])
        lines.append("### H1 Qwen Sessions\n" + _md_table(
            ["res", "case", "eager_ms", "cold_ms", "hot_ms", "cap_ms", "r*", "meas_r*", "hot_exact", "cold_max_d"],
            h1_rows,
        ))
    if h2_sess:
        h2_rows = []
        for s in h2_sess:
            shas = {r.get("png_sha256") for r in (s.get("requests") or []) if r.get("png_sha256")}
            h2_rows.append([
                str(s.get("resolution", "-")),
                str(s.get("arm", "-")),
                str(s.get("case_tag", "-")),
                _fmt_num(s.get("cold_request_wall_ms"), 1),
                _fmt_num(s.get("steady_request_wall_ms"), 1),
                _fmt_num(s.get("capture_ms"), 1),
                "Y" if len(shas) == 1 else "N",
            ])
        lines.append("### H2 FLUX Sessions\n" + _md_table(
            ["res", "arm", "case", "cold_ms", "hot_ms", "cap_ms", "bit_exact"],
            h2_rows,
        ))
    if idle_summaries:
        id_rows = []
        for item in idle_summaries:
            rows = item.get("rows") or []
            blocks = [float(r["next_prewarm_block_s"]) for r in rows if "next_prewarm_block_s" in r]
            host_s = [float(r["prewarm"]["host_seconds"]) for r in rows if isinstance(r.get("prewarm"), dict) and "host_seconds" in r["prewarm"]]
            dev_s = [float(r["prewarm"]["device_seconds"]) for r in rows if isinstance(r.get("prewarm"), dict) and "device_seconds" in r["prewarm"]]
            walls = [float(r["request_wall_ms"]) for r in rows if "request_wall_ms" in r]
            counts = sorted({c for r in rows if isinstance(r.get("prewarm"), dict) for c in (r["prewarm"].get("prepared_counts") or [])})
            id_rows.append([
                str(item.get("resolution", "-")),
                str(item.get("status", "-")),
                str(item.get("idle_window_s", "-")),
                _fmt_num(max(blocks) if blocks else None, 4),
                _fmt_num(mean(host_s) if host_s else None, 3),
                _fmt_num(mean(dev_s) if dev_s else None, 3),
                _fmt_num(mean(walls) if walls else None, 1),
                ",".join(str(c) for c in counts) or "-",
            ])
        lines.append("### H2 Idle Prewarm\n" + _md_table(
            ["res", "status", "idle_s", "max_block_s", "mean_host_s", "mean_dev_s", "mean_wall_ms", "prepared_k"],
            id_rows,
        ))
    if not (h1_sess or h2_sess or idle_summaries):
        lines.append("_(no session or idle prewarm artifacts found)_\n")
    return out_data, "\n".join(lines) + "\n"


def _summarize_h4(run_dir: Path) -> tuple[dict, str]:
    pred_path = run_dir / "H4" / "prediction.json"
    if not pred_path.is_file():
        return {}, "## 4. H4 Transfer & Roofline\n\n_(H4/prediction.json not found)_\n"
    pred = _read_json(pred_path)
    lines = [
        "## 4. H4 Transfer & Roofline",
        "",
        f"- status: `{pred.get('status')}` | threshold_mape_pct: `{pred.get('threshold_mape_pct', '-')}` | gpu_uuids: `{pred.get('gpu_uuids', [])}`",
    ]
    if pred.get("reason"):
        lines.append(f"- reason: `{pred['reason']}`")

    groups = pred.get("groups") or {}
    if groups:
        g_rows = []
        r_rows = []
        for gid, g in sorted(groups.items()):
            cal = g.get("calibration") or {}
            consts = cal.get("constants") or {}
            val = g.get("validation") or {}
            g_rows.append([
                gid,
                str(g.get("status", "-")),
                _fmt_num(cal.get("alpha_ms"), 2),
                _fmt_num(cal.get("beta_ms"), 2),
                _fmt_num(cal.get("r_squared"), 4),
                _fmt_num(consts.get("dense_ms"), 2),
                _fmt_num(consts.get("outside_ms"), 1),
                _fmt_num(consts.get("reuse_ms"), 2),
                str(val.get("source_count", "-")),
                _fmt_num(val.get("mape_pct"), 2),
                _fmt_ci(val.get("mape_ci95_pct"), 2),
                _fmt_num(val.get("rmse_ms"), 1),
                _fmt_ci(val.get("rmse_ci95_ms"), 1),
            ])
            for reg in (g.get("regimes") or []):
                a40 = reg.get("A40") or {}
                h20 = reg.get("H20") or {}
                r_rows.append([
                    gid,
                    str(reg.get("budget_pct", "-")),
                    _fmt_num(reg.get("h20_sparse_step_ms"), 2),
                    _fmt_num(a40.get("arithmetic_intensity_flops_per_byte"), 1),
                    str(a40.get("regime", "-")),
                    _fmt_num(h20.get("arithmetic_intensity_flops_per_byte"), 1),
                    str(h20.get("regime", "-")),
                    _fmt_num(reg.get("crosses_ridge")),
                ])
        lines.append("### H4 Transfer Accuracy\n" + _md_table(
            ["group", "status", "alpha_ms", "beta_ms", "R2", "dense_ms", "outside_ms", "reuse_ms", "n_src", "MAPE%", "MAPE_95%CI", "RMSE_ms", "RMSE_95%CI"],
            g_rows,
        ))
        lines.append("### H4 Roofline Regimes\n" + _md_table(
            ["group", "k%", "h20_sparse_ms", "A40_AI", "A40_regime", "H20_AI", "H20_regime", "crosses"],
            r_rows,
        ))
    return pred, "\n".join(lines) + "\n"


def _summarize_h6(run_dir: Path, *, enable_psnr: bool) -> tuple[dict, str]:
    rows = _load_stage_rows(run_dir, "H6")
    traj = _find_json_files(run_dir, "H6", "trajectory_summary.json")
    mb = _find_json_files(run_dir, "H6", "multi_budget_12req.json")
    micro = _find_json_files(run_dir, "H6", "selector_microbench.json")
    if not (rows or traj or mb or micro):
        return {}, "## 5. H6 Systems & Mechanism Ablations\n\n_(no H6 data found)_\n"

    lines = ["## 5. H6 Systems & Mechanism Ablations", ""]
    exact_dense, fb_dense = _build_dense_lookups(rows, ref_arms=("dense",))
    _, direct_ref = _build_dense_lookups(rows, ref_arms=("direct",))
    _, raw_ref = _build_dense_lookups(rows, ref_arms=("raw_perlayer",))

    by_split: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_split[str(r.get("split", "unknown"))].append(r)

    split_summaries: dict[str, list[dict]] = {}
    if "h6_trajectory" in by_split:
        _, b1_ref = _build_dense_lookups(by_split["h6_trajectory"], ref_arms=("b1_eager",))
        s = _summarize_request_groups(by_split["h6_trajectory"], ref_lookup_exact={}, ref_lookup_fallback=b1_ref, enable_psnr=enable_psnr)
        split_summaries["h6_trajectory"] = s
        lines.append("### H6 Qwen Trajectory Requests\n" + _render_request_table(by_split["h6_trajectory"], s, ref_label="b1_eager"))

    if traj:
        t_rows = []
        for _, item in traj:
            for case_entry in (item.get("cases") or []):
                tag = case_entry.get("case_tag", "-")
                for arm, info in (case_entry.get("comparisons") or {}).items():
                    t_rows.append([
                        str(tag),
                        str(arm),
                        _fmt_num(info.get("trace_equal")),
                        str(info.get("first_divergence_step") if info.get("first_divergence_step") is not None else "-"),
                        _fmt_num(info.get("exact_png_sha")),
                        _fmt_num(info.get("request_wall_ms"), 1),
                    ])
        lines.append("### H6 Qwen Trajectory Divergence Summary\n" + _md_table(
            ["case", "arm", "trace_eq", "first_div_step", "exact_sha", "wall_ms"],
            t_rows,
        ))

    if "h6_cumulative" in by_split:
        s = _summarize_request_groups(by_split["h6_cumulative"], ref_lookup_exact={}, ref_lookup_fallback=direct_ref, enable_psnr=enable_psnr)
        split_summaries["h6_cumulative"] = s
        lines.append("### H6 FLUX 7-Step Cumulative Breakdown\n" + _render_request_table(by_split["h6_cumulative"], s, ref_label="direct"))

    if "h6_layout_2x2" in by_split:
        s = _summarize_request_groups(by_split["h6_layout_2x2"], ref_lookup_exact={}, ref_lookup_fallback=raw_ref, enable_psnr=enable_psnr)
        split_summaries["h6_layout_2x2"] = s
        lines.append("### H6 FLUX Layout 2x2 (raw/ready x per-layer/shared)\n" + _render_request_table(by_split["h6_layout_2x2"], s, ref_label="raw"))

    if "h6_role_refresh" in by_split:
        s = _summarize_request_groups(by_split["h6_role_refresh"], ref_lookup_exact=exact_dense, ref_lookup_fallback=fb_dense, enable_psnr=enable_psnr)
        split_summaries["h6_role_refresh"] = s
        lines.append("### H6 FLUX Role Boundary & Refresh\n" + _render_request_table(by_split["h6_role_refresh"], s, ref_label="dense"))

    if mb:
        mb_rows = []
        for shard_name, item in mb:
            res = item.get("resolution", shard_name)
            for pol, info in (item.get("policies") or {}).items():
                pool = info.get("final_pool") or {}
                mb_rows.append([
                    str(res),
                    str(pol),
                    _fmt_num(info.get("total_wall_ms"), 1),
                    str(info.get("total_captures", "-")),
                    str(pool.get("hits", "-")),
                    str(pool.get("misses", "-")),
                    str(pool.get("evictions", "-")),
                    _fmt_gib(pool.get("unique_kv_bytes")),
                ])
        lines.append("### H6 12-Request 3-Budget Session Policies\n" + _md_table(
            ["res", "policy", "total_wall_ms", "captures", "hits", "misses", "evictions", "unique_kv_G"],
            mb_rows,
        ))

    if micro:
        m_rows = []
        for shard_name, item in micro:
            for rec in (item.get("records") or []):
                m_rows.append([
                    str(rec.get("resolution", shard_name)),
                    str(rec.get("budget_pct", "-")),
                    str(rec.get("endpoint", "-")),
                    str(rec.get("stage_backend", "-")),
                    _fmt_num(rec.get("median_host_ms"), 3),
                    _fmt_num(rec.get("median_stream_ms"), 3),
                    _fmt_num((rec.get("incremental_peak_allocated_bytes") or 0) / MIB, 2),
                ])
        lines.append("### H6 Isolated Selector + Plan Microbench\n" + _md_table(
            ["res", "k%", "endpoint", "stage_backend", "med_host_ms", "med_stream_ms", "inc_alloc_MiB"],
            m_rows,
        ))

    return {"splits": split_summaries, "trajectory": traj, "multi_budget": mb, "microbench": micro}, "\n".join(lines) + "\n"


def _summarize_h7(run_dir: Path, h2_rows: list[dict], *, enable_psnr: bool) -> tuple[dict, str]:
    rows = _load_stage_rows(run_dir, "H7")
    routing_meta = _find_json_files(run_dir, "H7", "routing_summary.json")
    if not rows and not routing_meta:
        return {}, "## 6. H7 External Baselines & Routing\n\n_(no H7 data found)_\n"

    lines = ["## 6. H7 External Baselines & Routing", ""]
    if routing_meta:
        for shard_name, info in routing_meta:
            lines.append(
                f"- `{shard_name}`: `k_mid={info.get('k_mid')}`, "
                f"`cal_aggressive_fraction={_fmt_num(info.get('cal_aggressive_fraction'), 3)}`, "
                f"`cal3_routed_ks={info.get('cal3_routed_ks')}`"
            )
        lines.append("")

    # Prefer routing-768's own dense rows if present, otherwise pair against H2 768px dense.
    h7_dense_exact, h7_dense_fb = _build_dense_lookups(rows, ref_arms=("dense",))
    h2_dense_exact, h2_dense_fb = _build_dense_lookups(h2_rows, ref_arms=("dense",))
    combined_fb = {**h2_dense_fb, **h7_dense_fb}
    combined_exact = {**h2_dense_exact, **h7_dense_exact}

    grp = _summarize_request_groups(rows, ref_lookup_exact=combined_exact, ref_lookup_fallback=combined_fb, enable_psnr=enable_psnr)
    lines.append(_render_request_table(rows, grp, ref_label="dense"))
    return {"groups": grp, "routing_summary": routing_meta}, "\n".join(lines) + "\n"


def _summarize_h5(run_dir: Path) -> tuple[dict, str]:
    comp_path = run_dir / "H5" / "completion.json"
    if not comp_path.is_file():
        return {}, "## 7. H5 Nsight Compute (Optional)\n\n_(not run)_\n"
    comp = _read_json(comp_path)
    lines = [
        "## 7. H5 Nsight Compute (Optional)",
        "",
        f"- status: `{comp.get('status')}` | fallback: `{comp.get('fallback_mode') or 'none'}` | arms: `{comp.get('arms')}`",
    ]
    parsed: dict[str, dict[str, float]] = {}
    kernel_counts: dict[str, int] = {}
    for arm in sorted((comp.get("arms") or {}).keys()):
        csv_path = run_dir / "H5" / arm / "metrics.csv"
        if not csv_path.is_file():
            continue
        raw_lines = [ln for ln in csv_path.read_text(encoding="utf-8", errors="replace").splitlines() if not ln.startswith("==PROF==") and ln.strip()]
        metric_totals: dict[str, list[float]] = defaultdict(list)
        if raw_lines:
            reader = csv.DictReader(raw_lines)
            for row in reader:
                m_name = row.get("Metric Name")
                m_val = row.get("Metric Value")
                if not m_name or not m_val:
                    continue
                try:
                    num_val = float(str(m_val).replace(",", ""))
                except ValueError:
                    continue
                unit = str(row.get("Metric Unit") or "").strip().lower()
                if m_name.endswith(".sum") and "byte" in unit:
                    if unit.startswith("k"):
                        num_val *= 1024.0
                    elif unit.startswith("m"):
                        num_val *= 1024.0 ** 2
                    elif unit.startswith("g"):
                        num_val *= 1024.0 ** 3
                metric_totals[m_name].append(num_val)
        if metric_totals:
            parsed[arm] = {k: sum(v) if k.endswith(".sum") else mean(v) for k, v in metric_totals.items()}
            kernel_counts[arm] = max(len(v) for v in metric_totals.values())
    if parsed:
        summary_rows = []
        for arm in sorted(parsed.keys()):
            m = parsed[arm]
            rd_b = m.get("dram__bytes_read.sum")
            wr_b = m.get("dram__bytes_write.sum")
            tot_b = (rd_b + wr_b) if (rd_b is not None and wr_b is not None) else None
            tc_pct = m.get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed")
            sm_pct = m.get("sm__cycles_active.avg.pct_of_peak_sustained_elapsed")
            summary_rows.append([
                arm,
                str(kernel_counts.get(arm, "-")),
                _fmt_num(rd_b / GIB if rd_b is not None else None, 3),
                _fmt_num(wr_b / GIB if wr_b is not None else None, 3),
                _fmt_num(tot_b / GIB if tot_b is not None else None, 3),
                _fmt_num(tc_pct, 2),
                _fmt_num(sm_pct, 2),
            ])
        lines.append("\n### 7.1 Hardware Counter Rollup (Step 10)\n" + _md_table(
            ["arm", "kernels", "dram_rd_GiB", "dram_wr_GiB", "dram_tot_GiB", "tc_active%", "sm_active%"],
            summary_rows,
        ))
        m_rows = [[arm, metric, _fmt_num(val, 2)] for arm, metrics in parsed.items() for metric, val in sorted(metrics.items())]
        lines.append("\n### 7.2 Raw Aggregated Counters\n" + _md_table(["arm", "metric", "value"], m_rows))
    fallback_path = run_dir / "H5" / "torch_profiler_fallback.json"
    fallback_data: dict[str, Any] = {}
    if fallback_path.is_file():
        fallback_data = _read_json(fallback_path)
        profiles = fallback_data.get("profiles") or {}
        fb_rows: list[list[str]] = []
        for target_name in sorted(profiles):
            prof = profiles[target_name] or {}
            cuda_ms = prof.get("cuda_time_total_ms")
            if cuda_ms is None and prof.get("cuda_time_total_us") is not None:
                cuda_ms = float(prof["cuda_time_total_us"]) / 1000.0
            cpu_ms = prof.get("cpu_time_total_ms")
            if cpu_ms is None and prof.get("cpu_time_total_us") is not None:
                cpu_ms = float(prof["cpu_time_total_us"]) / 1000.0
            ops = prof.get("top_ops") or prof.get("top_cuda_ops") or prof.get("operators") or []
            top_names = ", ".join(str(op.get("name") or op.get("key") or "") for op in ops[:3] if op) or "-"
            fb_rows.append([
                target_name,
                _fmt_num(cuda_ms, 2),
                _fmt_num(cpu_ms, 2),
                str(len(ops) if isinstance(ops, list) else "-"),
                top_names,
            ])
        if fb_rows:
            lines.append("\n### 7.3 Step-10 torch.profiler Fallback Rollup\n" + _md_table(
                ["target", "cuda_ms", "cpu_ms", "ops", "top_operators"],
                fb_rows,
            ))
    return {
        "completion": comp,
        "parsed_metrics": parsed,
        "kernel_counts": kernel_counts,
        "torch_profiler_fallback": fallback_data,
    }, "\n".join(lines) + "\n"


KNOWN_TASK_TYPES = (
    "background_change",
    "color_alter",
    "material_alter",
    "motion_change",
    "ps_human",
    "style_change",
    "subject-add",
    "subject_add",
    "subject-remove",
    "subject_remove",
    "subject-replace",
    "subject_replace",
    "text_change",
    "tone_transfer",
)


GLOBAL_TASK_TYPES = frozenset({
    "background_change",
    "style_change",
    "tone_transfer",
})


def _extract_task_type(case_tag: str) -> str:
    tag = str(case_tag or "")
    for task in KNOWN_TASK_TYPES:
        if tag == task or tag.startswith(f"{task}_"):
            return task
    parts = tag.rsplit("_", 1)
    return parts[0] if len(parts) == 2 and parts[0] else (tag or "unknown")


def _summarize_task_stratification(
    entries: list[tuple[str, list[dict], dict[tuple, dict], dict[tuple, dict]]],
    *,
    enable_psnr: bool,
) -> tuple[dict, str]:
    """Summarize held-out arms by Local vs Global regime and across the 11 GEdit-Bench edit task types."""
    out_data: dict[str, Any] = {}
    lines: list[str] = []
    rollup_headers = ["label", "res", "arm", "regime", "n", "med_ms", "ref_ms", "spd/dense", "quality_vs_ref"]
    rollup_rows: list[list[str]] = []
    headers = ["label", "res", "arm", "task_type", "n", "med_ms", "ref_ms", "spd/dense", "quality_vs_ref"]
    table_rows: list[list[str]] = []

    def _build_entry(label_s: str, side: int, arm: str, bucket_name: str, grp: list[dict], exact_ref: dict, fb_ref: dict) -> dict:
        walls = [float(r["request_wall_ms"]) for r in grp if r.get("request_wall_ms") is not None]
        pairs: list[tuple[dict, dict]] = []
        for r in grp:
            key = (int(r["resolution"]), str(r["split"]), round(float(r["ratio"]), 6), str(r["source_id"]), int(r.get("repetition", 0)))
            ref = exact_ref.get(key) or fb_ref.get((int(r["resolution"]), str(r["split"]), str(r["source_id"]), int(r.get("repetition", 0))))
            if ref is not None and ref is not r:
                pairs.append((ref, r))
        ref_walls = [float(ref["request_wall_ms"]) for ref, _ in pairs if ref.get("request_wall_ms")]
        speedups = [
            float(ref["request_wall_ms"]) / float(r["request_wall_ms"])
            for ref, r in pairs if ref.get("request_wall_ms") and r.get("request_wall_ms")
        ]
        qual = _image_pair_metrics(pairs, enable_psnr=enable_psnr)
        return {
            "label": label_s,
            "resolution": side,
            "arm": arm,
            "task_type": bucket_name,
            "n": len(grp),
            "median_ms": median(walls) if walls else None,
            "ref_median_ms": median(ref_walls) if ref_walls else None,
            "speedup_median": median(speedups) if speedups else None,
            "quality": qual,
        }

    for label, rows, exact_ref, fb_ref in entries:
        heldout = [r for r in rows if str(r.get("split")) == "online_heldout" and r.get("arm") != "dense"]
        if not heldout:
            continue
        reg_grouped: dict[tuple[int, str, str], list[dict]] = defaultdict(list)
        grouped: dict[tuple[int, str, str], list[dict]] = defaultdict(list)
        for r in heldout:
            tt = _extract_task_type(r.get("case_tag", ""))
            regime = "Global (3 cats)" if tt in GLOBAL_TASK_TYPES else "Local (8 cats)"
            reg_grouped[(int(r["resolution"]), str(r["arm"]), regime)].append(r)
            grouped[(int(r["resolution"]), str(r["arm"]), tt)].append(r)

        for (side, arm, regime), grp in sorted(reg_grouped.items()):
            entry = _build_entry(label, side, arm, regime, grp, exact_ref, fb_ref)
            rollup_rows.append([
                label, str(side), arm, regime, str(len(grp)),
                _fmt_num(entry["median_ms"], 1), _fmt_num(entry["ref_median_ms"], 1),
                _fmt_num(entry["speedup_median"], 2), _format_quality_cell(entry["quality"]),
            ])

        arm_entries: list[dict] = []
        for (side, arm, task_type), grp in sorted(grouped.items()):
            entry = _build_entry(label, side, arm, task_type, grp, exact_ref, fb_ref)
            arm_entries.append(entry)
            table_rows.append([
                label, str(side), arm, task_type, str(len(grp)),
                _fmt_num(entry["median_ms"], 1), _fmt_num(entry["ref_median_ms"], 1),
                _fmt_num(entry["speedup_median"], 2), _format_quality_cell(entry["quality"]),
            ])
        out_data[label] = arm_entries

    if rollup_rows:
        lines.append("#### Local (8 cats) vs Global (3 cats) Rollup\n" + _md_table(rollup_headers, rollup_rows))
    if table_rows:
        lines.append("#### By Task Category\n" + _md_table(headers, table_rows))
    else:
        lines.append("_(no online_heldout task-type data found)_\n")
    return out_data, "\n".join(lines) + "\n"


def _compute_selector_jaccard(rows: list[dict], *, preferred_split: str = "online_heldout") -> tuple[list[dict], str]:
    """Compute step-bucket active index Jaccard overlap vs random_110 and forward from trace.json files."""
    by_split = defaultdict(list)
    for r in rows:
        by_split[str(r.get("split"))].append(r)
    target_split = preferred_split if by_split.get(preferred_split) else ("cal3" if by_split.get("cal3") else None)
    if not target_split:
        return [], "_(no selector traces available)_\n"

    subset = [r for r in by_split[target_split] if r.get("_png_abs")]
    traces_by_arm_src: dict[tuple[str, str], dict[int, set[int]]] = {}
    for r in subset:
        trace_path = Path(r["_png_abs"]).with_name("trace.json")
        if not trace_path.is_file():
            continue
        tr = _read_json(trace_path)
        steps = {
            int(s["step"]): set(s["indices"])
            for s in (tr.get("steps") or [])
            if s.get("phase") == "sparse" and s.get("indices") is not None
        }
        if steps:
            traces_by_arm_src[(str(r["arm"]), str(r["source_id"]))] = steps

    if not traces_by_arm_src:
        return [], "_(no selector trace.json files found)_\n"

    arms = sorted({arm for arm, _ in traces_by_arm_src})
    sources = sorted({src for _, src in traces_by_arm_src})
    buckets = (
        ("early_8_13", set(range(8, 14))),
        ("mid_14_22", set(range(14, 23))),
        ("late_24_27", set(range(24, 28))),
        ("all_sparse", set(range(8, 23)) | set(range(24, 28))),
    )
    records_out: list[dict] = []
    table_rows: list[list[str]] = []
    for ref_arm in ("forward", "random_110"):
        if not any(a == ref_arm for a in arms):
            continue
        for arm in arms:
            if arm == ref_arm:
                continue
            bucket_scores: dict[str, float | None] = {}
            for bname, bsteps in buckets:
                vals: list[float] = []
                for src in sources:
                    a_map = traces_by_arm_src.get((arm, src))
                    r_map = traces_by_arm_src.get((ref_arm, src))
                    if not a_map or not r_map:
                        continue
                    for st in sorted(bsteps & a_map.keys() & r_map.keys()):
                        sa, sr = a_map[st], r_map[st]
                        union = len(sa | sr)
                        if union > 0:
                            vals.append(len(sa & sr) / union)
                bucket_scores[bname] = mean(vals) if vals else None
            records_out.append({"split": target_split, "arm": arm, "ref_arm": ref_arm, **bucket_scores})
            table_rows.append([
                target_split,
                arm,
                ref_arm,
                _fmt_num(bucket_scores["early_8_13"], 3),
                _fmt_num(bucket_scores["mid_14_22"], 3),
                _fmt_num(bucket_scores["late_24_27"], 3),
                _fmt_num(bucket_scores["all_sparse"], 3),
            ])
    if not table_rows:
        return [], "_(insufficient paired selector traces for Jaccard overlap)_\n"
    md = _md_table(["split", "arm", "vs_ref", "early_8_13", "mid_14_22", "late_24_27", "all_sparse"], table_rows)
    return records_out, md


def _summarize_h8(
    run_dir: Path,
    ref_h1_rows: list[dict],
    ref_h2_rows: list[dict],
    ref_h3_rows: list[dict],
    *,
    enable_psnr: bool,
) -> tuple[dict, str]:
    h8_dir = run_dir / "H8"
    if not h8_dir.is_dir():
        return {}, ""

    rows = _load_stage_rows(run_dir, "H8")
    sessions = _load_stage_sessions(run_dir, "H8")
    shard_summaries = _find_json_files(run_dir, "H8", "summary.json")
    kernel_files = _find_json_files(run_dir, "H8", "kernel_profiles.json")
    micro_files = _find_json_files(run_dir, "H8", "hopper_microbench.json")
    probe_files = _find_json_files(run_dir, "H8", "attention_backend_probe.json")
    conn_files = _find_json_files(run_dir, "H8", "connectivity_per_step.json")
    routing_files = _find_json_files(run_dir, "H8", "routing_summary.json")

    lines = ["## 8. H8 Hopper Diagnostics & Follow-ups", ""]
    out_data: dict[str, Any] = {}

    qwen_dense_keys = {
        (int(r["resolution"]), str(r.get("split", "")))
        for r in rows
        if r.get("arm") == "masked_joint_cfg_b2"
    }
    h1_h8_dense = [
        r for r in rows
        if r.get("arm") == "dense"
        and (
            str(r.get("split", "")) == "diag_qwen"
            or "qwen-masked-" in str(r.get("png", ""))
            or (
                not str(r.get("png", "")).startswith("shards/")
                and (int(r["resolution"]), str(r.get("split", ""))) in qwen_dense_keys
            )
        )
    ]
    h2_h8_dense = [
        r for r in rows
        if r.get("arm") == "dense"
        and (
            str(r.get("split", "")) == "diag_flux"
            or str(r.get("split", "")).startswith("warm1536")
            or any(
                tag in str(r.get("png", ""))
                for tag in ("diag-flux-", "flux-warm-", "selector-", "ext-heldout-", "routing-heldout-")
            )
        )
    ]
    h3_h8_dense = [
        r for r in rows
        if r.get("arm") == "dense"
        and (str(r.get("split", "")) == "diag_longcat" or "diag-longcat-" in str(r.get("png", "")))
    ]
    h1_dense_ex, h1_dense_fb = _build_dense_lookups(ref_h1_rows + h1_h8_dense, ref_arms=("dense",))
    h2_dense_ex, h2_dense_fb = _build_dense_lookups(ref_h2_rows + h2_h8_dense, ref_arms=("dense",))
    h3_dense_ex, h3_dense_fb = _build_dense_lookups(ref_h3_rows + h3_h8_dense, ref_arms=("dense",))

    # 8.1 E1 Kernel profiles, backend probe, and SM90 microbenchmarks
    e1_rows = [r for r in rows if str(r.get("split", "")).startswith("diag_")]
    if e1_rows or kernel_files or micro_files or probe_files:
        lines.append("### 8.1 E1 Step-10 Kernel Breakdown & Hopper Microbenchmarks\n")
        if e1_rows:
            by_diag: dict[str, list[dict]] = defaultdict(list)
            for r in e1_rows:
                by_diag[str(r.get("split"))].append(r)
            for split_name, grp_rows in sorted(by_diag.items()):
                ref_map = {"diag_qwen": h1_dense_fb, "diag_flux": h2_dense_fb, "diag_longcat": h3_dense_fb}.get(split_name, {})
                ex_map = {"diag_qwen": h1_dense_ex, "diag_flux": h2_dense_ex, "diag_longcat": h3_dense_ex}.get(split_name, {})
                diag_sum = _summarize_request_groups(grp_rows, ref_lookup_exact=ex_map, ref_lookup_fallback=ref_map, enable_psnr=enable_psnr)
                lines.append(f"#### {split_name}\n" + _render_request_table(grp_rows, diag_sum, ref_label="dense"))

        if kernel_files:
            bucket_rows: list[list[str]] = []
            top_rows: list[list[str]] = []
            for shard_name, item in kernel_files:
                profiles = item.get("profiles") or {}
                for arm, prof in profiles.items():
                    cats = prof.get("categories_ms") or {}
                    pcts = prof.get("categories_pct") or {}
                    bucket_rows.append([
                        shard_name,
                        arm,
                        _fmt_num(prof.get("total_cuda_ms"), 2),
                        f"{_fmt_num(cats.get('attention'), 2)} ({_fmt_num(pcts.get('attention'), 1)}%)",
                        f"{_fmt_num(cats.get('gemm_cublas'), 2)} ({_fmt_num(pcts.get('gemm_cublas'), 1)}%)",
                        f"{_fmt_num(cats.get('norm_rope_elemwise'), 2)} ({_fmt_num(pcts.get('norm_rope_elemwise'), 1)}%)",
                        f"{_fmt_num(cats.get('copy_scatter_gather'), 2)} ({_fmt_num(pcts.get('copy_scatter_gather'), 1)}%)",
                        f"{_fmt_num(cats.get('other'), 2)} ({_fmt_num(pcts.get('other'), 1)}%)",
                    ])
                    for rank, k in enumerate((prof.get("top_kernels") or [])[:8], start=1):
                        top_rows.append([
                            shard_name,
                            arm,
                            str(rank),
                            str(k.get("category", "-")),
                            _fmt_num(k.get("self_cuda_ms"), 3),
                            _fmt_num(k.get("pct_cuda"), 1),
                            str(k.get("count", "-")),
                            str(k.get("name", ""))[:56],
                        ])
            lines.append("#### Step-10 CUDA Kernel Category Breakdown\n" + _md_table(
                ["shard", "arm", "cuda_ms", "attention", "gemm_cublas", "norm_rope_elem", "copy_scat_gath", "other"],
                bucket_rows,
            ))
            lines.append("#### Top-8 CUDA Kernels per Profiled Arm\n" + _md_table(
                ["shard", "arm", "#", "cat", "cuda_ms", "pct%", "cnt", "kernel_name"],
                top_rows,
            ))
            out_data["kernel_profiles"] = kernel_files

        if probe_files:
            p_rows = []
            for _, item in probe_files:
                for rec in (item.get("probe") or []):
                    p_rows.append([
                        str(rec.get("backend", "-")),
                        str(rec.get("arm", "-")),
                        str(rec.get("status", "-")),
                        _fmt_num(rec.get("wall_ms"), 1),
                        _fmt_num(rec.get("dense_step_ms"), 2),
                        _fmt_num(rec.get("sparse_step_ms"), 2),
                        str(rec.get("png_sha256", "-") or "-")[:12],
                        str(rec.get("error", "-") or "-")[:60],
                    ])
            lines.append("#### FLUX 1024px Attention Backend Probe\n" + _md_table(
                ["backend", "arm", "status", "wall_ms", "dense_s", "sparse_s", "sha12", "error"],
                p_rows,
            ))
            out_data["attention_backend_probe"] = probe_files

        if micro_files:
            for shard_name, item in micro_files:
                env_info = item.get("environment") or {}
                lines.append(
                    f"- `{shard_name}` Hopper env: `torch={env_info.get('torch_version')}`, "
                    f"`cuda={env_info.get('cuda_version')}`, `cudnn={env_info.get('cudnn_version')}`, "
                    f"`device={env_info.get('device_name')}`, `flash_pkgs={env_info.get('flash_packages')}`\n"
                )
                attn_by_sb: dict[tuple[str, str], dict[str, Any]] = {}
                for rec in (item.get("attention") or []):
                    sb = (str(rec["shape"]), str(rec["backend"]))
                    attn_by_sb.setdefault(sb, {})[str(rec["mode"])] = rec
                a_rows = []
                for (shape_name, backend), modes in sorted(attn_by_sb.items()):
                    e = modes.get("eager") or {}
                    gd = modes.get("graph_default") or {}
                    gs = modes.get("graph_side") or {}
                    e_ms = e.get("median_ms")
                    gs_ms = gs.get("median_ms")
                    ratio = (gs_ms / e_ms) if (e_ms and gs_ms) else None
                    a_rows.append([
                        shape_name,
                        backend,
                        str(e.get("status", "-")),
                        _fmt_num(e_ms, 3),
                        _fmt_num(gd.get("median_ms"), 3),
                        _fmt_num(gs_ms, 3),
                        _fmt_num(ratio, 3),
                    ])
                lines.append("#### SM90 SDPA / Varlen Graph Microbenchmark\n" + _md_table(
                    ["shape", "backend", "status", "eager_ms", "graph_def_ms", "graph_side_ms", "side/eager"],
                    a_rows,
                ))
                qkv_by_mv: dict[tuple[int, str], dict[str, Any]] = {}
                for rec in (item.get("qkv_gemm") or []):
                    qkv_by_mv.setdefault((int(rec["m"]), str(rec["variant"])), {})[str(rec["mode"])] = rec
                q_rows = []
                for (m_tok, variant), modes in sorted(qkv_by_mv.items()):
                    e_ms = (modes.get("eager") or {}).get("median_ms")
                    gs_ms = (modes.get("graph_side") or {}).get("median_ms")
                    q_rows.append([
                        str(m_tok),
                        variant,
                        _fmt_num(e_ms, 3),
                        _fmt_num(gs_ms, 3),
                        _fmt_num((gs_ms / e_ms) if (e_ms and gs_ms) else None, 3),
                    ])
                lines.append("#### SM90 QKV GEMM + RMSNorm Microbenchmark\n" + _md_table(
                    ["M_tokens", "variant", "eager_ms", "graph_side_ms", "side/eager"],
                    q_rows,
                ))
            out_data["hopper_microbench"] = micro_files

    # 8.2 E2 Qwen Hopper-Native Masked + H4-masked transfer check
    qwen_h8_all = [
        r for r in rows
        if r.get("arm") in ("masked_joint_cfg_b2", "online_kb_masked", "online_serial")
        or (
            r.get("arm") == "dense"
            and (
                "qwen-masked-" in str(r.get("png", ""))
                or (
                    not str(r.get("png", "")).startswith("shards/")
                    and (int(r["resolution"]), str(r.get("split", ""))) in qwen_dense_keys
                )
            )
        )
    ]
    qwen_sessions = [s for s in sessions if s.get("model") == "qwen"]
    if qwen_h8_all or qwen_sessions:
        lines.append("### 8.2 E2 Qwen Hopper-Native Masked (768px & 1024px)\n")
        if qwen_h8_all:
            ref_varlen = [r for r in ref_h1_rows if r.get("arm") == "online_kb" and r.get("split") == "online_heldout"]
            combined_qwen = qwen_h8_all + ref_varlen
            q_sum = _summarize_request_groups(combined_qwen, ref_lookup_exact=h1_dense_ex, ref_lookup_fallback=h1_dense_fb, enable_psnr=enable_psnr)
            lines.append(_render_request_table(combined_qwen, q_sum, ref_label="dense"))
            out_data["E2_qwen_masked"] = q_sum

            # H4 transfer check on masked cal3 -> online_heldout
            scripts_dir = str(Path(__file__).resolve().parent)
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            import score_h20_v5

            h4_masked_rows = []
            h4_masked_data: dict[str, Any] = {}
            for side in (768, 1024):
                cal_sub = [
                    score_h20_v5.fixed_features(r)
                    for r in rows
                    if int(r["resolution"]) == side and r.get("split") == "cal3" and r.get("arm") == "masked_joint_cfg_b2"
                ]
                hold_sub = [
                    score_h20_v5.online_features(r)
                    for r in rows
                    if int(r["resolution"]) == side and r.get("split") == "online_heldout" and r.get("arm") == "online_kb_masked"
                ]
                reuse_sub = [
                    score_h20_v5.base_features(r) | {"reuse_ms": r["reuse_step_ms"]}
                    for r in rows
                    if int(r["resolution"]) == side
                    and r.get("split") == "online_cal3"
                    and r.get("arm") == "online_kb_masked"
                    and (r.get("reuse_steps") or 0) > 0
                ]
                if len({r["source_id"] for r in cal_sub}) == 3 and len(cal_sub) == 9 and hold_sub:
                    try:
                        pred_m = score_h20_v5.predict_group(cal_sub, hold_sub, reuse_sub)
                        cal_m = pred_m["calibration"]
                        val_m = pred_m["validation"]
                        gid = f"qwen_{side}:online_kb_masked"
                        h4_masked_data[gid] = pred_m
                        h4_masked_rows.append([
                            gid,
                            pred_m["status"],
                            _fmt_num(cal_m.get("alpha_ms"), 2),
                            _fmt_num(cal_m.get("beta_ms"), 2),
                            _fmt_num(cal_m.get("r_squared"), 4),
                            str(val_m.get("source_count", "-")),
                            _fmt_num(val_m.get("mape_pct"), 2),
                            _fmt_ci(val_m.get("mape_ci95_pct"), 2),
                            _fmt_num(val_m.get("rmse_ms"), 1),
                        ])
                    except Exception as exc:
                        h4_masked_rows.append([f"qwen_{side}:online_kb_masked", "ERROR", "-", "-", "-", "-", "-", "-", str(exc)[:40]])
            if h4_masked_rows:
                lines.append("#### H4 Transfer Check (Qwen Masked cal3 -> heldout48)\n" + _md_table(
                    ["group", "status", "alpha_ms", "beta_ms", "R2", "n_src", "MAPE%", "MAPE_95%CI", "RMSE_ms"],
                    h4_masked_rows,
                ))
                out_data["E2_h4_masked"] = h4_masked_data

        if qwen_sessions:
            qs_rows = []
            for s in qwen_sessions:
                reqs = s.get("requests") or {}
                eager = (reqs.get("forced_eager") or reqs.get("forced_eager_masked") or {}).get("request_wall_ms")
                corr = s.get("correctness") or {}
                qs_rows.append([
                    str(s.get("resolution", "-")),
                    str(s.get("arm", "online_kb_masked")),
                    str(s.get("case_tag", "-")),
                    _fmt_num(eager, 1),
                    _fmt_num(s.get("cold_request_wall_ms"), 1),
                    _fmt_num(s.get("steady_request_wall_ms"), 1),
                    _fmt_num(s.get("capture_ms"), 1),
                    _fmt_num(s.get("r_star"), 0),
                    _fmt_num(s.get("measured_r_star"), 0),
                    _fmt_num(corr.get("hot_bit_exact")),
                    _fmt_num(corr.get("cold_hot_max_abs_diff"), 0),
                ])
            lines.append("#### H8 Qwen Masked Sessions\n" + _md_table(
                ["res", "arm", "case", "eager_ms", "cold_ms", "hot_ms", "cap_ms", "r*", "meas_r*", "hot_exact", "cold_max_d"],
                qs_rows,
            ))
            out_data["E2_sessions"] = qwen_sessions

    # 8.3 E3 FLUX 1536px Warm Session Replay
    warm1536_rows = [r for r in rows if int(r.get("resolution", 0)) == 1536 and str(r.get("split", "")).startswith("warm1536")]
    flux_sessions = [s for s in sessions if s.get("model") == "flux"]
    if warm1536_rows or flux_sessions:
        lines.append("### 8.3 E3 FLUX 1536px Warm Session Replay\n")
        if flux_sessions:
            fs_rows = [
                [
                    str(s.get("resolution", "-")),
                    str(s.get("arm", "-")),
                    str(s.get("case_tag", "-")),
                    _fmt_num(s.get("dense_request_wall_ms"), 1),
                    _fmt_num(s.get("cold_request_wall_ms"), 1),
                    _fmt_num(s.get("steady_request_wall_ms"), 1),
                    _fmt_num(s.get("capture_ms"), 1),
                    _fmt_num(s.get("steady_speedup_vs_dense"), 2),
                    _fmt_num(s.get("r_star"), 0),
                    _fmt_num(s.get("measured_r_star"), 0),
                    _fmt_num(s.get("bit_exact")),
                ]
                for s in flux_sessions
            ]
            lines.append(_md_table(
                ["res", "arm", "case", "dense_ms", "cold_ms", "hot_ms", "cap_ms", "hot_spd/dense", "r*", "meas_r*", "bit_exact"],
                fs_rows,
            ))
        if warm1536_rows:
            w_sum = _summarize_request_groups(warm1536_rows, ref_lookup_exact=h2_dense_ex, ref_lookup_fallback=h2_dense_fb, enable_psnr=enable_psnr)
            lines.append(_render_request_table(warm1536_rows, w_sum, ref_label="dense"))
            out_data["E3_warm_1536"] = w_sum

    # 8.4 E4 Selector Ablations
    sel_arms = ("forward", "reverse", "blend_05", "point", "neighborhood", "random_110")
    sel_rows = [r for r in rows if r.get("arm") in sel_arms]
    if sel_rows:
        lines.append("### 8.4 E4 Selector Ablations (Forward / Reverse / Blend / Point / Neighborhood / Random)\n")
        sel_sum = _summarize_request_groups(sel_rows, ref_lookup_exact=h2_dense_ex, ref_lookup_fallback=h2_dense_fb, enable_psnr=enable_psnr)
        lines.append(_render_request_table(sel_rows, sel_sum, ref_label="dense"))
        out_data["E4_selector"] = sel_sum

        if conn_files:
            obs_all = [row for _, items in conn_files for row in (items if isinstance(items, list) else [])]
            heldout_only = [o for o in obs_all if o.get("split") == "online_heldout"]
            target_obs = heldout_only or obs_all
            target_split = "online_heldout" if heldout_only else "cal3"
            stage_buckets = (
                ("early_8_13", set(range(8, 14))),
                ("mid_14_22", set(range(14, 23))),
                ("late_24_27", set(range(24, 28))),
                ("all", set(range(8, 23)) | set(range(24, 28))),
            )
            cc_rows = []
            for arm in sel_arms:
                arm_obs = [o for o in target_obs if o.get("selector") == arm]
                if not arm_obs:
                    continue
                row_cells = [target_split, arm]
                for _, steps in stage_buckets:
                    vals = [int(o["components"]) for o in arm_obs if int(o["step"]) in steps]
                    if vals:
                        q25, med, q75 = (_percentile([float(v) for v in vals], p) for p in (25.0, 50.0, 75.0))
                        row_cells.append(f"{med:.1f} ({(q75 - q25):.1f})")
                    else:
                        row_cells.append("-")
                cc_rows.append(row_cells)
            lines.append("#### 4-Connected Components median (IQR)\n" + _md_table(
                ["split", "selector", "early_8_13", "mid_14_22", "late_24_27", "all_sparse"],
                cc_rows,
            ))

        jac_data, jac_md = _compute_selector_jaccard(sel_rows, preferred_split="online_heldout")
        lines.append("#### Active Mask Jaccard Overlap\n" + jac_md)
        out_data["E4_jaccard"] = jac_data

    # 8.5 E5 External Baselines & Routing on Held-Out 48
    e5_arms = ("regione_c004", "tea_020", "konly_route", "fixed_middle")
    e5_rows = [r for r in rows if r.get("arm") in e5_arms]
    ref_flux_768 = [
        r for r in ref_h2_rows
        if int(r.get("resolution", 0)) == 768
        and r.get("split") == "online_heldout"
        and r.get("arm") in ("online_pad64", "online_pack")
    ]
    if e5_rows or routing_files:
        lines.append("### 8.5 E5 External Baselines & Routing (768px)\n")
        for s_name, info in routing_files:
            if "heldout" in s_name or "routing" in s_name:
                lines.append(
                    f"- `{s_name}`: `k_mid={info.get('k_mid')}`, `cal3_routed_ks={info.get('cal3_routed_ks')}`, "
                    f"`heldout_routed_counts={info.get('heldout_routed_counts')}`\n"
                )
        combined_e5 = e5_rows + ref_flux_768
        e5_sum = _summarize_request_groups(combined_e5, ref_lookup_exact=h2_dense_ex, ref_lookup_fallback=h2_dense_fb, enable_psnr=enable_psnr)
        lines.append(_render_request_table(combined_e5, e5_sum, ref_label="dense"))
        out_data["E5_baselines_routing"] = e5_sum

    # 8.6 Per-Task-Type Stratified Breakdown for H8 heldout arms
    strat_entries = []
    if qwen_h8_all:
        strat_entries.append(("H8_Qwen_Masked", qwen_h8_all, h1_dense_ex, h1_dense_fb))
    flux_h8_arms = set(sel_arms) | set(e5_arms)
    flux_h8_held = [
        r for r in rows
        if int(r.get("resolution", 0)) == 768
        and str(r.get("split")) == "online_heldout"
        and r.get("arm") in flux_h8_arms
    ]
    seen_flux_arms = {str(r.get("arm")) for r in flux_h8_held}
    flux_h8_held.extend(r for r in ref_flux_768 if str(r.get("arm")) not in seen_flux_arms)
    if flux_h8_held:
        strat_entries.append(("H8_FLUX_768", flux_h8_held, h2_dense_ex, h2_dense_fb))
    if strat_entries:
        strat_data, strat_md = _summarize_task_stratification(strat_entries, enable_psnr=enable_psnr)
        lines.append("### 8.6 Per-Task-Type Stratified Breakdown (GEdit-Bench 11 Categories)\n" + strat_md)
        out_data["E5_task_stratification"] = strat_data

    return out_data, "\n".join(lines) + "\n"


def _sharded_model_tag(row: dict) -> str:
    """Infer canonical lower-case model tag ('flux', 'qwen', 'longcat') for sharded H9/H10 rows."""
    arm = str(row.get("arm") or "").lower()
    png = str(row.get("png") or "").lower()
    spl = str(row.get("split") or "").lower()
    if (
        "longcat" in png
        or "longcat" in spl
        or "warm_longcat" in spl
        or spl in ("fixed_heldout", "regret_speed6")
        or arm in ("sparse_graph_cold", "sparse_graph_hot", "sparse_graph", "sparse_graph_sidestream")
        or (arm == "ready" and ("longcat" in png or "longcat" in spl))
        or (arm.startswith("online_kb_b") and not arm.endswith("_masked") and "qwen" not in png)
    ):
        return "longcat"
    if (
        "qwen" in png
        or "qwen" in spl
        or "trajectory" in spl
        or arm.endswith("_masked")
        or arm.startswith(("masked_joint_cfg_b2", "varlen_joint_cfg_b2"))
        or arm in (
            "cond_persist_b1",
            "ready",
            "masked_eager",
            "masked_graph",
            "forced_masked_eager",
            "forced_masked_graph",
            "b1_eager",
            "serial_graph",
        )
    ):
        return "qwen"
    return "flux"


def _summarize_h9(
    run_dir: Path,
    ref_h1_rows: list[dict],
    ref_h2_rows: list[dict],
    ref_h3_rows: list[dict],
    ref_h8_rows: list[dict],
    *,
    enable_psnr: bool,
) -> tuple[dict, str]:
    h9_dir = run_dir / "H9"
    if not h9_dir.is_dir():
        return {}, ""

    rows = _load_stage_rows(run_dir, "H9")
    if not rows:
        return {}, "## 9. H9 Budget Calibration & 1024px Controlled Comparison\n\n(no H9 data found)\n"

    h1_dense_ex, h1_dense_fb = _build_dense_lookups(ref_h1_rows, ref_arms=("dense",))
    h2_dense_ex, h2_dense_fb = _build_dense_lookups(ref_h2_rows, ref_arms=("dense",))
    h3_dense_ex, h3_dense_fb = _build_dense_lookups(ref_h3_rows, ref_arms=("dense",))

    lines = ["## 9. H9 Budget Calibration & 1024px Controlled Comparison", ""]
    out_data: dict[str, Any] = {}
    strat_entries: list[tuple[str, list[dict], dict, dict]] = []

    _model_tag = _sharded_model_tag

    def _dedup_rows(items: list[dict]) -> list[dict]:
        seen: set[tuple] = set()
        out_rows: list[dict] = []
        for r in items:
            key = (
                int(r.get("resolution", 0)),
                str(r.get("split", "")),
                round(100 * float(r.get("ratio", 0.0))),
                str(r.get("arm", "")),
                int(r.get("repetition", 0)),
                str(r.get("source_id", "")),
                str(r.get("case_tag", "")),
                str(r.get("png", "")),
            )
            if key not in seen:
                seen.add(key)
                out_rows.append(r)
        return out_rows

    # 9.1 LongCat 1024px Budget Calibration
    lc_h9 = [
        r for r in rows
        if _model_tag(r) == "longcat" and not str(r.get("split") or "").startswith("warm_longcat")
    ]
    if lc_h9:
        lc_ref = [
            r for r in ref_h3_rows
            if int(r.get("resolution", 0)) == 1024
            and str(r.get("split")) in {str(x.get("split")) for x in lc_h9}
            and str(r.get("arm")) in ("dense", "online_kb")
        ]
        combined_lc = _dedup_rows(lc_h9 + lc_ref)
        lc_sum = _summarize_request_groups(combined_lc, ref_lookup_exact=h3_dense_ex, ref_lookup_fallback=h3_dense_fb, enable_psnr=enable_psnr)
        lines.append("### 9.1 LongCat 1024px Budget Calibration\n")
        lines.append(_render_request_table(combined_lc, lc_sum, ref_label="dense"))
        out_data["H9_longcat_budget"] = lc_sum
        lc_held = [r for r in combined_lc if str(r.get("split")) == "online_heldout" and r.get("arm") != "dense"]
        if lc_held:
            strat_entries.append(("H9_LongCat_1024", lc_held, h3_dense_ex, h3_dense_fb))

    # 9.2 Qwen 1024px Masked Budget Calibration
    qw_budget_h9 = [
        r for r in rows
        if _model_tag(r) == "qwen"
        and str(r.get("split") or "") not in ("fixed_indep6", "h9_trajectory_masked")
        and str(r.get("arm") or "") != "masked_joint_cfg_b2"
    ]
    if qw_budget_h9:
        qw_splits = {str(x.get("split")) for x in qw_budget_h9}
        qw_ref = [
            r for r in (ref_h8_rows + ref_h1_rows)
            if int(r.get("resolution", 0)) == 1024
            and str(r.get("split")) in qw_splits
            and str(r.get("arm")) in ("dense", "online_kb_masked", "online_kb")
        ]
        combined_qw = _dedup_rows(qw_budget_h9 + qw_ref)
        qw_sum = _summarize_request_groups(combined_qw, ref_lookup_exact=h1_dense_ex, ref_lookup_fallback=h1_dense_fb, enable_psnr=enable_psnr)
        lines.append("### 9.2 Qwen 1024px Masked Budget Calibration\n")
        lines.append(_render_request_table(combined_qw, qw_sum, ref_label="dense"))
        out_data["H9_qwen_budget"] = qw_sum
        qw_held = [r for r in combined_qw if str(r.get("split")) == "online_heldout" and r.get("arm") != "dense"]
        if qw_held:
            strat_entries.append(("H9_Qwen_1024", qw_held, h1_dense_ex, h1_dense_fb))

    # 9.3 FLUX 1024px & 768px External Baselines & Pareto
    late_sel_arms = {"forward_diag", "late_random_110"}
    fl_h9 = [
        r for r in rows
        if _model_tag(r) == "flux" and str(r.get("arm") or "") not in late_sel_arms
    ]
    if fl_h9:
        fl_res = {int(r.get("resolution", 0)) for r in fl_h9}
        fl_splits = {str(r.get("split")) for r in fl_h9}
        fl_ref = [
            r for r in ref_h2_rows
            if int(r.get("resolution", 0)) in fl_res
            and str(r.get("split")) in fl_splits
            and str(r.get("arm")) in ("dense", "online_pad64", "online_pack")
        ]
        combined_fl = _dedup_rows(fl_h9 + fl_ref)
        fl_sum = _summarize_request_groups(combined_fl, ref_lookup_exact=h2_dense_ex, ref_lookup_fallback=h2_dense_fb, enable_psnr=enable_psnr)
        lines.append("### 9.3 FLUX 1024px & 768px External Baselines & Pareto\n")
        lines.append(_render_request_table(combined_fl, fl_sum, ref_label="dense"))
        out_data["H9_flux_baselines_pareto"] = fl_sum
        for side_s, tag in ((1024, "H9_FLUX_1024"), (768, "H9_FLUX_768")):
            side_held = [
                r for r in combined_fl
                if int(r.get("resolution", 0)) == side_s
                and str(r.get("split")) == "online_heldout"
                and r.get("arm") != "dense"
            ]
            if side_held:
                strat_entries.append((tag, side_held, h2_dense_ex, h2_dense_fb))

    # 9.4 Qwen SM90 Fixed Cohort (indep6) & Dual-Lane Trajectory (768px & 1024px)
    qw_indep_h9 = [
        r for r in rows
        if _model_tag(r) == "qwen" and (
            str(r.get("split") or "") == "fixed_indep6"
            or (str(r.get("arm") or "") == "masked_joint_cfg_b2" and str(r.get("split") or "") == "cal3")
        )
    ]
    traj_files = _find_json_files(run_dir, "H9", "trajectory_masked.json")
    qw_traj_rows = [r for r in rows if _model_tag(r) == "qwen" and str(r.get("split") or "") == "h9_trajectory_masked"]
    if qw_indep_h9 or traj_files or qw_traj_rows:
        lines.append("### 9.4 Qwen SM90 Fixed Cohort (indep6) & Dual-Lane Trajectory (768px & 1024px)\n")
        if qw_indep_h9:
            indep_splits = {str(x.get("split")) for x in qw_indep_h9}
            indep_res = {int(x.get("resolution", 0)) for x in qw_indep_h9}
            indep_ref = [
                r for r in ref_h1_rows
                if int(r.get("resolution", 0)) in indep_res
                and str(r.get("split")) in indep_splits
                and round(100 * float(r.get("ratio", 0.0))) == 20
                and str(r.get("arm")) in ("dense", "ready", "cond_persist_b1", "varlen_joint_cfg_b2")
            ]
            comb_indep = _dedup_rows(qw_indep_h9 + indep_ref)
            indep_sum = _summarize_request_groups(comb_indep, ref_lookup_exact=h1_dense_ex, ref_lookup_fallback=h1_dense_fb, enable_psnr=enable_psnr)
            lines.append("#### Fixed Cohort (indep6 / cal3 SM90 vs SM80)\n" + _render_request_table(comb_indep, indep_sum, ref_label="dense"))
            out_data["H9_qwen_fixed_indep6"] = indep_sum
        if traj_files:
            t_rows: list[list[str]] = []
            for _sname, tdata in traj_files:
                side_t = str(tdata.get("resolution", "-"))
                agg = tdata.get("aggregate") or {}
                for arm_k in (
                    "b1_eager", "serial_graph", "b1_decision_terminal_b2_masked",
                    "masked_eager", "masked_graph", "forced_masked_eager", "forced_masked_graph",
                ):
                    if arm_k not in agg:
                        continue
                    a_s = agg[arm_k]
                    t_rows.append([
                        side_t, arm_k, str(a_s.get("n", "-")),
                        "ref" if arm_k == "b1_eager" else f"{a_s.get('trace_equal_count', 0)}/{a_s.get('n', 0)}",
                        "ref" if arm_k == "b1_eager" else f"{a_s.get('exact_sha_count', 0)}/{a_s.get('n', 0)}",
                        _fmt_num(a_s.get("mean_wall_ms"), 1),
                        _fmt_num(a_s.get("mean_sparse_step_ms"), 1),
                        "1.00" if arm_k == "b1_eager" else _fmt_num(a_s.get("mean_speedup_vs_b1_eager"), 3),
                    ])
                mg_tb2 = agg.get("masked_graph_vs_terminal_b2") or {}
                if mg_tb2:
                    t_rows.append([
                        side_t, "masked_graph / terminal_b2", str(mg_tb2.get("n", "-")), "-", "-",
                        "-", _fmt_num(mg_tb2.get("mean_sparse_step_speedup"), 2),
                        _fmt_num(mg_tb2.get("mean_wall_speedup"), 3),
                    ])
            if t_rows:
                lines.append("#### Dual-Lane SM90 Masked Trajectory Consistency\n" + _md_table(
                    ["res", "arm", "n", "trace_eq", "exact_sha", "wall_ms", "sparse_ms", "spd/ref"],
                    t_rows,
                ))
            out_data["H9_qwen_trajectory_masked"] = traj_files

    # 9.5 FLUX 768px Late-Random Selector & Priority Score Concentration
    late_rows = [r for r in rows if str(r.get("arm") or "") in late_sel_arms]
    late_conn_files = _find_json_files(run_dir, "H9", "connectivity_per_step.json")
    score_stat_files = _find_json_files(run_dir, "H9", "score_stats.json")
    if late_rows or score_stat_files:
        lines.append("### 9.5 FLUX 768px Late-Random Selector & Priority Score Concentration\n")
        if late_rows:
            l_ref = [
                r for r in ref_h2_rows
                if int(r.get("resolution", 0)) == 768
                and str(r.get("split")) in {str(x.get("split")) for x in late_rows}
                and str(r.get("arm")) == "dense"
            ]
            comb_late = _dedup_rows(late_rows + l_ref)
            late_sum = _summarize_request_groups(comb_late, ref_lookup_exact=h2_dense_ex, ref_lookup_fallback=h2_dense_fb, enable_psnr=enable_psnr)
            lines.append(_render_request_table(comb_late, late_sum, ref_label="dense"))
            out_data["H9_selector_late"] = late_sum
        if late_conn_files:
            all_cc: list[dict] = []
            for _sname, obs in late_conn_files:
                if isinstance(obs, list):
                    all_cc.extend(obs)
            if all_cc:
                target_sp = "online_heldout" if any(o.get("split") == "online_heldout" for o in all_cc) else "cal3"
                stage_buckets = (
                    ("early_8_13", set(range(8, 14))),
                    ("mid_14_22", set(range(14, 23))),
                    ("late_24_27", set(range(24, 28))),
                    ("all_sparse", set(range(8, 28))),
                )
                cc_rows = []
                for sel_name in sorted({o.get("selector", "") for o in all_cc}):
                    arm_obs = [o for o in all_cc if o.get("split") == target_sp and o.get("selector") == sel_name]
                    if not arm_obs:
                        continue
                    rc = [target_sp, sel_name]
                    for _, steps in stage_buckets:
                        vals = [int(o["components"]) for o in arm_obs if int(o["step"]) in steps]
                        if vals:
                            q25, med, q75 = (_percentile([float(v) for v in vals], p) for p in (25.0, 50.0, 75.0))
                            rc.append(f"{med:.1f} ({(q75 - q25):.1f})")
                        else:
                            rc.append("-")
                    cc_rows.append(rc)
                if cc_rows:
                    lines.append("#### Late-Random vs Forward 4-Connected Components median (IQR)\n" + _md_table(
                        ["split", "selector", "early_8_13", "mid_14_22", "late_24_27", "all_sparse"],
                        cc_rows,
                    ))
        if score_stat_files:
            st_rows = []
            for _sname, sdata in score_stat_files:
                for g_row in sdata.get("groups") or []:
                    st_rows.append([
                        str(g_row.get("split", "-")),
                        str(g_row.get("arm", "-")),
                        str(g_row.get("bucket", "-")),
                        str(g_row.get("n", "-")),
                        _fmt_num(g_row.get("std_mean"), 4),
                        _fmt_num(g_row.get("entropy_norm_mean"), 4),
                        _fmt_num(g_row.get("topk_mass_mean"), 4),
                        _fmt_num(g_row.get("boundary_margin_mean"), 5),
                    ])
            if st_rows:
                lines.append("#### FP32 Selector Priority Score Concentration\n" + _md_table(
                    ["split", "arm", "bucket", "n", "std", "entropy_norm", "topk_mass", "margin"],
                    st_rows,
                ))
            out_data["H9_score_stats"] = score_stat_files

    # 9.6 LongCat 1024px Warm Graph Session Replay
    lc_warm_rows = [r for r in rows if str(r.get("split") or "").startswith("warm_longcat")]
    h9_sessions = [s for s in _load_stage_sessions(run_dir, "H9") if s.get("model") == "longcat"]
    if lc_warm_rows or h9_sessions:
        lines.append("### 9.6 LongCat 1024px Warm Graph Session Replay\n")
        if h9_sessions:
            sess_rows = []
            for s in h9_sessions:
                sess_rows.append([
                    str(s.get("resolution", 1024)),
                    str(s.get("arm", "sparse_graph")),
                    str(s.get("case_tag", "-")),
                    _fmt_num(s.get("dense_request_wall_ms"), 1),
                    _fmt_num(s.get("eager_request_wall_ms"), 1),
                    _fmt_num(s.get("cold_request_wall_ms"), 1),
                    _fmt_num(s.get("steady_request_wall_ms"), 1),
                    _fmt_num(s.get("capture_ms"), 1),
                    _fmt_num(s.get("steady_speedup_vs_dense"), 2),
                    str(s.get("r_star") if s.get("r_star") is not None else "-"),
                    str(s.get("measured_r_star") if s.get("measured_r_star") is not None else "-"),
                    "Y" if s.get("bit_exact") else "N",
                ])
            lines.append(_md_table(
                ["res", "arm", "case", "dense_ms", "ready_ms", "cold_ms", "hot_ms", "cap_ms", "hot_spd/dense", "r*", "meas_r*", "bit_exact"],
                sess_rows,
            ))
            out_data["H9_longcat_warm_sessions"] = h9_sessions
        if lc_warm_rows:
            w_ex, w_fb = _build_dense_lookups(lc_warm_rows, ref_arms=("dense",))
            w_sum = _summarize_request_groups(lc_warm_rows, ref_lookup_exact=w_ex, ref_lookup_fallback=w_fb, enable_psnr=enable_psnr)
            lines.append(_render_request_table(lc_warm_rows, w_sum, ref_label="dense"))
            out_data["H9_longcat_warm_requests"] = w_sum

    # 9.7 Per-Task-Type Stratified Breakdown
    if strat_entries:
        strat_data, strat_md = _summarize_task_stratification(strat_entries, enable_psnr=enable_psnr)
        lines.append("### 9.7 Per-Task-Type Stratified Breakdown (GEdit-Bench 11 Categories)\n" + strat_md)
        out_data["H9_task_stratification"] = strat_data

    return out_data, "\n".join(lines) + "\n"


def _summarize_h10(
    run_dir: Path,
    ref_h1_rows: list[dict],
    ref_h2_rows: list[dict],
    ref_h3_rows: list[dict],
    *,
    enable_psnr: bool,
) -> tuple[dict, str]:
    """Summarize Section 10: H10 N=48 unified attribution, D1 per-layer, D2 controller & D3 regret."""
    rows = _load_stage_rows(run_dir, "H10")
    if not rows:
        return {}, ""

    lines = ["## 10. H10 Unified H20 Attribution, D1 Per-Layer, D2 Controller & D3 Selection Regret\n"]
    out_data: dict[str, Any] = {}

    equiv_files = _find_json_files(run_dir, "H10", "equivalence_summary.json")
    if equiv_files:
        eq_rows: list[list[str]] = []
        for sname, payload in equiv_files:
            ref_arm = str(payload.get("reference_arm", "direct"))
            for arm, stats in sorted((payload.get("arms") or {}).items()):
                eq_rows.append([
                    sname, ref_arm, arm,
                    f"{stats.get('matched', 0)}/{stats.get('total', 0)}",
                    "PASS" if stats.get("all_exact") else "FAIL",
                ])
        if eq_rows:
            lines.append("### 10.1 Layer 1 Byte-Exact Equivalence\n" + _md_table(
                ["shard", "ref_arm", "arm", "exact_png", "status"], eq_rows
            ))
            out_data["H10_equivalence"] = equiv_files

    perlayer_files = _find_json_files(run_dir, "H10", "perlayer_summary.json")
    if perlayer_files:
        pl_rows: list[list[str]] = []
        for _sname, payload in perlayer_files:
            for arm, stats in sorted((payload.get("arms") or {}).items()):
                pl_rows.append([
                    arm,
                    str(stats.get("n", 0)),
                    _fmt_num(stats.get("median_wall_ms"), 1),
                    _fmt_num(stats.get("median_sparse_step_ms"), 1),
                    _fmt_num(stats.get("mean_layer_to_layer_jaccard"), 3),
                    _fmt_num(stats.get("mean_step_to_step_jaccard"), 3),
                ])
        if pl_rows:
            lines.append("### 10.2 D1 Per-Layer vs Layer-Shared Top-K\n" + _md_table(
                ["arm", "n", "med_wall_ms", "med_sparse_ms", "layer_jaccard", "step_jaccard"], pl_rows
            ))
            out_data["H10_perlayer"] = perlayer_files

    regret_files = _find_json_files(run_dir, "H10", "regret_grid.json")
    if regret_files:
        rg_rows: list[list[str]] = []
        for sname, payload in regret_files:
            for cell_row in payload.get("cells") or []:
                rg_rows.append([
                    sname,
                    f"{cell_row.get('budget_pct', '-')}%",
                    str(cell_row.get("arm", "-")),
                    str(cell_row.get("n_warm", cell_row.get("n_requests", 0))),
                    _fmt_num(cell_row.get("median_wall_ms"), 1),
                    _fmt_num(cell_row.get("median_sparse_step_ms"), 1),
                    _fmt_num(cell_row.get("mean_capture_ms"), 1),
                ])
        if rg_rows:
            lines.append("### 10.3 D3 Selection Regret Measured Grid\n" + _md_table(
                ["shard", "budget", "arm", "n_warm", "med_wall_ms", "med_sparse_ms", "capture_ms"], rg_rows
            ))
            out_data["H10_regret_grid"] = regret_files

    qwen_ex, qwen_fb = _build_dense_lookups(ref_h1_rows, ref_arms=("dense",))
    flux_ex, flux_fb = _build_dense_lookups(ref_h2_rows, ref_arms=("dense",))
    longcat_ex, longcat_fb = _build_dense_lookups(ref_h3_rows, ref_arms=("dense",))
    for model_tag, ex_ref, fb_ref in (
        ("qwen", qwen_ex, qwen_fb),
        ("flux", flux_ex, flux_fb),
        ("longcat", longcat_ex, longcat_fb),
    ):
        m_rows = [r for r in rows if _sharded_model_tag(r) == model_tag]
        if not m_rows:
            continue
        m_sum = _summarize_request_groups(m_rows, ref_lookup_exact=ex_ref, ref_lookup_fallback=fb_ref, enable_psnr=enable_psnr)
        lines.append(f"### 10.4 H10 {model_tag.upper()} Request Summary\n" + _render_request_table(m_rows, m_sum, ref_label="dense"))
        out_data[f"H10_{model_tag}_requests"] = m_sum

    return out_data, "\n".join(lines) + "\n"


def _summarize_h11(run_dir, *, enable_psnr):
    rows = _load_stage_rows(run_dir, "H11")
    if not rows:
        return {}, ""
    exact, fallback = _build_dense_lookups(rows, ref_arms=("dense",))
    requests = _summarize_request_groups(rows, ref_lookup_exact=exact, ref_lookup_fallback=fallback,
                                         enable_psnr=enable_psnr)
    lines = ["## 11. H11 Qwen Joint-CFG attention", _render_request_table(rows, requests, ref_label="dense"),
             "Changes are relative to varlen. Negative values indicate lower latency. "
             "The 95% intervals resample input images in pairs."]
    shards = {}
    def delta(rec):
        low, high = rec["ci95_pct"]
        return f"{rec['change_pct']:+.2f}% [{low:+.2f}, {high:+.2f}]"

    for shard, data in _find_json_files(run_dir, "H11", "summary.json"):
        shards[shard] = data
        lines.append(f"### {shard} on {data['gpu_uuid']} (Torch {data['torch']}, cuDNN {data['cudnn']})")
        lines.append(_md_table(
            ["Split", "Candidate", "N", "Identical traces", "Same PNG", "Full step", "Sparse step",
             "Request", "Request wins"],
            [[p["split"], p["candidate"], str(p["n"]), str(p["same_trajectory"]), str(p["same_png"]),
              delta(p["full"]), delta(p["sparse"]), delta(p["request"]), str(p["request"]["candidate_wins"])]
             for p in data["comparisons"]]))
        for arm, names in data["attention_kernels"].items():
            lines.append(f"- {arm} step 10 " + (", ".join(n[:140] for n in names) or "unclassified"))
        for arm, error in data["unsupported"].items():
            lines.append(f"- {arm} UNSUPPORTED {error}")
    return {"requests": requests, "shards": shards}, "\n\n".join(lines)


def _summarize_h12(
    run_dir: Path,
    ref_h2_rows: list[dict],
    *,
    enable_psnr: bool,
) -> tuple[dict, str]:
    rows = _load_stage_rows(run_dir, "H12")
    shard_summaries = _find_json_files(run_dir, "H12", "summary.json")
    if not rows and not shard_summaries:
        return {}, ""

    lines = ["## 12. H12 FLUX Spatial Kernels & Structural-to-System Coupling", ""]
    out_data: dict[str, Any] = {
        "shards": {},
        "spatial_coupling": [],
        "microbench": [],
        "fused_qk_op_bench": [],
        "prep_bench": [],
    }

    if rows:
        exact_ref, fb_ref = _build_dense_lookups(rows + ref_h2_rows, ref_arms=("dense",))
        requests = _summarize_request_groups(
            rows, ref_lookup_exact=exact_ref, ref_lookup_fallback=fb_ref, enable_psnr=enable_psnr
        )
        out_data["requests"] = requests
        lines.append("### 12.1 H12 E2E Request Summary\n" + _render_request_table(rows, requests, ref_label="dense"))

        grouped: dict[tuple[int, str, str], list[dict]] = defaultdict(list)
        for row in rows:
            grouped[(int(row.get("resolution") or 0), str(row.get("split") or ""), str(row.get("arm") or ""))].append(row)

        spatial_rows: list[list[str]] = []
        for (res, split, arm), grp in sorted(grouped.items()):
            s1_vals = [float(r["stage1_steady_step_ms"]) for r in grp if r.get("stage1_steady_step_ms") is not None]
            s2_vals = [float(r["stage2_steady_step_ms"]) for r in grp if r.get("stage2_steady_step_ms") is not None]
            sp_vals = [float(r["sparse_step_ms"]) for r in grp if r.get("sparse_step_ms") is not None]
            dn_vals = [float(r["denoise_ms"]) for r in grp if r.get("denoise_ms") is not None]
            wl_vals = [float(r.get("wall_ms") or r.get("request_wall_ms")) for r in grp]
            tile_vals = [float(r["active_2x2_tile_frac"]) for r in grp if r.get("active_2x2_tile_frac") is not None]
            gate_vals = [bool(r["pooled_bg_gate_passed"]) for r in grp if r.get("pooled_bg_gate_passed") is not None]
            act_steps = [int(r["pooled_bg_active_steps"]) for r in grp if r.get("pooled_bg_active_steps") is not None]
            fb_steps = [int(r["pooled_bg_fallback_steps"]) for r in grp if r.get("pooled_bg_fallback_steps") is not None]
            s2_steps = [int(r["pooled_bg_stage2_full_kv_steps"]) for r in grp if r.get("pooled_bg_stage2_full_kv_steps") is not None]
            nkvs = [int(r["pooled_bg_n_kv_eff"]) for r in grp if r.get("pooled_bg_n_kv_eff") is not None]
            allocs = [int(r["peak_allocated_bytes"]) for r in grp if r.get("peak_allocated_bytes") is not None]
            resvs = [int(r["peak_reserved_bytes"]) for r in grp if r.get("peak_reserved_bytes") is not None]
            backends = sorted({str(b) for r in grp for b in (r.get("actual_backends") or ())})
            residency_ok = all(bool(r.get("encoder_residency_ok", True)) for r in grp)
            mode = str(grp[0].get("kernel_opt_mode") or "off")
            tile_align = bool(grp[0].get("tile_align_k", False))

            out_data["spatial_coupling"].append({
                "resolution": res,
                "split": split,
                "arm": arm,
                "n": len(grp),
                "kernel_opt_mode": mode,
                "tile_align_k": tile_align,
                "gate_pass_count": sum(1 for g in gate_vals if g),
                "gate_total_count": len(gate_vals),
                "mean_active_2x2_tile_frac": mean(tile_vals) if tile_vals else None,
                "mean_pooled_bg_active_steps": mean(act_steps) if act_steps else None,
                "mean_pooled_bg_fallback_steps": mean(fb_steps) if fb_steps else None,
                "mean_pooled_bg_stage2_full_kv_steps": mean(s2_steps) if s2_steps else None,
                "pooled_bg_n_kv_eff": nkvs[0] if nkvs else None,
                "mean_stage1_steady_step_ms": mean(s1_vals) if s1_vals else None,
                "mean_stage2_steady_step_ms": mean(s2_vals) if s2_vals else None,
                "mean_sparse_step_ms": mean(sp_vals) if sp_vals else None,
                "mean_denoise_ms": mean(dn_vals) if dn_vals else None,
                "mean_wall_ms": mean(wl_vals) if wl_vals else None,
                "peak_allocated_bytes_max": max(allocs) if allocs else None,
                "peak_reserved_bytes_max": max(resvs) if resvs else None,
                "actual_backends": backends,
                "encoder_residency_all_ok": residency_ok,
            })
            gate_str = f"{sum(1 for g in gate_vals if g)}/{len(gate_vals)}" if gate_vals else "-"
            spatial_rows.append([
                str(res), split, arm, str(len(grp)), mode,
                "Y" if tile_align else "N",
                gate_str,
                _fmt_num(mean(tile_vals) if tile_vals else None, 3),
                f"{_fmt_num(mean(act_steps) if act_steps else None, 1)}/{_fmt_num(mean(fb_steps) if fb_steps else None, 1)}/{_fmt_num(mean(s2_steps) if s2_steps else None, 1)}",
                str(nkvs[0]) if nkvs else "-",
                _fmt_num(mean(s1_vals) if s1_vals else None, 2),
                _fmt_num(mean(s2_vals) if s2_vals else None, 2),
                _fmt_num(mean(sp_vals) if sp_vals else None, 2),
                _fmt_num(mean(dn_vals) if dn_vals else None, 1),
                _fmt_num(mean(wl_vals) if wl_vals else None, 1),
                _fmt_gib(max(allocs) if allocs else None),
                "Y" if residency_ok else "N",
                ",".join(backends) or "-",
            ])
        lines.append("### 12.2 H12 Spatial Coupling & Gate Telemetry\n" + _md_table(
            ["res", "split", "arm", "n", "mode", "align", "gate", "tile_frac", "pool/fb/s2",
             "n_kv_eff", "s1_ms", "s2_ms", "sparse_ms", "denoise_ms", "wall_ms", "alloc_GiB", "enc_ok", "backends"],
            spatial_rows,
        ))

    for shard_name, data in shard_summaries:
        out_data["shards"][shard_name] = data
        if data.get("kind") == "flux_spatial_microbench" or shard_name == "flux-spatial-microbench":
            morphs = data.get("morphologies") or []
            if morphs:
                out_data["microbench"].extend(morphs)
                mb_rows = [
                    [
                        str(m.get("resolution", "-")),
                        str(m.get("layout", "-")),
                        str(m.get("morphology", "-")),
                        _fmt_num(m.get("active_2x2_tile_frac"), 3),
                        _fmt_num(m.get("bg_flip_rate"), 3),
                        "PASS" if m.get("gate_passed") else "FALLBACK",
                        _fmt_num(m.get("base_full_sdpa_ms"), 2),
                        _fmt_num(m.get("base_full_cudnn_ms"), 2),
                        _fmt_num(m.get("triton_full_fa_ms"), 2),
                        _fmt_num(m.get("regime1_fused_qk_ms"), 2),
                        _fmt_num(m.get("regime2_pooled_bg_ms"), 2),
                        _fmt_num(m.get("repack_every_step_ms"), 2),
                        _fmt_num(m.get("gated_effective_step_ms"), 2),
                        _fmt_num(m.get("speedup_vs_sdpa"), 2) + "x" if m.get("speedup_vs_sdpa") else "-",
                        _fmt_num(m.get("speedup_vs_cudnn_sdpa"), 2) + "x" if m.get("speedup_vs_cudnn_sdpa") else "-",
                        _fmt_num(m.get("speedup_vs_triton_fa"), 2) + "x" if m.get("speedup_vs_triton_fa") else "-",
                        "Y" if m.get("ptr_stable") else "N",
                        _fmt_num(m.get("parity_cos_sim"), 5),
                    ]
                    for m in morphs
                ]
                lines.append(
                    f"### 12.3 H12 57-Layer SM90 Spatial Microbenchmark (`{shard_name}`)\n"
                    + _md_table(
                        ["res", "layout", "morphology", "tile_frac", "flip", "gate", "sdpa_ms", "cudnn_ms", "triton_fa_ms",
                         "reg1_ms", "reg2_ms", "repack_ms", "gated_ms", "vs_sdpa", "vs_cudnn", "vs_triton_fa", "ptr_ok", "cos_sim"],
                        mb_rows,
                    )
                )
            fused_rows = data.get("fused_qk_op_bench") or []
            if fused_rows:
                out_data["fused_qk_op_bench"].extend(fused_rows)
                fq_table = [
                    [
                        str(r.get("resolution", "-")),
                        str(r.get("layout", "-")),
                        str(r.get("k_aligned", "-")),
                        _fmt_num(r.get("unfused_qk_op_ms"), 2),
                        _fmt_num(r.get("fused_qk_op_ms"), 2),
                        (_fmt_num(r.get("fused_qk_op_speedup"), 2) + "x")
                        if r.get("fused_qk_op_speedup") is not None
                        else "-",
                        _fmt_num(r.get("act_full_cudnn_ms"), 2),
                        _fmt_num(r.get("regime1_fused_cudnn_ms"), 2),
                        (_fmt_num(r.get("combined_speedup_cudnn"), 2) + "x")
                        if r.get("combined_speedup_cudnn") is not None
                        else "-",
                        _fmt_num(r.get("act_full_sdpa_ms"), 2),
                        _fmt_num(r.get("regime1_fused_qk_ms"), 2),
                    ]
                    for r in fused_rows
                ]
                lines.append(
                    "### 12.4 H12 57-Layer Standalone Fused QK+RoPE+KV & Hopper cuDNN Microbenchmark\n"
                    + _md_table(
                        ["res", "layout", "k_aligned", "unfused_op_ms", "fused_op_ms", "op_speedup",
                         "act_cudnn_ms", "fused_cudnn_ms", "vs_act_cudnn", "act_flash_ms", "fused_flash_ms"],
                        fq_table,
                    )
                )
            prep_rows = data.get("prep_bench") or []
            if prep_rows:
                out_data["prep_bench"].extend(prep_rows)
                pr_table = [
                    [
                        str(p.get("resolution", "-")),
                        str(p.get("k_tok", "-")),
                        _fmt_num(p.get("shared_1x_cg_ms"), 3),
                        _fmt_num(p.get("per_layer_57x_1gs_cg_ms"), 3),
                        (_fmt_num(p.get("speedup_1gs_cg"), 2) + "x")
                        if p.get("speedup_1gs_cg") is not None
                        else "-",
                        _fmt_num(p.get("per_layer_57x_2gs_cg_ms"), 3),
                        (_fmt_num(p.get("speedup_2gs_cg"), 2) + "x")
                        if p.get("speedup_2gs_cg") is not None
                        else "-",
                        _fmt_num(p.get("shared_1x_eager_ms"), 3),
                        _fmt_num(p.get("per_layer_57x_2gs_eager_transfer_ms"), 3),
                        (_fmt_num(p.get("speedup_2gs_eager_transfer"), 2) + "x")
                        if p.get("speedup_2gs_eager_transfer") is not None
                        else "-",
                    ]
                    for p in prep_rows
                ]
                lines.append(
                    "### 12.5 H12 57-Layer Shared Plan vs Per-Layer Prep Microbenchmark\n"
                    + _md_table(
                        ["res", "k_tok", "shared_1x_cg_ms", "perlayer_57x_1gs_cg_ms", "speedup_1gs",
                         "perlayer_57x_2gs_cg_ms", "speedup_2gs", "shared_eager_ms", "perlayer_2gs_eager_ms", "speedup_eager"],
                        pr_table,
                    )
                )
    return out_data, "\n".join(lines) + "\n"


def summarize_run(
    run_dir: Path,
    *,
    ref_run: Path | None = None,
    extra_ref_runs: list[Path] | tuple[Path, ...] | None = None,
    enable_psnr: bool = True,
) -> tuple[str, dict]:
    """Build complete Markdown + structured summary dict for a Track H v5 run directory."""
    run_dir = run_dir.resolve()
    ref_roots: list[Path] = []
    for p in ([ref_run] if ref_run is not None else []) + list(extra_ref_runs or ()):
        rp = p.resolve()
        if rp not in ref_roots:
            ref_roots.append(rp)
    ref_root = ref_roots[0] if ref_roots else None
    overview_data, overview_md = _summarize_overview(run_dir)

    main_sections = []
    main_data: dict[str, Any] = {}
    h1_rows_cache: list[dict] = []
    h2_rows_cache: list[dict] = []
    h3_rows_cache: list[dict] = []
    for stage, title in (("H1", "Qwen"), ("H2", "FLUX"), ("H3", "LongCat")):
        rows = _load_stage_rows(run_dir, stage)
        if stage == "H1":
            h1_rows_cache = rows
        elif stage == "H2":
            h2_rows_cache = rows
        else:
            h3_rows_cache = rows
        exact_ref, fb_ref = _build_dense_lookups(rows, ref_arms=("dense",))
        grp = _summarize_request_groups(rows, ref_lookup_exact=exact_ref, ref_lookup_fallback=fb_ref, enable_psnr=enable_psnr)
        main_data[stage] = grp
        main_sections.append(f"### {stage} ({title})\n" + _render_request_table(rows, grp, ref_label="dense"))

    main_md = "## 2. Main Speed, Memory & Paired Dense Quality (H1, H2, H3)\n\n" + "\n".join(main_sections)
    sess_data, sess_md = _summarize_sessions_and_prewarm(run_dir)
    h4_data, h4_md = _summarize_h4(run_dir)
    h6_data, h6_md = _summarize_h6(run_dir, enable_psnr=enable_psnr)
    h7_data, h7_md = _summarize_h7(run_dir, h2_rows_cache, enable_psnr=enable_psnr)
    h5_data, h5_md = _summarize_h5(run_dir)

    ref_h1: list[dict] = []
    ref_h2: list[dict] = []
    ref_h3: list[dict] = []
    ref_h8: list[dict] = []
    for rr in ref_roots:
        ref_h1.extend(_load_stage_rows(rr, "H1"))
        ref_h2.extend(_load_stage_rows(rr, "H2"))
        ref_h3.extend(_load_stage_rows(rr, "H3"))
        ref_h8.extend(_load_stage_rows(rr, "H8"))
    h8_rows_cache = _load_stage_rows(run_dir, "H8")
    h8_data, h8_md = _summarize_h8(
        run_dir,
        h1_rows_cache + ref_h1,
        h2_rows_cache + ref_h2,
        h3_rows_cache + ref_h3,
        enable_psnr=enable_psnr,
    )
    h9_data, h9_md = _summarize_h9(
        run_dir,
        h1_rows_cache + ref_h1,
        h2_rows_cache + ref_h2,
        h3_rows_cache + ref_h3,
        h8_rows_cache + ref_h8,
        enable_psnr=enable_psnr,
    )
    h10_data, h10_md = _summarize_h10(
        run_dir,
        h1_rows_cache + ref_h1,
        h2_rows_cache + ref_h2,
        h3_rows_cache + ref_h3,
        enable_psnr=enable_psnr,
    )

    h11_data, h11_md = _summarize_h11(run_dir, enable_psnr=enable_psnr)
    h12_data, h12_md = _summarize_h12(run_dir, h2_rows_cache + ref_h2, enable_psnr=enable_psnr)

    # Also emit per-task-type stratification for H1/H2/H3 online_heldout if present in main run
    main_strat_entries = []
    for stage, stage_rows in (("H1", h1_rows_cache), ("H2", h2_rows_cache), ("H3", h3_rows_cache)):
        if any(str(r.get("split")) == "online_heldout" for r in stage_rows):
            ex_r, fb_r = _build_dense_lookups(stage_rows, ref_arms=("dense",))
            main_strat_entries.append((stage, stage_rows, ex_r, fb_r))
    main_strat_data: dict[str, Any] = {}
    main_strat_md = ""
    if main_strat_entries:
        main_strat_data, main_strat_table = _summarize_task_stratification(main_strat_entries, enable_psnr=enable_psnr)
        strat_sec_num = 13 if h12_md else 12 if h11_md else 11 if h10_md else (10 if h9_md else 9)
        main_strat_md = f"## {strat_sec_num}. Per-Task-Type Stratified Held-Out Summary (GEdit-Bench 11 Categories)\n\n" + main_strat_table

    sections = [
        f"# SparseEdit Track H v5 Run Summary (`{run_dir.name}`)",
        "",
        overview_md,
        main_md,
        sess_md,
        h4_md,
        h6_md,
        h7_md,
        h5_md,
    ]
    if h8_md:
        sections.append(h8_md)
    if h9_md:
        sections.append(h9_md)
    if h10_md:
        sections.append(h10_md)
    if h11_md:
        sections.append(h11_md)
    if h12_md:
        sections.append(h12_md)
    if main_strat_md:
        sections.append(main_strat_md)

    md = "\n".join(sections)
    payload = {
        "run_dir": str(run_dir),
        "ref_run": str(ref_root) if ref_root is not None else None,
        "extra_ref_runs": [str(p) for p in ref_roots[1:]],
        "overview": overview_data,
        "main": main_data,
        "sessions": sess_data,
        "H4": h4_data,
        "H6": h6_data,
        "H7": h7_data,
        "H5": h5_data,
        "H8": h8_data,
        "H9": h9_data,
        "H10": h10_data,
        "H11": h11_data,
        "H12": h12_data,
        "task_stratification": main_strat_data,
    }
    return md, payload


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return "inf" if value > 0 else "-inf" if value < 0 else "nan"
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Path to the completed or partial H20 run directory")
    parser.add_argument("--ref-run", type=Path, help="Optional reference formal H20 run directory (for H1/H2/H3 dense pairing)")
    parser.add_argument("--extra-ref-run", type=Path, action="append", default=[], help="Additional reference H20 run directories (e.g. H8 run when summarizing H9)")
    parser.add_argument("--out", type=Path, help="Output Markdown path (default: <run_dir>/paper_summary.md)")
    parser.add_argument("--json-out", type=Path, help="Optional JSON summary output path")
    parser.add_argument("--no-write", action="store_true", help="Do not write paper_summary.md inside run_dir")
    parser.add_argument("--no-psnr", action="store_true", help="Skip PIL/numpy pixel diff and PSNR/SSIM checks")
    parser.add_argument("--quiet", action="store_true", help="Do not print Markdown summary to stdout")
    args = parser.parse_args(argv)

    md, payload = summarize_run(
        args.run_dir,
        ref_run=args.ref_run,
        extra_ref_runs=args.extra_ref_run,
        enable_psnr=not args.no_psnr,
    )
    if not args.no_write:
        out_path = args.out or (args.run_dir / "paper_summary.md")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not args.quiet:
        print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
