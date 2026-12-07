# SPDX-License-Identifier: Apache-2.0
"""Score paired H20 image receipts with the study's frozen CPU quality metrics."""
from collections import defaultdict
import importlib.util
from pathlib import Path
from statistics import mean
import sys

from score_h20_v5 import online_quality_gate, read, sha, trajectory_difference


def load_scoring(evidence, cache_root):
    import torch

    torch.set_num_threads(8)
    analyzer = evidence / "baselines/analysis_v3/analyze.py"
    spec = importlib.util.spec_from_file_location("track_h_frozen_scorer", analyzer)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    online, tools = module.metric_modules()
    clip = online.FrozenCLIP(online.validate_frozen_metric())
    lpips = tools.FrozenLPIPS(*(Path(module.LPIPS_ASSET_PATHS[k]) for k in ("alex_weights", "linear_weights")))
    identity = dict(scorer_sha256=sha(analyzer), clip=clip.identity, lpips=lpips.identity)
    cache = module.ContentCache(cache_root, identity)
    return lambda rows: module.score_bound_records(rows, online, clip, lpips, cache), identity


def stage_inputs(assets, phase):
    directory = {"H1": "qwen", "H2": "flux", "H3": "longcat"}[phase]
    if phase == "H3":
        root = assets / directory
        data = read(root / "cohort.json")["cases"]
        return {case["case_tag"]: (root / case["input"], case["input_sha256"])
                for cases in data.values() for case in cases}
    output = {}
    for root in (assets / directory, assets / f"{directory}_independent6"):
        data = read(root / "bundle.json")["cases"]
        for cases in data.values():
            for case in cases:
                output[case["case_tag"]] = (root / "inputs" / case["input_filename"], case["prepared_sha256"])
    return output


def bind_artifact(root, relative, checksum):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or sha(path) != checksum:
        raise ValueError(f"image receipt binding differs: {path}")
    return {"path": str(path), "sha256": checksum}


def score_quality(run, assets, evidence, cache):
    scorer, identity = load_scoring(evidence, cache)
    output = {}
    for path in sorted(run.glob("H[123]/requests.json")):
        stage = path.parent
        requests = read(path)
        origins = stage_inputs(assets, stage.name)
        dense, serial = {}, {}
        for row in requests:
            key = (row["resolution"], row["split"], row["ratio"], row["source_id"], row["repetition"])
            if row["arm"] == "dense":
                dense[key] = row
            elif row["arm"] == "online_serial":
                serial[key] = row
        rows = []
        trace_pairs = {}
        for row in requests:
            key = (row["resolution"], row["split"], row["ratio"], row["source_id"], row["repetition"])
            if key not in dense:
                continue
            control = dense[key]
            image, digest = origins[row["case_tag"]]
            comparison = dict(
                **row,
                input=bind_artifact(assets, image, digest),
                output=bind_artifact(stage, row["png"], row["png_sha256"]),
                dense=bind_artifact(stage, control["png"], control["png_sha256"]),
                text={"text": row["instruction"], "field": "instruction", "role": "instruction_image_alignment"},
            )
            rows.append(comparison)
            if row["arm"] in ("online_kb", "online_pack", "online_pad64") and key in serial:
                control = serial[key]
                rows.append(comparison | {"arm": f"{row['arm']}_relative_to_serial",
                                         "dense": bind_artifact(stage, control["png"], control["png_sha256"])})
                a = read((stage / control["png"]).with_name("trace.json"))
                b = read((stage / row["png"]).with_name("trace.json"))
                trace_pairs[(*key, row["arm"])] = trajectory_difference(a["steps"], b["steps"])
        scored = scorer(rows)
        groups = defaultdict(list)
        for row in scored:
            groups[(row["resolution"], row["split"], row["ratio"], row["arm"])].append(row)
        comparisons, gates = [], []
        def key(row):
            return (row["resolution"], row["split"], row["ratio"], row["source_id"], row["repetition"])
        lookup = {(*key(row), row["arm"]): row for row in scored}
        for (side, split, ratio, arm), group in sorted(groups.items()):
            names = sorted(group[0]["metrics"])
            psnr = [row["quality"]["psnr"] for row in group if row["quality"]["psnr"] is not None]
            comparisons.append(dict(
                resolution=side, split=split, ratio=ratio, arm=arm, pairs=len(group),
                lpips_mean=mean(row["quality"]["lpips"] for row in group),
                ssim_mean=mean(row["quality"]["ssim"] for row in group),
                finite_psnr_mean=mean(psnr) if psnr else None,
                exact_images=sum(row["quality"]["pixel_identical"] for row in group),
                clip={name: mean(row["metrics"][name] for row in group) for name in names},
            ))
            if arm in ("online_kb", "online_pack", "online_pad64"):
                gate_rows = []
                for row in group:
                    cell = key(row)
                    serial_row = lookup.get((*cell, f"{arm}_relative_to_serial"))
                    gate_rows.append(dict(source_id=row["source_id"], lpips_dense=row["quality"]["lpips"],
                                          clip_online=row["metrics"]["text_alignment"],
                                          clip_dense=lookup[(*cell, "dense")]["metrics"]["text_alignment"],
                                          lpips_serial=serial_row["quality"]["lpips"] if serial_row else None))
                gate = online_quality_gate(gate_rows)
                gate.update(resolution=side, split=split, arm=arm,
                            trajectories=[dict(source_id=row["source_id"], repetition=row["repetition"],
                                               **trace_pairs[(*key(row), arm)])
                                          for row in group if (*key(row), arm) in trace_pairs])
                gates.append(gate)
        output[stage.name] = {"summaries": comparisons, "online_gates": gates, "records": scored}
    return {"metric_identity": identity, "stages": output}
