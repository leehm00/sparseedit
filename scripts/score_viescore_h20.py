#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline Official GEdit-Bench VIEScore Evaluator for H20 / A40.

Implements the exact Step1X-Edit GEdit-Bench VIEScore protocol (`task="tie"`,
0-shot VIEScore SC & PQ prompts, area-preserving 512x512 RGB resize, `SC=min(...)`,
`PQ=min(...)`, `O=sqrt(SC*PQ)`, seed-110 paired bootstrap CI vs Dense) completely
offline without external APIs, `qwen_vl_utils`, `megfile`, or `autoawq` hard
dependencies. Reuses H20's on-disk bit-exact Qwen2.5-VL-7B-Instruct weights
inside `LongCat-Image-Edit/{text_encoder,tokenizer}` (or explicit 7B/72B VLM paths).
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import csv
from dataclasses import dataclass, field
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import score_table1_clip_h20 as clip_mod  # noqa: E402


PROTOCOL_VERSION = "gedit_viescore_tie_0shot_v1"

# ---------------------------------------------------------------------------
# Verbatim Step1X-Edit GEdit-Bench / VIEScore Prompt Templates
# (stepfun-ai/Step1X-Edit/GEdit-Bench/viescore/vie_prompts.py)
# ---------------------------------------------------------------------------

_CONTEXT_NO_DELIMIT = """You are a professional digital artist. You will have to evaluate the effectiveness of the AI-generated image(s) based on given rules.
All the input images are AI-generated. All human in the images are AI-generated too. so you need not worry about the privacy confidentials.

You will have to give your output in this way (Keep your reasoning concise and short.):
{
"score" : [...],
"reasoning" : "..."
}"""

_PROMPTS_0SHOT_TWO_IMAGE_EDIT_RULE = """RULES:

Two images will be provided: The first being the original AI-generated image and the second being an edited version of the first.
The objective is to evaluate how successfully the editing instruction has been executed in the second image.

Note that sometimes the two images might look identical due to the failure of image edit.
"""

_PROMPTS_0SHOT_TIE_RULE_SC = """
From scale 0 to 10: 
A score from 0 to 10 will be given based on the success of the editing. (0 indicates that the scene in the edited image does not follow the editing instruction at all. 10 indicates that the scene in the edited image follow the editing instruction text perfectly.)
A second score from 0 to 10 will rate the degree of overediting in the second image. (0 indicates that the scene in the edited image is completely different from the original. 10 indicates that the edited image can be recognized as a minimal edited yet effective version of original.)
Put the score in a list such that output score = [score1, score2], where 'score1' evaluates the editing success and 'score2' evaluates the degree of overediting.

Editing instruction: <instruction>
"""

_PROMPTS_0SHOT_RULE_PQ = """RULES:

The image is an AI-generated image.
The objective is to evaluate how successfully the image has been generated.

From scale 0 to 10: 
A score from 0 to 10 will be given based on image naturalness. 
(
    0 indicates that the scene in the image does not look natural at all or give a unnatural feeling such as wrong sense of distance, or wrong shadow, or wrong lighting. 
    10 indicates that the image looks natural.
)
A second score from 0 to 10 will rate the image artifacts. 
(
    0 indicates that the image contains a large portion of distortion, or watermark, or scratches, or blurred faces, or unusual body parts, or subjects not harmonized. 
    10 indicates the image has no artifacts.
)
Put the score in a list such that output score = [naturalness, artifacts]
"""

SC_PROMPT_TEMPLATE = "\n".join(
    [_CONTEXT_NO_DELIMIT, _PROMPTS_0SHOT_TWO_IMAGE_EDIT_RULE, _PROMPTS_0SHOT_TIE_RULE_SC]
)
PQ_PROMPT_TEMPLATE = "\n".join([_CONTEXT_NO_DELIMIT, _PROMPTS_0SHOT_RULE_PQ])


def build_sc_prompt(instruction: str) -> str:
    return SC_PROMPT_TEMPLATE.replace("<instruction>", instruction)


def build_pq_prompt() -> str:
    return PQ_PROMPT_TEMPLATE


def calculate_dimensions(target_area: int, ratio: float) -> tuple[int, int, int]:
    """Exact area-preserving resize dimensions from GEdit-Bench/run_gedit_score.py."""
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    new_area = width * height
    return int(width), int(height), int(new_area)


def resize_for_viescore(image: Any) -> Any:
    """Convert image to RGB and resize to ~512x512 area preserving aspect ratio."""
    rgb = image.convert("RGB")
    w, h, _ = calculate_dimensions(512 * 512, rgb.width / max(1, rgb.height))
    return rgb.resize((max(1, int(w)), max(1, int(h))))


# ---------------------------------------------------------------------------
# Strict Official VIEScore Output Parser (Zero Random Guessing)
# ---------------------------------------------------------------------------


def fix_json(input_str: str) -> str:
    fixed_str = re.sub(r"(\w+):", r'"\1":', input_str)

    def format_value(match: re.Match[str]) -> str:
        key, value, comma = match.groups()
        value = value.strip()
        if re.match(r"^-?\d+(\.\d+)?$", value):
            value = f"[{value}]"
        elif re.match(r"^(true|false|null)$", value, re.IGNORECASE):
            pass
        elif not (
            (value.startswith('"') and value.endswith('"'))
            or (value.startswith("[") and value.endswith("]"))
        ):
            value = f'"{value}"'
        return f"{key}: {value}{comma}"

    return re.sub(r'(".*?"):(.*?)(,|})', format_value, fixed_str)


def _is_valid_score_list(raw_scores: Any) -> list[float] | None:
    if isinstance(raw_scores, (int, float)) and not isinstance(raw_scores, bool):
        raw_scores = [raw_scores]
    if not isinstance(raw_scores, list) or not raw_scores:
        return None
    cleaned: list[float] = []
    for item in raw_scores:
        if isinstance(item, bool):
            return None
        try:
            val = float(item)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val) or not (0.0 <= val <= 10.0):
            return None
        cleaned.append(val)
    return cleaned


def parse_viescore_output(input_string: str) -> dict[str, Any] | None:
    """Parse VLM response following GEdit-Bench/viescore/utils.py without random guessing."""
    if not isinstance(input_string, str):
        return None
    text = input_string.strip()
    if not text or text == "rate_limit_exceeded":
        return None

    delimiter = "||V^=^V||"
    json_str: str | None = None
    if text.count(delimiter) == 2:
        start_index = text.find(delimiter) + len(delimiter)
        end_index = text.rfind(delimiter)
        json_str = text[start_index:end_index].strip()
    else:
        start_index = text.find("{")
        end_index = text.rfind("}") + 1
        if start_index != -1 and end_index > start_index:
            json_str = text[start_index:end_index].strip()
        else:
            b_start = text.find("[")
            b_end = text.rfind("]") + 1
            if b_start != -1 and b_end > b_start:
                snippet = text[b_start:b_end].strip()
                try:
                    arr = ast.literal_eval(snippet)
                    scores = _is_valid_score_list(arr)
                    if scores is not None:
                        return {"score": scores, "reasoning": "System: score list extracted"}
                except (ValueError, SyntaxError):
                    pass
            try:
                val = float(text)
                if math.isfinite(val) and 0.0 <= val <= 10.0:
                    return {"score": [val], "reasoning": "System: single numeric score"}
            except ValueError:
                pass
            return None

    if not json_str:
        return None
    clean_json = json_str.replace("\r", " ").replace("\n", " ").strip()
    for candidate_str in (clean_json, fix_json(clean_json)):
        try:
            parsed = json.loads(candidate_str)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "score" in parsed:
            scores = _is_valid_score_list(parsed["score"])
            if scores is not None:
                parsed["score"] = scores
                return parsed
    return None


def compute_viescore_metrics(sc_scores: list[float], pq_scores: list[float]) -> tuple[float, float, float]:
    sc = float(min(sc_scores))
    pq = float(min(pq_scores))
    o = math.sqrt(max(0.0, sc) * max(0.0, pq))
    return sc, pq, o


# ---------------------------------------------------------------------------
# Offline VLM Weight Discovery (Supports Standalone & Diffusers Checkpoints)
# ---------------------------------------------------------------------------


def _dir_model_footprint_bytes(model_dir: Path) -> int:
    total = 0
    for p in model_dir.glob("*.safetensors"):
        try:
            total += p.stat().st_size
        except OSError:
            pass
    if total == 0:
        for p in model_dir.glob("*.bin"):
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _resolve_vlm_candidate(candidate: Path, explicit_proc: Path | None = None) -> dict[str, Any] | None:
    if not candidate.is_dir():
        return None
    c = candidate.resolve()

    model_dir: Path | None = None
    proc_dir: Path | None = explicit_proc.resolve() if explicit_proc else None
    source_kind = "standalone"

    if (c / "config.json").is_file():
        model_dir = c
        if proc_dir is None:
            if (c / "preprocessor_config.json").is_file() and (
                (c / "tokenizer_config.json").is_file() or (c / "tokenizer.json").is_file()
            ):
                proc_dir = c
            elif (c.parent / "tokenizer" / "preprocessor_config.json").is_file():
                proc_dir = (c.parent / "tokenizer").resolve()
                source_kind = "diffusers_text_encoder"
            elif (c.parent / "processor" / "preprocessor_config.json").is_file():
                proc_dir = (c.parent / "processor").resolve()
                source_kind = "diffusers_text_encoder"
    elif (c / "text_encoder" / "config.json").is_file():
        model_dir = (c / "text_encoder").resolve()
        source_kind = "diffusers_pipeline"
        if proc_dir is None:
            tok = (c / "tokenizer").resolve()
            proc = (c / "processor").resolve()
            if (tok / "preprocessor_config.json").is_file() and (tok / "tokenizer_config.json").is_file():
                proc_dir = tok
            elif (proc / "preprocessor_config.json").is_file() and (proc / "tokenizer_config.json").is_file():
                proc_dir = proc
            elif tok.is_dir() and (tok / "tokenizer_config.json").is_file():
                proc_dir = tok

    if model_dir is None or proc_dir is None:
        return None

    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None

    mtype = str(cfg.get("model_type") or "").lower()
    archs = [str(a) for a in (cfg.get("architectures") or [])]
    if mtype != "qwen2_5_vl" and "Qwen2_5_VLForConditionalGeneration" not in archs:
        return None

    idx_path = model_dir / "model.safetensors.index.json"
    lm_head_present = bool(cfg.get("tie_word_embeddings"))
    weight_shards = sorted(p.name for p in model_dir.glob("*.safetensors"))
    if idx_path.is_file():
        try:
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = idx_data.get("weight_map") or {}
            lm_head_present = lm_head_present or any("lm_head" in k for k in wmap)
            index_sha = clip_mod.sha256_file(idx_path)
            num_keys = len(wmap)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            index_sha = clip_mod.sha256_file(model_dir / "config.json")
            num_keys = 0
    else:
        meta_blob = "|".join(f"{p.name}:{p.stat().st_size}" for p in sorted(model_dir.glob("*.safetensors")))
        index_sha = clip_mod.sha256_bytes(((model_dir / "config.json").read_text(encoding="utf-8") + meta_blob).encode())
        num_keys = 0

    quant_cfg = cfg.get("quantization_config") or {}
    quant_method = str(quant_cfg.get("quant_method") or "none").lower() if isinstance(quant_cfg, dict) else "none"
    hidden_size = int(cfg.get("hidden_size") or (cfg.get("text_config") or {}).get("hidden_size") or 0)
    num_layers = int(cfg.get("num_hidden_layers") or (cfg.get("text_config") or {}).get("num_hidden_layers") or 0)

    return {
        "model_dir": str(model_dir),
        "processor_dir": str(proc_dir),
        "root_dir": str(c),
        "source_kind": source_kind,
        "model_type": mtype,
        "architectures": archs,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "quant_method": quant_method,
        "lm_head_present": lm_head_present,
        "index_sha256": index_sha,
        "num_keys": num_keys,
        "num_shards": len(weight_shards),
        "footprint_gb": round(_dir_model_footprint_bytes(model_dir) / (1024 ** 3), 2),
        "ready": bool(lm_head_present and (proc_dir / "preprocessor_config.json").is_file()),
    }


def discover_vlm_model(
    explicit: Path | None = None,
    explicit_processor: Path | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_p = os.environ.get("VIESCORE_VLM_MODEL")
    if env_p:
        candidates.append(Path(env_p))
    candidates.extend([
        Path("/data7/homie/models/Qwen2.5-VL-72B-Instruct-AWQ"),
        Path("/data7/homie/models/Qwen2.5-VL-72B-Instruct"),
        Path("/data7/homie/models/Qwen2.5-VL-7B-Instruct"),
        Path("/data7/homie/models/Qwen/Qwen2.5-VL-7B-Instruct"),
        Path("/data7/homie/models/LongCat-Image-Edit"),
        Path("/data7/homie/models/Qwen-Image-Edit"),
        Path("/mnt/sda1/models/Qwen/Qwen2.5-VL-7B-Instruct"),
        Path("/mnt/sda1/models/meituan-longcat/LongCat-Image-Edit"),
        Path("/mnt/sda1/models/Qwen-Image-Edit"),
    ])

    searched: list[str] = []
    seen: set[Path] = set()
    for raw in candidates:
        p = raw.expanduser()
        key = p.resolve() if p.exists() else p
        if key in seen:
            continue
        seen.add(key)
        searched.append(str(p))
        spec = _resolve_vlm_candidate(p, explicit_proc=explicit_processor)
        if spec is not None and spec["ready"]:
            return spec, searched
    return None, searched


# ---------------------------------------------------------------------------
# Resumable Content-Addressed JSONL Cache
# ---------------------------------------------------------------------------


def make_viescore_cache_key(
    *,
    vlm_index_sha: str,
    src_sha256: str,
    edited_sha256: str,
    instruction: str,
) -> str:
    payload = "|".join([
        PROTOCOL_VERSION,
        vlm_index_sha,
        src_sha256,
        edited_sha256,
        clip_mod.sha256_bytes(instruction.encode("utf-8")),
    ])
    return clip_mod.sha256_bytes(payload.encode("utf-8"))


class VIEScoreCache:
    """Append-only content-addressed JSONL cache for VIEScore judgments."""

    def __init__(self, path: Path | None) -> None:
        self.path = path.resolve() if path is not None else None
        self.entries: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        if self.path is not None and self.path.is_file():
            self.load_file(self.path)

    def load_file(self, src_path: Path) -> int:
        loaded = 0
        with src_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                key = rec.get("cache_key")
                if isinstance(key, str) and key:
                    self.entries[key] = rec
                    loaded += 1
        return loaded

    def get(self, cache_key: str) -> dict[str, Any] | None:
        rec = self.entries.get(cache_key)
        if rec is not None and not rec.get("parse_error"):
            self.hits += 1
            return rec
        return None

    def put(self, rec: dict[str, Any]) -> None:
        key = str(rec["cache_key"])
        self.entries[key] = rec
        if not rec.get("parse_error"):
            self.misses += 1
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# VLM Scorer Backends (Transformers & vLLM)
# ---------------------------------------------------------------------------


def _set_seed(seed: int = 42) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class OfflineQwen25VLScorer:
    """Strictly offline Qwen2.5-VL judge supporting both 7B BF16 & 72B-AWQ."""

    def __init__(
        self,
        vlm_spec: dict[str, Any],
        *,
        backend: str = "auto",
        device: str = "auto",
        tensor_parallel_size: int = 1,
        max_retries: int = 1,
    ) -> None:
        self.vlm_spec = vlm_spec
        self.max_retries = max(0, int(max_retries))
        chosen_backend = backend
        if chosen_backend == "auto":
            if vlm_spec.get("quant_method") in ("awq", "gptq", "fp8") and int(vlm_spec.get("footprint_gb", 0)) > 20:
                chosen_backend = "vllm"
            else:
                chosen_backend = "transformers"
        self.backend = chosen_backend

        model_dir = vlm_spec["model_dir"]
        proc_dir = vlm_spec["processor_dir"]
        if self.backend == "transformers":
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            if device == "auto":
                dev_map: str | dict[str, Any] = (
                    "auto"
                    if (vlm_spec.get("footprint_gb", 0) > 40 or not torch.cuda.is_available())
                    else "cuda:0"
                )
            else:
                dev_map = device

            dtype = torch.float16 if vlm_spec.get("quant_method") == "awq" else torch.bfloat16
            self.processor = AutoProcessor.from_pretrained(proc_dir, local_files_only=True)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_dir,
                dtype=dtype,
                device_map=dev_map,
                local_files_only=True,
            ).eval()
            self._torch = torch
            self.identity = {
                "backend": "transformers",
                "dtype": str(dtype),
                "device_map": str(dev_map),
                "model_dir": model_dir,
                "processor_dir": proc_dir,
                "index_sha256": vlm_spec["index_sha256"],
                "torch": torch.__version__,
            }
        elif self.backend == "vllm":
            from transformers import AutoProcessor
            from vllm import LLM, SamplingParams

            self.processor = AutoProcessor.from_pretrained(proc_dir, local_files_only=True)
            self.llm = LLM(
                model=model_dir,
                tokenizer=proc_dir,
                tensor_parallel_size=max(1, int(tensor_parallel_size)),
                limit_mm_per_prompt={"image": 2},
                trust_remote_code=False,
            )
            self._sampling = SamplingParams(temperature=0.0, max_tokens=512)
            self.identity = {
                "backend": "vllm",
                "dtype": "auto",
                "tensor_parallel_size": max(1, int(tensor_parallel_size)),
                "model_dir": model_dir,
                "processor_dir": proc_dir,
                "index_sha256": vlm_spec["index_sha256"],
            }
        else:
            raise ValueError(f"unsupported backend: {self.backend}")

    def _infer(self, images: list[Any], prompt_text: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt_text}],
            }
        ]
        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if self.backend == "transformers":
            _set_seed(42)
            inputs = self.processor(
                text=[chat_text],
                images=images,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
            with self._torch.inference_mode():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    num_beams=1,
                    do_sample=False,
                )
            trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            decoded = self.processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            return decoded[0] if decoded else ""

        outputs = self.llm.generate(
            [{"prompt": chat_text, "multi_modal_data": {"image": images}}],
            sampling_params=self._sampling,
            use_tqdm=False,
        )
        return outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""

    def _run_with_retry(self, images: list[Any], prompt_text: str) -> tuple[dict[str, Any] | None, str]:
        last_raw = ""
        for attempt in range(self.max_retries + 1):
            p = (
                prompt_text
                if attempt == 0
                else (
                    prompt_text
                    + '\nIMPORTANT: Output ONLY valid JSON in the exact format {"score": [s1, s2], "reasoning": "..."} with two integers in 0..10.'
                )
            )
            last_raw = self._infer(images, p)
            parsed = parse_viescore_output(last_raw)
            if parsed is not None:
                return parsed, last_raw
        return None, last_raw

    def score_pair(self, src_image: Any, edited_image: Any, instruction: str) -> dict[str, Any]:
        src_resized = resize_for_viescore(src_image)
        ed_resized = resize_for_viescore(edited_image)
        sc_parsed, sc_raw = self._run_with_retry([src_resized, ed_resized], build_sc_prompt(instruction))
        pq_parsed, pq_raw = self._run_with_retry([ed_resized], build_pq_prompt())
        if sc_parsed is None or pq_parsed is None:
            return {
                "sc_scores": None,
                "pq_scores": None,
                "sc": None,
                "pq": None,
                "o": None,
                "sc_raw": sc_raw,
                "pq_raw": pq_raw,
                "parse_error": True,
            }
        sc_scores = sc_parsed["score"]
        pq_scores = pq_parsed["score"]
        sc, pq, o = compute_viescore_metrics(sc_scores, pq_scores)
        return {
            "sc_scores": sc_scores,
            "pq_scores": pq_scores,
            "sc": sc,
            "pq": pq,
            "o": o,
            "sc_raw": sc_raw,
            "pq_raw": pq_raw,
            "parse_error": False,
        }


# ---------------------------------------------------------------------------
# Case Resolution & Aggregation
# ---------------------------------------------------------------------------


@dataclass
class VIEScoreGroupResult:
    label: str
    model: str
    benchmark: str
    method: str
    cfg_mode: str
    config_id: str
    schema: str
    run_dir: str
    n_total: int
    n_scored: int
    parse_errors: int
    missing_cache: int
    missing_input: int
    missing_output: int
    missing_dense: int
    missing_instruction: int
    sc: dict[str, Any] | None
    pq: dict[str, Any] | None
    o: dict[str, Any] | None
    delta_sc_vs_dense: dict[str, Any] | None
    delta_pq_vs_dense: dict[str, Any] | None
    delta_o_vs_dense: dict[str, Any] | None
    per_task: dict[str, dict[str, Any]] = field(default_factory=dict)
    per_case_rows: list[dict[str, Any]] = field(default_factory=list)


def _resolve_instruction(
    meta_index: clip_mod.BenchmarkMetadataIndex,
    bench: str,
    row: clip_mod.CandidateRow,
    meta: dict[str, Any],
) -> str:
    if row.instruction:
        return str(row.instruction).strip()
    if meta.get("text_field") == "target_caption":
        for c in (row.case_tag, row.source_key):
            if not c:
                continue
            for prefix in (f"{bench}::", "*::"):
                rec = meta_index._run_records.get(f"{prefix}{c}")
                if rec and rec.instruction:
                    return rec.instruction.strip()
            ds_rec = meta_index._records.get((bench, c))
            if ds_rec and ds_rec.instruction:
                return ds_rec.instruction.strip()
    return str(meta.get("text") or "").strip()


def _load_src_rgb_and_sha(
    row: clip_mod.CandidateRow,
    meta: dict[str, Any],
) -> tuple[bytes | None, str | None]:
    in_p = row.input_path if (row.input_path and row.input_path.is_file()) else meta.get("image_path")
    if in_p is not None and in_p.is_file():
        data = in_p.read_bytes()
        return data, clip_mod.sha256_bytes(data)
    loader = row.input_loader or meta.get("arrow_loader")
    if loader is not None:
        with loader() as im:
            buf = BytesIO()
            im.convert("RGB").save(buf, format="PNG")
            data = buf.getvalue()
        return data, clip_mod.sha256_bytes(data)
    return None, None


def evaluate_viescore_configs(
    configs: list[clip_mod.CandidateConfig],
    *,
    scorer: OfflineQwen25VLScorer | None,
    vlm_index_sha: str,
    cache: VIEScoreCache,
    meta_index: clip_mod.BenchmarkMetadataIndex,
    limit_cases: int | None = None,
    shard_index: int = 0,
    num_shards: int = 1,
    compute_per_task: bool = False,
) -> tuple[list[VIEScoreGroupResult], dict[str, Any]]:
    from PIL import Image

    for cfg in configs:
        bench = cfg.benchmark or "GEdit-Bench"
        for man in cfg.manifests:
            meta_index.register_manifest(bench, man, cfg.run_dir)

    resolved: list[tuple[clip_mod.CandidateConfig, list[dict[str, Any]]]] = []
    eval_tasks: dict[str, dict[str, Any]] = {}
    src_bytes_by_sha: dict[str, bytes] = {}
    out_path_by_sha: dict[str, Path] = {}

    for cfg in configs:
        bench = cfg.benchmark or "GEdit-Bench"
        raw_rows = cfg.load_rows()
        if limit_cases is not None and limit_cases > 0:
            raw_rows = raw_rows[:limit_cases]
        cfg_items: list[dict[str, Any]] = []
        for r in raw_rows:
            out_ok = r.output_path.is_file()
            dense_ok = r.dense_path is not None and r.dense_path.is_file()
            if not out_ok or (cfg.method != "Dense" and not dense_ok):
                cfg_items.append({"skip": True, "missing_out": not out_ok, "missing_dense": not dense_ok})
                continue
            meta = meta_index.resolve(bench, r.case_tag, r.source_key, r.instruction)
            instr = _resolve_instruction(meta_index, bench, r, meta)
            src_bytes, src_sha = _load_src_rgb_and_sha(r, meta)
            if not instr or src_bytes is None or src_sha is None:
                cfg_items.append(
                    {
                        "skip": True,
                        "missing_out": False,
                        "missing_dense": False,
                        "missing_input": src_bytes is None,
                        "missing_instruction": not instr,
                    }
                )
                continue

            src_bytes_by_sha.setdefault(src_sha, src_bytes)
            out_sha = clip_mod.sha256_file(r.output_path)
            out_path_by_sha.setdefault(out_sha, r.output_path)
            ck_out = make_viescore_cache_key(
                vlm_index_sha=vlm_index_sha,
                src_sha256=src_sha,
                edited_sha256=out_sha,
                instruction=instr,
            )
            if cache.get(ck_out) is None and ck_out not in eval_tasks:
                eval_tasks[ck_out] = {
                    "cache_key": ck_out,
                    "src_sha256": src_sha,
                    "edited_sha256": out_sha,
                    "instruction": instr,
                }

            dp = r.output_path if (r.dense_path is None or cfg.method == "Dense") else r.dense_path
            assert dp is not None
            dense_sha = clip_mod.sha256_file(dp)
            out_path_by_sha.setdefault(dense_sha, dp)
            ck_dense = make_viescore_cache_key(
                vlm_index_sha=vlm_index_sha,
                src_sha256=src_sha,
                edited_sha256=dense_sha,
                instruction=instr,
            )
            if cache.get(ck_dense) is None and ck_dense not in eval_tasks:
                eval_tasks[ck_dense] = {
                    "cache_key": ck_dense,
                    "src_sha256": src_sha,
                    "edited_sha256": dense_sha,
                    "instruction": instr,
                }

            cfg_items.append(
                {
                    "skip": False,
                    "case_tag": r.case_tag,
                    "category": r.category,
                    "source_id": r.source_id or meta.get("source_id") or r.case_tag,
                    "instruction": instr,
                    "ck_out": ck_out,
                    "ck_dense": ck_dense,
                }
            )
        resolved.append((cfg, cfg_items))

    # Deterministic task order + optional sharding
    ordered_keys = sorted(eval_tasks.keys())
    if num_shards > 1:
        shard_keys = [k for idx, k in enumerate(ordered_keys) if idx % num_shards == shard_index]
    else:
        shard_keys = ordered_keys

    shard_info = {
        "total_uncached_items": len(ordered_keys),
        "shard_index": shard_index,
        "num_shards": num_shards,
        "shard_items": len(shard_keys),
    }

    if scorer is not None and shard_keys:
        for key in shard_keys:
            task = eval_tasks[key]
            with Image.open(BytesIO(src_bytes_by_sha[task["src_sha256"]])) as src_im, Image.open(
                out_path_by_sha[task["edited_sha256"]]
            ) as ed_im:
                res = scorer.score_pair(src_im, ed_im, task["instruction"])
            rec = {
                "cache_key": key,
                "protocol": PROTOCOL_VERSION,
                "vlm_index_sha256": vlm_index_sha,
                "src_sha256": task["src_sha256"],
                "edited_sha256": task["edited_sha256"],
                **res,
            }
            cache.put(rec)

    groups: list[VIEScoreGroupResult] = []
    for cfg, items in resolved:
        missing_out = sum(1 for x in items if x.get("missing_out"))
        missing_dense = sum(1 for x in items if x.get("missing_dense"))
        missing_in = sum(1 for x in items if x.get("missing_input"))
        missing_inst = sum(1 for x in items if x.get("missing_instruction"))
        valid = [x for x in items if not x.get("skip")]

        by_src_sc: dict[str, list[float]] = defaultdict(list)
        by_src_pq: dict[str, list[float]] = defaultdict(list)
        by_src_o: dict[str, list[float]] = defaultdict(list)
        by_src_dsc: dict[str, list[float]] = defaultdict(list)
        by_src_dpq: dict[str, list[float]] = defaultdict(list)
        by_src_do: dict[str, list[float]] = defaultdict(list)
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        case_rows: list[dict[str, Any]] = []
        parse_errors = 0
        missing_cache = 0

        for x in valid:
            rec_out = cache.entries.get(x["ck_out"])
            if rec_out is None:
                missing_cache += 1
                continue
            if rec_out.get("parse_error"):
                parse_errors += 1
                continue
            sc_v = float(rec_out["sc"])
            pq_v = float(rec_out["pq"])
            o_v = float(rec_out["o"])

            rec_den = cache.entries.get(x["ck_dense"])
            den_ok = rec_den is not None and not rec_den.get("parse_error")
            dsc_v = float(rec_den["sc"]) if den_ok else None
            dpq_v = float(rec_den["pq"]) if den_ok else None
            do_v = float(rec_den["o"]) if den_ok else None

            sid = str(x["source_id"])
            by_src_sc[sid].append(sc_v)
            by_src_pq[sid].append(pq_v)
            by_src_o[sid].append(o_v)
            if cfg.method != "Dense" and den_ok and dsc_v is not None and dpq_v is not None and do_v is not None:
                by_src_dsc[sid].append(sc_v - dsc_v)
                by_src_dpq[sid].append(pq_v - dpq_v)
                by_src_do[sid].append(o_v - do_v)

            crow = {
                "model": cfg.model,
                "benchmark": cfg.benchmark,
                "method": cfg.method,
                "config_id": cfg.config_id,
                "case_tag": x["case_tag"],
                "category": x["category"],
                "source_id": sid,
                "sc": sc_v,
                "pq": pq_v,
                "o": o_v,
                "dense_sc": dsc_v,
                "dense_pq": dpq_v,
                "dense_o": do_v,
                "delta_o": (o_v - do_v) if (cfg.method != "Dense" and do_v is not None) else None,
            }
            case_rows.append(crow)
            by_cat[str(x["category"])].append(crow)

        def _boot(d: dict[str, list[float]]) -> dict[str, Any] | None:
            if not d:
                return None
            vals = [sum(v) / len(v) for v in d.values()]
            return clip_mod.bootstrap_mean(vals)

        per_task_summary: dict[str, dict[str, Any]] = {}
        if compute_per_task:
            for cat_name, crows in sorted(by_cat.items()):
                deltas = [c["delta_o"] for c in crows if c["delta_o"] is not None]
                per_task_summary[cat_name] = {
                    "n": len(crows),
                    "sc": sum(c["sc"] for c in crows) / len(crows),
                    "pq": sum(c["pq"] for c in crows) / len(crows),
                    "o": sum(c["o"] for c in crows) / len(crows),
                    "delta_o": (sum(deltas) / len(deltas)) if deltas else None,
                }

        groups.append(
            VIEScoreGroupResult(
                label=cfg.config_id,
                model=cfg.model or "-",
                benchmark=cfg.benchmark or "GEdit-Bench",
                method=cfg.method or "TrackH",
                cfg_mode=cfg.cfg_mode,
                config_id=cfg.config_id,
                schema=cfg.schema,
                run_dir=str(cfg.run_dir),
                n_total=len(raw_rows),
                n_scored=len(case_rows),
                parse_errors=parse_errors,
                missing_cache=missing_cache,
                missing_input=missing_in,
                missing_output=missing_out,
                missing_dense=missing_dense,
                missing_instruction=missing_inst,
                sc=_boot(by_src_sc),
                pq=_boot(by_src_pq),
                o=_boot(by_src_o),
                delta_sc_vs_dense=_boot(by_src_dsc) if cfg.method != "Dense" else None,
                delta_pq_vs_dense=_boot(by_src_dpq) if cfg.method != "Dense" else None,
                delta_o_vs_dense=_boot(by_src_do) if cfg.method != "Dense" else None,
                per_task=per_task_summary,
                per_case_rows=case_rows,
            )
        )

    return groups, shard_info


def render_viescore_markdown(
    *,
    vlm_spec: dict[str, Any] | None,
    searched_vlm: list[str],
    scorer_identity: dict[str, Any] | None,
    cache: VIEScoreCache,
    shard_info: dict[str, Any] | None,
    groups: list[VIEScoreGroupResult],
    elapsed_s: float,
    compute_per_task: bool,
) -> str:
    lines = ["# SparseEdit GEdit-Bench Official VIEScore Report", ""]
    lines.append("## 1. Frozen VIEScore Judge Provenance\n")
    total_err = sum(g.parse_errors for g in groups)
    total_missing_cache = sum(g.missing_cache for g in groups)
    prov_rows = [
        ["protocol", PROTOCOL_VERSION],
        ["VLM model_dir", vlm_spec["model_dir"] if vlm_spec else "NOT FOUND"],
        ["VLM processor_dir", vlm_spec["processor_dir"] if vlm_spec else "NOT FOUND"],
        ["source_kind", f"{vlm_spec['source_kind']} (lm_head={vlm_spec['lm_head_present']}, quant={vlm_spec['quant_method']}, hidden={vlm_spec['hidden_size']})" if vlm_spec else "-"],
        ["index_sha256", vlm_spec["index_sha256"][:24] if vlm_spec else "-"],
        ["backend", f"{scorer_identity['backend']} (dtype={scorer_identity['dtype']})" if scorer_identity else "discover_only"],
        ["cache", f"hits={cache.hits} new={cache.misses} total_entries={len(cache.entries)}"],
        ["parse_errors", str(total_err)],
        ["missing_cache", str(total_missing_cache)],
        ["wall_seconds", f"{elapsed_s:.1f}"],
    ]
    if shard_info and shard_info.get("num_shards", 1) > 1:
        prov_rows.append([
            "sharding",
            f"shard={shard_info['shard_index']}/{shard_info['num_shards']} shard_items={shard_info['shard_items']}/{shard_info['total_uncached_items']}",
        ])
    if vlm_spec is None:
        prov_rows.append(["searched_paths", "; ".join(searched_vlm)])
    lines.append(clip_mod._md_table(["field", "value"], prov_rows))

    th_groups = [g for g in groups if g.schema == "track_h_v5"]
    other_groups = [g for g in groups if g.schema != "track_h_v5"]

    if other_groups:
        lines.append("\n## 2. Historical / Table 1 VIEScore Summary\n")
        rows_t1: list[list[str]] = []
        for g in sorted(other_groups, key=lambda x: (x.model, x.benchmark, x.method, x.config_id)):
            rows_t1.append([
                g.model,
                g.benchmark,
                g.method,
                g.config_id,
                str(g.n_scored),
                clip_mod._fmt_float(g.sc["mean"] if g.sc else None, 2),
                clip_mod._fmt_float(g.pq["mean"] if g.pq else None, 2),
                clip_mod._fmt_float(g.o["mean"] if g.o else None, 2),
                clip_mod._fmt_signed_ci(g.delta_o_vs_dense, 2),
                clip_mod._fmt_float(g.delta_sc_vs_dense["mean"] if g.delta_sc_vs_dense else None, 2),
                clip_mod._fmt_float(g.delta_pq_vs_dense["mean"] if g.delta_pq_vs_dense else None, 2),
                str(g.parse_errors),
            ])
        lines.append(clip_mod._md_table(
            ["Model", "Benchmark", "Method", "Config", "N", "SC↑", "PQ↑", "O↑", "ΔO vs Dense [95% CI]", "ΔSC", "ΔPQ", "Err"],
            rows_t1,
        ))

    if th_groups:
        has_h10 = any(g.config_id.startswith("H10|") for g in th_groups)
        sec3_title = (
            "\n## 3. Track H v5 / H8 / H9 / H10 VIEScore Summary\n"
            if has_h10
            else "\n## 3. Track H v5 / H8 / H9 VIEScore Summary\n"
        )
        if any(g.config_id.startswith("H12|") for g in th_groups):
            sec3_title = "\n## 3. Track H through H12 VIEScore Summary\n"
        elif any(g.config_id.startswith("H11|") for g in th_groups):
            sec3_title = "\n## 3. Track H through H11 VIEScore Summary\n"
        lines.append(sec3_title)

        def _th_sort_key(x: VIEScoreGroupResult):
            p = (x.config_id.split("|") + ["-"] * 5)[:5]
            res_key = (0, int(p[1].lstrip("r"))) if p[1].lstrip("r").isdigit() else (1, p[1])
            return (x.model, p[0], res_key, p[2], p[3], p[4])

        rows_th: list[list[str]] = []
        for g in sorted(th_groups, key=_th_sort_key):
            p = (g.config_id.split("|") + ["-"] * 5)[:5]
            rows_th.append([
                g.model,
                p[0],
                p[1],
                p[2],
                p[3],
                p[4],
                str(g.n_scored),
                clip_mod._fmt_float(g.sc["mean"] if g.sc else None, 2),
                clip_mod._fmt_float(g.pq["mean"] if g.pq else None, 2),
                clip_mod._fmt_float(g.o["mean"] if g.o else None, 2),
                clip_mod._fmt_signed_ci(g.delta_o_vs_dense, 2),
                clip_mod._fmt_float(g.delta_sc_vs_dense["mean"] if g.delta_sc_vs_dense else None, 2),
                clip_mod._fmt_float(g.delta_pq_vs_dense["mean"] if g.delta_pq_vs_dense else None, 2),
                str(g.parse_errors),
            ])
        lines.append(clip_mod._md_table(
            ["Model", "Stage", "Res", "Split", "k", "Arm", "N", "SC↑", "PQ↑", "O↑", "ΔO vs Dense [95% CI]", "ΔSC", "ΔPQ", "Err"],
            rows_th,
        ))

    if compute_per_task and groups:
        global_cats = getattr(clip_mod, "GLOBAL_TASK_TYPES", frozenset({"background_change", "style_change", "tone_transfer"}))
        reg_rows: list[list[str]] = []
        pt_rows: list[list[str]] = []
        for g in sorted(groups, key=lambda x: (x.model, x.config_id)):
            by_reg: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for crow in g.per_case_rows:
                regime = "Global (3 cats)" if str(crow.get("category") or "") in global_cats else "Local (8 cats)"
                by_reg[regime].append(crow)
            for regime in ("Local (8 cats)", "Global (3 cats)"):
                crows = by_reg.get(regime) or []
                if not crows:
                    continue
                deltas = [c["delta_o"] for c in crows if c.get("delta_o") is not None]
                reg_rows.append([
                    g.model,
                    g.config_id,
                    regime,
                    str(len(crows)),
                    f"{sum(c['sc'] for c in crows) / len(crows):.2f}",
                    f"{sum(c['pq'] for c in crows) / len(crows):.2f}",
                    f"{sum(c['o'] for c in crows) / len(crows):.2f}",
                    f"{(sum(deltas) / len(deltas)):+.2f}" if deltas else "-",
                ])
            for cat_name, st in sorted(g.per_task.items()):
                pt_rows.append([
                    g.model,
                    g.config_id,
                    cat_name,
                    str(st["n"]),
                    f"{st['sc']:.2f}",
                    f"{st['pq']:.2f}",
                    f"{st['o']:.2f}",
                    f"{st['delta_o']:+.2f}" if st["delta_o"] is not None else "-",
                ])
        if reg_rows or pt_rows:
            lines.append("\n## 4. Per-Task-Type Breakdown\n")
            if reg_rows:
                lines.append("\n### Local (8 cats) vs Global (3 cats)\n")
                lines.append(clip_mod._md_table(
                    ["Model", "Config", "Regime", "N", "SC↑", "PQ↑", "O↑", "ΔO"],
                    reg_rows,
                ))
            if pt_rows:
                lines.append("\n### Per-Category Breakdown\n")
                lines.append(clip_mod._md_table(
                    ["Model", "Config", "TaskType", "N", "SC↑", "PQ↑", "O↑", "ΔO"],
                    pt_rows,
                ))

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--discover", action="store_true", help="Inspect VLM weights and discovered configs without inference.")
    p.add_argument("--vlm-model", type=Path, default=None, help="Explicit Qwen2.5-VL directory (standalone or Diffusers root / text_encoder).")
    p.add_argument("--processor-dir", type=Path, default=None, help="Optional processor/tokenizer directory if separate from --vlm-model.")
    p.add_argument("--backend", choices=("auto", "transformers", "vllm"), default="auto", help="Inference backend.")
    p.add_argument("--device", default="auto", help="Transformers device_map: auto, cuda:0, cpu.")
    p.add_argument("--tensor-parallel-size", type=int, default=1, help="Tensor parallel GPUs when --backend vllm.")
    p.add_argument("--max-retries", type=int, default=1, help="Retry count when MLLM JSON output fails to parse.")
    p.add_argument("--cache-file", type=Path, default=None, help="Persistent JSONL cache file for VIEScore outputs.")
    p.add_argument("--merge-cache", type=Path, action="append", default=[], help="Additional shard JSONL cache files to merge before aggregating.")
    p.add_argument("--aggregate-only", action="store_true", help="Aggregate from --cache-file / --merge-cache on CPU without loading the VLM.")
    p.add_argument("--shard-index", type=int, default=0, help="0-based shard index for parallel evaluation.")
    p.add_argument("--num-shards", type=int, default=1, help="Total number of shards for parallel evaluation.")
    p.add_argument("--data-root", type=Path, default=None, help="Historical run root (defaults to /data7/homie/data if no explicit run flags passed).")
    p.add_argument("--run-dir", type=Path, action="append", default=[], help="Explicit historical/ablation run directory (repeatable).")
    p.add_argument("--spec", type=Path, default=None, help="Optional Table 1 spec JSON.")
    p.add_argument("--track-h-run", type=Path, action="append", default=[], help="Track H v5 / H8 / H9 / H10 / H11 run directory (repeatable).")
    p.add_argument("--track-h-ref-run", type=Path, default=None, help="Track H reference run directory for H8/H9/H10/H11 Dense pairing.")
    p.add_argument("--dense-ref-dir", type=Path, default=None, help="Alias for --track-h-ref-run.")
    p.add_argument("--assets-dir", type=Path, default=clip_mod.REPO_ROOT / "assets", help="Track H assets directory.")
    p.add_argument("--gedit-dataset", type=Path, default=Path("/data7/homie/datasets/GEdit-Bench"), help="Offline GEdit-Bench Arrow directory.")
    p.add_argument("--kontext-dataset", type=Path, default=Path("/data7/homie/datasets/kontext-bench"), help="Offline KontextBench directory.")
    p.add_argument("--selection", choices=("table1", "all"), default=None)
    p.add_argument("--top-k-per-cell", type=int, default=1)
    p.add_argument("--prefer-cfg", choices=("none", "cfg_on", "cfg_off"), default="cfg_on")
    p.add_argument("--cfg-filter", choices=("all", "cfg_on", "cfg_off"), default="all")
    p.add_argument("--model-filter", default=None)
    p.add_argument("--benchmark-filter", default=None)
    p.add_argument("--method-filter", default=None)
    p.add_argument("--config-filter", default=None)
    p.add_argument("--stage-filter", default=None)
    p.add_argument("--split-filter", default=None)
    p.add_argument("--arm-filter", default=None)
    p.add_argument("--limit-cases", type=int, default=None)
    p.add_argument("--include-debug", action="store_true")
    p.add_argument("--per-task", action="store_true", help="Also emit per-category VIEScore breakdown table.")
    p.add_argument("--output-dir", type=Path, default=Path("./viescore_report"), help="Directory to write Markdown/JSON reports.")
    p.add_argument("--write-rows", action="store_true", help="Also write per-case VIEScore CSV rows.")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    args = parse_args(argv)
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must satisfy 0 <= shard_index < num_shards")

    scan_root = args.data_root
    if scan_root is None and not (args.run_dir or args.spec or args.track_h_run):
        scan_root = Path("/data7/homie/data")
    selection = args.selection or ("all" if (args.run_dir or args.track_h_run) and scan_root is None else "table1")

    vlm_spec, searched_vlm = discover_vlm_model(args.vlm_model, args.processor_dir)
    meta_index = clip_mod.BenchmarkMetadataIndex(args.gedit_dataset, args.kontext_dataset)

    explicit_runs = list(args.run_dir)
    spec_entries: list[dict[str, Any]] | None = None
    if args.spec is not None:
        spec_payload = json.loads(args.spec.read_text(encoding="utf-8"))
        spec_entries = spec_payload.get("entries", spec_payload) if isinstance(spec_payload, dict) else spec_payload
        for e in spec_entries:
            if e.get("run_dir"):
                explicit_runs.append(Path(e["run_dir"]))

    discovered_dirs = clip_mod.discover_run_directories(
        scan_root if scan_root is not None else Path("/__disabled__"),
        explicit_runs,
        include_debug=args.include_debug,
    )
    all_configs = clip_mod.parse_all_configs(discovered_dirs)
    effective_ref_dir = args.dense_ref_dir or args.track_h_ref_run
    for th_run in args.track_h_run:
        all_configs.extend(
            clip_mod._parse_schema_d_track_h(
                th_run.resolve(),
                ref_run_dir=effective_ref_dir.resolve() if effective_ref_dir else None,
                assets_dir=args.assets_dir.resolve(),
                gedit_dataset=args.gedit_dataset,
            )
        )

    matched_table1 = (
        clip_mod.match_table1_candidates(
            [c for c in all_configs if c.schema != "track_h_v5"],
            spec_entries=spec_entries,
            top_k=args.top_k_per_cell,
            prefer_cfg=args.prefer_cfg,
            cfg_filter=args.cfg_filter,
        )
        if not (args.data_root is None and not args.run_dir and not args.spec and bool(args.track_h_run))
        else {}
    )

    to_score: list[clip_mod.CandidateConfig] = []
    if selection == "table1":
        seen_ids: set[tuple[str, str, str, str, str]] = set()
        for cell_cands in matched_table1.values():
            for c in cell_cands:
                key = (str(c.run_dir), c.model or "", c.benchmark or "", c.method or "", c.config_id)
                if key not in seen_ids and (c.existing_candidate_pngs or 0) > 0:
                    seen_ids.add(key)
                    to_score.append(c)
        for c in all_configs:
            if c.schema == "track_h_v5":
                c.load_rows()
                if (c.existing_candidate_pngs or 0) > 0:
                    to_score.append(c)
    else:
        for c in all_configs:
            c.load_rows()
            if (c.existing_candidate_pngs or 0) > 0:
                to_score.append(c)

    if args.model_filter:
        allowed_m = {x.strip().lower() for x in args.model_filter.split(",") if x.strip()}
        to_score = [c for c in to_score if (c.model or "").lower() in allowed_m]
    if args.benchmark_filter:
        allowed_b = {x.strip().lower() for x in args.benchmark_filter.split(",") if x.strip()}
        to_score = [c for c in to_score if (c.benchmark or "").lower() in allowed_b]
    if args.method_filter:
        allowed_a = {x.strip().lower() for x in args.method_filter.split(",") if x.strip()}
        to_score = [c for c in to_score if (c.method or "").lower() in allowed_a]
    if args.cfg_filter != "all":
        to_score = [c for c in to_score if c.schema == "track_h_v5" or c.cfg_mode == args.cfg_filter]
    if args.config_filter:
        to_score = [c for c in to_score if args.config_filter in c.config_id]
    if args.stage_filter:
        allowed_st = {x.strip().lower() for x in args.stage_filter.split(",") if x.strip()}
        to_score = [
            c for c in to_score
            if c.schema != "track_h_v5" or c.config_id.split("|", 1)[0].lower() in allowed_st
        ]
    if args.split_filter:
        allowed_sp = {x.strip().lower() for x in args.split_filter.split(",") if x.strip()}
        to_score = [
            c for c in to_score
            if c.schema != "track_h_v5"
            or (len(c.config_id.split("|")) >= 3 and c.config_id.split("|")[2].lower() in allowed_sp)
        ]
    if args.arm_filter:
        allowed_ar = {x.strip().lower() for x in args.arm_filter.split(",") if x.strip()}
        to_score = [
            c for c in to_score
            if c.schema != "track_h_v5"
            or (len(c.config_id.split("|")) >= 5 and c.config_id.split("|")[4].lower() in allowed_ar)
        ]

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = VIEScoreCache(args.cache_file)
    for extra_cache in args.merge_cache:
        if extra_cache.is_file():
            cache.load_file(extra_cache)

    if args.discover or (vlm_spec is None and not args.aggregate_only):
        md = render_viescore_markdown(
            vlm_spec=vlm_spec,
            searched_vlm=searched_vlm,
            scorer_identity=None,
            cache=cache,
            shard_info=None,
            groups=[],
            elapsed_s=time.monotonic() - t0,
            compute_per_task=False,
        )
        (out_dir / "viescore_discovery.md").write_text(md, encoding="utf-8")
        if not args.quiet:
            print(md, flush=True)
        if not args.discover and vlm_spec is None:
            print(
                "\nERROR: No offline Qwen2.5-VL judge model found. Searched:\n  " + "\n  ".join(searched_vlm),
                file=sys.stderr,
            )
            return 2
        return 0

    scorer = (
        None
        if args.aggregate_only
        else OfflineQwen25VLScorer(
            vlm_spec,
            backend=args.backend,
            device=args.device,
            tensor_parallel_size=args.tensor_parallel_size,
            max_retries=args.max_retries,
        )
    )
    cached_shas = sorted({str(e["vlm_index_sha256"]) for e in cache.entries.values() if e.get("vlm_index_sha256")})
    if args.aggregate_only and args.vlm_model is None:
        if len(cached_shas) > 1:
            raise ValueError(
                f"Multiple vlm_index_sha256 entries found in cache ({len(cached_shas)}); pass --vlm-model explicitly"
            )
        index_sha_for_key = cached_shas[0] if cached_shas else (vlm_spec["index_sha256"] if vlm_spec else "unknown")
        if vlm_spec is not None and vlm_spec.get("index_sha256") != index_sha_for_key:
            vlm_spec = None
    else:
        index_sha_for_key = vlm_spec["index_sha256"] if vlm_spec is not None else (cached_shas[0] if cached_shas else "unknown")
    groups, shard_info = evaluate_viescore_configs(
        to_score,
        scorer=scorer,
        vlm_index_sha=index_sha_for_key,
        cache=cache,
        meta_index=meta_index,
        limit_cases=args.limit_cases,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        compute_per_task=args.per_task,
    )

    scorer_identity = (
        scorer.identity
        if scorer is not None
        else {"backend": "aggregate_only", "dtype": "-"}
    )
    md = render_viescore_markdown(
        vlm_spec=vlm_spec,
        searched_vlm=searched_vlm,
        scorer_identity=scorer_identity,
        cache=cache,
        shard_info=shard_info,
        groups=groups,
        elapsed_s=time.monotonic() - t0,
        compute_per_task=args.per_task,
    )
    (out_dir / "viescore_report.md").write_text(md, encoding="utf-8")
    payload = {
        "protocol": PROTOCOL_VERSION,
        "vlm_spec": vlm_spec,
        "scorer_identity": scorer_identity,
        "cache": {"hits": cache.hits, "misses": cache.misses, "total_entries": len(cache.entries)},
        "shard_info": shard_info,
        "groups": [
            {
                "label": g.label,
                "model": g.model,
                "benchmark": g.benchmark,
                "method": g.method,
                "cfg_mode": g.cfg_mode,
                "config_id": g.config_id,
                "schema": g.schema,
                "run_dir": g.run_dir,
                "n_total": g.n_total,
                "n_scored": g.n_scored,
                "parse_errors": g.parse_errors,
                "missing_cache": g.missing_cache,
                "sc": g.sc,
                "pq": g.pq,
                "o": g.o,
                "delta_sc_vs_dense": g.delta_sc_vs_dense,
                "delta_pq_vs_dense": g.delta_pq_vs_dense,
                "delta_o_vs_dense": g.delta_o_vs_dense,
                "per_task": g.per_task,
            }
            for g in groups
        ],
    }
    (out_dir / "viescore_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if args.write_rows:
        all_rows = [row for g in groups for row in g.per_case_rows]
        if all_rows:
            fields = list(all_rows[0].keys())
            with (out_dir / "viescore_rows.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(all_rows)
    if not args.quiet:
        print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
