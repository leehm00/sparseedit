#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Count logical BF16 DiT block work and minimum HBM traffic."""

from dataclasses import dataclass


FLOP_FIELDS = ("qkv", "out_proj", "ffn", "adaln", "attention")


@dataclass(frozen=True)
class Dimensions:
    dual_layers: int
    single_layers: int
    heads: int
    head_dim: int
    ffn_hidden: int
    kv_heads: int | None = None

    @property
    def width(self):
        return self.heads * self.head_dim

    @property
    def kv_width(self):
        return (self.kv_heads or self.heads) * self.head_dim


def active_budget(generated, percentage):
    if generated < 1 or not 0 < percentage <= 100:
        raise ValueError("Expected positive generated token count and budget percentage")
    return max(1, generated * percentage // 100)


def account_step(dims, *, generated, reference, text, active_generated=None, active_text=None, joint=False,
                 persist_text=True, varlen=False):
    """Count GEMM FLOPs and BF16 weight/KV traffic per layer for one CFG step."""
    dense = active_generated is None
    image = generated + reference if dense else active_generated
    active_text = tuple(text if active_text is None else active_text)
    text = tuple(text)
    if generated <= 0 or reference < 0 or not text or len(active_text) != len(text):
        raise ValueError("Invalid token geometry")
    if image < 1 or (not dense and image > generated) or any(
        not 0 <= active <= full for active, full in zip(active_text, text)
    ):
        raise ValueError("Active query rows exceed the available tokens")

    if not persist_text and active_text != text:
        raise ValueError("Frozen text requires a persistent text KV cache")
    if varlen and not joint:
        raise ValueError("Variable-length batching requires the joint CFG path")
    width, kv_width, expanded = dims.width, dims.kv_width, dims.ffn_hidden
    branches = len(text)
    text_branches = sum(n > 0 for n in active_text)
    query_lengths = tuple(image + n for n in active_text)
    context_lengths = tuple(generated + reference + n for n in text)
    materialized_lengths = (max(context_lengths),) * branches if joint and not varlen else context_lengths
    materialized_queries = (max(query_lengths),) * branches if joint and not varlen else query_lengths
    query_rows = sum(query_lengths)
    persistent_rows = sum(context_lengths) if persist_text else branches * (generated + reference)
    refreshed_rows = query_rows if persist_text else branches * image

    def parameters(in_features, out_features):
        return (in_features + 1) * out_features

    qkv_parameters = parameters(width, width + 2 * kv_width) + 2 * dims.head_dim
    attention_products = sum(q * k for q, k in zip(query_lengths, context_lengths))
    materialized_attention = 4 * width * sum(q * k for q, k in zip(materialized_queries, materialized_lengths))
    base_flops = {
        "qkv": 2 * width * (width + 2 * kv_width) * query_rows,
        "out_proj": 2 * width * width * query_rows,
        "ffn": 4 * width * expanded * query_rows,
        "attention": 4 * width * attention_products,
    }
    layers = []
    for kind, count in (("dual", dims.dual_layers), ("single", dims.single_layers)):
        if kind == "dual":
            norm_width = 6 * width
            modulation_rows = branches + text_branches
            weight_passes = 1 + bool(text_branches) if joint else modulation_rows
            per_stream = (
                qkv_parameters + parameters(width, width) + parameters(width, expanded)
                + parameters(expanded, width) + parameters(width, norm_width)
            )
        else:
            norm_width = 3 * width
            modulation_rows = branches
            weight_passes = 1 if joint else branches
            per_stream = (
                qkv_parameters + parameters(width, expanded) + parameters(width + expanded, width)
                + parameters(width, norm_width)
            )
        flops = {**base_flops, "adaln": 2 * width * norm_width * modulation_rows}
        weight_bytes = 2 * per_stream * weight_passes
        kv_read = 4 * kv_width * sum(context_lengths)
        kv_materialized = 4 * kv_width * sum(materialized_lengths)
        kv_commit = 0 if dense else 4 * kv_width * refreshed_rows
        # Active KV can be forwarded in a fused implementation. The untouched
        # persistent rows must be read even under perfect activation reuse.
        persistent_read = 0 if dense else 4 * kv_width * persistent_rows - kv_commit
        for index in range(count):
            layers.append({
                "kind": kind,
                "index": index,
                "flops": flops,
                "total_flops": sum(flops.values()),
                "materialized_attention_flops": materialized_attention,
                "hbm_weight_read_bytes": weight_bytes,
                "kv_read_bytes": kv_read,
                "materialized_kv_read_bytes": kv_materialized,
                "kv_commit_bytes": kv_commit,
                "persistent_kv_min_read_bytes": persistent_read,
                "dense_kv_store_full_bytes": 4 * kv_width * persistent_rows if dense else 0,
                "hbm_min_bytes": weight_bytes + persistent_read + kv_commit,
                "hbm_materialized_bytes": weight_bytes + kv_materialized + kv_commit,
            })
    byte_fields = (
        "hbm_weight_read_bytes", "kv_read_bytes", "materialized_kv_read_bytes", "kv_commit_bytes",
        "persistent_kv_min_read_bytes", "dense_kv_store_full_bytes", "hbm_min_bytes", "hbm_materialized_bytes",
    )
    return {
        "generated_tokens": generated,
        "reference_tokens": reference,
        "text_tokens_by_branch": text,
        "active_text_tokens_by_branch": active_text,
        "active_image_tokens_by_branch": image,
        "query_tokens_by_branch": query_lengths,
        "context_tokens_by_branch": context_lengths,
        "materialized_context_tokens_by_branch": materialized_lengths,
        "materialized_query_tokens_by_branch": materialized_queries,
        "joint_cfg": joint,
        "varlen_cfg": varlen,
        "text_kv_persistent": persist_text,
        "layers": layers,
        "flops": {field: sum(layer["flops"][field] for layer in layers) for field in FLOP_FIELDS},
        "total_flops": sum(layer["total_flops"] for layer in layers),
        "materialized_attention_flops": sum(layer["materialized_attention_flops"] for layer in layers),
        **{field: sum(layer[field] for layer in layers) for field in byte_fields},
    }


def account_geometry(geometry, *, profile, active_generated, text_lengths=None, active_text=None):
    dim_fields = Dimensions.__dataclass_fields__
    dims = Dimensions(**{key: geometry[key] for key in dim_fields if key in geometry})
    text = tuple(text_lengths if text_lengths is not None else geometry["text_tokens_by_branch"])
    shape = {"generated": geometry["generated_tokens"], "reference": geometry["reference_tokens"], "text": text}
    if active_text is None:
        if profile.startswith("frozen_text"):
            active_text = (0,) * len(text)
        elif profile.startswith("prefix"):
            limit = int(profile.removeprefix("prefix").split("_", 1)[0])
            active_text = tuple(min(limit, n) for n in text)
    return {
        "dense": account_step(dims, **shape),
        "generation_only": account_step(dims, **shape, active_generated=active_generated, joint=True, varlen=True),
        "sparse": account_step(
            dims, **shape, active_generated=active_generated, active_text=active_text,
            joint=profile.endswith("_joint"), persist_text="image_cache" not in profile,
            varlen="varlen" in profile,
        ),
    }
