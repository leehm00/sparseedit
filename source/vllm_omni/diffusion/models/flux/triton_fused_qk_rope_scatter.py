# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for FLUX QK-RMSNorm + Interleaved RoPE + KV Scatter.

Eliminates intermediate BF16 HBM roundtrips between:
1. ``norm_q(q_raw)`` -> ``rope(query)`` (plus Dual-Stream ``torch.cat`` when ``out`` slice is passed)
2. ``norm_k(k_raw)`` -> ``rope(text_k)`` / ``submit_rotated_kv(img_k, img_v)`` / text ``copy_``

Both kernels natively support strided QKV-projection splits (no ``.contiguous()`` copy),
``B=1`` and ``B=2`` Joint-CFG batches, ``pad64`` / ``pack`` hybrid contiguous+scatter layouts,
and optional ``row_map`` indirection for in-place ``_CacheArena`` partitioned KV storage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_rmsnorm_rope_q_kernel(
    Q_PTR,
    W_PTR,
    COS_PTR,
    SIN_PTR,
    OUT_PTR,
    eps,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    stride_qb,
    stride_qn,
    stride_qh,
    stride_ob,
    stride_on,
    stride_oh,
    stride_cos_b,
    stride_cos_n,
    H_BLK: tl.constexpr,
    USE_RTNE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h_groups: tl.constexpr = (H + H_BLK - 1) // H_BLK
    b = pid // (N * h_groups)
    rem = pid % (N * h_groups)
    n = rem // h_groups
    hg = rem % h_groups

    hs = (hg * H_BLK + tl.arange(0, H_BLK)).to(tl.int64)
    mask_h = hs < H
    half: tl.constexpr = D // 2
    d2 = tl.arange(0, half).to(tl.int64)
    d = tl.arange(0, D).to(tl.int64)

    q_ptr = (
        Q_PTR
        + b * stride_qb
        + n * stride_qn
        + hs[:, None] * stride_qh
        + d[None, :]
    )
    q = tl.load(q_ptr, mask=mask_h[:, None], other=0.0).to(tl.float32)
    w = tl.load(W_PTR + d).to(tl.float32)

    mean_sq = tl.sum(q * q, axis=1) / D
    rstd = tl.math.rsqrt(mean_sq + eps)
    q_norm = q * rstd[:, None] * w[None, :]
    if USE_RTNE:
        q_norm = q_norm.to(OUT_PTR.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)

    q_pair = tl.reshape(q_norm, [H_BLK, half, 2])
    q_even, q_odd = tl.split(q_pair)

    cos_off = b * stride_cos_b + n * stride_cos_n + d2
    cos = tl.load(COS_PTR + cos_off).to(OUT_PTR.dtype.element_ty).to(tl.float32)
    sin = tl.load(SIN_PTR + cos_off).to(OUT_PTR.dtype.element_ty).to(tl.float32)

    y_even = q_even * cos[None, :] - q_odd * sin[None, :]
    y_odd = q_even * sin[None, :] + q_odd * cos[None, :]
    y = tl.reshape(tl.join(y_even, y_odd), [H_BLK, D])

    out_ptr = OUT_PTR + b * stride_ob + n * stride_on + hs[:, None] * stride_oh + d[None, :]
    tl.store(out_ptr, y.to(OUT_PTR.dtype.element_ty), mask=mask_h[:, None])


@triton.jit
def _fused_rmsnorm_rope_scatter_kv_kernel(
    K_PTR,
    V_PTR,
    W_PTR,
    COS_PTR,
    SIN_PTR,
    JK_PTR,
    JV_PTR,
    IDX_PTR,
    ROW_MAP_PTR,
    eps,
    N,
    ACTIVE_START,
    ROW_MAP_BASE,
    HAS_IDX: tl.constexpr,
    HAS_ROW_MAP: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    stride_kb,
    stride_kn,
    stride_kh,
    stride_vb,
    stride_vn,
    stride_vh,
    stride_jkb,
    stride_jkn,
    stride_jkh,
    stride_jvb,
    stride_jvn,
    stride_jvh,
    stride_cos_b,
    stride_cos_n,
    H_BLK: tl.constexpr,
    USE_RTNE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h_groups: tl.constexpr = (H + H_BLK - 1) // H_BLK
    b = pid // (N * h_groups)
    rem = pid % (N * h_groups)
    n = rem // h_groups
    hg = rem % h_groups

    hs = (hg * H_BLK + tl.arange(0, H_BLK)).to(tl.int64)
    mask_h = hs < H
    half: tl.constexpr = D // 2
    d2 = tl.arange(0, half).to(tl.int64)
    d = tl.arange(0, D).to(tl.int64)

    k_ptr = (
        K_PTR
        + b.to(tl.int64) * stride_kb
        + n.to(tl.int64) * stride_kn
        + hs[:, None].to(tl.int64) * stride_kh
        + d[None, :].to(tl.int64)
    )
    k = tl.load(k_ptr, mask=mask_h[:, None], other=0.0).to(tl.float32)
    w = tl.load(W_PTR + d).to(tl.float32)

    mean_sq = tl.sum(k * k, axis=1) / D
    rstd = tl.math.rsqrt(mean_sq + eps)
    k_norm = k * rstd[:, None] * w[None, :]
    if USE_RTNE:
        k_norm = k_norm.to(JK_PTR.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)

    k_pair = tl.reshape(k_norm, [H_BLK, half, 2])
    k_even, k_odd = tl.split(k_pair)

    cos_off = b * stride_cos_b + n * stride_cos_n + d2
    cos = tl.load(COS_PTR + cos_off).to(JK_PTR.dtype.element_ty).to(tl.float32)
    sin = tl.load(SIN_PTR + cos_off).to(JK_PTR.dtype.element_ty).to(tl.float32)

    y_even = k_even * cos[None, :] - k_odd * sin[None, :]
    y_odd = k_even * sin[None, :] + k_odd * cos[None, :]
    y = tl.reshape(tl.join(y_even, y_odd), [H_BLK, D])

    if not HAS_IDX:
        out_row = (ACTIVE_START + n).to(tl.int64)
    else:
        if n < ACTIVE_START:
            out_row = n.to(tl.int64)
        else:
            pos_row = tl.load(IDX_PTR + (n - ACTIVE_START).to(tl.int64)).to(tl.int64)
            if HAS_ROW_MAP:
                out_row = tl.load(ROW_MAP_PTR + (pos_row - ROW_MAP_BASE).to(tl.int64)).to(tl.int64)
            else:
                out_row = pos_row

    jk_ptr = (
        JK_PTR
        + b.to(tl.int64) * stride_jkb
        + out_row * stride_jkn
        + hs[:, None].to(tl.int64) * stride_jkh
        + d[None, :].to(tl.int64)
    )
    tl.store(jk_ptr, y.to(JK_PTR.dtype.element_ty), mask=mask_h[:, None])

    v_ptr = (
        V_PTR
        + b.to(tl.int64) * stride_vb
        + n.to(tl.int64) * stride_vn
        + hs[:, None].to(tl.int64) * stride_vh
        + d[None, :].to(tl.int64)
    )
    v = tl.load(v_ptr, mask=mask_h[:, None], other=0.0)
    jv_ptr = (
        JV_PTR
        + b.to(tl.int64) * stride_jvb
        + out_row * stride_jvn
        + hs[:, None].to(tl.int64) * stride_jvh
        + d[None, :].to(tl.int64)
    )
    tl.store(jv_ptr, v, mask=mask_h[:, None])


def _normalize_cos_sin(cos: torch.Tensor, sin: torch.Tensor, B: int, N: int, half: int):
    if cos.shape != sin.shape:
        raise ValueError(f"cos and sin shape mismatch: {cos.shape} vs {sin.shape}")
    if cos.ndim == 2:
        if cos.shape != (N, half):
            raise ValueError(f"expected cos shape {(N, half)}, got {tuple(cos.shape)}")
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        return cos_c, sin_c, 0, int(cos_c.stride(0))
    if cos.ndim == 3:
        if cos.shape[0] == 1 and cos.shape[1:] == (N, half):
            cos_c = cos[0].contiguous()
            sin_c = sin[0].contiguous()
            return cos_c, sin_c, 0, int(cos_c.stride(0))
        if cos.shape == (B, N, half):
            cos_c = cos.contiguous()
            sin_c = sin.contiguous()
            return cos_c, sin_c, int(cos_c.stride(0)), int(cos_c.stride(1))
    raise ValueError(f"unsupported cos/sin shape {tuple(cos.shape)} for B={B}, N={N}, half={half}")


def fused_rmsnorm_rope_q(
    q_raw: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    preserve_bf16_rounding: bool = True,
) -> torch.Tensor:
    """Fused FP32 RMSNorm + interleaved RoPE for query tensor [B, N_q, H, D]."""
    if q_raw.ndim != 4:
        raise ValueError(f"q_raw must be 4D [B, N, H, D], got {tuple(q_raw.shape)}")
    B, N, H, D = q_raw.shape
    if D & (D - 1) != 0 or D % 2 != 0:
        raise ValueError(f"head_dim must be an even power of 2, got {D}")
    if q_raw.stride(-1) != 1:
        raise ValueError("q_raw must have unit stride in head_dim")
    if norm_weight.shape != (D,) or not norm_weight.is_contiguous():
        norm_weight = norm_weight.contiguous()
        if norm_weight.shape != (D,):
            raise ValueError(f"norm_weight must have shape ({D},), got {tuple(norm_weight.shape)}")

    cos_c, sin_c, stride_cos_b, stride_cos_n = _normalize_cos_sin(cos, sin, B, N, D // 2)
    if out is None:
        q_out = torch.empty(q_raw.shape, dtype=q_raw.dtype, device=q_raw.device)
    else:
        if out.shape != q_raw.shape or out.dtype != q_raw.dtype or out.device != q_raw.device:
            raise ValueError("out buffer mismatch")
        if out.stride(-1) != 1:
            raise ValueError("out must have unit stride in head_dim")
        q_out = out

    h_blk = 2 if (H % 2 == 0 and D == 128) else 1
    nw = h_blk
    grid = (B * N * ((H + h_blk - 1) // h_blk),)
    with torch.cuda.device(q_raw.device):
        _fused_rmsnorm_rope_q_kernel[grid](
            q_raw,
            norm_weight,
            cos_c,
            sin_c,
            q_out,
            float(eps),
            N,
            H=H,
            D=D,
            stride_qb=int(q_raw.stride(0)),
            stride_qn=int(q_raw.stride(1)),
            stride_qh=int(q_raw.stride(2)),
            stride_ob=int(q_out.stride(0)),
            stride_on=int(q_out.stride(1)),
            stride_oh=int(q_out.stride(2)),
            stride_cos_b=stride_cos_b,
            stride_cos_n=stride_cos_n,
            H_BLK=h_blk,
            USE_RTNE=preserve_bf16_rounding,
            num_warps=nw,
            enable_fp_fusion=False,
        )
    return q_out


def fused_rmsnorm_rope_scatter_kv(
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
    joint_k: torch.Tensor,
    joint_v: torch.Tensor,
    row_idx: torch.Tensor | None = None,
    active_start: int = 0,
    *,
    row_map: torch.Tensor | None = None,
    row_map_base: int = 0,
    preserve_bf16_rounding: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 RMSNorm(k) + interleaved RoPE + scatter/copy to joint_k & joint_v.

    Row mapping rules:
    - If ``row_idx is None``: row ``n`` writes to ``active_start + n`` (contiguous slice).
    - If ``row_idx is not None``: rows ``n < active_start`` write to ``n`` (e.g. ``[:64]`` text slice)
      and rows ``n >= active_start`` scatter to ``row_idx[n - active_start]``, or
      ``row_map[row_idx[n - active_start] - row_map_base]`` when ``row_map`` is provided.
    """
    if k_raw.ndim != 4 or k_raw.shape != v_raw.shape:
        raise ValueError(f"k_raw and v_raw must match [B, N, H, D], got {k_raw.shape} and {v_raw.shape}")
    B, N, H, D = k_raw.shape
    if D & (D - 1) != 0 or D % 2 != 0:
        raise ValueError(f"head_dim must be an even power of 2, got {D}")
    if k_raw.stride(-1) != 1 or v_raw.stride(-1) != 1:
        raise ValueError("k_raw and v_raw must have unit stride in head_dim")
    if joint_k.shape != joint_v.shape or joint_k.ndim != 4:
        raise ValueError("joint_k and joint_v must share shape [B, N_kv, H, D]")
    if (joint_k.shape[0], joint_k.shape[2], joint_k.shape[3]) != (B, H, D):
        raise ValueError("joint_k/joint_v batch/head/dim must match k_raw")
    if joint_k.stride(-1) != 1 or joint_v.stride(-1) != 1:
        raise ValueError("joint_k and joint_v must have unit stride in head_dim")
    if norm_weight.shape != (D,) or not norm_weight.is_contiguous():
        norm_weight = norm_weight.contiguous()
        if norm_weight.shape != (D,):
            raise ValueError(f"norm_weight must have shape ({D},)")

    cos_c, sin_c, stride_cos_b, stride_cos_n = _normalize_cos_sin(cos, sin, B, N, D // 2)
    has_idx = row_idx is not None
    if has_idx:
        if not 0 <= active_start <= N:
            raise ValueError(f"active_start={active_start} out of range for N={N}")
        idx_flat = row_idx.reshape(-1)
        if idx_flat.numel() != N - active_start:
            raise ValueError(
                f"row_idx length {idx_flat.numel()} must equal N - active_start = {N - active_start}"
            )
        if idx_flat.dtype not in (torch.int32, torch.int64):
            idx_flat = idx_flat.to(torch.int64)
        idx_flat = idx_flat.contiguous()
    else:
        if not 0 <= active_start <= joint_k.shape[1] - N:
            raise ValueError(f"contiguous range [{active_start}, {active_start + N}) exceeds N_kv={joint_k.shape[1]}")
        idx_flat = k_raw  # unused dummy pointer when HAS_IDX=False

    has_row_map = row_map is not None
    if has_row_map:
        if not has_idx:
            raise ValueError("row_map requires row_idx")
        row_map_flat = row_map.reshape(-1)
        if row_map_flat.dtype not in (torch.int32, torch.int64):
            row_map_flat = row_map_flat.to(torch.int64)
        row_map_flat = row_map_flat.contiguous()
    else:
        row_map_flat = k_raw  # unused dummy pointer when HAS_ROW_MAP=False

    h_blk = 1
    nw = 1
    grid = (B * N * ((H + h_blk - 1) // h_blk),)
    with torch.cuda.device(k_raw.device):
        _fused_rmsnorm_rope_scatter_kv_kernel[grid](
            k_raw,
            v_raw,
            norm_weight,
            cos_c,
            sin_c,
            joint_k,
            joint_v,
            idx_flat,
            row_map_flat,
            float(eps),
            N,
            int(active_start),
            int(row_map_base),
            HAS_IDX=has_idx,
            HAS_ROW_MAP=has_row_map,
            H=H,
            D=D,
            stride_kb=int(k_raw.stride(0)),
            stride_kn=int(k_raw.stride(1)),
            stride_kh=int(k_raw.stride(2)),
            stride_vb=int(v_raw.stride(0)),
            stride_vn=int(v_raw.stride(1)),
            stride_vh=int(v_raw.stride(2)),
            stride_jkb=int(joint_k.stride(0)),
            stride_jkn=int(joint_k.stride(1)),
            stride_jkh=int(joint_k.stride(2)),
            stride_jvb=int(joint_v.stride(0)),
            stride_jvn=int(joint_v.stride(1)),
            stride_jvh=int(joint_v.stride(2)),
            stride_cos_b=stride_cos_b,
            stride_cos_n=stride_cos_n,
            H_BLK=h_blk,
            USE_RTNE=preserve_bf16_rounding,
            num_warps=nw,
            enable_fp_fusion=False,
        )
    return joint_k, joint_v


def verify_numerical_parity() -> dict[str, Any]:
    from vllm.vllm_flash_attn.layers.rotary import apply_rotary_emb
    from . import specialized_kernels as sk

    torch.manual_seed(42)
    results: dict[str, Any] = {}

    cases = [
        ("edge_single_tok", 1, 0, 1, 128, 24, 128, True),
        ("edge_odd_tok", 2, 7, 17, 256, 24, 128, False),
        ("768_pad64_single", 2, 64, 448, 5120, 24, 128, False),
        ("1024_pad64_single", 2, 64, 832, 8704, 24, 128, True),
    ]

    for name, B, l_txt, k_act, n_kv, H, D, fp32_cos in cases:
        N = l_txt + k_act
        qkv = torch.randn(B, N, 3 * H * D, device="cuda", dtype=torch.bfloat16) * 0.5
        q_raw, k_raw, v_raw = [t.unflatten(-1, (H, D)) for t in qkv.split([H * D, H * D, H * D], dim=-1)]
        w_q = torch.ones(D, device="cuda", dtype=torch.bfloat16) + 0.05 * torch.randn(D, device="cuda", dtype=torch.bfloat16)
        w_k = torch.ones(D, device="cuda", dtype=torch.bfloat16) + 0.05 * torch.randn(D, device="cuda", dtype=torch.bfloat16)
        freqs = torch.randn(N, D // 2, device="cuda", dtype=torch.float32)
        cos = freqs.cos() if fp32_cos else freqs.cos().to(torch.bfloat16)
        sin = freqs.sin() if fp32_cos else freqs.sin().to(torch.bfloat16)
        cos_bf16 = cos.to(torch.bfloat16)
        sin_bf16 = sin.to(torch.bfloat16)

        row_idx = torch.randperm(n_kv - max(l_txt, 1), device="cuda", dtype=torch.long)[:k_act] + l_txt
        if l_txt == 0:
            row_idx = torch.randperm(n_kv, device="cuda", dtype=torch.long)[:k_act]

        q_norm_ref = F.rms_norm(q_raw, (D,), w_q, 1e-6)
        q_ref = apply_rotary_emb(q_norm_ref, cos_bf16, sin_bf16, interleaved=True)

        jk_ref = torch.zeros(B, n_kv, H, D, device="cuda", dtype=torch.bfloat16)
        jv_ref = torch.zeros(B, n_kv, H, D, device="cuda", dtype=torch.bfloat16)
        k_norm_ref = F.rms_norm(k_raw, (D,), w_k, 1e-6)
        if l_txt > 0:
            tk_rot = apply_rotary_emb(k_norm_ref[:, :l_txt], cos_bf16[:l_txt], sin_bf16[:l_txt], interleaved=True)
            jk_ref[:, :l_txt].copy_(tk_rot)
            jv_ref[:, :l_txt].copy_(v_raw[:, :l_txt])
        for b in range(B):
            sk.submit_rotated_kv(
                normalized_key=k_norm_ref[b : b + 1, l_txt:],
                value=v_raw[b : b + 1, l_txt:],
                out_key=jk_ref[b : b + 1],
                out_value=jv_ref[b : b + 1],
                cos=cos[l_txt:],
                sin=sin[l_txt:],
                scatter_positions=row_idx,
                backend="triton",
            )

        q_fused = fused_rmsnorm_rope_q(q_raw, w_q, 1e-6, cos, sin, preserve_bf16_rounding=True)
        jk_fused = torch.zeros_like(jk_ref)
        jv_fused = torch.zeros_like(jv_ref)
        fused_rmsnorm_rope_scatter_kv(
            k_raw, v_raw, w_k, 1e-6, cos, sin, jk_fused, jv_fused, row_idx, l_txt, preserve_bf16_rounding=True
        )

        q_max_diff = float((q_fused - q_ref).abs().max().item())
        k_max_diff = float((jk_fused - jk_ref).abs().max().item())
        v_max_diff = float((jv_fused - jv_ref).abs().max().item())

        assert q_max_diff < 8e-3, f"{name} q_max_diff={q_max_diff} >= 8e-3"
        assert k_max_diff < 8e-3, f"{name} k_max_diff={k_max_diff} >= 8e-3"
        assert v_max_diff == 0.0, f"{name} v_max_diff={v_max_diff} != 0"

        # Parity check with non-identity row_map indirection (used by in-place Pooled-BG)
        row_map_base = l_txt
        span = n_kv - row_map_base
        row_map = (torch.randperm(span, device="cuda", dtype=torch.int32) + row_map_base).contiguous()
        mapped_idx = row_map[(row_idx - row_map_base).to(torch.long)].to(torch.long)

        jk_map_ref = torch.zeros_like(jk_ref)
        jv_map_ref = torch.zeros_like(jv_ref)
        if l_txt > 0:
            jk_map_ref[:, :l_txt].copy_(jk_ref[:, :l_txt])
            jv_map_ref[:, :l_txt].copy_(jv_ref[:, :l_txt])
        for b in range(B):
            sk.submit_rotated_kv(
                normalized_key=k_norm_ref[b : b + 1, l_txt:],
                value=v_raw[b : b + 1, l_txt:],
                out_key=jk_map_ref[b : b + 1],
                out_value=jv_map_ref[b : b + 1],
                cos=cos[l_txt:],
                sin=sin[l_txt:],
                scatter_positions=mapped_idx,
                backend="triton",
            )

        jk_map_fused = torch.zeros_like(jk_ref)
        jv_map_fused = torch.zeros_like(jv_ref)
        fused_rmsnorm_rope_scatter_kv(
            k_raw,
            v_raw,
            w_k,
            1e-6,
            cos,
            sin,
            jk_map_fused,
            jv_map_fused,
            row_idx,
            l_txt,
            row_map=row_map,
            row_map_base=row_map_base,
            preserve_bf16_rounding=True,
        )
        k_map_diff = float((jk_map_fused - jk_map_ref).abs().max().item())
        v_map_diff = float((jv_map_fused - jv_map_ref).abs().max().item())
        assert k_map_diff < 8e-3, f"{name} row_map k_max_diff={k_map_diff} >= 8e-3"
        assert v_map_diff == 0.0, f"{name} row_map v_max_diff={v_max_diff} != 0"
        results[name] = {
            "q_max_abs_diff": q_max_diff,
            "k_max_abs_diff": k_max_diff,
            "v_max_abs_diff": v_max_diff,
            "row_map_k_max_abs_diff": k_map_diff,
            "row_map_v_max_abs_diff": v_map_diff,
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()
    parity = verify_numerical_parity()
    print(json.dumps(parity, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"parity": parity}, indent=2))
