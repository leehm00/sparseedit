# SPDX-License-Identifier: Apache-2.0
"""Custom Triton FlashAttention with register-inline +log(4) bias for 2x2 pooled background KV."""

from __future__ import annotations

import math
from typing import Literal

import torch
import triton
import triton.language as tl

# log2(e) = 1 / ln(2); note ln(4) * log2(e) == 2.0 exactly in IEEE-754 FP32.
_LOG2_E = 1.4426950408889634
_POOL2X2_LOG2_BIAS = tl.constexpr(2.0)


def _fa_autotune_configs() -> list[triton.Config]:
    # Bc=64 everywhere to match 64-token KV tile boundaries; Br in {64, 128}.
    return [
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=3),
    ]


def _prune_fa_configs(configs: list[triton.Config], named_args: dict, **kwargs) -> list[triton.Config]:
    """Filter configs for Hopper SM >= 9.0 (cap num_stages <= 2) while keeping SM86 fast."""
    q_tensor = named_args.get("Q_ptr")
    is_hopper = False
    if isinstance(q_tensor, torch.Tensor) and q_tensor.is_cuda:
        major, _ = torch.cuda.get_device_capability(q_tensor.device)
        is_hopper = major >= 9
    elif torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        is_hopper = major >= 9
    if is_hopper:
        filtered = [c for c in configs if c.num_stages <= 2]
        if filtered:
            return filtered
    return configs


@triton.autotune(
    configs=_fa_autotune_configs(),
    key=["N_q", "N_kv", "HAS_POOL", "HEAD_DIM"],
    prune_configs_by={"early_config_prune": _prune_fa_configs},
)
@triton.jit
def _pooled_fa_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Out_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    H: tl.constexpr,
    N_q,
    N_kv,
    n_fine,
    qk_scale,
    HAS_POOL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Grid: (cdiv(N_q, BLOCK_M), B * H) so CTAs sharing (b, h) hit K/V in L2 cache.
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H
    h_idx = pid_bh % H

    q_base = Q_ptr + b_idx.to(tl.int64) * stride_qb + h_idx.to(tl.int64) * stride_qh
    k_base = K_ptr + b_idx.to(tl.int64) * stride_kb + h_idx.to(tl.int64) * stride_kh
    v_base = V_ptr + b_idx.to(tl.int64) * stride_vb + h_idx.to(tl.int64) * stride_vh
    o_base = Out_ptr + b_idx.to(tl.int64) * stride_ob + h_idx.to(tl.int64) * stride_oh

    Q_bp = tl.make_block_ptr(
        base=q_base,
        shape=(N_q, HEAD_DIM),
        strides=(stride_qm, stride_qd),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )
    K_bp = tl.make_block_ptr(
        base=k_base,
        shape=(HEAD_DIM, N_kv),
        strides=(stride_kd, stride_kn),
        offsets=(0, 0),
        block_shape=(HEAD_DIM, BLOCK_N),
        order=(0, 1),
    )
    V_bp = tl.make_block_ptr(
        base=v_base,
        shape=(N_kv, HEAD_DIM),
        strides=(stride_vn, stride_vd),
        offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM),
        order=(1, 0),
    )
    O_bp = tl.make_block_ptr(
        base=o_base,
        shape=(N_q, HEAD_DIM),
        strides=(stride_om, stride_od),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )

    q = (tl.load(Q_bp, boundary_check=(0,), padding_option="zero").to(tl.float32) * qk_scale).to(
        Q_ptr.dtype.element_ty
    )
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    offs_n_base = tl.arange(0, BLOCK_N)

    if BLOCK_M == 64:
        # Single-loop path avoids register spilling on 4-warp 64x64 tiles.
        for start_n in range(0, N_kv, BLOCK_N):
            k = tl.load(K_bp, boundary_check=(1,), padding_option="zero")
            qk = tl.dot(q, k)
            if start_n + BLOCK_N > N_kv:
                qk = tl.where((start_n + offs_n_base)[None, :] < N_kv, qk, float("-inf"))
            if HAS_POOL:
                if start_n >= n_fine:
                    qk = qk + _POOL2X2_LOG2_BIAS
                elif start_n + BLOCK_N > n_fine:
                    offs_n = start_n + offs_n_base
                    qk = tl.where(
                        (offs_n[None, :] >= n_fine) & (offs_n[None, :] < N_kv),
                        qk + _POOL2X2_LOG2_BIAS,
                        qk,
                    )
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(V_bp, boundary_check=(0,), padding_option="zero")
            acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_ij
            K_bp = tl.advance(K_bp, (0, BLOCK_N))
            V_bp = tl.advance(V_bp, (BLOCK_N, 0))
    else:
        # Unmasked full-tile pipelined loop + 1 masked tail block for 8-warp 128x64 tiles.
        full_end = (N_kv // BLOCK_N) * BLOCK_N
        for start_n in range(0, full_end, BLOCK_N):
            k = tl.load(K_bp)
            qk = tl.dot(q, k)
            if HAS_POOL:
                bias_n = tl.where((start_n + offs_n_base) >= n_fine, _POOL2X2_LOG2_BIAS, 0.0)
                qk = qk + bias_n[None, :]
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(V_bp)
            acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_ij
            K_bp = tl.advance(K_bp, (0, BLOCK_N))
            V_bp = tl.advance(V_bp, (BLOCK_N, 0))

        if full_end < N_kv:
            k = tl.load(K_bp, boundary_check=(1,), padding_option="zero")
            qk = tl.dot(q, k)
            offs_n = full_end + offs_n_base
            if HAS_POOL:
                qk = tl.where(offs_n[None, :] >= n_fine, qk + _POOL2X2_LOG2_BIAS, qk)
            qk = tl.where(offs_n[None, :] < N_kv, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(V_bp, boundary_check=(0,), padding_option="zero")
            acc = tl.dot(p.to(v.dtype), v, acc)

    acc = acc / l_i[:, None]
    tl.store(O_bp, acc.to(Out_ptr.dtype.element_ty), boundary_check=(0,))


def pooled_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_fine: int,
    sm_scale: float | None = None,
    layout: Literal["bshd", "bhsd"] = "bshd",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """FlashAttention with register-inline +log(4) additive bias for keys j >= n_fine.

    Args:
        q: Query tensor, shape [B, N_q, H, D] if layout=='bshd' else [B, H, N_q, D].
        k: Key tensor, shape [B, N_kv, H, D] if layout=='bshd' else [B, H, N_kv, D].
        v: Value tensor, same shape as k.
        n_fine: Leading fine-token key count with bias 0.0; keys in [n_fine, N_kv) get +log(4).
        sm_scale: Softmax scale (defaults to 1 / sqrt(D)).
        layout: 'bshd' or 'bhsd'.
        out: Optional preallocated output tensor matching q shape & dtype.
    """
    if layout == "bshd":
        B, N_q, H, D = q.shape
        Bk, N_kv, Hk, Dk = k.shape
        sqb, sqm, sqh, sqd = q.stride()
        skb, skn, skh, skd = k.stride()
        svb, svn, svh, svd = v.stride()
    elif layout == "bhsd":
        B, H, N_q, D = q.shape
        Bk, Hk, N_kv, Dk = k.shape
        sqb, sqh, sqm, sqd = q.stride()
        skb, skh, skn, skd = k.stride()
        svb, svh, svn, svd = v.stride()
    else:
        raise ValueError(f"Unsupported layout: {layout!r}")

    if B != Bk or H != Hk or D != Dk or k.shape != v.shape:
        raise ValueError(f"Shape mismatch: q={q.shape}, k={k.shape}, v={v.shape}")
    if D != 128:
        raise ValueError(f"Expected head_dim=128, got {D}")
    if not (0 <= n_fine <= N_kv):
        raise ValueError(f"n_fine={n_fine} must satisfy 0 <= n_fine <= N_kv={N_kv}")
    if N_kv == 0 or N_q == 0:
        raise ValueError(f"Empty sequence not supported: N_q={N_q}, N_kv={N_kv}")

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    qk_scale = sm_scale * _LOG2_E

    if out is None:
        out = torch.empty_like(q)
    if layout == "bshd":
        sob, som, soh, sod = out.stride()
    else:
        sob, soh, som, sod = out.stride()

    has_pool = 1 if n_fine < N_kv else 0
    grid = lambda META: (triton.cdiv(N_q, META["BLOCK_M"]), B * H)
    with torch.cuda.device(q.device):
        _pooled_fa_fwd_kernel[grid](
            q,
            k,
            v,
            out,
            sqb,
            sqh,
            sqm,
            sqd,
            skb,
            skh,
            skn,
            skd,
            svb,
            svh,
            svn,
            svd,
            sob,
            soh,
            som,
            sod,
            H=H,
            N_q=N_q,
            N_kv=N_kv,
            n_fine=n_fine,
            qk_scale=qk_scale,
            HAS_POOL=has_pool,
            HEAD_DIM=D,
        )
    return out
