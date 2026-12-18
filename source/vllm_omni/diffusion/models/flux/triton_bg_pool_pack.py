# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for 2x2 background KV pooling/packing and in-place tile refresh."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _pack_autotune_configs() -> list[triton.Config]:
    configs: list[triton.Config] = []
    for block_hd in (512, 1024):
        for num_warps in (2, 4, 8):
            configs.append(
                triton.Config({"BLOCK_HD": block_hd}, num_warps=num_warps, num_stages=1)
            )
    return configs


@triton.autotune(
    configs=_pack_autotune_configs(),
    key=["N_kv_eff", "HD", "N_pool", "PACK_RAW"],
)
@triton.jit
def _bg_pool_pack_kernel(
    JK_ptr,
    JV_ptr,
    KE_ptr,
    VE_ptr,
    FineIdx_ptr,
    Pool4Idx_ptr,
    stride_jb,
    stride_jn,
    stride_eb,
    stride_en,
    stride_p0,
    stride_p1,
    L_txt,
    N_img,
    N_fine_img,
    N_pool,
    N_kv_eff,
    PACK_RAW: tl.constexpr,
    HD: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    # Grid: (N_out, B) — each CTA loops over HD chunks so FineIdx/Pool4Idx load once per token.
    t = tl.program_id(0)
    b = tl.program_id(1)

    jk_base = JK_ptr + b.to(tl.int64) * stride_jb
    jv_base = JV_ptr + b.to(tl.int64) * stride_jb
    ke_row = KE_ptr + b.to(tl.int64) * stride_eb + t.to(tl.int64) * stride_en
    ve_row = VE_ptr + b.to(tl.int64) * stride_eb + t.to(tl.int64) * stride_en

    fine_gen_end = L_txt + N_fine_img
    fine_ref_end = fine_gen_end + N_fine_img
    pool_gen_end = fine_ref_end + N_pool
    n_hd_chunks: tl.constexpr = (HD + BLOCK_HD - 1) // BLOCK_HD
    need_hd_mask: tl.constexpr = (HD % BLOCK_HD) != 0

    if t < fine_ref_end:
        if t < L_txt:
            src_row = t.to(tl.int64)
        else:
            if t < fine_gen_end:
                img_off = L_txt
                idx_pos = t - L_txt
            else:
                img_off = L_txt + N_img
                idx_pos = t - fine_gen_end
            src_row = (img_off + tl.load(FineIdx_ptr + idx_pos)).to(tl.int64)

        src_off_base = src_row * stride_jn
        for c in tl.static_range(n_hd_chunks):
            offs_hd = c * BLOCK_HD + tl.arange(0, BLOCK_HD)
            if need_hd_mask:
                mask_hd = offs_hd < HD
                k_val = tl.load(jk_base + src_off_base + offs_hd, mask=mask_hd, other=0.0)
                v_val = tl.load(jv_base + src_off_base + offs_hd, mask=mask_hd, other=0.0)
                tl.store(ke_row + offs_hd, k_val, mask=mask_hd)
                tl.store(ve_row + offs_hd, v_val, mask=mask_hd)
            else:
                k_val = tl.load(jk_base + src_off_base + offs_hd)
                v_val = tl.load(jv_base + src_off_base + offs_hd)
                tl.store(ke_row + offs_hd, k_val)
                tl.store(ve_row + offs_hd, v_val)
    elif PACK_RAW and t >= N_kv_eff:
        raw_pos = t - N_kv_eff
        p_pos = raw_pos // 4
        sub = raw_pos % 4
        p_ptr = Pool4Idx_ptr + p_pos.to(tl.int64) * stride_p0 + sub.to(tl.int64) * stride_p1
        src_row = (L_txt + tl.load(p_ptr)).to(tl.int64)
        src_off_base = src_row * stride_jn
        for c in tl.static_range(n_hd_chunks):
            offs_hd = c * BLOCK_HD + tl.arange(0, BLOCK_HD)
            if need_hd_mask:
                mask_hd = offs_hd < HD
                k_val = tl.load(jk_base + src_off_base + offs_hd, mask=mask_hd, other=0.0)
                v_val = tl.load(jv_base + src_off_base + offs_hd, mask=mask_hd, other=0.0)
                tl.store(ke_row + offs_hd, k_val, mask=mask_hd)
                tl.store(ve_row + offs_hd, v_val, mask=mask_hd)
            else:
                k_val = tl.load(jk_base + src_off_base + offs_hd)
                v_val = tl.load(jv_base + src_off_base + offs_hd)
                tl.store(ke_row + offs_hd, k_val)
                tl.store(ve_row + offs_hd, v_val)
    else:
        if t < pool_gen_end:
            img_off = L_txt
            p_pos = t - fine_ref_end
        else:
            img_off = L_txt + N_img
            p_pos = t - pool_gen_end

        p_ptr = Pool4Idx_ptr + p_pos.to(tl.int64) * stride_p0
        i0 = (img_off + tl.load(p_ptr + 0 * stride_p1)).to(tl.int64) * stride_jn
        i1 = (img_off + tl.load(p_ptr + 1 * stride_p1)).to(tl.int64) * stride_jn
        i2 = (img_off + tl.load(p_ptr + 2 * stride_p1)).to(tl.int64) * stride_jn
        i3 = (img_off + tl.load(p_ptr + 3 * stride_p1)).to(tl.int64) * stride_jn

        for c in tl.static_range(n_hd_chunks):
            offs_hd = c * BLOCK_HD + tl.arange(0, BLOCK_HD)
            if need_hd_mask:
                mask_hd = offs_hd < HD
                k0 = tl.load(jk_base + i0 + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
                k1 = tl.load(jk_base + i1 + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
                k2 = tl.load(jk_base + i2 + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
                k3 = tl.load(jk_base + i3 + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
                k_mean = (k0 + k1 + k2 + k3) * 0.25

                v0 = tl.load(jv_base + i0 + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
                v1 = tl.load(jv_base + i1 + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
                v2 = tl.load(jv_base + i2 + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
                v3 = tl.load(jv_base + i3 + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
                v_mean = (v0 + v1 + v2 + v3) * 0.25

                tl.store(ke_row + offs_hd, k_mean.to(KE_ptr.dtype.element_ty), mask=mask_hd)
                tl.store(ve_row + offs_hd, v_mean.to(VE_ptr.dtype.element_ty), mask=mask_hd)
            else:
                k0 = tl.load(jk_base + i0 + offs_hd).to(tl.float32)
                k1 = tl.load(jk_base + i1 + offs_hd).to(tl.float32)
                k2 = tl.load(jk_base + i2 + offs_hd).to(tl.float32)
                k3 = tl.load(jk_base + i3 + offs_hd).to(tl.float32)
                k_mean = (k0 + k1 + k2 + k3) * 0.25

                v0 = tl.load(jv_base + i0 + offs_hd).to(tl.float32)
                v1 = tl.load(jv_base + i1 + offs_hd).to(tl.float32)
                v2 = tl.load(jv_base + i2 + offs_hd).to(tl.float32)
                v3 = tl.load(jv_base + i3 + offs_hd).to(tl.float32)
                v_mean = (v0 + v1 + v2 + v3) * 0.25

                tl.store(ke_row + offs_hd, k_mean.to(KE_ptr.dtype.element_ty))
                tl.store(ve_row + offs_hd, v_mean.to(VE_ptr.dtype.element_ty))


@triton.autotune(
    configs=_pack_autotune_configs(),
    key=["N_kv_eff", "HD", "N_pool", "PACK_RAW"],
)
@triton.jit
def _bg_pool_pack_single_kernel(
    J_ptr,
    OUT_ptr,
    FineIdx_ptr,
    Pool4Idx_ptr,
    stride_jb,
    stride_jn,
    stride_eb,
    stride_en,
    stride_p0,
    stride_p1,
    L_txt,
    N_img,
    N_fine_img,
    N_pool,
    N_kv_eff,
    PACK_RAW: tl.constexpr,
    HD: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    # Single-tensor variant for 1x reusable scratch in-place _CacheArena packing.
    t = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)

    j_base = J_ptr + b * stride_jb
    out_row = OUT_ptr + b * stride_eb + t * stride_en

    fine_gen_end = L_txt + N_fine_img
    fine_ref_end = fine_gen_end + N_fine_img
    pool_gen_end = fine_ref_end + N_pool
    n_hd_chunks: tl.constexpr = (HD + BLOCK_HD - 1) // BLOCK_HD
    need_hd_mask: tl.constexpr = (HD % BLOCK_HD) != 0

    if t < fine_ref_end:
        if t < L_txt:
            src_row = t
        else:
            if t < fine_gen_end:
                img_off = L_txt
                idx_pos = t - L_txt
            else:
                img_off = L_txt + N_img
                idx_pos = t - fine_gen_end
            src_row = (img_off + tl.load(FineIdx_ptr + idx_pos)).to(tl.int64)

        src_off_base = src_row * stride_jn
        for c in tl.static_range(n_hd_chunks):
            offs_hd = (c * BLOCK_HD + tl.arange(0, BLOCK_HD)).to(tl.int64)
            if need_hd_mask:
                mask_hd = offs_hd < HD
                val = tl.load(j_base + src_off_base + offs_hd, mask=mask_hd, other=0.0)
                tl.store(out_row + offs_hd, val, mask=mask_hd)
            else:
                val = tl.load(j_base + src_off_base + offs_hd)
                tl.store(out_row + offs_hd, val)
    elif PACK_RAW and t >= N_kv_eff:
        raw_pos = t - N_kv_eff
        p_pos = raw_pos // 4
        sub = raw_pos % 4
        p_ptr = Pool4Idx_ptr + p_pos * stride_p0 + sub * stride_p1
        src_row = (L_txt + tl.load(p_ptr)).to(tl.int64)
        src_off_base = src_row * stride_jn
        for c in tl.static_range(n_hd_chunks):
            offs_hd = (c * BLOCK_HD + tl.arange(0, BLOCK_HD)).to(tl.int64)
            if need_hd_mask:
                mask_hd = offs_hd < HD
                val = tl.load(j_base + src_off_base + offs_hd, mask=mask_hd, other=0.0)
                tl.store(out_row + offs_hd, val, mask=mask_hd)
            else:
                val = tl.load(j_base + src_off_base + offs_hd)
                tl.store(out_row + offs_hd, val)
    else:
        if t < pool_gen_end:
            img_off = L_txt
            p_pos = t - fine_ref_end
        else:
            img_off = L_txt + N_img
            p_pos = t - pool_gen_end

        p_ptr = Pool4Idx_ptr + p_pos * stride_p0
        i0 = (img_off + tl.load(p_ptr + 0 * stride_p1)).to(tl.int64) * stride_jn
        i1 = (img_off + tl.load(p_ptr + 1 * stride_p1)).to(tl.int64) * stride_jn
        i2 = (img_off + tl.load(p_ptr + 2 * stride_p1)).to(tl.int64) * stride_jn
        i3 = (img_off + tl.load(p_ptr + 3 * stride_p1)).to(tl.int64) * stride_jn

        for c in tl.static_range(n_hd_chunks):
            offs_hd = (c * BLOCK_HD + tl.arange(0, BLOCK_HD)).to(tl.int64)
            if need_hd_mask:
                mask_hd = offs_hd < HD
                t0 = tl.load(j_base + i0 + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
                t1 = tl.load(j_base + i1 + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
                t2 = tl.load(j_base + i2 + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
                t3 = tl.load(j_base + i3 + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
                t_mean = (t0 + t1 + t2 + t3) * 0.25
                tl.store(out_row + offs_hd, t_mean.to(OUT_ptr.dtype.element_ty), mask=mask_hd)
            else:
                t0 = tl.load(j_base + i0 + offs_hd).to(tl.float32)
                t1 = tl.load(j_base + i1 + offs_hd).to(tl.float32)
                t2 = tl.load(j_base + i2 + offs_hd).to(tl.float32)
                t3 = tl.load(j_base + i3 + offs_hd).to(tl.float32)
                t_mean = (t0 + t1 + t2 + t3) * 0.25
                tl.store(out_row + offs_hd, t_mean.to(OUT_ptr.dtype.element_ty))


@triton.jit
def _refresh_pooled_tiles_from_raw_kernel(
    K_ptr,
    V_ptr,
    stride_b,
    stride_n,
    PoolGenOff,
    PoolRawOff,
    HD: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    # Pure fixed-config kernel (no autotune) for CUDA Graph capture safety.
    p = tl.program_id(0)
    b = tl.program_id(1)
    k_base = K_ptr + b.to(tl.int64) * stride_b
    v_base = V_ptr + b.to(tl.int64) * stride_b

    raw0 = (PoolRawOff + p * 4 + 0).to(tl.int64) * stride_n
    raw1 = (PoolRawOff + p * 4 + 1).to(tl.int64) * stride_n
    raw2 = (PoolRawOff + p * 4 + 2).to(tl.int64) * stride_n
    raw3 = (PoolRawOff + p * 4 + 3).to(tl.int64) * stride_n
    dst = (PoolGenOff + p).to(tl.int64) * stride_n

    n_hd_chunks: tl.constexpr = (HD + BLOCK_HD - 1) // BLOCK_HD
    need_hd_mask: tl.constexpr = (HD % BLOCK_HD) != 0

    for c in tl.static_range(n_hd_chunks):
        offs_hd = c * BLOCK_HD + tl.arange(0, BLOCK_HD)
        if need_hd_mask:
            m = offs_hd < HD
            k0 = tl.load(k_base + raw0 + offs_hd, mask=m, other=0.0).to(tl.float32)
            k1 = tl.load(k_base + raw1 + offs_hd, mask=m, other=0.0).to(tl.float32)
            k2 = tl.load(k_base + raw2 + offs_hd, mask=m, other=0.0).to(tl.float32)
            k3 = tl.load(k_base + raw3 + offs_hd, mask=m, other=0.0).to(tl.float32)
            v0 = tl.load(v_base + raw0 + offs_hd, mask=m, other=0.0).to(tl.float32)
            v1 = tl.load(v_base + raw1 + offs_hd, mask=m, other=0.0).to(tl.float32)
            v2 = tl.load(v_base + raw2 + offs_hd, mask=m, other=0.0).to(tl.float32)
            v3 = tl.load(v_base + raw3 + offs_hd, mask=m, other=0.0).to(tl.float32)
            tl.store(k_base + dst + offs_hd, ((k0 + k1 + k2 + k3) * 0.25).to(K_ptr.dtype.element_ty), mask=m)
            tl.store(v_base + dst + offs_hd, ((v0 + v1 + v2 + v3) * 0.25).to(V_ptr.dtype.element_ty), mask=m)
        else:
            k0 = tl.load(k_base + raw0 + offs_hd).to(tl.float32)
            k1 = tl.load(k_base + raw1 + offs_hd).to(tl.float32)
            k2 = tl.load(k_base + raw2 + offs_hd).to(tl.float32)
            k3 = tl.load(k_base + raw3 + offs_hd).to(tl.float32)
            v0 = tl.load(v_base + raw0 + offs_hd).to(tl.float32)
            v1 = tl.load(v_base + raw1 + offs_hd).to(tl.float32)
            v2 = tl.load(v_base + raw2 + offs_hd).to(tl.float32)
            v3 = tl.load(v_base + raw3 + offs_hd).to(tl.float32)
            tl.store(k_base + dst + offs_hd, ((k0 + k1 + k2 + k3) * 0.25).to(K_ptr.dtype.element_ty))
            tl.store(v_base + dst + offs_hd, ((v0 + v1 + v2 + v3) * 0.25).to(V_ptr.dtype.element_ty))


@triton.autotune(
    configs=_pack_autotune_configs(),
    key=["N_act_total", "HD"],
)
@triton.jit
def _active_kv_update_kernel(
    Kact_ptr,
    Vact_ptr,
    Keff_ptr,
    Veff_ptr,
    ActiveDstIdx_ptr,
    stride_ab,
    stride_an,
    stride_eb,
    stride_en,
    L_act,
    N_act_total,
    HD: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    row = tl.program_id(0)
    b = tl.program_id(1)

    if row < L_act:
        dst_row = row.to(tl.int64)
    else:
        dst_row = tl.load(ActiveDstIdx_ptr + (row - L_act)).to(tl.int64)

    src_base = b.to(tl.int64) * stride_ab + row.to(tl.int64) * stride_an
    dst_base = b.to(tl.int64) * stride_eb + dst_row * stride_en
    n_hd_chunks: tl.constexpr = (HD + BLOCK_HD - 1) // BLOCK_HD
    need_hd_mask: tl.constexpr = (HD % BLOCK_HD) != 0

    for c in tl.static_range(n_hd_chunks):
        offs_hd = c * BLOCK_HD + tl.arange(0, BLOCK_HD)
        if need_hd_mask:
            mask_hd = offs_hd < HD
            k_val = tl.load(Kact_ptr + src_base + offs_hd, mask=mask_hd, other=0.0)
            v_val = tl.load(Vact_ptr + src_base + offs_hd, mask=mask_hd, other=0.0)
            tl.store(Keff_ptr + dst_base + offs_hd, k_val, mask=mask_hd)
            tl.store(Veff_ptr + dst_base + offs_hd, v_val, mask=mask_hd)
        else:
            k_val = tl.load(Kact_ptr + src_base + offs_hd)
            v_val = tl.load(Vact_ptr + src_base + offs_hd)
            tl.store(Keff_ptr + dst_base + offs_hd, k_val)
            tl.store(Veff_ptr + dst_base + offs_hd, v_val)


def triton_bg_pool_pack(
    joint_k: torch.Tensor,
    joint_v: torch.Tensor,
    fine_gen_idx: torch.Tensor,
    pool4_idx: torch.Tensor,
    *,
    l_txt: int = 512,
    n_img: int | None = None,
    out_k: torch.Tensor | None = None,
    out_v: torch.Tensor | None = None,
    pack_pool_gen_raw: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton pack of [text | fine_gen | fine_ref | pool2x2_gen | pool2x2_ref (| pool_gen_raw)]."""
    if joint_k.ndim != 4 or joint_v.shape != joint_k.shape:
        raise ValueError(f"Expected matching 4D [B, N_full, H, D] tensors, got {joint_k.shape} and {joint_v.shape}")
    B, N_full, H, D = joint_k.shape
    if joint_k.stride(2) != D or joint_k.stride(3) != 1:
        joint_k = joint_k.contiguous()
    if joint_v.stride(2) != D or joint_v.stride(3) != 1:
        joint_v = joint_v.contiguous()

    if n_img is None:
        rem = N_full - l_txt
        if rem < 0 or rem % 2 != 0:
            raise ValueError(f"Cannot infer n_img from N_full={N_full}, l_txt={l_txt}")
        n_img = rem // 2
    if l_txt + 2 * n_img != N_full:
        raise ValueError(f"N_full={N_full} != l_txt({l_txt}) + 2*n_img({n_img})")

    n_fine_img = int(fine_gen_idx.numel())
    n_pool = int(pool4_idx.shape[0])
    if pool4_idx.ndim != 2 or (n_pool > 0 and pool4_idx.shape[1] != 4):
        raise ValueError(f"Expected pool4_idx [N_pool, 4], got {pool4_idx.shape}")
    n_kv_eff = l_txt + 2 * n_fine_img + 2 * n_pool
    n_out = n_kv_eff + (4 * n_pool if pack_pool_gen_raw else 0)

    if out_k is None:
        out_k = torch.empty((B, n_out, H, D), dtype=joint_k.dtype, device=joint_k.device)
    if out_v is None:
        out_v = torch.empty((B, n_out, H, D), dtype=joint_v.dtype, device=joint_v.device)
    if out_k.shape != (B, n_out, H, D) or out_v.shape != (B, n_out, H, D):
        raise ValueError(f"out_k/out_v shape mismatch: expected {(B, n_out, H, D)}, got {out_k.shape}/{out_v.shape}")
    if out_k.stride(2) != D or out_k.stride(3) != 1 or out_v.stride(2) != D or out_v.stride(3) != 1:
        raise ValueError("out_k/out_v must have contiguous [H, D] innermost dims")

    HD = H * D
    grid = (n_out, B)
    with torch.cuda.device(joint_k.device):
        _bg_pool_pack_kernel[grid](
            joint_k,
            joint_v,
            out_k,
            out_v,
            fine_gen_idx,
            pool4_idx,
            int(joint_k.stride(0)),
            int(joint_k.stride(1)),
            int(out_k.stride(0)),
            int(out_k.stride(1)),
            int(pool4_idx.stride(0)) if n_pool > 0 else 0,
            int(pool4_idx.stride(1)) if n_pool > 0 else 0,
            L_txt=int(l_txt),
            N_img=int(n_img),
            N_fine_img=n_fine_img,
            N_pool=n_pool,
            N_kv_eff=n_kv_eff,
            PACK_RAW=bool(pack_pool_gen_raw),
            HD=HD,
        )
    return out_k, out_v


def triton_bg_pool_pack_single(
    joint_t: torch.Tensor,
    fine_gen_idx: torch.Tensor,
    pool4_idx: torch.Tensor,
    *,
    l_txt: int = 512,
    n_img: int | None = None,
    out: torch.Tensor | None = None,
    pack_pool_gen_raw: bool = False,
) -> torch.Tensor:
    """Single-tensor Triton pack of [text | fine_gen | fine_ref | pool2x2_gen | pool2x2_ref (| pool_gen_raw)]."""
    if joint_t.ndim != 4:
        raise ValueError(f"Expected 4D [B, N_full, H, D] tensor, got {joint_t.shape}")
    B, N_full, H, D = joint_t.shape
    if joint_t.stride(2) != D or joint_t.stride(3) != 1:
        joint_t = joint_t.contiguous()

    if n_img is None:
        rem = N_full - l_txt
        if rem < 0 or rem % 2 != 0:
            raise ValueError(f"Cannot infer n_img from N_full={N_full}, l_txt={l_txt}")
        n_img = rem // 2
    if l_txt + 2 * n_img != N_full:
        raise ValueError(f"N_full={N_full} != l_txt({l_txt}) + 2*n_img({n_img})")

    n_fine_img = int(fine_gen_idx.numel())
    n_pool = int(pool4_idx.shape[0])
    if pool4_idx.ndim != 2 or (n_pool > 0 and pool4_idx.shape[1] != 4):
        raise ValueError(f"Expected pool4_idx [N_pool, 4], got {pool4_idx.shape}")
    n_kv_eff = l_txt + 2 * n_fine_img + 2 * n_pool
    n_out = n_kv_eff + (4 * n_pool if pack_pool_gen_raw else 0)

    if out is None:
        out = torch.empty((B, n_out, H, D), dtype=joint_t.dtype, device=joint_t.device)
    if out.shape != (B, n_out, H, D):
        raise ValueError(f"out shape mismatch: expected {(B, n_out, H, D)}, got {out.shape}")
    if out.stride(2) != D or out.stride(3) != 1:
        raise ValueError("out must have contiguous [H, D] innermost dims")

    HD = H * D
    grid = (n_out, B)
    with torch.cuda.device(joint_t.device):
        _bg_pool_pack_single_kernel[grid](
            joint_t,
            out,
            fine_gen_idx,
            pool4_idx,
            int(joint_t.stride(0)),
            int(joint_t.stride(1)),
            int(out.stride(0)),
            int(out.stride(1)),
            int(pool4_idx.stride(0)) if n_pool > 0 else 0,
            int(pool4_idx.stride(1)) if n_pool > 0 else 0,
            L_txt=int(l_txt),
            N_img=int(n_img),
            N_fine_img=n_fine_img,
            N_pool=n_pool,
            N_kv_eff=n_kv_eff,
            PACK_RAW=bool(pack_pool_gen_raw),
            HD=HD,
        )
    return out


def triton_refresh_pooled_tiles_from_raw(
    storage_k: torch.Tensor,
    storage_v: torch.Tensor,
    *,
    pool_gen_off: int,
    pool_raw_off: int,
    n_pool: int,
) -> None:
    """In-place CUDA-Graph-safe refresh of pool_gen[p] = mean4(pool_gen_raw[4*p : 4*p+4])."""
    if n_pool <= 0:
        return
    B, _, H, D = storage_k.shape
    if storage_k.stride(2) != D or storage_k.stride(3) != 1 or storage_v.stride() != storage_k.stride():
        raise ValueError("storage_k and storage_v must share contiguous [H, D] innermost dims")
    if pool_raw_off < pool_gen_off + 2 * n_pool:
        raise ValueError(
            f"pool_raw_off={pool_raw_off} overlaps pooled area ending at {pool_gen_off + 2 * n_pool}"
        )
    HD = H * D
    grid = (int(n_pool), B)
    with torch.cuda.device(storage_k.device):
        _refresh_pooled_tiles_from_raw_kernel[grid](
            storage_k,
            storage_v,
            int(storage_k.stride(0)),
            int(storage_k.stride(1)),
            int(pool_gen_off),
            int(pool_raw_off),
            HD=HD,
            BLOCK_HD=1024,
            num_warps=4,
            num_stages=1,
        )


def triton_active_kv_update(
    k_act: torch.Tensor,
    v_act: torch.Tensor,
    k_eff: torch.Tensor,
    v_eff: torch.Tensor,
    active_dst_idx: torch.Tensor,
    *,
    l_act: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update only L_act text rows and K active gen rows in pre-packed k_eff/v_eff."""
    if k_act.ndim != 4 or v_act.shape != k_act.shape:
        raise ValueError(f"Shape mismatch: k_act={k_act.shape}, v_act={v_act.shape}")
    if not k_act.is_contiguous() or not v_act.is_contiguous():
        k_act = k_act.contiguous()
        v_act = v_act.contiguous()

    B, N_act_total, H, D = k_act.shape
    K = int(active_dst_idx.numel())
    if N_act_total != l_act + K:
        raise ValueError(f"Expected N_act_total == l_act({l_act}) + K({K}), got {N_act_total}")

    HD = H * D
    grid = (N_act_total, B)
    with torch.cuda.device(k_act.device):
        _active_kv_update_kernel[grid](
            k_act,
            v_act,
            k_eff,
            v_eff,
            active_dst_idx,
            k_act.stride(0),
            k_act.stride(1),
            k_eff.stride(0),
            k_eff.stride(1),
            L_act=l_act,
            N_act_total=N_act_total,
            HD=HD,
        )
    return k_eff, v_eff
