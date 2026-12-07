# SPDX-License-Identifier: Apache-2.0
"""Fused Qwen complex RoPE and scatter into aligned CFG K/V slabs."""

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def submit(
        key, value, cache_k, cache_v, freq, offsets,
        HEADS: tl.constexpr, DIM: tl.constexpr, ROWS: tl.constexpr,
        CONTEXT: tl.constexpr, LANES: tl.constexpr, PACKED: tl.constexpr,
    ):
        task = tl.program_id(0)
        head = task % HEADS
        row = task // HEADS % ROWS
        branch = task // (HEADS * ROWS)
        pair = tl.arange(0, LANES)
        even = 2 * pair
        valid = even < DIM
        src = task * DIM + even
        if PACKED:
            slot = tl.load(offsets + branch * ROWS + row)
        else:
            slot = branch * CONTEXT + tl.load(offsets + row)
        dst = (slot * HEADS + head) * DIM + even
        phase = row * DIM + even
        real = tl.load(key + src, valid, other=0).to(tl.float32)
        imag = tl.load(key + src + 1, valid, other=0).to(tl.float32)
        cos = tl.load(freq + phase, valid, other=0)
        sin = tl.load(freq + phase + 1, valid, other=0)
        tl.store(cache_k + dst, real * cos - imag * sin, valid)
        tl.store(cache_k + dst + 1, real * sin + imag * cos, valid)
        tl.store(cache_v + dst, tl.load(value + src, valid, other=0), valid)
        tl.store(cache_v + dst + 1, tl.load(value + src + 1, valid, other=0), valid)

    return submit


def submit_rotated_kv(key, value, cache_k, cache_v, freqs, offsets, *, rotate, packed=False):
    if key.device.type == "cuda":
        import triton

        batch, rows, heads, dim = key.shape
        if not all(t.is_contiguous() for t in (key, value, cache_k, cache_v, freqs, offsets)):
            raise ValueError("Qwen fused KV submission requires contiguous rows")
        _kernel()[(batch * rows * heads,)](
            key, value, cache_k, cache_v, torch.view_as_real(freqs), offsets,
            heads, dim, rows, cache_k.shape[1], triton.next_power_of_2(dim // 2),
            packed, num_warps=1, enable_fp_fusion=False,
        )
    elif packed:
        cache_k.index_copy_(1, offsets.flatten(), rotate(key, freqs).flatten(0, 1)[None])
        cache_v.index_copy_(1, offsets.flatten(), value.flatten(0, 1)[None])
    else:
        cache_k.index_copy_(1, offsets, rotate(key, freqs))
        cache_v.index_copy_(1, offsets, value)
