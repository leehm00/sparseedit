import pytest
import torch
from diffusers import QwenImageTransformer2DModel
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from track_h_qwen.frozen.qwen_image import sparseedit_native_runtime as native
from track_h_qwen.frozen.qwen_image.sparseedit_qwen_kernels import submit_rotated_kv


def arena_fixture(device, dtype, *, image_tokens, heads, dim):
    torch.manual_seed(110)
    masks = {"positive": torch.tensor([[True, False, True, True]], device=device),
             "negative": None}
    arena = native.QwenCacheArena(masks, {"positive": 4, "negative": 1}, attention="varlen")
    reference = {}
    for name, text in arena.lengths.items():
        key, value = (torch.randn(1, image_tokens + text, heads, dim, dtype=dtype, device=device)
                      for _ in range(2))
        arena.store(name, 0, key, value, image_tokens=image_tokens,
                    generated_tokens=image_tokens // 2, text_tokens=text)
        indices = [0, 2, 3, *range(4, 4 + image_tokens)] if name == "positive" else slice(None)
        reference[name] = (key[:, indices], value[:, indices])
    return arena, reference


def branch_attention(query, key, value):
    return F.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
    ).transpose(1, 2)


def test_packed_layout_and_branch_local_scatter():
    arena, reference = arena_fixture("cpu", torch.float32, image_tokens=8, heads=2, dim=16)
    state = arena.require("joint", 0)
    assert arena.attention_mask is None
    assert arena.context_lengths == (11, 9)
    assert state.key.shape == (1, 20, 2, 16)
    for branch, (key, value) in reference.items():
        torch.testing.assert_close(arena.require(branch, 0).key, key, rtol=0, atol=0)
        torch.testing.assert_close(arena.require(branch, 0).value, value, rtol=0, atol=0)
    offsets = arena.offsets(torch.tensor([0, 2]), "joint")
    assert offsets.tolist() == [[3, 5], [12, 14]]
    before = state.key.clone()
    active = torch.randn(2, 2, 2, 16)
    submit_rotated_kv(active, active, state.key, state.value, None, offsets,
                      rotate=lambda key, _freq: key, packed=True)
    before.index_copy_(1, offsets.flatten(), active.flatten(0, 1)[None])
    torch.testing.assert_close(state.key, before, rtol=0, atol=0)


def test_unmasked_packed_attention_matches_serial_cpu(monkeypatch):
    arena, reference = arena_fixture("cpu", torch.float32, image_tokens=8, heads=2, dim=16)
    query = torch.randn(2, 5, 2, 16)
    monkeypatch.setattr(native, "dispatch_attention_fn",
                        lambda *_a, **_kw: pytest.fail("compact attention used dispatch"))
    output = arena.attend("joint", query, arena.require("joint", 0),
                          arena.query_cumulative(query.shape[1], query.device))
    expected = torch.cat([branch_attention(query[i:i + 1], *kv)
                          for i, kv in enumerate(reference.values())])
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def compact_plan_fixture(device, dtype, *, attention="varlen"):
    torch.manual_seed(110)
    model = QwenImageTransformer2DModel(
        patch_size=1, in_channels=4, out_channels=4, num_layers=2,
        attention_head_dim=16, num_attention_heads=2, joint_attention_dim=12,
        axes_dims_rope=(4, 6, 6),
    ).eval().to(device=device, dtype=dtype)
    hidden = torch.rand(1, 8, 4, device=device, dtype=dtype)
    text = {name: torch.rand(1, length, 12, device=device, dtype=dtype)
            for name, length in (("positive", 5), ("negative", 2))}
    masks = {"positive": torch.tensor([[True, False, True, True, False]], device=device),
             "negative": None}
    shapes = [[(1, 2, 2), (1, 2, 2)]]
    timestep = torch.tensor([0.5], device=device)
    arena = native.QwenCacheArena(masks, {name: t.shape[1] for name, t in text.items()}, attention=attention)
    dense_cache = native.QwenSparseKVCache("ready")
    calls = {}
    for branch, embeddings in text.items():
        calls[branch] = dict(branch=branch, generated_tokens=4, encoder_hidden_states=embeddings,
                             encoder_hidden_states_mask=masks[branch], timestep=timestep, img_shapes=shapes)
        for cache in (arena, dense_cache):
            native.qwen_sparse_model_call(
                model, mode="dense", cache=cache, hidden_states=hidden, **calls[branch],
            )
    return model, hidden, shapes, timestep, arena, dense_cache, calls


@torch.inference_mode()
def test_compact_model_uses_packed_queries_and_original_rope(monkeypatch):
    model, hidden, shapes, timestep, arena, reference, calls = compact_plan_fixture("cpu", torch.float32)
    indices = torch.tensor([2, 0])
    expected = [
        native.qwen_sparse_model_call(
            model, mode="sparse", cache=reference, active_indices=indices, freeze_text=True,
            full_img_shapes=shapes, hidden_states=hidden.index_select(1, indices), **call,
        )
        for call in calls.values()
    ]
    monkeypatch.setattr(native, "dispatch_attention_fn",
                        lambda *_a, **_kw: pytest.fail("compact Qwen block used masked attention dispatch"))
    plan = native.QwenCompactPlan(model, arena, shapes, hidden, indices.numel(), timestep)
    plan.bind(hidden, indices, timestep)
    result = plan.forward("joint")
    torch.testing.assert_close(result, torch.cat(expected), rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires one locked CUDA device")
@pytest.mark.parametrize("active_rows,image_tokens,heads", [
    (13, 64, 2), (230, 4608, 24), (461, 4608, 24), (806, 4608, 24), (819, 8192, 24),
])
@torch.inference_mode()
def test_cuda_varlen_attention_is_within_one_bf16_ulp(active_rows, image_tokens, heads):
    assert torch.cuda.device_count() == 1
    arena, reference = arena_fixture("cuda", torch.bfloat16, image_tokens=image_tokens, heads=heads, dim=128)
    query = torch.randn(2, active_rows, heads, 128, device="cuda", dtype=torch.bfloat16)
    cumulative = arena.query_cumulative(active_rows, query.device)
    state = arena.require("joint", 0)
    one_query_cumulative = torch.tensor([0, active_rows], device="cuda", dtype=torch.int32)
    native_b1 = []
    for i, (key, value) in enumerate(reference.values()):
        count = key.shape[1]
        one_key_cumulative = torch.tensor([0, count], device="cuda", dtype=torch.int32)
        native_b1.append(torch.ops.aten._flash_attention_forward(
            query[i], key[0], value[0], one_query_cumulative, one_key_cumulative,
            active_rows, count, 0.0, False, False,
        )[0])
    expected = torch.stack(native_b1)
    arena.attend("joint", query, state, cumulative)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = arena.attend("joint", query, state, cumulative)
    graph.replay()
    assert torch.isfinite(captured).all()
    lower = torch.nextafter(expected, torch.full_like(expected, -torch.inf))
    upper = torch.nextafter(expected, torch.full_like(expected, torch.inf))
    violations = ((captured < lower) | (captured > upper)).sum().item()
    assert violations == 0, f"{violations} FlashAttention-2 values exceeded 1 BF16 ULP"
    if (active_rows, image_tokens, heads) == (461, 4608, 24):
        # At production occupancy SDPA also selects its single FA2 kernel.
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            standard = torch.cat([branch_attention(query[i:i + 1], *kv)
                                  for i, kv in enumerate(reference.values())])
        torch.testing.assert_close(captured, standard, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires one locked CUDA device")
@torch.inference_mode()
def test_cuda_shared_pool_replay_in_alternating_budget_order():
    assert torch.cuda.device_count() == 1
    model, hidden, shapes, timestep, arena, *_ = compact_plan_fixture("cuda", torch.bfloat16)
    pool = torch.cuda.graph_pool_handle()
    plans = {
        count: native.QwenCompactPlan(model, arena, shapes, hidden, count, timestep, graph_pool=pool)
        for count in (2, 3)
    }
    for step, indices in enumerate(([0, 1], [1, 2, 3], [0, 2, 3], [1, 3], [0, 1, 2])):
        plan = plans[len(indices)]
        plan.bind(hidden + step, torch.tensor(indices, device="cuda"), timestep / (1 + step))
        eager = plan.forward("joint")
        replayed = plan.replay("joint")
        torch.testing.assert_close(replayed, eager, rtol=0, atol=0)
    assert all(plan.graph_pool == pool for plan in plans.values())
    assert [plan.replays["joint"] for plan in plans.values()] == [2, 3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires one locked CUDA device")
@torch.inference_mode()
def test_h11_backend_scope_during_graph_capture_and_replay():
    from h11_qwen_attention import compact_backend
    original = native.QwenCompactPlan.forward
    flags = torch.backends.cuda.flash_sdp_enabled()
    outputs = []
    for layout, backend in (("varlen", None), ("masked", None), ("masked", "EFFICIENT_ATTENTION")):
        model, hidden, shapes, timestep, arena, *_ = compact_plan_fixture("cuda", torch.bfloat16, attention=layout)
        plan = native.QwenCompactPlan(model, arena, shapes, hidden, 2, timestep)
        observed = {}
        with compact_backend(backend, observed):
            plan.bind(hidden, torch.tensor([0, 2], device="cuda"), timestep)
            plan.replay("joint")
            plan.bind(hidden, torch.tensor([1, 3], device="cuda"), timestep)
            outputs.append(plan.replay("joint").clone())
        assert observed["layout"] == layout
        assert native.QwenCompactPlan.forward is original and torch.backends.cuda.flash_sdp_enabled() == flags
    for result in outputs[1:]:
        torch.testing.assert_close(result, outputs[0], rtol=.05, atol=.02)
