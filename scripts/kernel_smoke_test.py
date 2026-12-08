"""Numerical checks for the optimized CUDA/Triton reuse path."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retopk.triton_ops import (
    candidate_qk,
    candidate_topk_softmax_sv_update_cache,
    fused_cosine_single_kernel_sort_union,
)
from retopk import ReTopKConfig, ReTopKState
from retopk.cuda_decode import fused_step
from retopk.selection import TokenAttention


def next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


def check_mixed_routing(query, keys, values, *, grouped=False, chunked=False):
    cfg = ReTopKConfig(top_k=8, cache_size=4, reuse_count=2, recent_window=4,
                       similarity_threshold=0.7, refresh_interval=0)
    variants = torch.stack((query, query.roll(1, -1), -query)) if chunked else None
    attention = TokenAttention(query, keys, values, grouped=grouped, chunk_queries=variants,
                               chunk_length=257 if chunked else None)
    units, dim = attention.routing_query.shape
    historical = torch.randn(units, cfg.cache_size, dim, device=query.device)
    historical[::2, 0] = attention.routing_query[::2]
    supports = torch.stack([torch.randperm(keys.shape[1] - 8, device=query.device)[:cfg.top_k]
                            for _ in range(units * cfg.cache_size)]).reshape(units, cfg.cache_size, -1)
    reference = ReTopKState(cfg, historical, supports)
    actual = ReTopKState(cfg, historical, supports)
    output, _ = fused_step(actual, attention, None)
    expected = reference._step(attention)
    assert set(expected.route) == {"reuse", "exact"}
    torch.testing.assert_close(output, expected.output, atol=0.01, rtol=0.01)
    assert torch.equal(actual.support_cache.sort(-1).values, reference.support_cache.sort(-1).values)
    torch.testing.assert_close(actual.query_cache, reference.query_cache)
    assert torch.equal(actual.cache_pointer, reference.cache_pointer)
    assert actual.decode_step == reference.decode_step


def main() -> None:
    if not torch.cuda.is_available():
        print("SKIP: CUDA is not available")
        return

    torch.manual_seed(11)
    device = torch.device("cuda")
    heads, kv_heads, length, dim = 4, 2, 1024, 64
    cache_size, reuse_count, top_k, window = 8, 2, 32, 8
    groups = heads // kv_heads
    capacity = reuse_count * top_k + window

    query = torch.randn(heads, dim, device=device, dtype=torch.bfloat16)
    query_cache = F.normalize(
        torch.randn(heads, cache_size, dim, device=device, dtype=torch.float32),
        dim=-1,
    ).to(torch.bfloat16)
    index_cache = torch.randint(
        0, length - window, (heads, cache_size, top_k), device=device
    )
    keys = torch.randn(
        kv_heads, length, dim, device=device, dtype=torch.bfloat16
    )
    values = torch.randn_like(keys)
    workspace = torch.empty(
        heads,
        next_power_of_two(capacity),
        device=device,
        dtype=torch.int32,
    )

    maximum_similarity, candidates, counts = (
        fused_cosine_single_kernel_sort_union(
            query,
            query_cache,
            index_cache,
            workspace,
            context_length=length,
            reuse_count=reuse_count,
            recent_window=window,
            capacity=capacity,
        )
    )
    torch.cuda.synchronize()

    normalized_query = F.normalize(query.float(), dim=-1)
    similarities = torch.einsum(
        "hd,hcd->hc", normalized_query, query_cache.float()
    )
    torch.testing.assert_close(
        maximum_similarity, similarities.max(dim=-1).values, atol=2e-3, rtol=2e-3
    )
    recalled_slots = similarities.topk(reuse_count, dim=-1).indices
    recent = torch.arange(length - window, length, device=device)
    for head in range(heads):
        expected = torch.unique(
            torch.cat((index_cache[head, recalled_slots[head]].reshape(-1), recent))
        ).sort().values
        actual = candidates[head, : counts[head]].sort().values
        assert torch.equal(actual, expected), "candidate union mismatch"

    scores = candidate_qk(
        query,
        candidates,
        counts,
        keys,
        groups=groups,
        scaling=dim**-0.5,
    )
    for head in range(heads):
        count = int(counts[head])
        kv_head = head // groups
        expected = torch.mv(
            keys[kv_head, candidates[head, :count]].float(), query[head].float()
        ) * (dim**-0.5)
        torch.testing.assert_close(
            scores[head, :count], expected, atol=3e-3, rtol=3e-3
        )

    updated_queries = query_cache.clone()
    updated_supports = index_cache.clone()
    cache_pointers = torch.zeros(heads, device=device, dtype=torch.long)
    output = candidate_topk_softmax_sv_update_cache(
        query,
        scores,
        candidates,
        counts,
        values,
        cache_pointers,
        updated_queries,
        updated_supports,
        groups=groups,
        top_k=top_k,
    )
    torch.cuda.synchronize()

    for head in range(heads):
        count = int(counts[head])
        selected_positions = scores[head, :count].topk(top_k).indices
        selected = candidates[head, selected_positions]
        actual = updated_supports[head, 0].sort().values
        assert torch.equal(actual, selected.sort().values), "reranked support mismatch"
        weights = torch.softmax(scores[head, selected_positions], dim=-1)
        expected = torch.mv(
            values[head // groups, selected].float().T, weights
        ).to(output.dtype)
        torch.testing.assert_close(output[head], expected, atol=2e-2, rtol=2e-2)

    expected_queries = F.normalize(query.float(), dim=-1)
    torch.testing.assert_close(
        updated_queries[:, 0].float(), expected_queries, atol=4e-3, rtol=4e-3
    )
    assert torch.equal(cache_pointers, torch.ones_like(cache_pointers))
    for grouped in (False, True):
        for chunked in (False, True):
            check_mixed_routing(query, keys, values, grouped=grouped, chunked=chunked)
    print("PASS: fused recall/union, QK, rerank, Softmax-SV, and cache update")


if __name__ == "__main__":
    main()
