"""CPU checks for the method-level ReTopK semantics."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retopk import ReTopKConfig, ReTopKState, exact_topk_attention


def same_support(left: torch.Tensor, right: torch.Tensor) -> bool:
    return torch.equal(left.sort(dim=-1).values, right.sort(dim=-1).values)


def main() -> None:
    torch.manual_seed(7)
    heads, kv_heads, length, dim = 4, 2, 64, 16
    top_k, cache_size = 8, 4
    query = torch.randn(heads, dim)
    keys = torch.randn(kv_heads, length, dim)
    values = torch.randn_like(keys)
    exact_output, exact_support = exact_topk_attention(
        query, keys, values, top_k
    )

    # Construct a cache whose recalled candidates contain the exact support.
    cached_queries = F.normalize(
        query[:, None, :] + 1.0e-3 * torch.randn(heads, cache_size, dim), dim=-1
    )
    cached_supports = exact_support[:, None, :].expand(-1, cache_size, -1).clone()
    config = ReTopKConfig(
        top_k=top_k,
        cache_size=cache_size,
        reuse_count=2,
        recent_window=4,
        similarity_threshold=0.0,
        refresh_interval=0,
    )
    state = ReTopKState(config, cached_queries, cached_supports)
    reuse = state.step(query, keys, values)
    assert set(reuse.route) == {"reuse"}
    assert same_support(reuse.support, exact_support)
    torch.testing.assert_close(reuse.output, exact_output, atol=2e-6, rtol=2e-6)
    assert torch.all(reuse.candidate_sizes >= top_k)
    assert torch.all(reuse.candidate_sizes <= config.reuse_count * top_k + 4)

    # A high threshold forces the Exact Top-K fallback.
    fallback_config = ReTopKConfig(
        top_k=top_k,
        cache_size=cache_size,
        reuse_count=2,
        recent_window=4,
        similarity_threshold=1.1,
        refresh_interval=0,
    )
    fallback = ReTopKState(
        fallback_config, cached_queries, cached_supports
    ).step(query, keys, values)
    assert set(fallback.route) == {"exact"}
    assert same_support(fallback.support, exact_support)
    torch.testing.assert_close(fallback.output, exact_output, atol=2e-6, rtol=2e-6)

    # Refresh is disabled on the first decoding step and exact on step T_r.
    refresh_config = ReTopKConfig(
        top_k=top_k,
        cache_size=cache_size,
        reuse_count=2,
        recent_window=4,
        similarity_threshold=0.0,
        refresh_interval=1,
    )
    refresh_state = ReTopKState(refresh_config, cached_queries, cached_supports)
    assert set(refresh_state.step(query, keys, values).route) == {"reuse"}
    assert set(refresh_state.step(query, keys, values).route) == {"exact"}
    print("PASS: recall, rerank, fallback, refresh, and cache update")


if __name__ == "__main__":
    main()
