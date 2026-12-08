"""Readable PyTorch reference for ReTopK decoding attention.

This implementation favors clarity over speed.  It exposes the same three
decisions as the optimized kernels: recall cached supports, rerank the compact
candidate set with current-query scores, and fall back/refresh with Exact
Top-K when required.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isnan
from numbers import Integral, Real

import torch
import torch.nn.functional as F

from .selection import TokenAttention


@dataclass(frozen=True)
class ReTopKConfig:
    """Selection budget, query cache, similarity fallback and exact refresh settings."""

    top_k: int = 512
    cache_size: int = 32
    reuse_count: int = 4
    recent_window: int = 32
    similarity_threshold: float = 0.85
    refresh_interval: int = 128

    def __post_init__(self) -> None:
        for name in ("top_k", "cache_size", "reuse_count", "recent_window", "refresh_interval"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer")
        threshold = self.similarity_threshold
        if isinstance(threshold, bool) or not isinstance(threshold, Real) or isnan(threshold):
            raise ValueError("similarity_threshold must be a number other than NaN")
        if self.top_k <= 0 or self.cache_size <= 0:
            raise ValueError("top_k and cache_size must be positive")
        if not 1 <= self.reuse_count <= self.cache_size:
            raise ValueError("reuse_count must be in [1, cache_size]")
        if self.recent_window < 0 or self.refresh_interval < 0:
            raise ValueError("window and refresh interval must be nonnegative")


@dataclass
class StepResult:
    output: torch.Tensor
    support: torch.Tensor
    route: tuple[str, ...]
    maximum_similarity: torch.Tensor
    candidate_sizes: torch.Tensor


def exact_topk_attention(
    query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, top_k: int,
    *, grouped: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Top-K for one token, optionally sharing indices within each KV group."""
    attn = TokenAttention(query, keys, values, grouped=grouped)
    if not 1 <= top_k <= attn.length:
        raise ValueError("top_k must be in [1, context length]")
    heads, supports = [], []
    for unit in range(attn.units):
        scores, indices = attn.select(unit, top_k)
        heads.append(attn.output(unit, scores, indices))
        supports.append(indices)
    return torch.cat(heads), torch.stack(supports)


class ReTopKState:
    """Per-layer FIFO with one bounded cache per selection unit (head or KV group)."""

    def __init__(
        self,
        config: ReTopKConfig,
        query_cache: torch.Tensor,
        support_cache: torch.Tensor,
    ) -> None:
        if query_cache.ndim != 3:
            raise ValueError("query_cache must have shape [H, C, D]")
        num_heads, cache_size, _ = query_cache.shape
        expected = (num_heads, cache_size, config.top_k)
        if cache_size != config.cache_size or support_cache.shape != expected:
            raise ValueError(f"support_cache must have shape {expected}")
        if query_cache.device != support_cache.device:
            raise ValueError("query and support caches must be on the same device")
        self.config = config
        self.query_cache = F.normalize(query_cache.float(), dim=-1)
        self.support_cache = support_cache.long().clone()
        self.cache_pointer = torch.zeros(
            num_heads, dtype=torch.long, device=query_cache.device
        )
        self.decode_step = 0
        self.valid_entries = cache_size

    @classmethod
    def from_prefill_tail(
        cls,
        config: ReTopKConfig,
        queries: torch.Tensor,
        supports: torch.Tensor,
    ) -> "ReTopKState":
        """Initialize from the final C eligible prefill tokens.

        Args:
            queries: ``[T, H, D]`` prefill queries.
            supports: ``[T, H, K]`` corresponding Exact Top-K supports.
        """
        if queries.ndim != 3 or supports.ndim != 3 or queries.shape[:2] != supports.shape[:2]:
            raise ValueError("prefill queries and supports must have matching [T,H] dimensions")
        if queries.shape[0] < config.cache_size:
            raise ValueError("prefill tensors contain fewer than C tokens")
        query_tail = queries[-config.cache_size :].permute(1, 0, 2).contiguous()
        support_tail = supports[-config.cache_size :].permute(1, 0, 2).contiguous()
        return cls(config, query_tail, support_tail)

    @classmethod
    def empty(cls, config, query):
        """Create an unpopulated FIFO for short prompts or streaming startup."""
        units, dim = query.shape
        q = query.new_zeros(units, config.cache_size, dim)
        ids = torch.zeros(units, config.cache_size, config.top_k, dtype=torch.long, device=q.device)
        state = cls(config, q, ids)
        state.valid_entries = 0
        return state

    def _record(self, query, support):
        units = torch.arange(query.shape[0], device=query.device)
        self.query_cache[units, self.cache_pointer] = F.normalize(query.float(), dim=-1)
        self.support_cache[units, self.cache_pointer] = support
        self.cache_pointer = (self.cache_pointer + 1) % self.config.cache_size
        self.valid_entries = min(self.valid_entries + 1, self.config.cache_size)

    def seed(self, attention):
        """Record an eligible causal prefill support without advancing the decode clock."""
        ids = torch.stack([attention.select(i, self.config.top_k)[1] for i in range(attention.units)])
        self._record(attention.routing_query, ids)

    def step(self, query, keys, values, *, grouped=False) -> StepResult:
        """Decode one token from the complete KV prefix, including the current token."""
        return self._step(TokenAttention(query, keys, values, grouped=grouped))

    def _step(self, attention):
        cfg = self.config
        query = attention.routing_query
        if query.shape != (self.query_cache.shape[0], self.query_cache.shape[2]):
            raise ValueError("query has an incompatible number of selection units or head dimension")
        warm = self.valid_entries == cfg.cache_size
        refresh = cfg.refresh_interval > 0 and self.decode_step > 0 and self.decode_step % cfg.refresh_interval == 0
        maximum = query.new_full((attention.units,), -torch.inf)
        if warm:
            similarities = torch.einsum("hd,hcd->hc", F.normalize(query, dim=-1), self.query_cache)
            maximum, _ = similarities.max(dim=-1)
            recalled = similarities.topk(cfg.reuse_count, dim=-1).indices
        recent = torch.arange(max(0, attention.length - cfg.recent_window), attention.length,
                              device=query.device)
        outputs, supports, counts, routes = [], [], [], []
        use_reuse = (maximum >= cfg.similarity_threshold).tolist() if warm and not refresh else [False] * attention.units
        for unit, reuse in enumerate(use_reuse):
            candidates = None
            if reuse:
                historical = self.support_cache[unit, recalled[unit]].flatten()
                candidates = torch.unique(torch.cat((historical, recent)))
            scores, ids = attention.select(unit, min(cfg.top_k, attention.length), candidates)
            outputs.append(attention.output(unit, scores, ids))
            supports.append(ids)
            counts.append(candidates.numel() if reuse else attention.length)
            routes.append("reuse" if reuse else "exact")
        support = torch.stack(supports)
        if attention.length >= cfg.top_k:
            self._record(query, support)
        self.decode_step += 1
        return StepResult(torch.cat(outputs), support, tuple(routes), maximum,
                          torch.tensor(counts, device=query.device))
