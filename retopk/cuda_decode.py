"""Compose the Triton operators for a warmed-up ReTopK decode step."""

import torch
import triton

from .triton_ops import (
    candidate_qk, candidate_topk, candidate_topk_softmax_sv_update_cache,
    fused_cosine_single_kernel_sort_union, indexed_softmax_sv,
)


def _candidate_scores(attention, candidates, counts, *, for_selection):
    if for_selection:
        queries = attention.rank_queries
        groups = 1 if attention.grouped else attention.groups
    else:
        queries = attention.variants
        groups = attention.groups
    return candidate_qk(
        queries[0], candidates, counts, attention.keys, groups=groups, scaling=attention.scaling,
        chunk_queries=queries if attention.chunk_length else None,
        chunk_length=attention.chunk_length or 0,
    )


def fused_step(state, attention, workspace):
    cfg = state.config
    query = attention.routing_query.contiguous()
    capacity = cfg.reuse_count * cfg.top_k + cfg.recent_window
    if workspace is None:
        workspace = torch.empty((attention.units, triton.next_power_of_2(capacity)),
                                device=query.device, dtype=torch.int32)
    with torch.cuda.device(query.device):
        similarity, candidates, counts = fused_cosine_single_kernel_sort_union(
            query, state.query_cache, state.support_cache, workspace, context_length=attention.length,
            reuse_count=cfg.reuse_count, recent_window=cfg.recent_window, capacity=capacity,
        )
        scores = _candidate_scores(attention, candidates, counts, for_selection=True)
        fallback = (similarity < cfg.similarity_threshold).nonzero().flatten().tolist()
        if attention.heads_per_unit == 1:
            # The fused kernel advances the FIFO. Replace that same slot on fallback heads.
            slots = state.cache_pointer.clone()
            output = candidate_topk_softmax_sv_update_cache(
                query, scores, candidates, counts, attention.values, state.cache_pointer,
                state.query_cache, state.support_cache, groups=attention.groups, top_k=cfg.top_k,
            )
            for unit in fallback:
                exact_scores, ids = attention.select(unit, cfg.top_k)
                state.support_cache[unit, slots[unit]] = ids
                output[unit] = attention.output(unit, exact_scores, ids)[0]
        else:
            _, support = candidate_topk(scores, candidates, counts, top_k=cfg.top_k)
            for unit in fallback:
                support[unit] = attention.select(unit, cfg.top_k)[1]
            state._record(query, support)
            # A group chooses one support. Its query heads still weight values independently.
            head_support = support.repeat_interleave(attention.heads_per_unit, dim=0)
            head_counts = counts.new_full((head_support.shape[0],), cfg.top_k)
            logits = _candidate_scores(attention, head_support, head_counts, for_selection=False)
            output = indexed_softmax_sv(logits, head_support, attention.values, groups=attention.groups)
    state.decode_step += 1
    return output, workspace
