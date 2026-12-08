"""Triton primitives for the optimized ReTopK attention path."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _candidate_union_kernel(
    selected_ptr,
    index_cache_ptr,
    seen_ptr,
    stamp_ptr,
    output_ptr,
    count_ptr,
    context_length: tl.constexpr,
    cache_size: tl.constexpr,
    reuse_count: tl.constexpr,
    top_k: tl.constexpr,
    recent_window: tl.constexpr,
    capacity: tl.constexpr,
    block_raw: tl.constexpr,
):
    head = tl.program_id(0)
    offsets = tl.arange(0, block_raw)
    cache_items = reuse_count * top_k
    raw_count = cache_items + recent_window
    from_cache = offsets < cache_items
    entry_rank = offsets // top_k
    index_rank = offsets % top_k
    selected_slot = tl.load(
        selected_ptr + head * reuse_count + entry_rank,
        mask=from_cache,
        other=0,
    )
    cached_index = tl.load(
        index_cache_ptr
        + (head * cache_size + selected_slot) * top_k
        + index_rank,
        mask=from_cache,
        other=0,
    )
    recent_index = context_length - recent_window + (offsets - cache_items)
    token_index = tl.where(from_cache, cached_index, recent_index)
    valid = offsets < raw_count

    stamp = tl.atomic_add(stamp_ptr + head, 1) + 1
    previous = tl.atomic_xchg(
        seen_ptr + head * context_length + token_index,
        stamp,
        mask=valid,
    )
    unique = valid & (previous != stamp)
    packed_offset = tl.cumsum(unique.to(tl.int32), axis=0) - 1
    tl.store(
        output_ptr + head * capacity + packed_offset,
        token_index,
        mask=unique & (packed_offset < capacity),
    )
    unique_count = tl.sum(unique.to(tl.int32), axis=0)
    tl.store(count_ptr + head, tl.minimum(unique_count, capacity))


def candidate_union(
    selected_entries: torch.Tensor,
    index_cache: torch.Tensor,
    seen: torch.Tensor,
    stamps: torch.Tensor,
    *,
    context_length: int,
    recent_window: int,
    capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not all(t.is_cuda for t in [selected_entries, index_cache, seen, stamps]):
        raise ValueError("candidate_union requires CUDA tensors.")
    num_heads, reuse_count = selected_entries.shape
    if index_cache.ndim != 3 or index_cache.shape[0] != num_heads:
        raise ValueError("index_cache must have shape [H,C,K].")
    cache_size = int(index_cache.shape[1])
    top_k = int(index_cache.shape[2])
    if seen.shape != (num_heads, context_length):
        raise ValueError("seen must have shape [H,L].")
    if stamps.shape != (num_heads,):
        raise ValueError("stamps must have shape [H].")
    raw_count = reuse_count * top_k + recent_window
    block_raw = triton.next_power_of_2(raw_count)
    output = torch.empty((num_heads, capacity), device=index_cache.device, dtype=torch.long)
    counts = torch.empty(num_heads, device=index_cache.device, dtype=torch.int32)
    _candidate_union_kernel[(num_heads,)](
        selected_entries,
        index_cache,
        seen,
        stamps,
        output,
        counts,
        context_length=context_length,
        cache_size=cache_size,
        reuse_count=reuse_count,
        top_k=top_k,
        recent_window=recent_window,
        capacity=capacity,
        block_raw=block_raw,
        num_warps=8,
    )
    return output, counts


@triton.jit
def _indexed_softmax_sv_kernel(
    scores_ptr,
    indices_ptr,
    values_ptr,
    output_ptr,
    context_length,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    groups: tl.constexpr,
    head_dim: tl.constexpr,
    top_k: tl.constexpr,
    score_scale: tl.constexpr,
    block_k: tl.constexpr,
    block_d: tl.constexpr,
):
    head = tl.program_id(0)
    dim_block = tl.program_id(1)
    k_offsets = tl.arange(0, block_k)
    dim_offsets = dim_block * block_d + tl.arange(0, block_d)
    k_mask = k_offsets < top_k
    scores = tl.load(
        scores_ptr + head * top_k + k_offsets,
        mask=k_mask,
        other=-float("inf"),
    ).to(tl.float32) * score_scale
    score_max = tl.max(scores, axis=0)
    weights = tl.exp(scores - score_max)
    denominator = tl.sum(weights, axis=0)
    token_indices = tl.load(
        indices_ptr + head * top_k + k_offsets,
        mask=k_mask,
        other=0,
    )
    kv_head = head // groups
    value_offsets = (
        (kv_head * context_length + token_indices[:, None]) * head_dim
        + dim_offsets[None, :]
    )
    values = tl.load(
        values_ptr + value_offsets,
        mask=k_mask[:, None] & (dim_offsets[None, :] < head_dim),
        other=0.0,
    ).to(tl.float32)
    result = tl.sum(weights[:, None] * values, axis=0) / denominator
    tl.store(
        output_ptr + head * head_dim + dim_offsets,
        result,
        mask=dim_offsets < head_dim,
    )


def indexed_softmax_sv(
    scores: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
    *,
    groups: int,
    output: torch.Tensor | None = None,
    score_scale: float = 1.0,
) -> torch.Tensor:
    if not all(t.is_cuda for t in [scores, indices, values]):
        raise ValueError("indexed_softmax_sv requires CUDA tensors.")
    if scores.ndim != 2 or indices.shape != scores.shape:
        raise ValueError("scores and indices must have shape [H,K].")
    if values.ndim != 3:
        raise ValueError("values must have shape [Hkv,L,D].")
    num_heads, top_k = scores.shape
    num_kv_heads, context_length, head_dim = values.shape
    if num_heads != num_kv_heads * groups:
        raise ValueError("Invalid GQA grouping.")
    block_k = triton.next_power_of_2(top_k)
    block_d = 32
    if output is None:
        output = torch.empty(
            (num_heads, head_dim), device=values.device, dtype=values.dtype
        )
    elif output.shape != (num_heads, head_dim) or output.dtype != values.dtype:
        raise ValueError("output must have shape [H,D] and match values.dtype.")
    _indexed_softmax_sv_kernel[(num_heads, triton.cdiv(head_dim, block_d))](
        scores,
        indices,
        values,
        output,
        context_length=context_length,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        groups=groups,
        head_dim=head_dim,
        top_k=top_k,
        score_scale=score_scale,
        block_k=block_k,
        block_d=block_d,
        num_warps=16,
    )
    return output


@triton.jit
def _indexed_softmax_sv_update_cache_kernel(
    q_ptr,
    scores_ptr,
    indices_ptr,
    values_ptr,
    cache_ptrs_ptr,
    q_cache_ptr,
    index_cache_ptr,
    output_ptr,
    context_length: tl.constexpr,
    groups: tl.constexpr,
    head_dim: tl.constexpr,
    cache_size: tl.constexpr,
    top_k: tl.constexpr,
    score_scale: tl.constexpr,
    block_k: tl.constexpr,
    block_d: tl.constexpr,
):
    head = tl.program_id(0)
    dim_block = tl.program_id(1)
    k_offsets = tl.arange(0, block_k)
    dim_offsets = dim_block * block_d + tl.arange(0, block_d)
    k_mask = k_offsets < top_k
    scores = tl.load(
        scores_ptr + head * top_k + k_offsets,
        mask=k_mask,
        other=-float("inf"),
    ).to(tl.float32) * score_scale
    score_max = tl.max(scores, axis=0)
    weights = tl.exp(scores - score_max)
    denominator = tl.sum(weights, axis=0)
    token_indices = tl.load(
        indices_ptr + head * top_k + k_offsets,
        mask=k_mask,
        other=0,
    )
    kv_head = head // groups
    value_offsets = (
        (kv_head * context_length + token_indices[:, None]) * head_dim
        + dim_offsets[None, :]
    )
    values = tl.load(
        values_ptr + value_offsets,
        mask=k_mask[:, None] & (dim_offsets[None, :] < head_dim),
        other=0.0,
    ).to(tl.float32)
    result = tl.sum(weights[:, None] * values, axis=0) / denominator
    tl.store(
        output_ptr + head * head_dim + dim_offsets,
        result,
        mask=dim_offsets < head_dim,
    )

    if dim_block == 0:
        cache_slot = tl.load(cache_ptrs_ptr + head)
        tl.store(
            index_cache_ptr + (head * cache_size + cache_slot) * top_k + k_offsets,
            token_indices,
            mask=k_mask,
        )
        q = tl.load(
            q_ptr + head * head_dim + k_offsets,
            mask=k_offsets < head_dim,
            other=0.0,
        ).to(tl.float32)
        inverse_norm = tl.rsqrt(tl.sum(q * q, axis=0) + 1.0e-12)
        tl.store(
            q_cache_ptr + (head * cache_size + cache_slot) * head_dim + k_offsets,
            q * inverse_norm,
            mask=k_offsets < head_dim,
        )
        tl.store(cache_ptrs_ptr + head, (cache_slot + 1) % cache_size)


def indexed_softmax_sv_update_cache(
    q_heads: torch.Tensor,
    scores: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
    cache_ptrs: torch.Tensor,
    q_cache: torch.Tensor,
    index_cache: torch.Tensor,
    *,
    groups: int,
    output: torch.Tensor | None = None,
    score_scale: float = 1.0,
) -> torch.Tensor:
    num_heads, top_k = scores.shape
    num_kv_heads, context_length, head_dim = values.shape
    cache_size = int(q_cache.shape[1])
    if q_heads.shape != (num_heads, head_dim):
        raise ValueError("q_heads must have shape [H,D].")
    if indices.shape != scores.shape:
        raise ValueError("scores and indices must have shape [H,K].")
    if num_heads != num_kv_heads * groups:
        raise ValueError("Invalid GQA grouping.")
    if cache_ptrs.shape != (num_heads,):
        raise ValueError("cache_ptrs must have shape [H].")
    if q_cache.shape != (num_heads, cache_size, head_dim):
        raise ValueError("q_cache has an incompatible shape.")
    if index_cache.shape != (num_heads, cache_size, top_k):
        raise ValueError("index_cache has an incompatible shape.")
    block_k = triton.next_power_of_2(top_k)
    block_d = 32
    if output is None:
        output = torch.empty(
            (num_heads, head_dim), device=values.device, dtype=values.dtype
        )
    elif output.shape != (num_heads, head_dim) or output.dtype != values.dtype:
        raise ValueError("output must have shape [H,D] and match values.dtype.")
    _indexed_softmax_sv_update_cache_kernel[
        (num_heads, triton.cdiv(head_dim, block_d))
    ](
        q_heads,
        scores,
        indices,
        values,
        cache_ptrs,
        q_cache,
        index_cache,
        output,
        context_length=context_length,
        groups=groups,
        head_dim=head_dim,
        cache_size=cache_size,
        top_k=top_k,
        score_scale=score_scale,
        block_k=block_k,
        block_d=block_d,
        num_warps=8,
    )
    return output


@triton.jit
def _cosine_hash_insert_kernel(
    q_ptr,
    q_cache_ptr,
    index_cache_ptr,
    hash_table_ptr,
    max_similarity_ptr,
    context_length: tl.constexpr,
    cache_size: tl.constexpr,
    reuse_count: tl.constexpr,
    top_k: tl.constexpr,
    recent_window: tl.constexpr,
    hash_size: tl.constexpr,
    block_raw: tl.constexpr,
    block_cache: tl.constexpr,
    block_dim: tl.constexpr,
    max_probes: tl.constexpr,
):
    head = tl.program_id(0)
    cache_offsets = tl.arange(0, block_cache)[:, None]
    dim_offsets = tl.arange(0, block_dim)[None, :]
    q = tl.load(
        q_ptr + head * block_dim + dim_offsets,
        mask=dim_offsets < block_dim,
        other=0.0,
    ).to(tl.float32)
    cached_q = tl.load(
        q_cache_ptr
        + head * cache_size * block_dim
        + cache_offsets * block_dim
        + dim_offsets,
        mask=(cache_offsets < cache_size) & (dim_offsets < block_dim),
        other=0.0,
    ).to(tl.float32)
    inverse_norm = tl.rsqrt(tl.sum(q * q, axis=1) + 1.0e-12)
    similarities = tl.sum(cached_q * q, axis=1) * inverse_norm
    cache_ids = tl.arange(0, block_cache)
    similarities = tl.where(cache_ids < cache_size, similarities, -float("inf"))
    tl.store(max_similarity_ptr + head, tl.max(similarities, axis=0))

    raw_offsets = tl.arange(0, block_raw)
    cache_items = reuse_count * top_k
    from_cache = raw_offsets < cache_items
    entry_rank = raw_offsets // top_k
    index_rank = raw_offsets % top_k
    selected_slots = tl.zeros((block_raw,), dtype=tl.int32)
    for rank in tl.static_range(0, reuse_count):
        selected = tl.argmax(similarities, axis=0)
        selected_slots = tl.where(entry_rank == rank, selected, selected_slots)
        similarities = tl.where(cache_ids == selected, -float("inf"), similarities)
    cached_index = tl.load(
        index_cache_ptr
        + (head * cache_size + selected_slots) * top_k
        + index_rank,
        mask=from_cache,
        other=0,
    ).to(tl.int32)
    recent_index = context_length - recent_window + (raw_offsets - cache_items)
    token = tl.where(from_cache, cached_index, recent_index).to(tl.int32)
    active = raw_offsets < (cache_items + recent_window)
    slot = ((token * 0x9E3779B1) & 0x7FFFFFFF) & (hash_size - 1)
    table_base = head * hash_size
    for _ in tl.static_range(0, max_probes):
        compare = tl.where(active, -1, -2)
        value = tl.where(active, token, -2)
        previous = tl.atomic_cas(
            hash_table_ptr + table_base + slot,
            compare,
            value,
        )
        done = (previous == -1) | (previous == token)
        active = active & (~done)
        slot = (slot + 1) & (hash_size - 1)


@triton.jit
def _compact_and_clear_hash_kernel(
    hash_table_ptr,
    output_ptr,
    count_ptr,
    hash_size: tl.constexpr,
    capacity: tl.constexpr,
    block_hash: tl.constexpr,
):
    head = tl.program_id(0)
    offsets = tl.arange(0, block_hash)
    entries = tl.load(
        hash_table_ptr + head * hash_size + offsets,
        mask=offsets < hash_size,
        other=-1,
    )
    valid = (offsets < hash_size) & (entries >= 0)
    packed = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    tl.store(
        output_ptr + head * capacity + packed,
        entries,
        mask=valid & (packed < capacity),
    )
    count = tl.sum(valid.to(tl.int32), axis=0)
    tl.store(count_ptr + head, tl.minimum(count, capacity))
    tl.store(
        hash_table_ptr + head * hash_size + offsets,
        -1,
        mask=offsets < hash_size,
    )


def fused_cosine_hash_union(
    q_heads: torch.Tensor,
    q_cache: torch.Tensor,
    index_cache: torch.Tensor,
    hash_table: torch.Tensor,
    *,
    context_length: int,
    reuse_count: int,
    recent_window: int,
    capacity: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_heads, head_dim = q_heads.shape
    cache_size = int(q_cache.shape[1])
    top_k = int(index_cache.shape[2])
    hash_size = int(hash_table.shape[1])
    if hash_size & (hash_size - 1):
        raise ValueError("hash_size must be a power of two.")
    raw_count = reuse_count * top_k + recent_window
    block_raw = triton.next_power_of_2(raw_count)
    block_cache = triton.next_power_of_2(cache_size)
    block_dim = triton.next_power_of_2(head_dim)
    if block_dim != head_dim:
        raise ValueError("This kernel currently requires a power-of-two head dimension.")
    output = torch.empty((num_heads, capacity), device=q_heads.device, dtype=torch.long)
    counts = torch.empty(num_heads, device=q_heads.device, dtype=torch.int32)
    maximum_similarity = torch.empty(num_heads, device=q_heads.device, dtype=torch.float32)
    _cosine_hash_insert_kernel[(num_heads,)](
        q_heads,
        q_cache,
        index_cache,
        hash_table,
        maximum_similarity,
        context_length=context_length,
        cache_size=cache_size,
        reuse_count=reuse_count,
        top_k=top_k,
        recent_window=recent_window,
        hash_size=hash_size,
        block_raw=block_raw,
        block_cache=block_cache,
        block_dim=block_dim,
        max_probes=16,
        num_warps=8,
    )
    _compact_and_clear_hash_kernel[(num_heads,)](
        hash_table,
        output,
        counts,
        hash_size=hash_size,
        capacity=capacity,
        block_hash=triton.next_power_of_2(hash_size),
        num_warps=8,
    )
    return maximum_similarity, output, counts


@triton.jit
def _selected_hash_insert_chunks_kernel(
    selected_slots_ptr,
    index_cache_ptr,
    hash_table_ptr,
    context_length: tl.constexpr,
    cache_size: tl.constexpr,
    reuse_count: tl.constexpr,
    top_k: tl.constexpr,
    recent_window: tl.constexpr,
    hash_size: tl.constexpr,
    raw_count: tl.constexpr,
    block_raw: tl.constexpr,
    max_probes: tl.constexpr,
):
    head = tl.program_id(0)
    chunk = tl.program_id(1)
    raw_offsets = chunk * block_raw + tl.arange(0, block_raw)
    cache_items = reuse_count * top_k
    from_cache = raw_offsets < cache_items
    entry_rank = raw_offsets // top_k
    index_rank = raw_offsets % top_k
    selected_slot = tl.load(
        selected_slots_ptr + head * reuse_count + entry_rank,
        mask=from_cache,
        other=0,
    )
    cached_index = tl.load(
        index_cache_ptr
        + (head * cache_size + selected_slot) * top_k
        + index_rank,
        mask=from_cache,
        other=0,
    ).to(tl.int32)
    recent_index = context_length - recent_window + (
        raw_offsets - cache_items
    )
    token = tl.where(from_cache, cached_index, recent_index).to(tl.int32)
    active = raw_offsets < raw_count
    slot = ((token * 0x9E3779B1) & 0x7FFFFFFF) & (hash_size - 1)
    table_base = head * hash_size
    for _ in tl.static_range(0, max_probes):
        compare = tl.where(active, -1, -2)
        value = tl.where(active, token, -2)
        previous = tl.atomic_cas(
            hash_table_ptr + table_base + slot,
            compare,
            value,
        )
        done = (previous == -1) | (previous == token)
        active = active & (~done)
        slot = (slot + 1) & (hash_size - 1)


@triton.jit
def _compact_clear_hash_chunks_kernel(
    hash_table_ptr,
    output_ptr,
    count_ptr,
    hash_size: tl.constexpr,
    capacity: tl.constexpr,
    block_hash: tl.constexpr,
):
    head = tl.program_id(0)
    chunk = tl.program_id(1)
    offsets = chunk * block_hash + tl.arange(0, block_hash)
    entries = tl.load(
        hash_table_ptr + head * hash_size + offsets,
        mask=offsets < hash_size,
        other=-1,
    )
    valid = (offsets < hash_size) & (entries >= 0)
    local_rank = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    local_count = tl.sum(valid.to(tl.int32), axis=0)
    output_base = tl.atomic_add(count_ptr + head, local_count)
    output_offsets = output_base + local_rank
    tl.store(
        output_ptr + head * capacity + output_offsets,
        entries.to(tl.int64),
        mask=valid & (output_offsets < capacity),
    )
    tl.store(
        hash_table_ptr + head * hash_size + offsets,
        -1,
        mask=offsets < hash_size,
    )


def scalable_candidate_hash_union(
    selected_slots: torch.Tensor,
    index_cache: torch.Tensor,
    hash_table: torch.Tensor,
    *,
    context_length: int,
    recent_window: int,
    output: torch.Tensor,
    counts: torch.Tensor,
    block_raw: int = 256,
    block_hash: int = 256,
    max_probes: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack an exact-size candidate union without one giant Triton block."""
    num_heads, reuse_count = selected_slots.shape
    cache_heads, cache_size, top_k = index_cache.shape
    hash_heads, hash_size = hash_table.shape
    if cache_heads != num_heads or hash_heads != num_heads:
        raise ValueError("Head dimensions are incompatible.")
    if hash_size & (hash_size - 1):
        raise ValueError("hash_size must be a power of two.")
    if selected_slots.dtype != torch.long or index_cache.dtype != torch.long:
        raise ValueError("selected_slots and index_cache must be int64.")
    if hash_table.dtype != torch.int32 or counts.dtype != torch.int32:
        raise ValueError("hash_table and counts must be int32.")
    if output.dtype != torch.long or output.shape[0] != num_heads:
        raise ValueError("output must have shape [H,capacity] and dtype int64.")
    capacity = int(output.shape[1])
    raw_count = reuse_count * top_k + recent_window
    counts.zero_()
    _selected_hash_insert_chunks_kernel[
        (num_heads, triton.cdiv(raw_count, block_raw))
    ](
        selected_slots,
        index_cache,
        hash_table,
        context_length=context_length,
        cache_size=cache_size,
        reuse_count=reuse_count,
        top_k=top_k,
        recent_window=recent_window,
        hash_size=hash_size,
        raw_count=raw_count,
        block_raw=block_raw,
        max_probes=max_probes,
        num_warps=4,
    )
    _compact_clear_hash_chunks_kernel[
        (num_heads, triton.cdiv(hash_size, block_hash))
    ](
        hash_table,
        output,
        counts,
        hash_size=hash_size,
        capacity=capacity,
        block_hash=block_hash,
        num_warps=4,
    )
    return output, counts


@triton.jit
def _candidate_qk_kernel(
    q_ptr,
    candidates_ptr,
    counts_ptr,
    keys_ptr,
    scores_ptr,
    context_length,
    num_heads: tl.constexpr,
    groups: tl.constexpr,
    head_dim: tl.constexpr,
    capacity: tl.constexpr,
    scaling: tl.constexpr,
    chunk_length: tl.constexpr,
    block_candidates: tl.constexpr,
    block_dim: tl.constexpr,
):
    head = tl.program_id(0)
    candidate_block = tl.program_id(1)
    candidate_offsets = candidate_block * block_candidates + tl.arange(0, block_candidates)
    dim_offsets = tl.arange(0, block_dim)
    count = tl.load(counts_ptr + head)
    valid_candidates = candidate_offsets < count
    token_indices = tl.load(
        candidates_ptr + head * capacity + candidate_offsets,
        mask=valid_candidates,
        other=0,
    )
    if chunk_length:
        current = (context_length - 1) // chunk_length * chunk_length
        region = tl.where(token_indices >= current, 0, tl.where(token_indices >= current - chunk_length, 1, 2))
        query_offsets = (region[:, None] * num_heads + head) * head_dim + dim_offsets[None, :]
        q = tl.load(q_ptr + query_offsets, mask=dim_offsets[None, :] < head_dim, other=0.0).to(tl.float32)
    else:
        q = tl.load(q_ptr + head * head_dim + dim_offsets[None, :],
                    mask=dim_offsets[None, :] < head_dim, other=0.0).to(tl.float32)
    token_indices_i64 = token_indices.to(tl.int64)
    dim_offsets_i64 = dim_offsets.to(tl.int64)
    kv_head_i64 = (head // groups).to(tl.int64)
    key_offsets = (
        (kv_head_i64 * context_length + token_indices_i64[:, None]) * head_dim
        + dim_offsets_i64[None, :]
    )
    keys = tl.load(
        keys_ptr + key_offsets,
        mask=valid_candidates[:, None] & (dim_offsets[None, :] < head_dim),
        other=0.0,
    ).to(tl.float32)
    scores = tl.sum(keys * q, axis=1) * scaling
    scores = tl.where(valid_candidates, scores, -float("inf"))
    tl.store(
        scores_ptr + head * capacity + candidate_offsets,
        scores,
        mask=candidate_offsets < capacity,
    )


def candidate_qk(
    q_heads: torch.Tensor,
    candidates: torch.Tensor,
    counts: torch.Tensor,
    keys: torch.Tensor,
    *,
    groups: int,
    scaling: float,
    output: torch.Tensor | None = None,
    chunk_queries: torch.Tensor | None = None,
    chunk_length: int = 0,
) -> torch.Tensor:
    num_heads, head_dim = q_heads.shape
    capacity = int(candidates.shape[1])
    _, context_length, key_dim = keys.shape
    if key_dim != head_dim:
        raise ValueError("Q/K head dimensions do not match.")
    if chunk_queries is not None and (
        chunk_length <= 0 or chunk_queries.shape != (3, num_heads, head_dim)
    ):
        raise ValueError("expected three DCA query rotations and a positive chunk length")
    if output is None:
        scores = torch.empty(
            (num_heads, capacity), device=q_heads.device, dtype=torch.float32
        )
    else:
        if output.shape != (num_heads, capacity) or output.dtype != torch.float32:
            raise ValueError("output must have shape [H,capacity] and dtype float32.")
        scores = output
    block_candidates = 128
    _candidate_qk_kernel[(num_heads, triton.cdiv(capacity, block_candidates))](
        q_heads.contiguous() if chunk_queries is None else chunk_queries.contiguous(),
        candidates,
        counts,
        keys,
        scores,
        context_length=context_length,
        num_heads=num_heads,
        groups=groups,
        head_dim=head_dim,
        capacity=capacity,
        scaling=scaling,
        chunk_length=chunk_length if chunk_queries is not None else 0,
        block_candidates=block_candidates,
        block_dim=triton.next_power_of_2(head_dim),
        num_warps=4,
    )
    return scores


@triton.jit
def _compact_position_candidate_qk_kernel(
    q_ptr,
    candidates_ptr,
    counts_ptr,
    keys_ptr,
    cos_ptr,
    sin_ptr,
    scores_ptr,
    context_length: tl.constexpr,
    groups: tl.constexpr,
    head_dim: tl.constexpr,
    capacity: tl.constexpr,
    query_position: tl.constexpr,
    scaling: tl.constexpr,
    block_candidates: tl.constexpr,
    block_dim: tl.constexpr,
):
    """Score absolute-token candidates after compact-position RoPE remapping."""
    head = tl.program_id(0)
    candidate_block = tl.program_id(1)
    candidate_offsets = (
        candidate_block * block_candidates + tl.arange(0, block_candidates)
    )
    dim_offsets = tl.arange(0, block_dim)
    dim_mask = dim_offsets < head_dim
    count = tl.load(counts_ptr + head)
    valid_candidates = candidate_offsets < count
    token_indices = tl.load(
        candidates_ptr + head * capacity + candidate_offsets,
        mask=valid_candidates,
        other=0,
    )

    half_dim = head_dim // 2
    first_half = dim_offsets < half_dim
    paired_dims = tl.where(
        first_half, dim_offsets + half_dim, dim_offsets - half_dim
    )
    rotate_sign = tl.where(first_half, -1.0, 1.0)

    q = tl.load(
        q_ptr + head * head_dim + dim_offsets,
        mask=dim_mask,
        other=0.0,
    ).to(tl.float32)
    q_pair = tl.load(
        q_ptr + head * head_dim + paired_dims,
        mask=dim_mask,
        other=0.0,
    ).to(tl.float32)
    q_cos = tl.load(
        cos_ptr + query_position * head_dim + dim_offsets,
        mask=dim_mask,
        other=0.0,
    ).to(tl.float32)
    q_sin = tl.load(
        sin_ptr + query_position * head_dim + dim_offsets,
        mask=dim_mask,
        other=0.0,
    ).to(tl.float32)
    q_rotated = q * q_cos + rotate_sign * q_pair * q_sin

    token_indices_i64 = token_indices.to(tl.int64)
    dim_offsets_i64 = dim_offsets.to(tl.int64)
    paired_dims_i64 = paired_dims.to(tl.int64)
    kv_head_i64 = (head // groups).to(tl.int64)
    key_base = (
        kv_head_i64 * context_length + token_indices_i64[:, None]
    ) * head_dim
    keys = tl.load(
        keys_ptr + key_base + dim_offsets_i64[None, :],
        mask=valid_candidates[:, None] & dim_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    key_pairs = tl.load(
        keys_ptr + key_base + paired_dims_i64[None, :],
        mask=valid_candidates[:, None] & dim_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    key_cos = tl.load(
        cos_ptr
        + candidate_offsets[:, None] * head_dim
        + dim_offsets[None, :],
        mask=valid_candidates[:, None] & dim_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    key_sin = tl.load(
        sin_ptr
        + candidate_offsets[:, None] * head_dim
        + dim_offsets[None, :],
        mask=valid_candidates[:, None] & dim_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    keys_rotated = (
        keys * key_cos
        + rotate_sign[None, :] * key_pairs * key_sin
    )
    scores = tl.sum(keys_rotated * q_rotated[None, :], axis=1) * scaling
    scores = tl.where(valid_candidates, scores, -float("inf"))
    tl.store(
        scores_ptr + head * capacity + candidate_offsets,
        scores,
        mask=candidate_offsets < capacity,
    )


def compact_position_candidate_qk(
    q_heads: torch.Tensor,
    candidates: torch.Tensor,
    counts: torch.Tensor,
    keys: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    groups: int,
    scaling: float,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply compact-position RoPE and score sorted sparse candidates."""
    if not all(
        tensor.is_cuda
        for tensor in (q_heads, candidates, counts, keys, cos, sin)
    ):
        raise ValueError("compact_position_candidate_qk requires CUDA tensors.")
    num_heads, head_dim = q_heads.shape
    capacity = int(candidates.shape[1])
    _, context_length, key_dim = keys.shape
    if head_dim % 2:
        raise ValueError("RoPE requires an even head dimension.")
    if key_dim != head_dim:
        raise ValueError("Q/K head dimensions do not match.")
    if candidates.shape[0] != num_heads or counts.shape != (num_heads,):
        raise ValueError("Candidates/counts have incompatible shapes.")
    if cos.ndim != 2 or sin.shape != cos.shape:
        raise ValueError("cos and sin must have matching [positions,D] shapes.")
    if cos.shape[0] < capacity or cos.shape[1] != head_dim:
        raise ValueError("RoPE tables must cover all compact positions.")
    if output is None:
        scores = torch.empty(
            (num_heads, capacity), device=q_heads.device, dtype=torch.float32
        )
    else:
        if output.shape != (num_heads, capacity) or output.dtype != torch.float32:
            raise ValueError("output must have shape [H,capacity] and dtype float32.")
        scores = output
    block_candidates = 128
    _compact_position_candidate_qk_kernel[
        (num_heads, triton.cdiv(capacity, block_candidates))
    ](
        q_heads,
        candidates,
        counts,
        keys,
        cos,
        sin,
        scores,
        context_length=context_length,
        groups=groups,
        head_dim=head_dim,
        capacity=capacity,
        query_position=capacity - 1,
        scaling=scaling,
        block_candidates=block_candidates,
        block_dim=triton.next_power_of_2(head_dim),
        num_warps=4,
    )
    return scores


@triton.jit
def _candidate_topk_kernel(
    scores_ptr,
    candidates_ptr,
    counts_ptr,
    output_scores_ptr,
    output_indices_ptr,
    capacity: tl.constexpr,
    top_k: tl.constexpr,
    block_capacity: tl.constexpr,
):
    head = tl.program_id(0)
    offsets = tl.arange(0, block_capacity)
    count = tl.load(counts_ptr + head)
    valid = offsets < count
    scores = tl.load(
        scores_ptr + head * capacity + offsets,
        mask=offsets < capacity,
        other=-1.0e20,
    )
    scores = tl.where(valid, scores, -1.0e20)
    ordered = tl.sort(scores, dim=0, descending=True)
    threshold = tl.sum(tl.where(offsets == top_k - 1, ordered, 0.0), axis=0)

    above = valid & (scores > threshold)
    num_above = tl.sum(above.to(tl.int32), axis=0)
    tied = valid & (scores == threshold)
    tie_rank = tl.cumsum(tied.to(tl.int32), axis=0)
    selected = above | (tied & (tie_rank <= top_k - num_above))
    packed_offsets = tl.cumsum(selected.to(tl.int32), axis=0) - 1
    token_indices = tl.load(
        candidates_ptr + head * capacity + offsets,
        mask=offsets < capacity,
        other=0,
    )
    tl.store(
        output_scores_ptr + head * top_k + packed_offsets,
        scores,
        mask=selected & (packed_offsets < top_k),
    )
    tl.store(
        output_indices_ptr + head * top_k + packed_offsets,
        token_indices,
        mask=selected & (packed_offsets < top_k),
    )


def candidate_topk(
    scores: torch.Tensor,
    candidates: torch.Tensor,
    counts: torch.Tensor,
    *,
    top_k: int,
    output_scores: torch.Tensor | None = None,
    output_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if scores.ndim != 2 or candidates.shape != scores.shape:
        raise ValueError("scores and candidates must have shape [H,capacity].")
    num_heads, capacity = scores.shape
    if not 0 < top_k <= capacity:
        raise ValueError("top_k must be in [1, capacity].")
    if output_scores is None:
        output_scores = torch.empty(
            (num_heads, top_k), device=scores.device, dtype=scores.dtype
        )
    elif output_scores.shape != (num_heads, top_k) or output_scores.dtype != scores.dtype:
        raise ValueError("output_scores must have shape [H,K] and match scores.dtype.")
    if output_indices is None:
        output_indices = torch.empty(
            (num_heads, top_k), device=candidates.device, dtype=candidates.dtype
        )
    elif (
        output_indices.shape != (num_heads, top_k)
        or output_indices.dtype != candidates.dtype
    ):
        raise ValueError(
            "output_indices must have shape [H,K] and match candidates.dtype."
        )
    _candidate_topk_kernel[(num_heads,)](
        scores,
        candidates,
        counts,
        output_scores,
        output_indices,
        capacity=capacity,
        top_k=top_k,
        block_capacity=triton.next_power_of_2(capacity),
        num_warps=2,
    )
    return output_scores, output_indices


@triton.jit
def _candidate_topk_output_update_kernel(
    q_ptr,
    scores_ptr,
    candidates_ptr,
    counts_ptr,
    values_ptr,
    cache_ptrs_ptr,
    q_cache_ptr,
    index_cache_ptr,
    output_ptr,
    context_length,
    groups: tl.constexpr,
    head_dim: tl.constexpr,
    cache_size: tl.constexpr,
    capacity: tl.constexpr,
    top_k: tl.constexpr,
    block_capacity: tl.constexpr,
    block_d: tl.constexpr,
    block_query_dim: tl.constexpr,
):
    head = tl.program_id(0)
    dim_block = tl.program_id(1)
    offsets = tl.arange(0, block_capacity)
    dim_offsets = dim_block * block_d + tl.arange(0, block_d)
    count = tl.load(counts_ptr + head)
    valid = offsets < count
    scores = tl.load(
        scores_ptr + head * capacity + offsets,
        mask=offsets < capacity,
        other=-1.0e20,
    )
    scores = tl.where(valid, scores, -1.0e20)
    ordered = tl.sort(scores, dim=0, descending=True)
    threshold = tl.sum(
        tl.where(offsets == top_k - 1, ordered, 0.0), axis=0
    )
    above = valid & (scores > threshold)
    num_above = tl.sum(above.to(tl.int32), axis=0)
    tied = valid & (scores == threshold)
    tie_rank = tl.cumsum(tied.to(tl.int32), axis=0)
    selected = above | (tied & (tie_rank <= top_k - num_above))
    selected_scores = tl.where(selected, scores, -float("inf"))
    score_max = tl.max(selected_scores, axis=0)
    weights = tl.exp(selected_scores - score_max)
    denominator = tl.sum(weights, axis=0)
    token_indices = tl.load(
        candidates_ptr + head * capacity + offsets,
        mask=offsets < capacity,
        other=0,
    )
    token_indices_i64 = token_indices.to(tl.int64)
    dim_offsets_i64 = dim_offsets.to(tl.int64)
    kv_head_i64 = (head // groups).to(tl.int64)
    value_offsets = (
        (kv_head_i64 * context_length + token_indices_i64[:, None]) * head_dim
        + dim_offsets_i64[None, :]
    )
    values = tl.load(
        values_ptr + value_offsets,
        mask=selected[:, None] & (dim_offsets[None, :] < head_dim),
        other=0.0,
    ).to(tl.float32)
    result = tl.sum(weights[:, None] * values, axis=0) / denominator
    tl.store(
        output_ptr + head * head_dim + dim_offsets,
        result,
        mask=dim_offsets < head_dim,
    )

    if dim_block == 0:
        cache_slot = tl.load(cache_ptrs_ptr + head)
        packed_offsets = tl.cumsum(selected.to(tl.int32), axis=0) - 1
        tl.store(
            index_cache_ptr
            + (head * cache_size + cache_slot) * top_k
            + packed_offsets,
            token_indices,
            mask=selected & (packed_offsets < top_k),
        )
        query_dims = tl.arange(0, block_query_dim)
        q = tl.load(q_ptr + head * head_dim + query_dims,
                    mask=query_dims < head_dim, other=0.0).to(tl.float32)
        inverse_norm = tl.rsqrt(tl.sum(q * q, axis=0) + 1.0e-12)
        tl.store(
            q_cache_ptr
            + (head * cache_size + cache_slot) * head_dim
            + query_dims,
            q * inverse_norm,
            mask=query_dims < head_dim,
        )
        tl.store(cache_ptrs_ptr + head, (cache_slot + 1) % cache_size)


def candidate_topk_softmax_sv_update_cache(
    q_heads: torch.Tensor,
    scores: torch.Tensor,
    candidates: torch.Tensor,
    counts: torch.Tensor,
    values: torch.Tensor,
    cache_ptrs: torch.Tensor,
    q_cache: torch.Tensor,
    index_cache: torch.Tensor,
    *,
    groups: int,
    top_k: int,
    num_warps: int = 8,
    output: torch.Tensor | None = None,
    block_capacity_override: int | None = None,
) -> torch.Tensor:
    num_heads, capacity = scores.shape
    num_kv_heads, context_length, head_dim = values.shape
    cache_size = int(q_cache.shape[1])
    if candidates.shape != scores.shape:
        raise ValueError("scores and candidates must have shape [H,capacity].")
    if q_heads.shape != (num_heads, head_dim):
        raise ValueError("q_heads must have shape [H,D].")
    if num_heads != num_kv_heads * groups:
        raise ValueError("Invalid GQA grouping.")
    if index_cache.shape != (num_heads, cache_size, top_k):
        raise ValueError("index_cache has an incompatible shape.")
    if output is None:
        output = torch.empty(
            (num_heads, head_dim), device=values.device, dtype=values.dtype
        )
    block_capacity = (
        triton.next_power_of_2(capacity)
        if block_capacity_override is None
        else int(block_capacity_override)
    )
    # A smaller logical sort block is exact only when every runtime count is
    # no larger than the override. This option is intended for controlled
    # sort-block diagnostics; the default remains capacity-safe.
    if block_capacity < top_k or block_capacity > triton.next_power_of_2(capacity):
        raise ValueError("block_capacity_override is outside the supported range.")
    if block_capacity & (block_capacity - 1):
        raise ValueError("block_capacity_override must be a power of two.")
    block_d = 32
    _candidate_topk_output_update_kernel[
        (num_heads, triton.cdiv(head_dim, block_d))
    ](
        q_heads,
        scores,
        candidates,
        counts,
        values,
        cache_ptrs,
        q_cache,
        index_cache,
        output,
        context_length=context_length,
        groups=groups,
        head_dim=head_dim,
        cache_size=cache_size,
        capacity=capacity,
        top_k=top_k,
        block_capacity=block_capacity,
        block_d=block_d,
        block_query_dim=triton.next_power_of_2(head_dim),
        num_warps=num_warps,
    )
    return output


@triton.jit
def _cosine_sort_candidates_kernel(
    q_ptr,
    q_cache_ptr,
    index_cache_ptr,
    sorted_workspace_ptr,
    max_similarity_ptr,
    context_length: tl.constexpr,
    cache_size: tl.constexpr,
    reuse_count: tl.constexpr,
    top_k: tl.constexpr,
    recent_window: tl.constexpr,
    block_raw: tl.constexpr,
    block_cache: tl.constexpr,
    block_dim: tl.constexpr,
):
    head = tl.program_id(0)
    cache_offsets = tl.arange(0, block_cache)[:, None]
    dim_offsets = tl.arange(0, block_dim)[None, :]
    q = tl.load(
        q_ptr + head * block_dim + dim_offsets,
        mask=dim_offsets < block_dim,
        other=0.0,
    ).to(tl.float32)
    cached_q = tl.load(
        q_cache_ptr
        + head * cache_size * block_dim
        + cache_offsets * block_dim
        + dim_offsets,
        mask=(cache_offsets < cache_size) & (dim_offsets < block_dim),
        other=0.0,
    ).to(tl.float32)
    inverse_norm = tl.rsqrt(tl.sum(q * q, axis=1) + 1.0e-12)
    similarities = tl.sum(cached_q * q, axis=1) * inverse_norm
    cache_ids = tl.arange(0, block_cache)
    similarities = tl.where(cache_ids < cache_size, similarities, -float("inf"))
    tl.store(max_similarity_ptr + head, tl.max(similarities, axis=0))

    raw_offsets = tl.arange(0, block_raw)
    cache_items = reuse_count * top_k
    raw_count = cache_items + recent_window
    from_cache = raw_offsets < cache_items
    entry_rank = raw_offsets // top_k
    index_rank = raw_offsets % top_k
    selected_slots = tl.zeros((block_raw,), dtype=tl.int32)
    for rank in tl.static_range(0, reuse_count):
        selected = tl.argmax(similarities, axis=0)
        selected_slots = tl.where(entry_rank == rank, selected, selected_slots)
        similarities = tl.where(cache_ids == selected, -float("inf"), similarities)
    cached_index = tl.load(
        index_cache_ptr
        + (head * cache_size + selected_slots) * top_k
        + index_rank,
        mask=from_cache,
        other=0,
    ).to(tl.int32)
    recent_index = context_length - recent_window + (raw_offsets - cache_items)
    token = tl.where(from_cache, cached_index, recent_index).to(tl.int32)
    token = tl.where(raw_offsets < raw_count, token, context_length + 1)
    ordered = tl.sort(token, dim=0, descending=False)
    tl.store(sorted_workspace_ptr + head * block_raw + raw_offsets, ordered)


@triton.jit
def _compact_sorted_candidates_kernel(
    sorted_workspace_ptr,
    output_ptr,
    count_ptr,
    context_length: tl.constexpr,
    capacity: tl.constexpr,
    block_raw: tl.constexpr,
):
    head = tl.program_id(0)
    offsets = tl.arange(0, block_raw)
    base = head * block_raw
    entries = tl.load(sorted_workspace_ptr + base + offsets)
    previous = tl.load(
        sorted_workspace_ptr + base + offsets - 1,
        mask=offsets > 0,
        other=-1,
    )
    unique = (entries < context_length) & ((offsets == 0) | (entries != previous))
    packed = tl.cumsum(unique.to(tl.int32), axis=0) - 1
    tl.store(
        output_ptr + head * capacity + packed,
        entries,
        mask=unique & (packed < capacity),
    )
    count = tl.sum(unique.to(tl.int32), axis=0)
    tl.store(count_ptr + head, tl.minimum(count, capacity))


@triton.jit
def _cosine_sort_union_single_kernel(
    q_ptr,
    q_cache_ptr,
    index_cache_ptr,
    sorted_workspace_ptr,
    max_similarity_ptr,
    output_ptr,
    count_ptr,
    context_length,
    cache_size: tl.constexpr,
    reuse_count: tl.constexpr,
    top_k: tl.constexpr,
    recent_window: tl.constexpr,
    capacity: tl.constexpr,
    block_raw: tl.constexpr,
    block_cache: tl.constexpr,
    block_dim: tl.constexpr,
):
    head = tl.program_id(0)
    cache_offsets = tl.arange(0, block_cache)[:, None]
    dim_offsets = tl.arange(0, block_dim)[None, :]
    q = tl.load(
        q_ptr + head * block_dim + dim_offsets,
        mask=dim_offsets < block_dim,
        other=0.0,
    ).to(tl.float32)
    cached_q = tl.load(
        q_cache_ptr
        + head * cache_size * block_dim
        + cache_offsets * block_dim
        + dim_offsets,
        mask=(cache_offsets < cache_size) & (dim_offsets < block_dim),
        other=0.0,
    ).to(tl.float32)
    inverse_norm = tl.rsqrt(tl.sum(q * q, axis=1) + 1.0e-12)
    similarities = tl.sum(cached_q * q, axis=1) * inverse_norm
    cache_ids = tl.arange(0, block_cache)
    similarities = tl.where(
        cache_ids < cache_size, similarities, -float("inf")
    )
    tl.store(max_similarity_ptr + head, tl.max(similarities, axis=0))

    offsets = tl.arange(0, block_raw)
    cache_items = reuse_count * top_k
    raw_count = cache_items + recent_window
    from_cache = offsets < cache_items
    entry_rank = offsets // top_k
    index_rank = offsets % top_k
    selected_slots = tl.zeros((block_raw,), dtype=tl.int32)
    for rank in tl.static_range(0, reuse_count):
        selected = tl.argmax(similarities, axis=0)
        selected_slots = tl.where(entry_rank == rank, selected, selected_slots)
        similarities = tl.where(cache_ids == selected, -float("inf"), similarities)
    cached_index = tl.load(
        index_cache_ptr
        + (head * cache_size + selected_slots) * top_k
        + index_rank,
        mask=from_cache,
        other=0,
    ).to(tl.int32)
    recent_index = context_length - recent_window + (offsets - cache_items)
    token = tl.where(from_cache, cached_index, recent_index).to(tl.int32)
    token = tl.where(offsets < raw_count, token, context_length + 1)
    ordered = tl.sort(token, dim=0, descending=False)

    workspace_base = head * block_raw
    tl.store(sorted_workspace_ptr + workspace_base + offsets, ordered)
    tl.debug_barrier()
    previous = tl.load(
        sorted_workspace_ptr + workspace_base + offsets - 1,
        mask=offsets > 0,
        other=-1,
    )
    unique = (ordered < context_length) & (
        (offsets == 0) | (ordered != previous)
    )
    packed = tl.cumsum(unique.to(tl.int32), axis=0) - 1
    tl.store(
        output_ptr + head * capacity + packed,
        ordered,
        mask=unique & (packed < capacity),
    )
    count = tl.sum(unique.to(tl.int32), axis=0)
    tl.store(count_ptr + head, tl.minimum(count, capacity))


def fused_cosine_single_kernel_sort_union(
    q_heads: torch.Tensor,
    q_cache: torch.Tensor,
    index_cache: torch.Tensor,
    sorted_workspace: torch.Tensor,
    *,
    context_length: int,
    reuse_count: int,
    recent_window: int,
    capacity: int,
    maximum_similarity: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_heads, head_dim = q_heads.shape
    cache_size = int(q_cache.shape[1])
    top_k = int(index_cache.shape[2])
    raw_count = reuse_count * top_k + recent_window
    block_raw = triton.next_power_of_2(raw_count)
    if sorted_workspace.shape != (num_heads, block_raw):
        raise ValueError(f"sorted_workspace must have shape {(num_heads, block_raw)}.")
    if output is None:
        output = torch.empty(
            (num_heads, capacity), device=q_heads.device, dtype=torch.long
        )
    elif output.shape != (num_heads, capacity) or output.dtype != torch.long:
        raise ValueError("output must have shape [H,capacity] and dtype int64.")
    if counts is None:
        counts = torch.empty(num_heads, device=q_heads.device, dtype=torch.int32)
    elif counts.shape != (num_heads,) or counts.dtype != torch.int32:
        raise ValueError("counts must have shape [H] and dtype int32.")
    if maximum_similarity is None:
        maximum_similarity = torch.empty(
            num_heads, device=q_heads.device, dtype=torch.float32
        )
    elif (
        maximum_similarity.shape != (num_heads,)
        or maximum_similarity.dtype != torch.float32
    ):
        raise ValueError("maximum_similarity must have shape [H] and dtype float32.")
    _cosine_sort_union_single_kernel[(num_heads,)](
        q_heads,
        q_cache,
        index_cache,
        sorted_workspace,
        maximum_similarity,
        output,
        counts,
        context_length=context_length,
        cache_size=cache_size,
        reuse_count=reuse_count,
        top_k=top_k,
        recent_window=recent_window,
        capacity=capacity,
        block_raw=block_raw,
        block_cache=triton.next_power_of_2(cache_size),
        block_dim=triton.next_power_of_2(head_dim),
        num_warps=8,
    )
    return maximum_similarity, output, counts


def fused_cosine_sort_union(
    q_heads: torch.Tensor,
    q_cache: torch.Tensor,
    index_cache: torch.Tensor,
    sorted_workspace: torch.Tensor,
    *,
    context_length: int,
    reuse_count: int,
    recent_window: int,
    capacity: int,
    maximum_similarity: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_heads, head_dim = q_heads.shape
    cache_size = int(q_cache.shape[1])
    top_k = int(index_cache.shape[2])
    raw_count = reuse_count * top_k + recent_window
    block_raw = triton.next_power_of_2(raw_count)
    if sorted_workspace.shape != (num_heads, block_raw):
        raise ValueError(f"sorted_workspace must have shape {(num_heads, block_raw)}.")
    if output is None:
        output = torch.empty(
            (num_heads, capacity), device=q_heads.device, dtype=torch.long
        )
    elif output.shape != (num_heads, capacity) or output.dtype != torch.long:
        raise ValueError("output must have shape [H,capacity] and dtype int64.")
    if counts is None:
        counts = torch.empty(num_heads, device=q_heads.device, dtype=torch.int32)
    elif counts.shape != (num_heads,) or counts.dtype != torch.int32:
        raise ValueError("counts must have shape [H] and dtype int32.")
    if maximum_similarity is None:
        maximum_similarity = torch.empty(
            num_heads, device=q_heads.device, dtype=torch.float32
        )
    elif (
        maximum_similarity.shape != (num_heads,)
        or maximum_similarity.dtype != torch.float32
    ):
        raise ValueError("maximum_similarity must have shape [H] and dtype float32.")
    _cosine_sort_candidates_kernel[(num_heads,)](
        q_heads,
        q_cache,
        index_cache,
        sorted_workspace,
        maximum_similarity,
        context_length=context_length,
        cache_size=cache_size,
        reuse_count=reuse_count,
        top_k=top_k,
        recent_window=recent_window,
        block_raw=block_raw,
        block_cache=triton.next_power_of_2(cache_size),
        block_dim=triton.next_power_of_2(head_dim),
        num_warps=8,
    )
    _compact_sorted_candidates_kernel[(num_heads,)](
        sorted_workspace,
        output,
        counts,
        context_length=context_length,
        capacity=capacity,
        block_raw=block_raw,
        num_warps=8,
    )
    return maximum_similarity, output, counts
