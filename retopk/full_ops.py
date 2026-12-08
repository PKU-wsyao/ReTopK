"""Hand-written Triton Full-Attention and full-QK operators for fair timing."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _full_attention_split_kernel(
    q_ptr,
    keys_ptr,
    values_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    partial_acc_ptr,
    context_length: tl.constexpr,
    groups: tl.constexpr,
    head_dim: tl.constexpr,
    num_splits: tl.constexpr,
    split_size: tl.constexpr,
    scaling: tl.constexpr,
    block_n: tl.constexpr,
    block_d: tl.constexpr,
):
    head = tl.program_id(0)
    split = tl.program_id(1)
    dim_offsets = tl.arange(0, block_d)
    q = tl.load(
        q_ptr + head * head_dim + dim_offsets,
        mask=dim_offsets < head_dim,
        other=0.0,
    ).to(tl.float32)
    kv_head = head // groups
    split_start = split * split_size
    split_end = tl.minimum(split_start + split_size, context_length)
    running_max = -float("inf")
    running_sum = 0.0
    accumulator = tl.zeros((block_d,), dtype=tl.float32)

    for block_start in tl.range(0, split_size, block_n, num_stages=2):
        token_offsets = split_start + block_start + tl.arange(0, block_n)
        valid_tokens = token_offsets < split_end
        kv_offsets = (
            (kv_head * context_length + token_offsets[:, None]) * head_dim
            + dim_offsets[None, :]
        )
        keys = tl.load(
            keys_ptr + kv_offsets,
            mask=valid_tokens[:, None] & (dim_offsets[None, :] < head_dim),
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(keys * q[None, :], axis=1) * scaling
        scores = tl.where(valid_tokens, scores, -float("inf"))
        block_max = tl.max(scores, axis=0)
        next_max = tl.maximum(running_max, block_max)
        correction = tl.exp(running_max - next_max)
        probabilities = tl.exp(scores - next_max)
        values = tl.load(
            values_ptr + kv_offsets,
            mask=valid_tokens[:, None] & (dim_offsets[None, :] < head_dim),
            other=0.0,
        ).to(tl.float32)
        accumulator = accumulator * correction + tl.sum(
            probabilities[:, None] * values, axis=0
        )
        running_sum = running_sum * correction + tl.sum(probabilities, axis=0)
        running_max = next_max

    partial_offset = head * num_splits + split
    tl.store(partial_max_ptr + partial_offset, running_max)
    tl.store(partial_sum_ptr + partial_offset, running_sum)
    tl.store(
        partial_acc_ptr + partial_offset * head_dim + dim_offsets,
        accumulator,
        mask=dim_offsets < head_dim,
    )


@triton.jit
def _full_attention_gqa_split_kernel(
    q_ptr,
    keys_ptr,
    values_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    partial_acc_ptr,
    context_length: tl.constexpr,
    groups: tl.constexpr,
    head_dim: tl.constexpr,
    num_splits: tl.constexpr,
    split_size: tl.constexpr,
    scaling: tl.constexpr,
    block_g: tl.constexpr,
    block_n: tl.constexpr,
    block_d: tl.constexpr,
):
    kv_head = tl.program_id(0)
    split = tl.program_id(1)
    group_offsets = tl.arange(0, block_g)
    dim_offsets = tl.arange(0, block_d)
    valid_groups = group_offsets < groups
    query_heads = kv_head * groups + group_offsets
    q = tl.load(
        q_ptr + query_heads[:, None] * head_dim + dim_offsets[None, :],
        mask=valid_groups[:, None] & (dim_offsets[None, :] < head_dim),
        other=0.0,
    )
    split_start = split * split_size
    split_end = tl.minimum(split_start + split_size, context_length)
    running_max = tl.full((block_g,), -float("inf"), dtype=tl.float32)
    running_sum = tl.zeros((block_g,), dtype=tl.float32)
    accumulator = tl.zeros((block_g, block_d), dtype=tl.float32)

    for block_start in tl.range(0, split_size, block_n, num_stages=2):
        token_offsets = split_start + block_start + tl.arange(0, block_n)
        valid_tokens = token_offsets < split_end
        kv_offsets = (
            (kv_head * context_length + token_offsets[:, None]) * head_dim
            + dim_offsets[None, :]
        )
        keys = tl.load(
            keys_ptr + kv_offsets,
            mask=valid_tokens[:, None] & (dim_offsets[None, :] < head_dim),
            other=0.0,
        )
        scores = tl.dot(q, tl.trans(keys), out_dtype=tl.float32) * scaling
        scores = tl.where(
            valid_groups[:, None] & valid_tokens[None, :],
            scores,
            -float("inf"),
        )
        block_max = tl.max(scores, axis=1)
        next_max = tl.maximum(running_max, block_max)
        correction = tl.exp(running_max - next_max)
        probabilities = tl.exp(scores - next_max[:, None])
        values = tl.load(
            values_ptr + kv_offsets,
            mask=valid_tokens[:, None] & (dim_offsets[None, :] < head_dim),
            other=0.0,
        )
        accumulator = accumulator * correction[:, None] + tl.dot(
            probabilities.to(values.dtype), values, out_dtype=tl.float32
        )
        running_sum = running_sum * correction + tl.sum(probabilities, axis=1)
        running_max = next_max

    partial_offsets = query_heads * num_splits + split
    tl.store(
        partial_max_ptr + partial_offsets,
        running_max,
        mask=valid_groups,
    )
    tl.store(
        partial_sum_ptr + partial_offsets,
        running_sum,
        mask=valid_groups,
    )
    tl.store(
        partial_acc_ptr
        + partial_offsets[:, None] * head_dim
        + dim_offsets[None, :],
        accumulator,
        mask=valid_groups[:, None] & (dim_offsets[None, :] < head_dim),
    )


@triton.jit
def _full_attention_reduce_kernel(
    partial_max_ptr,
    partial_sum_ptr,
    partial_acc_ptr,
    output_ptr,
    num_splits: tl.constexpr,
    head_dim: tl.constexpr,
    block_s: tl.constexpr,
    block_d: tl.constexpr,
):
    head = tl.program_id(0)
    split_offsets = tl.arange(0, block_s)
    dim_offsets = tl.arange(0, block_d)
    split_mask = split_offsets < num_splits
    partial_max = tl.load(
        partial_max_ptr + head * num_splits + split_offsets,
        mask=split_mask,
        other=-float("inf"),
    )
    global_max = tl.max(partial_max, axis=0)
    correction = tl.exp(partial_max - global_max)
    partial_sum = tl.load(
        partial_sum_ptr + head * num_splits + split_offsets,
        mask=split_mask,
        other=0.0,
    )
    denominator = tl.sum(partial_sum * correction, axis=0)
    partial_acc = tl.load(
        partial_acc_ptr
        + (head * num_splits + split_offsets[:, None]) * head_dim
        + dim_offsets[None, :],
        mask=split_mask[:, None] & (dim_offsets[None, :] < head_dim),
        other=0.0,
    )
    output = tl.sum(partial_acc * correction[:, None], axis=0) / denominator
    tl.store(
        output_ptr + head * head_dim + dim_offsets,
        output,
        mask=dim_offsets < head_dim,
    )


def full_attention_splitk(
    q_heads: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    groups: int,
    split_size: int,
    block_n: int,
    num_warps: int = 8,
    partial_max: torch.Tensor | None = None,
    partial_sum: torch.Tensor | None = None,
    partial_acc: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    if q_heads.ndim != 2 or keys.ndim != 3 or values.shape != keys.shape:
        raise ValueError("Expected Q [H,D] and K/V [Hkv,L,D].")
    num_heads, head_dim = q_heads.shape
    num_kv_heads, context_length, key_dim = keys.shape
    if key_dim != head_dim or num_heads != num_kv_heads * groups:
        raise ValueError("Invalid GQA shapes.")
    if split_size <= 0 or block_n <= 0 or split_size % block_n:
        raise ValueError("split_size must be a positive multiple of block_n.")
    num_splits = math.ceil(context_length / split_size)
    expected_scalar = (num_heads, num_splits)
    expected_acc = (num_heads, num_splits, head_dim)
    if partial_max is None:
        partial_max = torch.empty(expected_scalar, device=q_heads.device, dtype=torch.float32)
    if partial_sum is None:
        partial_sum = torch.empty(expected_scalar, device=q_heads.device, dtype=torch.float32)
    if partial_acc is None:
        partial_acc = torch.empty(expected_acc, device=q_heads.device, dtype=torch.float32)
    if output is None:
        output = torch.empty(
            (num_heads, head_dim), device=q_heads.device, dtype=values.dtype
        )
    if partial_max.shape != expected_scalar or partial_sum.shape != expected_scalar:
        raise ValueError(f"partial max/sum must have shape {expected_scalar}.")
    if partial_acc.shape != expected_acc:
        raise ValueError(f"partial_acc must have shape {expected_acc}.")
    if output.shape != (num_heads, head_dim):
        raise ValueError("output must have shape [H,D].")
    block_d = triton.next_power_of_2(head_dim)
    _full_attention_split_kernel[(num_heads, num_splits)](
        q_heads,
        keys,
        values,
        partial_max,
        partial_sum,
        partial_acc,
        context_length=context_length,
        groups=groups,
        head_dim=head_dim,
        num_splits=num_splits,
        split_size=split_size,
        scaling=1.0 / math.sqrt(head_dim),
        block_n=block_n,
        block_d=block_d,
        num_warps=num_warps,
    )
    _full_attention_reduce_kernel[(num_heads,)](
        partial_max,
        partial_sum,
        partial_acc,
        output,
        num_splits=num_splits,
        head_dim=head_dim,
        block_s=triton.next_power_of_2(num_splits),
        block_d=block_d,
        num_warps=num_warps,
    )
    return output


def full_attention_splitk_gqa(
    q_heads: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    groups: int,
    split_size: int,
    block_n: int,
    num_warps: int = 8,
    partial_max: torch.Tensor | None = None,
    partial_sum: torch.Tensor | None = None,
    partial_acc: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    if q_heads.ndim != 2 or keys.ndim != 3 or values.shape != keys.shape:
        raise ValueError("Expected Q [H,D] and K/V [Hkv,L,D].")
    num_heads, head_dim = q_heads.shape
    num_kv_heads, context_length, key_dim = keys.shape
    if key_dim != head_dim or num_heads != num_kv_heads * groups:
        raise ValueError("Invalid GQA shapes.")
    if split_size <= 0 or block_n <= 0 or split_size % block_n:
        raise ValueError("split_size must be a positive multiple of block_n.")
    num_splits = math.ceil(context_length / split_size)
    expected_scalar = (num_heads, num_splits)
    expected_acc = (num_heads, num_splits, head_dim)
    if partial_max is None:
        partial_max = torch.empty(expected_scalar, device=q_heads.device, dtype=torch.float32)
    if partial_sum is None:
        partial_sum = torch.empty(expected_scalar, device=q_heads.device, dtype=torch.float32)
    if partial_acc is None:
        partial_acc = torch.empty(expected_acc, device=q_heads.device, dtype=torch.float32)
    if output is None:
        output = torch.empty(
            (num_heads, head_dim), device=q_heads.device, dtype=values.dtype
        )
    block_d = triton.next_power_of_2(head_dim)
    _full_attention_gqa_split_kernel[(num_kv_heads, num_splits)](
        q_heads,
        keys,
        values,
        partial_max,
        partial_sum,
        partial_acc,
        context_length=context_length,
        groups=groups,
        head_dim=head_dim,
        num_splits=num_splits,
        split_size=split_size,
        scaling=1.0 / math.sqrt(head_dim),
        block_g=16,
        block_n=block_n,
        block_d=block_d,
        num_warps=num_warps,
    )
    _full_attention_reduce_kernel[(num_heads,)](
        partial_max,
        partial_sum,
        partial_acc,
        output,
        num_splits=num_splits,
        head_dim=head_dim,
        block_s=triton.next_power_of_2(num_splits),
        block_d=block_d,
        num_warps=num_warps,
    )
    return output


@triton.jit
def _contiguous_full_qk_kernel(
    q_ptr,
    keys_ptr,
    scores_ptr,
    context_length: tl.constexpr,
    groups: tl.constexpr,
    head_dim: tl.constexpr,
    block_n: tl.constexpr,
    block_d: tl.constexpr,
):
    head = tl.program_id(0)
    token_block = tl.program_id(1)
    token_offsets = token_block * block_n + tl.arange(0, block_n)
    dim_offsets = tl.arange(0, block_d)
    valid_tokens = token_offsets < context_length
    q = tl.load(
        q_ptr + head * head_dim + dim_offsets,
        mask=dim_offsets < head_dim,
        other=0.0,
    ).to(tl.float32)
    kv_head = head // groups
    key_offsets = (
        (kv_head * context_length + token_offsets[:, None]) * head_dim
        + dim_offsets[None, :]
    )
    keys = tl.load(
        keys_ptr + key_offsets,
        mask=valid_tokens[:, None] & (dim_offsets[None, :] < head_dim),
        other=0.0,
    ).to(tl.float32)
    scores = tl.sum(keys * q[None, :], axis=1)
    tl.store(
        scores_ptr + head * context_length + token_offsets,
        scores,
        mask=valid_tokens,
    )


@triton.jit
def _contiguous_full_qk_gqa_kernel(
    q_ptr,
    keys_ptr,
    scores_ptr,
    context_length: tl.constexpr,
    groups: tl.constexpr,
    head_dim: tl.constexpr,
    block_g: tl.constexpr,
    block_n: tl.constexpr,
    block_d: tl.constexpr,
):
    kv_head = tl.program_id(0)
    token_block = tl.program_id(1)
    group_offsets = tl.arange(0, block_g)
    token_offsets = token_block * block_n + tl.arange(0, block_n)
    dim_offsets = tl.arange(0, block_d)
    valid_groups = group_offsets < groups
    valid_tokens = token_offsets < context_length
    query_heads = kv_head * groups + group_offsets
    q = tl.load(
        q_ptr + query_heads[:, None] * head_dim + dim_offsets[None, :],
        mask=valid_groups[:, None] & (dim_offsets[None, :] < head_dim),
        other=0.0,
    )
    key_offsets = (
        (kv_head * context_length + token_offsets[:, None]) * head_dim
        + dim_offsets[None, :]
    )
    keys = tl.load(
        keys_ptr + key_offsets,
        mask=valid_tokens[:, None] & (dim_offsets[None, :] < head_dim),
        other=0.0,
    )
    scores = tl.dot(q, tl.trans(keys), out_dtype=tl.float32)
    tl.store(
        scores_ptr
        + query_heads[:, None] * context_length
        + token_offsets[None, :],
        scores,
        mask=valid_groups[:, None] & valid_tokens[None, :],
    )


def contiguous_full_qk(
    q_heads: torch.Tensor,
    keys: torch.Tensor,
    *,
    groups: int,
    block_n: int = 128,
    num_warps: int = 4,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    num_heads, head_dim = q_heads.shape
    num_kv_heads, context_length, key_dim = keys.shape
    if key_dim != head_dim or num_heads != num_kv_heads * groups:
        raise ValueError("Invalid GQA shapes.")
    if output is None:
        output = torch.empty(
            (num_heads, context_length), device=q_heads.device, dtype=torch.float32
        )
    if output.shape != (num_heads, context_length) or output.dtype != torch.float32:
        raise ValueError("output must have shape [H,L] and dtype float32.")
    _contiguous_full_qk_kernel[
        (num_heads, triton.cdiv(context_length, block_n))
    ](
        q_heads,
        keys,
        output,
        context_length=context_length,
        groups=groups,
        head_dim=head_dim,
        block_n=block_n,
        block_d=triton.next_power_of_2(head_dim),
        num_warps=num_warps,
    )
    return output


def contiguous_full_qk_gqa(
    q_heads: torch.Tensor,
    keys: torch.Tensor,
    *,
    groups: int,
    block_n: int = 128,
    num_warps: int = 4,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    num_heads, head_dim = q_heads.shape
    num_kv_heads, context_length, key_dim = keys.shape
    if key_dim != head_dim or num_heads != num_kv_heads * groups:
        raise ValueError("Invalid GQA shapes.")
    if output is None:
        output = torch.empty(
            (num_heads, context_length), device=q_heads.device, dtype=torch.float32
        )
    if output.shape != (num_heads, context_length) or output.dtype != torch.float32:
        raise ValueError("output must have shape [H,L] and dtype float32.")
    _contiguous_full_qk_gqa_kernel[
        (num_kv_heads, triton.cdiv(context_length, block_n))
    ](
        q_heads,
        keys,
        output,
        context_length=context_length,
        groups=groups,
        head_dim=head_dim,
        block_g=16,
        block_n=block_n,
        block_d=triton.next_power_of_2(head_dim),
        num_warps=num_warps,
    )
    return output
