"""Current-query scoring shared by the tensor API and the model adapters."""

import torch


class TokenAttention:
    """Score one causal prefix, sharing a support per query head or per KV head."""

    def __init__(self, query, keys, values, *, grouped=False, scaling=None,
                 chunk_queries=None, chunk_length=None):
        if keys.ndim != 3 or values.shape != keys.shape or query.ndim != 2:
            raise ValueError("expected query [Hq,D] and keys/values [Hkv,L,D]")
        heads, dim = query.shape
        kv_heads, self.length, key_dim = keys.shape
        if not kv_heads or not heads or not self.length or heads % kv_heads or dim != key_dim:
            raise ValueError("incompatible GQA heads, prefix length or head dimension")
        self.groups = heads // kv_heads
        self.grouped = grouped
        self.units = kv_heads if grouped else heads
        self.heads_per_unit = heads // self.units
        self.keys = keys
        self.values = values
        self.query = query
        self.scaling = dim ** -0.5 if scaling is None else scaling
        self.routing_query = query.float().reshape(self.units, self.heads_per_unit, dim).mean(1)
        self.variants = query.unsqueeze(0) if chunk_queries is None else chunk_queries
        self.chunk_length = chunk_length
        if chunk_queries is not None and (chunk_queries.shape != (3, heads, dim) or not chunk_length):
            raise ValueError("DCA needs three [Hq,D] query variants and a positive chunk length")
        self.rank_queries = self.variants.float().reshape(
            -1, self.units, self.heads_per_unit, dim
        ).mean(2)

    def logits(self, unit, indices=None, *, individual=False):
        """Compute logits over the entire prefix or only the supplied indices."""
        kv = unit if self.grouped else unit // self.groups
        keys = self.keys[kv] if indices is None else self.keys[kv, indices]
        keys = keys.float().T
        first = unit * self.heads_per_unit
        queries = (self.variants[:, first:first + self.heads_per_unit].float()
                   if individual else self.rank_queries[:, unit:unit + 1])
        if self.chunk_length is None:
            return (queries[0] @ keys) * self.scaling
        # Each key uses the query rotation for its relative DCA chunk.
        current = ((self.length - 1) // self.chunk_length) * self.chunk_length
        positions = indices if indices is not None else torch.arange(self.length, device=keys.device)
        regions = (positions < current).long() + (positions < current - self.chunk_length).long()
        scores = (queries @ keys).gather(
            0, regions[None, None, :].expand(1, queries.shape[1], -1)
        )
        return scores.squeeze(0) * self.scaling

    def select(self, unit, top_k, candidates=None):
        scores, positions = self.logits(unit, candidates)[0].topk(top_k)
        indices = positions if candidates is None else candidates[positions]
        return scores, indices

    def output(self, unit, scores, indices):
        kv = unit if self.grouped else unit // self.groups
        logits = self.logits(unit, indices, individual=True) if self.heads_per_unit > 1 else scores[None]
        return (logits.softmax(-1) @ self.values[kv, indices].float()).to(self.query.dtype)
