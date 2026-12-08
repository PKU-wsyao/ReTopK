"""Qwen2.5-1M dual chunk attention (dense prefill, regional QK scoring on decode)."""

import math

import torch
import torch.nn.functional as F


class DualChunkRotary:
    def __init__(self, config):
        settings = config.dual_chunk_attention_config
        self.size = settings["chunk_size"]
        self.length = self.size - settings["local_size"]
        self.original = settings["original_max_position_embeddings"]
        self.base = config.rope_parameters["rope_theta"]
        if not 0 < self.length <= self.size or self.original <= 0:
            raise ValueError("invalid dual chunk attention geometry")

    def project(self, q, k, positions, length):
        dim = q.shape[-1]
        inv = self.base ** (-torch.arange(0, dim, 2, device=q.device, dtype=torch.float32) / dim)
        local = positions % self.length

        def rotate(x, pos):
            phase = pos.float()[:, None] * inv
            cos = phase.cos().repeat(1, 2).to(x.dtype)
            sin = phase.sin().repeat(1, 2).to(x.dtype)
            a, b = x.chunk(2, dim=-1)
            return x * cos + torch.cat((-b, a), dim=-1) * sin

        q0 = rotate(q, local)
        variants = [q0, rotate(q, (local + self.length).clamp_max(self.size)),
                    rotate(q, torch.full_like(local, self.size))]
        gain = max(1.0, 1.0 + 0.1 * math.log(length / self.original))
        return q0, torch.stack(variants), rotate(k, local) * gain, gain

    def dense(self, q, k, v, scale):
        """Merge the three regions with one shared softmax normalization."""
        n = k.shape[2]
        if n <= self.length:
            return F.scaled_dot_product_attention(q[0], k, v, is_causal=True, scale=scale,
                                                  enable_gqa=True).transpose(1, 2)
        if k.is_cuda and torch.version.cuda and torch.backends.cuda.is_flash_attention_available():
            params = torch.backends.cuda.SDPAParams(q[0], k, v, None, 0.0, True, True)
            if torch.backends.cuda.can_use_flash_attention(params):
                return self._flash_chunks(q, k, v, scale)
        # Bound temporary logits even when a long prefill spans multiple chunks.
        # The streaming softmax accumulates all regions in FP32.
        _, batch, heads, _, dim = q.shape
        kv_heads = k.shape[1]
        groups = heads // kv_heads
        out = torch.empty_like(q[0])
        for chunk in range(0, n, self.length):
            chunk_end = min(n, chunk + self.length)
            for start in range(chunk, chunk_end, 128):
                end = min(chunk_end, start + 128)
                pos = torch.arange(start, end, device=k.device)
                shape = (batch, kv_heads, groups, end-start, 1)
                largest = torch.full(shape, -torch.inf, device=k.device)
                denom = torch.zeros_like(largest)
                total = torch.zeros((*shape[:-1], dim), device=k.device, dtype=torch.float32)
                previous = max(0, chunk - self.length)
                # Current chunk first: each query has a valid key in its first tile.
                for index, left, right in ((0, chunk, end), (1, previous, chunk), (2, 0, previous)):
                    queries = q[index, :, :, start:end].float().reshape(*shape[:-1], dim)
                    for lo in range(left, right, 2048):
                        hi = min(right, lo + 2048)
                        keys = k[:, :, None, lo:hi].float()
                        scores = (queries @ keys.transpose(-1, -2)) * scale
                        if index == 0:
                            scores.masked_fill_(pos[:, None] < torch.arange(lo, hi, device=k.device), -torch.inf)
                        new_max = torch.maximum(largest, scores.amax(-1, keepdim=True))
                        old_weight = (largest - new_max).exp()
                        weights = (scores - new_max).exp()
                        total = total * old_weight + weights @ v[:, :, None, lo:hi].float()
                        denom = denom * old_weight + weights.sum(-1, keepdim=True)
                        largest = new_max
                out[:, :, start:end] = (total / denom).reshape(batch, heads, end-start, dim)
        return out.transpose(1, 2)

    def _flash_chunks(self, q, k, v, scale):
        """Merge exact regional FlashAttention outputs using their log normalizers."""
        output = torch.empty_like(q[0])
        for start in range(0, k.shape[2], self.length):
            end = min(start + self.length, k.shape[2])
            previous = max(0, start - self.length)
            parts, normalizers = [], []
            for variant, left, right in ((0, start, end), (1, previous, start), (2, 0, previous)):
                if left == right:
                    continue
                part, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
                    q[variant, :, :, start:end], k[:, :, left:right], v[:, :, left:right],
                    0.0, variant == 0, False, scale=scale,
                )
                parts.append(part)
                normalizers.append(lse)
            if len(parts) == 1:
                output[:, :, start:end] = parts[0]
            else:
                weights = torch.stack(normalizers).softmax(0).unsqueeze(-1)
                output[:, :, start:end] = (torch.stack(parts) * weights).sum(0)
        return output.transpose(1, 2)


def attention_forward(module, hidden_states, position_embeddings, attention_mask=None,
                      past_key_values=None, **kwargs):
    """Qwen2 native projections and KV cache with DCA rotations before insertion."""
    state = module.config._retopk_decoder
    n = hidden_states.shape[1]
    length = state.seen + n
    pos = torch.arange(state.seen, length, device=hidden_states.device)
    shape = (*hidden_states.shape[:-1], -1, module.head_dim)
    q = module.q_proj(hidden_states).view(shape).transpose(1, 2)
    k = module.k_proj(hidden_states).view(shape).transpose(1, 2)
    v = module.v_proj(hidden_states).view(shape).transpose(1, 2)
    canonical, variants, k, gain = state.dca.project(q, k, pos, length)
    if past_key_values is None:
        raise ValueError("DCA decoding requires use_cache=True")
    k, v = past_key_values.update(k, v, module.layer_idx)
    if not state.seen:
        out = state.dca.dense(variants, k, v, module.scaling * gain)
        state.prefill(canonical, k, v, module.scaling, variants)
    else:
        out = state.decode(canonical, k, v, module.scaling, variants * gain)
    return module.o_proj(out.reshape(*hidden_states.shape[:-1], -1)), None
