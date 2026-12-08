"""Offline checks for the model adapters, using small randomly initialized decoders."""

from pathlib import Path
import sys

import torch
from transformers import (
    AutoModelForCausalLM, LlamaConfig, Qwen2Config, Qwen3Config, Qwen3_5TextConfig,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retopk import ReTopKConfig, exact_topk_attention
from retopk.dca import DualChunkRotary
from retopk.selection import TokenAttention
from retopk.transformers import _session, generate


def model_configs():
    common = dict(vocab_size=80, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                  bos_token_id=1, eos_token_id=None, pad_token_id=0)
    llama = dict(common, num_key_value_heads=4)
    yield "Llama 2 base/chat", LlamaConfig(**llama)
    yield "LongChat linear RoPE", LlamaConfig(**llama, rope_parameters={
        "rope_type": "linear", "rope_theta": 10000.0, "factor": 8.0})
    yield "Llama 3.1 GQA", LlamaConfig(**common, rope_parameters={
        "rope_type": "llama3", "rope_theta": 500000.0, "factor": 8.0,
        "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 64})
    yield "Qwen2 / Qwen2.5", Qwen2Config(**common)
    yield "Qwen2.5 dual chunk", Qwen2Config(**common, dual_chunk_attention_config={
        "chunk_size": 8, "local_size": 2, "original_max_position_embeddings": 8})
    yield "Qwen3", Qwen3Config(**common, head_dim=16)
    yield "Qwen3 YaRN", Qwen3Config(**common, head_dim=16, rope_parameters={
        "rope_type": "yarn", "rope_theta": 1000000.0, "factor": 2.0,
        "original_max_position_embeddings": 64})
    yield "Qwen3.8 hybrid text", Qwen3_5TextConfig(
        **common, head_dim=16, layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_conv_kernel_dim=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.5})


def check_model(name, config):
    model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa").eval()
    prompt = torch.arange(2, 19)[None]
    token = torch.tensor([[21]])
    dca = bool(getattr(config, "dual_chunk_attention_config", None))
    # Before the first DCA boundary native RoPE and DCA have identical geometry.
    prefix = prompt[:, :4] if dca else prompt
    def logits():
        prefill = model(prefix, use_cache=True)
        decode = model(token, past_key_values=prefill.past_key_values, use_cache=True)
        return prefill.logits, decode.logits

    expected = logits()
    full_budget = ReTopKConfig(top_k=32)
    with _session(model, full_budget, "auto", "torch"):
        for actual, target in zip(logits(), expected):
            torch.testing.assert_close(actual, target, atol=2e-5, rtol=2e-5)

    cfg = ReTopKConfig(top_k=4, cache_size=3, reuse_count=2, recent_window=2,
                       similarity_threshold=-1.0, refresh_interval=2)
    layers = [layer.self_attn for layer in model.model.layers if hasattr(layer, "self_attn")]
    native_configs = [layer.config for layer in layers]
    with _session(model, cfg, "auto", "torch"):
        cache = model(prompt, use_cache=True).past_key_values
        for _ in range(3):
            cache = model(token, past_key_values=cache, use_cache=True).past_key_values
        for layer in layers:
            adapter = layer.config._retopk_decoder
            units = config.num_key_value_heads if config.model_type == "qwen3_5_text" else config.num_attention_heads
            assert adapter.state.support_cache.shape == (units, cfg.cache_size, cfg.top_k)
            assert adapter.seen == prompt.shape[1] + 3 and adapter.state.decode_step == 3
            assert adapter.state.valid_entries == cfg.cache_size
    first = generate(model, prompt, config=cfg, max_new_tokens=4)
    again = generate(model, prompt, config=cfg, max_new_tokens=4)
    assert first.equal(again) and first.shape == (1, prompt.shape[1] + 4)
    assert all(layer.config is native for layer, native in zip(layers, native_configs))
    torch.testing.assert_close(logits()[1], expected[1])
    print("PASS:", name)


def check_shared_support():
    # Independent grouped oracle: select by the mean logit, then weight each head separately.
    query, keys, values = torch.randn(6, 16), torch.randn(2, 30, 16), torch.randn(2, 30, 16)
    output, support = exact_topk_attention(query, keys, values, 5, grouped=True)
    scores = (query.reshape(2, 3, 16) @ keys.transpose(1, 2)) / 4
    ids = scores.mean(1).topk(5).indices
    assert torch.equal(support, ids)
    for group in range(2):
        weights = scores[group, :, ids[group]].softmax(-1)
        torch.testing.assert_close(output[3*group:3*group+3], weights @ values[group, ids[group]])


def check_short_prompt():
    model = AutoModelForCausalLM.from_config(next(model_configs())[1], attn_implementation="sdpa").eval()
    cfg = ReTopKConfig(top_k=4, cache_size=2, reuse_count=1)
    layer = model.model.layers[0].self_attn
    original = layer.config
    with _session(model, cfg, "head", "torch"):
        cache = model(torch.tensor([[1]]), use_cache=True).past_key_values
        decoder = layer.config._retopk_decoder
        assert decoder.state.valid_entries == 0
        for step, expected in enumerate([0, 0, 1, 2, 2], start=1):
            cache = model(torch.tensor([[step + 1]]), past_key_values=cache, use_cache=True).past_key_values
            assert decoder.state.valid_entries == expected and decoder.state.decode_step == step
    try:
        with _session(model, cfg, "head", "torch"):
            raise RuntimeError("interrupted request")
    except RuntimeError as exc:
        assert str(exc) == "interrupted request"
    assert layer.config is original


def check_dca(device="cpu", dtype=torch.float32):
    # Compare both dense prefill and decode scoring against explicit per-key regional rotations.
    config = Qwen2Config(dual_chunk_attention_config={
        "chunk_size": 8, "local_size": 2, "original_max_position_embeddings": 8})
    rotary = DualChunkRotary(config)
    n, dim = 20, 16
    q = torch.randn(1, 4, n, dim, device=device, dtype=dtype)
    k = torch.randn(1, 2, n, dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    canonical, variants, rotated, gain = rotary.project(q, k, torch.arange(n, device=device), n)
    actual = rotary.dense(variants, rotated, v, gain / dim**0.5)
    for t in range(n):
        positions = torch.arange(t + 1, device=device)
        regions = (t // rotary.length - positions // rotary.length).clamp_max(2)
        q_for_key = variants[regions, 0, :, t].transpose(0, 1).float()
        keys = rotated[0, :, :t + 1].repeat_interleave(2, dim=0).float()
        scores = (q_for_key * keys).sum(-1) * (gain / dim**0.5)
        values = v[0, :, :t + 1].repeat_interleave(2, dim=0).float()
        expected = (scores.softmax(-1).unsqueeze(-1) * values).sum(1)
        tol = 0.015 if dtype == torch.bfloat16 else 2e-5
        torch.testing.assert_close(actual[0, t].float(), expected, atol=tol, rtol=tol)
        attention = TokenAttention(canonical[0, :, t], rotated[0, :, :t+1], v[0, :, :t+1],
                                   chunk_queries=variants[:, 0, :, t], chunk_length=rotary.length,
                                   scaling=gain / dim**0.5)
        for head in range(4):
            torch.testing.assert_close(attention.logits(head)[0], scores[head], atol=2e-5, rtol=2e-5)
    print("PASS: DCA regional scores and causal prefill on", device)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(11)
    check_shared_support()
    check_short_prompt()
    check_dca()
    for name, config in model_configs():
        check_model(name, config)
    if torch.cuda.is_available():
        check_dca("cuda", torch.bfloat16)


if __name__ == "__main__":
    main()
