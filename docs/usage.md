# Using ReTopK

## Models

Pass a Transformers checkpoint ID or local directory to `load_model` or `retopk-generate`. The adapter reads the architecture from the checkpoint configuration. Use `--device auto` for automatic placement, or choose a device such as `cpu` or `cuda:0`.

| Checkpoints | Attention handling | Validation |
| --- | --- | --- |
| Llama-2-7B, Llama-2-7B-Chat | Llama multi-head attention | Published configs with reduced, randomly initialized models |
| LongChat-7B-32K (`lmsys/longchat-7b-v1.5-32k`) | Linear RoPE from the checkpoint | Published config with a reduced, randomly initialized model |
| Llama-3.1-8B | Grouped-query attention and Llama 3 RoPE | Pretrained weights |
| Qwen2-7B-Instruct | Qwen2 grouped-query attention | Published config with a reduced, randomly initialized model |
| Qwen2.5-7B, Qwen2.5-14B | Qwen2 grouped-query attention | Pretrained weights |
| Qwen2.5-7B-Instruct-1M | Dual chunk attention and insertion-time length scaling | Pretrained weights on short text, separate cross-chunk numerical checks |
| Qwen3-1.7B, Qwen3-4B, Qwen3-8B | Q/K normalization, per-head or shared supports | Pretrained weights |
| Qwen3.8-27B | Grouped supports on 16 full-attention layers, native gating, partial RoPE and 48 recurrent layers | Pretrained weights on two GPUs |

Weight-based checks exercised short generation. The long-context quality and speed measurements are reported in the [paper](https://arxiv.org/abs/2607.27692).

## Routing

| Python setting | CLI flag | Default | Meaning |
| --- | --- | ---: | --- |
| `top_k` | `--top-k` | 512 | Selected keys per head or group |
| `cache_size` | `--cache-size` | 32 | Query/support pairs per FIFO |
| `reuse_count` | `--reuse-count` | 4 | Historical queries recalled |
| `recent_window` | `--recent-window` | 32 | Recent tokens added to the candidates |
| `similarity_threshold` | `--threshold` | 0.85 | Minimum cosine similarity for reuse |
| `refresh_interval` | `--refresh-interval` | 128 | Exact refresh at positive multiples of this decode offset. Set to 0 to disable |

Each call to `generate` runs dense causal prefill and seeds a fresh FIFO. Decoding uses Exact Top-K on the available prefix until the FIFO contains enough eligible entries. The adapter supports a single unpadded text prompt, greedy decoding and a growing KV cache. Run one generation at a time per model instance.

The default granularity is one support per query head, except for Qwen3.8-27B, which uses a support per KV group and a threshold of 0.80. With `--granularity group`, the mean rotated query selects the group's indices. Each query head still computes its own weights over those indices. In Python, start from the model's defaults when changing a single setting:

```python
from dataclasses import replace
from retopk.transformers import default_config, generate

config = replace(default_config(model), top_k=256)
tokens = generate(model, ids, config=config, max_new_tokens=32)
```

From the repository root, pass `--config configs/main_k512.json` or `--config configs/quality_tau090.json` to load the paper's 0.85 or 0.90 setting. Explicit flags override the JSON file. With `--backend auto`, supported CUDA shapes use Triton for recall and candidate scoring. Use `--backend torch` to select the portable decoding reference.

### Long contexts

Qwen3 uses native RoPE at 32K. The appendix uses YaRN factors of 2 at 64K and 4 at 128K. For example, to load the 128K configuration:

```python
from transformers import AutoConfig
from retopk.transformers import load_model

checkpoint = "Qwen/Qwen3-4B"
cfg = AutoConfig.from_pretrained(checkpoint)
cfg.max_position_embeddings = 131072
cfg.rope_parameters = dict(rope_type="yarn", rope_theta=1000000.0,
                           factor=4.0, original_max_position_embeddings=32768)
model = load_model(checkpoint, config=cfg, device_map="auto", dtype="auto")
```

For 64K, use 65536 positions and a factor of 2. Qwen2.5-7B-Instruct-1M reads its own dual chunk settings from the checkpoint. Allow memory for dense prefill and the complete KV cache.

## Tensor API

For a custom decoder, import `ReTopKConfig` and `ReTopKState` from `retopk`. Initialize `ReTopKState.from_prefill_tail(config, queries, supports)` with aligned prefill queries of shape `[T, H, D]` and their causal exact supports `[T, H, K]`. Supply at least `cache_size` eligible tokens, each with at least `top_k` keys available.

For each new token, call `result = state.step(query, keys, values)`. The query has shape `[Hq, D]`. Keys and values have shape `[Hkv, L, D]` and include the current token. Read `result.output`, `result.support` and `result.route` for the attention output, selected indices and route per selection unit. For grouped selection, seed with group-mean queries and group supports and use `state.step(..., grouped=True)`. The [CPU check](../scripts/smoke_test.py) contains a runnable example.

## Correctness checks

Run these from the repository root:

| Command | Requires | Checks |
| --- | --- | --- |
| `python scripts/smoke_test.py` | PyTorch | Recall, reranking, fallback, refresh and FIFO updates |
| `python scripts/model_smoke_test.py` | Transformers | Prefill, cached decoding, repeated requests and restoration of native attention on small random models |
| `python scripts/kernel_smoke_test.py` | NVIDIA CUDA and Triton | Candidate indices, outputs and FIFO state against PyTorch for reuse and fallback |

The numerical checks use synthetic inputs and require no checkpoint download. BF16 reductions may round differently across backends. The validated environment used Python 3.10, PyTorch 2.5.1 with CUDA 12.1, Transformers 5.9.0, Accelerate 1.15.0, Triton 3.1.0 and NVIDIA L20 GPUs.
