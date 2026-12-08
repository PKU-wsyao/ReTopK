# ReTopK

Implementation of **Recall Before You Rank: Similarity-Guided Top-K Reuse for Efficient Long-Context Attention**, accepted at AAAI 2027. [Paper on arXiv](https://arxiv.org/abs/2607.27692)

ReTopK accelerates sparse attention during decoding by reusing token indices. Each query head finds similar past queries, combines their selected indices with the most recent tokens, and reranks those candidates using the current query. Low similarity or a scheduled refresh triggers exact selection over the full KV history.

![Exact Top-K scans all keys on each step. ReTopK recalls cached indices, adds a recent window and scores the resulting candidate set.](docs/method.png)

## Quick start

Clone the repository, install the Transformers adapter and run a short continuation. The example uses a small support budget so retrieval can begin on a short prompt.

```bash
git clone https://github.com/PKU-wsyao/ReTopK.git
cd ReTopK
python -m pip install -e '.[hf]'
retopk-generate --model Qwen/Qwen3-1.7B \
  --prompt "A sparse attention layer retrieves a small set of keys. Reusing them can" \
  --top-k 8 --cache-size 4 --reuse-count 2 --recent-window 2 --max-new-tokens 16
```

Omit the routing flags to use the paper's defaults, including `K=512`. The model argument also accepts a local checkpoint directory. Use `--chat` for tokenizers with a chat template. For Triton kernels on Linux, install `python -m pip install -e '.[hf,cuda]'` with a CUDA build of PyTorch.

To try the selector on CPU with synthetic tensors and no model download, run the reference check from the repository root:

```bash
python -m pip install -e .
python scripts/smoke_test.py
```

## Use in Python

```python
from transformers import AutoTokenizer
from retopk.transformers import generate, load_model

checkpoint = "Qwen/Qwen2.5-7B"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = load_model(checkpoint, device_map="auto", dtype="auto")
ids = tokenizer("An efficient attention mechanism", return_tensors="pt").input_ids
ids = ids.to(model.get_input_embeddings().weight.device)
tokens = generate(model, ids, max_new_tokens=32)
print(tokenizer.decode(tokens[0, ids.shape[1]:], skip_special_tokens=True))
```

The adapter generates greedily from one unpadded text prompt. It preserves each model's positional encoding and restores its native attention after generation. The repository provides the method, PyTorch reference, Triton operators and model integration. Model weights and tokenizers are available from their publishers.

- [Model support and validation](docs/usage.md#models) covers the 12 checkpoints in the paper and appendix, including Qwen2.5-1M and the hybrid Qwen3.8-27B text decoder.
- [Routing and long-context settings](docs/usage.md#routing) describes per-head and grouped selection, threshold presets and Qwen3 YaRN settings.
- [Tensor API and correctness checks](docs/usage.md#tensor-api) shows how to use the selector in a custom decoder and check the implementations.

## Citation

If ReTopK contributes to your work, please cite the AAAI 2027 paper. GitHub's **Cite this repository** button provides the citation in BibTeX and APA. [Citation metadata](CITATION.cff)

## License

The ReTopK implementation is available under the [MIT License](LICENSE).
