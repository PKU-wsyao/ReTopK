"""Generate a greedy continuation with ReTopK from one text prompt."""

import argparse
import json
from dataclasses import fields, replace
from pathlib import Path

from .reference import ReTopKConfig


def main():
    parser = argparse.ArgumentParser(prog="retopk-generate", description=__doc__)
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local checkpoint")
    parser.add_argument("--prompt", required=True, help="one unpadded text prompt")
    parser.add_argument("--chat", action="store_true", help="apply the tokenizer's chat template")
    parser.add_argument("--device", default="auto", help="auto (default), cpu, cuda:0, etc.")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="continuation length limit (default: 32)")
    parser.add_argument("--revision", help="Hub revision for both tokenizer and weights")

    routing = parser.add_argument_group("routing", "Explicit flags override the JSON configuration.")
    routing.add_argument("--config", type=Path, help="path to a JSON object of ReTopKConfig settings")
    routing.add_argument("--top-k", type=int, help="keys selected per head or group")
    routing.add_argument("--cache-size", type=int, help="historical query/support pairs per FIFO")
    routing.add_argument("--reuse-count", type=int, help="historical queries recalled per step")
    routing.add_argument("--recent-window", type=int, help="recent tokens included in every candidate set")
    routing.add_argument("--refresh-interval", type=int, help="steps between exact refreshes (0 disables)")
    routing.add_argument("--threshold", dest="similarity_threshold", type=float, help="minimum similarity for reuse")
    routing.add_argument("--granularity", choices=("auto", "head", "group"), default="auto",
                         help="keep one support per query head or KV group (default: model-specific)")
    routing.add_argument("--backend", choices=("auto", "torch"), default="auto",
                         help="automatic Triton dispatch or the portable PyTorch reference")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    try:
        options = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
        if not isinstance(options, dict):
            raise ValueError("expected a JSON object")
        for field in fields(ReTopKConfig):
            override = getattr(args, field.name)
            if override is not None:
                options[field.name] = override
        config = ReTopKConfig(**options)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(f"invalid routing configuration: {exc}")

    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        if exc.name != "transformers":
            raise
        parser.error("generation requires Transformers. From the checkout run: python -m pip install '.[hf]'")
    from .transformers import default_config, generate, load_model

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if args.chat:
        if not tokenizer.chat_template:
            parser.error("this tokenizer has no chat template. Pass a formatted --prompt without --chat")
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}], tokenize=False, add_generation_prompt=True,
        )
    else:
        prompt = args.prompt
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=not args.chat).input_ids
    if ids.shape[1] == 0:
        parser.error("the prompt produced no tokens")

    model = load_model(args.model, revision=args.revision, device_map=args.device, dtype="auto")
    if "similarity_threshold" not in options:
        defaults = default_config(model, args.granularity)
        config = replace(config, similarity_threshold=defaults.similarity_threshold)
    ids = ids.to(model.get_input_embeddings().weight.device)
    tokens = generate(model, ids, config=config, granularity=args.granularity,
                      backend=args.backend, max_new_tokens=args.max_new_tokens)
    print(tokenizer.decode(tokens[0, ids.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
