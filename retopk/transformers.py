"""Text generation for the decoder architectures evaluated in the ReTopK paper."""

from contextlib import ExitStack, contextmanager
from copy import copy
from importlib.util import find_spec
from threading import RLock
from types import MethodType

import torch
import torch.nn.functional as F
from transformers import AttentionInterface, AutoConfig, AutoModelForCausalLM, GenerationConfig
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from . import dca
from .reference import ReTopKConfig, ReTopKState
from .selection import TokenAttention


def default_config(model, granularity="auto"):
    """Return the paper's default operating point for this text decoder."""
    hybrid = model.config.get_text_config().model_type == "qwen3_5_text"
    return ReTopKConfig(similarity_threshold=0.80 if hybrid and granularity != "head" else 0.85)


class _LayerDecoder:
    def __init__(self, config, grouped, rotary, backend):
        self.config = config
        self.grouped = grouped
        self.dca = rotary
        self.use_triton = backend == "auto" and torch.version.cuda is not None and find_spec("triton") is not None
        self.seen = 0
        self.state = None
        self.workspace = None

    def token(self, q, k, v, scale, position, variants):
        return TokenAttention(
            q[0, :, position], k[0], v[0], grouped=self.grouped, scaling=scale,
            chunk_queries=None if variants is None else variants[:, 0, :, position],
            chunk_length=self.dca.length if self.dca else None,
        )

    def prefill(self, q, k, v, scale, variants=None):
        n = q.shape[2]
        if n != k.shape[2] or self.seen:
            raise ValueError("expected an empty KV cache and a complete, unpadded prompt")
        sample = self.token(q, k, v, scale, -1, variants)
        self.state = ReTopKState.empty(self.config, sample.routing_query)
        # A seed support is valid only when its own causal prefix contains K keys.
        start = max(n - self.config.cache_size, self.config.top_k - 1)
        for pos in range(start, n):
            attention = self.token(q, k[:, :, :pos + 1], v[:, :, :pos + 1], scale, pos, variants)
            self.state.seed(attention)
        self.seen = n

    def decode(self, q, k, v, scale, variants=None):
        if q.shape[2] != 1 or k.shape[2] != self.seen + 1:
            raise ValueError("expected one new token and a growing full-history KV cache")
        cfg, state = self.config, self.state
        length = k.shape[2]
        if length < cfg.top_k and (self.dca is None or length <= self.dca.length):
            # Every available key is selected and no K-sized FIFO entry exists yet.
            # A single decode query can attend the whole populated KV prefix.
            query = q if variants is None else variants[0]
            output = F.scaled_dot_product_attention(query, k, v, scale=scale, enable_gqa=True)
            state.decode_step += 1
            self.seen = length
            return output.transpose(1, 2)
        attn = self.token(q, k, v, scale, 0, variants)
        capacity = cfg.reuse_count * cfg.top_k + cfg.recent_window
        dim = q.shape[-1]
        refresh = cfg.refresh_interval and state.decode_step and state.decode_step % cfg.refresh_interval == 0
        fused = (
            self.use_triton and q.is_cuda
            and state.valid_entries == cfg.cache_size and not refresh
            and cfg.recent_window <= attn.length and capacity <= 4096
            and dim & (dim - 1) == 0 and k.is_contiguous() and v.is_contiguous()
            and torch.cuda.get_device_capability(q.device)[0] >= 8
        )
        if fused:
            from .cuda_decode import fused_step
            output, self.workspace = fused_step(state, attn, self.workspace)
        else:
            output = state._step(attn).output
        self.seen += 1
        return output[None, None]


def _attention(module, query, key, value, attention_mask, scaling, **kwargs):
    decoder = module.config._retopk_decoder
    if not decoder.seen:
        output = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling)
        decoder.prefill(query, key, value, scaling)
        return output
    return decoder.decode(query, key, value, scaling), None


_BACKEND = "retopk_paper_decode"
AttentionInterface.register(_BACKEND, _attention)
_install_lock = RLock()


def _restore_attr(module, name, present, value):
    if present:
        setattr(module, name, value)
    else:
        delattr(module, name)


@contextmanager
def _session(model, config, granularity, backend):
    text_cfg = model.config.get_text_config()
    family = text_cfg.model_type
    if family not in ("llama", "qwen2", "qwen3", "qwen3_5_text"):
        raise ValueError(f"unsupported text model architecture: {family}")
    if granularity not in ("auto", "head", "group") or backend not in ("auto", "torch"):
        raise ValueError("granularity must be auto/head/group and backend must be auto/torch")
    grouped = family == "qwen3_5_text" if granularity == "auto" else granularity == "group"
    if config is None:
        config = default_config(model, granularity)
    backbone = getattr(model.model, "language_model", model.model)
    rotary = dca.DualChunkRotary(text_cfg) if getattr(text_cfg, "dual_chunk_attention_config", None) else None
    modules = [layer.self_attn for layer in backbone.layers if hasattr(layer, "self_attn")]
    if not modules or any(getattr(m, "sliding_window", None) for m in modules):
        raise ValueError("the decoder must retain the full KV history on its attention layers")
    with ExitStack() as cleanup:
        with _install_lock:
            if any(hasattr(m.config, "_retopk_decoder") for m in modules):
                raise RuntimeError("another ReTopK generation is already using this model")
            for module in modules:
                original = module.config
                local = copy(original)
                local._attn_implementation = _BACKEND
                local._retopk_decoder = _LayerDecoder(config, grouped, rotary, backend)
                cleanup.callback(setattr, module, "config", original)
                module.config = local
                if rotary:
                    # Accelerate wraps forward to place inputs/weights on the execution device.
                    name = "_old_forward" if hasattr(module, "_hf_hook") and "_old_forward" in vars(module) else "forward"
                    cleanup.callback(_restore_attr, module, name, name in vars(module), vars(module).get(name))
                    setattr(module, name, MethodType(dca.attention_forward, module))
        yield


def load_model(model_id, **kwargs):
    """Load a local path or Hub checkpoint, selecting the text decoder of Qwen3.8."""
    options = {k: kwargs[k] for k in ("revision", "cache_dir", "local_files_only", "token") if k in kwargs}
    config = kwargs.pop("config", None)
    if config is None:
        config = AutoConfig.from_pretrained(model_id, **options)
    if config.model_type == "qwen3_5":
        config = config.text_config
    kwargs.setdefault("attn_implementation", "sdpa")
    return AutoModelForCausalLM.from_pretrained(model_id, config=config, **kwargs).eval()


@torch.inference_mode()
def generate(model, input_ids, *, config=None, granularity="auto", backend="auto", max_new_tokens=32):
    """Generate greedily from one unpadded text prompt, returning prompt + continuation.

    A fresh FIFO is seeded from dense prefill on every call. Supply token IDs on
    the embedding device. The model's native attention is restored on return.
    """
    if model.training:
        raise ValueError("call model.eval() before ReTopK generation")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.shape[1]:
        raise ValueError("input_ids must contain one nonempty unpadded prompt [1,T]")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    native = model.generation_config
    generation = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                                  use_cache=True, cache_implementation="dynamic",
                                  bos_token_id=native.bos_token_id, eos_token_id=native.eos_token_id,
                                  pad_token_id=native.pad_token_id)
    with _session(model, config, granularity, backend):
        return model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                              generation_config=generation)
