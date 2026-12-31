"""Retrofitted recurrent depth (a looped middle block) for Hugging Face Qwen2 models.

Follows:
- arXiv:2608.11233 (Mark Shapiro): split Qwen2.5-0.5B-Instruct (24 layers) into
  prelude [0, 6), weight-tied recurrent block [6, 18), and coda [18, 24), with a
  gated re-entry bridge applied on rounds 2..k to mix the carried hidden state with
  the saved prelude output. A small adapter + bridge budget nearly matched full-block
  training.
- arXiv:2511.07384 (McLeish et al.): use a recurrence curriculum that starts at k=1
  and progressively opens deeper loop counts during training to keep optimization
  stable and compute manageable.

Pure-Python helpers import with only the standard library so CI tests can run without
torch or transformers. PyTorch / transformers are imported lazily inside the wrapper
functions.
"""
from __future__ import annotations

import math
import random
import types
import unicodedata
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Sequence

# Recorded honestly wherever looped models are evaluated.
ENGINE_WORK_NOTE = (
    "llama.cpp and our phone engine cannot run a looped model today because their Qwen2 "
    "graph assumes each layer runs once in a fixed sequence and allocates one KV-cache "
    "slot per layer. Running it there would need three changes: export the loop indices "
    "and re-entry bridge weights in GGUF metadata, add a loop over layers [a, b) with "
    "the gated bridge op to the computation graph, and allocate separate KV-cache slots "
    "for each loop round (or unroll the weights, which loses the parameter savings)."
)


@dataclass
class LoopConfig:
    """Runtime settings for looping layers [start, end) `loops` times."""

    start: int
    end: int
    loops: int = 1
    backprop_loops: int | None = None

    def validate(self, num_layers: int) -> None:
        if not (0 <= self.start < self.end <= num_layers):
            raise ValueError(
                f"Loop range [{self.start}, {self.end}) must satisfy 0 <= start < end <= {num_layers}"
            )
        if not isinstance(self.loops, int) or isinstance(self.loops, bool) or self.loops < 1:
            raise ValueError(f"loops must be an integer >= 1, got {self.loops!r}")

    @property
    def block_len(self) -> int:
        return self.end - self.start

    def effective_layers(self, num_layers: int) -> int:
        return num_layers + (self.loops - 1) * self.block_len


def default_loop_range(num_layers: int) -> tuple[int, int]:
    """Return the middle half [start, end). For 24 layers this is [6, 18) (arXiv:2608.11233)."""
    if num_layers < 2:
        raise ValueError(f"Need at least 2 layers to loop, got {num_layers}")
    if num_layers == 2:
        return 0, 1
    if num_layers == 3:
        return 1, 2
    quarter = num_layers // 4
    return quarter, num_layers - quarter


def curriculum_choices(
    step: int,
    total_steps: int,
    stage_ends: Sequence[float] = (0.20, 0.50),
    stage_choices: Sequence[Sequence[int]] = ((1,), (1, 2), (1, 2, 4)),
) -> tuple[int, ...]:
    """Discrete recurrence curriculum (inspired by arXiv:2511.07384).

    With the defaults:
      - first 20% of steps: k = 1 only
      - next 30% of steps:  k in {1, 2}
      - final 50% of steps: k in {1, 2, 4}
    """
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0, got {total_steps}")
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if len(stage_choices) != len(stage_ends) + 1:
        raise ValueError("stage_choices must have exactly one more entry than stage_ends")
    progress = step / total_steps
    for end_frac, choices in zip(stage_ends, stage_choices):
        if progress < end_frac:
            return tuple(int(c) for c in choices)
    return tuple(int(c) for c in stage_choices[-1])


def sample_loops(
    step: int,
    total_steps: int,
    rng: random.Random,
    stage_ends: Sequence[float] = (0.20, 0.50),
    stage_choices: Sequence[Sequence[int]] = ((1,), (1, 2), (1, 2, 4)),
    *,
    one_loop_override: bool = False,
) -> int:
    """Sample a loop count `k` for one logical step under the curriculum."""
    choices = curriculum_choices(step, total_steps, stage_ends=stage_ends, stage_choices=stage_choices)
    if one_loop_override:
        # Restart at each boundary, including the first step of a partial group of ten.
        start = max((math.ceil(f * total_steps) for f in stage_ends if f <= step / total_steps), default=0)
        if (step - start) % 10 == 0:
            return 1
    if len(choices) == 1:
        return choices[0]
    return rng.choice(choices)


def backprop_mask(loops: int, backprop_loops: int | None) -> tuple[bool, ...]:
    """Mark the final passes that can record gradients. None keeps the full graph."""
    limit = loops if backprop_loops is None else backprop_loops
    if any(type(n) is not int or n < 1 for n in (loops, limit)):
        raise ValueError("Loop counts must be positive integers")
    return tuple(i >= loops - limit for i in range(loops))


def bits_per_char(total_nll_nats: float, total_chars: int) -> float:
    """Corpus-level bits per character from total negative log-likelihood in nats."""
    if total_chars <= 0:
        raise ValueError(f"total_chars must be > 0, got {total_chars}")
    if total_nll_nats < 0:
        raise ValueError(f"total_nll_nats must be >= 0, got {total_nll_nats}")
    return (total_nll_nats / math.log(2.0)) / total_chars


def script_ratios(text: str) -> tuple[int, float, float]:
    """Count Unicode letters and return (total_letters, devanagari_ratio, latin_ratio)."""
    total = 0
    deva = 0
    latin = 0
    for ch in text:
        if unicodedata.category(ch)[0] == "L":
            total += 1
            if "\u0900" <= ch <= "\u097f":
                deva += 1
            elif ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("\u00c0" <= ch <= "\u024f"):
                latin += 1
    if total == 0:
        return 0, 0.0, 0.0
    return total, deva / total, latin / total


def classify_script_group(text: str) -> str:
    """Classify a sentence into 'latin', 'devanagari', or 'other'."""
    total, deva_ratio, latin_ratio = script_ratios(text)
    if total == 0:
        return "other"
    if deva_ratio > 0.50 and deva_ratio > latin_ratio:
        return "devanagari"
    if latin_ratio >= 0.50 and latin_ratio >= deva_ratio:
        return "latin"
    return "other"


def _get_qwen2_backbone(model: Any) -> Any:
    """Find the inner Qwen2Model backbone inside a Qwen2ForCausalLM or PeftModel."""
    current = model
    for _ in range(6):
        if hasattr(current, "layers") and hasattr(current, "embed_tokens") and hasattr(current, "norm"):
            return current
        if hasattr(current, "base_model") and getattr(current, "base_model") is not current:
            current = current.base_model
            continue
        if hasattr(current, "model") and getattr(current, "model") is not current:
            current = current.model
            continue
        break
    raise TypeError(f"Could not find a Qwen2 backbone (with layers/embed_tokens/norm) inside {type(model).__name__}")


def _build_reentry_bridge_cls():
    import torch
    import torch.nn as nn

    class _RMSNorm(nn.Module):
        def __init__(self, hidden_size: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(hidden_size))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            x_f = x.float()
            var = x_f.pow(2).mean(dim=-1, keepdim=True)
            normed = x_f * torch.rsqrt(var + self.eps)
            return (normed * self.weight.float()).to(orig_dtype)

    class ReEntryBridge(nn.Module):
        """Gated re-entry bridge applied between recurrent rounds (arXiv:2608.11233).

        Combines carried hidden state `h` with saved prelude output `p`:
            z = concat(norm_h(h), norm_p(p))
            delta = proj(z)
            out = h + tanh(gate) * delta

        `gate` is initialized to exact 0 so the bridge is a bit-for-bit no-op at init
        for every k, while `proj` uses small normal init (std=0.02) so dL/dgate is
        non-zero on the very first backward step with k >= 2 (no zero-gradient deadlock).
        """

        def __init__(self, hidden_size: int, eps: float = 1e-6, init_std: float = 0.02):
            super().__init__()
            self.hidden_size = hidden_size
            self.norm_h = _RMSNorm(hidden_size, eps=eps)
            self.norm_p = _RMSNorm(hidden_size, eps=eps)
            self.proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
            nn.init.normal_(self.proj.weight, mean=0.0, std=init_std)
            self.gate = nn.Parameter(torch.zeros(hidden_size))

        def forward(self, hidden_states: torch.Tensor, prelude_states: torch.Tensor) -> torch.Tensor:
            work_dtype = self.proj.weight.dtype
            h_n = self.norm_h(hidden_states.to(work_dtype))
            p_n = self.norm_p(prelude_states.to(work_dtype))
            delta = self.proj(torch.cat((h_n, p_n), dim=-1))
            # Multiply in float32 for stability when training with fp16 + GradScaler.
            gated = torch.tanh(self.gate.float()) * delta.float()
            return hidden_states + gated.to(hidden_states.dtype)

    return ReEntryBridge


def build_reentry_bridge(
    hidden_size: int,
    eps: float = 1e-6,
    init_std: float = 0.02,
    dtype: Any = None,
    device: Any = None,
) -> Any:
    """Create a ReEntryBridge module initialized as an exact no-op."""
    import torch

    cls = _build_reentry_bridge_cls()
    bridge = cls(hidden_size=hidden_size, eps=eps, init_std=init_std)
    if dtype is not None or device is not None:
        bridge = bridge.to(device=device, dtype=dtype if dtype is not None else torch.float32)
    return bridge


class _RoundCache:
    """Proxy over a transformers DynamicCache that isolates KV slots per loop round.

    Round 0 writes directly to the model's normal cache slots [start, end).
    Round r >= 1 redirects layer_idx in [start, end) to virtual slots starting at
    num_layers + (r - 1) * block_len. Because the extra DynamicLayer objects live
    inside `cache.layers`, cache.crop(), batch_repeat_interleave(), and
    batch_select_indices() automatically operate on every round.
    """

    def __init__(self, cache: Any, slot_offset: int):
        self._cache = cache
        self._slot_offset = slot_offset

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cache, name)

    def update(self, key_states: Any, value_states: Any, layer_idx: int, *args: Any, **kwargs: Any):
        if getattr(self._cache, "offloading", False):
            raise NotImplementedError("KV offloading is not supported with looped rounds")
        virtual_idx = layer_idx + self._slot_offset
        layers = self._cache.layers
        if virtual_idx >= len(layers):
            if layer_idx < len(layers):
                layer_cls = type(layers[layer_idx])
                while len(layers) <= virtual_idx:
                    layers.append(layer_cls())
            else:
                from transformers.cache_utils import DynamicLayer

                while len(layers) <= virtual_idx:
                    layers.append(DynamicLayer())
        return layers[virtual_idx].update(key_states, value_states, *args, **kwargs)


def _make_looped_forward():
    import torch
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.modeling_outputs import BaseModelOutputWithPast

    import inspect

    def looped_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        # transformers 5.25+ passes the KV cache as `cache=` (older versions as `past_key_values=`). Take it from either, and hand
        # each layer only one of them: if both reach a layer, `cache` wins and the per-round slots below are silently ignored.
        given_cache = kwargs.pop("cache", None)
        if past_key_values is None:
            past_key_values = given_cache
        layer_params = inspect.signature(type(self.layers[0]).forward).parameters
        cache_arg = "cache" if "cache" in layer_params else "past_key_values"

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache is None:
            use_cache = getattr(self.config, "use_cache", True)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                ("cache" if "cache" in inspect.signature(create_causal_mask).parameters else "past_key_values"): past_key_values,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            if getattr(self, "has_sliding_layers", False):
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        cfg: LoopConfig = self.loop_config
        start, end, loops = cfg.start, cfg.end, cfg.loops
        num_layers = self.config.num_hidden_layers
        block_len = end - start

        # Prelude: layers [0, start)
        for i in range(start):
            hidden_states = self.layers[i](
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                **{cache_arg: past_key_values},
                use_cache=use_cache,
                **kwargs,
            )

        # Saved once for re-entry on rounds 2..k; never touched when k == 1.
        prelude_states = hidden_states if loops > 1 else None

        # Recurrent block: layers [start, end) run `loops` times with shared weights.
        for r, track in enumerate(backprop_mask(loops, cfg.backprop_loops)):
            # Preserve outer no_grad for evaluation and the teacher. Avoid caching
            # detached casts of shared weights for the later trainable passes.
            with (nullcontext() if track else torch.no_grad()), (
                nullcontext() if track else torch.autocast(
                    hidden_states.device.type, enabled=torch.is_autocast_enabled(hidden_states.device.type),
                    cache_enabled=False,
                )
            ):
                if r > 0:
                    hidden_states = self.loop_bridge(hidden_states, prelude_states)
                    round_cache = (
                        _RoundCache(past_key_values, num_layers + (r - 1) * block_len - start)
                        if past_key_values is not None
                        else None
                    )
                else:
                    round_cache = past_key_values

                for i in range(start, end):
                    hidden_states = self.layers[i](
                        hidden_states,
                        attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                        **{cache_arg: round_cache},
                        use_cache=use_cache,
                        **kwargs,
                    )

        # Coda: layers [end, num_layers)
        for i in range(end, num_layers):
            hidden_states = self.layers[i](
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                **{cache_arg: past_key_values},
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        out_field = "cache" if "cache" in BaseModelOutputWithPast.__dataclass_fields__ else "past_key_values"
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, **{out_field: past_key_values if use_cache else None})

    return looped_forward


def wrap_qwen2_loops(
    model: Any,
    start: int | None = None,
    end: int | None = None,
    loops: int = 1,
    bridge_dtype: Any = None,
    init_std: float = 0.02,
    backprop_loops: int | None = None,
) -> Any:
    """Wrap a Hugging Face Qwen2 causal LM in-place so layers [start, end) loop `loops` times.

    Keeps the original class, attribute paths, and base state_dict keys intact so
    `peft.get_peft_model` and `model.generate` both work directly.
    `bridge_dtype` defaults to float32 so GradScaler works safely during fp16 training.
    """
    import torch

    backbone = _get_qwen2_backbone(model)
    if getattr(backbone, "_loop_original_forward", None) is not None:
        raise ValueError("Model is already wrapped with loops; call unwrap_qwen2_loops first")

    num_layers = backbone.config.num_hidden_layers
    if start is None or end is None:
        d_start, d_end = default_loop_range(num_layers)
        start = d_start if start is None else start
        end = d_end if end is None else end

    cfg = LoopConfig(start=start, end=end, loops=loops, backprop_loops=backprop_loops)
    cfg.validate(num_layers)

    device = backbone.norm.weight.device
    if bridge_dtype is None:
        bridge_dtype = torch.float32
    eps = getattr(backbone.config, "rms_norm_eps", 1e-6)
    bridge = build_reentry_bridge(
        hidden_size=backbone.config.hidden_size,
        eps=eps,
        init_std=init_std,
        dtype=bridge_dtype,
        device=device,
    )

    backbone._loop_original_forward = backbone.forward
    backbone.loop_config = cfg
    backbone.loop_bridge = bridge
    backbone.forward = types.MethodType(_make_looped_forward(), backbone)
    return model


def unwrap_qwen2_loops(model: Any) -> Any:
    """Remove the loop wrapper and restore the original Qwen2Model.forward."""
    backbone = _get_qwen2_backbone(model)
    orig = getattr(backbone, "_loop_original_forward", None)
    if orig is None:
        return model
    backbone.forward = orig
    delattr(backbone, "_loop_original_forward")
    if hasattr(backbone, "loop_bridge"):
        delattr(backbone, "loop_bridge")
    if hasattr(backbone, "loop_config"):
        delattr(backbone, "loop_config")
    return model


def is_loop_wrapped(model: Any) -> bool:
    backbone = _get_qwen2_backbone(model)
    return getattr(backbone, "_loop_original_forward", None) is not None


def get_loop_config(model: Any) -> LoopConfig:
    backbone = _get_qwen2_backbone(model)
    cfg = getattr(backbone, "loop_config", None)
    if cfg is None:
        raise ValueError("Model is not wrapped with loops")
    return cfg


def set_loops(model: Any, loops: int) -> int:
    """Set the runtime loop count `k` on a wrapped model."""
    backbone = _get_qwen2_backbone(model)
    cfg = get_loop_config(model)
    candidate = LoopConfig(start=cfg.start, end=cfg.end, loops=loops)
    candidate.validate(backbone.config.num_hidden_layers)
    cfg.loops = loops
    return loops


def get_loops(model: Any) -> int:
    return get_loop_config(model).loops


def bridge_parameters(model: Any) -> list[Any]:
    backbone = _get_qwen2_backbone(model)
    bridge = getattr(backbone, "loop_bridge", None)
    if bridge is None:
        return []
    return list(bridge.parameters())


def enable_bridge_training(model: Any) -> int:
    """Mark all re-entry bridge parameters trainable (e.g. after peft.get_peft_model)."""
    params = bridge_parameters(model)
    for p in params:
        p.requires_grad_(True)
    return sum(p.numel() for p in params)


def bridge_state_dict(model: Any) -> dict[str, Any]:
    backbone = _get_qwen2_backbone(model)
    bridge = getattr(backbone, "loop_bridge", None)
    if bridge is None:
        raise ValueError("Model is not wrapped with loops")
    return {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()}


def load_bridge_state_dict(model: Any, state_dict: dict[str, Any]) -> None:
    backbone = _get_qwen2_backbone(model)
    bridge = getattr(backbone, "loop_bridge", None)
    if bridge is None:
        raise ValueError("Model is not wrapped with loops")
    bridge.load_state_dict(state_dict, strict=True)


def trainable_summary(model: Any) -> dict[str, Any]:
    """Summarize exact trainable and frozen parameter counts, split by role."""
    total = 0
    trainable = 0
    groups = {"bridge": 0, "lora": 0, "other": 0}
    trainable_names: list[str] = []
    bridge_names: list[str] = []
    lora_names: list[str] = []
    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        if param.requires_grad:
            trainable += n
            trainable_names.append(name)
            if "loop_bridge" in name:
                groups["bridge"] += n
                bridge_names.append(name)
            elif "lora_" in name:
                groups["lora"] += n
                lora_names.append(name)
            else:
                groups["other"] += n
    return {
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": (100.0 * trainable / total) if total else 0.0,
        "by_group": groups,
        "bridge_param_tensors": len(bridge_names),
        "lora_param_tensors": len(lora_names),
        "bridge_names": bridge_names,
        "trainable_names_sample": trainable_names[:20],
        "trainable_tensor_count": len(trainable_names),
    }
