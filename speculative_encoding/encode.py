"""The encode stage: a document's source states -> the translator -> a target KV cache, plus
per-question compressed caches.

Sections: KVzip selection scores; the translator direction and cache writers; the encode
stage itself; the stored encoder output (encode once, decode for any target)."""

from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
import ctypes
import threading

import torch
from speculative_encoding.translator.hf import ModelInterface, _base_attention, copy_cache
import copy
import inspect
import sys
import time
from types import SimpleNamespace
from speculative_encoding import settings as D
import hashlib
import json
from pathlib import Path
from speculative_encoding import prompts as se_prompts


# ---- KVzip selection ---------------------------------------------------------------------------
# KVzip-style cache selection through each model's own Hugging Face attention.
#
# KVzip (Kim et al., 2025) keeps a cache entry when the model attends to it while
# it reads the context back from its own cache. ``score`` feeds probe tokens
# after a native prefix cache and records, for every compressible cache layer and
# KV head, the largest attention probability any probe query gives each document
# entry:
#
#     s_l,g(t) = max over probe queries q and query heads h in KV group g of
#                softmax(q K_l,g^T)_t
#
# A question as the probe gives a question-aware score. ``select`` keeps the top
# ``budget`` entries per KV head. Only full-attention K/V layers are scored:
# sliding-window and recurrent layers are already bounded and stay native.

_SCORE = "unified_translator_kvzip_score"
_SCORE_REGISTERED = False
_SCORE_STATE: contextvars.ContextVar["_ScoreState | None"] = (
    contextvars.ContextVar("unified_kvzip_score", default=None))


@dataclass
class _ScoreState:
    base: str
    start: int
    stop: int
    skip: int
    owners: dict
    query_block: int = 256
    scores: dict = field(default_factory=dict)


def _score_attention(module, query, key, value, attention_mask, **kwargs):
    """The model's own attention, plus the largest attention probability each
    document key gets from the scored queries, per KV head."""

    state = _SCORE_STATE.get()
    base = _base_attention(state.base, module)
    output = base(module, query, key, value, attention_mask, **kwargs)
    layer = state.owners.get(id(module))
    if layer is None:
        return output
    assert key.shape[0] == 1, "KVzip scoring runs one sequence at a time"
    heads, queries, dim = query.shape[1:]
    kv_heads, keys = key.shape[1], key.shape[2]
    assert heads % kv_heads == 0
    scaling = kwargs.get("scaling", getattr(module, "scaling", None))
    softcap = kwargs.get("softcap")
    start, stop, block = state.start, state.stop, state.query_block
    with torch.no_grad():
        grouped = query[0].float().reshape(kv_heads, heads // kv_heads,
            queries, dim)
        cached = key[0].float()
        scale = dim**-0.5 if scaling is None else float(scaling)
        offset = keys - queries
        best = cached.new_zeros(kv_heads, stop - start)
        columns = torch.arange(keys, device=key.device)
        for first in range(state.skip, queries, block):
            last = min(queries, first + block)
            logits = torch.einsum("gnqd,gsd->gnqs",
                grouped[:, :, first:last], cached) * scale
            if softcap:
                logits = softcap * torch.tanh(logits / softcap)
            rows = offset + torch.arange(first, last, device=key.device)
            future = columns[None, :] > rows[:, None]
            logits = logits.masked_fill(future, float("-inf"))
            probs = torch.softmax(logits, dim=-1)[..., start:stop]
            best = torch.maximum(best, probs.amax(dim=(1, 2)))
    previous = state.scores.get(layer)
    state.scores[layer] = (best if previous is None
        else torch.maximum(previous, best))
    return output


def _score_mask(*args, **kwargs):
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

    return ALL_MASK_ATTENTION_FUNCTIONS[_SCORE_STATE.get().base](*args, **kwargs)


@torch.no_grad()
def score(interface: ModelInterface, cache, start, stop, probe_ids, position,
        *, skip=0, query_block=256, scores=None):
    """Per compressible layer, ``[kv_heads, stop - start]`` max attention from
    the probe to the document.

    ``cache`` holds the native prefix (``stop`` entries per full layer,
    document at ``[start, stop)``) and is not modified. ``probe_ids`` are read
    from ``position`` on; the first ``skip`` of them (an instruction) are not
    scored. Pass ``scores`` to take the running maximum with an earlier probe.
    """

    from transformers.cache_utils import DynamicLayer

    global _SCORE_REGISTERED
    if not interface.continues_cache:
        raise ValueError(f"{interface.name}: KVzip scoring needs a cache that "
            "continues over several tokens")
    # Full-attention K/V cache layers that hold every document entry.
    layers = tuple(index for index in interface.kv_layers
        if index < len(cache.layers)
        and type(cache.layers[index]) is DynamicLayer
        and not interface.is_sliding_kv(index))
    if not layers:
        raise ValueError(
            f"{interface.name}: no full-attention K/V layer to compress")
    probe_ids = torch.as_tensor(probe_ids, device=interface.device).reshape(-1)
    assert probe_ids.numel() > skip, "the probe has no scored tokens"
    # Attention module -> the cache layer it reads. A shared-K/V layer
    # (Gemma-style) reads the last earlier writer of its layer type.
    owners = {}
    for index, decoder_layer in enumerate(interface.layers):
        attention = getattr(decoder_layer, "self_attn", None)
        if attention is None:
            continue
        owner = index
        if getattr(attention, "is_kv_shared_layer", False):
            kind = getattr(attention, "layer_type", None)
            owner = next((candidate
                for candidate in reversed(interface.kv_layers)
                if candidate < index and getattr(getattr(
                    interface.layers[candidate], "self_attn", None),
                    "layer_type", None) == kind), None)
        if owner in layers:
            owners[id(attention)] = owner
    base = getattr(interface.config, "_attn_implementation", None) or "sdpa"
    state = _ScoreState(base=base, start=int(start), stop=int(stop),
        skip=int(skip), owners=owners, query_block=int(query_block))
    positions = torch.arange(int(position), int(position) + probe_ids.numel(),
        device=interface.device)
    if not _SCORE_REGISTERED:
        from transformers import AttentionInterface
        from transformers.masking_utils import AttentionMaskInterface

        AttentionInterface.register(_SCORE, _score_attention)
        AttentionMaskInterface.register(_SCORE, _score_mask)
        _SCORE_REGISTERED = True
    previous = getattr(interface.config, "_attn_implementation_internal", None)
    interface.config._attn_implementation_internal = _SCORE
    token = _SCORE_STATE.set(state)
    try:
        interface.forward(probe_ids, positions, copy_cache(cache))
    finally:
        _SCORE_STATE.reset(token)
        interface.config._attn_implementation_internal = previous
    assert set(state.scores) == set(layers), (
        f"{interface.name}: no attention read compressible layers "
        f"{sorted(set(layers) - set(state.scores))}")
    if scores is not None:
        return {layer: torch.maximum(scores[layer], value)
            for layer, value in state.scores.items()}
    return state.scores


# ---- Translator direction and cache writes -----------------------------------------------------
# Writing a target's KV cache from the translator, and the translator's direction.
#
# * ``KVWriter`` (full-attention targets): the translator's per-layer target hidden states
#   -> every layer's frozen input norm + K/V projection (+ K norm) in batched matmuls, then
#   RoPE; the served prefix the paper's timings measure.
# * ``HybridWriter`` (sliding-window / gated-delta targets): the translator's per-layer
#   target hidden states -> the target's own input norm + K/V projection (+ K norm) + RoPE;
#   ``prefix_from_cache`` / ``cache_from_prefix`` convert between served prefixes and HF
#   caches.
# * ``Direction``: one source -> target direction of a translator checkpoint, read in
#   chunks with their halo (``shard_source_range``); fast-inference levels
#   (``set_executor``).
# * ``engine_options``: the vLLM engine arguments per target.

class HybridWriter:
    """Translated prefix for a target whose layers are not all plain full attention
    (Gemma 3 / 4: sliding-window and full-attention layers with their own RoPE, K/V heads
    and head size; Qwen 3.5: gated-delta layers with a recurrent state). The served prefix
    is a dict (``vllm_translated_kv`` injects it into vLLM's hybrid cache):

    * ``tokens``: prefix length P (header + document);
    * ``kv`` {layer: [2, n, kv_heads, head_dim]} post-RoPE K/V of the last n prefix tokens
      (``kv_first`` = P - n): every token for full attention, the last ``window`` tokens
      for sliding-window layers (no later token reads further back);
    * ``conv`` / ``ssm`` {layer: tensor}: a gated-delta layer's state after the prefix, as
      HF keeps it (conv: the last ``kernel`` raw inputs [conv_dim, kernel]; ssm:
      [v_heads, k_dim, v_dim], float32).

    K/V use each layer's own frozen input norm, K/V projections, K (and V) norms and its
    layer type's RoPE (HF's own ``apply_rotary_pos_emb``); ``encode.hybrid_cartridge``
    writes a cartridge with them."""

    hybrid = True

    def __init__(self, interface, device):
        self.interface, self.device = interface, device
        self.window = int(getattr(interface.config, "sliding_window", 0) or 0)
        on_device = interface.device == device
        self.kinds, self.norms, self.modules = {}, {}, {}
        for index, layer in enumerate(interface.layers):
            kind = interface.layer_types[index]
            attention = getattr(layer, "self_attn", None)
            if kind == "linear_attention":
                module, kind = layer.linear_attn, "linear"
            elif attention is not None and not getattr(attention, "is_kv_shared_layer", False):
                module, kind = attention, ("sliding" if kind == "sliding_attention" else "full")
            else:
                continue  # K/V shared with an earlier layer: vLLM keeps no cache for it
            norm = layer.input_layernorm
            if not on_device:
                # A target kept on the CPU: device copies of what the writer reads.
                module = copy.copy(module)
                module._modules = {name: child for name, child in module._modules.items()
                                   if name not in ("q_proj", "o_proj", "q_norm")}
                module = copy.deepcopy(module).to(device)
                norm = copy.deepcopy(norm).to(device)
            self.kinds[index], self.modules[index], self.norms[index] = kind, module, norm
        rotary = interface.decoder.rotary_emb
        self.rotary = rotary if on_device else copy.deepcopy(rotary).to(device)
        self._rotary_typed = "layer_type" in inspect.signature(self.rotary.forward).parameters
        attention = next(self.modules[index] for index, kind in self.kinds.items()
                         if kind != "linear")
        self._apply = sys.modules[type(attention).__module__].apply_rotary_pos_emb
        self._apply_pair = "k" in inspect.signature(self._apply).parameters

    def _layer_kv(self, index, x, positions):
        """Post-RoPE K and V ``[tokens, kv_heads, head_dim]`` of one attention layer from
        its normed inputs ``x`` [1, T, width]."""

        attention, kind = self.modules[index], self.kinds[index]
        dim = attention.head_dim
        keys = attention.k_proj(x).view(1, x.shape[1], -1, dim)
        values = keys  # Gemma 4 layers without v_proj: K = V
        if getattr(attention, "v_proj", None) is not None:
            values = attention.v_proj(x).view(1, x.shape[1], -1, dim)
        keys = attention.k_norm(keys) if hasattr(attention, "k_norm") else keys
        values = attention.v_norm(values) if hasattr(attention, "v_norm") else values
        if self._rotary_typed:
            layer_type = "sliding_attention" if kind == "sliding" else "full_attention"
            cos, sin = self.rotary(x, positions.view(1, -1), layer_type)
        else:
            cos, sin = self.rotary(x, positions.view(1, -1))
        if self._apply_pair:  # [B, heads, T, D] layout (Gemma 3, Qwen 3.5)
            keys = keys.transpose(1, 2)
            _, keys = self._apply(keys, keys, cos, sin)
            keys = keys.transpose(1, 2)
        else:  # Gemma 4: one tensor, [B, T, heads, D]
            keys = self._apply(keys, cos, sin, unsqueeze_dim=2)
        return keys[0], values[0]

    # Streaming a whole translated prefix, chunk by chunk (the paper's timed hybrid writer):
    # ``start`` (the header's native layer inputs, the prefix length), ``add`` per chunk of
    # layer inputs, ``finish`` -> the served dict. Attention layers write only K/V (sliding
    # layers only their last window); a gated-delta layer runs its own projections, conv and
    # delta rule up to its state, carried across chunks. ``ModelInterface.write_prefix`` gives
    # the same prefix by running the target's whole decoder (a native prefill).

    def start(self, header_hidden, header_positions, total):
        """A new prefix of ``total`` tokens; ``header_hidden`` ``[h, layers, width]`` the
        header's native layer inputs (``ModelInterface.layer_inputs``) at ``header_positions``."""

        self.total, self.seen = int(total), 0
        self.parts = {index: [] for index, kind in self.kinds.items() if kind != "linear"}
        self.cache = self.interface.new_cache()  # gated-delta states only
        if header_hidden is not None and header_hidden.shape[0]:
            self.add(header_hidden.to(self.device), header_positions.to(self.device))

    def add(self, hidden, positions):
        """The next ``hidden`` ``[tokens, layers, width]`` (layer inputs) at ``positions``."""

        tokens = hidden.shape[0]
        keep = max(0, self.total - self.window - self.seen)  # sliding: rows inside the last window
        dtype = self.interface.dtype
        for index, kind in self.kinds.items():
            if kind == "sliding" and keep >= tokens:
                continue
            rows = slice(keep, None) if kind == "sliding" else slice(None)
            x = self.norms[index](hidden[rows, index].to(dtype).unsqueeze(0))
            if kind == "linear" and D.current().gdn_full_module:
                self.modules[index](hidden_states=x, cache_params=self.cache)  # the reference
            elif kind == "linear":
                self._linear_state(index, x)
            else:
                keys, values = self._layer_kv(index, x, positions[rows])
                self.parts[index].append(torch.stack((keys, values)))
        self.seen += tokens

    def _linear_state(self, index, x):
        """A gated-delta layer's conv and recurrent states after ``x`` (normed inputs
        [1, T, width]), carried in ``self.cache``: HF's ``forward`` up to the state update with
        the same kernels, without what only feeds the layer's output (z projection, gated norm,
        out_proj), which the prefix never reads."""

        import torch.nn.functional as F
        from speculative_encoding.translator.hf import _state_tensors

        module = self.modules[index]
        hf = sys.modules[type(module).__module__]
        tokens, layer = x.shape[1], module.layer_idx
        mixed = module.in_proj_qkv(x).transpose(1, 2)
        mixed = self.cache.update_conv_state(
            mixed, layer, conv_kernel_size=module.conv_kernel_size)
        mixed = hf.causal_conv1d_fn(
            mixed, module.conv1d.weight.squeeze(1), module.conv1d.bias,
            activation=module.activation)
        mixed = mixed[:, :, -tokens:].transpose(1, 2)
        query, key, value = torch.split(
            mixed, [module.key_dim, module.key_dim, module.value_dim], dim=-1)
        query = query.reshape(1, tokens, -1, module.head_k_dim)
        key = key.reshape(1, tokens, -1, module.head_k_dim)
        value = value.reshape(1, tokens, -1, module.head_v_dim)
        if getattr(module, "num_v_heads", 1) // getattr(module, "num_k_heads", 1) > 1:
            rep = module.num_v_heads // module.num_k_heads
            query = query.repeat_interleave(rep, dim=2)
            key = key.repeat_interleave(rep, dim=2)
        beta = module.in_proj_b(x).sigmoid()
        g = -module.A_log.float().exp() * F.softplus(module.in_proj_a(x).float() + module.dt_bias)
        initial = (
            self.cache.get_recurrent_state(layer, state_idx=0)
            if hasattr(self.cache, "get_recurrent_state")
            else _state_tensors(self.cache.layers[layer], "recurrent_states").get(0)
        )
        _, state = hf.torch_chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=initial,
            output_final_state=True, use_qk_l2norm_in_kernel=True)
        self.cache.update_recurrent_state(state, layer)

    def from_states(self, head, states, positions, header_hidden, header_positions, chunk=16384):
        """Fused UnifiedHead + HybridWriter directly from decoder states ``[T, S, d]`` into a
        served hybrid prefix dict without materializing ``[T, L, D]`` for attention layers
        (exact QR-folding for full & sliding attention, skipping sliding rows outside the last
        ``window`` tokens, and exact per-layer fallback for gated-delta / non-standard layers)."""

        total = int(header_positions.numel() if header_hidden is not None else 0) + int(states.shape[0])
        if (
            not states.is_cuda
            or states.requires_grad
            or self.interface.dtype != torch.bfloat16
        ):
            self.start(header_hidden, header_positions, total)
            for first in range(0, states.shape[0], chunk):
                last = min(states.shape[0], first + chunk)
                with D.autocast(states.device):
                    hidden = head(states[first:last])
                self.add(hidden, positions[first:last].to(self.device))
                del hidden
            return self.finish()

        with torch.no_grad():
            return self._from_states_fast(head, states, positions, header_hidden, header_positions, chunk)

    def _hybrid_folded_cache(self, head, dtype):
        ro_ver = None if head.depth_readout is None else (id(head.depth_readout), head.depth_readout._version)
        key = (
            id(self), dtype, ro_ver,
            tuple((m.weight._version, None if m.bias is None else m.bias._version) for m in head.maps),
            tuple(n.weight._version for n in head.norms),
        )
        cached = head.__dict__.get("_folded_hybrid_cache")
        if cached is not None and head.__dict__.get("_folded_hybrid_key") == key:
            return cached

        device = self.device
        ro = None if head.depth_readout is None else head.depth_readout.detach().to(device=device, dtype=torch.float32).contiguous()
        attn_folded = {}
        linear_folded = {}
        probe_cache = {}
        for index, kind in self.kinds.items():
            norm = self.norms[index]
            eps_h = getattr(norm, "eps", getattr(norm, "variance_epsilon", None))
            if eps_h is None:
                continue
            eps_h = float(eps_h)
            m_layer = head.maps[index]
            h_norm = head.norms[index]
            target_width = int(m_layer.out_features)
            if target_width not in probe_cache:
                gen = torch.Generator(device=device).manual_seed(0)
                probe_cache[target_width] = (
                    torch.ones(1, 1, target_width, device=device, dtype=dtype),
                    torch.randn(1, 2, target_width, device=device, dtype=dtype, generator=gen),
                )
            ones_x, test_x = probe_cache[target_width]
            # Extract exact effective scale gamma of norm (handles weight, 1+weight for Gemma/Qwen3.5, or unscaled)
            # and verify norm(test_x) matches standard RMSNorm(test_x, eps_h) * gamma.
            try:
                norm_w = (norm(ones_x).float().view(target_width) * (1.0 + eps_h) ** 0.5).contiguous()
                ref_y = norm(test_x).float()
                chk_y = (test_x.float() * torch.rsqrt(test_x.float().square().mean(-1, keepdim=True) + eps_h)) * norm_w
                rel = float((ref_y - chk_y).square().sum() / ref_y.square().sum().clamp_min(1e-24)) ** 0.5
                if not (rel < 2e-2):
                    continue
            except Exception:
                continue

            gains = h_norm.weight.detach().to(device=device, dtype=torch.float32)
            w_out = m_layer.weight.detach().to(device=device, dtype=torch.float32)  # [D, d]
            w_tilde_t = w_out * gains[None, :]  # [D, d]
            w_tilde = w_tilde_t.transpose(0, 1)  # [d, D]
            w_scaled = w_tilde * norm_w[None, :]  # [d, D]
            q_mat, r_mat = torch.linalg.qr(w_tilde_t, mode="reduced")  # Q: [D, r], R: [r, d]
            r_t = r_mat.transpose(0, 1)  # [d, r]
            has_bias = m_layer.bias is not None
            b = m_layer.bias.detach().to(device=device, dtype=torch.float32) if has_bias else None
            bias_r = perp_sq = b_scaled = None
            if has_bias:
                bias_r = (b @ q_mat).contiguous()
                b_par = bias_r @ q_mat.transpose(0, 1)
                perp_sq = (b - b_par).square().sum()
                b_scaled = b * norm_w

            if kind in ("full", "sliding"):
                attn = self.modules[index]
                k_proj = attn.k_proj
                v_proj = getattr(attn, "v_proj", None)
                if k_proj.bias is not None or (v_proj is not None and v_proj.bias is not None):
                    continue
                w_k = k_proj.weight.detach().to(device=device, dtype=torch.float32).transpose(0, 1)  # [D, kv_dim]
                m_k = w_scaled @ w_k  # [d, kv_dim]
                bias_k = (b_scaled @ w_k).contiguous() if has_bias else None
                if v_proj is not None:
                    w_v = v_proj.weight.detach().to(device=device, dtype=torch.float32).transpose(0, 1)
                    m_v = w_scaled @ w_v
                    bias_v = (b_scaled @ w_v).contiguous() if has_bias else None
                    w_fused = torch.cat((m_k, m_v, r_t), dim=-1).to(dtype).contiguous()
                else:
                    bias_v = None
                    w_fused = torch.cat((m_k, r_t), dim=-1).to(dtype).contiguous()
                attn_folded[index] = {
                    "w_fused": w_fused,
                    "has_v": v_proj is not None,
                    "kv_dim": int(w_k.shape[-1]),
                    "head_dim": int(attn.head_dim),
                    "r_dim": int(r_t.shape[-1]),
                    "target_width": target_width,
                    "eps_h": eps_h,
                    "head_eps": float(h_norm.eps),
                    "bias_r": bias_r,
                    "bias_k": bias_k,
                    "bias_v": bias_v,
                    "perp_sq": perp_sq,
                }
            elif kind == "linear" and not D.current().gdn_full_module:
                mod = self.modules[index]
                if (
                    hasattr(mod, "in_proj_qkv")
                    and hasattr(mod, "in_proj_a")
                    and hasattr(mod, "in_proj_b")
                    and mod.in_proj_qkv.bias is None
                    and mod.in_proj_a.bias is None
                    and mod.in_proj_b.bias is None
                ):
                    w_qkv = mod.in_proj_qkv.weight.detach().to(device=device, dtype=torch.float32).transpose(0, 1)
                    w_a = mod.in_proj_a.weight.detach().to(device=device, dtype=torch.float32).transpose(0, 1)
                    w_b = mod.in_proj_b.weight.detach().to(device=device, dtype=torch.float32).transpose(0, 1)
                    m_qkv = w_scaled @ w_qkv
                    m_a = w_scaled @ w_a
                    m_b = w_scaled @ w_b
                    w_fused = torch.cat((m_qkv, m_a, m_b, r_t), dim=-1).to(dtype).contiguous()
                    linear_folded[index] = {
                        "w_fused": w_fused,
                        "qkv_dim": int(w_qkv.shape[-1]),
                        "a_dim": int(w_a.shape[-1]),
                        "b_dim": int(w_b.shape[-1]),
                        "r_dim": int(r_t.shape[-1]),
                        "target_width": target_width,
                        "eps_h": eps_h,
                        "head_eps": float(h_norm.eps),
                        "bias_r": bias_r,
                        "bias_qkv": (b_scaled @ w_qkv).contiguous() if has_bias else None,
                        "bias_a": (b_scaled @ w_a).contiguous() if has_bias else None,
                        "bias_b": (b_scaled @ w_b).contiguous() if has_bias else None,
                        "perp_sq": perp_sq,
                    }

        # Group folded layers by (kind, proj_width) for batched torch.bmm
        bmm_groups = {}
        for index, info in attn_folded.items():
            gkey = (self.kinds[index], int(info["w_fused"].shape[-1]))
            bmm_groups.setdefault(gkey, []).append(index)
        for index, info in linear_folded.items():
            gkey = ("linear", int(info["w_fused"].shape[-1]))
            bmm_groups.setdefault(gkey, []).append(index)
        stacked_groups = []
        for (gkind, _), indices in bmm_groups.items():
            src_map = linear_folded if gkind == "linear" else attn_folded
            w_stack = torch.stack([src_map[i]["w_fused"] for i in indices]).contiguous()
            idx_t = torch.tensor(indices, device=device, dtype=torch.long)
            stacked_groups.append((gkind, indices, idx_t, w_stack))

        result = {
            "readout": ro,
            "layers": len(head.maps),
            "head_eps": float(head.norms[0].eps),
            "attn_folded": attn_folded,
            "linear_folded": linear_folded,
            "stacked_groups": stacked_groups,
        }
        head.__dict__["_folded_hybrid_cache"] = result
        head.__dict__["_folded_hybrid_key"] = key
        return result

    def _from_states_fast(self, head, states, positions, header_hidden, header_positions, chunk=16384):
        import torch.nn.functional as F
        from speculative_encoding.translator.hf import _state_tensors
        from speculative_encoding.translator.kernels import depth_readout_unit_rms

        dtype = self.interface.dtype
        device = self.device
        T = int(states.shape[0])
        h_len = int(header_hidden.shape[0]) if (header_hidden is not None and header_hidden.shape[0]) else 0
        total = h_len + T
        positions = positions.to(device)
        folded = self._hybrid_folded_cache(head, dtype)
        attn_folded = folded["attn_folded"]
        linear_folded = folded["linear_folded"]

        out = {"tokens": total, "kv": {}, "kv_first": {}, "conv": {}, "ssm": {}}
        parts = {index: [] for index, kind in self.kinds.items() if kind != "linear"}
        cache = self.interface.new_cache()

        # 1. Process header through standard norms/modules (tiny: typically 3..32 tokens)
        if h_len > 0:
            self.total, self.seen, self.parts, self.cache = total, 0, parts, cache
            self.add(header_hidden.to(device), header_positions.to(device))

        # 2. Process document states in chunks without materializing [T, L, D] for folded layers
        seen = h_len
        unfolded_layers = [
            idx for idx, kind in self.kinds.items()
            if idx not in attn_folded and idx not in linear_folded
        ]
        for first in range(0, T, chunk):
            last = min(T, first + chunk)
            n = last - first
            keep = max(0, total - self.window - seen) if self.window else 0
            pos_chunk = positions[first:last]
            u_all = depth_readout_unit_rms(
                states[first:last].to(dtype), folded["readout"], folded["layers"], folded["head_eps"]
            )  # [L, n, d]

            # Precompute RoPE tables once per layer type for this chunk
            rope_cache = {}
            def get_rope(layer_type, pos_slice):
                rkey = (layer_type, int(pos_slice.data_ptr()), int(pos_slice.numel()))
                if rkey not in rope_cache:
                    if self._rotary_typed:
                        rope_cache[rkey] = self.rotary(u_all[:1], pos_slice.view(1, -1), layer_type)
                    else:
                        rope_cache[rkey] = self.rotary(u_all[:1], pos_slice.view(1, -1))
                return rope_cache[rkey]

            # Batched torch.bmm per (kind, proj_width) group — skips sliding groups entirely outside the window!
            proj_by_layer = {}
            for gkind, indices, idx_t, w_stack in folded["stacked_groups"]:
                if gkind == "sliding":
                    if keep >= n:
                        continue
                    u_grp = u_all.index_select(0, idx_t)[:, keep:, :]
                else:
                    u_grp = u_all.index_select(0, idx_t)
                if u_grp.shape[1] == 0:
                    continue
                proj_grp = torch.bmm(u_grp, w_stack)
                for pos_i, layer_idx in enumerate(indices):
                    proj_by_layer[layer_idx] = proj_grp[pos_i]

            for index, kind in self.kinds.items():
                if kind == "sliding" and keep >= n:
                    continue
                if index in attn_folded:
                    info = attn_folded[index]
                    rows = slice(keep, None) if kind == "sliding" else slice(None)
                    pos_l = pos_chunk[rows]
                    proj = proj_by_layer.get(index)
                    if proj is None or proj.shape[0] == 0:
                        continue
                    m = int(proj.shape[0])
                    kv_dim = info["kv_dim"]
                    r_dim = info["r_dim"]
                    if info["has_v"]:
                        k_raw = proj[:, :kv_dim]
                        v_raw = proj[:, kv_dim:2 * kv_dim]
                        r_val = proj[:, 2 * kv_dim:2 * kv_dim + r_dim].float()
                    else:
                        k_raw = proj[:, :kv_dim]
                        v_raw = k_raw
                        r_val = proj[:, kv_dim:kv_dim + r_dim].float()
                    if info["bias_r"] is not None:
                        r_val = r_val + info["bias_r"]
                        sq = r_val.square().sum(dim=-1, keepdim=True) + info["perp_sq"]
                    else:
                        sq = r_val.square().sum(dim=-1, keepdim=True)
                    inv_rms = torch.rsqrt(sq / float(info["target_width"]) + info["eps_h"])
                    if info["bias_k"] is not None:
                        k_raw = k_raw.float() + info["bias_k"]
                    else:
                        k_raw = k_raw.float()
                    keys = (k_raw * inv_rms).to(dtype).view(1, m, -1, info["head_dim"])
                    if info["has_v"]:
                        v_f = v_raw.float() + info["bias_v"] if info["bias_v"] is not None else v_raw.float()
                        values = (v_f * inv_rms).to(dtype).view(1, m, -1, info["head_dim"])
                    else:
                        values = keys
                    attn = self.modules[index]
                    keys = attn.k_norm(keys) if hasattr(attn, "k_norm") else keys
                    values = attn.v_norm(values) if hasattr(attn, "v_norm") else values
                    ltype = "sliding_attention" if kind == "sliding" else "full_attention"
                    cos, sin = get_rope(ltype, pos_l)
                    if self._apply_pair:
                        keys = keys.transpose(1, 2)
                        _, keys = self._apply(keys, keys, cos, sin)
                        keys = keys.transpose(1, 2)
                    else:
                        keys = self._apply(keys, cos, sin, unsqueeze_dim=2)
                    parts[index].append(torch.stack((keys[0], values[0])))
                elif index in linear_folded:
                    info = linear_folded[index]
                    proj = proj_by_layer[index]
                    qd, ad, bd, rd = info["qkv_dim"], info["a_dim"], info["b_dim"], info["r_dim"]
                    qkv_raw = proj[:, :qd]
                    a_raw = proj[:, qd:qd + ad]
                    b_raw = proj[:, qd + ad:qd + ad + bd]
                    r_val = proj[:, qd + ad + bd:qd + ad + bd + rd].float()
                    if info["bias_r"] is not None:
                        r_val = r_val + info["bias_r"]
                        sq = r_val.square().sum(dim=-1, keepdim=True) + info["perp_sq"]
                    else:
                        sq = r_val.square().sum(dim=-1, keepdim=True)
                    inv_rms = torch.rsqrt(sq / float(info["target_width"]) + info["eps_h"])
                    qkv_f = qkv_raw.float() + info["bias_qkv"] if info["bias_qkv"] is not None else qkv_raw.float()
                    a_f = a_raw.float() + info["bias_a"] if info["bias_a"] is not None else a_raw.float()
                    b_f = b_raw.float() + info["bias_b"] if info["bias_b"] is not None else b_raw.float()
                    mixed = (qkv_f * inv_rms).to(dtype).unsqueeze(0).transpose(1, 2)
                    a_val = (a_f * inv_rms).unsqueeze(0)
                    b_val = (b_f * inv_rms).to(dtype).unsqueeze(0)
                    mod = self.modules[index]
                    hf = sys.modules[type(mod).__module__]
                    layer_idx = mod.layer_idx
                    mixed = cache.update_conv_state(mixed, layer_idx, conv_kernel_size=mod.conv_kernel_size)
                    mixed = hf.causal_conv1d_fn(
                        mixed, mod.conv1d.weight.squeeze(1), mod.conv1d.bias, activation=mod.activation
                    )
                    mixed = mixed[:, :, -n:].transpose(1, 2)
                    q, k, v = torch.split(mixed, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
                    q = q.reshape(1, n, -1, mod.head_k_dim)
                    k = k.reshape(1, n, -1, mod.head_k_dim)
                    v = v.reshape(1, n, -1, mod.head_v_dim)
                    if getattr(mod, "num_v_heads", 1) // getattr(mod, "num_k_heads", 1) > 1:
                        rep = mod.num_v_heads // mod.num_k_heads
                        q = q.repeat_interleave(rep, dim=2)
                        k = k.repeat_interleave(rep, dim=2)
                    beta = b_val.sigmoid()
                    g = -mod.A_log.float().exp() * F.softplus(a_val.float() + mod.dt_bias)
                    initial = (
                        cache.get_recurrent_state(layer_idx, state_idx=0)
                        if hasattr(cache, "get_recurrent_state")
                        else _state_tensors(cache.layers[layer_idx], "recurrent_states").get(0)
                    )
                    _, state = hf.torch_chunk_gated_delta_rule(
                        q, k, v, g=g, beta=beta, initial_state=initial,
                        output_final_state=True, use_qk_l2norm_in_kernel=True,
                    )
                    cache.update_recurrent_state(state, layer_idx)

            # Fallback for any unfolded layers (non-standard norm / biased projections / gdn_full_module)
            if unfolded_layers:
                for index in unfolded_layers:
                    kind = self.kinds[index]
                    if kind == "sliding" and keep >= n:
                        continue
                    rows = slice(keep, None) if kind == "sliding" else slice(None)
                    u_l = u_all[index, rows]
                    h_norm = head.norms[index]
                    h_l = head.maps[index]((u_l * h_norm.weight.to(dtype)).to(head.maps[index].weight.dtype))
                    x = self.norms[index](h_l.to(dtype).unsqueeze(0))
                    if kind == "linear" and D.current().gdn_full_module:
                        self.modules[index](hidden_states=x, cache_params=cache)
                    elif kind == "linear":
                        self.cache = cache
                        self._linear_state(index, x)
                    else:
                        keys, values = self._layer_kv(index, x, pos_chunk[rows])
                        parts[index].append(torch.stack((keys, values)))
            seen += n

        for index, p_list in parts.items():
            kv = torch.cat(p_list, dim=1)
            if self.kinds[index] == "sliding" and self.window:
                kv = kv[:, -self.window:]
            out["kv"][index], out["kv_first"][index] = kv, total - kv.shape[1]
        for index, kind in self.kinds.items():
            if kind == "linear":
                layer = cache.layers[index]
                out["conv"][index] = _state_tensors(layer, "conv_states")[0][0]
                out["ssm"][index] = _state_tensors(layer, "recurrent_states")[0][0]
        return out

    def finish(self):
        """The served dict (``prefix_from_cache``'s layout) of the prefix streamed so far."""

        from speculative_encoding.translator.hf import _state_tensors

        assert self.seen == self.total, (self.seen, self.total)
        out = {"tokens": self.total, "kv": {}, "kv_first": {}, "conv": {}, "ssm": {}}
        for index, parts in self.parts.items():
            kv = torch.cat(parts, dim=1)
            if self.kinds[index] == "sliding":
                kv = kv[:, -self.window:]
            out["kv"][index], out["kv_first"][index] = kv, self.total - kv.shape[1]
        for index, kind in self.kinds.items():
            if kind == "linear":
                layer = self.cache.layers[index]
                out["conv"][index] = _state_tensors(layer, "conv_states")[0][0]
                out["ssm"][index] = _state_tensors(layer, "recurrent_states")[0][0]
        del self.parts, self.cache
        return out


# Llama-style RMSNorms (weight * normalized input in the input dtype; Mistral / Ministral 3 are
# the same math) with bias-free K/V projections: what ``KVWriter`` stacks.
_KV_RMS_NORMS = ("LlamaRMSNorm", "Qwen3RMSNorm", "GraniteRMSNorm", "MistralRMSNorm",
                 "Ministral3RMSNorm")


def stack_kv_weights(layers):
    """Every layer's frozen input norm, K/V projections and optional K norm, stacked for
    ``project_kv`` (``None`` unless every layer fits ``_KV_RMS_NORMS``)."""

    attentions = [layer.self_attn for layer in layers]
    norms = [layer.input_layernorm for layer in layers]
    k_norms = [getattr(attention, "k_norm", None) for attention in attentions]
    supported = (
        all(type(norm).__name__ in _KV_RMS_NORMS for norm in norms)
        and all(getattr(a, "v_proj", None) is not None for a in attentions)
        and all(a.k_proj.bias is None and a.v_proj.bias is None for a in attentions)
        and (all(norm is None for norm in k_norms)
             or all(type(norm).__name__ in _KV_RMS_NORMS for norm in k_norms))
        and len({norm.variance_epsilon for norm in norms}) == 1)
    if not supported:
        return None
    with torch.no_grad():
        return {
            "norm": torch.stack([norm.weight for norm in norms]),
            "eps": norms[0].variance_epsilon,
            "k": torch.stack([a.k_proj.weight for a in attentions]).transpose(1, 2).contiguous(),
            "v": torch.stack([a.v_proj.weight for a in attentions]).transpose(1, 2).contiguous(),
            "head_dim": attentions[0].head_dim,
            "k_norm": (None if k_norms[0] is None
                       else torch.stack([norm.weight for norm in k_norms])),
            "k_eps": None if k_norms[0] is None else k_norms[0].variance_epsilon,
        }


def _rms(x, eps):
    """Hugging Face Llama-style RMSNorm without the gain: computed in FP32, returned in the
    input dtype."""

    return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def project_kv(stacked, hidden):
    """Every layer's K (K-normed, pre-RoPE) and V as batched matmuls over ``hidden``
    ``[tokens, layers, width]``: ``[layers, 1, kv_heads, tokens, head_dim]`` each."""

    x = stacked["norm"][:, None, :] * _rms(hidden, stacked["eps"]).transpose(0, 1)
    keys = torch.bmm(x, stacked["k"]).unflatten(-1, (-1, stacked["head_dim"]))
    values = torch.bmm(x, stacked["v"]).unflatten(-1, (-1, stacked["head_dim"]))
    if stacked["k_norm"] is not None:
        keys = stacked["k_norm"][:, None, None, :] * _rms(keys, stacked["k_eps"])
    return keys.transpose(1, 2).unsqueeze(1), values.transpose(1, 2).unsqueeze(1)


class KVWriter:
    """The served prefix of a full-attention target, straight from the translator's per-layer
    target hidden states: each layer's frozen input norm, K/V projections (+ K norm) and RoPE,
    all layers at once. ``ModelInterface.write_prefix`` gives the same K/V by running the
    target's whole decoder over the document (every layer's attention and MLP: a native
    prefill); this reads only what the cache holds. Compiled at fast-inference levels >= 3.
    Build it with ``kv_writer`` (``None`` for targets it does not cover)."""

    def __init__(self, interface, stacked, level):
        self.interface, self.stacked, self.level = interface, stacked, level
        self.project = project_kv
        self._folded_cache = {}
        self._epi_stream = None
        if level >= 3:
            from speculative_encoding.translator import fast_inference

            self.project = fast_inference._compiled(project_kv)

    def _folded_head(self, head, dtype):
        ro_ver = None if head.depth_readout is None else (id(head.depth_readout), head.depth_readout._version)
        key = (
            id(self.stacked["k"]), self.stacked["k"]._version,
            dtype, ro_ver,
            tuple((m.weight._version, None if m.bias is None else m.bias._version) for m in head.maps),
            tuple(n.weight._version for n in head.norms),
        )
        if head.__dict__.get("_folded_kv_key") == key:
            return head.__dict__["_folded_kv_cache"]
        device = self.stacked["k"].device
        L = len(head.maps)
        d = head.maps[0].in_features
        D = head.maps[0].out_features
        kv_dim = self.stacked["k"].shape[-1]
        r_dim = min(D, d)
        gains = torch.stack([n.weight.detach() for n in head.norms]).to(device=device, dtype=torch.float32)
        w_out = torch.stack([m.weight.detach() for m in head.maps]).to(device=device, dtype=torch.float32)
        # Fold head.norms[l].weight into W_out_l: [L, D, d]
        w_tilde_t = w_out * gains[:, None, :]
        w_tilde = w_tilde_t.transpose(1, 2)
        norm_h = self.stacked["norm"].detach().to(device=device, dtype=torch.float32)
        w_k = self.stacked["k"].detach().to(device=device, dtype=torch.float32)
        w_v = self.stacked["v"].detach().to(device=device, dtype=torch.float32)
        w_scaled = w_tilde * norm_h[:, None, :]
        m_k = torch.bmm(w_scaled, w_k)
        m_v = torch.bmm(w_scaled, w_v)
        # Thin QR of w_tilde_t [L, D, d]: ||u @ w_tilde||^2 == ||u @ R^T||^2
        q_mat, r_mat = torch.linalg.qr(w_tilde_t, mode="reduced")
        r_t = r_mat.transpose(1, 2)
        w_fused_f32 = torch.cat((m_k, m_v, r_t), dim=-1)
        w_fused = w_fused_f32.to(dtype).contiguous()
        w_fused_fp8 = w_fused_sc = u_sc_fp8 = None
        if device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 9):
            w_fused_t = w_fused_f32.transpose(1, 2).contiguous()
            w_amax = w_fused_t.abs().amax()
            w_fused_sc = (w_amax / 448.0).clamp(min=1e-12).reshape(1).contiguous()
            w_fused_fp8 = (w_fused_t / w_fused_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            u_sc_fp8 = torch.tensor([0.03125], device=device, dtype=torch.float32)
        has_bias = head.maps[0].bias is not None
        bias_r = bias_k = bias_v = perp_sq = None
        if has_bias:
            b = torch.stack([m.bias.detach() for m in head.maps]).to(device=device, dtype=torch.float32)
            bias_r = torch.bmm(b[:, None, :], q_mat).squeeze(1).contiguous()
            b_par = torch.bmm(bias_r[:, None, :], q_mat.transpose(1, 2)).squeeze(1)
            perp_sq = (b - b_par).square().sum(dim=-1).contiguous()
            b_scaled = (b * norm_h)[:, None, :]
            bias_k = torch.bmm(b_scaled, w_k).squeeze(1).contiguous()
            bias_v = torch.bmm(b_scaled, w_v).squeeze(1).contiguous()
        ro = None if head.depth_readout is None else head.depth_readout.detach().to(device=device, dtype=torch.float32).contiguous()
        cached = {
            "w_fused": w_fused,
            "w_fused_fp8": w_fused_fp8,
            "w_fused_sc": w_fused_sc,
            "u_sc_fp8": u_sc_fp8,
            "readout": ro,
            "layers": L,
            "target_width": D,
            "r_dim": r_dim,
            "kv_heads": kv_dim // int(self.stacked["head_dim"]),
            "head_dim": int(self.stacked["head_dim"]),
            "head_eps": float(head.norms[0].eps),
            "bias_r": bias_r,
            "bias_k": bias_k,
            "bias_v": bias_v,
            "perp_sq": perp_sq,
        }
        head.__dict__["_folded_kv_cache"] = cached
        head.__dict__["_folded_kv_key"] = key
        return cached

    def from_states(self, head, states, positions, header, write_chunk=16384):
        """Fused UnifiedHead + KVWriter directly from decoder states ``[T, S, d]`` into
        ``[layers, 2, header + T, kv_heads, head_dim]`` without materializing ``[T, L, D]``."""

        if (
            self.level < 3
            or not states.is_cuda
            or states.requires_grad
            or self.interface.dtype != torch.bfloat16
        ):
            empty = tuple(part[..., :0, :] for part in header)
            parts = []
            for first in range(0, states.shape[0], write_chunk):
                last = min(states.shape[0], first + write_chunk)
                with D.autocast(states.device):
                    hidden = head(states[first:last])
                parts.append(self.prefix(hidden, positions[first:last], header if first == 0 else empty))
                del hidden
            return torch.cat(parts, dim=2)

        from speculative_encoding.translator.kernels import depth_readout_unit_rms, kv_epilogue_rope_store

        with torch.no_grad():
            dtype = self.interface.dtype
            folded = self._folded_head(head, dtype)
            header_keys, header_values = header
            L = folded["layers"]
            T = int(states.shape[0])
            H = int(header_keys.shape[-2])
            kv_heads, head_dim = folded["kv_heads"], folded["head_dim"]
            out = torch.empty((L, 2, H + T, kv_heads, head_dim), device=states.device, dtype=header_keys.dtype)
            if H > 0:
                out[:, 0, :H].copy_(header_keys[:, 0].transpose(1, 2))
                out[:, 1, :H].copy_(header_values[:, 0].transpose(1, 2))
            if T == 0:
                return out
            rotary = self.interface.decoder.rotary_emb
            cos_all = sin_all = None
            inv_freq = getattr(rotary, "inv_freq", None)
            if (
                inv_freq is not None
                and inv_freq.is_cuda
                and inv_freq.ndim == 1
                and inv_freq.numel() * 2 == head_dim
                and getattr(rotary, "rope_type", "default") != "dynamic"
                and positions.is_cuda
                and positions.dtype == torch.int64
            ):
                from speculative_encoding.translator._cuda_ops import get_ops, pdl_enabled

                ops = get_ops()
                if ops is not None:
                    cos_all = torch.empty((T, head_dim), device=states.device, dtype=torch.float32)
                    sin_all = torch.empty((T, head_dim), device=states.device, dtype=torch.float32)
                    ops.rope_inv_freq_full_cuda(
                        positions.contiguous(),
                        inv_freq.detach().to(torch.float32).contiguous(),
                        cos_all,
                        sin_all,
                        float(getattr(rotary, "attention_scaling", 1.0)),
                        pdl_enabled(states.device),
                    )
            if cos_all is None:
                cos_all, sin_all = rotary(out, positions.view(1, -1))
                cos_all = cos_all[0].to(torch.float32).contiguous()
                sin_all = sin_all[0].to(torch.float32).contiguous()
            from speculative_encoding.translator import fast_inference as FI

            w_fused = folded["w_fused"]
            fp8_ops = None
            use_fp8_kv = (
                FI._use_fp8_kv(states.device)
                and folded["w_fused_fp8"] is not None
                and folded["w_fused_fp8"].shape[1] % 16 == 0
                and folded["readout"] is not None
                and states.shape[-1] == 768
                and states.shape[1] <= 16
            )
            if use_fp8_kv:
                from speculative_encoding.translator._cuda_ops_fp8 import get_fp8_ops, pdl_enabled as fp8_pdl

                fp8_ops = get_fp8_ops()
                if fp8_ops is None:
                    use_fp8_kv = False
            if use_fp8_kv:
                use_pdl = fp8_pdl(states.device)
                fp8_fast_accum = torch.cuda.get_device_capability(states.device)[0] >= 10
                n_out = int(w_fused.shape[-1])
                step = min(int(write_chunk), 4096)
                st_c = states.to(dtype).contiguous()
                k_norm = self.stacked["k_norm"]
                k_norm_bf16 = k_norm.to(torch.bfloat16).contiguous() if k_norm is not None else None

                def _run_fp8_epi(p_in, c_in, s_in, h_off):
                    kv_epilogue_rope_store(
                        p_in, c_in, s_in, out, h_off, kv_heads, head_dim,
                        folded["r_dim"], folded["target_width"], self.stacked["eps"],
                        k_norm=k_norm_bf16, eps_k=self.stacked["k_eps"],
                        bias_r=folded["bias_r"], bias_k=folded["bias_k"],
                        bias_v=folded["bias_v"], perp_sq=folded["perp_sq"],
                    )

                if T <= step or torch.cuda.is_current_stream_capturing():
                    u_fp8 = torch.empty((L, T, 768), device=states.device, dtype=torch.float8_e4m3fn)
                    fp8_ops.depth_readout_unit_rms_fp8_s(
                        st_c, folded["readout"], u_fp8, folded["head_eps"], 32.0, use_pdl
                    )
                    proj = torch.empty((L, T, n_out), device=states.device, dtype=dtype)
                    fp8_ops.cublaslt_fp8_bmm_s(
                        u_fp8, folded["w_fused_fp8"], folded["u_sc_fp8"], folded["w_fused_sc"], proj, fp8_fast_accum
                    )
                    _run_fp8_epi(proj, cos_all, sin_all, H)
                    return out
                main_stream = torch.cuda.current_stream(states.device)
                if self._epi_stream is None:
                    self._epi_stream = torch.cuda.Stream(device=states.device)
                epi_stream = self._epi_stream
                epi_stream.wait_stream(main_stream)
                u_buf = torch.empty((L, step, 768), device=states.device, dtype=torch.float8_e4m3fn)
                proj_bufs = (
                    torch.empty((L, step, n_out), device=states.device, dtype=dtype),
                    torch.empty((L, step, n_out), device=states.device, dtype=dtype),
                )
                evs_proj = [torch.cuda.Event(), torch.cuda.Event()]
                evs_done = [torch.cuda.Event(), torch.cuda.Event()]
                for ci, first in enumerate(range(0, T, step)):
                    last = min(T, first + step)
                    t_cur = last - first
                    slot = ci & 1
                    if ci >= 2:
                        main_stream.wait_event(evs_done[slot])
                    u_cur = u_buf if t_cur == step else u_buf.view(-1)[: L * t_cur * 768].view(L, t_cur, 768)
                    proj_cur = proj_bufs[slot] if t_cur == step else proj_bufs[slot].view(-1)[: L * t_cur * n_out].view(L, t_cur, n_out)
                    fp8_ops.depth_readout_unit_rms_fp8_s(
                        st_c[first:last], folded["readout"], u_cur, folded["head_eps"], 32.0, use_pdl
                    )
                    fp8_ops.cublaslt_fp8_bmm_s(
                        u_cur, folded["w_fused_fp8"], folded["u_sc_fp8"], folded["w_fused_sc"], proj_cur, fp8_fast_accum
                    )
                    evs_proj[slot].record(main_stream)
                    with torch.cuda.stream(epi_stream):
                        epi_stream.wait_event(evs_proj[slot])
                        _run_fp8_epi(proj_cur, cos_all[first:last], sin_all[first:last], H + first)
                        evs_done[slot].record(epi_stream)
                main_stream.wait_stream(epi_stream)
                out.record_stream(epi_stream)
                return out
            step = min(int(write_chunk), 4096)
            if T <= step or torch.cuda.is_current_stream_capturing():
                u = depth_readout_unit_rms(states.to(dtype), folded["readout"], L, folded["head_eps"])
                proj = torch.bmm(u, w_fused)
                kv_epilogue_rope_store(
                    proj, cos_all, sin_all, out, H, kv_heads, head_dim,
                    folded["r_dim"], folded["target_width"], self.stacked["eps"],
                    k_norm=self.stacked["k_norm"], eps_k=self.stacked["k_eps"],
                    bias_r=folded["bias_r"], bias_k=folded["bias_k"],
                    bias_v=folded["bias_v"], perp_sq=folded["perp_sq"],
                )
                return out

            # Overlap compute-bound torch.bmm on main_stream with HBM-bound kv_epilogue_rope_store on epi_stream,
            # reusing preallocated u and double-buffered proj to eliminate per-chunk allocator churn!
            main_stream = torch.cuda.current_stream(states.device)
            if self._epi_stream is None:
                self._epi_stream = torch.cuda.Stream(device=states.device)
            epi_stream = self._epi_stream
            epi_stream.wait_stream(main_stream)
            u_buf = torch.empty((L, step, states.shape[-1]), device=states.device, dtype=dtype)
            proj_bufs = [
                torch.empty((L, step, w_fused.shape[-1]), device=states.device, dtype=dtype),
                torch.empty((L, step, w_fused.shape[-1]), device=states.device, dtype=dtype),
            ]
            evs_proj = [torch.cuda.Event(), torch.cuda.Event()]
            evs_done = [torch.cuda.Event(), torch.cuda.Event()]
            k_norm = self.stacked["k_norm"]
            k_norm_bf16 = k_norm.to(torch.bfloat16).contiguous() if k_norm is not None else None
            for idx, first in enumerate(range(0, T, step)):
                last = min(T, first + step)
                n = last - first
                b = idx & 1
                if idx >= 2:
                    main_stream.wait_event(evs_done[b])
                # Contiguous views of each buffer's start: a [:, :n] slice of a partial last chunk
                # is strided, which the fused kernels refuse.
                u = u_buf.view(-1)[: u_buf[0, 0].numel() * L * n].view(L, n, -1)
                proj = proj_bufs[b].view(-1)[: proj_bufs[b][0, 0].numel() * L * n].view(L, n, -1)
                depth_readout_unit_rms(states[first:last].to(dtype), folded["readout"], L, folded["head_eps"], out=u)
                torch.bmm(u, w_fused, out=proj)
                evs_proj[b].record(main_stream)
                with torch.cuda.stream(epi_stream):
                    epi_stream.wait_event(evs_proj[b])
                    kv_epilogue_rope_store(
                        proj,
                        cos_all[first:last],
                        sin_all[first:last],
                        out,
                        H + first,
                        kv_heads,
                        head_dim,
                        folded["r_dim"],
                        folded["target_width"],
                        self.stacked["eps"],
                        k_norm=k_norm_bf16,
                        eps_k=self.stacked["k_eps"],
                        bias_r=folded["bias_r"],
                        bias_k=folded["bias_k"],
                        bias_v=folded["bias_v"],
                        perp_sq=folded["perp_sq"],
                    )
                    evs_done[b].record(epi_stream)
            main_stream.wait_stream(epi_stream)
            out.record_stream(epi_stream)
            return out

    def header(self, header_cache):
        """The header's native K/V ``([layers, 1, kv_heads, tokens, head_dim],) * 2`` from
        ``interface.native_prefix`` (empty header: zero tokens)."""

        layers = list(getattr(header_cache, "layers", []))
        if layers and getattr(layers[0], "keys", None) is not None:
            return (torch.stack([layer.keys for layer in layers]),
                    torch.stack([layer.values for layer in layers]))
        config = self.interface.config
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        empty = torch.zeros(len(self.interface.layers), 1, int(config.num_key_value_heads), 0,
                            int(dim), device=self.stacked["k"].device, dtype=self.interface.dtype)
        return empty, empty

    def prefix(self, hidden, positions, header):
        """``[layers, 2, header + tokens, kv_heads, head_dim]`` post-RoPE (vLLM's layout) for
        ``hidden`` ``[tokens, layers, width]`` at ``positions``, after ``header`` (pass an
        empty header for every chunk after the first)."""

        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

        keys, values = self.project(self.stacked, hidden.to(self.interface.dtype))
        cos, sin = self.interface.decoder.rotary_emb(keys, positions.view(1, -1))
        keys, _ = apply_rotary_pos_emb(keys, keys, cos, sin)
        header_keys, header_values = header
        keys = torch.cat((header_keys, keys.to(header_keys.dtype)), dim=-2)
        values = torch.cat((header_values, values.to(header_values.dtype)), dim=-2)
        return torch.stack((keys[:, 0].transpose(1, 2), values[:, 0].transpose(1, 2)), dim=1)


def kv_writer(interface, level):
    """A ``KVWriter`` for a full-attention target whose layers fit ``stack_kv_weights``, else
    ``None`` (the caller writes with ``ModelInterface.write_prefix``)."""

    if not interface.all_full_attention:
        return None
    stacked = stack_kv_weights(list(interface.decoder.layers))
    return None if stacked is None else KVWriter(interface, stacked, level)


def prefix_from_cache(interface, cache, total):
    """A ``HybridWriter`` dict from an HF cache of the target holding a
    ``total``-token prefix (HF's own sliding-window layers keep only their last window):
    the parity reference."""

    from speculative_encoding.translator.hf import _is_kv, _state_tensors

    out = {"tokens": int(total), "kv": {}, "kv_first": {}, "conv": {}, "ssm": {}}
    for index, layer in enumerate(cache.layers):
        if interface.layer_types[index] == "linear_attention":
            out["conv"][index] = _state_tensors(layer, "conv_states")[0][0]
            out["ssm"][index] = _state_tensors(layer, "recurrent_states")[0][0]
        elif _is_kv(layer) and getattr(layer, "keys", None) is not None and layer.keys.numel():
            kv = torch.stack((layer.keys[0].transpose(0, 1), layer.values[0].transpose(0, 1)))
            out["kv"][index], out["kv_first"][index] = kv, int(total) - kv.shape[1]
    return out


def cache_from_prefix(interface, prefix):
    """An HF cache of the target holding ``prefix`` ``[layers, 2, tokens, kv_heads,
    head_dim]`` (what vLLM gets)."""

    cache = interface.new_cache()
    for layer in range(prefix.shape[0]):
        keys, values = prefix[layer, 0].transpose(0, 1), prefix[layer, 1].transpose(0, 1)
        cache.update(keys[None], values[None], layer)
    return cache


# Chunked translation: every attention in the translator is a local window, so a target
# token depends on at most decoder_blocks * (window - 1) earlier target tokens and the
# source tokens those read. Each chunk runs with that halo (computed and dropped): the
# same math as one call over the whole document.
_TRANSLATE_HALO = 64  # target tokens; >= 8 decoder blocks x 7 (milestone: 8 blocks, window 8)
_SOURCE_HALO = 32  # source tokens before the first read; >= cross window 8 + 2 encoder blocks x 7


def shard_source_range(bounds, limits, index):
    """First target token (with halo) and the source row range chunk ``index`` reads
    (``encode.decode_states``)."""

    start, end = bounds[index], bounds[index + 1]
    first = max(0, start - _TRANSLATE_HALO)
    source_start = max(0, int(limits[first]) - _SOURCE_HALO)
    return first, source_start, max(int(limits[end - 1]), source_start + 1)


class Direction:
    """The translator for one (source, target) direction: what ``decode_states`` and
    ``encoder_memory`` read. ``level``: the fast-inference level; ``graphs`` and
    ``max_graph_tokens``: CUDA-graph settings (off in the library)."""

    def __init__(self, translator, source, target, level, graphs, max_graph_tokens):
        self.translator, self.source, self.target = translator, source, target
        self.level, self.graphs, self.max_graph_tokens = level, graphs, max_graph_tokens
        self.rows_dtype = torch.bfloat16  # source rows under autocast (tests use FP32 on CPU)


def engine_options(source, target, source_key, target_key):
    """Extra ``vllm.LLM`` arguments per role: text-only serving for vision-language
    checkpoints, Ministral 3's untied embeddings and tekken tokenizer, and Qwen3.5's
    Triton gated-delta prefill."""

    from speculative_encoding.models import CATALOG

    # language_model_only: every modality limit 0, so vLLM runs text-only and skips
    # multimodal profiling (image 0 alone left Gemma 4 / Qwen3.5 profiling a dummy video,
    # which crashed in their HF processors in q4ned53).
    options = {key: {"language_model_only": True}
               for key, model in (("target", target), ("source", source))
               if type(model.model).__name__.endswith("ForConditionalGeneration")}
    for key, name in (("target", target_key), ("source", source_key)):
        if CATALOG[name].family == "ministral3":
            # Ministral 3 checkpoints ship separate lm_head and embed_tokens weights, but the
            # 14B config leaves tie_word_embeddings unset (vLLM 0.24 then ties them: garbage
            # native text in qv7yjxq); and its tokenizer.json needs the regex fix HF applies
            # (catalog: fix_mistral_regex), so vLLM uses the tekken tokenizer instead.
            untied = {"tie_word_embeddings": False}
            options.setdefault(key, {}).update(
                hf_overrides={**untied, "text_config": dict(untied)}, tokenizer_mode="mistral")
        if CATALOG[name].family == "qwen3.5":
            # vLLM 0.24 on Hopper picks FlashInfer's JIT-compiled GDN prefill; its first-run
            # compile hung the engine for 7.5 h after torch.compile in wlgyg2q. Triton/FLA is
            # the same chunked kernel the HF side runs.
            options.setdefault(key, {}).update(
                additional_config={"gdn_prefill_backend": "triton"})
    return options


def set_executor(translator, level, compiled):
    from speculative_encoding.translator import fast_inference

    translator.set_compiled_attention(compiled)
    fast_inference.install(level)


# ---- Encode stage ------------------------------------------------------------------------------
# The encode stage: translate a document into a target's KV cache and build per-question
# compressed caches.

def chunk_plan(doc, chunk):
    """``decode_states``'s chunks of at most ``chunk`` target tokens: one device per chunk
    (all the document's own) and the target-token bounds."""

    tokens = int(doc.target_positions.numel())
    count = max(1, -(-tokens // chunk))
    bounds = [round(tokens * index / count) for index in range(count + 1)]
    return [doc.target_embeds.device] * count, bounds


def prefix_tokens(prefix) -> int:
    """Tokens a served prefix holds (a tensor ``[layers, 2, tokens, ...]`` or a hybrid dict)."""

    return int(prefix["tokens"]) if isinstance(prefix, dict) else int(prefix.shape[2])


def prefix_to(prefix, device, non_blocking=False):
    """A served prefix (tensor, or ``HybridWriter``'s dict of per-layer tensors) on
    ``device``."""

    if torch.is_tensor(prefix):
        return prefix.to(device, non_blocking=non_blocking)
    def move(value):
        return value.to(device, non_blocking=non_blocking) if torch.is_tensor(value) else value

    return {key: {index: move(value) for index, value in part.items()}
            if isinstance(part, dict) else part for key, part in prefix.items()}


_COPY = {}  # CUDA device -> (side stream, two pinned staging buffers, lock)
_COPY_LOCK = threading.Lock()
_STAGING_BYTES = 64 << 20
_THREADED_COPY_BYTES = 8 << 20


def _copier(device):
    with _COPY_LOCK:
        if device not in _COPY:
            buffers = [torch.empty(_STAGING_BYTES, dtype=torch.uint8, pin_memory=True)
                       for _ in range(2)]
            _COPY[device] = torch.cuda.Stream(device), buffers, threading.Lock()
        return _COPY[device]


def _to_cpu_staged(values, stream, buffers):
    """CUDA tensors ``values`` copied into new pageable CPU tensors through the pinned staging
    ``buffers``, packed back to back: the device fills one buffer while the host empties the
    other. The host copies large pieces with torch (threaded: first touches of new pages are
    the slow part) and small ones with a plain memmove (torch's threaded copy costs a few
    milliseconds per call)."""

    outs = [torch.empty(value.shape, dtype=value.dtype) for value in values]
    pending, slots, turn, used = [], [], 0, 0

    def drain():
        event, copies = pending.pop(0)
        event.synchronize()
        for dst, src in copies:
            if dst.numel() >= _THREADED_COPY_BYTES:
                dst.copy_(src)
            else:
                ctypes.memmove(dst.data_ptr(), src.data_ptr(), dst.numel())

    def flush():
        nonlocal slots, turn, used
        if slots:
            event = torch.cuda.Event()
            event.record(stream)
            pending.append((event, slots))
            slots, turn, used = [], turn + 1, 0
            if len(pending) == len(buffers):
                drain()  # the next buffer must be empty before it is filled again

    for value, out in zip(values, outs):
        with torch.cuda.stream(stream):
            src = value.contiguous().view(-1).view(torch.uint8)
        dst = out.view(-1).view(torch.uint8)
        start = 0
        while start < src.numel():
            buffer = buffers[turn % len(buffers)]
            length = min(src.numel() - start, buffer.numel() - used)
            with torch.cuda.stream(stream):
                buffer[used:used + length].copy_(src[start:start + length], non_blocking=True)
            slots.append((dst[start:start + length], buffer[used:used + length]))
            start, used = start + length, used + length
            if used == buffer.numel():
                flush()
    flush()
    while pending:
        drain()
    return outs


def prefix_offload(prefix, *, pinned=False):
    """``prefix`` (tensor or ``HybridWriter`` dict) copied to CPU memory on a side stream, after
    the current stream's work. Pageable by default, through two fixed 64 MiB pinned staging
    buffers (about the pinned copy's speed, without pinning the prefix); ``pinned=True``:
    straight into pinned memory, which the vLLM connector uploads asynchronously, but which
    torch's host allocator rounds up to a power of two and keeps cached. The host waits only
    for the side stream. CPU prefixes come back as they are; other devices (MPS) use
    ``prefix_to``."""

    tensors = [prefix] if torch.is_tensor(prefix) else [
        value for part in prefix.values() if isinstance(part, dict)
        for value in part.values() if torch.is_tensor(value)]
    devices = {tensor.device for tensor in tensors if tensor.device.type != "cpu"}
    if not devices:
        return prefix
    if any(device.type != "cuda" for device in devices) or len(devices) > 1:
        return prefix_to(prefix, "cpu")
    (device,) = devices
    stream, buffers, lock = _copier(device)

    def pin(value):
        host = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
        with torch.cuda.stream(stream):
            host.copy_(value, non_blocking=True)
        return host

    with lock:
        stream.wait_stream(torch.cuda.current_stream(device))
        copied = iter([pin(value) for value in tensors] if pinned
                      else _to_cpu_staged(tensors, stream, buffers))
        stream.synchronize()
    if torch.is_tensor(prefix):
        return next(copied)
    # the same walk as ``tensors`` above, so the copies line up
    return {key: {index: next(copied) if torch.is_tensor(value) else value
                  for index, value in part.items()}
            if isinstance(part, dict) else part for key, part in prefix.items()}


def prefix_bytes(prefix):
    if torch.is_tensor(prefix):
        return prefix.numel() * prefix.element_size()
    return sum(value.numel() * value.element_size() for part in prefix.values()
               if isinstance(part, dict) for value in part.values() if torch.is_tensor(value))


def lean_target(interface, device):
    """What the translator worker needs from a target kept on the CPU: device copies of its
    input embeddings (for ``prompts.document_tensors``) and RoPE. The CPU model itself is
    left untouched, so its own forward passes (header K/V, self check) still run on the
    CPU."""

    embedding = copy.deepcopy(interface.model.get_input_embeddings()).to(device)
    rotary = copy.deepcopy(interface.decoder.rotary_emb).to(device)
    return SimpleNamespace(embed=lambda ids: embedding(ids)), rotary


def decode_states(direction, doc, chunk, timings=None, memory=None):
    """The translator's decoder states ``[T, streams, width]`` (after the target's tail
    blocks, before its output head), in chunks with their halo (``shard_source_range``): what
    the query compressor reads.

    ``memory``: the whole document's encoder output ``[source tokens, streams, width]``
    (``encoder_memory``, e.g. a stored ``EncodedMemory``): each chunk reads its
    source range of it and the encoder does not run (``doc.source_rows`` is then unused).
    Default ``None``: the encoder runs on each chunk's rows."""

    from speculative_encoding.translator.model import _key

    devices, bounds = chunk_plan(doc, chunk)
    limits, t = doc.limits.cpu(), direction.translator
    encoder, decoder, head = t.encoder, t.decoder, t.head(direction.target)
    state, device, out = encoder.states[_key(direction.source)], doc.target_embeds.device, []
    with torch.no_grad(), D.autocast(device):
        for index in range(len(devices)):
            start, end = bounds[index], bounds[index + 1]
            first, source_start, source_end = shard_source_range(bounds, limits, index)
            # Encoder vs decoder split (the paper's "encoder output cached" time is the
            # decoder's).
            if timings is not None:
                D.synchronize(device)
                started = time.perf_counter()
            if memory is None:
                rows = doc.source_rows[source_start:source_end].to(device, direction.rows_dtype)
                part, _ = encoder(direction.source, rows, state)
            else:
                part = memory[source_start:source_end].to(device)
            if timings is not None:
                D.synchronize(device)
                timings["encoder_s"] = timings.get("encoder_s", 0.0) + time.perf_counter() - started
                started = time.perf_counter()
            states, _ = decoder(
                head.start(doc.target_embeds[first:end]), state=head.state, memory=part,
                source_state=state,
                source_positions=doc.source_positions[source_start:source_end].to(device),
                target_positions=doc.target_positions[first:end].to(device),
                limits=(doc.limits[first:end] - source_start).clamp_min(0).to(device),
                extra_blocks=head.tail)
            if timings is not None:
                D.synchronize(device)
                timings["decoder_s"] = timings.get("decoder_s", 0.0) + time.perf_counter() - started
            out.append(states[start - first:])
            del part, states
    return out[0] if len(out) == 1 else torch.cat(out)


def encoder_memory(direction, rows, chunk, device):
    """The translator encoder's output over the whole source document, ``[source tokens,
    streams, width]`` on the CPU (what ``decode_states(..., memory=)`` reads). It depends
    only on the source model and the document, never on the target. Up to ``chunk`` source
    tokens run in one encoder call (then ``decode_states`` of a document within one chunk
    gets bit-identical memory); longer documents in chunks of ``chunk`` with
    ``_SOURCE_HALO`` tokens of left context computed and dropped: the encoder is
    causal with local windows (it reads ``encoder_blocks * (window - 1)`` earlier tokens),
    so this is the same math. ``rows``: ``[tokens, streams, width]`` tensor or
    ``HostRows``."""

    from speculative_encoding.translator.model import _key

    encoder = direction.translator.encoder
    config = encoder.config
    halo = max(_SOURCE_HALO, config.encoder_blocks * (config.window - 1))
    state, tokens, out = encoder.states[_key(direction.source)], int(rows.shape[0]), []
    with torch.no_grad(), D.autocast(device):
        for start in range(0, tokens, chunk):
            first, end = max(0, start - halo), min(tokens, start + chunk)
            part, _ = encoder(
                direction.source, rows[first:end].to(device, direction.rows_dtype), state)
            out.append(part[start - first:].to("cpu"))
            del part
    return torch.cat(out)


def hybrid_cartridge(writer, header_cache, slot_hidden, last_hidden, start, doc_states):
    """A hybrid target's served cartridge (a ``HybridWriter`` dict) of ``start + M``
    positions: full-attention layers hold the header and the ``M`` slots (positions
    ``start..start+M``); sliding-window layers the header and the document's real last
    tokens (``last_hidden``, at the positions right before the question), cut to the window;
    gated-delta layers the full document's states (``doc_states``). K/V come from
    ``HybridWriter``'s per-layer writer (the header's from ``header_cache``): no gated-delta
    pass over the slots, whose states the cartridge would not keep."""

    device, dtype = slot_hidden.device, writer.interface.dtype
    count, keep = int(slot_hidden.shape[0]), int(last_hidden.shape[0])
    total = start + count
    prefix = {"tokens": total, "kv": {}, "kv_first": {},
              "conv": dict(doc_states["conv"]), "ssm": dict(doc_states["ssm"])}
    full_positions = start + torch.arange(count, device=device)
    sliding_positions = start + count - keep + torch.arange(keep, device=device)
    for index, kind in writer.kinds.items():
        if kind == "linear":
            continue
        rows, positions = slot_hidden, full_positions
        if kind != "full":
            rows, positions = last_hidden, sliding_positions
        x = writer.norms[index](rows[:, index].to(dtype).unsqueeze(0))
        keys, values = writer._layer_kv(index, x, positions)
        layer = header_cache.layers[index]
        header = torch.stack((layer.keys[0].transpose(0, 1), layer.values[0].transpose(0, 1)))
        kv = torch.cat((header.to(keys.dtype), torch.stack((keys, values))), dim=1)
        if kind == "sliding" and writer.window:
            kv = kv[:, -writer.window:]
        prefix["kv"][index], prefix["kv_first"][index] = kv, total - kv.shape[1]
    return prefix


def selection_scores(scores):
    """The per-document-token score ``compressed_prefix`` ranks by, from ``score``'s
    ``{layer: [kv_heads, T]}``: each layer's max over its K/V heads, normalized to sum 1 over
    the document, then averaged over layers (``[T]``)."""

    return torch.stack([value.amax(0) / value.amax(0).sum().clamp_min(1e-12)
                        for value in scores.values()]).mean(0)


def compressed_prefix(target, translator, compressor, args, states, doc, sample, after_ids,
                      header_cache, translated_cache, doc_states, writer=None, scores_out=None):
    """One question's served cartridge (the query compressor's) and its timings.

    Slots: the ``ceil(T / ratio)`` document rows the target's question attention reads most
    in the full translated cache (KVzip scoring pooled by ``selection_scores``). The
    compressor reads the translated decoder states and the question, the target head maps
    the slots to layer inputs, and the target's own writer turns them into K/V at
    consecutive positions after the header (a paged server's prefix; the question then
    follows at header + M). Hybrid targets: sliding-window layers hold the document's real
    last ``min(window, M)`` tokens at the positions just before the question, and
    gated-delta layers the full document's state (``doc_states``), as the question reads
    them in the compressor's training.

    ``scores_out``: an optional dict that receives ``"pooled"``, the ``[T]`` selection
    scores the slots are the top-k of (float32, CPU; read-only side output, the selection
    and the prefix are unchanged)."""

    from speculative_encoding.translator import compressor as C

    device = states.device
    header = list(sample.target.header_ids)
    start, tokens = len(header), int(states.shape[0])
    end = start + tokens
    doc_ids = torch.tensor(sample.target.doc_ids, device=device)
    head = translator.head(args.target)
    D.synchronize(device)
    started = time.perf_counter()
    scores = score(target, translated_cache, start, end, list(after_ids), end)
    pooled = selection_scores(scores)
    count = int(C.slot_tokens(tokens, ratio=args.compressor_ratio).numel())
    slots = pooled.topk(min(count, pooled.numel())).indices.sort().values
    D.synchronize(device)
    snap_s = time.perf_counter() - started
    if scores_out is not None:  # after the timed selection, so snap_s is unchanged
        scores_out["pooled"] = pooled.detach().float().cpu()
    started = time.perf_counter()
    question = target.layer_inputs(torch.tensor(header + list(after_ids), device=device))[start:]
    with torch.no_grad(), D.autocast(device):
        rows = compressor.question_streams(
            args.target, C.question_rows(translator.encoder, args.target, question.to(states.dtype)),
            streams=states.shape[1])
        slot_states = compressor(
            states, rows, slots, state=head.state, slot_positions=start + slots,
            question_positions=torch.arange(end, end + rows.shape[0], device=device),
            memory_positions=doc.target_positions.to(device))
        slot_hidden = head(slot_states)
    D.synchronize(device)
    compress_s = time.perf_counter() - started
    started = time.perf_counter()
    count = int(slots.numel())
    with torch.no_grad():
        if writer is None:  # all full attention: the target's own writer on the slots, one tensor
            cache, _ = target.write_prefix(
                doc_ids.index_select(0, slots), slot_hidden.to(target.dtype), header_cache,
                start + torch.arange(count, device=device))
            prefix = prefix_from_cache(target, cache, start + count)
            del cache
            prefix = torch.stack([prefix["kv"][index] for index in sorted(prefix["kv"])])
        else:
            keep = min(writer.window, count) if writer.window else count
            with D.autocast(device):
                last = head(states[tokens - keep:])
            prefix = hybrid_cartridge(writer, header_cache, slot_hidden, last, start, doc_states)
    D.synchronize(device)
    write_s = time.perf_counter() - started
    return prefix, slots, {"snap_s": snap_s, "compress_s": compress_s, "cartridge_write_s": write_s}


# ---- Stored encoder output ---------------------------------------------------------------------
# Encode once, decode for any target: store the translator encoder's output instead of the
# source hidden states.
#
# The translator's encoder reads only the source model's hidden states of the document (and that
# source's learned state table), so its output ``memory``
# ``[source tokens, source streams, width]`` is the same for every target. Its width is the
# translator's (768 for the paper milestone) instead of the source's (3840-5120), so it is 5-7x
# smaller than the hidden states it replaces, and decoding from it skips the source prefill and
# the encoder.
#
# What decoding for a target needs besides ``memory`` is the source side of the document's
# sample: the source token ids and their character spans (the alignment to any target's tokens is
# computed from the character spans of both tokenizations, ``prompts.align``), and the document
# text itself (the target tokenizes it at decode time). An :class:`EncodedMemory` holds exactly
# that, so one stored memory serves every target the translator has a head for:
#
#     mem = enc_a.encode_memory(text)  # source prefill + encoder, once (enc_a: source -> any target)
#     mem.save("doc.memory.safetensors", dtype=torch.bfloat16)
#     mem = EncodedMemory.load("doc.memory.safetensors")
#     doc_b = enc_b.encode(memory=mem)  # enc_b: same source -> target B; no source model needed
#     doc_c = enc_c.encode(memory=mem, questions=[q], ratios=[16])
#
# ``SpeculativeEncoder(..., load_source=False)`` builds a target-side encoder that never loads
# the source LLM.

FORMAT = "speculative-encoding-memory/1"


def translator_fingerprint(translator, source: str) -> str:
    """A short id of the source-side translator weights the memory was computed with (the
    source's learned state table and input gains, in bf16 so an fp32 and a bf16 copy of one
    milestone agree)."""

    from speculative_encoding.translator.model import _key

    encoder = translator.encoder
    tables = (encoder.states[_key(source)], encoder.gains[_key(source)])
    # Computed once per set of weights: the key changes if a table is replaced or written in
    # place (``Tensor._version``).
    key = (source,) + tuple((table.data_ptr(), table._version) for table in tables)
    cached = encoder.__dict__.setdefault("_fingerprints", {})
    if key not in cached:
        digest = hashlib.sha256()
        for table in tables:
            digest.update(
                table.detach().to("cpu", torch.bfloat16).contiguous().view(torch.int16)
                .numpy().tobytes())
        cached[key] = digest.hexdigest()[:16]
    return cached[key]


@dataclass
class EncodedMemory:
    """One document's translator encoder output for one source model, and what any target needs
    to decode it."""

    source: str  # source model key (catalog)
    memory: torch.Tensor  # [source doc tokens, source streams, translator width], CPU
    # the document text the source read (after ``chat_row``'s strip and the source-token
    # truncation)
    document: str
    source_header_ids: list[int]
    source_doc_ids: list[int]
    source_doc_spans: list[tuple[int, int]]  # character spans of the source tokens in ``document``
    role: str = "system"  # the chat role the document was rendered in (``prompts.chat_row``)
    fingerprint: str = ""  # translator_fingerprint at encode time
    meta: dict = field(default_factory=dict)
    # ``sample`` per (target tokenizer, config, question): the target-side tokenization depends
    # only on the document, so it is done once.
    _samples: dict = field(default_factory=dict, repr=False, compare=False)

    def to(self, device) -> "EncodedMemory":
        """This memory with its tensor on ``device`` (e.g. kept on the GPU between requests, as
        a server does: ``encode(memory=...)`` then copies nothing from the host)."""

        import dataclasses

        return dataclasses.replace(self, memory=self.memory.to(device))

    @property
    def tokens(self) -> int:
        return int(self.memory.shape[0])

    @property
    def bytes(self) -> int:
        return self.memory.numel() * self.memory.element_size()

    def check(self, translator, source: str) -> None:
        if source != self.source:
            raise ValueError(
                f"memory was encoded from source {self.source}; this encoder's source is {source}")
        if self.memory.shape[0] != len(self.source_doc_ids):
            raise ValueError(
                f"memory has {self.memory.shape[0]} tokens; "
                f"the source document has {len(self.source_doc_ids)}")
        geometry, width = translator.sources[source], translator.config.width
        if tuple(self.memory.shape[1:]) != (geometry.streams, width):
            raise ValueError(
                f"memory shape {tuple(self.memory.shape)}; "
                f"this translator expects [tokens, {geometry.streams}, {width}]")
        if self.fingerprint and self.fingerprint != translator_fingerprint(translator, source):
            raise ValueError(
                "memory was encoded with different translator weights (fingerprint mismatch)")

    def sample(self, target_tokenizer, config, *, question: str = "") -> se_prompts.Sample:
        """The document's sample for a target tokenizer: ``prompts.make_sample(kind="task")``'s
        result, with the stored source side in place of re-tokenizing with the source tokenizer
        (the two are equal). Cached per tokenizer, ``max_target_tokens`` and question."""

        key = (target_tokenizer, config["max_target_tokens"], question)
        if key not in self._samples:
            self._samples[key] = self._sample(target_tokenizer, config, question)
        return copy.copy(self._samples[key])

    def _sample(self, target_tokenizer, config, question):

        row = se_prompts.chat_row(
            "api", "document", self.document, question=question, role=self.role)
        source = se_prompts.Rendered(
            list(self.source_header_ids), list(self.source_doc_ids),
            [tuple(span) for span in self.source_doc_spans], [])
        target = se_prompts.render(target_tokenizer, row, document=self.document, target_text=None)
        target.target_ids = target.target_ids[: config["max_target_tokens"]]
        if not target.doc_ids or not target.continuation_ids:
            raise ValueError("empty document after target tokenization")
        sample = se_prompts.Sample(
            row, source, target, se_prompts.align(source.doc_spans, target.doc_spans), "task")
        sample.source_key = self.source
        return sample

    def save(self, path, *, dtype=None) -> Path:
        """One safetensors file: the ``memory`` tensor and a JSON header with everything else.
        ``dtype`` casts the memory (``torch.bfloat16`` halves an fp32 memory; a GPU encoder
        under bf16 autocast already returns bf16)."""

        from safetensors.torch import save_file

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        memory = (self.memory if dtype is None else self.memory.to(dtype)).to("cpu")
        info = {
            "source": self.source, "document": self.document,
            "source_header_ids": list(self.source_header_ids),
            "source_doc_ids": list(self.source_doc_ids),
            "source_doc_spans": [list(span) for span in self.source_doc_spans],
            "role": self.role, "fingerprint": self.fingerprint, "meta": self.meta}
        save_file(
            {"memory": memory.contiguous()}, str(path),
            metadata={"format": FORMAT, "info": json.dumps(info)})
        return path

    @classmethod
    def load(cls, path) -> "EncodedMemory":
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as handle:
            header = handle.metadata()
            if header.get("format") != FORMAT:
                raise ValueError(f"{path}: not a {FORMAT} file")
            memory = handle.get_tensor("memory")
        info = json.loads(header["info"])
        info["source_doc_spans"] = [tuple(span) for span in info["source_doc_spans"]]
        return cls(memory=memory, **info)


def build(direction, sample, document, rows, chunk, device) -> EncodedMemory:
    """``EncodedMemory`` of ``sample``'s document from the source rows
    (``[tokens, streams, width]`` or ``HostRows``). ``document``: the text ``make_sample``
    rendered (the row's document after its source-token truncation)."""


    if rows.shape[0] != len(sample.source.doc_ids):
        raise ValueError(
            f"source rows have {rows.shape[0]} tokens; "
            f"the document has {len(sample.source.doc_ids)} source tokens")
    memory = encoder_memory(direction, rows, chunk, device)
    return EncodedMemory(
        source=direction.source, memory=memory, document=document,
        source_header_ids=list(sample.source.header_ids),
        source_doc_ids=list(sample.source.doc_ids),
        source_doc_spans=[tuple(span) for span in sample.source.doc_spans],
        role=sample.row["translated_role"],
        fingerprint=translator_fingerprint(direction.translator, direction.source),
        meta={"encoder_chunk": int(chunk), "dtype": str(memory.dtype).removeprefix("torch.")})

