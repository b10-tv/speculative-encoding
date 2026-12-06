"""vLLM KV connectors: inject a translated or compressed prefix into a request's KV blocks
(``TranslatedKVConnector``, ``HybridKVConnector``), serve published documents to ``vllm serve``
(``TranslatedKVConnector`` with a document store), and reuse one document across models
(``FirstHitMultiConnector``, a prototype)."""

from __future__ import annotations

import inspect
import logging
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata)
from speculative_encoding import settings
from speculative_encoding.encode import prefix_tokens
from speculative_encoding.serving import documents
import hashlib
import threading
import time
import unicodedata
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable


# ---- Translated-prefix connector ---------------------------------------------------------------
# vLLM KV connectors that inject a translated (or compressed) prefix into a request's paged KV
# blocks.
#
# ``TranslatedKVConnector`` (full-attention targets) and ``HybridKVConnector`` (sliding-window and
# gated-delta targets, with vLLM's hybrid KV cache manager) implement vLLM 0.24's v1 KV-connector
# interface like the reference ``ExampleConnector``, except that the prefix is held in ``STORE``
# (keyed by name) instead of a file per layer, and any prefix length works. vLLM loads this module
# by name (``kv_connector_module_path``), so producers must put prefixes into this module's
# ``STORE``, not a copy. Run vLLM with ``VLLM_ENABLE_V1_MULTIPROCESSING=0`` so the connector's
# worker side shares the process; with tensor parallelism > 1 each worker loads the prefix from
# ``settings.vllm_export_dir`` and keeps its own KV heads.
#
# ``vllm serve`` (or any multiprocess engine) has no ``STORE`` it can see: there the connector
# serves documents a producer published into a store directory (``documents.write_document``,
# ``kv_connector_extra_config={"store": <dir>}``). The scheduler and every worker read the store
# themselves; each tensor-parallel rank reads only its own KV heads.

# A child of vLLM's logger, so vLLM's handler shows and formats these lines.
logger = logging.getLogger(f"vllm.{__name__}")

# Injected prefixes by name: [layers, 2, tokens, kv_heads, head_dim] or a HybridWriter dict.
STORE: dict[str, torch.Tensor] = {}


@dataclass
class InjectMetadata(KVConnectorMetadata):
    # (STORE name, first token to load, prefix tokens, block ids per KV cache group)
    loads: list = field(default_factory=list)
    # (STORE name, tokens, block ids per group): parity reads vLLM's own cache back
    captures: list = field(default_factory=list)
    # (document key, its publish id, first token to load, end token, document tokens, dtype name,
    # block ids per group): loads from the document store
    documents: list = field(default_factory=list)


def _layer(name):
    return int(re.search(r"layers\.(\d+)\.", name).group(1))


class TranslatedKVConnector(KVConnectorBase_V1):
    """A request with ``kv_transfer_params={"inject": name, "tokens": n}`` takes its first n
    tokens' K/V from ``STORE[name]``.

    ``STORE[name]`` is either one tensor ``[layers, 2, tokens, kv_heads, head_dim]`` (every layer
    plain full attention) or a ``translate.HybridWriter`` dict (per layer K/V of the last n
    tokens, gated-delta states), written into each layer's own KV cache group
    (``HybridKVConnector``: vLLM's hybrid allocator). A request with ``{"capture": name}`` gets
    its prompt's cache copied back into ``STORE[name]`` (same dict) after its forward pass.

    With ``kv_connector_extra_config["store"]`` (a directory the scheduler and every worker can
    read), a request with ``kv_transfer_params={"document": key}`` instead loads its prompt's
    first tokens from that published document, and ``inject`` / ``capture`` are ignored. It
    loads only when the document was published for this model (Hugging Face id and revision,
    layers, KV heads, head size), the prompt starts with the document's token ids, and the
    request's ``cache_salt`` is the key (or the key, ":" and anything: vLLM caches the loaded
    blocks under the prompt's tokens and salt, so they serve only requests for that document).
    Otherwise the request is prefilled; the first mismatch of each kind is logged. ``model`` /
    ``revision``: the identity documents must carry (default: the served model and the commit
    vLLM loaded). Full-attention models with one KV cache group only.
    """

    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        self._block_size = vllm_config.cache_config.block_size
        self._pending, self._captures, self._caches = {}, {}, {}
        self._failed_blocks: set[int] = set()
        # Attention layers by layer index: their backend writes injected K/V (_write_kv).
        self._static = vllm_config.compilation_config.static_forward_context
        self._layer_names = {}
        # Layer -> KV cache group and each group's block size (one group unless hybrid).
        self._group, self._group_block_size = {}, {}
        groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
        for group_index, group in enumerate(groups):
            # vLLM <= 0.24: one kv_cache_spec per group; newer: the group's own block_size.
            block_size = getattr(group, "block_size", None)
            if block_size is None:
                block_size = group.kv_cache_spec.block_size
            self._group_block_size[group_index] = int(block_size)
            for name in group.layer_names:
                self._group[_layer(name)] = group_index
        transfer = getattr(vllm_config, "kv_transfer_config", None)
        extra = dict(getattr(transfer, "kv_connector_extra_config", None) or {})
        self._store = Path(extra["store"]) if extra.get("store") else None
        if self._store is not None:
            self._init_store(vllm_config, groups, extra)

    def _init_store(self, vllm_config, groups, extra):
        if len(groups) != 1 or not _keeps_every_token(groups[0]):
            raise ValueError(
                "serving documents (kv_connector_extra_config['store']) needs a model whose "
                "layers are all full attention in one KV cache group; this one has "
                f"{len(groups)} group(s)")
        speculative = getattr(vllm_config, "speculative_config", None)
        if speculative is not None and speculative.method not in ("ngram", "ngram_gpu", "suffix"):
            raise ValueError(
                "documents hold the target model's K/V only: speculative decoding with a draft "
                f"model ({speculative.method}) is not supported (ngram and suffix are)")
        parallel = getattr(vllm_config, "parallel_config", None)
        if any(getattr(parallel, name, 1) > 1 for name in (
                "decode_context_parallel_size", "prefill_context_parallel_size")):
            raise ValueError("serving documents does not support context parallelism (each rank "
                             "would need its share of the tokens, not all of them)")
        model_config = vllm_config.model_config
        self._served = served_model(model_config, extra)
        self._num_layers = model_config.get_total_num_hidden_layers()
        self._num_kv_heads = model_config.get_total_num_kv_heads()
        self._head_size = model_config.get_head_size()
        # Scheduler side: published documents by key (most recent last, with their meta.json's
        # stat, so a key published again is read again), each request's match.
        self._documents: OrderedDict[str, tuple] = OrderedDict()
        self._matches: dict[str, documents.Document | None] = {}
        self._warned: set[str] = set()
        # Worker side.
        self._reader: documents.StagedReader | None = None
        logger.info("serving documents from %s for %s@%s", self._store, *self._served)

    # Scheduler side.
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        params = request.kv_transfer_params or {}
        if self._store is not None:
            document = self._match(request)
            if document is None:
                return 0, False
            return max(0, self._document_tokens(request, document) - num_computed_tokens), False
        if "inject" not in params:
            return 0, False
        return max(0, int(params["tokens"]) - num_computed_tokens), False

    def _skip(self, kind, message, *args):
        # Clients choose document keys: warn once per kind of problem, never per key.
        log = logger.debug if kind in self._warned else logger.warning
        self._warned.add(kind)
        log(message + "; prefilling the request", *args)

    def _document(self, key):
        """The published document ``key`` if it was published for this model, else None."""

        signature = None
        if documents.KEY.fullmatch(key):
            try:
                stat = os.stat(self._store / key / "meta.json")
                signature = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            except OSError:
                pass
        cached = self._documents.get(key)
        if cached is not None and signature is not None and cached[1] == signature:
            self._documents.move_to_end(key)
            return cached[0]
        self._documents.pop(key, None)
        try:
            document = documents.read_document(self._store, key)
        except FileNotFoundError:
            self._skip("missing", "document %r is not in %s", key, self._store)
            return None
        except Exception as error:  # noqa: BLE001 - store contents are untrusted
            self._skip("invalid", "document %r is not readable: %s", key, error)
            return None
        model, revision = self._served
        # An unknown revision identifies only a model loaded from a local folder.
        if (document.model, document.revision) != self._served or (
                revision is None and not os.path.isabs(model)):
            self._skip("model", "document %r was published for %s@%s; this server runs %s@%s",
                       key, document.model, document.revision, model, revision)
            return None
        geometry = (self._num_layers, self._num_kv_heads, self._head_size)
        if (document.num_layers, document.num_kv_heads, document.head_size) != geometry:
            self._skip("geometry", "document %r has %d layers x %d KV heads x %d; this model "
                       "has %d x %d x %d", key, document.num_layers, document.num_kv_heads,
                       document.head_size, *geometry)
            return None
        self._documents[key] = (document, signature)
        if len(self._documents) > 1024:
            self._documents.popitem(last=False)
        return document

    def _match(self, request):
        """The document ``request`` loads (None: prefill it), decided once per request."""

        if request.request_id in self._matches:
            return self._matches[request.request_id]
        params = request.kv_transfer_params or {}
        key, document = params.get("document"), None
        if "inject" in params or "capture" in params:
            self._skip("inject", "request %s: with a document store only {'document': key} "
                       "loads (inject and capture need the in-process STORE)", request.request_id)
        elif key is not None and not isinstance(key, str):
            self._skip("invalid", "request %s: document key %r is not a string",
                       request.request_id, key)
        elif key is not None:
            found = self._document(key)
            prompt = request.prompt_token_ids or []
            if found is None:
                pass
            elif tuple(prompt[:found.num_tokens]) != found.prompt_token_ids:
                self._skip("prefix", "request %s names document %r but its prompt does not "
                           "start with the document's %d tokens", request.request_id, key,
                           found.num_tokens)
            elif not (request.cache_salt == key
                      or str(request.cache_salt or "").startswith(key + ":")):
                self._skip("salt", "request %s names document %r but its cache_salt is not the "
                           "key (or the key + ':' + anything): vLLM caches the loaded blocks "
                           "under the prompt's tokens and salt", request.request_id, key)
            else:
                document = found
        self._matches[request.request_id] = document
        return document

    @staticmethod
    def _document_tokens(request, document):
        # vLLM computes at least the last prompt token itself (its logits).
        return min(document.num_tokens, request.num_prompt_tokens - 1)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        params = request.kv_transfer_params or {}
        if self._store is not None:
            if num_external_tokens > 0:
                document = self._matches[request.request_id]
                end = self._document_tokens(request, document)
                self._pending[request.request_id] = {
                    "document": document.key, "id": document.id,
                    "start": end - num_external_tokens,
                    "tokens": end, "num_tokens": document.num_tokens,
                    "dtype": str(document.dtype).removeprefix("torch.")}
            return
        if num_external_tokens > 0:
            # Tokens before ``start`` came from vLLM's own prefix cache: not reloaded.
            start = int(params["tokens"]) - num_external_tokens
            self._pending[request.request_id] = {**params, "start": start}
        if "capture" in params:
            self._captures[request.request_id] = params["capture"]

    def build_connector_meta(self, scheduler_output):
        meta = InjectMetadata()
        for request in scheduler_output.scheduled_new_reqs:
            block_ids = tuple(list(ids) for ids in request.block_ids)
            params = self._pending.pop(request.req_id, None)
            if params is not None:
                self._queue_load(meta, params, block_ids)
            name = self._captures.pop(request.req_id, None)
            if name is not None:
                tokens = len(request.prompt_token_ids)
                scheduled = scheduler_output.num_scheduled_tokens[request.req_id]
                assert scheduled == tokens, "capture needs a one-step prefill"
                meta.captures.append((name, tokens, block_ids))
        self._resumed_loads(scheduler_output, meta)
        assert not self._pending, f"injected requests not scheduled: {list(self._pending)}"
        return meta

    def _resumed_loads(self, scheduler_output, meta):
        """Loads for preempted requests resumed this step. vLLM <= 0.24 (V1 model runner)
        lists them in ``scheduled_cached_reqs`` with their whole block table in
        ``new_block_ids``; their blocks were freed, so the prefix is injected again. Newer vLLM
        re-sends them as new requests (handled above)."""

        cached = scheduler_output.scheduled_cached_reqs
        resumed = getattr(cached, "resumed_req_ids", None) or ()
        for index, req_id in enumerate(cached.req_ids):
            if req_id not in resumed or req_id not in self._pending:
                continue
            params = self._pending.pop(req_id)
            block_ids = tuple(list(ids) for ids in cached.new_block_ids[index])
            self._queue_load(meta, params, block_ids)

    @staticmethod
    def _queue_load(meta, params, block_ids):
        start, tokens = int(params.get("start", 0)), int(params["tokens"])
        if "document" in params:
            meta.documents.append((params["document"], params["id"], start, tokens,
                                   params["num_tokens"], params["dtype"], block_ids))
        else:
            meta.loads.append((params["inject"], start, tokens, block_ids))

    def request_finished(self, request, block_ids):
        if self._store is not None:
            self._matches.pop(request.request_id, None)
        return False, None

    # Worker side.
    def register_kv_caches(self, kv_caches):
        for name, cache in kv_caches.items():
            layer = _layer(name)
            self._layer_names[layer] = name
            if isinstance(cache, (list, tuple)) or self._is_state_layer(name):
                # Gated-delta: [conv state, recurrent state, ...] (_states). Newer vLLM registers
                # the layer's raw state pages and binds the per-state views to the layer.
                self._caches[layer] = list(cache) if isinstance(cache, (list, tuple)) else None
                continue
            # vLLM <= 0.24 [blocks, 2, block_size, kv_heads, head_dim]; newer vLLM a logical
            # [blocks, kv_heads, block_size, 2 * head_dim] view (KVCacheLayout). Writes go through
            # the attention backend (_write_kv), reads for parity through _read_kv. Dimension 2
            # is the kernel block size in both: the hybrid allocator may split each of its blocks
            # into kernel blocks.
            group = self._group.get(layer, 0)
            block_size = self._group_block_size.get(group, self._block_size)
            shape = (name, tuple(cache.shape), block_size)
            assert cache.ndim in (4, 5), shape
            assert block_size % cache.shape[2] == 0, shape
            impl = self._static[name].impl
            if not self._writes_cache(impl):
                inner = getattr(impl, "general_impl", None)
                what = type(impl).__name__
                if inner is not None:
                    what += f" (general_impl {type(inner).__name__})"
                raise NotImplementedError(
                    f"{name}: injecting K/V needs an attention backend with "
                    f"do_kv_cache_update(layer, key, value, kv_cache, slot_mapping); "
                    f"{what} has none (MLA backends are not supported)")
            self._caches[layer] = cache

    @staticmethod
    def _writes_cache(impl):
        """Whether ``impl`` has ``do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)``.
        vLLM main's composite backends (``TRITON_FLASH_ATTN``, ``TRITON_FLASHINFER``) take
        ``(*args, **kwargs)`` and forward the write to ``general_impl``, so that impl's signature
        is checked; ``_write_kv`` still calls ``impl``, as vLLM does."""

        def takes_layer_key(candidate):
            update = getattr(candidate, "do_kv_cache_update", None)
            return update is not None and (
                list(inspect.signature(update).parameters)[:2] == ["layer", "key"])

        if takes_layer_key(impl):
            return True
        return hasattr(impl, "do_kv_cache_update") and takes_layer_key(
            getattr(impl, "general_impl", None))

    def _is_state_layer(self, name):
        return isinstance(getattr(self._static.get(name), "kv_cache", None), (list, tuple))

    def _states(self, layer):
        """A gated-delta layer's conv and recurrent state views, as the layer itself reads
        them."""

        states = self._caches[layer]
        name = self._layer_names[layer]
        if self._is_state_layer(name):
            states = self._static[name].kv_cache
        return states[0], states[1]

    def _write_kv(self, layer, kv, slots):
        """Write ``kv`` [2, tokens, kv_heads, head_dim] to cache ``slots`` (kernel block *
        kernel block size + offset) with the attention backend's own cache writer: any KV
        cache layout, and FP8 caches quantized with the layer's k/v scales."""

        name = self._layer_names[layer]
        attention = self._static[name]
        expected = (attention.num_kv_heads, attention.head_size)
        if tuple(kv.shape[2:]) != expected:
            raise ValueError(f"{name}: K/V of {tuple(kv.shape[2:])} heads x head_dim, the layer "
                             f"holds {expected}")
        dtype = self._vllm_config.model_config.dtype
        keys, values = (part.to(dtype).contiguous() for part in kv)
        attention.impl.do_kv_cache_update(attention, keys, values, self._caches[layer], slots)

    @staticmethod
    def _read_kv(cache, blocks, offsets):
        """K/V ``[2, tokens, kv_heads, head_dim]`` at (kernel block, offset) pairs."""

        if cache.ndim == 5 and cache.shape[1] == 2:  # [blocks, 2, block_size, heads, dim]
            return cache[blocks, :, offsets].transpose(0, 1)
        rows = cache[blocks, :, offsets]  # [blocks, heads, block_size, 2 * dim] -> [T, H, 2D]
        return torch.stack(rows.chunk(2, dim=-1))

    def _slots(self, layer, block_ids, first, stop, device):
        """Token positions ``[first, stop)`` held in real blocks of ``layer``'s group (a
        sliding-window group's blocks before the window are vLLM's null block 0), their
        (kernel block, offset) in its cache and their cache slots."""

        group = self._group.get(layer, 0)
        size = self._group_block_size.get(group, self._block_size)
        kernel = self._caches[layer].shape[2]
        positions = torch.arange(first, stop, device=device)
        blocks = torch.tensor(block_ids[group], device=device)[positions // size]
        real = blocks != 0
        positions, blocks = positions[real], blocks[real]
        kernel_blocks = blocks * (size // kernel) + (positions % size) // kernel
        offsets = positions % kernel
        return positions, kernel_blocks, offsets, kernel_blocks * kernel + offsets

    def start_load_kv(self, forward_context, **kwargs):
        tensors = [cache for cache in self._caches.values() if torch.is_tensor(cache)]
        for name, start, tokens, block_ids in self._get_connector_metadata().loads:
            device = tensors[0].device
            if name not in STORE:  # a tensor-parallel worker: load its own heads of the export
                from vllm.distributed.parallel_state import (
                    get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size)

                rank = get_tensor_model_parallel_rank()
                size = get_tensor_model_parallel_world_size()
                export_dir = settings.current().vllm_export_dir
                if export_dir is None:
                    raise RuntimeError(
                        f"{name!r} is not in this worker's STORE: with tensor_parallel_size > 1 "
                        "each worker loads <settings.vllm_export_dir>/<name>.pt, and that "
                        "setting (environment variable PMT_VLLM_EXPORT_DIR) is unset")
                prefix = torch.load(Path(export_dir) / f"{name}.pt")
                heads = prefix.shape[3] // size
                STORE.clear()  # one row at a time per worker
                own = prefix[:, :, :, rank * heads : (rank + 1) * heads]
                STORE[name] = own.contiguous().to(device)
            prefix = STORE[name]  # on the GPU, or on the CPU (copied one layer at a time)
            slots_by_key = {}

            def slots_for(layer, first):
                """Positions and slots of [first, tokens) in layer's group, once per group."""

                key = (self._group.get(layer, 0), self._caches[layer].shape[2], first)
                if key not in slots_by_key:
                    positions, _, _, slots = self._slots(layer, block_ids, first, tokens, device)
                    slots_by_key[key] = positions, slots, len(positions) == tokens - first
                return slots_by_key[key]

            if torch.is_tensor(prefix):
                for layer in self._caches:
                    positions, slots, whole = slots_for(layer, start)
                    kv = prefix[layer, :, start:tokens].to(device, non_blocking=True)
                    self._write_kv(layer, kv if whole else kv[:, positions - start], slots)
                continue
            assert prefix["tokens"] == tokens, (name, prefix["tokens"], tokens)
            for layer, cache in self._caches.items():
                if layer in prefix["kv"]:
                    held = prefix["kv_first"][layer]
                    first = max(start, held)
                    positions, slots, whole = slots_for(layer, first)
                    kv = prefix["kv"][layer].to(device, non_blocking=True)
                    kv = kv[:, first - held:] if whole else kv[:, positions - held]
                    self._write_kv(layer, kv, slots)
                elif layer in prefix["ssm"]:
                    # One state block per request (no prefix caching for gated-delta targets).
                    # vLLM keeps the last kernel - 1 conv inputs as (dim, state) or (state, dim)
                    # and the recurrent state as [v_heads, v_dim, k_dim].
                    conv, ssm = self._states(layer)
                    block = block_ids[self._group[layer]][0]
                    state = prefix["conv"][layer].to(device)  # HF: [conv_dim, kernel]
                    if conv.shape[1] == state.shape[0]:
                        conv[block] = state[:, state.shape[1] - conv.shape[2]:].to(conv.dtype)
                    else:
                        state = state[:, state.shape[1] - conv.shape[1]:].transpose(0, 1)
                        conv[block] = state.to(conv.dtype)
                    ssm[block] = prefix["ssm"][layer].to(device).transpose(-1, -2).to(ssm.dtype)
                else:
                    raise KeyError(f"{name}: no K/V or state for layer {layer}")
        for key, document_id, start, end, num_tokens, dtype, block_ids in (
                self._get_connector_metadata().documents):
            try:
                self._load_document(key, document_id, start, end, num_tokens,
                                    documents.DTYPES[dtype], block_ids)
            except Exception:
                # The request alone fails (or is recomputed), per kv_load_failure_policy; only
                # the blocks this load writes are reported: earlier ones may be shared hits.
                logger.exception("loading document %r failed", key)
                size = self._group_block_size.get(0, self._block_size)
                self._failed_blocks.update(block_ids[0][start // size:-(-end // size)])

    def _load_document(self, key, document_id, start, end, num_tokens, dtype, block_ids):
        """Write tokens ``[start, end)`` of the published document ``key`` into ``block_ids``:
        this rank's KV heads of every layer, read through pinned buffers and written by the
        attention backend (``_write_kv``)."""

        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size)

        descriptor, data_start, header = documents.open_kv(self._store, key)
        staged = None
        try:
            # The scheduler checked meta.json; the file must be that publish and hold exactly
            # what it says.
            if (header.get("__metadata__") or {}).get("id") != document_id:
                raise ValueError(f"{key} was published again after the scheduler checked it")
            shape = [2, self._num_kv_heads, num_tokens, self._head_size]
            names = set(header) - {"__metadata__"}
            if names != {f"layers.{index}" for index in range(self._num_layers)}:
                raise ValueError(f"{key}: kv.safetensors holds {len(names)} entries, not this "
                                 f"model's {self._num_layers} layers")
            for name in names:
                documents.check_layer(header[name], shape, dtype)
            if not self._caches:
                return
            rank = get_tensor_model_parallel_rank()
            world = get_tensor_model_parallel_world_size()
            if self._reader is None:
                self._reader = documents.StagedReader()
            plans, pieces = [], []
            for layer in self._caches:
                attention = self._static[self._layer_names[layer]]
                heads = documents.local_kv_heads(
                    self._num_kv_heads, attention.num_kv_heads, rank, world)
                ranges = documents.layer_ranges(
                    header[f"layers.{layer}"], data_start, heads, start, end)
                layer_pieces = documents.split_ranges(ranges, self._reader.chunk_bytes)
                plans.append((layer, len(heads), sum(size for _, size in ranges),
                              len(layer_pieces)))
                pieces += layer_pieces
            device = next(iter(self._caches.values())).device
            positions, _, _, slots = self._slots(plans[0][0], block_ids, start, end, device)
            if len(positions) != end - start:
                raise ValueError(f"{key}: the request's blocks do not hold every token")
            staged = self._reader.read(descriptor, pieces)
            for layer, heads, nbytes, count in plans:
                kv, position = torch.empty(nbytes, dtype=torch.uint8, device=device), 0
                for _ in range(count):
                    buffer, piece = next(staged)
                    kv[position:position + piece.numel()].copy_(piece, non_blocking=True)
                    self._reader.release(buffer)
                    position += piece.numel()
                # [2, heads, tokens, head_dim] on disk; _write_kv takes [2, tokens, heads, dim].
                kv = kv.view(dtype).view(2, heads, end - start, self._head_size)
                self._write_kv(layer, kv.transpose(1, 2), slots)
        finally:
            if staged is not None:
                staged.close()
            os.close(descriptor)

    def get_block_ids_with_load_errors(self):
        failed, self._failed_blocks = self._failed_blocks, set()
        return failed

    def wait_for_layer_load(self, layer_name):
        return

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        return

    def wait_for_save(self):
        # Parity: a request's own cache after its prefill, in the HybridWriter dict layout.
        for name, tokens, block_ids in self._get_connector_metadata().captures:
            out = {"tokens": tokens, "kv": {}, "kv_first": {}, "conv": {}, "ssm": {}}
            for layer, cache in self._caches.items():
                if torch.is_tensor(cache):
                    positions, blocks, offsets, _ = self._slots(
                        layer, block_ids, 0, tokens, cache.device)
                    out["kv"][layer] = self._read_kv(cache, blocks, offsets).clone()
                    out["kv_first"][layer] = int(positions[0])
                    continue
                conv, ssm = self._states(layer)
                block = block_ids[self._group[layer]][0]
                state = conv[block]  # HF orientation: [conv_dim, kernel - 1]
                state = state if state.shape[0] > state.shape[1] else state.transpose(0, 1)
                out["conv"][layer] = state.clone()
                out["ssm"][layer] = ssm[block].transpose(-1, -2).clone()
            STORE[name] = out


try:  # vLLM's hybrid allocator (separate block tables per attention type)
    from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA

    class HybridKVConnector(TranslatedKVConnector, SupportsHMA):
        """``TranslatedKVConnector`` with vLLM's hybrid KV cache manager left on (Gemma 3 / 4,
        Qwen 3.5 targets)."""

        def request_finished_all_groups(self, request, block_ids):
            return self.request_finished(request, block_ids)
except ImportError:  # older vLLM
    pass


def _keeps_every_token(group):
    """Whether a KV cache group is plain full attention (no MLA, sliding window or state)."""

    specs = getattr(group, "kv_cache_specs", None) or {None: group.kv_cache_spec}
    if any("MLA" in type(spec).__name__ for spec in specs.values()):
        return False
    manager = getattr(getattr(group, "manager_config", None), "manager_cls", None)
    if manager is not None:  # newer vLLM: the allocation policy names the manager
        return manager.__name__ == "FullAttentionManager"
    return all(type(spec).__name__ == "FullAttentionSpec" for spec in specs.values())


def served_model(model_config, extra=None):
    """``(Hugging Face id, revision)`` a document must have been published for to load into
    this engine: ``extra["model"]`` / ``extra["revision"]`` when given, else the served model
    and the commit vLLM loaded. A Hugging Face cache snapshot folder names both; a branch or
    tag is looked up in the Hugging Face cache (None when it is not cached)."""

    extra = extra or {}
    model = extra.get("model") or str(model_config.model)
    revision = extra.get("revision") or getattr(model_config, "revision", None)
    # vLLM main resolves the revision once: a str ("main") whose .resolved is the commit.
    revision = getattr(revision, "resolved", None) or revision
    revision = None if revision is None else str(revision)
    if "model" in extra:
        return model, revision
    snapshot = re.search(r"models--([^/]+)--([^/]+)/snapshots/([0-9a-f]{40})", model)
    if snapshot:
        return f"{snapshot[1]}/{snapshot[2]}", snapshot[3]
    if os.path.isdir(model) or (revision and re.fullmatch(r"[0-9a-f]{40}", revision)):
        return model, revision
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model, "config.json", revision=revision)
    except Exception:  # not a Hugging Face id
        cached = None
    commit = re.search(r"/snapshots/([0-9a-f]{40})/", cached) if isinstance(cached, str) else None
    return model, commit[1] if commit else revision


# ---- Cross-model connector ---------------------------------------------------------------------
# Cross-model KV reuse in vLLM: a request for target B reuses a document any source model read.
#
# Prototype (CPU-tested with a fake vLLM; not yet run on a GPU). ``REGISTRY`` holds documents by text key (``document_key``:
# tokenizers differ, text does not): per source an encoder memory, per target the header +
# document ids a request starts with and the ``STORE`` name of a translated prefix. Like
# ``vllm_connector.STORE`` it is module level, since vLLM loads this module by name.
#
# ``CrossModelKVConnector`` matches each new request's prompt against the registry on the
# scheduler side: translated KV for this target -> its tokens, injected by the parent
# ``TranslatedKVConnector``; only an encoder memory -> start the translator decode on a background
# thread and return ``None`` (vLLM asks again next step, holding no blocks for the request);
# nothing -> 0 tokens (normal prefill). Put a persistent tier (LMCache, vLLM's
# ``OffloadingConnector``) in front of it with ``FirstHitMultiConnector`` (``engine_overrides``).
# Everything runs in vLLM's process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``).

# Document tokens (after the header) hashed into the prefix index; registered prefixes shorter
# than header + ANCHOR are indexed at their own length.
ANCHOR = 32
# Seconds the scheduler sleeps each time it asks for a prefix still being decoded.
WAIT_SECONDS = 0.005


def document_key(text: str) -> str:
    """Model-independent document identity: sha256 of the NFC-normalised, stripped text
    (``prompts.chat_row`` strips)."""

    text = unicodedata.normalize("NFC", str(text).strip())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class TargetPrefix:
    ids: tuple[int, ...]  # header + document ids in the target's token space
    header_tokens: int


@dataclass
class DocumentEntry:
    key: str
    # source model -> encoder memory (the first added is used)
    memories: dict[str, Any] = field(default_factory=dict)
    prefixes: dict[str, TargetPrefix] = field(default_factory=dict)  # target -> prefix ids
    translated: dict[str, str] = field(default_factory=dict)  # target -> STORE name


@dataclass(frozen=True)
class Match:
    key: str
    tokens: int  # prompt tokens the registry can supply (header + document, or a prefix of it)
    full: bool  # the whole registered prefix (False: a partial-document match)
    state: str  # "translated", "memory" or "none" (ids known, nothing to inject)


# translate(entry, source, memory, target) -> prefix for STORE: [layers, 2, tokens, kv_heads,
# head_dim] or a HybridWriter dict, holding len(entry.prefixes[target].ids) tokens. Runs on a
# worker thread in vLLM's process.
Translate = Callable[[DocumentEntry, str, Any, str], Any]


class CrossModelRegistry:
    """Documents by text key; per target, an anchor-hash index from prompt prefixes to
    documents."""

    def __init__(self, translate: Translate | None = None, *, workers: int = 1):
        self.translate = translate
        self.documents: dict[str, DocumentEntry] = {}
        # target -> (anchor length, hash) -> keys
        self._index: dict[str, dict[tuple[int, int], list[str]]] = {}
        self._lock = threading.RLock()
        self._jobs: dict[tuple[str, str], Future] = {}
        self.errors: dict[tuple[str, str], BaseException] = {}
        self._workers = int(workers)
        self._executor: ThreadPoolExecutor | None = None

    def add_document(self, text: str | None = None, *, key: str | None = None) -> str:
        assert text is not None or key is not None, "add_document needs the text or its key"
        key = key if key is not None else document_key(text)
        with self._lock:
            self.documents.setdefault(key, DocumentEntry(key))
        return key

    def add_target_ids(self, key: str, target: str, prefix_ids, header_tokens: int) -> None:
        """The prompt prefix a request for ``target`` starts with: header ids + document ids."""

        ids = tuple(int(token) for token in prefix_ids)
        assert 0 <= int(header_tokens) < len(ids), (header_tokens, len(ids))
        with self._lock:
            entry = self.documents.setdefault(key, DocumentEntry(key))
            index = self._index.setdefault(target, {})
            old = entry.prefixes.get(target)
            if old is not None:
                anchor = self._anchor(old)
                bucket = index.get((anchor, hash(old.ids[:anchor])), [])
                if key in bucket:
                    bucket.remove(key)
            entry.prefixes[target] = TargetPrefix(ids, int(header_tokens))
            anchor = self._anchor(entry.prefixes[target])
            bucket = index.setdefault((anchor, hash(ids[:anchor])), [])
            if key not in bucket:
                bucket.append(key)

    def add_memory(self, key: str, source: str, memory: Any) -> None:
        with self._lock:
            self.documents.setdefault(key, DocumentEntry(key)).memories.setdefault(source, memory)

    def add_translated(
        self, key: str, target: str, prefix: Any, *, name: str | None = None) -> str:
        """Put an already-translated prefix into ``STORE``; returns its name."""

        name = name or f"xmodel:{key[:16]}:{target}"
        with self._lock:
            entry = self.documents.setdefault(key, DocumentEntry(key))
            if target in entry.prefixes:
                held = prefix_tokens(prefix)
                expected = len(entry.prefixes[target].ids)
                if held != expected:
                    raise ValueError(
                        f"{name}: prefix holds {held} tokens, the target ids {expected}")
            STORE[name] = prefix
            entry.translated[target] = name
            self.errors.pop((key, target), None)
        return name

    def evict(self, key: str, target: str) -> None:
        """Drop the resident translated prefix (the caller makes sure no scheduled request still
        loads it)."""

        with self._lock:
            name = self.documents[key].translated.pop(target, None)
            if name is not None:
                STORE.pop(name, None)

    @staticmethod
    def _anchor(prefix: TargetPrefix) -> int:
        return min(len(prefix.ids), prefix.header_tokens + ANCHOR)

    def match(
        self, target: str, prompt_ids, *, key: str | None = None, partial: bool = False,
    ) -> Match | None:
        """The registered prefix of ``target`` that ``prompt_ids`` starts with (the longest, when
        several do). ``partial``: also accept a prompt that shares only header + ``ANCHOR``+
        document tokens with a registered prefix; only sound when the translation of a document
        prefix is the prefix of the document's translation (causal translator, full-attention
        target)."""

        prompt = tuple(int(token) for token in prompt_ids)
        with self._lock:
            if key is not None:
                keys = [key]
            else:
                index = self._index.get(target, {})
                anchors = sorted({length for length, _ in index if length <= len(prompt)})
                keys = []
                for anchor in anchors:
                    keys += index.get((anchor, hash(prompt[:anchor])), [])
            best = None
            for candidate in keys:
                entry = self.documents.get(candidate)
                prefix = entry.prefixes.get(target) if entry is not None else None
                if prefix is None:
                    continue
                tokens, full = len(prefix.ids), True
                if prompt[:tokens] != prefix.ids:
                    if not partial:
                        continue
                    size, tokens, full = min(len(prompt), tokens), 0, False
                    while tokens < size and prompt[tokens] == prefix.ids[tokens]:
                        tokens += 1
                    if tokens < self._anchor(prefix):
                        continue
                if best is None or tokens > best.tokens:
                    if entry.translated.get(target) in STORE:
                        state = "translated"
                    else:
                        state = "memory" if entry.memories else "none"
                    best = Match(candidate, tokens, full, state)
            return best

    def ensure_translated(self, key: str, target: str) -> str | None:
        """The ``STORE`` name of ``key``'s translated prefix for ``target``, or None while a
        decode runs (started here when needed; single flight per document and target). A failed
        decode raises its error, now and on every later call, until ``add_translated``."""

        with self._lock:
            entry = self.documents[key]
            name = entry.translated.get(target)
            if name in STORE:
                return name
            job_key = (key, target)
            job = self._jobs.get(job_key)
            if job is None:
                if job_key in self.errors:
                    raise self.errors[job_key]
                if not entry.memories or self.translate is None:
                    raise LookupError(
                        f"{key[:16]}: no translated prefix for {target} and no memory or "
                        "translate function")
                source, memory = next(iter(entry.memories.items()))
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(
                        self._workers, thread_name_prefix="xmodel-translate")

                def run():
                    self.add_translated(key, target, self.translate(entry, source, memory, target))

                self._jobs[job_key] = self._executor.submit(run)
                return None
            if not job.done():
                return None
            del self._jobs[job_key]
            error = job.exception()
            if error is not None:
                self.errors[job_key] = error
                raise error
            return entry.translated[target]

    def failed(self, key: str, target: str) -> bool:
        with self._lock:
            return (key, target) in self.errors

    def wait(self) -> None:
        """Block until every running decode finished (tests, shutdown)."""

        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            job.exception()


REGISTRY = CrossModelRegistry()


def add_document_for_targets(
    text: str, tokenizers: dict, *, registry: CrossModelRegistry | None = None,
    role: str = "system") -> str:
    """Register ``text`` and, for each ``{target: tokenizer}`` (Hugging Face tokenizers,
    ``models.load_tokenizer``; not ``LLM.get_tokenizer()``, which is vLLM's own for Mistral
    models), the header + document ids a request for that target starts with: ``prompts.render`` of the same chat row
    ``SpeculativeEncoder`` encodes (the question only shapes ``after_ids``). Returns the key."""

    from speculative_encoding import prompts

    registry = registry or REGISTRY
    key = registry.add_document(text)
    row = prompts.chat_row("xmodel", key[:16], text, question="", role=role)
    for target, tokenizer in tokenizers.items():
        rendered = prompts.render(tokenizer, row)
        ids = list(rendered.header_ids) + list(rendered.doc_ids)
        registry.add_target_ids(key, target, ids, len(rendered.header_ids))
    return key


class CrossModelKVConnector(TranslatedKVConnector):
    """``TranslatedKVConnector`` that finds the prefix itself (``REGISTRY``) instead of reading
    ``"inject"`` from the request; an explicit ``kv_transfer_params={"inject": ...}`` still takes
    the parent's path.

    ``kv_connector_extra_config``: ``target`` (catalog key; default: the served model name),
    ``partial`` (accept document-prefix matches; full-attention targets only)."""

    allow_partial_matches = True

    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        transfer = getattr(vllm_config, "kv_transfer_config", None)
        extra = dict(getattr(transfer, "kv_connector_extra_config", None) or {})
        self.target = extra.get("target") or vllm_config.model_config.model
        self.partial = bool(extra.get("partial", False)) and self.allow_partial_matches
        self.registry = REGISTRY
        self._matched: dict[str, tuple[str, int]] = {}  # request id -> (STORE name, tokens)
        # Requests waiting for a background decode: their match, so the scheduler's repeated
        # asks do not re-hash a long prompt each step.
        self._waiting: dict[str, Match] = {}

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        params = request.kv_transfer_params or {}
        if "inject" in params:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        self._matched.pop(request.request_id, None)
        prompt = request.prompt_token_ids or []
        match = self._waiting.pop(request.request_id, None) or self.registry.match(
            self.target, prompt, key=params.get("xdoc"), partial=self.partial)
        if match is None or match.state == "none":
            return 0, False
        tokens = match.tokens
        if tokens >= len(prompt):
            # vLLM computes at least the last prompt token itself (its logits). A full-attention
            # prefix can be loaded short of its end; a hybrid one (sliding-window tail, gated-delta
            # state) only whole.
            if not self.allow_partial_matches:
                return 0, False
            tokens = len(prompt) - 1
        if tokens <= num_computed_tokens:  # vLLM's own prefix cache (same cache_salt) holds it
            return 0, False
        try:
            name = self.registry.ensure_translated(match.key, self.target)
        except Exception:  # the decode failed (kept in registry.errors): prefill natively
            return 0, False
        if name is None:
            # Decoding: vLLM asks again next step. The scheduler loop is tight Python; yield
            # the GIL so the decode thread can run (without this it starved: hours at 40k tokens).
            self._waiting[request.request_id] = match
            time.sleep(WAIT_SECONDS)
            return None, False
        self._matched[request.request_id] = (name, tokens)
        return tokens - num_computed_tokens, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        matched = self._matched.pop(request.request_id, None)
        if matched is None or num_external_tokens <= 0:
            super().update_state_after_alloc(request, blocks, num_external_tokens)
            return
        name, tokens = matched
        # The parent's pending load: build_connector_meta turns it into a load of [start, tokens).
        start = tokens - num_external_tokens
        self._pending[request.request_id] = {"inject": name, "tokens": tokens, "start": start}


try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA

    class HybridCrossModelKVConnector(CrossModelKVConnector, SupportsHMA):
        """Sliding-window / gated-delta targets with vLLM's hybrid KV cache manager on.
        Full-prefix matches only: a recurrent state exists for the whole document, not for a
        prefix of it."""

        allow_partial_matches = False

        def request_finished_all_groups(self, request, block_ids):
            return False, None
except ImportError:  # older vLLM
    pass


try:
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector

    class FirstHitMultiConnector(MultiConnector):
        """vLLM's ``MultiConnector`` (save to every child, load from the first with a hit) that
        stops asking at the first child reporting a hit or ``None``. Stock ``MultiConnector``
        queries every child each time, so a ``CrossModelKVConnector`` behind LMCache would start
        a decode for a prefix LMCache already holds, and its ``None`` would hide LMCache's hit."""

        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            for index, child in enumerate(self._connectors):
                tokens, load_async = child.get_num_new_matched_tokens(
                    request, num_computed_tokens)
                if tokens is None:
                    return None, False
                if tokens > 0:
                    self._requests_to_connector[request.request_id] = index
                    return tokens, load_async
            return 0, False
except ImportError:  # vLLM without MultiConnector
    pass


def engine_overrides(
    target: str, *, hybrid: bool, tier: str | None = None, partial: bool = False,
    tier_config: dict | None = None) -> dict:
    """``vllm.LLM`` keyword overrides (``vllm_engine.llm_kwargs(..., **overrides)``) serving
    ``target`` with cross-model reuse: ``kv_transfer_config`` and, when needed, the hybrid-manager
    switch.

    ``tier``: None (registry only), ``"lmcache"`` (LMCache's in-process connector; full-attention
    targets only: it keeps one KV cache group and is not ``SupportsHMA``) or ``"offload"`` (vLLM's
    CPU ``OffloadingConnector``, which works with the hybrid allocator). The tier comes first, so
    its hits win and this connector only translates what the tier does not hold."""

    from vllm.config import KVTransferConfig

    own = {
        "kv_connector": "HybridCrossModelKVConnector" if hybrid else "CrossModelKVConnector",
        "kv_connector_module_path": __name__,
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"target": target, "partial": bool(partial) and not hybrid},
    }
    if tier is None:
        return {"kv_transfer_config": KVTransferConfig(**own)}
    overrides = {}
    if tier == "lmcache":
        if hybrid:
            raise ValueError("LMCache keeps one KV cache group: use tier='offload' for hybrid")
        child = {
            "kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both",
            "kv_connector_extra_config": dict(tier_config or {})}
        # vLLM's factory special-cases the name "MultiConnector" when deciding HMA support; this
        # subclass reports SupportsHMA, so a non-HMA child needs the hybrid manager off.
        overrides["disable_hybrid_kv_cache_manager"] = True
    elif tier == "offload":
        child = {
            "kv_connector": "OffloadingConnector", "kv_role": "kv_both",
            "kv_connector_extra_config": dict(tier_config or {"cpu_bytes_to_use": 64 << 30})}
    else:
        raise ValueError(f"tier={tier!r}")
    overrides["kv_transfer_config"] = KVTransferConfig(
        kv_connector="FirstHitMultiConnector", kv_connector_module_path=__name__,
        kv_role="kv_both", kv_connector_extra_config={"connectors": [child, own]})
    return overrides

