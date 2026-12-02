"""A store of translated documents for ``vllm serve``: the producer writes, the vLLM connector
reads (``vllm_connector.TranslatedKVConnector`` with ``kv_connector_extra_config["store"]``).

    <store>/<key>/meta.json        the target model and translator, the prompt token ids the
                                   K/V covers, the K/V geometry and dtype
    <store>/<key>/kv.safetensors   "layers.<i>": [2, kv_heads, tokens, head_dim], post-RoPE K and V

``write_document(store, encoded)`` publishes ``encode()``'s full-attention prefix and returns its
key. It writes a temporary directory, fsyncs it and renames it into place, so a reader sees a
whole document or none. Each publish gets a fresh ``id`` (in meta.json and the safetensors
header): a reader that checked one publish never loads another under the same key. Nothing here
deletes documents. A writer killed mid-write leaves a ``.<key>.*`` directory behind: delete those
while no writer runs. Files are 0644 in 0755 directories, so a server running as another user
can read them; restrict the store directory itself if the token ids are private.

The reading half (``open_kv``, ``check_layer``, ``layer_ranges``, ``StagedReader``) lets each
tensor-parallel rank read only its own KV heads, through a few reusable pinned buffers.
"""

from __future__ import annotations

import errno
import json
import math
import os
import re
import shutil
import tempfile
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import torch

FORMAT = "speculative-encoding-document/1"
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
SAFETENSORS_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
# One path component: lowercase (no case-insensitive collisions), no leading dot, no ":" (a
# request's cache_salt is the key, optionally followed by ":" and anything).
KEY = re.compile(r"[0-9a-z][0-9a-z_.-]{0,127}")
MAX_META_BYTES = 64 << 20


@dataclass(frozen=True)
class Document:
    """A published document's ``meta.json``."""

    key: str
    id: str  # this publish (a key deleted and published again gets a new one)
    prompt_token_ids: tuple[int, ...]
    model: str  # the target model's Hugging Face id
    revision: str | None  # its commit (None: unknown, e.g. a model loaded from a local folder)
    num_layers: int
    num_kv_heads: int
    head_size: int
    dtype: torch.dtype
    source: str | None = None
    translator: dict = field(default_factory=dict)  # revision, source_fingerprint

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids)


def write_document(store, encoded, *, key: str | None = None, fsync: bool = True) -> str:
    """Publish ``encoded`` (an ``api.Encoded``, e.g. ``encoder.encode(text).full``) into the
    ``store`` directory and return its key: a request names it in
    ``kv_transfer_params={"document": key}``.

    The K/V is ``encoded.prefix`` (``[layers, 2, tokens, kv_heads, head_dim]``, on any device;
    hybrid targets' prefixes are not supported yet) for ``encoded.prefix_ids``; meta.json
    records the target model (``encoded.engine``'s model and revision) and the translator
    (``encoded.meta["translator"]``). ``key``: default a fresh random one. ``fsync=False``
    skips the fsyncs (a store on tmpfs, or one emptied at boot).

    Raises:
        FileExistsError: ``key`` is already published.
        ValueError: the prefix or ``key`` cannot be stored.
    """

    prefix = encoded.prefix
    if not torch.is_tensor(prefix):
        raise ValueError(f"{encoded.target}: hybrid (sliding-window / gated-delta) prefixes are "
                         "not supported by the document store yet")
    if prefix.ndim != 5 or prefix.shape[1] != 2:
        raise ValueError(f"prefix of shape {tuple(prefix.shape)}, expected "
                         "[layers, 2, tokens, kv_heads, head_dim]")
    num_layers, _, num_tokens, num_kv_heads, head_size = prefix.shape
    dtype = str(prefix.dtype).removeprefix("torch.")
    if dtype not in DTYPES or not num_layers or not num_tokens:
        raise ValueError(f"cannot store a {dtype} prefix of shape {tuple(prefix.shape)}")
    if num_tokens != len(encoded.prefix_ids):
        raise ValueError(f"prefix holds {num_tokens} tokens, prefix_ids {len(encoded.prefix_ids)}")
    model = encoded.engine.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("encoded.engine has no target model id")
    key = uuid.uuid4().hex if key is None else key
    if not isinstance(key, str) or not KEY.fullmatch(key):
        raise ValueError(f"invalid document key {key!r}: lowercase letters, digits, '_', '.', "
                         "'-', at most 128, not starting with '.'")
    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    final = store / key
    if final.exists():
        raise FileExistsError(f"{final} exists: publish a changed document under a new key")
    document_id = uuid.uuid4().hex
    meta = {
        "format": FORMAT, "id": document_id,
        "target": {"model": model, "revision": encoded.engine.get("revision")},
        "source": encoded.meta.get("source"),
        "translator": encoded.meta.get("translator") or {},
        "prompt_token_ids": [int(token) for token in encoded.prefix_ids],
        "num_layers": num_layers, "num_kv_heads": num_kv_heads, "head_size": head_size,
        "dtype": dtype,
    }
    tmp = Path(tempfile.mkdtemp(dir=store, prefix=f".{key}."))
    try:
        _write_kv(tmp / "kv.safetensors", prefix, document_id, fsync)
        with open(tmp / "meta.json", "w", encoding="utf-8") as handle:
            json.dump(meta, handle)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        # mkdtemp makes 0700: a server running as another user must read the document.
        for path, mode in ((tmp / "kv.safetensors", 0o644), (tmp / "meta.json", 0o644),
                           (tmp, 0o755)):
            os.chmod(path, mode)
        if fsync:
            _fsync_dir(tmp)
        try:
            os.rename(tmp, final)  # fails, rather than replaces, if another writer won
        except OSError as error:
            if error.errno in (errno.EEXIST, errno.ENOTEMPTY):
                raise FileExistsError(f"{final} was published by another writer") from error
            raise
        if fsync:
            _fsync_dir(store)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return key


def _write_kv(path: Path, prefix: torch.Tensor, document_id: str, fsync: bool) -> None:
    """``prefix`` as a safetensors file, head-major per layer, one layer in host memory at a
    time (a 64k-token Qwen3-14B prefix is 10 GiB)."""

    num_layers, _, num_tokens, num_kv_heads, head_size = prefix.shape
    shape = [2, num_kv_heads, num_tokens, head_size]
    nbytes = math.prod(shape) * prefix.element_size()
    name = {value: key for key, value in SAFETENSORS_DTYPES.items()}[prefix.dtype]
    header = {f"layers.{index}": {"dtype": name, "shape": shape,
                                  "data_offsets": [index * nbytes, (index + 1) * nbytes]}
              for index in range(num_layers)}
    header["__metadata__"] = {"format": FORMAT, "id": document_id}
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as handle:
        handle.write(len(raw).to_bytes(8, "little"))
        handle.write(raw)
        for index in range(num_layers):
            layer = prefix[index].permute(0, 2, 1, 3).contiguous().cpu()
            handle.write(layer.view(torch.uint8).numpy().data)
        handle.flush()
        if fsync:
            os.fsync(handle.fileno())


def _fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def read_document(store, key: str) -> Document:
    """A published document's metadata.

    Raises:
        FileNotFoundError: no document ``key`` in ``store``.
        OSError: it could not be read.
        ValueError: ``key`` or its meta.json is not valid.
    """

    if not isinstance(key, str) or not KEY.fullmatch(key):
        raise ValueError(f"invalid document key {key!r}")
    folder = Path(store) / key
    with open(folder / "meta.json", encoding="utf-8") as handle:
        if os.fstat(handle.fileno()).st_size > MAX_META_BYTES:
            raise ValueError(f"{folder / 'meta.json'} is larger than {MAX_META_BYTES} bytes")
        meta = json.load(handle)
    if not (folder / "kv.safetensors").is_file():
        raise FileNotFoundError(folder / "kv.safetensors")

    def count(name, value):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{folder / 'meta.json'}: {name} {value!r} is not a positive int")
        return value

    if not isinstance(meta, dict) or meta.get("format") != FORMAT or not isinstance(
            meta.get("id"), str) or not meta["id"]:
        raise ValueError(f"{folder / 'meta.json'}: not a {FORMAT} document")
    target, ids = meta.get("target"), meta.get("prompt_token_ids")
    if not isinstance(target, dict) or not isinstance(target.get("model"), str) or not (
            target.get("revision") is None or isinstance(target["revision"], str)):
        raise ValueError(f"{folder / 'meta.json'}: target {target!r} has no model id")
    if not isinstance(ids, list) or not ids or any(
            type(token) is not int or token < 0 for token in ids):
        raise ValueError(f"{folder / 'meta.json'}: prompt_token_ids must be a list of ints")
    if meta.get("dtype") not in DTYPES:
        raise ValueError(f"{folder / 'meta.json'}: dtype {meta.get('dtype')!r}")
    return Document(
        key=key, id=meta["id"], prompt_token_ids=tuple(ids), model=target["model"],
        revision=target.get("revision"), num_layers=count("num_layers", meta.get("num_layers")),
        num_kv_heads=count("num_kv_heads", meta.get("num_kv_heads")),
        head_size=count("head_size", meta.get("head_size")), dtype=DTYPES[meta["dtype"]],
        source=meta.get("source"), translator=meta.get("translator") or {})


# ---- Reading one rank's heads ------------------------------------------------------------------

def open_kv(store, key: str) -> tuple[int, int, dict]:
    """``(fd, data_start, header)`` of a document's kv.safetensors (close ``fd``)."""

    if not isinstance(key, str) or not KEY.fullmatch(key):
        raise ValueError(f"invalid document key {key!r}")
    descriptor = os.open(Path(store) / key / "kv.safetensors", os.O_RDONLY)
    try:
        size = int.from_bytes(os.pread(descriptor, 8, 0), "little")
        if not 0 < size <= 100 << 20:
            raise ValueError(f"{key}: safetensors header of {size} bytes")
        raw = os.pread(descriptor, size, 8)
        if len(raw) != size:
            raise EOFError(f"{key}: truncated safetensors header")
        header = json.loads(raw)
        if not isinstance(header, dict):
            raise ValueError(f"{key}: safetensors header is not an object")
        return descriptor, 8 + size, header
    except BaseException:
        os.close(descriptor)
        raise


def check_layer(entry, shape: list[int], dtype: torch.dtype) -> None:
    """Check that a safetensors entry holds ``shape`` (``[2, kv_heads, tokens, head_dim]``) of
    ``dtype`` in exactly that many bytes.

    Raises:
        ValueError: it does not.
    """

    if not isinstance(entry, dict) or SAFETENSORS_DTYPES.get(entry.get("dtype")) != dtype or (
            entry.get("shape") != shape):
        got = (entry.get("dtype"), entry.get("shape")) if isinstance(entry, dict) else entry
        raise ValueError(f"layer is {got}, expected {dtype} {shape}")
    offsets = entry.get("data_offsets")
    if not (isinstance(offsets, list) and len(offsets) == 2
            and all(type(value) is int and value >= 0 for value in offsets)):
        raise ValueError(f"layer data_offsets {offsets!r}")
    if offsets[1] - offsets[0] != math.prod(shape) * dtype.itemsize:
        raise ValueError(f"layer holds {offsets[1] - offsets[0]} bytes, expected {shape}")


def local_kv_heads(num_kv_heads: int, local_heads: int, rank: int, world: int) -> range:
    """The KV heads tensor-parallel rank ``rank`` of ``world`` holds: split across ranks, or
    replicated when there are fewer heads than ranks (vLLM's ``rank // (world / heads)``)."""

    first = rank * num_kv_heads // world
    return range(first, first + local_heads)


def layer_ranges(entry, data_start: int, heads: range, start: int, end: int):
    """Byte ranges ``(offset, length)`` of ``heads``' K and V for tokens ``[start, end)`` of one
    checked layer entry ``[2, kv_heads, tokens, head_dim]``."""

    _, num_kv_heads, num_tokens, head_size = entry["shape"]
    row = head_size * SAFETENSORS_DTYPES[entry["dtype"]].itemsize
    base = data_start + entry["data_offsets"][0]
    return [(base + ((kv * num_kv_heads + head) * num_tokens + start) * row, (end - start) * row)
            for kv in (0, 1) for head in heads]


def split_ranges(ranges, chunk_bytes: int) -> list[list[tuple[int, int]]]:
    """``ranges`` merged where adjacent, cut into pieces of at most ``chunk_bytes``."""

    merged: list[tuple[int, int]] = []
    for offset, length in ranges:
        if merged and sum(merged[-1]) == offset:
            merged[-1] = (merged[-1][0], merged[-1][1] + length)
        else:
            merged.append((offset, length))
    pieces: list[list[tuple[int, int]]] = [[]]
    room = chunk_bytes
    for offset, length in merged:
        while length:
            if room == 0:
                pieces.append([])
                room = chunk_bytes
            take = min(length, room)
            pieces[-1].append((offset, take))
            offset, length, room = offset + take, length - take, room - take
    return pieces


class StagedReader:
    """Fills ``depth`` reusable host buffers (pinned when CUDA is available) from a file on
    threads, ahead of the host-to-device copies that empty them."""

    def __init__(self, chunk_bytes: int = 32 << 20, depth: int = 4):
        self.chunk_bytes, self._depth = int(chunk_bytes), int(depth)
        self._pool = ThreadPoolExecutor(self._depth, thread_name_prefix="se-read")
        self._pin = torch.cuda.is_available()
        # Free buffers, each with the event of the last copy queued out of it.
        self._free: list[tuple[torch.Tensor, torch.cuda.Event | None]] = []

    def _allocate(self) -> None:
        # Also replaces buffers a failed read left in flight.
        while len(self._free) < self._depth:
            buffer = torch.empty(self.chunk_bytes, dtype=torch.uint8, pin_memory=self._pin)
            self._free.append((buffer, None))

    @staticmethod
    def _fill(descriptor: int, ranges, buffer: torch.Tensor, copied) -> torch.Tensor:
        if copied is not None:
            copied.synchronize()  # the last copy out of this buffer is done
        view, position = buffer.numpy(), 0
        for offset, length in ranges:
            done = 0
            while done < length:
                read = os.preadv(descriptor, [view[position + done:position + length]],
                                 offset + done)
                if read == 0:
                    raise EOFError(f"short read at offset {offset + done}")
                done += read
            position += length
        return buffer[:position]

    def read(self, descriptor: int, pieces):
        """Yields ``(buffer, bytes)`` per piece (at most ``chunk_bytes``), in order. Pass each
        buffer to ``release`` right after queueing the copy out of it."""

        self._allocate()
        remaining = iter(pieces)
        pending: deque = deque()

        def submit():
            ranges = next(remaining, None)
            if ranges is not None:
                buffer, copied = self._free.pop()
                pending.append((buffer, self._pool.submit(
                    self._fill, descriptor, ranges, buffer, copied)))

        try:
            for _ in range(self._depth):
                submit()
            while pending:
                buffer, future = pending[0]
                piece = future.result()  # a failed read stays pending: its buffer is kept
                pending.popleft()
                yield buffer, piece
                submit()
        finally:
            # Stopped early (a failed read or copy): let the queued reads finish, so the caller
            # can close the file, and keep their buffers (no copy was queued out of them).
            while pending:
                buffer, future = pending.popleft()
                if not future.cancel():
                    future.exception()
                self._free.append((buffer, None))

    def release(self, buffer: torch.Tensor) -> None:
        copied = None
        if self._pin:
            copied = torch.cuda.Event()
            copied.record()
        self._free.append((buffer, copied))
