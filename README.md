# speculative-encoding

A source LLM reads a document once; a small shared translator turns its per-layer hidden
states into a target LLM's KV cache; an optional query-aware compressor shrinks that
cache 16x / 64x / 128x; vLLM (or Hugging Face) answers from the injected cache. One
translator covers seven models (Qwen3 14B, Qwen3.5 9B, Llama 3.1 8B, Gemma 3 12B, Gemma 4
12B, Ministral 3 8B and 14B) in all 42 directions.

## Quick start

Try the whole flow on a laptop first, in seconds and with no downloads (tiny random
models and a random translator through the real API, so the answers are noise):

```bash
uv sync
uv run python examples/quickstart_cpu.py   # --device mps on Apple silicon
```

On a Linux CUDA machine, one environment holds the translator and vLLM 0.24 (Torch 2.11,
transformers 5.23). vLLM 0.24 reads two transformers symbols that 5.23 removed; a small
patch loaded at interpreter start restores them:

```bash
uv sync --extra vllm --extra fast
uv run python -m speculative_encoding.serving.transformers_compat --install
uv run python -m speculative_encoding.serving.transformers_compat --check
```

Qwen 3.5 (as source or target) also needs its linear-attention kernels (pure Triton):

```bash
uv pip install einops fla-core==0.6.0 flash-linear-attention==0.6.0
```

Without `causal-conv1d`, Transformers runs Qwen 3.5's short convolution in PyTorch: correct, a
little slower. It has no wheel for this Torch (CUDA 13); building it needs a CUDA 13 `nvcc`.

vLLM main also works (tested at `361f362033`, nightly 0.34.1rc1, Torch 2.14, with Qwen 3, Qwen 3.5
and Gemma 3 targets), without the transformers patch (its transformers range includes 5.23):

```bash
git -C <vllm checkout> checkout 361f362033
uv venv && VLLM_USE_PRECOMPILED=1 uv pip install -e <vllm checkout> --torch-backend=auto
uv pip install transformers==5.23.0 einops fla-core==0.6.0 flash-linear-attention==0.6.0
uv pip install -e . --no-deps
```

Then run the commands below with `uv run --no-sync` (a plain `uv run` syncs back to the 0.24
lock).

The released checkpoint is
[`RampPublic/speculative-encoding`](https://huggingface.co/RampPublic/speculative-encoding)
on the Hugging Face Hub: the translator (`translator/`, all seven models) and the 128x
compressor (`compressor-128x/`). `--checkpoint hf` (the CLI's default) or
`checkpoints.resolve(source, target, ratios=[128])` (Python) downloads only one pair's
files. Any local checkpoint folder works too; its format (milestone, split or export) is
detected. The translator holds every model's weights; split a local copy once so a pair
loads only its own files (about 1.5 GB in bf16):

```bash
uv run python -m speculative_encoding.cli split path/to/translator ckpt/split
```

## Run on Baseten

`run_on_baseten.py` runs the whole pipeline on one Baseten GPU: it builds the environment
from `uv.lock`, downloads the released checkpoint, encodes a document
(`examples/sample_document.txt` by default) and answers a question with vLLM; the answers are in the job's logs. It needs a Baseten secret holding a
Hugging Face token with access to the gated models (Llama 3.1, Gemma):

```bash
HF_SECRET=<secret name> uvx truss train push run_on_baseten.py --job-name speculative-encoding-demo
```

`SOURCE`, `TARGET`, `DOCUMENT`, `DOCUMENT_URL`, `QUESTION` and `COMPRESSOR` set at push time are
passed to the job (`examples/baseten_run.sh`). `COMPRESSOR=128` also answers from a 128x
cache; use it with a long document (`DOCUMENT_URL`), since 128x of the 2k-token sample is about 16 tokens.

## Command line

```bash
uv run python -m speculative_encoding.cli encode \
  --source qwen3-14b --target llama31-8b --document contract.txt \
  --question "Who signed the agreement?" --compressor 128 \
  --out encoded/ --name contract
uv run python -m speculative_encoding.cli answer --folder encoded/ --engine vllm
uv run python -m speculative_encoding.cli answer --folder encoded/ --engine hf  # no vLLM
```

`encode` writes the full translated cache and one compressed cache per question and
ratio; `answer` answers every saved item. `--help` on each command lists the options
(metric, sampling, device, chunk size).

## Python API

```python
from speculative_encoding import checkpoints
from speculative_encoding.api import SpeculativeEncoder, answer_vllm

found = checkpoints.resolve("qwen3-14b", "llama31-8b", ratios=[128])  # or a local folder
enc = SpeculativeEncoder.from_pretrained(
    found.checkpoint, source="qwen3-14b", target="llama31-8b", compressors=found.compressors)
q = enc.question("Who signed the agreement?")
doc = enc.encode(open("contract.txt").read(), questions=[q], ratios=[128])
print(enc.answer_hf(doc.full, [q])[0]["text"])  # Hugging Face, same process
doc.save("encoded/", "contract")
enc.release()                                   # free the GPU for vLLM
answers = answer_vllm("encoded/", max_model_len=40960)          # vLLM in a subprocess
```

- **Questions.** `enc.question(text, metric="free", max_tokens=1024,
  sampling={"temperature": 0.7, "top_p": 0.9, "seed": 0})` asks a free-form question
  with no MCQ scaffolding; the sampling options travel with the saved question to both
  engines. `metric="nll", answer=reference` scores a reference text instead. It returns
  a `prompts.Question` (`.to_dict()` is the saved form; every function taking questions
  accepts either); `prompts.render_question(tokenizer, text)` renders one for any
  tokenizer, e.g. a relay's first reader.
  `hf_engine.stream(...)` yields tokens as they are produced and
  `hf_engine.continue_turn(...)` continues a conversation on the cached document;
  with `stream(..., keep_cache=True)` the last event's `result` also carries the cache it
  generated with, so a relay can capture the answer's rows from it
  (`handoff.capture_rows`, see `handoff`).
- **What the compressor kept.** Compressed items carry `kept_positions` and
  `kept_char_spans` (character spans into the string you passed) in `meta`;
  `encode(..., return_scores=True)` adds the per-token selection scores and
  `doc_char_spans` (one span per scored token, to paint the whole document),
  `return_scores=k` the top `k`; `meta["timings"]` has the selection, compression and
  cache-write seconds.
- **Controls.** `enc.answer_hf(item, native=True)` answers with the target reading the
  document itself (for a compressed item, the whole document): the baseline to show next to
  the translated or compressed answer. `cli answer --native` does the same with vLLM.
- **One source, many targets.** `MultiTargetEncoder.from_pretrained(ckpt, source,
  targets=[...])` loads the translator and source once, reads each document once and
  returns `{target: EncodedDocument}`. Questions are passed as text and rendered per
  target. See `examples/fanout.py`.
- **Chains.** `SpeculativeEncoder.from_pretrained_pairs(ckpt, [(A, B), (B, C)])` returns
  `{(source, target): encoder}` over one translator and one model pool: each model is
  loaded once and stays resident (B is the first hop's target and the second's source).
- **Token-level handoff.** `enc.encode_ids(ids, source_rows=rows)` encodes source token
  ids (e.g. a model's own generation) with rows from `handoff.capture_rows`. The
  translator was trained on document-prefill rows; rows captured in other contexts are
  plumbed exactly but their translation quality is unmeasured.
- **Saved items.** `Encoded.load(folder, name)` reads back what `save` wrote
  (`EncodedDocument.save(folder, name)`'s full cache: `Encoded.load(folder, name)` too);
  `Encoded.load_folder(folder)` reads every item.
- **Prefix algebra.** `prefix_ops` concatenates separately encoded documents, extends a
  served prefix with native tokens and truncates.

## Serve with `vllm serve`

`answer_vllm` runs vLLM in one process, where the connector reads prefixes from memory. A server
(`vllm serve`, streaming, tensor parallelism) runs the engine in other processes, so publish each
document to a store directory that the server's scheduler and every worker read; each
tensor-parallel rank reads only its own KV heads:

```python
from speculative_encoding.serving.documents import write_document

doc = enc.encode(open("contract.txt").read())
key = write_document("/data/se-store", doc.full)  # full-attention targets
```

```bash
vllm serve Qwen/Qwen3-14B --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 --tensor-parallel-size 2 \
  --kv-transfer-config '{"kv_connector": "TranslatedKVConnector", "kv_role": "kv_both",
    "kv_connector_module_path": "speculative_encoding.serving.vllm_connector",
    "kv_connector_extra_config": {"store": "/data/se-store"}}'
```

A request names the document, its prompt starts with the document's tokens, and its cache salt
is the key (or the key, `:` and anything, e.g. a tenant id):

```python
q = enc.question("Who signed the agreement?")
httpx.post("http://localhost:8000/v1/completions", json={
    "model": "Qwen/Qwen3-14B", "prompt": doc.full.prefix_ids + q.after_ids, "max_tokens": 200,
    "kv_transfer_params": {"document": key}, "cache_salt": key})
```

- `meta.json` records the target model (Hugging Face id and revision), the translator (checkpoint
  revision, and the source-side fingerprint `EncodedMemory` uses), the token ids and the K/V
  geometry. The server loads a document only if it was published for the served model and revision
  (pass `--revision`), with its layers, KV heads and head size. Otherwise the request is prefilled
  and the server logs the first mismatch of each kind.
- vLLM caches loaded blocks under the prompt's tokens and salt; the salt rule keeps them away from
  natively prefilled requests and from other documents.
- A document that disappears or cannot be read after the scheduler checked it fails the request
  (vLLM's default `kv_load_failure_policy`, `"fail"`).
- The load runs inside the engine step, so every running request waits for it. Gemma and Qwen 3.5
  targets still answer in process (`answer_vllm`).

## Speed

Time to first token, native prefill vs answering from a translated cache, with the source's reading and the
translator's encoder output done ahead of time (`encode_memory`, kept on the GPU with `memory.to("cuda")`):

| 1x H200, released translator | 32k tokens | 128k tokens |
|---|---|---|
| ministral3-8b -> qwen3-14b (full attention) | 2.17 s -> 0.45 s (4.8x) | 17.9 s -> 1.82 s (9.9x) |
| qwen3-14b -> qwen3.5-9b (gated delta) | 0.92 s -> 0.72 s (1.3x) | 4.98 s -> 2.82 s (1.8x) |

Translated = translation (fastest of 5 runs) + first token with the prefix injected into vLLM. Reproduce with
`examples/benchmark_ttft.py`, or on a Baseten GPU:

```bash
HF_SECRET=<secret> ACCELERATOR=H200 SOURCE=ministral3-8b TARGET=qwen3-14b BENCHMARK="--tokens 32768,131072" \
  uvx truss train push run_on_baseten.py --job-name speculative-encoding-ttft
```

- Full-attention targets write the cache straight from each layer's frozen K/V projections, and hybrid targets
  (Gemma 3 / 4, Qwen 3.5) stream it through their attention and gated-delta layers; neither runs the target model.
  Requests with compressed caches still build the target's HF cache, which the compressors score against.
- The fast-inference defaults are the paper's timing settings (`PMT_FAST_FUSED_GLUE`, `PMT_FAST_GLUE_TUNE`,
  `PMT_FAST_TILED_ATTENTION`; set one to `0` to turn it off). Tiled attention stays off for Ministral 3 targets.
  The first call on a new length compiles and tunes, so time from the second.
- The target's header is built once per encoder, and a stored memory tokenizes the document for each target once.

## Smaller GPUs

- The source model stays on the CPU except during its prefill.
- `enc.source_rows(text)` computes the source's hidden states once (`torch.save` them);
  `encode(..., source_rows=rows)` then needs no source model.
- `enc.encode_memory(text)` returns the translator's encoder output, which depends only on
  the source and is 5-7x smaller than the hidden states (`.save(path)` /
  `EncodedMemory.load(path)`). `encode(memory=mem)` on any encoder with that source skips
  the source prefill and the encoder; `SpeculativeEncoder(..., load_source=False)` never
  loads the source model.
- `chunk=16384` (translator tokens per call) fits Gemma pairs at 32k on an 80 GB GPU. An
  out-of-memory error during translation suggests a smaller chunk; output is identical.
- `MultiTargetEncoder(..., offload_targets=True)` keeps one target model on the GPU at a
  time.
- `device="cpu"` or `"mps"` runs the eager reference path (fast-inference level 0, no
  bf16 autocast); the fast path (levels 1-6, Triton kernels) needs CUDA.

## Layout

Read in this order:

| File | What |
|---|---|
| `examples/quickstart_cpu.py` | the whole flow on CPU with tiny random models |
| `examples/benchmark_ttft.py` | time to first token, native vs translated |
| `speculative_encoding/api.py` | `SpeculativeEncoder`, `MultiTargetEncoder`, `Encoded`, `answer_vllm` |
| `speculative_encoding/cli.py` | `split`, `encode`, `answer` |
| `speculative_encoding/encode.py` | the encode stage: translator direction, cache writers, KVzip selection, stored encoder output |
| `speculative_encoding/prompts.py` | token alignment, chat rendering and samples, grading |
| `speculative_encoding/models.py` | the model catalog, loading models, source hidden states |
| `speculative_encoding/checkpoints.py` | loading any checkpoint format, splitting, saving, downloading one pair |
| `speculative_encoding/handoff.py`, `prefix_ops.py` | encoding from token ids (relays); prefix algebra and key rotation |
| `speculative_encoding/settings.py` | library switches; CUDA vs CPU/MPS |
| `speculative_encoding/translator/` | `model` (the translator), `compressor`, `hf` (each model's HF interface), `fast_inference` and `kernels` (CUDA fast path) |
| `speculative_encoding/serving/` | `hf_engine` (answer with HF), `vllm_engine` and `vllm_connector` (answer with vLLM), `documents` (the store `vllm serve` reads), `transformers_compat` |

## Provenance

The serving path is the code behind the paper's long-document numbers, reshaped step by
step. Every step is checked against that reference: bit-exact on CPU (translator,
compressor, selection, prompts for 18 tokenizers, checkpoint loading) and end to end on
H100 for all seven models.
