"""Selection and compressed prefixes, using only local CPU models."""

import pytest
import torch

from examples import quickstart_cpu as tiny
from speculative_encoding.api import MultiTargetEncoder
from speculative_encoding.encode import select_spans


def test_window_one_is_the_released_top_k():
    torch.manual_seed(0)
    pooled = torch.rand(500)
    assert torch.equal(select_spans(pooled, 37, 1), pooled.topk(37).indices.sort().values)


def test_exact_count_sorted_unique_for_any_window():
    torch.manual_seed(1)
    pooled = torch.rand(1000)
    for window in (2, 8, 24, 64):
        for count in (1, 7, 23, 24, 25, 257, 999, 1000, 5000):
            slots = select_spans(pooled, count, window)
            assert slots.numel() == min(count, 1000)
            assert torch.equal(slots, slots.unique())  # sorted, no duplicates


def test_a_multi_token_identifier_is_kept_whole():
    # Five consecutive document rows spell one identifier; its middle rows score lower than
    # unrelated rows elsewhere, so independent top-5 drops them.
    pooled = torch.full((200,), 0.01)
    pooled[100:105] = torch.tensor([0.9, 0.3, 0.9, 0.3, 0.9])
    pooled[[10, 50, 150]] = 0.5
    ident = set(range(100, 105))
    assert not ident <= set(select_spans(pooled, 5, 1).tolist())  # shredded
    assert set(select_spans(pooled, 5, 5).tolist()) == ident  # kept whole


def test_runs_are_contiguous_and_whole_while_they_fit():
    torch.manual_seed(2)
    pooled = torch.rand(2000)
    slots = select_spans(pooled, 100, 20).tolist()
    runs, run = [], [slots[0]]
    for row in slots[1:]:
        if row == run[-1] + 1:
            run.append(row)
        else:
            runs.append(run)
            run = [row]
    runs.append(run)
    # 100 rows = five whole 20-runs; touching runs merge, so every run is a multiple of 20
    assert sum(len(r) for r in runs) == 100 and all(len(r) % 20 == 0 for r in runs)
    # the best-scoring window overall is kept
    sums = torch.nn.functional.pad(pooled.cumsum(0), (1, 0))
    best = int((sums[20:] - sums[:-20]).argmax())
    assert set(range(best, best + 20)) <= set(slots)


@pytest.mark.parametrize("window", [0, -1, 1.5, True])
def test_invalid_window(window):
    with pytest.raises(ValueError, match="window"):
        select_spans(torch.ones(8), 4, window)


def test_fragmented_remainder_uses_best_free_rows():
    scores = torch.tensor([1., 2., 9., 9., 9., 4., 3.])
    assert select_spans(scores, 6, 3).tolist() == [1, 2, 3, 4, 5, 6]


def test_short_final_run_may_touch_a_previous_run():
    scores = torch.tensor([1., 8., 9., 9., 9., 2., 2.])
    assert select_spans(scores, 5, 3).tolist() == [0, 1, 2, 3, 4]


@pytest.fixture
def fanout(tmp_path):
    source, target = "tiny-llama", "tiny-qwen3"
    with torch.random.fork_rng(devices=[]):
        models = {source: tiny.tiny_model("llama", tiny.tiny_tokenizer(400), 0),
                  target: tiny.tiny_model("qwen3", tiny.tiny_tokenizer(500), 1)}
        translator = tiny.randomize_outputs(tiny.UnifiedTranslator(
            {target: models[target][0].target_geometry()},
            source_geometries={k: m.source_geometry() for k, (m, _) in models.items()},
            config=tiny.UnifiedConfig(width=64, heads=4, ffn=128, experts=4, top_k=2,
                                      encoder_blocks=1, decoder_blocks=2, window=8)))
        path = tmp_path / "compressor.pt"
        compressor = tiny.randomize_outputs(tiny.C.SlotCompressor(translator.decoder.blocks, blocks=2))
        torch.save(compressor.state_dict(), path)
        return MultiTargetEncoder(translator, source, [target], device="cpu", models=models,
                                  compressors={4: path}, offload_targets=True)


def test_default_bypass_and_blend(fanout):
    enc = fanout.encoder("tiny-qwen3")
    q = enc.question(tiny.QUESTION)
    memory = enc.encode_memory(tiny.DOCUMENT)
    # Compare the actual translated states before the nonlinear target projection.
    projected = []
    head = enc.translator.head(enc.target_key)

    def encode():
        projected.clear()
        doc = enc.encode(memory=memory, questions=[q], ratios=[4], return_scores=True)
        return doc.compressed[(q.row_id, 4)], projected[-1]

    with head.register_forward_pre_hook(lambda module, args: projected.append(args[0].clone())):
        default, compressed = encode()
        kept = default.meta["kept_positions"]
        scores = torch.tensor(default.meta["selection_scores"])
        assert kept == sorted(scores.topk(len(kept)).indices.tolist())
        assert "span_window" not in default.meta and "compressor_alpha" not in default.meta
        enc.compressor_alpha = 0
        direct, own = encode()
        torch.testing.assert_close(own, projected[0][kept])
        assert not torch.equal(direct.prefix, default.prefix)
        enc.compressor_alpha = 0.25
        blended, states = encode()
        torch.testing.assert_close(states, 0.75 * own + 0.25 * compressed)
        assert blended.meta["kept_positions"] == kept
        assert blended.meta["compressor_alpha"] == 0.25


def test_settings_survive_target_offload(fanout):
    target = "tiny-qwen3"
    enc = fanout.encoder(target)
    enc.span_window, enc.compressor_alpha = 4, 0

    def encode():
        doc = fanout.encode(tiny.DOCUMENT, questions=[tiny.QUESTION], ratios=[4])[target]
        return doc.compressed[("q000", 4)]

    first, second = encode(), encode()
    assert second.meta["span_window"] == 4 and second.meta["compressor_alpha"] == 0
    assert second.meta["kept_positions"] == first.meta["kept_positions"]
    assert torch.equal(second.prefix, first.prefix)


def test_invalid_blend(fanout):
    enc = fanout.encoder("tiny-qwen3")
    q = enc.question(tiny.QUESTION)
    for alpha in (-0.1, 1.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="compressor_alpha"):
            enc.compressor_alpha = alpha
            enc.encode(tiny.DOCUMENT, questions=[q], ratios=[4])
