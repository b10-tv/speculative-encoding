"""select_spans: the contract compressed_prefix relies on (CPU, no models)."""

import torch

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
