import torch

from adl.decode.search import ctc_draft, digit_error_rate, edit_distance, greedy, speculative
from adl.features import batch as pad_batch
from adl.model.net import BOS, Recogniser, attend


def _enc(m: Recogniser, n: int = 3, t: int = 120):
    torch.manual_seed(1)
    x = torch.randn(n, t, 40)
    lens = torch.tensor([t, t - 30, t - 55][:n])
    return m.encode(x, lens)


def test_grouped_query_attention_equals_repeated_heads() -> None:
    q, k, v = torch.randn(2, 4, 5, 8), torch.randn(2, 1, 7, 8), torch.randn(2, 1, 7, 8)
    a = attend(q, k, v, None, "manual")
    b = attend(q, k.expand(2, 4, 7, 8), v.expand(2, 4, 7, 8), None, "manual")
    assert torch.allclose(a, b, atol=1e-6)
    assert torch.allclose(attend(q, k, v, None, "sdpa"), a, atol=1e-5)


def test_cached_step_matches_recomputing_the_prefix(tiny) -> None:
    mem, ol = _enc(tiny)
    tokens = torch.tensor([[BOS, 3, 1, 4], [BOS, 1, 5, 9], [BOS, 2, 6, 5]])
    c1, mask = tiny.start(mem, ol)
    full = tiny.decode_step(tokens, c1, mask, use_cache=False)
    c2, _ = tiny.start(mem, ol)
    steps = [tiny.decode_step(tokens[:, i : i + 1], c2, mask) for i in range(tokens.shape[1])]
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-5)
    assert c2.length == 4 and c2.bytes_per_token() == 2 * 2 * 2 * 8 * 4  # layers x (k,v) x kv_heads x head_dim x fp32


def test_all_decoders_agree(tiny) -> None:
    mem, ol = _enc(tiny)
    a = greedy(tiny, mem, ol, use_cache=False).digits
    b = greedy(tiny, mem, ol, use_cache=True).digits
    tiny.impl = "sdpa"
    c = greedy(tiny, mem, ol, use_cache=True).digits
    s = [speculative(tiny, mem[i : i + 1], ol[i : i + 1]).digits[0] for i in range(3)]
    assert a == b == c == s


def test_ctc_draft_collapses_repeats_and_drops_blanks(tiny) -> None:
    class Fixed(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seq = torch.tensor([0, 4, 4, 0, 4, 2, 2, 0, 0, 1])  # blank, '3','3', blank, '3', '1','1', blank, blank, '0'
            return torch.nn.functional.one_hot(seq, 11).float()[None].expand(x.shape[0], -1, -1)

    tiny.ctc = Fixed()  # type: ignore[assignment]
    assert ctc_draft(tiny, torch.zeros(1, 10, 32), torch.tensor([10])) == [[3, 3, 1, 0]]


def test_digit_error_rate() -> None:
    assert edit_distance([1, 2, 3], [1, 3]) == 1
    assert digit_error_rate([[1, 2, 3], [4]], [[1, 2, 3], [5, 6]]) == 2 / 5


def test_padding_does_not_change_the_encoding(tiny) -> None:
    """A short utterance padded next to a long one must encode as it does alone (ADR 0006)."""
    torch.manual_seed(1)
    short, long = torch.randn(37, 40), torch.randn(90, 40)
    with torch.no_grad():
        alone, n = tiny.encode(*pad_batch([short]))
        both, _ = tiny.encode(*pad_batch([short, long]))
    k = int(n[0])
    assert torch.allclose(alone[0, :k], both[0, :k], atol=1e-5)
