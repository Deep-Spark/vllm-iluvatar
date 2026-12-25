"""Pin the pre-refactor tokenizer mapping and hash values for both variants."""

import pytest
import torch

from vllm_iluvatar.models.deepseek_v41 import engram
from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import engram as engram_iv11


class _Tokenizer:
    tokens = ("É", "e", " ", "\t", "\ufffd", "\ufffd")

    def __init__(self):
        self.backend_tokenizer = self

    def __len__(self):
        return len(self.tokens)

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return self.tokens[ids[0]]

    def id_to_token(self, idx):
        return f"byte-{idx}"


@pytest.mark.parametrize("variant", [engram, engram_iv11])
def test_engram_dummy_forward_is_identity(variant):
    layer = object.__new__(variant.IluEngram)
    layer._dummy_storage = True
    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    out, extra = layer.forward(hidden, torch.zeros(2, 3, dtype=torch.long))
    assert out is hidden
    assert extra is None


@pytest.mark.parametrize("variant", [engram, engram_iv11])
def test_engram_initialization(variant):
    mapping, size = variant.build_compressed_token_map(_Tokenizer())
    assert mapping == [0, 0, 1, 1, 2, 3]
    assert size == 4
    actual = variant.compute_hash_multipliers([1, 2], 3, size)
    expected = torch.tensor(
        [
            [1898406915353658309, 119898250459655815, 890828962367240933],
            [1895319547633196841, 919023929819278791, 561043682245599739],
        ],
        dtype=torch.int64,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
