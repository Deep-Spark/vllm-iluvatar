# SPDX-License-Identifier: Apache-2.0
"""Replay one captured SWA reader while requests, pages and accepted lengths change."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from tests.conftest import requires_corex30
from vllm_iluvatar.models.deepseek_v41.model_state import IluDeepseekV41ModelState
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.model_state import CQModelState
from vllm_iluvatar.models.deepseek_v41.sparse_mla import (
    IluDeepseekV41SparseSWAMetadataBuilder as Builder,
)

_WINDOWS = (128, 128, 256)
_BLOCK = 64


def _group(index, width, tokens, query):
    # Keep the real build() and its IxFormer kernels, without loading model weights.
    b = object.__new__(Builder)
    b.block_size = _BLOCK
    b.window_size = width
    b.decode_threshold = query
    b._layer_types = set()
    b.device = torch.device("cuda")
    b._valid_slots = torch.empty(tokens, dtype=torch.long, device=b.device)
    b.is_valid_token = torch.empty(tokens, dtype=torch.bool, device=b.device)
    b.decode_swa_indices = torch.full(
        (tokens, 1, width), -1, dtype=torch.int32, device=b.device
    )
    b.decode_swa_lens = torch.zeros(tokens, dtype=torch.int32, device=b.device)
    b.token_to_req_indices = torch.zeros_like(b.decode_swa_lens)
    b.no_replay_start = torch.zeros(4, dtype=torch.int32, device=b.device)
    b._replay_start_buffer = torch.zeros_like(b.no_replay_start)
    b.build = Mock(wraps=b.build)
    return [
        NS(
            layer_names=[str(index)],
            kv_cache_spec=None,
            get_metadata_builder=lambda _: b,
        )
    ]


class _Batch:
    def __init__(self, cls, query):
        self.state = object.__new__(cls)
        self.state._replay = (0, None)
        self.state.supports_mm_inputs = False
        self.state.model_config = NS(max_model_len=512)
        self.query = query
        tokens = 4 * query
        self.groups = [_group(i, w, tokens, query) for i, w in enumerate(_WINDOWS)]
        self.config = NS(kv_cache_groups=self.groups)
        self.blocks = tuple(
            torch.zeros((4, 8), device="cuda", dtype=torch.int32) for _ in self.groups
        )
        self.slots = torch.full(
            (len(self.groups), tokens), -1, device="cuda", dtype=torch.long
        )
        self.batch = NS(
            num_reqs_after_padding=4,
            num_tokens_after_padding=tokens,
            max_query_len=query,
            query_start_loc_np=np.zeros(5, dtype=np.int32),
            query_start_loc=torch.zeros(5, dtype=torch.int32, device="cuda"),
            seq_lens=torch.zeros(4, dtype=torch.int32, device="cuda"),
            seq_lens_cpu_upper_bound=torch.zeros(4, dtype=torch.int32),
            idx_mapping_np=np.arange(4, dtype=np.int32),
            is_prefilling_np=np.zeros(4, dtype=bool),
            positions=None,
            fast_prefill=None,
            prompt_lens=None,
            dcp_local_seq_lens=None,
            dcp_local_seq_lens_cpu_upper_bound=None,
        )

    def prepare(self, prefixes, pages, *, capture=False):
        b = self.batch
        b.num_reqs = len(prefixes)
        b.num_tokens = b.num_reqs * self.query
        b.query_start_loc_np[:] = np.minimum(np.arange(5), b.num_reqs) * self.query
        b.query_start_loc.copy_(torch.from_numpy(b.query_start_loc_np))
        lengths = [p + self.query for p in prefixes] + [0] * (4 - b.num_reqs)
        b.seq_lens_cpu_upper_bound.copy_(torch.tensor(lengths))
        b.seq_lens.copy_(b.seq_lens_cpu_upper_bound)
        self.slots.fill_(-1)
        for i, table in enumerate(self.blocks):
            # Different physical pages per group and per request, including replacements.
            ids = torch.arange(32, dtype=torch.int32).view(4, 8) + pages + 32 * i
            table.copy_(ids)
            slots = [
                int(ids[r, pos // _BLOCK]) * _BLOCK + pos % _BLOCK
                for r, p in enumerate(prefixes)
                for pos in range(p, p + self.query)
            ]
            self.slots[i, : b.num_tokens].copy_(torch.tensor(slots))
        return self.state.prepare_attn(
            b,
            CUDAGraphMode.FULL_DECODE_ONLY.decode_mode(),
            self.blocks,
            self.slots,
            self.groups,
            self.config,
            for_capture=capture,
        )


@requires_corex30
def test_disabled_swa_reuse_uses_original_builder(monkeypatch):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import settings

    monkeypatch.setattr(settings, "VLLM_ILU_DSV41_SWA_REUSE", False)
    batch = _Batch(CQModelState, 5)
    batch.prepare([64] * 4, 1, capture=True)
    actual = batch.prepare([125, 251], 20)
    ref = _Batch(IluDeepseekV41ModelState, 5)
    ref.prepare([64] * 4, 1, capture=True)
    expected = ref.prepare([125, 251], 20)
    assert getattr(batch.state, "_cq_swa_groups", None) is None
    for key in actual:
        torch.testing.assert_close(
            actual[key].decode_swa_lens, expected[key].decode_swa_lens
        )


def _decode_reader(query):
    """Real SWA-only target attention with fixed synthetic KV, queries and head."""
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.attention import CQAttention

    seed = torch.Generator(device="cuda").manual_seed(438)

    def rand(*shape):
        return torch.randn(shape, generator=seed, device="cuda", dtype=torch.bfloat16)

    layer = object.__new__(CQAttention)
    torch.nn.Module.__init__(layer)
    layer.kv_cache_dtype = "auto"
    layer.compressed_kv_format = None
    layer.scale = 512**-0.5
    layer.attn_sink = torch.zeros(8, device="cuda")
    layer.swa_cache_layer = NS(kv_cache=rand(160, _BLOCK, 512))
    q = rand(4 * query, 8, 512)
    head = rand(len(_WINDOWS) * 512, 16).float()

    def read(meta):
        parts = []
        for i in range(len(_WINDOWS)):
            out = torch.empty_like(q)
            layer._forward_decode(
                q, None, None, meta[str(i)], None, swa_only=True, output=out
            )
            parts.append(out.float().mean(1))
        return torch.cat(parts, dim=1) @ head

    return read


@requires_corex30
@pytest.mark.parametrize("query", [4, 5, 6])
def test_full_decode_replay_after_rejection_and_slot_reuse(monkeypatch, query):
    """Four rows exercise the MTP-shaped boundary. DSpark uses five or six."""
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm import envs

    monkeypatch.setitem(vars(envs), "VLLM_ILU_V41_GROUPED_SWA", False)
    fast = _Batch(CQModelState, query)
    ref = _Batch(IluDeepseekV41ModelState, query)
    read = _decode_reader(query)
    captured = fast.prepare([64] * 4, 1, capture=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        read(captured)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        logits = read(captured)

    batches = [([61, 155], 1), ([65, 159, 240], 2), ([69], 3), ([125, 251], 20)]
    # Next verification advances by the sampled token plus the accepted draft prefix.
    prefix = 125
    for accepted in [query - 1, *range(query - 1)]:
        prefix += accepted + 1
        batches.append(([prefix, 251 + prefix - 125], 20))
    batches.append(([32, 80], 40))
    for step, (prefixes, pages) in enumerate(batches):
        got = fast.prepare(prefixes, pages)
        expected = ref.prepare(prefixes, pages)
        graph.replay()
        count = len(prefixes) * query
        gold = read(expected)
        torch.testing.assert_close(logits[:count], gold[:count], rtol=1e-4, atol=1e-4)
        for i in range(len(_WINDOWS)):
            actual, base = got[str(i)], expected[str(i)]
            builder = fast.groups[i][0].get_metadata_builder(0)
            # Only the anchor should rebuild after capture and the first plan miss.
            assert builder.build.call_count == (step + 2 if i == 0 else 2)
            for key in (
                "decode_swa_indices",
                "decode_swa_lens",
                "is_valid_token",
                "slot_mapping",
                "token_to_req_indices",
            ):
                live = getattr(actual, key)
                assert live.data_ptr() == getattr(captured[str(i)], key).data_ptr()
                assert torch.equal(live[:count], getattr(base, key)[:count]), (
                    step,
                    i,
                    key,
                )
            assert not actual.is_valid_token[count:].any()
            assert (actual.decode_swa_lens[count:] == 0).all()
            assert (actual.slot_mapping[count:] == -1).all()
