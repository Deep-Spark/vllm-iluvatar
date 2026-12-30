# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disaggregated PD support tests for Qwen4Exp (multi-state Mamba, QSA carry, EP)."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.mamba_utils import (
    get_conv_copy_spec,
    get_temporal_copy_spec,
)
from vllm.model_executor.models.qwen3_next import QwenGatedDeltaNetAttention
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
    _single_spec_sig,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.semantic_pairing import (
    cache_kind_from_layer_name,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
    HmaTransferRoute,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
    IluNixlPushAgentMetadata,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
    IluNixlPushConnectorWorker,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.xfer_plan import (
    compile_xfer_plan,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
    IluFusedMoEEP,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
    _extract_w8a8_shared_params,
)
from vllm_iluvatar.models.qwen4_exp.indexer import QSAIndexer, QSAPoolCarry
from vllm_iluvatar.models.qwen4_exp.model import (
    Qwen4ExpForCausalLM,
    Qwen4ExpPLELayer,
    Qwen4ExpSparseMoeBlock,
    _install_ple_window_states,
    _verify_kv_transfer_support,
)
from vllm_iluvatar.models.qwen4_exp.model_state import (
    Qwen4ExpModelState,
    collect_mamba_states,
)
from vllm_iluvatar.models.qwen4_exp.mtp import Qwen4ExpMultiTokenPredictor
from vllm_iluvatar.models.qwen4_exp.ple_utils import (
    ple_conv_window_state_shape,
    qsa_carry_window_state_shape,
    resolve_num_speculative_tokens,
)


class _FakeGDN(QwenGatedDeltaNetAttention):
    def get_state_shape(self):
        return ((4, 3), (2, 8, 8))

    def get_state_dtype(self):
        return (torch.bfloat16, torch.float32)

    def _warmup_prefill_kernels(self, *_args, **_kwargs):
        self.warmup_dtypes = self.get_state_dtype()


def _qwen4_vllm_config(
    *, with_kv_connector: bool, num_spec: int = 3
) -> SimpleNamespace:
    hf_text_config = SimpleNamespace(
        hidden_size=64,
        hc_count=4,
        ple_layer_ids=[2],
        ple_conv_kernel_size=4,
        ngram_size=3,
        indexer_n_heads=32,
        indexer_compress_ratio=4,
        indexer_head_dim=128,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        mamba_ssm_dtype="float32",
    )
    spec_cfg = (
        SimpleNamespace(method="mtp", num_speculative_tokens=num_spec)
        if num_spec > 0
        else None
    )
    kv_transfer_cfg = (
        SimpleNamespace(
            kv_connector="IluNixlPushConnector",
            kv_role="kv_producer",
            is_kv_producer=True,
            is_kv_consumer=False,
        )
        if with_kv_connector
        else None
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=hf_text_config,
        ),
        cache_config=SimpleNamespace(
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
            mamba_cache_mode="align",
            block_size=64,
            enable_prefix_caching=True,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        speculative_config=spec_cfg,
        num_speculative_tokens=num_spec,
        kv_transfer_config=kv_transfer_cfg,
    )


def test_qsa_carry_window_shape_tracks_kv_connector_and_mtp_depth() -> None:
    assert (
        qsa_carry_window_state_shape(
            _qwen4_vllm_config(with_kv_connector=False, num_spec=3)
        )
        is None
    )
    assert qsa_carry_window_state_shape(
        _qwen4_vllm_config(with_kv_connector=True, num_spec=0)
    ) == (2, 128)
    assert qsa_carry_window_state_shape(
        _qwen4_vllm_config(with_kv_connector=True, num_spec=3)
    ) == (9, 128)

    # No QSA indexers -> no QSA carry window allocated.
    no_qsa_cfg = _qwen4_vllm_config(with_kv_connector=True, num_spec=3)
    no_qsa_cfg.model_config.hf_text_config.indexer_n_heads = None
    assert qsa_carry_window_state_shape(no_qsa_cfg) is None

    # Unified num_speculative_tokens resolution handles None cleanly in both helpers.
    none_spec_cfg = _qwen4_vllm_config(with_kv_connector=True, num_spec=0)
    none_spec_cfg.num_speculative_tokens = None
    none_spec_cfg.speculative_config = SimpleNamespace(num_speculative_tokens=None)
    assert resolve_num_speculative_tokens(none_spec_cfg) == 0
    assert ple_conv_window_state_shape(none_spec_cfg) == (256, 9)
    assert qsa_carry_window_state_shape(none_spec_cfg) == (2, 128)

    fallback_spec_cfg = _qwen4_vllm_config(with_kv_connector=True, num_spec=3)
    fallback_spec_cfg.speculative_config = SimpleNamespace(num_speculative_tokens=None)
    assert resolve_num_speculative_tokens(fallback_spec_cfg) == 3
    assert ple_conv_window_state_shape(fallback_spec_cfg) == (256, 12)
    assert qsa_carry_window_state_shape(fallback_spec_cfg) == (9, 128)


def test_gdn_page_installs_ple_and_qsa_carry_and_filters_align_copies() -> None:
    cfg = _qwen4_vllm_config(with_kv_connector=True, num_spec=3)
    shapes = Qwen4ExpForCausalLM.get_mamba_state_shape_from_config(cfg)
    dtypes = Qwen4ExpForCausalLM.get_mamba_state_dtype_from_config(cfg)
    assert len(shapes) == 4
    assert shapes[2] == (256, 12)
    assert shapes[3] == (9, 128)
    assert dtypes[2:] == (torch.bfloat16, torch.bfloat16)

    model = Qwen4ExpForCausalLM.__new__(Qwen4ExpForCausalLM)
    nn.Module.__init__(model)
    model.vllm_config = cfg
    copy_funcs = model.get_mamba_state_copy_func()
    assert copy_funcs == (
        get_conv_copy_spec,
        get_temporal_copy_spec,
        get_temporal_copy_spec,
        get_temporal_copy_spec,
    )

    gdn0 = _FakeGDN.__new__(_FakeGDN)
    nn.Module.__init__(gdn0)
    gdn0.layer_idx = 0
    gdn1 = _FakeGDN.__new__(_FakeGDN)
    nn.Module.__init__(gdn1)
    gdn1.layer_idx = 1
    ple = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
    nn.Module.__init__(ple)
    ple.layer_idx = 1

    container = nn.Module()
    container.gdn0 = gdn0
    container.gdn1 = gdn1
    container.ple = ple
    _install_ple_window_states(container, cfg)

    page_bytes = 16384
    for layer in (gdn0, gdn1):
        layer.bind_kv_cache(torch.zeros((4, 1, 1, page_bytes), dtype=torch.uint8))
    assert gdn0.ple_conv_window.shape == (4, 256, 12)
    assert gdn0.qsa_carry_window.shape == (4, 9, 128)
    assert gdn0.hosts_ple_window is False
    assert gdn1.hosts_ple_window is True
    # state_host is a non-owning reference, never registered in nn.Module._modules.
    assert "state_host" not in ple._modules
    assert ple.state_host is gdn1
    assert "ple.state_host" not in dict(container.named_modules())

    mamba_spec = MambaSpec(
        block_size=64,
        shapes=gdn0.get_state_shape(),
        dtypes=gdn0.get_state_dtype(),
        mamba_cache_mode="align",
    )
    kv_cfg = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["gdn.0", "gdn.1"], mamba_spec)],
    )
    states, groups, is_conv = collect_mamba_states(
        kv_cfg,
        [0],
        copy_funcs,
        {"gdn.0": gdn0, "gdn.1": gdn1},
    )
    # gdn0 contributes conv + ssm (2); gdn1 (canonical host for ple at layer 1)
    # contributes conv + ssm + ple_window (3). Neither contributes qsa_carry_window.
    assert len(states) == 5
    assert groups == [0, 0, 0, 0, 0]
    assert is_conv == [True, False, True, False, False]


@pytest.mark.parametrize("mamba_cache_mode", ["align", "none"])
@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize("num_computed", [1, 2, 3, 65, 66, 67])
def test_qsa_carry_persist_and_restore_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    mamba_cache_mode: str,
    num_spec: int,
    num_computed: int,
) -> None:
    monkeypatch.setattr(
        MambaHybridModelState,
        "add_request",
        lambda self, req_index, new_req_data: None,
    )
    head_dim = 128
    compress_ratio = 4
    carry_rows = 2 + (compress_ratio + num_spec if num_spec else 0)

    host = SimpleNamespace(
        prefix="gdn.0",
        qsa_carry_window=torch.zeros((8, carry_rows, head_dim), dtype=torch.bfloat16),
    )
    indexer = QSAIndexer.__new__(QSAIndexer)
    nn.Module.__init__(indexer)
    indexer.index_head_dim = head_dim
    indexer.pool_row = 0
    indexer.state_host = host

    expected_acc = torch.linspace(-3.25, 4.75, steps=head_dim, dtype=torch.float32)
    expected_hist = (
        torch.randn((compress_ratio + num_spec, head_dim), dtype=torch.bfloat16)
        if num_spec
        else None
    )
    mamba_spec = MambaSpec(
        block_size=64,
        shapes=((4, 3), (2, 8, 8), (256, 9 + num_spec), (carry_rows, head_dim)),
        dtypes=(torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16),
        mamba_cache_mode=mamba_cache_mode,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["gdn.0"], mamba_spec)],
    )
    # In "none" mode, each request holds a single rolling Mamba block in col 0
    # (plus local draft columns when num_spec > 0); "align" uses col (nc-1)//bs.
    if mamba_cache_mode == "none":
        block_table = torch.tensor(
            [[5] + [0] * (num_spec if num_spec else 0)], dtype=torch.int32
        )
    else:
        block_table = torch.tensor([[5, 6, 7, 0]], dtype=torch.int32)

    p_carry = QSAPoolCarry(
        acc=torch.zeros((1, 4, head_dim), dtype=torch.float32),
        raw_history=(
            torch.zeros(
                (1, 4, compress_ratio + num_spec, head_dim), dtype=torch.bfloat16
            )
            if num_spec
            else None
        ),
        state_indices=torch.tensor([1, -1], dtype=torch.int32),
        host_block_ids=torch.zeros((1, 4), dtype=torch.int32),
    )
    p_carry.acc[0, 1].copy_(expected_acc)
    if expected_hist is not None and p_carry.raw_history is not None:
        p_carry.raw_history[0, 1].copy_(expected_hist)

    # Exercise the real producer gather -> persist path (including padded -1 row).
    p_state = Qwen4ExpModelState.__new__(Qwen4ExpModelState)
    p_state.device = torch.device("cpu")
    p_state.cache_config = SimpleNamespace(mamba_cache_mode=mamba_cache_mode)
    p_state._qsa_indexers = (indexer,)
    p_state._qsa_host_group_ids = None
    p_state.qsa_carry = p_carry
    p_batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping=torch.tensor([1], dtype=torch.int32),
        seq_lens=torch.tensor([num_computed], dtype=torch.int32),
    )
    p_state._gather_qsa_host_block_ids(p_batch, (block_table,), kv_cfg)
    indexer._persist_carry_to_host(p_carry, num_reqs=2)

    # Consumer restores into a different request slot (slot 2) from transferred block.
    d_state = Qwen4ExpModelState.__new__(Qwen4ExpModelState)
    d_state.device = torch.device("cpu")
    d_state._apc = mamba_cache_mode == "align"
    d_state._pd_kv = True
    d_state._pd_qsa_carry_consumer = True
    d_state._compress_ratio = compress_ratio
    d_state.cache_config = SimpleNamespace(mamba_cache_mode=mamba_cache_mode)
    d_state.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="IluNixlPushConnector",
            kv_role="kv_consumer",
            is_kv_producer=False,
            is_kv_consumer=True,
        )
    )
    d_state._qsa_indexers = (indexer,)
    d_state._qsa_host_group_ids = None
    d_state._pending_qsa_restore_num_computed = {}
    d_state.qsa_carry = QSAPoolCarry(
        acc=torch.ones((1, 4, head_dim), dtype=torch.float32),
        raw_history=(
            torch.ones(
                (1, 4, compress_ratio + num_spec, head_dim), dtype=torch.bfloat16
            )
            if num_spec
            else None
        ),
    )

    d_state.add_request(2, SimpleNamespace(num_computed_tokens=num_computed))
    assert d_state._pending_qsa_restore_num_computed == {2: num_computed}
    assert torch.count_nonzero(d_state.qsa_carry.acc[:, 2]).item() == 0

    d_batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping=torch.tensor([2], dtype=torch.int32),
        idx_mapping_np=np.asarray([2], dtype=np.int32),
    )
    d_state._restore_pending_qsa_carry(d_batch, (block_table,), kv_cfg)
    assert d_state._pending_qsa_restore_num_computed == {}
    assert torch.equal(d_state.qsa_carry.acc[0, 2], expected_acc)
    if expected_hist is not None and d_state.qsa_carry.raw_history is not None:
        assert torch.equal(d_state.qsa_carry.raw_history[0, 2], expected_hist)

    # Without a Push/Mooncake carry consumer (standalone or Pull PD or pure
    # producer), unaligned resume is rejected with RuntimeError.
    standalone_state = Qwen4ExpModelState.__new__(Qwen4ExpModelState)
    standalone_state._apc = True
    standalone_state._pd_kv = False
    standalone_state._pd_qsa_carry_consumer = False
    standalone_state._compress_ratio = compress_ratio
    standalone_state.vllm_config = SimpleNamespace(kv_transfer_config=None)
    standalone_state.qsa_carry = None
    with pytest.raises(RuntimeError, match="compression-group boundary"):
        standalone_state.add_request(
            0, SimpleNamespace(num_computed_tokens=num_computed)
        )


def test_nixl_push_multi_state_mamba_descriptors_and_xfer_plan() -> None:
    worker = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    worker._has_mamba = True
    worker._is_csa_linear = False
    mamba_spec = MambaSpec(
        block_size=64,
        shapes=((12, 4), (2, 8, 8), (32, 12), (9, 128)),
        dtypes=(torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16),
        mamba_cache_mode="align",
    )
    worker._layer_specs = {"layers.0.linear_attn": mamba_spec}
    worker._conv_decomp = SimpleNamespace(
        local_conv_offsets=[(0, 32), (32, 32), (64, 32)],
        remote_conv_offsets=lambda local_offset, tp_ratio: [
            (0, 32),
            (32, 32),
            (64, 32),
        ],
    )
    worker._mamba_ssm_size = (96, 512)
    worker._logical_num_blocks = 2
    worker._physical_blocks_per_logical_kv_block = 1
    worker.device_id = 0
    worker._ssm_region_indices = [0]
    worker._ple_region_index = None
    worker.block_stride_per_layer = [4096]
    worker.tp_rank = 0
    worker.world_size = 2
    worker.transfer_topo = SimpleNamespace(
        tp_ratio=lambda remote_tp: 1,
        get_engine_info=lambda eid: SimpleNamespace(
            remote_physical_blocks_per_logical=1
        ),
    )
    worker.tp_mappings = {
        "d0": SimpleNamespace(local_offset_for_ssm_split=0),
    }

    aux_sizes = worker._resolve_mamba_aux_sizes()
    assert aux_sizes == (32 * 12 * 2, 9 * 128 * 2)

    local_descs = worker._build_mamba_local([100000])
    # 3 conv + 1 ssm + 2 aux = 6 sub-regions * 2 blocks = 12 descriptors.
    assert local_descs.shape == (12, 3)
    # Block 0 aux0 starts at 100000 + 96 + 512 = 100608, aux1 at 100608 + 768 = 101376.
    assert tuple(local_descs[8].tolist()) == (100608, 768, 0)
    assert tuple(local_descs[10].tolist()) == (101376, 2304, 0)

    remote_meta = IluNixlPushAgentMetadata(
        engine_id="d0",
        agent_metadata=b"",
        kv_caches_base_addr=[200000],
        num_blocks=2,
        block_lens=[4096],
        block_strides=[4096],
        attn_backend_name="QWEN4_EXP_QSA_IXFORMER",
        kv_cache_layout="LBHNC",
        block_size=64,
        ssm_sizes=(96, 512),
        physical_blocks_per_logical_kv_block=1,
        device_id=1,
        mamba_aux_sizes=aux_sizes,
    )
    remote_descs = worker._build_pp_mamba_remote(remote_meta, [0], remote_tp_size=2)
    assert remote_descs.shape == (12, 3)
    assert tuple(remote_descs[8].tolist()) == (200608, 768, 1)
    assert tuple(remote_descs[10].tolist()) == (201376, 2304, 1)

    plan = compile_xfer_plan(
        local_num_blocks=2,
        remote_num_blocks=2,
        local_physical_per_logical=1,
        remote_physical_per_logical=1,
        block_size_ratio=1,
        num_local_fa_regions=1,
        num_remote_fa_regions=1,
        group_spec_types=(FullAttentionSpec, MambaSpec),
        conv_decomp=worker._conv_decomp,
        routes=[
            HmaTransferRoute(
                local_group_idx=1,
                remote_group_idx=1,
                is_ssm=True,
                raw_local_region_ids=[0],
                raw_remote_region_ids=[0],
                local_desc_region_ids=np.asarray([0], dtype=np.int64),
                remote_desc_region_ids=np.asarray([0], dtype=np.int64),
            )
        ],
        num_mamba_aux_states=len(aux_sizes),
    )
    assert len(plan.buckets) == 1
    assert plan.buckets[0].local_bases.shape == (6, 1)

    # P_TP > D_TP split handles must shard conv/ssm while leaving aux states unsplit.
    worker._group_spec_types = (FullAttentionSpec, MambaSpec)
    worker._fa_desc_replicated = lambda n: [False] * n
    fa_descs = np.asarray([[50000, 1024, 0], [51024, 1024, 0]], dtype=np.uint64)
    full_src = np.concatenate([fa_descs, local_descs])
    split_plan = SimpleNamespace(
        source_ranks_per_group=[[0, 1], [0, 1]],
        all_source_ranks=[0, 1],
        rank_to_attention_slot={0: 0, 1: 1},
    )
    splits = list(
        worker._build_local_splits_from_plan(split_plan, full_src, num_fa_descs=2)
    )
    assert len(splits) == 2
    # SSM sub-region 3 (index 2 + 6 = 8) is sharded in half (512 -> 256).
    assert splits[0][2 + 6] == (100096, 256, 0)
    assert splits[1][2 + 6] == (100096 + 256, 256, 0)
    # Aux sub-regions (indices 2 + 8 and 2 + 10) stay full width on both splits.
    assert splits[0][2 + 8] == (100608, 768, 0)
    assert splits[1][2 + 8] == (100608, 768, 0)
    assert splits[0][2 + 10] == (101376, 2304, 0)
    assert splits[1][2 + 10] == (101376, 2304, 0)

    bad_remote = IluNixlPushAgentMetadata(
        engine_id="d0",
        agent_metadata=b"",
        kv_caches_base_addr=[200000],
        num_blocks=2,
        block_lens=[4096],
        block_strides=[4096],
        attn_backend_name="QWEN4_EXP_QSA_IXFORMER",
        kv_cache_layout="LBHNC",
        block_size=64,
        ssm_sizes=(96, 512),
        physical_blocks_per_logical_kv_block=1,
        device_id=1,
        mamba_aux_sizes=(),
    )
    with pytest.raises(ValueError, match="mamba_aux_sizes"):
        worker._build_pp_mamba_remote(bad_remote, [0], remote_tp_size=2)


def test_qwen4_semantic_kind_mooncake_sig_and_moe_ep_guards() -> None:
    assert (
        cache_kind_from_layer_name(
            "model.layers.3.self_attn.indexer.compressed_key_cache"
        )
        == "qsa_compressed_key_cache"
    )

    spec_mtp0 = MambaSpec(
        block_size=64,
        shapes=((4, 3), (2, 8, 8), (256, 9), (2, 128)),
        dtypes=(torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16),
    )
    spec_mtp3 = MambaSpec(
        block_size=64,
        shapes=((4, 6), (2, 8, 8), (256, 12), (9, 128)),
        dtypes=(torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16),
    )
    dummy_cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen4_moe"))
    )
    assert _single_spec_sig(
        spec_mtp0,
        dummy_cfg,
        tp_size=2,
        extra_namespace="",
        include_state_shapes=False,
    ) != _single_spec_sig(
        spec_mtp3,
        dummy_cfg,
        tp_size=2,
        extra_namespace="",
        include_state_shapes=False,
    )

    assert issubclass(Qwen4ExpSparseMoeBlock, IluFusedMoEEP)
    gated_shared = SimpleNamespace(
        gate_up_proj=object(),
        down_proj=object(),
        act_fn=object(),
        expert_gate=nn.Linear(8, 1, bias=False),
    )
    assert _extract_w8a8_shared_params(gated_shared, 8, 64) is None


def test_qwen4_sparse_moe_keeps_tp_replicated_hc_under_tp_dp_ep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_iluvatar.models.qwen4_exp.model as qwen4_model

    captured: dict[str, object] = {}

    class _DummyGroup:
        def size(self) -> int:
            return 16

    monkeypatch.setattr(qwen4_model, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        qwen4_model,
        "get_ep_group",
        lambda: SimpleNamespace(device_group=_DummyGroup()),
    )
    monkeypatch.setattr(
        qwen4_model,
        "GateLinear",
        lambda in_f, out_f, prefix="": nn.Linear(in_f, out_f, bias=False),
    )
    monkeypatch.setattr(
        qwen4_model,
        "ReplicatedLinear",
        lambda in_f, out_f, bias=False, quant_config=None, prefix="": nn.Linear(
            in_f, out_f, bias=bias
        ),
    )

    def _fake_mlp(**kwargs):
        captured["shared_sp"] = kwargs["is_sequence_parallel"]
        return lambda x: torch.ones_like(x)

    def _fake_moe_factory(**kwargs):
        captured["experts_sp"] = kwargs["is_sequence_parallel"]
        return nn.Identity()

    monkeypatch.setattr(qwen4_model, "Qwen3NextMLP", _fake_mlp)
    monkeypatch.setattr(qwen4_model, "FusedMoEFactory", _fake_moe_factory)
    monkeypatch.setattr(Qwen4ExpSparseMoeBlock, "init_ep", lambda self: None)

    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hidden_size=16,
                num_experts=16,
                num_experts_per_tok=2,
                moe_intermediate_size=8,
                shared_expert_intermediate_size=8,
                hidden_act="silu",
                norm_topk_prob=True,
            )
        ),
        parallel_config=SimpleNamespace(
            use_sequence_parallel_moe=True,
            enable_expert_parallel=True,
            enable_eplb=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        ),
        quant_config=None,
    )
    block = Qwen4ExpSparseMoeBlock(vllm_cfg, prefix="model.layers.0.mlp")
    assert block.is_sequence_parallel is False
    assert captured["shared_sp"] is False
    assert captured["experts_sp"] is False

    monkeypatch.setattr(block, "_should_use_forward_dp_ep", lambda: True)
    monkeypatch.setattr(block, "forward_dp_ep", lambda x: x * 2.0)
    out = block(torch.ones((5, 16)))
    assert torch.allclose(out, torch.full((5, 16), 2.0))


def test_qsa_padded_hma_side_cache_registers_unpadded_payload_descs() -> None:
    from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MLAAttentionSpec

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        IluNixlPushConnectorWorker,
    )

    num_blocks = 8
    page_stride = 1_310_720
    qsa_payload = 81_920  # 320 * 128 * 2 bytes

    # Shared multi-layer HMA backing: layer 0 main KV + layer 0 padded QSA side-cache.
    backing = torch.zeros(2 * num_blocks * page_stride, dtype=torch.uint8)
    main_cache = torch.empty(0, dtype=torch.bfloat16).set_(
        backing.untyped_storage(),
        0,
        (2, num_blocks, 1280, 1, 256),
        (num_blocks * 1280 * 256, 1280 * 256, 256, 256, 1),
    )
    qsa_offset_elems = (num_blocks * page_stride) // 2
    qsa_cache = torch.empty(0, dtype=torch.bfloat16).set_(
        backing.untyped_storage(),
        qsa_offset_elems,
        (num_blocks, 1, 320, 128),
        (page_stride // 2, 320 * 128, 128, 1),
    )

    main_name = "language_model.model.layers.3.self_attn.attn"
    qsa_name = "language_model.model.layers.3.self_attn.indexer.compressed_key_cache"
    main_spec = FullAttentionSpec(
        block_size=1280,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.bfloat16,
    )
    qsa_spec = MLAAttentionSpec(
        block_size=1280,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
        page_size_padded=page_stride,
    )

    worker = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    worker.use_host_buffer = False
    worker._layer_specs = {main_name: main_spec, qsa_name: qsa_spec}
    worker._physical_blocks_per_logical_kv_block = 1
    worker._logical_num_blocks = num_blocks
    worker.num_blocks = num_blocks
    worker.block_size = 1280
    worker.device_id = 0
    worker.packed_block_stride = 0
    worker._virtual_packed_regions = False
    worker._transfer_layer_region_indices = ()
    worker.transfer_topo = TransferTopology(
        tp_rank=0,
        tp_size=2,
        block_size=1280,
        engine_id="p0",
        is_mla=False,
        total_num_kv_heads=2,
        attn_backends=[],
        dcp_size=1,
        tensor_shape=None,
        is_mamba=True,
    )
    worker.kv_cache_config = SimpleNamespace(
        num_blocks=num_blocks,
        transfer_group_index_by_layer={main_name: 0, qsa_name: 1},
        transfer_groups=[
            SimpleNamespace(layer_names=[main_name], host_resident=False),
            SimpleNamespace(layer_names=[qsa_name], host_resident=False),
        ],
    )

    normalized, padded_map = worker._normalize_padded_hma_kv_caches(
        {main_name: main_cache, qsa_name: qsa_cache}
    )
    assert normalized[main_name] is main_cache
    assert normalized[qsa_name].shape == (num_blocks, page_stride)
    assert normalized[qsa_name].nbytes == num_blocks * page_stride
    assert normalized[qsa_name].data_ptr() == qsa_cache.data_ptr()
    assert padded_map == {int(qsa_cache.data_ptr()): qsa_payload}

    worker._padded_block_len_by_addr = padded_map
    base_addrs = [
        int(main_cache[0].data_ptr()),
        int(main_cache[1].data_ptr()),
        int(qsa_cache.data_ptr()),
    ]
    worker.block_len_per_layer = [page_stride // 2, page_stride // 2, page_stride]
    worker.block_stride_per_layer = [page_stride // 2, page_stride // 2, page_stride]
    worker.region_num_blocks = [num_blocks, num_blocks, num_blocks]

    descs = worker._build_fa_local(base_addrs, block_size_ratio=1)
    assert worker.block_len_per_layer == [
        page_stride // 2,
        page_stride // 2,
        qsa_payload,
    ]
    qsa_descs = descs[2 * num_blocks :]
    assert qsa_descs.shape == (num_blocks, 3)
    for blk in range(num_blocks):
        assert int(qsa_descs[blk, 0]) == int(qsa_cache.data_ptr()) + blk * page_stride
        assert int(qsa_descs[blk, 1]) == qsa_payload


def test_topk_softmax_and_sigmoid_support_int64_output_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_iluvatar._custom_ops as custom_ops

    seen_dtypes: list[torch.dtype] = []

    def _fake_moe_fused_topk_bias(
        *,
        gating_output: torch.Tensor,
        topk: int,
        scoring_func: str,
        routed_scaling_factor: float,
        renormalize: bool,
        e_score_correction_bias: torch.Tensor | None,
        topk_weight: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> None:
        assert topk_ids.dtype == torch.int32
        seen_dtypes.append(topk_ids.dtype)
        vals, idx = torch.topk(gating_output.float(), k=topk, dim=-1)
        topk_weight.copy_(vals)
        topk_ids.copy_(idx.to(torch.int32))

    monkeypatch.setattr(
        custom_ops.ixf_ops, "moe_fused_topk_bias", _fake_moe_fused_topk_bias
    )

    logits = torch.tensor(
        [[1.0, 5.0, 3.0, 2.0], [9.0, 2.0, 4.0, 8.0]], dtype=torch.float32
    )
    is_padding = torch.tensor([False, True])
    token_expert_indices = torch.zeros((2, 2), dtype=torch.int32)

    for fn in (custom_ops.topk_softmax, custom_ops.topk_sigmoid):
        w = torch.empty((2, 2), dtype=torch.float32)
        ids = torch.empty((2, 2), dtype=torch.int64)
        fn(
            w,
            ids,
            token_expert_indices,
            logits,
            renormalize=True,
            is_padding=is_padding,
        )
        assert ids.dtype == torch.int64
        assert tuple(ids[0].tolist()) == (1, 2)
        assert tuple(ids[1].tolist()) == (-1, -1)
        assert torch.all(w[1] == 0.0)

        # Non-contiguous int32 output view must also copy back cleanly.
        nc_ids = torch.empty((2, 4), dtype=torch.int32)[:, ::2]
        assert not nc_ids.is_contiguous()
        fn(
            w,
            nc_ids,
            token_expert_indices,
            logits,
            renormalize=True,
            is_padding=is_padding,
        )
        assert tuple(nc_ids[0].tolist()) == (1, 2)
        assert tuple(nc_ids[1].tolist()) == (-1, -1)

    assert seen_dtypes == [torch.int32, torch.int32, torch.int32, torch.int32]


def test_qsa_shared_base_addr_hma_pool_separates_full_attn_and_side_cache_regions() -> (
    None
):
    from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        MambaSpec,
        MLAAttentionSpec,
    )

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.semantic_pairing import (
        build_mamba_hma_transfer_routes,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        IluNixlPushConnectorWorker,
    )

    num_blocks = 4
    page_stride = 1_310_720
    qsa_payload = 81_920

    # Real vLLM HMA shared KVCacheTensor: Mamba + FullAttention + QSA side-cache
    # all view the exact same base_addr (offset 0) with page_stride = 1,310,720.
    backing = torch.zeros(num_blocks * page_stride, dtype=torch.uint8)
    mamba_cache = backing.view(num_blocks, page_stride)
    main_cache = torch.empty(0, dtype=torch.bfloat16).set_(
        backing.untyped_storage(),
        0,
        (num_blocks, 1, 1280, 512),
        (page_stride // 2, 1280 * 512, 512, 1),
    )
    qsa_cache = torch.empty(0, dtype=torch.bfloat16).set_(
        backing.untyped_storage(),
        0,
        (num_blocks, 1, 320, 128),
        (page_stride // 2, 320 * 128, 128, 1),
    )
    assert mamba_cache.data_ptr() == main_cache.data_ptr() == qsa_cache.data_ptr()

    mamba_name = "language_model.model.layers.0.linear_attn"
    qsa_name = "language_model.model.layers.3.self_attn.indexer.compressed_key_cache"
    main_name = "language_model.model.layers.3.self_attn.attn"
    mamba_spec = MambaSpec(
        shapes=((8, 4), (4, 8, 8)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=1280,
        page_size_padded=page_stride,
    )
    qsa_spec = MLAAttentionSpec(
        block_size=1280,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
        page_size_padded=page_stride,
    )
    main_spec = FullAttentionSpec(
        block_size=1280,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.bfloat16,
    )

    class _FakeNixlWrapper:
        def __init__(self) -> None:
            self.released: list[int] = []
            self.next_handle = 10

        def release_dlist_handle(self, handle: int) -> None:
            self.released.append(handle)

        def get_xfer_descs(self, blocks_data: np.ndarray, mem_type: str):
            return (blocks_data.copy(), mem_type)

        def prep_xfer_dlist(self, agent_name: str, descs):
            self.next_handle += 1
            return self.next_handle

    worker = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    worker.engine_id = "p0"
    worker.tp_rank = 0
    worker.world_size = 2
    worker.use_host_buffer = False
    worker.nixl_memory_type = "VRAM"
    worker.nixl_wrapper = _FakeNixlWrapper()
    worker._layer_specs = {
        mamba_name: mamba_spec,
        qsa_name: qsa_spec,
        main_name: main_spec,
    }
    worker._physical_blocks_per_logical_kv_block = 1
    worker._logical_num_blocks = num_blocks
    worker.num_blocks = num_blocks
    worker.block_size = 1280
    worker.device_id = 0
    worker.packed_block_stride = 0
    worker._virtual_packed_regions = False
    worker._has_mamba = True
    worker._is_csa_linear = False
    worker._ple_region_index = None
    worker._ssm_region_indices = [0]
    worker._mamba_ssm_size = (64, 1024)
    worker._conv_decomp = SimpleNamespace(local_conv_offsets=((0, 64),))
    worker._transfer_layer_region_indices = ()
    worker.transfer_topo = TransferTopology(
        tp_rank=0,
        tp_size=2,
        block_size=1280,
        engine_id="p0",
        is_mla=False,
        total_num_kv_heads=1,
        attn_backends=[],
        dcp_size=1,
        tensor_shape=None,
        is_mamba=True,
    )
    worker.kv_cache_config = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=mamba_spec, layer_names=[mamba_name]),
            SimpleNamespace(kv_cache_spec=qsa_spec, layer_names=[qsa_name]),
            SimpleNamespace(kv_cache_spec=main_spec, layer_names=[main_name]),
        ],
        transfer_group_index_by_layer={mamba_name: 0, qsa_name: 1, main_name: 2},
        transfer_groups=[
            SimpleNamespace(layer_names=[mamba_name], host_resident=False),
            SimpleNamespace(layer_names=[qsa_name], host_resident=False),
            SimpleNamespace(layer_names=[main_name], host_resident=False),
        ],
    )

    kv_caches = {mamba_name: mamba_cache, qsa_name: qsa_cache, main_name: main_cache}
    reg_caches, padded_map = worker._normalize_padded_hma_kv_caches(kv_caches)
    assert set(reg_caches) == {mamba_name, main_name}
    assert padded_map == {}
    assert len(worker._deferred_padded_hma_regions) == 1

    base_addr = int(backing.data_ptr())
    worker._padded_block_len_by_addr = padded_map
    worker.kv_caches_base_addr = {"p0": {0: [base_addr]}}
    worker.block_len_per_layer = [page_stride]
    worker.block_stride_per_layer = [page_stride]
    worker.region_num_blocks = [num_blocks]
    worker.region_group_ids = [-1]
    worker.region_names = [mamba_name]
    worker.region_mem_types = ["DRAM"]
    worker._region_is_mla = [False]
    worker.region_members = [[mamba_name, main_name]]
    worker.dst_region_num_blocks = {"p0": [num_blocks]}
    worker.dst_region_group_ids = {"p0": [-1]}
    worker.dst_uses_region_group_mapping = {"p0": False}
    worker.dst_region_mem_types = {"p0": ["DRAM"]}
    worker.src_xfer_handles_by_block_size = {1280: 7}
    worker.device_kv_caches = kv_caches

    worker._append_deferred_padded_hma_regions()
    assert worker.nixl_wrapper.released == [7]
    assert worker.num_regions == 2
    assert worker.num_descs == 2 * num_blocks
    assert worker.block_len_per_layer == [page_stride, qsa_payload]
    assert worker.block_stride_per_layer == [page_stride, page_stride]
    assert worker._region_is_mla == [False, True]

    layer_region_ids = worker._build_layer_region_ids_from_kv_caches(kv_caches)
    assert layer_region_ids == {mamba_name: [0], main_name: [0], qsa_name: [1]}

    # Region 0 transfers full 1,310,720 B per block; Region 1 transfers 81,920 B per block;
    # SSM descriptors start at index 2 * num_blocks and only cover region 0.
    descs = worker.src_blocks_data
    assert descs.shape == (2 * num_blocks + 2 * num_blocks, 3)
    for blk in range(num_blocks):
        assert int(descs[blk, 0]) == base_addr + blk * page_stride
        assert int(descs[blk, 1]) == page_stride
        assert int(descs[num_blocks + blk, 0]) == base_addr + blk * page_stride
        assert int(descs[num_blocks + blk, 1]) == qsa_payload

    region_ids_by_group = worker._build_region_ids_by_group(layer_region_ids)
    transfer_regions = worker._build_hma_transfer_regions(
        layer_region_ids, region_ids_by_group
    )
    routes, fa_local, fa_remote, ssm_remote = build_mamba_hma_transfer_routes(
        [0, 1],
        [0, 1],
        transfer_regions,
        transfer_regions,
        num_local_groups=3,
        group_spec_types=(MambaSpec, MLAAttentionSpec, FullAttentionSpec),
        ssm_region_indices=[0],
    )
    assert fa_local == [1, 0]
    assert fa_remote == [1, 0]
    assert ssm_remote == [0]
    plan = compile_xfer_plan(
        local_num_blocks=num_blocks,
        remote_num_blocks=num_blocks,
        local_physical_per_logical=1,
        remote_physical_per_logical=1,
        block_size_ratio=1,
        num_local_fa_regions=2,
        num_remote_fa_regions=2,
        group_spec_types=(MambaSpec, MLAAttentionSpec, FullAttentionSpec),
        conv_decomp=worker._conv_decomp,
        routes=routes,
    )
    # Multi-block (blocks [0, 1]) descriptors for main_cache vs qsa_cache are disjoint!
    ssm_pair = plan.buckets[0].compute_desc_pair([1], [1])
    qsa_pair = plan.buckets[1].compute_desc_pair([0, 1], [0, 1])
    main_pair = plan.buckets[2].compute_desc_pair([0, 1], [0, 1])
    assert ssm_pair is not None and qsa_pair is not None and main_pair is not None
    assert qsa_pair[0].tolist() == [num_blocks + 0, num_blocks + 1]
    assert main_pair[0].tolist() == [0, 1]
    assert ssm_pair[0].tolist() == [2 * num_blocks + 1, 3 * num_blocks + 1]


def test_qsa_do_kv_cache_update_slices_dp_padded_keys_and_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_iluvatar.models.qwen4_exp.attention as qsa_attn

    captured: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], bool]] = []

    def _fake_qwen_qsa_kv_store(
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        backend: str,
    ) -> None:
        del key_cache, value_cache
        assert backend == "ixformer_native"
        captured.append(
            (
                tuple(key.shape),
                tuple(value.shape),
                tuple(slot_mapping.shape),
                slot_mapping.is_contiguous(),
            )
        )

    monkeypatch.setattr(qsa_attn, "qwen_qsa_kv_store", _fake_qwen_qsa_kv_store)
    impl = qsa_attn.Qwen4ExpQSAIxformerImpl(
        8, 256, 256**-0.5, 1, kv_cache_dtype="bfloat16"
    )
    kv_cache = torch.zeros((2, 1, 16, 512), dtype=torch.bfloat16)
    padded_k = torch.ones((12, 1, 256), dtype=torch.bfloat16)
    padded_v = torch.ones((12, 1, 256), dtype=torch.bfloat16)

    # Empty DP rank in padded eager prefill must not launch qwen_qsa_kv_store.
    impl.do_kv_cache_update(
        nn.Module(),
        padded_k,
        padded_v,
        kv_cache,
        torch.empty((0,), dtype=torch.int64),
    )
    assert captured == []

    # Shorter DP rank (5 actual tokens < 12 DP-padded tokens) with strided slot_mapping.
    strided_slots = torch.arange(10, dtype=torch.int64)[::2]
    assert not strided_slots.is_contiguous()
    impl.do_kv_cache_update(nn.Module(), padded_k, padded_v, kv_cache, strided_slots)
    assert captured == [((5, 1, 256), (5, 1, 256), (5,), True)]


def test_normalize_padded_hma_skips_glm5_kpool_tail_and_csa_linear() -> None:
    from vllm.v1.kv_cache_interface import KpoolTailSpec, MLAAttentionSpec

    backing = torch.zeros(4 * 4096, dtype=torch.uint8)
    tail_view = torch.empty(0, dtype=torch.bfloat16).set_(
        backing.untyped_storage(),
        0,
        (4, 2, 16, 8),
        (2048, 128, 8, 1),
    )
    unpadded_mla = torch.empty(0, dtype=torch.bfloat16).set_(
        backing.untyped_storage(),
        0,
        (4, 1, 16, 8),
        (2048, 128, 8, 1),
    )
    tail_spec = KpoolTailSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=8,
        head_size_v=0,
        dtype=torch.bfloat16,
        sliding_window=16,
        page_size_padded=4096,
    )
    mla_no_pad_spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.bfloat16,
    )

    worker = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    worker.use_host_buffer = False
    worker._is_csa_linear = False
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(architectures=["Qwen4ExpForCausalLM"])
    )
    worker._layer_specs = {"tail": tail_spec, "mla": mla_no_pad_spec}
    worker._physical_blocks_per_logical_kv_block = 1
    worker._logical_num_blocks = 4
    worker.kv_cache_config = SimpleNamespace(
        num_blocks=4,
        transfer_group_index_by_layer={"tail": 0, "mla": 1},
        transfer_groups=[
            SimpleNamespace(layer_names=["tail"], host_resident=False),
            SimpleNamespace(layer_names=["mla"], host_resident=False),
        ],
    )

    kv_in = {"tail": tail_view, "mla": unpadded_mla}
    out, padded_map = worker._normalize_padded_hma_kv_caches(kv_in)
    assert out is kv_in
    assert padded_map == {}
    assert worker._deferred_padded_hma_regions == []


def test_qsa_2pool_hma_real_register_kv_caches_extends_xfer_indices_and_isolates_ssm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    import vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration as reg_mod
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.semantic_pairing import (
        build_mamba_hma_transfer_routes,
    )

    num_blocks = 4
    page_stride = 1_310_720
    qsa_payload = 81_920

    # Pool 0: separate pure-Mamba backing.
    mamba_backing = torch.zeros(num_blocks * page_stride, dtype=torch.uint8)
    mamba_cache = mamba_backing.view(num_blocks, page_stride)

    # Pool 1: shared FullAttention + padded QSA side-cache backing at offset 0.
    fa_qsa_backing = torch.zeros(num_blocks * page_stride, dtype=torch.uint8)
    main_cache = torch.empty(0, dtype=torch.bfloat16).set_(
        fa_qsa_backing.untyped_storage(),
        0,
        (num_blocks, 1, 1280, 512),
        (page_stride // 2, 1280 * 512, 512, 1),
    )
    qsa_cache = torch.empty(0, dtype=torch.bfloat16).set_(
        fa_qsa_backing.untyped_storage(),
        0,
        (num_blocks, 1, 320, 128),
        (page_stride // 2, 320 * 128, 128, 1),
    )
    assert main_cache.data_ptr() == qsa_cache.data_ptr() != mamba_cache.data_ptr()

    mamba_name = "language_model.model.layers.0.linear_attn"
    qsa_name = "language_model.model.layers.3.self_attn.indexer.compressed_key_cache"
    main_name = "language_model.model.layers.3.self_attn.attn"
    mamba_spec = MambaSpec(
        shapes=((8, 4), (4, 8, 8), (32, 12), (2, 128)),
        dtypes=(torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16),
        block_size=1280,
        page_size_padded=page_stride,
    )
    qsa_spec = MLAAttentionSpec(
        block_size=1280,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
        page_size_padded=page_stride,
    )
    main_spec = FullAttentionSpec(
        block_size=1280,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.bfloat16,
    )

    class _FakeNixlWrapper:
        def __init__(self) -> None:
            self.nixl_mems = {"VRAM": 1, "DRAM": 2}
            self.released: list[int] = []
            self.reg_calls: list[tuple[Any, str]] = []
            self.next_handle = 20

        def get_reg_descs(self, ranges, mem_type: str):
            return (list(ranges), mem_type)

        def register_memory(self, descs, backends=None) -> None:
            self.reg_calls.append((descs, str(backends)))

        def get_xfer_descs(self, blocks_data: np.ndarray, mem_type: str):
            return (blocks_data.copy(), mem_type)

        def prep_xfer_dlist(self, agent_name: str, descs):
            self.next_handle += 1
            return self.next_handle

        def release_dlist_handle(self, handle: int) -> None:
            self.released.append(handle)

        def get_agent_metadata(self) -> bytes:
            return b"fake-agent-meta"

    import vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker as nixl_base_mod

    monkeypatch.setattr(
        nixl_base_mod,
        "compute_nixl_compatibility_hash",
        lambda *_a, **_k: "base-hash",
    )
    monkeypatch.setattr(
        reg_mod, "compute_nixl_compatibility_hash", lambda *_a, **_k: "base-hash"
    )
    monkeypatch.setattr(
        reg_mod, "compute_ilu_push_compatibility_hash", lambda *_a, **_k: "ilu-hash"
    )

    worker = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    worker.engine_id = "d0"
    worker.tp_rank = 0
    worker.world_size = 2
    worker.transfer_tp_rank = 0
    worker.transfer_tp_size = 2
    worker.pp_rank = 0
    worker.pp_size = 1
    worker.pp_world_size = 1
    worker.pp_split = "4"
    worker.dcp_size = 1
    worker.pcp_size = 1
    worker.use_mla = False
    worker._has_mamba = True
    worker._is_csa_linear = False
    worker._has_packed_cache = False
    worker._supports_pp_hma = False
    worker._is_hma_required = True
    worker._host_staging_producer = False
    worker._hetero_cfg = SimpleNamespace(enabled=False, decode_block_size=0)
    worker._wire_plan = None
    worker.use_host_buffer = False
    worker.kv_buffer_device = "cuda"
    worker.host_xfer_buffers = {}
    worker.kv_cache_layout = "LBHNC"
    worker.host_buffer_kv_cache_layout = "LBHNC"
    worker.backend_name = "QWEN4_EXP_QSA_IXFORMER"
    worker.attn_backends = []
    worker.nixl_memory_type = "DRAM"
    worker.nixl_backends = ["UCX"]
    worker.nixl_wrapper = _FakeNixlWrapper()
    worker._registered_descs = []
    worker.device_id = 0
    worker._cuda_device_id = 0
    worker.block_size = 1280
    worker.num_blocks = num_blocks
    worker._logical_num_blocks = num_blocks
    worker._physical_blocks_per_logical_kv_block = 1
    worker.packed_block_stride = 0
    worker._virtual_packed_regions = False
    worker.dsv41_layout = None
    worker._mamba_ssm_size = (64, 1024)
    worker._conv_decomp = SimpleNamespace(local_conv_offsets=((0, 64),))
    worker._group_spec_types = (MambaSpec, MLAAttentionSpec, FullAttentionSpec)
    worker._layer_specs = {
        mamba_name: mamba_spec,
        qsa_name: qsa_spec,
        main_name: main_spec,
    }
    worker.model_config = SimpleNamespace(
        get_total_num_kv_heads=lambda: 2,
        get_total_num_hidden_layers=lambda: 4,
        architectures=["Qwen4ExpForCausalLM"],
    )
    worker.kv_transfer_config = SimpleNamespace(
        kv_connector="IluNixlPushConnector",
        kv_role="kv_consumer",
        is_kv_producer=False,
        is_kv_consumer=True,
    )
    worker.vllm_config = SimpleNamespace(
        model_config=worker.model_config,
        cache_config=SimpleNamespace(cache_dtype="auto"),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        speculative_config=None,
        kv_transfer_config=worker.kv_transfer_config,
    )
    worker.kv_cache_config = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=mamba_spec, layer_names=[mamba_name]),
            SimpleNamespace(kv_cache_spec=qsa_spec, layer_names=[qsa_name]),
            SimpleNamespace(kv_cache_spec=main_spec, layer_names=[main_name]),
        ],
        transfer_group_index_by_layer={mamba_name: 0, qsa_name: 1, main_name: 2},
        transfer_groups=[
            SimpleNamespace(
                kv_cache_spec=mamba_spec, layer_names=[mamba_name], host_resident=False
            ),
            SimpleNamespace(
                kv_cache_spec=qsa_spec, layer_names=[qsa_name], host_resident=False
            ),
            SimpleNamespace(
                kv_cache_spec=main_spec, layer_names=[main_name], host_resident=False
            ),
        ],
    )
    worker.block_len_per_layer = []
    worker.block_stride_per_layer = []
    worker.region_group_ids = []
    worker.region_names = []
    worker.region_num_blocks = []
    worker.region_mem_types = []
    worker._region_is_mla = []
    worker._ssm_region_indices = []
    worker._scratch_region_indices = []
    worker._ple_region_index = None
    worker.region_members = []
    worker._transfer_layer_names = ()
    worker._transfer_layer_region_indices = ()
    worker._transfer_layer_group_ids = ()
    worker.kv_caches_base_addr = {"d0": {}}
    worker.dst_num_blocks = {}
    worker.dst_region_num_blocks = {}
    worker.dst_region_group_ids = {}
    worker.dst_uses_region_group_mapping = {}
    worker.dst_region_mem_types = {}
    worker.src_xfer_handles_by_block_size = {}
    worker.layer_region_ids = {}
    worker._start_push_writer = lambda: None
    # Force layer-name routing tables to be populated during NixlBaseConnectorWorker.register_kv_caches
    # so _append_deferred_padded_hma_regions must extend _transfer_layer_{region_indices,names,group_ids}
    # in lockstep before recomputing num_descs and re-registering local descriptors.
    worker._tracks_region_layers = lambda: True
    worker._requires_layer_name_routing = lambda: True

    kv_caches = {mamba_name: mamba_cache, qsa_name: qsa_cache, main_name: main_cache}
    worker.register_kv_caches(kv_caches)

    assert worker.num_regions == 3
    assert worker.num_descs == 3 * num_blocks
    assert worker._ssm_region_indices == [0]
    assert worker._transfer_layer_region_indices == (0, 1, 2)
    assert worker._transfer_layer_names == (mamba_name, main_name, qsa_name)
    assert worker._transfer_layer_group_ids == (0, 2, 1)
    assert worker.layer_region_ids == {mamba_name: [0], main_name: [1], qsa_name: [2]}
    assert worker.block_len_per_layer == [page_stride, page_stride, qsa_payload]
    assert worker.block_stride_per_layer == [page_stride, page_stride, page_stride]

    # 3 FA regions (3 * num_blocks) + 1 SSM region * (1 conv + 1 ssm + 2 aux = 4 sub-regions * num_blocks).
    descs = worker.src_blocks_data
    assert descs.shape == (3 * num_blocks + 4 * num_blocks, 3)
    mamba_ptr = int(mamba_backing.data_ptr())
    fa_ptr = int(fa_qsa_backing.data_ptr())
    for blk in range(num_blocks):
        assert tuple(descs[blk, :2].tolist()) == (
            mamba_ptr + blk * page_stride,
            page_stride,
        )
        assert tuple(descs[num_blocks + blk, :2].tolist()) == (
            fa_ptr + blk * page_stride,
            page_stride,
        )
        assert tuple(descs[2 * num_blocks + blk, :2].tolist()) == (
            fa_ptr + blk * page_stride,
            qsa_payload,
        )

    routes, fa_local, fa_remote, ssm_remote = build_mamba_hma_transfer_routes(
        [0, 1, 2],
        [0, 1, 2],
        worker.transfer_regions,
        worker.transfer_regions,
        num_local_groups=3,
        group_spec_types=worker._group_spec_types,
        ssm_region_indices=worker._ssm_region_indices,
    )
    assert fa_local == [2, 1]
    assert fa_remote == [2, 1]
    assert ssm_remote == [0]
    plan = compile_xfer_plan(
        local_num_blocks=num_blocks,
        remote_num_blocks=num_blocks,
        local_physical_per_logical=1,
        remote_physical_per_logical=1,
        block_size_ratio=1,
        num_local_fa_regions=worker.num_regions,
        num_remote_fa_regions=len(fa_remote),
        group_spec_types=worker._group_spec_types,
        conv_decomp=worker._conv_decomp,
        local_cumsum=worker._local_desc_cumsum,
        routes=routes,
        num_mamba_aux_states=len(worker._resolve_mamba_aux_sizes()),
    )
    ssm_pair = plan.buckets[0].compute_desc_pair([1], [1])
    qsa_pair = plan.buckets[1].compute_desc_pair([0, 1], [0, 1])
    main_pair = plan.buckets[2].compute_desc_pair([0, 1], [0, 1])
    assert ssm_pair is not None and qsa_pair is not None and main_pair is not None
    assert main_pair[0].tolist() == [num_blocks + 0, num_blocks + 1]
    assert qsa_pair[0].tolist() == [2 * num_blocks + 0, 2 * num_blocks + 1]
    assert ssm_pair[0].tolist() == [
        3 * num_blocks + 1,
        4 * num_blocks + 1,
        5 * num_blocks + 1,
        6 * num_blocks + 1,
    ]

    # Also verify _append_deferred_padded_hma_regions snapshots initially empty
    # _ssm_region_indices before appending deferred pure-FA regions.
    worker._ssm_region_indices = []
    worker._transfer_layer_region_indices = (0,)
    worker._transfer_layer_names = (mamba_name,)
    worker._transfer_layer_group_ids = (0,)
    worker.kv_caches_base_addr["d0"][0] = [fa_ptr]
    worker.block_len_per_layer = [page_stride]
    worker.block_stride_per_layer = [page_stride]
    worker.region_num_blocks = [num_blocks]
    worker.region_group_ids = [-1]
    worker.region_names = [mamba_name]
    worker.region_mem_types = ["DRAM"]
    worker._region_is_mla = [False]
    worker.region_members = [[mamba_name, main_name]]
    worker._deferred_padded_hma_regions = [
        (fa_ptr, qsa_payload, page_stride, num_blocks, True, "DRAM", [qsa_name], [1])
    ]
    worker._append_deferred_padded_hma_regions()
    assert worker._ssm_region_indices == [0]
    assert worker._transfer_layer_region_indices == (0, 1)
    assert worker._transfer_layer_names == (mamba_name, qsa_name)
    assert worker._transfer_layer_group_ids == (0, 1)
    assert worker.num_descs == 2 * num_blocks
    assert worker.src_blocks_data.shape == (2 * num_blocks + 4 * num_blocks, 3)


def test_hetero_tp_hybrid_mla_full_attn_mamba_splits_and_follower_ranks() -> None:
    from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
        TPMapping,
        compute_tp_mapping,
    )
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_worker import (
        _sharded_attention_group_idx,
    )

    group_specs = (MambaSpec, MLAAttentionSpec, FullAttentionSpec)
    assert _sharded_attention_group_idx(group_specs) == 2
    assert _sharded_attention_group_idx((MambaSpec, MLAAttentionSpec)) == 1

    num_blocks = 2
    fa_len = 655_360
    qsa_len = 81_920
    mamba_stride = 1_310_720

    def _make_worker(tp_rank: int, tp_size: int) -> IluNixlPushConnectorWorker:
        w = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
        w.engine_id = f"p{tp_rank}"
        w.tp_rank = tp_rank
        w.world_size = tp_size
        w.device_id = 0
        w.block_size = 1280
        w.num_blocks = num_blocks
        w._logical_num_blocks = num_blocks
        w._physical_blocks_per_logical_kv_block = 1
        w.packed_block_stride = 0
        w._has_mamba = True
        w._is_hma_required = True
        w._is_csa_linear = False
        w._ple_region_index = None
        w._ssm_region_indices = [0]
        w._group_spec_types = group_specs
        w._layer_specs = {
            "layers.0.linear_attn": MambaSpec(
                block_size=1280,
                shapes=((8, 4), (4, 8, 8), (32, 12), (2, 128)),
                dtypes=(torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16),
            )
        }
        w._conv_decomp = SimpleNamespace(local_conv_offsets=((0, 64),))
        w._mamba_ssm_size = (64, 512)
        # Region 0: main FullAttention (sharded across KV heads); Region 1: QSA MLA (replicated).
        w.num_regions = 2
        w.block_len_per_layer = [fa_len, qsa_len]
        w.block_stride_per_layer = [mamba_stride, mamba_stride]
        w.region_num_blocks = [num_blocks, num_blocks]
        w._region_is_mla = [False, True]
        w._transfer_layer_region_indices = ()
        w.transfer_topo = TransferTopology(
            tp_rank=tp_rank,
            tp_size=tp_size,
            block_size=1280,
            engine_id=w.engine_id,
            is_mla=False,
            is_mamba=True,
            total_num_kv_heads=2,
            attn_backends=[],
        )
        w.tp_mappings = {}
        return w

    # 1. P_TP=4 -> D_TP=2 (total_num_kv_heads=2): test all 4 P ranks 0..3 including follower ranks 1, 3.
    d2_meta = IluNixlPushAgentMetadata(
        engine_id="d0",
        agent_metadata=b"",
        kv_caches_base_addr=[200_000, 500_000],
        num_blocks=num_blocks,
        block_lens=[fa_len, qsa_len],
        block_strides=[mamba_stride, mamba_stride],
        attn_backend_name="QWEN4_EXP_QSA_IXFORMER",
        kv_cache_layout="LBHNC",
        block_size=1280,
        ssm_sizes=(128, 1024),
        physical_blocks_per_logical_kv_block=1,
        device_id=1,
    )
    for d_rank, expected_attn, expected_ssm in (
        (0, (0,), (0, 1)),
        (1, (2,), (2, 3)),
    ):
        d_topo = TransferTopology(
            tp_rank=d_rank,
            tp_size=2,
            block_size=1280,
            engine_id="d0",
            is_mla=False,
            is_mamba=True,
            total_num_kv_heads=2,
            attn_backends=[],
        )
        d_plan = compute_tp_mapping(d_topo, 4, group_specs)
        assert d_plan.source_ranks_per_group == (
            expected_ssm,
            expected_attn,
            expected_attn,
        )

    for p_rank in range(4):
        w = _make_worker(p_rank, 4)
        target_d = p_rank // 2
        plan = compute_tp_mapping(w.transfer_topo, 2, group_specs)
        assert plan.all_source_ranks == (target_d,)
        assert plan.rank_offset_factor == 0
        w.tp_mappings["d0"] = plan
        assert w._remote_transfer_regions("d0", d2_meta, [0, 1], [0, 1]) == [
            (0, fa_len, 0),
            (1, qsa_len, 0),
        ]

        if p_rank in (1, 3):
            # Follower rank where GQA dedup leaves 0 attention target ranks while SSM stays active.
            follower_plan = TPMapping(
                source_ranks_per_group=((target_d,), (), ()),
                all_source_ranks=(target_d,),
                rank_to_attention_slot={},
                rank_offset_factor=99,
            )
            w.tp_mappings["d0"] = follower_plan
            assert w._remote_transfer_regions("d0", d2_meta, [0, 1], [0, 1]) == [
                (0, fa_len, 0),
                (1, qsa_len, 0),
            ]
            fa_remote = w._build_fa_remote(follower_plan, d2_meta, block_size_ratio=1)
            assert fa_remote.shape == (2 * num_blocks, 3)
            assert tuple(fa_remote[0, :2].tolist()) == (200_000, fa_len)
            assert tuple(fa_remote[num_blocks, :2].tolist()) == (500_000, qsa_len)

            fa_local = w._build_fa_local([100_000, 400_000], block_size_ratio=1)
            ssm_local = w._build_mamba_local([100_000])
            full_src = np.concatenate([fa_local, ssm_local])
            splits = list(
                w._build_local_splits_from_plan(
                    follower_plan, full_src, num_fa_descs=len(fa_local)
                )
            )
            assert len(splits) == 1
            assert splits[0][0] == (100_000, fa_len, 0)
            assert splits[0][num_blocks] == (400_000, qsa_len, 0)

    # 2. (MambaSpec, MLAAttentionSpec, FullAttentionSpec) under P_TP=2 -> D_TP=1
    #    and heterogeneous group split counts (MLA=1 rank vs FullAttention=2 ranks).
    d1_meta = IluNixlPushAgentMetadata(
        engine_id="d1",
        agent_metadata=b"",
        kv_caches_base_addr=[800_000, 950_000],
        num_blocks=num_blocks,
        block_lens=[2 * fa_len, qsa_len],
        block_strides=[2 * mamba_stride, 2 * mamba_stride],
        attn_backend_name="QWEN4_EXP_QSA_IXFORMER",
        kv_cache_layout="LBHNC",
        block_size=1280,
        ssm_sizes=(128, 1024),
        physical_blocks_per_logical_kv_block=1,
        device_id=0,
    )
    for p_rank in range(2):
        w = _make_worker(p_rank, 2)
        plan = compute_tp_mapping(w.transfer_topo, 1, group_specs)
        w.tp_mappings["d1"] = plan
        # FullAttention offsets by p_rank * fa_len into D_TP=1; QSA MLA stays replicated at offset 0.
        assert w._remote_transfer_regions("d1", d1_meta, [0, 1], [0, 1]) == [
            (0, fa_len, p_rank * fa_len),
            (1, qsa_len, 0),
        ]

    # When MLA group 1 has 1 target rank while FullAttention group 2 has 2 target ranks,
    # _sharded_attention_group_idx must pick FullAttention (index 2) rather than MLA (index 1).
    w_d1 = _make_worker(0, 1)
    w_d1.block_len_per_layer = [2 * fa_len, qsa_len]
    hybrid_split_plan = TPMapping(
        source_ranks_per_group=((0, 1), (0,), (0, 1)),
        all_source_ranks=(0, 1),
        rank_to_attention_slot={0: 0, 1: 1},
        rank_offset_factor=0,
    )
    w_d1.tp_mappings["p2"] = hybrid_split_plan
    assert w_d1._remote_transfer_regions("p2", d2_meta, [0, 1], [0, 1]) == [
        (0, fa_len, 0),
        (1, qsa_len, 0),
    ]
    fa_remote_d1 = w_d1._build_fa_remote(hybrid_split_plan, d2_meta, block_size_ratio=1)
    assert tuple(fa_remote_d1[0, :2].tolist()) == (200_000, fa_len)
    assert tuple(fa_remote_d1[num_blocks, :2].tolist()) == (500_000, qsa_len)

    fa_local_d1 = w_d1._build_fa_local([100_000, 400_000], block_size_ratio=1)
    ssm_local_d1 = w_d1._build_mamba_local([100_000])
    splits_d1 = list(
        w_d1._build_local_splits_from_plan(
            hybrid_split_plan,
            np.concatenate([fa_local_d1, ssm_local_d1]),
            num_fa_descs=len(fa_local_d1),
        )
    )
    assert len(splits_d1) == 2
    # FullAttention region 0 splits into [0, fa_len) and [fa_len, 2*fa_len); QSA region 1 stays full qsa_len.
    assert splits_d1[0][0] == (100_000, fa_len, 0)
    assert splits_d1[1][0] == (100_000 + fa_len, fa_len, 0)
    assert splits_d1[0][num_blocks] == (400_000, qsa_len, 0)
    assert splits_d1[1][num_blocks] == (400_000, qsa_len, 0)


def test_qsa_carry_persist_is_cudagraph_safe_and_suppresses_mtp_multistep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head_dim = 128
    host = SimpleNamespace(
        prefix="gdn.0",
        qsa_carry_window=torch.zeros((4, 9, head_dim), dtype=torch.bfloat16),
    )
    indexer = QSAIndexer.__new__(QSAIndexer)
    nn.Module.__init__(indexer)
    indexer.index_head_dim = head_dim
    indexer.pool_row = 0
    indexer.state_host = host

    carry = QSAPoolCarry(
        acc=torch.zeros((1, 4, head_dim), dtype=torch.float32),
        raw_history=torch.zeros((1, 4, 7, head_dim), dtype=torch.bfloat16),
        state_indices=torch.tensor([-1, -1], dtype=torch.int32),
        host_block_ids=torch.tensor([[0, 2, 3, 0]], dtype=torch.int32),
    )
    indexer.pool_carry = carry
    committed_acc = torch.linspace(1.0, 2.0, steps=head_dim, dtype=torch.float32)
    committed_hist = torch.full((7, head_dim), 3.0, dtype=torch.bfloat16)
    carry.acc[0, 1].copy_(committed_acc)
    carry.raw_history[0, 1].copy_(committed_hist)

    # Capture-like dummy inputs (all -1) execute the scatter into NULL_BLOCK_ID (0)
    # without touching live request blocks (2, 3).
    indexer._persist_carry_to_host(carry, num_reqs=2)
    assert torch.count_nonzero(host.qsa_carry_window[2]).item() == 0
    assert torch.count_nonzero(host.qsa_carry_window[3]).item() == 0

    # Replay with active slot 1 + padded slot -1 writes block 2 cleanly.
    carry.state_indices.copy_(torch.tensor([1, -1], dtype=torch.int32))
    indexer._persist_carry_to_host(carry, num_reqs=2)
    restored_acc = (
        host.qsa_carry_window[2, :2, :]
        .reshape(1, -1)
        .contiguous()
        .view(torch.float32)
        .squeeze(0)
    )
    assert torch.equal(restored_acc, committed_acc)
    assert torch.equal(host.qsa_carry_window[2, 2:, :], committed_hist)
    assert torch.count_nonzero(host.qsa_carry_window[3]).item() == 0

    # MTP multi-step draft decode (spec_step_idx > 0) must not overwrite host block 2.
    mtp_model = Qwen4ExpMultiTokenPredictor.__new__(Qwen4ExpMultiTokenPredictor)
    nn.Module.__init__(mtp_model)
    mtp_model.mtp_start_layer_idx = 40
    mtp_model.num_mtp_layers = 1
    mtp_model.hc_count = 4
    mtp_model.hidden_size = 8

    seen_persist_flags: list[bool] = []

    class _FakeLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = SimpleNamespace(indexer=indexer)

        def forward(self, hidden_states, prev_block_output, prev_injection, **_kwargs):
            seen_persist_flags.append(carry.persist_enabled)
            # Mutate carry like a draft step and attempt persistence.
            carry.raw_history[0, 1].fill_(99.0)
            indexer._persist_carry_to_host(carry, num_reqs=2)
            return hidden_states, prev_block_output, prev_injection

    mtp_model.embed_tokens = lambda ids: torch.zeros(
        (ids.shape[0], 8), dtype=torch.bfloat16
    )
    mtp_model.pre_fc_norm_embedding = lambda x: x
    mtp_model.fc_embedding = lambda x: x
    mtp_model.pre_fc_norm_hidden = lambda x: x
    mtp_model.fc_hidden = lambda x: x
    mtp_model.register_buffer(
        "_embed_injection", torch.zeros((4, 4), dtype=torch.bfloat16), persistent=False
    )
    mtp_model.layers = nn.ModuleDict({"40": _FakeLayer()})
    mtp_model.hyper_connection_mixer = SimpleNamespace(
        combine_and_mix=lambda h, b, inj: (h, h, None)
    )

    mtp_model.forward(
        input_ids=torch.zeros(2, dtype=torch.int64),
        positions=torch.zeros(2, dtype=torch.int64),
        hidden_states=torch.zeros((2, 32), dtype=torch.bfloat16),
        spec_step_idx=1,
    )
    assert seen_persist_flags == [False]
    assert carry.persist_enabled is True
    # Host block 2 still holds the committed prefill history (3.0), not draft 99.0.
    assert torch.equal(host.qsa_carry_window[2, 2:, :], committed_hist)


def test_hetero_tp_push_group_routing_and_follower_skip_no_overlap() -> None:
    from vllm.distributed.kv_transfer.kv_connector.utils import (
        EngineTransferInfo,
        TransferTopology,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
        compute_tp_mapping,
    )
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    group_specs = (MambaSpec, MLAAttentionSpec, FullAttentionSpec)
    aux_sizes = (768, 2304)
    conv_decomp = SimpleNamespace(
        local_conv_offsets=[(0, 32), (32, 32), (64, 32)],
        remote_conv_offsets=lambda local_offset, tp_ratio: [
            (local_offset * 32, 32),
            (64 + local_offset * 32, 32),
            (128 + local_offset * 32, 32),
        ],
    )

    def _make_push_worker(
        p_rank: int, p_tp: int, d_tp: int, total_kv_heads: int = 2
    ) -> tuple[IluNixlPushConnectorWorker, list[tuple[int, list[list[int]]]]]:
        w = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
        w.tp_rank = p_rank
        w.world_size = p_tp
        w.use_mla = False
        w.device_id = p_rank
        w._has_mamba = True
        w._is_csa_linear = False
        w._mamba_aux_sizes = aux_sizes
        w._mamba_ssm_size = (96, 512)
        w._conv_decomp = conv_decomp
        w._group_spec_types = group_specs
        w._logical_num_blocks = 2
        w._physical_blocks_per_logical_kv_block = 1
        w._wire_plan = None
        w._empty_producer_rank = False
        w._inactive_remote_keys = {}
        w._sending_transfers_lock = threading.Lock()
        w._sending_transfers = {"req-1": []}
        w._send_failures = set()
        w._report_source_write = lambda *_a, **_k: None
        w._uses_region_mapped_xfer = lambda _eid: True

        topo = TransferTopology(
            tp_rank=p_rank,
            tp_size=p_tp,
            block_size=1280,
            engine_id=f"p{p_rank}",
            is_mla=False,
            is_mamba=True,
            total_num_kv_heads=total_kv_heads,
            attn_backends=["QWEN4_EXP_QSA_IXFORMER"],
            dcp_size=1,
        )
        topo.register_remote_engine(
            "d",
            EngineTransferInfo(
                remote_tp_size=d_tp,
                remote_block_size=1280,
                remote_block_len=4096,
                remote_physical_blocks_per_logical=1,
            ),
        )
        w.transfer_topo = topo
        plan = compute_tp_mapping(topo, d_tp, group_specs)
        w.tp_mappings = {"d": plan}
        w._remote_agents = {"d": {r: f"agent-{r}" for r in plan.all_source_ranks}}
        w.dst_xfer_side_handles = {"d": {r: 100 + r for r in plan.all_source_ranks}}
        w.src_xfer_handles_by_block_size = {1280: 1}
        w._local_xfer_handle = lambda _bs: 1
        w.src_xfer_handles_by_tp_ratio = {
            (topo.tp_ratio(d_tp), 1280): [
                10 + i for i in range(len(plan.all_source_ranks))
            ]
        }

        recorded: list[tuple[int, list[list[int]]]] = []

        def _fake_xfer_blocks(**kwargs):
            rs = kwargs["read_spec"]
            recorded.append((rs.remote_rank, rs.local_block_ids))
            return None

        w._xfer_blocks = _fake_xfer_blocks
        return w, recorded

    meta = SimpleNamespace(
        remote=SimpleNamespace(
            engine_id="d",
            request_id="req-1",
            block_ids=[[1], [1], [1]],
        ),
        local_block_ids=[[1], [1], [1]],
        local_physical_block_ids=[[1], [1], [1]],
        remote_block_starts=[0, 0, 0],
        chunk_block_offsets=None,
    )

    # 1. P_TP=2 -> D_TP=4 with K=2: P0 must push ALL 3 groups (Mamba, QSA MLA, FA)
    #    to BOTH D0 and D1 (D1 is a KV-head replica, never dropped).
    w_2to4, rec_2to4 = _make_push_worker(p_rank=0, p_tp=2, d_tp=4, total_kv_heads=2)
    w_2to4._xfer_blocks_for_req("req-1", meta)
    assert rec_2to4 == [
        (0, [[1], [1], [1]]),
        (1, [[1], [1], [1]]),
    ]

    # 2. P_TP=1 -> D_TP=4 with K=2: P0 pushes all 3 groups to all 4 D ranks,
    #    slicing KV head 0 for (D0, D1) and KV head 1 for (D2, D3), and passes
    #    HMA handshake region-length validation despite tp_ratio=-4 != kv_head_ratio=-2.
    w_1to4, rec_1to4 = _make_push_worker(p_rank=0, p_tp=1, d_tp=4, total_kv_heads=2)
    w_1to4._xfer_blocks_for_req("req-1", meta)
    assert rec_1to4 == [(r, [[1], [1], [1]]) for r in range(4)]

    w_1to4._ple_region_index = None
    w_1to4._fa_desc_replicated = lambda n: [False, False, True, True][:n]
    fa_and_qsa = np.asarray(
        [[50000, 2048, 0], [52048, 2048, 0], [60000, 512, 0], [60512, 512, 0]],
        dtype=np.uint64,
    )
    ssm_descs_1to4 = np.asarray(
        [[70000 + i * 256, 256, 0] for i in range(6 * 2)], dtype=np.uint64
    )
    splits_1to4 = list(
        w_1to4._build_local_splits_from_plan(
            w_1to4.tp_mappings["d"],
            np.concatenate([fa_and_qsa, ssm_descs_1to4]),
            num_fa_descs=4,
        )
    )
    assert len(splits_1to4) == 4
    # D0 & D1 receive KV head 0 (offset +0, len 1024); D2 & D3 receive KV head 1 (+1024, len 1024).
    assert splits_1to4[0][:4] == [
        (50000, 1024, 0),
        (52048, 1024, 0),
        (60000, 512, 0),
        (60512, 512, 0),
    ]
    assert splits_1to4[1][:4] == splits_1to4[0][:4]
    assert splits_1to4[2][:4] == [
        (51024, 1024, 0),
        (53072, 1024, 0),
        (60000, 512, 0),
        (60512, 512, 0),
    ]
    assert splits_1to4[3][:4] == splits_1to4[2][:4]

    # HMA region-length handshake accepts GQA kv_head_ratio=-2 (1->4) and +2 (4->1)
    # on FA + HMA-padded Mamba while rejecting mismatched FA sizes.
    hma_routes = [
        HmaTransferRoute(
            local_group_idx=0,
            remote_group_idx=0,
            is_ssm=True,
            raw_local_region_ids=[0],
            raw_remote_region_ids=[0],
            local_desc_region_ids=np.asarray([0], dtype=np.int64),
            remote_desc_region_ids=np.asarray([0], dtype=np.int64),
        ),
        HmaTransferRoute(
            local_group_idx=1,
            remote_group_idx=1,
            is_ssm=False,
            raw_local_region_ids=[1],
            raw_remote_region_ids=[1],
            local_desc_region_ids=np.asarray([1], dtype=np.int64),
            remote_desc_region_ids=np.asarray([1], dtype=np.int64),
        ),
        HmaTransferRoute(
            local_group_idx=2,
            remote_group_idx=2,
            is_ssm=False,
            raw_local_region_ids=[2],
            raw_remote_region_ids=[2],
            local_desc_region_ids=np.asarray([2], dtype=np.int64),
            remote_desc_region_ids=np.asarray([2], dtype=np.int64),
        ),
    ]
    w_1to4._is_region_replicated = lambda rid: rid == 1
    w_1to4.block_len_per_layer = [4096, 512, 4096]
    d4_meta = SimpleNamespace(
        block_size=1280, block_lens=[2048, 512, 2048], transfer_regions=None
    )
    w_1to4._validate_pp_hma_region_lengths(
        d4_meta,
        [np.asarray([0]), np.asarray([1]), np.asarray([2])],
        [np.asarray([0]), np.asarray([1]), np.asarray([2])],
        [0, 1, 2],
        remote_tp_size=4,
        routes=hma_routes,
    )
    bad_d4_meta = SimpleNamespace(
        block_size=1280, block_lens=[2048, 512, 1024], transfer_regions=None
    )
    with pytest.raises(AssertionError, match="selected region size must match"):
        w_1to4._validate_pp_hma_region_lengths(
            bad_d4_meta,
            [np.asarray([0]), np.asarray([1]), np.asarray([2])],
            [np.asarray([0]), np.asarray([1]), np.asarray([2])],
            [0, 1, 2],
            remote_tp_size=4,
            routes=hma_routes,
        )

    w_4to1, _ = _make_push_worker(p_rank=0, p_tp=4, d_tp=1, total_kv_heads=2)
    w_4to1._is_region_replicated = lambda rid: rid == 1
    w_4to1.block_len_per_layer = [2048, 512, 2048]
    d1_meta = SimpleNamespace(
        block_size=1280, block_lens=[4096, 512, 4096], transfer_regions=None
    )
    w_4to1._validate_pp_hma_region_lengths(
        d1_meta,
        [np.asarray([0]), np.asarray([1]), np.asarray([2])],
        [np.asarray([0]), np.asarray([1]), np.asarray([2])],
        [0, 1, 2],
        remote_tp_size=1,
        routes=hma_routes,
    )

    # 3. P_TP=4 -> D_TP=2 with K=2:
    #    - Leader P0 pushes Mamba (with aux) + QSA MLA + FA to D0.
    #    - Follower P1 pushes ONLY Mamba (conv+ssm, skipping aux) and skips QSA MLA + duplicate FA.
    d2_meta = IluNixlPushAgentMetadata(
        engine_id="d",
        agent_metadata=b"",
        kv_caches_base_addr=[200_000],
        num_blocks=2,
        block_lens=[4096],
        block_strides=[4096],
        attn_backend_name="QWEN4_EXP_QSA_IXFORMER",
        kv_cache_layout="LBHNC",
        block_size=1280,
        ssm_sizes=(192, 1024),
        physical_blocks_per_logical_kv_block=1,
        device_id=0,
        mamba_aux_sizes=aux_sizes,
    )
    w_p0, rec_p0 = _make_push_worker(p_rank=0, p_tp=4, d_tp=2, total_kv_heads=2)
    w_p1, rec_p1 = _make_push_worker(p_rank=1, p_tp=4, d_tp=2, total_kv_heads=2)
    w_p0._xfer_blocks_for_req("req-1", meta)
    w_p1._xfer_blocks_for_req("req-1", meta)
    assert rec_p0 == [(0, [[1], [1], [1]])]
    assert rec_p1 == [(0, [[1], [], []])]

    # Remote Mamba descriptors and compiled plan: P0 emits 6 subs (3 conv + 1 ssm + 2 aux),
    # while follower P1 emits 4 subs (3 conv + 1 ssm, zero duplicate aux RDMA writes).
    mamba_p0 = w_p0._build_pp_mamba_remote(d2_meta, [0], remote_tp_size=2)
    mamba_p1 = w_p1._build_pp_mamba_remote(d2_meta, [0], remote_tp_size=2)
    assert mamba_p0.shape == (6 * 2, 3)
    assert mamba_p1.shape == (4 * 2, 3)

    route = HmaTransferRoute(
        local_group_idx=0,
        remote_group_idx=0,
        is_ssm=True,
        raw_local_region_ids=[0, 1],
        raw_remote_region_ids=[0, 1],
        local_desc_region_ids=np.asarray([0, 1], dtype=np.int64),
        remote_desc_region_ids=np.asarray([0, 1], dtype=np.int64),
    )
    plan_p1 = compile_xfer_plan(
        local_num_blocks=2,
        remote_num_blocks=2,
        local_physical_per_logical=1,
        remote_physical_per_logical=1,
        block_size_ratio=1,
        num_local_fa_regions=1,
        num_remote_fa_regions=1,
        group_spec_types=group_specs,
        conv_decomp=conv_decomp,
        routes=[route],
        num_mamba_aux_states=2,
        skip_mamba_aux=True,
    )
    # Local bases step by stride 6*2=12 per SSM region while picking only first 4 subs;
    # remote bases step by stride 4*2=8 per SSM region.
    assert plan_p1.buckets[0].local_bases.ravel().tolist() == [
        2,
        4,
        6,
        8,
        14,
        16,
        18,
        20,
    ]
    assert plan_p1.buckets[0].remote_bases.ravel().tolist() == [
        2,
        4,
        6,
        8,
        10,
        12,
        14,
        16,
    ]


def test_deferred_hma_multilayer_xfer_indices_and_uncovered_conflict_guard() -> None:
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    worker = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    worker._has_mamba = True
    worker._is_csa_linear = False
    worker._layer_specs = {}
    # Early call before _layer_specs is populated must not permanently cache ().
    assert worker._resolve_mamba_aux_sizes() == ()
    assert getattr(worker, "_mamba_aux_sizes", None) is None

    # Heterogeneous Mamba aux layouts across groups must raise ValueError.
    worker._layer_specs = {
        "gdn.0": MambaSpec(
            block_size=64,
            shapes=((4, 3), (2, 8, 8), (64, 9)),
            dtypes=(torch.bfloat16, torch.float32, torch.bfloat16),
            mamba_cache_mode="align",
        ),
        "gdn.1": MambaSpec(
            block_size=64,
            shapes=((4, 3), (2, 8, 8), (64, 12)),
            dtypes=(torch.bfloat16, torch.float32, torch.bfloat16),
            mamba_cache_mode="align",
        ),
    }
    with pytest.raises(ValueError, match="identical auxiliary state layouts"):
        worker._resolve_mamba_aux_sizes()

    # Multi-layer deferred QSA region under layer-name routing must append one
    # entry per member layer in _transfer_layer_* tables.
    w = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    w.engine_id = "e0"
    w.tp_rank = 0
    w.block_size = 64
    w.num_blocks = 4
    w._has_mamba = True
    w._ssm_region_indices = None
    w.kv_caches_base_addr = {"e0": {0: [100_000]}}
    w.block_len_per_layer = [4096]
    w.block_stride_per_layer = [4096]
    w.region_num_blocks = [4]
    w.region_group_ids = [0]
    w.region_names = ["layers.0.linear_attn"]
    w.region_mem_types = ["VRAM"]
    w._region_is_mla = [False]
    w.region_members = [["layers.0.linear_attn", "layers.1.self_attn"]]
    w._transfer_layer_names = ("layers.0.linear_attn", "layers.1.self_attn")
    w._transfer_layer_region_indices = (0, 0)
    w._transfer_layer_group_ids = (0, 0)
    w._deferred_padded_hma_regions = [
        (
            100_000,
            512,
            4096,
            4,
            True,
            "VRAM",
            ["layers.1.self_attn.indexer.k", "layers.5.self_attn.indexer.k"],
            [1],
        )
    ]
    w.dst_region_num_blocks = {}
    w.dst_region_group_ids = {}
    w.dst_uses_region_group_mapping = {}
    w.dst_region_mem_types = {}
    w.src_xfer_handles_by_block_size = {}
    w.register_local_xfer_handler = lambda _bs: (7, np.zeros((16, 3), dtype=np.uint64))
    w._append_deferred_padded_hma_regions()
    assert w._transfer_layer_region_indices == (0, 0, 1, 1)
    assert w._transfer_layer_names == (
        "layers.0.linear_attn",
        "layers.1.self_attn",
        "layers.1.self_attn.indexer.k",
        "layers.5.self_attn.indexer.k",
    )
    assert w._transfer_layer_group_ids == (0, 0, 1, 1)
    assert w.num_descs == 16

    # Conflicting primary whose storage is not covered must raise instead of
    # silently truncating the primary region's block_len.
    backing = torch.empty((4, 4096), dtype=torch.uint8)
    small_view = torch.empty(0, dtype=torch.uint8).set_(
        backing.untyped_storage(), 0, (4, 512), (4096, 1)
    )
    host_view = torch.empty(0, dtype=torch.uint8).set_(
        backing.untyped_storage(), 0, (4, 4096), (4096, 1)
    )
    qsa_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.uint8,
        page_size_padded=4096,
    )
    fa_spec = FullAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=32, dtype=torch.uint8
    )
    w2 = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    w2.use_host_buffer = False
    w2._is_csa_linear = False
    w2.vllm_config = None
    w2.nixl_memory_type = "VRAM"
    w2._physical_blocks_per_logical_kv_block = 1
    w2._layer_specs = {"fa.0": fa_spec, "qsa.0": qsa_spec}
    w2.kv_cache_config = SimpleNamespace(
        num_blocks=4,
        hisparse_host_num_blocks=4,
        transfer_group_index_by_layer={"fa.0": 0, "qsa.0": 1},
        transfer_groups=[
            SimpleNamespace(host_resident=True),
            SimpleNamespace(host_resident=False),
        ],
    )
    with pytest.raises(RuntimeError, match="not covered for deferred registration"):
        w2._normalize_padded_hma_kv_caches({"fa.0": host_view, "qsa.0": small_view})


def test_verify_kv_transfer_support_and_sparse_moe_shared_expert_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # KV connector whitelist: allow Pull, Push, Mooncake, and homogeneous MultiConnector;
    # reject unsupported connectors and mixed Pull+Push MultiConnector.
    for ok_cfg in (
        None,
        SimpleNamespace(kv_connector="IluNixlConnector"),
        SimpleNamespace(kv_connector="IluNixlPullConnector"),
        SimpleNamespace(kv_connector="IluNixlPushConnector"),
        SimpleNamespace(kv_connector="IluMooncakeStoreConnector"),
        SimpleNamespace(
            kv_connector="MultiConnector",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "IluNixlPushConnector"},
                    {"kv_connector": "IluMooncakeStoreConnector"},
                ]
            },
        ),
    ):
        _verify_kv_transfer_support(SimpleNamespace(kv_transfer_config=ok_cfg))

    for bad_cfg in (
        SimpleNamespace(kv_connector="NixlConnector"),
        SimpleNamespace(
            kv_connector="MultiConnector",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "IluNixlPushConnector"},
                    {"kv_connector": "IluNixlConnector"},
                ]
            },
        ),
    ):
        with pytest.raises(NotImplementedError, match="Qwen4Exp"):
            _verify_kv_transfer_support(SimpleNamespace(kv_transfer_config=bad_cfg))

    # SparseMoeBlock: shared_expert_intermediate_size == 0 must not pass n_shared_experts=1
    # or shared_expert_gate; DP+EP must force is_fused_shared_expert_enabled=False.
    captured_factory_kwargs: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "vllm_iluvatar.models.qwen4_exp.model.get_tensor_model_parallel_world_size",
        lambda: 2,
    )
    monkeypatch.setattr(
        "vllm_iluvatar.models.qwen4_exp.model.get_ep_group",
        lambda: SimpleNamespace(device_group=SimpleNamespace(size=lambda: 4)),
    )
    monkeypatch.setattr(
        "vllm_iluvatar.models.qwen4_exp.model.resolve_layer_fused_shared_expert",
        lambda *_a, **_k: True,
    )
    monkeypatch.setattr(
        "vllm_iluvatar.models.qwen4_exp.model.get_quark_ocp_mx_group_size",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(
        "vllm_iluvatar.models.qwen4_exp.model.GateLinear",
        lambda *_a, **_k: nn.Identity(),
    )
    monkeypatch.setattr(
        "vllm_iluvatar.models.qwen4_exp.model.ReplicatedLinear",
        lambda *_a, **_k: nn.Identity(),
    )
    monkeypatch.setattr(
        "vllm_iluvatar.models.qwen4_exp.model.Qwen3NextMLP",
        lambda *_a, **_k: nn.Identity(),
    )
    monkeypatch.setattr(
        "vllm_iluvatar.models.qwen4_exp.model.FusedMoEFactory",
        lambda **kwargs: (captured_factory_kwargs.append(kwargs), nn.Identity())[1],
    )
    monkeypatch.setattr(Qwen4ExpSparseMoeBlock, "init_ep", lambda self: None)

    def _run_moe(shared_size: int, enable_ep: bool, dp_size: int):
        captured_factory_kwargs.clear()
        cfg = SimpleNamespace(
            num_experts=8,
            num_experts_per_tok=2,
            hidden_size=16,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=shared_size,
            hidden_act="silu",
            norm_topk_prob=True,
        )
        p_cfg = SimpleNamespace(
            enable_expert_parallel=enable_ep,
            data_parallel_size=dp_size,
            enable_eplb=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        )
        v_cfg = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=cfg),
            parallel_config=p_cfg,
            quant_config=None,
        )
        blk = Qwen4ExpSparseMoeBlock(vllm_config=v_cfg, prefix="layer.0.mlp")
        return blk, captured_factory_kwargs[-1]

    blk_no_shared, kw_no_shared = _run_moe(shared_size=0, enable_ep=False, dp_size=1)
    assert blk_no_shared.shared_expert is None
    assert blk_no_shared.shared_expert_gate is None
    assert blk_no_shared.is_fused_shared_expert_enabled is False
    assert kw_no_shared["n_shared_experts"] is None
    assert kw_no_shared["shared_expert_gate"] is None
    assert kw_no_shared["fuse_shared_experts"] is False

    blk_dp_ep, kw_dp_ep = _run_moe(shared_size=16, enable_ep=True, dp_size=2)
    assert blk_dp_ep.is_fused_shared_expert_enabled is False
    assert blk_dp_ep.shared_expert is not None
    assert kw_dp_ep["n_shared_experts"] is None
    assert kw_dp_ep["shared_expert_gate"] is None
    assert kw_dp_ep["fuse_shared_experts"] is False


def test_unpadded_qsa_shared_hma_pool_defers_cleanly_and_guards_block_tokens() -> None:
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.pp_topology import (
        is_mtp_layer_name,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.semantic_pairing import (
        validate_pp_hma_region_lengths,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
        SemanticTransferRegion,
    )

    assert is_mtp_layer_name("mtp.layers.40.self_attn.attn") is True
    assert (
        is_mtp_layer_name("mtp.layers.40.self_attn.indexer.compressed_key_cache")
        is True
    )

    # Unpadded QSA (page_size_padded=None, block_size=20480, payload==page_stride)
    # sharing base_addr with FullAttention/Mamba must defer to a dedicated MLA
    # region rather than corrupting the primary region's _region_is_mla flag.
    num_blocks = 4
    page_stride = 1_310_720
    backing = torch.zeros(num_blocks * page_stride, dtype=torch.uint8)
    main_cache = torch.empty(0, dtype=torch.bfloat16).set_(
        backing.untyped_storage(),
        0,
        (num_blocks, 1, 1280, 512),
        (page_stride // 2, 1280 * 512, 512, 1),
    )
    qsa_unpadded = torch.empty(0, dtype=torch.bfloat16).set_(
        backing.untyped_storage(),
        0,
        (num_blocks, 1, 5120, 128),
        (page_stride // 2, 5120 * 128, 128, 1),
    )
    main_name = "language_model.model.layers.3.self_attn.attn"
    qsa_name = "language_model.model.layers.3.self_attn.indexer.compressed_key_cache"
    main_spec = FullAttentionSpec(
        block_size=1280, num_kv_heads=1, head_size=256, dtype=torch.bfloat16
    )
    qsa_spec = MLAAttentionSpec(
        block_size=20480,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
        page_size_padded=None,
    )
    worker = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    worker.use_host_buffer = False
    worker._is_csa_linear = False
    worker.vllm_config = None
    worker.nixl_memory_type = "VRAM"
    worker._physical_blocks_per_logical_kv_block = 1
    worker._logical_num_blocks = num_blocks
    worker._layer_specs = {main_name: main_spec, qsa_name: qsa_spec}
    worker.kv_cache_config = SimpleNamespace(
        num_blocks=num_blocks,
        transfer_group_index_by_layer={main_name: 0, qsa_name: 1},
        transfer_groups=[
            SimpleNamespace(layer_names=[main_name], host_resident=False),
            SimpleNamespace(layer_names=[qsa_name], host_resident=False),
        ],
    )
    reg_caches, padded_map = worker._normalize_padded_hma_kv_caches(
        {qsa_name: qsa_unpadded, main_name: main_cache}
    )
    assert set(reg_caches) == {main_name}
    assert padded_map == {}
    assert len(worker._deferred_padded_hma_regions) == 1
    deferred = worker._deferred_padded_hma_regions[0]
    assert deferred[1] == page_stride
    assert deferred[2] == page_stride
    assert deferred[4] is True
    assert deferred[6] == [qsa_name]

    # Unsplit attention regions (kernel_blocks=1 on both sides, block_size_ratio=1)
    # must reject mismatched block_tokens (e.g. unpadded QSA TP=2 20480 vs TP=1 40960).
    qsa_tp2 = SemanticTransferRegion(
        region_id=0,
        block_len=page_stride,
        shared_by=[qsa_name],
        layer_indices=[3],
        group_ids=[1],
        cache_kinds=["qsa_compressed_key_cache"],
        identities=["3:qsa_compressed_key_cache"],
        kernel_blocks=1,
        block_tokens=20480,
    )
    qsa_tp1 = SemanticTransferRegion(
        region_id=0,
        block_len=2 * page_stride,
        shared_by=[qsa_name],
        layer_indices=[3],
        group_ids=[1],
        cache_kinds=["qsa_compressed_key_cache"],
        identities=["3:qsa_compressed_key_cache"],
        kernel_blocks=1,
        block_tokens=40960,
    )
    route = HmaTransferRoute(
        local_group_idx=1,
        remote_group_idx=1,
        is_ssm=False,
        raw_local_region_ids=[0],
        raw_remote_region_ids=[0],
        local_desc_region_ids=np.asarray([0], dtype=np.int64),
        remote_desc_region_ids=np.asarray([0], dtype=np.int64),
    )
    validate_pp_hma_region_lengths(
        local_block_lens=[page_stride],
        remote_block_lens=[page_stride],
        local_region_ids_by_group=[],
        remote_region_ids_by_group=[],
        selected_remote_region_ids=[0],
        block_size_ratio=1,
        replicated_region_ids={0},
        local_transfer_regions=[qsa_tp2],
        remote_transfer_regions=[qsa_tp2],
        routes=[route],
    )
    with pytest.raises(ValueError, match="unsplit attention regions require matching"):
        validate_pp_hma_region_lengths(
            local_block_lens=[page_stride],
            remote_block_lens=[2 * page_stride],
            local_region_ids_by_group=[],
            remote_region_ids_by_group=[],
            selected_remote_region_ids=[0],
            block_size_ratio=1,
            replicated_region_ids={0},
            local_transfer_regions=[qsa_tp2],
            remote_transfer_regions=[qsa_tp1],
            routes=[route],
        )

    # Hetero-TP routes mode (P TP=2 QSA=20480 -> D TP=4 QSA=10240 with
    # block_size_ratio=2): routes mode zips unsplit regions 1-to-1 rather than
    # splitting by block_size_ratio, so 20480 == 10240 * 2 must still be rejected.
    qsa_tp4 = SemanticTransferRegion(
        region_id=0,
        block_len=page_stride // 2,
        shared_by=[qsa_name],
        layer_indices=[3],
        group_ids=[1],
        cache_kinds=["qsa_compressed_key_cache"],
        identities=["3:qsa_compressed_key_cache"],
        kernel_blocks=1,
        block_tokens=10240,
    )
    with pytest.raises(ValueError, match="unsplit attention regions require matching"):
        validate_pp_hma_region_lengths(
            local_block_lens=[page_stride],
            remote_block_lens=[page_stride // 2],
            local_region_ids_by_group=[],
            remote_region_ids_by_group=[],
            selected_remote_region_ids=[0],
            block_size_ratio=2,
            replicated_region_ids={0},
            local_transfer_regions=[qsa_tp2],
            remote_transfer_regions=[qsa_tp4],
            routes=[route],
        )
    # In legacy groups mode (routes=None, pairings=None), block_size_ratio=2
    # splits each local block into 2 remote blocks so 20480 -> 10240 is valid.
    validate_pp_hma_region_lengths(
        local_block_lens=[page_stride],
        remote_block_lens=[page_stride // 2],
        local_region_ids_by_group=[np.asarray([0], dtype=np.int64)],
        remote_region_ids_by_group=[np.asarray([0], dtype=np.int64)],
        selected_remote_region_ids=[0],
        block_size_ratio=2,
        replicated_region_ids={0},
        local_transfer_regions=[qsa_tp2],
        remote_transfer_regions=[qsa_tp4],
    )


def test_qwen4_mtp_supports_in_graph_local_argmax_and_column_parallel_fc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_iluvatar.model_executor.layers.logits_processor import IluLogitsProcessor
    from vllm_iluvatar.models.qwen4_exp import mtp as mtp_mod
    from vllm_iluvatar.models.qwen4_exp.mtp import (
        Qwen4ExpMTP,
        Qwen4ExpMultiTokenPredictor,
    )
    from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive import (
        speculator as spec_mod,
    )

    assert Qwen4ExpMTP.supports_draft_local_argmax is True
    assert Qwen4ExpMTP.supports_in_graph_local_argmax is True

    class _FakeLinear(torch.nn.Module):
        def __init__(self, kind: str, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            self.kind = kind
            self.args = args
            self.kwargs = kwargs

    class _DummyModule(torch.nn.Module):
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            super().__init__()
            self.mlp = SimpleNamespace(is_fused_shared_expert_enabled=False)

    monkeypatch.setattr(
        mtp_mod,
        "ColumnParallelLinear",
        lambda *a, **kw: _FakeLinear("column_parallel", *a, **kw),
    )
    monkeypatch.setattr(mtp_mod, "VocabParallelEmbedding", _DummyModule)
    monkeypatch.setattr(mtp_mod, "Qwen4ExpDecoderLayer", _DummyModule)
    monkeypatch.setattr(mtp_mod, "GemmaRMSNorm", _DummyModule)
    monkeypatch.setattr(mtp_mod, "GatedResidual", _DummyModule)

    mini_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(
                vocab_size=32,
                hidden_size=16,
                hc_count=2,
                hc_lowrank=8,
                rms_norm_eps=1e-6,
                num_hidden_layers=4,
                mtp_num_hidden_layers=1,
            ),
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
    )

    pred = Qwen4ExpMultiTokenPredictor(vllm_config=mini_cfg, prefix="mtp")
    assert pred.fc_embedding.kind == "column_parallel"
    assert pred.fc_embedding.kwargs["gather_output"] is True
    assert pred.fc_hidden.kind == "column_parallel"
    assert pred.fc_hidden.kwargs["gather_output"] is True

    captured: list[tuple[object, torch.Tensor]] = []
    mtp = Qwen4ExpMTP.__new__(Qwen4ExpMTP)
    mtp.lm_head = object()
    mtp.logits_processor = SimpleNamespace(
        get_top_tokens=lambda head, hidden: (
            captured.append((head, hidden)),
            torch.tensor([7, 42], dtype=torch.int64),
        )[1]
    )
    hidden = torch.zeros((2, 16), dtype=torch.bfloat16)
    tokens = mtp.get_top_tokens(hidden, spec_step_idx=1)
    assert tokens.tolist() == [7, 42]
    assert captured == [(mtp.lm_head, hidden)]

    mtp_in_graph = Qwen4ExpMTP.__new__(Qwen4ExpMTP)
    torch.nn.Module.__init__(mtp_in_graph)
    mtp_in_graph.logits_processor = object.__new__(IluLogitsProcessor)
    fake_spec = SimpleNamespace(
        use_local_argmax_reduction=True,
        draft_logits=None,
        model=mtp_in_graph,
    )
    monkeypatch.setattr(spec_mod, "is_ivcore11", lambda: True)
    assert spec_mod._uses_in_graph_local_argmax(fake_spec) is True
    monkeypatch.setattr(spec_mod, "is_ivcore11", lambda: False)
    assert spec_mod._uses_in_graph_local_argmax(fake_spec) is False


def test_speculator_multi_step_hooks_suppress_qsa_carry_persist() -> None:
    from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
        AutoRegressiveSpeculator,
    )
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    from vllm_iluvatar.ilu_patch.general_patches.spec_decode import (
        patch_autoregressive_speculator,
    )
    from vllm_iluvatar.models.qwen4_exp.indexer import QSAPoolCarry
    from vllm_iluvatar.models.qwen4_exp.mtp import (
        Qwen4ExpMTP,
        Qwen4ExpMultiTokenPredictor,
    )

    patch_autoregressive_speculator.register()

    carry = QSAPoolCarry(acc=torch.zeros((1, 2, 4), dtype=torch.float32))
    assert carry.persist_enabled is True
    skip_topk_calls: list[bool] = []
    inner = Qwen4ExpMultiTokenPredictor.__new__(Qwen4ExpMultiTokenPredictor)
    torch.nn.Module.__init__(inner)
    inner.layers = {
        "40": SimpleNamespace(
            self_attn=SimpleNamespace(indexer=SimpleNamespace(pool_carry=carry))
        )
    }
    inner.set_skip_topk = lambda enabled: skip_topk_calls.append(enabled)
    mtp = Qwen4ExpMTP.__new__(Qwen4ExpMTP)
    torch.nn.Module.__init__(mtp)
    mtp.model = inner

    # Real MTPSpeculator dispatch (shadows AutoRegressiveSpeculator hooks
    # without calling super()) under both share_mtp_topk_indices modes.
    for share_topk in (False, True):
        skip_topk_calls.clear()
        carry.persist_enabled = True
        spec = MTPSpeculator.__new__(MTPSpeculator)
        spec.model = mtp
        spec.share_mtp_topk_indices = share_topk

        spec.on_multi_step_decode_begin(4)
        assert carry.persist_enabled is False
        spec.on_multi_step_decode_end(4)
        assert carry.persist_enabled is True
        # Even if an earlier multi-step decode aborted before on_msd_end, the
        # next Step-0 draft prefill restores persistence.
        carry.persist_enabled = False
        spec.on_prefill_begin(4)
        assert carry.persist_enabled is True
        if share_topk:
            assert skip_topk_calls == [True, False, False]
        else:
            assert skip_topk_calls == []

    # Base AutoRegressiveSpeculator dispatch + non-Qwen4 model isolation.
    class _ConcreteARSpeculator(AutoRegressiveSpeculator):
        def load_draft_model(self, *args, **kwargs):
            return self.model

    base_spec = _ConcreteARSpeculator.__new__(_ConcreteARSpeculator)
    base_spec.model = mtp
    base_spec.on_multi_step_decode_begin(2)
    assert carry.persist_enabled is False
    base_spec.on_multi_step_decode_end(2)
    assert carry.persist_enabled is True

    non_qwen_spec = MTPSpeculator.__new__(MTPSpeculator)
    non_qwen_spec.model = SimpleNamespace(model=SimpleNamespace())
    non_qwen_spec.share_mtp_topk_indices = False
    non_qwen_spec.on_prefill_begin(2)
    non_qwen_spec.on_multi_step_decode_begin(2)
    non_qwen_spec.on_multi_step_decode_end(2)


def test_pp_invariant_gdn_host_assignment_and_partition_guard() -> None:
    """Global PLE/QSA carry host IDs must match identically across PP=1, PP=2, PP=4."""
    from vllm_iluvatar.models.qwen4_exp.ple_utils import assign_gdn_host_layer_ids

    layer_types = [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ] * 10
    gdn_global = [i for i, t in enumerate(layer_types) if t == "linear_attention"]
    qsa_target = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    assert len(gdn_global) == 30 and qsa_target == [
        3,
        7,
        11,
        15,
        19,
        23,
        27,
        31,
        35,
        39,
    ]

    # Target-only (Prefill without MTP) vs Target+MTP (Decode with MTP layer 40)
    # must agree 100% on every target QSA host layer.
    map_no_mtp = assign_gdn_host_layer_ids(qsa_target, gdn_global, prefer_same=False)
    map_with_mtp = assign_gdn_host_layer_ids(
        [*qsa_target, 40], gdn_global, prefer_same=False
    )
    for lid in qsa_target:
        assert map_no_mtp[lid] == map_with_mtp[lid] == lid - 1
    assert map_with_mtp[40] == 37

    # PLE layer 1 (ple_layer_ids=[2]) binds to GDN layer 1.
    ple_map = assign_gdn_host_layer_ids([1], gdn_global, prefer_same=True)
    assert ple_map == {1: 1}

    # Verify _install_ple_window_states and Qwen4ExpModelState._init_qsa_carry
    # yield identical global host indices on PP=1, PP=2 (20+20), and PP=4 (10*4).
    def _build_stage(start: int, end: int, with_mtp: bool) -> dict[int, int]:
        cfg = _qwen4_vllm_config(with_kv_connector=True, num_spec=3 if with_mtp else 0)
        cfg.model_config.hf_text_config.layer_types = layer_types
        cfg.model_config.hf_text_config.num_hidden_layers = 40
        cfg.model_config.hf_text_config.mtp_num_hidden_layers = 1
        cfg.compilation_config = SimpleNamespace(static_forward_context={})

        stage = nn.Module()
        for lid in range(start, end):
            if layer_types[lid] == "linear_attention":
                gdn = _FakeGDN.__new__(_FakeGDN)
                nn.Module.__init__(gdn)
                gdn.layer_idx = lid
                gdn.prefix = f"model.layers.{lid}.linear_attn"
                stage.add_module(f"gdn_{lid}", gdn)
            else:
                idx = QSAIndexer.__new__(QSAIndexer)
                nn.Module.__init__(idx)
                idx.layer_id = lid
                idx.index_head_dim = 128
                idx.prefix = f"model.layers.{lid}.self_attn.indexer"
                stage.add_module(f"qsa_{lid}", idx)
            if lid == 1:
                ple = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
                nn.Module.__init__(ple)
                ple.layer_idx = lid
                stage.add_module(f"ple_{lid}", ple)
        if with_mtp:
            mtp_idx = QSAIndexer.__new__(QSAIndexer)
            nn.Module.__init__(mtp_idx)
            mtp_idx.layer_id = 40
            mtp_idx.index_head_dim = 128
            mtp_idx.prefix = "mtp.layers.40.self_attn.indexer"
            cfg.compilation_config.static_forward_context["mtp.layers.40"] = (
                SimpleNamespace(indexer=mtp_idx)
            )
        _install_ple_window_states(stage, cfg)
        if hasattr(stage, "ple_1"):
            assert stage.ple_1.state_host.layer_idx == 1

        ms = Qwen4ExpModelState.__new__(Qwen4ExpModelState)
        ms.vllm_config = cfg
        ms.max_num_reqs = 4
        ms.device = torch.device("cpu")
        ms._compress_ratio = 4
        ms._qsa_indexers = ()
        ms._init_qsa_carry(stage)
        for idx in ms._qsa_indexers:
            assert "state_host" not in idx._modules
        return {
            int(idx.layer_id): int(idx.state_host.layer_idx) for idx in ms._qsa_indexers
        }

    pp1 = _build_stage(0, 40, with_mtp=True)
    pp2 = {
        **_build_stage(0, 20, with_mtp=False),
        **_build_stage(20, 40, with_mtp=True),
    }
    pp4 = {
        **_build_stage(0, 10, with_mtp=False),
        **_build_stage(10, 20, with_mtp=False),
        **_build_stage(20, 30, with_mtp=False),
        **_build_stage(30, 40, with_mtp=True),
    }
    assert pp1 == pp2 == pp4 == map_with_mtp

    # Custom partition separating QSA layer 11 from canonical host GDN 10 fails fast.
    with pytest.raises(ValueError, match="canonical GDN host layer 10"):
        _build_stage(11, 20, with_mtp=False)


def test_pp_default_vs_custom_partition_qsa_carry_guard(monkeypatch) -> None:
    """Real 40-layer Qwen4-35B-A3B PP8/PP3 default vs custom partition contract.

    With QSA carry enabled, every QSA layer and its canonical GDN host must sit
    on the same PP rank. vLLM's default even ``get_pp_indices`` splits layer 15
    from host 14 and layer 35 from host 34 at PP=8 (and layer 27 from host 26
    at PP=3), passing ``_verify_supported_config`` but failing fast in
    ``_init_qsa_carry``. Custom ``VLLM_PP_LAYER_PARTITION`` layouts
    (ModelZoo #416 PP=8 ``5,5,6,4,5,5,6,4`` and PP=3 ``12,16,12``) keep all QSA
    and PLE layers co-located with their GDN hosts across every rank.
    """
    from vllm.config import KVTransferConfig
    from vllm.config.compilation import CompilationMode
    from vllm.distributed.utils import get_pp_indices

    from vllm_iluvatar.models.qwen4_exp.config import Qwen4ExpTextConfig
    from vllm_iluvatar.models.qwen4_exp.model import _verify_supported_config
    from vllm_iluvatar.models.qwen4_exp.ple_utils import assign_gdn_host_layer_ids

    layer_types = [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ] * 10
    text_cfg = Qwen4ExpTextConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=40,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        layer_types=layer_types,
        ple_layer_ids=[2],
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=16,
        indexer_compress_ratio=4,
        hc_count=4,
        hc_lowrank=32,
        ple_embed_dim=128,
        ngram_size=3,
        heads_per_ngram=8,
        mtp_num_hidden_layers=1,
    )
    gdn_global = [i for i, t in enumerate(layer_types) if t == "linear_attention"]
    qsa_global = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    expected_no_mtp = assign_gdn_host_layer_ids(
        qsa_global, gdn_global, prefer_same=False
    )
    expected_with_mtp = assign_gdn_host_layer_ids(
        [*qsa_global, 40], gdn_global, prefer_same=False
    )

    def _make_cfg(
        pp_size: int, *, apc: bool, mamba_mode: str, num_spec: int
    ) -> SimpleNamespace:
        kv_cfg = KVTransferConfig(
            kv_connector="IluNixlPushConnector",
            kv_role="kv_producer",
        )
        spec_cfg = (
            SimpleNamespace(method="mtp", num_speculative_tokens=num_spec)
            if num_spec > 0
            else None
        )
        return SimpleNamespace(
            use_v2_model_runner=True,
            model_config=SimpleNamespace(
                dtype=torch.bfloat16,
                hf_text_config=text_cfg,
            ),
            cache_config=SimpleNamespace(
                mamba_cache_dtype="auto",
                mamba_ssm_cache_dtype="auto",
                mamba_cache_mode=mamba_mode,
                block_size=1280,
                enable_prefix_caching=apc,
                prefix_match_unit=None,
                cpu_offload_gb=0,
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=pp_size,
                enable_eplb=False,
                enable_dbo=False,
                ubatch_size=1,
            ),
            compilation_config=SimpleNamespace(
                mode=CompilationMode.NONE,
                cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                static_forward_context={},
            ),
            speculative_config=spec_cfg,
            num_speculative_tokens=num_spec,
            kv_transfer_config=kv_cfg,
        )

    def _init_rank(
        pp_size: int,
        rank: int,
        *,
        apc: bool = False,
        mamba_mode: str = "none",
        num_spec: int = 0,
    ) -> dict[int, int]:
        cfg = _make_cfg(pp_size, apc=apc, mamba_mode=mamba_mode, num_spec=num_spec)
        _verify_supported_config(cfg)
        start, end = get_pp_indices(40, rank, pp_size)
        stage = nn.Module()
        for lid in range(start, end):
            if layer_types[lid] == "linear_attention":
                gdn = _FakeGDN.__new__(_FakeGDN)
                nn.Module.__init__(gdn)
                gdn.layer_idx = lid
                gdn.prefix = f"model.layers.{lid}.linear_attn"
                stage.add_module(f"gdn_{lid}", gdn)
            else:
                idx = QSAIndexer.__new__(QSAIndexer)
                nn.Module.__init__(idx)
                idx.layer_id = lid
                idx.index_head_dim = 128
                idx.prefix = f"model.layers.{lid}.self_attn.indexer"
                stage.add_module(f"qsa_{lid}", idx)
            if lid == 1:
                ple = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
                nn.Module.__init__(ple)
                ple.layer_idx = lid
                stage.add_module(f"ple_{lid}", ple)
        if num_spec > 0 and rank == pp_size - 1:
            mtp_idx = QSAIndexer.__new__(QSAIndexer)
            nn.Module.__init__(mtp_idx)
            mtp_idx.layer_id = 40
            mtp_idx.index_head_dim = 128
            mtp_idx.prefix = "mtp.layers.40.self_attn.indexer"
            cfg.compilation_config.static_forward_context["mtp.layers.40"] = (
                SimpleNamespace(indexer=mtp_idx)
            )
        _install_ple_window_states(stage, cfg)
        ms = Qwen4ExpModelState.__new__(Qwen4ExpModelState)
        ms.vllm_config = cfg
        ms.max_num_reqs = 4
        ms.device = torch.device("cpu")
        ms._compress_ratio = 4
        ms._qsa_indexers = ()
        ms._init_qsa_carry(stage)
        return {
            int(idx.layer_id): int(idx.state_host.layer_idx) for idx in ms._qsa_indexers
        }

    # 1. Default PP=8 (5 layers/rank): ranks 3 and 7 miss canonical hosts 14 and 34.
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    for bad_rank, bad_layer, missing_host in ((3, 15, 14), (7, 35, 34)):
        with pytest.raises(
            ValueError,
            match=(
                f"QSA layer {bad_layer} requires canonical GDN host layer "
                f"{missing_host} on the same PP rank"
            ),
        ):
            _init_rank(8, bad_rank)
    for ok_rank in (0, 1, 2, 4, 5, 6):
        _init_rank(8, ok_rank)

    # 2. ModelZoo #416 custom PP=8 (5,5,6,4,5,5,6,4): every rank passes cleanly
    #    both without MTP/APC and with full Push+APC+align+MTP3 producer config.
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "5,5,6,4,5,5,6,4")
    pp8_no_mtp: dict[int, int] = {}
    pp8_with_mtp: dict[int, int] = {}
    for rank in range(8):
        pp8_no_mtp.update(_init_rank(8, rank))
        pp8_with_mtp.update(
            _init_rank(8, rank, apc=True, mamba_mode="align", num_spec=3)
        )
    assert pp8_no_mtp == expected_no_mtp
    assert pp8_with_mtp == expected_with_mtp

    # 3. Default PP=3 (13/14/13) vs custom PP=3 (12,16,12): rank 2 misses host 26.
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    _init_rank(3, 0)
    _init_rank(3, 1)
    with pytest.raises(
        ValueError,
        match="QSA layer 27 requires canonical GDN host layer 26 on the same PP rank",
    ):
        _init_rank(3, 2)

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "12,16,12")
    pp3_custom: dict[int, int] = {}
    for rank in range(3):
        pp3_custom.update(_init_rank(3, rank))
    assert pp3_custom == expected_no_mtp


def test_mtp_predictor_forward_runs_on_pp_last_rank(monkeypatch) -> None:
    """Qwen4ExpMultiTokenPredictor must not require is_first_rank on PP > 1."""
    from vllm_iluvatar.models.qwen4_exp import mtp as qwen4_mtp

    monkeypatch.setattr(
        qwen4_mtp,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True),
        raising=False,
    )
    pred = Qwen4ExpMultiTokenPredictor.__new__(Qwen4ExpMultiTokenPredictor)
    nn.Module.__init__(pred)
    pred.hidden_size = 4
    pred.hc_count = 2
    pred.mtp_start_layer_idx = 40
    pred.num_mtp_layers = 1
    pred.embed_tokens = lambda ids: torch.ones((ids.shape[0], 4))
    pred.pre_fc_norm_embedding = lambda x: x
    pred.fc_embedding = lambda x: x
    pred.pre_fc_norm_hidden = lambda x: x
    pred.fc_hidden = lambda x: x
    pred.register_buffer("_embed_injection", torch.zeros((8, 2)), persistent=False)

    def _fake_layer(**kwargs):
        return (
            kwargs["hidden_states"],
            kwargs["prev_block_output"],
            kwargs["prev_injection"],
        )

    fake_layer = SimpleNamespace(
        self_attn=SimpleNamespace(indexer=None),
        __call__=lambda **kw: _fake_layer(**kw),
    )
    pred.layers = {"40": lambda **kw: _fake_layer(**kw)}
    pred.layers["40"].self_attn = fake_layer.self_attn
    pred.hyper_connection_mixer = SimpleNamespace(
        combine_and_mix=lambda h, bo, inj: (h, h[:, :4], None)
    )

    sample_h, multi_h = pred.forward(
        input_ids=torch.tensor([1, 2], dtype=torch.long),
        positions=torch.tensor([0, 1], dtype=torch.long),
        hidden_states=torch.ones((2, 8)),
        intermediate_tensors=None,
    )
    assert sample_h.shape == (2, 4) and multi_h.shape == (2, 8)


def test_pp_align_layout_uses_persistent_req_indexed_tables(monkeypatch) -> None:
    """PP > 1 align binds persistent block tables with req_indexed_block_table=True."""
    from vllm_iluvatar.models.qwen4_exp import model_state as qms

    captured: dict[str, Any] = {}

    def _fake_build(
        states, groups, is_conv, block_tables, dim_first, req_indexed_block_table=False
    ):
        captured["block_tables"] = block_tables
        captured["req_indexed_block_table"] = req_indexed_block_table
        return SimpleNamespace(req_indexed_block_table=req_indexed_block_table)

    monkeypatch.setattr(qms, "build_mamba_align_layout", _fake_build)
    monkeypatch.setattr(qms, "ixformer_supports_req_indexed_block_table", lambda: True)
    monkeypatch.setattr(qms, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(
        qms,
        "collect_mamba_states",
        lambda *_a, **_kw: ([torch.zeros(2, 4)], [0], [True]),
    )

    ms = Qwen4ExpModelState.__new__(Qwen4ExpModelState)
    ms.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
        compilation_config=SimpleNamespace(static_forward_context={}),
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=3),
        kv_transfer_config=None,
    )
    ms.model = SimpleNamespace(get_mamba_state_copy_func=lambda: ())
    ms._align_layout = None
    ms._align_layout_checked = False
    ms._align_block_size = 0
    ms._persistent_block_tables = None
    ms._get_mamba_group_info = lambda _cfg: ([0], SimpleNamespace(block_size=1280))

    persistent_bt = torch.arange(8, dtype=torch.int32).reshape(2, 4)
    gathered_bt = torch.zeros((1, 4), dtype=torch.int32)
    kv_cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["model.layers.0.linear_attn"],
                MambaSpec(
                    block_size=1280,
                    shapes=((4, 3), (2, 8, 8)),
                    dtypes=(torch.bfloat16, torch.float32),
                    mamba_cache_mode="align",
                ),
            )
        ],
    )

    # Missing persistent tables on non-producer PP+MTP must fail fast.
    with pytest.raises(RuntimeError, match="persistent block tables"):
        ms._ensure_align_layout(kv_cfg, (gathered_bt,))

    ms.bind_persistent_block_tables(
        SimpleNamespace(block_tables=[SimpleNamespace(gpu=persistent_bt)])
    )
    layout = ms._ensure_align_layout(kv_cfg, (gathered_bt,))
    assert layout.req_indexed_block_table is True
    assert captured["req_indexed_block_table"] is True
    assert captured["block_tables"][0] is persistent_bt

    # kv_role='kv_both' (Mooncake Store Agg) is NOT producer-only, so it must
    # also fail fast on legacy ixformer instead of skipping align postcopy.
    ms_both = Qwen4ExpModelState.__new__(Qwen4ExpModelState)
    ms_both.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
        compilation_config=SimpleNamespace(static_forward_context={}),
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=3),
        kv_transfer_config=SimpleNamespace(
            kv_connector="IluMooncakeStoreConnector",
            kv_role="kv_both",
            is_kv_producer=True,
            is_kv_consumer=True,
        ),
    )
    ms_both._align_layout = SimpleNamespace(req_indexed_block_table=False)
    monkeypatch.setattr(
        MambaHybridModelState,
        "postprocess_state",
        lambda self, idx_mapping, num_sampled, num_computed_tokens=None: None,
    )
    with pytest.raises(RuntimeError, match="req_indexed_block_table"):
        ms_both.postprocess_state(
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
            torch.tensor([64], dtype=torch.int32),
        )

    # Empty Mamba stage on a real full-attention-only KVCacheConfig (no
    # get_mamba_groups monkeypatch) disables align cleanly without asserting.
    full_only_cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["model.layers.3.self_attn"],
                FullAttentionSpec(
                    block_size=64,
                    num_kv_heads=2,
                    head_size=128,
                    dtype=torch.bfloat16,
                ),
            )
        ],
    )
    ms_empty = Qwen4ExpModelState.__new__(Qwen4ExpModelState)
    ms_empty.vllm_config = ms.vllm_config
    ms_empty.ple = None
    ms_empty._align_mode = True
    ms_empty._align_layout = None
    ms_empty._align_layout_checked = False
    assert ms_empty._ensure_align_layout(full_only_cfg, (gathered_bt,)) is None
    assert ms_empty._align_layout_checked is True
    assert ms_empty._align_mode is False

    # prepare_attn on a 0-Mamba stage must also flip _align_mode=False before
    # delegating to MambaHybridModelState.prepare_attn (avoiding get_mamba_groups).
    seen_align_mode: list[bool] = []
    monkeypatch.setattr(
        MambaHybridModelState,
        "prepare_attn",
        lambda self, *_a, **_kw: (seen_align_mode.append(self._align_mode) or {}),
    )
    ms_empty._align_mode = True
    ms_empty.prepare_attn(
        SimpleNamespace(),
        CUDAGraphMode.NONE,
        (gathered_bt,),
        torch.zeros(1, dtype=torch.int64),
        [],
        full_only_cfg,
    )
    assert seen_align_mode == [False]
    assert ms_empty._align_mode is False


def test_qwen4_pull_and_push_pd_coexistence_contracts() -> None:
    """Pull PD keeps 3-state aligned handoff; Push/Mooncake enables 4-state QSA carry."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.pd_handoff import (
        check_pd_connector_support,
        pd_endpoint_satisfies_requirements,
    )
    from vllm_iluvatar.models.qwen4_exp.config import Qwen4ExpTextConfig
    from vllm_iluvatar.models.qwen4_exp.model import _verify_prefix_caching_support
    from vllm_iluvatar.models.qwen4_exp.ple_utils import uses_qsa_carry_pd_connector

    text_cfg = Qwen4ExpTextConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        ple_layer_ids=[2],
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=16,
        indexer_compress_ratio=4,
        hc_count=4,
        hc_lowrank=32,
        ple_embed_dim=128,
        ngram_size=3,
        heads_per_ngram=8,
    )

    def _cfg(connector, role, *, apc=False, extra=None):
        kv_cfg = SimpleNamespace(
            kv_connector=connector,
            kv_role=role,
            is_kv_producer=role in ("kv_producer", "kv_both"),
            is_kv_consumer=role in ("kv_consumer", "kv_both"),
            kv_connector_extra_config=extra or {},
        )
        return SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=text_cfg),
            cache_config=SimpleNamespace(
                enable_prefix_caching=apc, prefix_match_unit=None
            ),
            kv_transfer_config=kv_cfg,
            speculative_config=None,
            num_speculative_tokens=0,
        )

    # Untyped / incomplete stubs that are not valid PD endpoints must NEVER
    # silently enable QSA carry (no UT-only bypass).
    for non_pd_kv_cfg in (
        object(),
        SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
        SimpleNamespace(kv_connector=None, kv_role="kv_producer"),
        SimpleNamespace(kv_connector="IluNixlPushConnector", kv_role=None),
    ):
        non_pd_cfg = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=text_cfg),
            cache_config=SimpleNamespace(
                enable_prefix_caching=True, prefix_match_unit=None
            ),
            kv_transfer_config=non_pd_kv_cfg,
            speculative_config=None,
            num_speculative_tokens=0,
        )
        assert pd_endpoint_satisfies_requirements(non_pd_cfg) is False
        assert uses_qsa_carry_pd_connector(non_pd_cfg) is False
        assert qsa_carry_window_state_shape(non_pd_cfg) is None
        with pytest.raises(NotImplementedError):
            _verify_prefix_caching_support(non_pd_cfg)

    # Pull PD: accepted without APC, rejected with APC, no 4th QSA carry state.
    pull_cfg = _cfg("IluNixlConnector", "kv_consumer", apc=False)
    assert pd_endpoint_satisfies_requirements(pull_cfg) is True
    assert uses_qsa_carry_pd_connector(pull_cfg) is False
    assert qsa_carry_window_state_shape(pull_cfg) is None
    _verify_prefix_caching_support(pull_cfg)
    check_pd_connector_support(
        pull_cfg, connector_name="IluNixlConnector", supports_keep_alignment=True
    )
    with pytest.raises(NotImplementedError, match="Pull PD"):
        _verify_prefix_caching_support(
            _cfg("IluNixlConnector", "kv_consumer", apc=True)
        )

    # Push & MultiConnector(Push+Mooncake): accepted with or without APC, allocates QSA carry.
    push_cfg = _cfg("IluNixlPushConnector", "kv_consumer", apc=True)
    assert pd_endpoint_satisfies_requirements(push_cfg) is True
    assert uses_qsa_carry_pd_connector(push_cfg) is True
    assert qsa_carry_window_state_shape(push_cfg) == (2, 32)
    _verify_prefix_caching_support(push_cfg)
    check_pd_connector_support(
        push_cfg,
        connector_name="IluNixlPushConnector",
        supports_keep_alignment=False,
        supports_aux_mamba_states=True,
    )

    multi_cfg = _cfg(
        "MultiConnector",
        "kv_producer",
        apc=True,
        extra={
            "connectors": [
                {"kv_connector": "IluNixlPushConnector"},
                {"kv_connector": "IluMooncakeStoreConnector"},
            ]
        },
    )
    assert pd_endpoint_satisfies_requirements(multi_cfg) is True
    assert uses_qsa_carry_pd_connector(multi_cfg) is True
    check_pd_connector_support(
        multi_cfg,
        connector_name="MultiConnector",
        supports_keep_alignment=False,
        supports_aux_mamba_states=True,
    )

    # Pure producer or missing state_host must fail clearly.
    prod_state = Qwen4ExpModelState.__new__(Qwen4ExpModelState)
    prod_state.rope_state = None
    prod_state.prompt_embeds_state = None
    prod_state._align_mode = False
    prod_state.num_accepted_tokens_gpu = torch.ones(2, dtype=torch.int32)
    prod_state._apc = True
    prod_state._pd_kv = True
    prod_state._pd_qsa_carry_consumer = False
    prod_state._compress_ratio = 4
    prod_state.vllm_config = push_cfg
    prod_state.qsa_carry = None
    with pytest.raises(RuntimeError, match="compression-group boundary"):
        prod_state.add_request(0, SimpleNamespace(num_computed_tokens=13))


def test_push_cross_model_boundaries_mamba_only_pp_hetero_gqa_and_padded_hma() -> None:
    """Verify Mamba-only PP stages, heterogeneous GQA groups, and padded HMA registration."""
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
        _sharded_attention_group_idx,
    )

    # 1. Mamba-only PP stage: _sharded_attention_group_idx returns None cleanly
    #    and _build_fa_remote / _remote_transfer_regions / _build_local_splits_from_plan
    #    do not raise StopIteration.
    assert _sharded_attention_group_idx([MambaSpec]) is None
    w = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    w._group_spec_types = (MambaSpec,)
    w._has_mamba = True
    w._is_hma_required = True
    w._is_csa_linear = False
    w._mamba_aux_sizes = ()
    w._ple_region_index = None
    w._ssm_region_indices = [0]
    w._logical_num_blocks = 2
    w.transfer_topo = SimpleNamespace(
        block_size=64,
        block_size_ratio=lambda _bs: 1,
        total_num_kv_heads=0,
    )
    plan_mamba = SimpleNamespace(
        all_source_ranks=[0, 1],
        source_ranks_per_group=[[0, 1]],
        rank_offset_factor=0,
    )
    w.tp_mappings = {"eng": plan_mamba}
    w.packed_block_stride = 0
    w._fa_desc_replicated = lambda n: [False] * n
    meta = SimpleNamespace(kv_caches_base_addr=[0x1000], block_size=64, num_blocks=2)
    assert len(w._build_fa_remote(plan_mamba, meta, 1)) == 0
    src_ssm = np.asarray([[0x1000, 128, 0], [0x1080, 128, 0]], dtype=np.uint64)
    splits = list(w._build_local_splits_from_plan(plan_mamba, src_ssm, num_fa_descs=0))
    assert len(splits) == 2
    assert splits[0][0] == (0x1000, 64, 0) and splits[1][0] == (0x1040, 64, 0)

    # 2. Heterogeneous KV-head attention groups (g0=2 heads replicated at TP4,
    #    g1=8 heads sharded at TP4): _group_total_kv_heads distinguishes both,
    #    and _build_local_splits_from_plan splits per region's own group.
    hw = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    hw.world_size = 4
    hw.tp_rank = 1
    hw._has_mamba = False
    hw._is_csa_linear = False
    hw._mamba_aux_sizes = ()
    hw._ple_region_index = None
    hw._logical_num_blocks = 1
    hw._group_spec_types = (FullAttentionSpec, FullAttentionSpec)
    hw.kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["model.layers.0.self_attn"],
                FullAttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
                ),
            ),
            KVCacheGroupSpec(
                ["model.layers.1.self_attn"],
                FullAttentionSpec(
                    block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
                ),
            ),
        ],
    )
    hw.transfer_topo = SimpleNamespace(
        total_num_kv_heads=2,
        tp_ratio=lambda remote_tp: 4 // remote_tp,
        get_engine_info=lambda _eid: SimpleNamespace(remote_tp_size=2),
    )
    assert hw._group_total_kv_heads(0) == 2
    assert hw._group_total_kv_heads(1) == 8
    # Under P_TP=4 > D_TP=2 on tp_rank=1: g0 (2 heads, dup_stride=2) keeps
    # offset 0 while g1 (8 heads, dup_stride=1) writes to offset 1.
    p_gt_d_plan = SimpleNamespace(rank_offset_factor=0)
    d_meta = SimpleNamespace(engine_id="d_eng")
    assert hw._region_rank_offset_factor(p_gt_d_plan, 0, d_meta) == 0
    assert hw._region_rank_offset_factor(p_gt_d_plan, 1, d_meta) == 1

    # _fa_desc_group_ids preserves per-region group mapping when
    # _transfer_layer_region_indices is empty and SSM placeholder slots exist.
    hw._transfer_layer_region_indices = ()
    hw._ssm_region_indices = [0]
    hw._group_spec_types = (MambaSpec, FullAttentionSpec, FullAttentionSpec)
    hw.region_group_ids = [0, 1, 2]
    hw.region_num_blocks = [2, 2, 2]
    assert hw._fa_desc_group_ids(6, 1) == [1, 1, 1, 1, 2, 2]
    hw._group_spec_types = (FullAttentionSpec, FullAttentionSpec)

    # Per-group splitting when P_TP=2 -> D_TP=4: g0 has 1 target split (replicated
    # head across D0,D1), g1 has 2 target splits (head split across D0,D1).
    hw.region_group_ids = [0, 1]
    hw.region_num_blocks = [1, 1]
    hw._transfer_layer_region_indices = (0, 1)
    hw._fa_desc_replicated = lambda n: [False] * n
    hetero_plan = SimpleNamespace(
        all_source_ranks=[0, 1],
        source_ranks_per_group=[[0], [0, 1]],
        rank_offset_factor=0,
    )
    src_fa = np.asarray([[0x2000, 256, 0], [0x3000, 512, 0]], dtype=np.uint64)
    hetero_splits = list(
        hw._build_local_splits_from_plan(hetero_plan, src_fa, num_fa_descs=2)
    )
    assert hetero_splits[0] == [(0x2000, 256, 0), (0x3000, 256, 0)]
    assert hetero_splits[1] == [(0x2000, 256, 0), (0x3100, 256, 0)]

    # 3. _normalize_padded_hma_kv_caches without model hardcode:
    #    - Unpadded standalone MLA (GLM-5.3 / DeepSeek) returns unchanged.
    #    - Larger padded primary wins over smaller padded side-cache even when
    #      smaller cache has an earlier layer index.
    #    - Attention-only PP stage (_ssm_region_indices=[]) is NOT overwritten.
    rw = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    rw.use_host_buffer = False
    rw._is_csa_linear = False
    rw.nixl_memory_type = "VRAM"
    rw._physical_blocks_per_logical_kv_block = 1
    mla_t = torch.empty((4, 32), dtype=torch.bfloat16)
    mla_spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=32, dtype=torch.bfloat16
    )
    rw._layer_specs = {"model.layers.0.mla": mla_spec}
    rw.kv_cache_config = SimpleNamespace(
        num_blocks=4, transfer_group_index_by_layer={}, transfer_groups=()
    )
    norm_mla, padded_map = rw._normalize_padded_hma_kv_caches(
        {"model.layers.0.mla": mla_t}
    )
    assert norm_mla == {"model.layers.0.mla": mla_t}
    assert padded_map == {}
    assert rw._deferred_padded_hma_regions == []

    # Larger padded primary vs smaller padded side-cache sharing base_addr.
    pool = torch.empty((4, 256), dtype=torch.uint8)
    small_side = pool[:, :32]  # payload=32B, stride=256B, earlier layer index 0
    big_primary = pool[:, :128]  # payload=128B, stride=256B, later layer index 5
    s_small = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.bfloat16,
        page_size_padded=256,
    )
    s_big = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.bfloat16,
        page_size_padded=256,
    )
    rw._layer_specs = {"model.layers.0.side": s_small, "model.layers.5.main": s_big}
    norm_pair, padded_pair = rw._normalize_padded_hma_kv_caches(
        {"model.layers.0.side": small_side, "model.layers.5.main": big_primary}
    )
    assert "model.layers.5.main" in norm_pair
    assert "model.layers.0.side" not in norm_pair
    assert padded_pair[int(pool.data_ptr())] == 128
    assert len(rw._deferred_padded_hma_regions) == 1
    assert rw._deferred_padded_hma_regions[0][6] == ["model.layers.0.side"]

    # Attention-only PP stage with realistic PP-projected _group_spec_types
    # (still containing an empty MambaSpec group) keeps _ssm_region_indices=[]
    # and refreshes src_blocks_data_by_block_size on append.
    rw.engine_id = "eng"
    rw.tp_rank = 0
    rw.block_size = 16
    rw._has_mamba = True
    rw._group_spec_types = (MambaSpec, FullAttentionSpec, MLAAttentionSpec)
    rw._ssm_region_indices = []
    rw.kv_caches_base_addr = {"eng": {0: [int(pool.data_ptr())]}}
    rw.block_len_per_layer = [128]
    rw.block_stride_per_layer = [256]
    rw.region_num_blocks = [4]
    rw.region_group_ids = [0]
    rw.region_names = ["model.layers.5.main"]
    rw.region_mem_types = ["VRAM"]
    rw._region_is_mla = [False]
    rw.src_xfer_handles_by_block_size = {}
    rw.src_blocks_data_by_block_size = {}
    new_descs = np.zeros((8, 3), dtype=np.uint64)
    rw.register_local_xfer_handler = lambda _bs: ("handle", new_descs)
    rw._append_deferred_padded_hma_regions()
    assert rw._ssm_region_indices == []
    assert rw.src_blocks_data_by_block_size[16] is new_descs


def test_speculator_exception_recovery_and_custom_ops_topk_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-step decode exception must restore draft state; topk validates dtypes."""
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar import _custom_ops
    from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive.speculator import (
        make_multi_step_decode,
    )

    events: list[bool] = []
    fake_model = SimpleNamespace(
        set_draft_multi_step_active=lambda active: events.append(active)
    )
    fake_spec = SimpleNamespace(
        model=fake_model,
        decode_cudagraph_manager=None,
    )

    def crashing_msd(*_args, **_kwargs):
        events.append(True)
        raise RuntimeError("boom")

    wrapped = make_multi_step_decode(crashing_msd)
    monkeypatch.setattr(
        "vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive.speculator._use_tp1_full_draft_graph",
        lambda _s: True,
    )
    with pytest.raises(RuntimeError, match="boom"):
        wrapped(
            fake_spec,
            1,
            False,
            SimpleNamespace(cg_mode=CUDAGraphMode.NONE),
            None,
            1,
        )
    assert events == [True, False]

    # _custom_ops.topk_softmax rejects non-int32/int64 topk_ids.
    with pytest.raises(ValueError, match="int32 or int64"):
        _custom_ops.topk_softmax(
            torch.empty((2, 2), dtype=torch.float32),
            torch.empty((2, 2), dtype=torch.uint8),
            torch.empty((2, 2), dtype=torch.int32),
            torch.empty((2, 4), dtype=torch.float32),
        )


def test_asymmetric_pull_pd_preserves_shared_target_mtp_eagle_group() -> None:
    """Shared target+MTP group marked is_eagle_group=True must not be dropped on Pull."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl.xfer_plan_mixin import (
        _select_asymmetric_pull_transfer_group_ids,
    )

    t_groups = [
        SimpleNamespace(
            layer_names=["model.layers.3.self_attn", "mtp.layers.40.self_attn"],
            is_eagle_group=True,
        ),
        SimpleNamespace(
            layer_names=["model.layers.0.linear_attn"],
            is_eagle_group=False,
        ),
        SimpleNamespace(
            layer_names=["mtp.layers.40.indexer.compressed_key_cache"],
            is_eagle_group=True,
        ),
    ]

    # Producer without MTP has 2 groups (main attn + linear); consumer has 3
    # (shared target+MTP main attn, linear, draft-only compressed-K).
    transfer_ids = _select_asymmetric_pull_transfer_group_ids(
        t_groups, num_remote_groups=2, target_total_layers=40
    )
    assert transfer_ids == [0, 1]
