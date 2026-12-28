# SPDX-License-Identifier: Apache-2.0
"""Exercise allocation, copy-on-write and teardown of shared MLA scales."""

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import vllm.envs as envs
from vllm.utils import torch_utils
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MLAAttentionSpec,
    compute_layer_kv_cache_shape_bytes,
)
from vllm.v1.worker import utils
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from tests.conftest import requires_cuda
from vllm_iluvatar.ilu_util import arch
from vllm_iluvatar.models.hy_v4.attention import HYV4MLAAttentionLayer
from vllm_iluvatar.models.hy_v4.flashmla_sparse import (
    HYV4FlashMLASparseBackend,
    HYV4FlashMLASparseImpl,
)
from vllm_iluvatar.models.hy_v4.int8_indexer import HYV4Int8IndexerCache
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerBackend,
)
from vllm_iluvatar.v1.kv_cache_interface import _mla_attention_scale_page_size_bytes
from vllm_iluvatar.v1.worker.gpu.model_runner import (
    IluvatarGPUModelRunner,
    allocate_kv_cache_scale,
    bind_kv_cache_scale,
)
from vllm_iluvatar.v1.worker.gpu_worker import IluWorker


@pytest.fixture(autouse=True)
def _enable_mla_int8(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_ILU_MLA_ATTN_QUANT_TYPE", "INT8", raising=False)
    monkeypatch.setattr(envs, "VLLM_ILU_FLASH_ATTN_QUANT_TYPE", "", raising=False)


def _allocate_tail(count, manager_size, device):
    backends = [HYV4FlashMLASparseBackend, IluDeepseekV32IndexerBackend]
    kernel_size = utils.select_common_block_size(manager_size, backends)
    assert kernel_size == 64
    spec = MLAAttentionSpec(
        block_size=manager_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.int8,
        cache_dtype_str="auto",
    )
    shape = compute_layer_kv_cache_shape_bytes(spec, count, kernel_size)
    payload_bytes = torch.Size(shape).numel()
    scale_bytes = count * _mla_attention_scale_page_size_bytes(spec)
    tensor = SimpleNamespace(
        layers=["mla"], size=payload_bytes + scale_bytes, scale_size=scale_bytes
    )
    raw = torch.empty(tensor.size, device=device, dtype=torch.int8)
    payload = raw[:payload_bytes].view(shape)
    scales = allocate_kv_cache_scale(
        {"mla": payload},
        SimpleNamespace(num_blocks=count, kv_cache_tensors=[tensor]),
        raw.device,
        layout=None,
        kernel_block_sizes=[kernel_size],
    )["mla"][0]
    assert scales.shape == (count * (manager_size // kernel_size), kernel_size, 2)
    assert scales.stride() == (2 * kernel_size, 2, 1)
    assert scales.data_ptr() == raw.data_ptr() + payload_bytes
    return payload, scales


def _copy_after_worker_init(monkeypatch, count, caches, scales):
    # Only substitute allocation. The worker must restore the community V2
    # runner before we exercise the same update_requests used in inference.
    def allocate(self, config, **kwargs):
        self.kv_cache_config = config
        self.kv_caches = list(caches)
        self.kv_scale_caches = scales

    monkeypatch.setattr(IluvatarGPUModelRunner, "initialize_kv_cache", allocate)
    runner = object.__new__(GPUModelRunner)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.device = caches[0].device
    if runner.device.type == "cpu":
        monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    runner.req_states = SimpleNamespace(
        num_computed_tokens_np=np.zeros(1, dtype=np.int32),
        num_computed_prefill_tokens=np.zeros(1, dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.zeros(1, dtype=np.int32)),
    )
    worker = object.__new__(IluWorker)
    worker.model_runner = runner
    worker.cache_config = SimpleNamespace()
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_cumem_allocator=False),
        kv_transfer_config=None,
    )
    worker.initialize_from_config(
        KVCacheConfig(num_blocks=count, kv_cache_groups=[], kv_cache_tensors=[])
    )
    assert type(worker.model_runner) is GPUModelRunner
    output = SchedulerOutput.make_empty()
    output.kv_cache_block_copies = [KVCacheBlockCopy(0, 1), KVCacheBlockCopy(1, 2)]
    worker.model_runner.update_requests(output)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "manager_size,colocated", [(64, False), (128, False), (64, True)]
)
def test_mla_scale_copy_on_write(monkeypatch, device, manager_size, colocated):
    count = 4
    if colocated:
        bs, dim = manager_size, 576
        page = bs * (dim + 8)
        raw = torch.zeros(count * page, dtype=torch.uint8, device=device)
        payload = raw.as_strided((count, 1, bs, dim), (page, bs * dim, dim, 1))
        scales = raw.view(torch.float32).as_strided(
            (count, bs, 2), (page // 4, 2, 1), storage_offset=bs * dim // 4
        )
    else:
        payload, scales = _allocate_tail(count, manager_size, device)
    for i in range(payload.shape[0]):
        payload[i].fill_(i + 10)
        scales[i].fill_(i + 100)
    expected_payload, expected_scales = payload.clone(), scales.clone()
    for expected in (expected_payload, expected_scales):
        pages = expected.view(count, -1)
        pages[[1, 2]] = pages[[0, 1]]
    # The first cache may have a different kernel block size. Shared layers
    # must not apply the 0 -> 1 -> 2 copies twice.
    indexer = torch.zeros((count, 64, 132), dtype=torch.uint8, device=device)
    entry = [scales]
    _copy_after_worker_init(
        monkeypatch, count, [indexer, payload, payload], [[None], entry, entry]
    )
    torch.testing.assert_close(payload, expected_payload, rtol=0, atol=0)
    torch.testing.assert_close(scales, expected_scales, rtol=0, atol=0)


@pytest.mark.parametrize("quant", ["KINT8", "KVINT8"])
def test_flash_copy_skips_static_v_scale(monkeypatch, quant):
    monkeypatch.setattr(envs, "VLLM_ILU_MLA_ATTN_QUANT_TYPE", "")
    monkeypatch.setattr(envs, "VLLM_ILU_FLASH_ATTN_QUANT_TYPE", quant)
    count = 4
    k = torch.arange(count, dtype=torch.int8).view(count, 1, 1, 1)
    k_scale = k.float().view(count, 1, 1)
    v = k.clone() if quant == "KVINT8" else k.bfloat16()
    v_scale = torch.arange(4.0).view(1, 4) if quant == "KVINT8" else None
    _copy_after_worker_init(monkeypatch, count, [k], [[k_scale, v, v_scale]])
    for view in (k, k_scale, v):
        assert view.flatten().tolist() == [0, 0, 1, 3]
    if v_scale is not None:
        assert v_scale.tolist() == [[0, 1, 2, 3]]


def _bind_mla(payload, scales):
    # Exercise the V2 runner assignment and the community MLA layer's H=1 view.
    layer = HYV4MLAAttentionLayer.__new__(HYV4MLAAttentionLayer)
    torch.nn.Module.__init__(layer)
    layer.impl = HYV4FlashMLASparseImpl.__new__(HYV4FlashMLASparseImpl)
    layer._vllm_config = SimpleNamespace(
        kernel_config=SimpleNamespace(enable_jit_warmup=False)
    )
    name = "layers.0.attn"
    context = {name: layer}
    utils.bind_kv_cache_to_layers({name: payload}, context)
    entries = []
    bind_kv_cache_scale({name: [scales]}, context, entries, num_attn_module=1)
    assert layer.kv_cache_scale is entries[0]
    assert layer.impl.hyv4_kv_cache_scale is scales
    return layer


def test_indexer_rejects_separate_scale_storage():
    indexer = HYV4Int8IndexerCache.__new__(HYV4Int8IndexerCache)
    torch.nn.Module.__init__(indexer)
    name = "layers.0.indexer"
    context = {name: indexer}
    bind_kv_cache_scale({name: [None]}, context, [], num_attn_module=1)
    assert indexer.kv_cache_scale == [None]
    with pytest.raises(ValueError, match="grouped cache"):
        bind_kv_cache_scale({name: [torch.ones(1)]}, context, [], num_attn_module=1)
    assert indexer.kv_cache_scale == [None]


def test_mla_rebind_replaces_impl_view():
    payload, scales = _allocate_tail(2, 64, "cpu")
    layer = _bind_mla(payload, scales)
    first = weakref.ref(scales)
    replacement = torch.ones_like(scales)
    name = "layers.0.attn"
    bind_kv_cache_scale({name: [replacement]}, {name: layer}, [], num_attn_module=1)
    assert layer.impl.hyv4_kv_cache_scale is replacement
    del scales
    assert first() is None
    bind_kv_cache_scale({name: [None]}, {name: layer}, [], num_attn_module=1)
    assert layer.impl.hyv4_kv_cache_scale is None


def test_mla_cleanup_releases_impl_view(monkeypatch):
    from vllm_iluvatar.ilu_patch.general_patches.kv_cache import patch_kv_cache_cleanup

    # Limit the wrapper to this test's module reference.
    monkeypatch.setattr(
        patch_kv_cache_cleanup.p, "rebind_module_func", monkeypatch.setattr
    )
    patch_kv_cache_cleanup._apply()
    payload, scales = _allocate_tail(2, 64, "cpu")
    layer = _bind_mla(payload, scales)
    view = weakref.ref(scales)
    del payload, scales
    utils.clear_layer_kv_caches(iter([layer]))
    gc.collect()
    assert not layer.kv_cache.numel() and not layer.kv_cache_scale
    assert layer.impl.hyv4_kv_cache_scale is None
    assert view() is None


@requires_cuda
@torch.inference_mode()
@pytest.mark.parametrize("width", [64, 2048])
def test_v2_mla_scale_binding_through_cache_write_and_read(monkeypatch, width):
    if not arch.is_ivcore11():
        pytest.skip("HY4 INT8 MLA requires BI150")
    monkeypatch.setenv("VLLM_ILU_HYV4_INT8_MLA_VALID_PREFIX", "0")
    payload, scales = _allocate_tail(1, 128, "cuda")
    payload.zero_()
    scales.zero_()
    layer = _bind_mla(payload, scales)
    layer.use_pcp = False
    layer.hisparse_cache = None
    impl = layer.impl
    impl.use_int8_mla = True
    impl.use_fp8_attn = False
    impl.index_group = None
    impl._fuse_q_int8 = False
    impl._topk_cache = None
    impl._reuses_topk_indices = False
    impl.attn_sink = None
    impl.softmax_scale = 576**-0.5
    # Write across two kernel blocks in one manager page.
    slots = torch.tensor([63, 64], device="cuda")
    latent = torch.ones(2, 512, device="cuda", dtype=torch.bfloat16)
    latent[1].fill_(3)
    rope = (2 * latent[:, :64]).unsqueeze(1)
    layer.update_kv_cache(
        latent, rope, layer.kv_cache, slots, None, "auto", torch.ones(1, device="cuda")
    )
    written = scales.view(-1, 2)[slots]
    assert (written > 0).all()
    torch.testing.assert_close(written[:, 1], 2 * written[:, 0])
    assert scales.count_nonzero() == 4
    q = torch.ones(2, 64, 576, device="cuda", dtype=torch.bfloat16)
    impl.topk_indices_buffer = torch.full(
        (2, width), -1, device="cuda", dtype=torch.int32
    )
    impl.topk_indices_buffer[:, 0] = slots
    metadata = SimpleNamespace(
        num_prefills=1,
        num_decodes=0,
        block_size=64,
        req_id_per_token=torch.zeros(4, device="cuda", dtype=torch.int32),
        block_table=torch.tensor([[0, 1]], device="cuda", dtype=torch.int32),
    )
    out, _ = impl.forward_mqa(q, layer.kv_cache, metadata, layer)
    torch.testing.assert_close(
        out, latent[:, None, :].expand(2, 64, 512), atol=0.01, rtol=0
    )
