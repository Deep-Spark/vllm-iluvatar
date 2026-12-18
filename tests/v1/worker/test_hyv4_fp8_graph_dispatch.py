# SPDX-License-Identifier: Apache-2.0
"""Exercise the community V1 dispatcher without creating CUDA graphs."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.config.compilation import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker

from vllm_iluvatar.models.hy_v4.flashmla_sparse import HYV4FlashMLASparseImpl
from vllm_iluvatar.v1.worker.gpu_worker import IluWorker


@pytest.mark.parametrize(
    "mode", [CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_AND_PIECEWISE]
)
@pytest.mark.parametrize("query_len", [1, 4], ids=["no-mtp", "mtp3"])
def test_hyv4_preserves_a_kv_when_b_arrives(monkeypatch, query_len, mode):
    config = SimpleNamespace(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=mode,
            cudagraph_capture_sizes=[query_len],
            max_cudagraph_capture_size=query_len,
        ),
        num_speculative_tokens=query_len - 1,
        lora_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, data_parallel_size=1),
        observability_config=SimpleNamespace(cudagraph_metrics=False),
    )
    config.compilation_config.set_splitting_ops_for_v1("naive")
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.vllm_config = config
    runner.compilation_config = config.compilation_config
    runner.uniform_decode_query_len = query_len
    runner.model_config = SimpleNamespace(is_encoder_decoder=False)
    runner.input_batch = SimpleNamespace(lora_id_to_lora_request={})
    runner.cudagraph_dispatcher = CudagraphDispatcher(config)
    runner.cudagraph_dispatcher.initialize_cudagraph_keys(mode, query_len)
    assert runner.cudagraph_dispatcher.cudagraph_mode == mode
    assert runner.cudagraph_dispatcher.cudagraph_keys[CUDAGraphMode.FULL]

    layer = HYV4FlashMLASparseImpl.__new__(HYV4FlashMLASparseImpl)
    layer.use_fp8_attn = True
    layer._fp8_kv_scale_frozen = False
    layer._decode_width = query_len
    layer._kv_norm = SimpleNamespace(weight=torch.full((512,), 8 / (512**0.5)))
    layer.prefix = "test.layer"
    runner.model = SimpleNamespace(modules=lambda: [SimpleNamespace(impl=layer)])
    monkeypatch.setattr(runner, "get_draft_model", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def dispatch(tokens, **kwargs):
        return runner._determine_batch_execution_and_padding(
            tokens, 1, np.array([tokens]), tokens, False, **kwargs
        )[0]

    # Without the worker's guard, the cold prompt has the same batch
    # descriptor as a captured decode, even when it contains no drafts.
    assert dispatch(query_len) == CUDAGraphMode.FULL

    worker = IluWorker.__new__(IluWorker)
    worker.model_runner = runner
    worker.use_v2_model_runner = False
    monitor = SimpleNamespace(start=lambda *a, **kw: None, free=lambda: None)
    worker._onchip_checker = worker._hbm_ecc_monitor = monitor
    monkeypatch.setattr(worker, "_configure_eager_pp_exchange", lambda: None)
    monkeypatch.setattr(
        "vllm_iluvatar.v1.worker.gpu_worker.current_platform",
        SimpleNamespace(device_id_to_physical_device_id=lambda i: i),
    )

    def warmup(_):
        assert not layer._fp8_kv_scale_calibration_enabled
        assert dispatch(query_len, force_uniform_decode=True) == CUDAGraphMode.FULL

    monkeypatch.setattr(Worker, "compile_or_warm_up_model", warmup)
    worker.compile_or_warm_up_model()

    scale = torch.tensor(1.0)
    cache = torch.empty(1, 64, 640, dtype=torch.uint8)
    encoded = {}

    # Mock only the native FP8 kernel. Eager writes enter the real cache
    # updater; replay runs the captured insert without entering Python again.
    def insert(kv, _rope, _cache, slots, k_scale, _block_size):
        values = (kv[:, 0] / k_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        for value, slot in zip(values.float(), slots.tolist()):
            if slot >= 0:
                encoded[slot] = value.item()

    import ixformer.inference.functions as ixf_ops

    monkeypatch.setattr(ixf_ops, "glm_dsa_fp8_kv_insert", insert)

    def write(value, slots):
        count = len(slots)
        kv = torch.full((count, 512), value)
        rope = torch.zeros(count, 64)
        slot_mapping = torch.tensor(slots)
        selected = dispatch(count)
        if selected == CUDAGraphMode.NONE:
            layer.do_kv_cache_update(kv, rope, cache, slot_mapping, "fp8", scale)
        else:
            insert(kv, rope, cache, slot_mapping, scale, cache.shape[1])
        return selected

    a_slots = list(range(query_len))
    assert write(2.0, [-1] * query_len) == CUDAGraphMode.NONE
    assert not layer._fp8_kv_scale_frozen
    assert write(2.0, a_slots) == CUDAGraphMode.NONE
    assert layer._fp8_kv_scale_frozen
    a_scale = scale.item()
    assert a_scale == pytest.approx(8.0 / 448)
    assert write(2.0, list(range(8, 8 + query_len))) == CUDAGraphMode.FULL
    assert write(4.0, list(range(16, 16 + query_len + 1))) == CUDAGraphMode.NONE
    assert scale.item() == a_scale
    assert encoded[16] * a_scale == pytest.approx(4.0)
    for slot in a_slots:
        assert encoded[slot] * scale.item() == pytest.approx(2.0)
