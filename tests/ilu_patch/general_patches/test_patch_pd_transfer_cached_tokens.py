# SPDX-License-Identifier: Apache-2.0
"""CPU prefix hits remain visible; remote prefill transfers are not cache hits."""

from types import SimpleNamespace

import pytest
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.metrics.loggers import PrometheusStatLogger
from vllm.v1.metrics.stats import IterationStats, PrefillStats

from vllm_iluvatar import ilu_patch
from vllm_iluvatar.ilu_patch.general_patches.kv_transfer import (
    patch_pd_transfer_cached_tokens,
)
from vllm_iluvatar.v1.engine.output_processor import (
    GlmStreamingOutputCollector,
    make_update_stats_from_output,
)


@pytest.fixture(scope="module", autouse=True)
def apply_patch():
    patch_pd_transfer_cached_tokens._apply()


def add_request(processor, request_id, transfer, *, extra_args=None):
    if extra_args is None and transfer is not None:
        extra_args = {"kv_transfer_params": transfer}
    processor.add_request(
        EngineCoreRequest(
            request_id=request_id,
            external_req_id=request_id,
            prompt_token_ids=[1] * 4864,
            mm_features=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            sampling_params=SamplingParams(
                detokenize=False,
                extra_args=extra_args,
            ),
            pooling_params=None,
        ),
        prompt=None,
    )


def output(request_id, local, external, *, finish_reason=FinishReason.LENGTH):
    stats = PrefillStats()
    stats.set(4864, local, external)
    return EngineCoreOutput(
        request_id=request_id,
        new_token_ids=[42],
        prefill_stats=stats,
        finish_reason=finish_reason,
    )


class _MetricSink:
    def __init__(self):
        self.inc_values = []
        self.observed = []

    def inc(self, value=1):
        self.inc_values.append(value)

    def observe(self, value):
        self.observed.append(value)

    def set(self, _value):
        pass


def _make_prom_logger():
    from vllm.v1.metrics.stats import PromptTokenStats

    logger = object.__new__(PrometheusStatLogger)
    logger.kv_cache_metrics_enabled = False
    logger.gauge_lora_info = None
    logger.counter_corrupted_requests = [_MetricSink()]
    logger.counter_num_preempted_reqs = [_MetricSink()]
    logger.counter_prompt_tokens = [_MetricSink()]
    logger.counter_prompt_tokens_by_source = {
        source: [_MetricSink()] for source in PromptTokenStats.ALL_SOURCES
    }
    logger.counter_prompt_tokens_cached = [_MetricSink()]
    logger.counter_generation_tokens = [_MetricSink()]
    logger.histogram_iteration_tokens = [_MetricSink()]
    logger.histogram_max_num_generation_tokens_request = [_MetricSink()]
    logger.histogram_n_request = [_MetricSink()]
    logger.histogram_time_to_first_token = [_MetricSink()]
    logger.histogram_inter_token_latency = [_MetricSink()]
    logger.counter_request_success = {
        reason: [_MetricSink()] for reason in FinishReason
    }
    logger.histogram_e2e_time_request = [_MetricSink()]
    logger.histogram_queue_time_request = [_MetricSink()]
    logger.histogram_prefill_time_request = [_MetricSink()]
    logger.histogram_inference_time_request = [_MetricSink()]
    logger.histogram_decode_time_request = [_MetricSink()]
    logger.histogram_request_num_preemptions = [_MetricSink()]
    logger.histogram_prefill_kv_computed_request = [_MetricSink()]
    logger.histogram_num_prompt_tokens_request = [_MetricSink()]
    logger.histogram_num_generation_tokens_request = [_MetricSink()]
    logger.histogram_request_time_per_output_token = [_MetricSink()]
    logger.histogram_max_tokens_request = [_MetricSink()]
    return logger


@pytest.mark.parametrize(
    "transfer,local,external,expected",
    [
        (None, 0, 4096, 4096),
        ({"do_remote_decode": True}, 0, 4096, 4096),
        ({"do_remote_prefill": False}, 1024, 3072, 4096),
        (None, 4096, 0, 4096),
        ({"do_remote_prefill": True}, 0, 4096, 0),
        ({"do_remote_prefill": True}, 1024, 3072, 1024),
        (
            {"do_remote_prefill": True, "remote_prefill_cached_tokens": 2048},
            0,
            4096,
            2048,
        ),
    ],
    ids=[
        "cpu",
        "producer_cpu",
        "mixed_cache",
        "gpu",
        "remote_cold",
        "remote_local_hit",
        "remote_producer_usage",
    ],
)
def test_cache_usage_distinguishes_cpu_reuse_from_remote_prefill(
    transfer, local, external, expected
):
    processor = OutputProcessor(tokenizer=None, log_stats=False)
    add_request(processor, "request", transfer)
    event = output("request", local, external)
    result = processor.process_outputs([event]).request_outputs[0]
    assert result.num_cached_tokens == expected
    assert result.outputs[0].token_ids == [42]
    assert event.prefill_stats.num_external_cached_tokens == external
    assert event.prefill_stats.num_computed_tokens == 4864 - local - external
    assert not processor.has_unfinished_requests()


def test_mixed_batch_and_reused_request_id_keep_independent_cache_accounting():
    processor = OutputProcessor(tokenizer=None, log_stats=False)
    add_request(processor, "remote", {"do_remote_prefill": True})
    add_request(processor, "cpu", {"do_remote_decode": True})
    results = processor.process_outputs(
        [output("remote", 0, 4096), output("cpu", 0, 4096)]
    ).request_outputs
    assert {r.request_id: r.num_cached_tokens for r in results} == {
        "remote": 0,
        "cpu": 4096,
    }
    add_request(processor, "remote", None)
    result = processor.process_outputs([output("remote", 0, 4096)])
    assert result.request_outputs[0].num_cached_tokens == 4096


def test_iteration_stats_excludes_remote_prefill_from_cached_tokens():
    processor = OutputProcessor(tokenizer=None, log_stats=True)
    add_request(processor, "remote", {"do_remote_prefill": True})
    add_request(processor, "producer", {"do_remote_decode": True})

    remote_stats = IterationStats()
    processor.process_outputs(
        [output("remote", 1024, 3072)],
        engine_core_timestamp=1.0,
        iteration_stats=remote_stats,
    )
    assert remote_stats.prompt_token_stats.cached_tokens == 1024
    assert remote_stats.prompt_token_stats.local_cache_hit == 1024
    assert remote_stats.prompt_token_stats.external_kv_transfer == 3072
    assert remote_stats.prompt_token_stats.computed == 4864 - 1024 - 3072
    assert remote_stats.prompt_token_stats.total == 4864

    producer_stats = IterationStats()
    processor.process_outputs(
        [output("producer", 0, 4096)],
        engine_core_timestamp=1.0,
        iteration_stats=producer_stats,
    )
    assert producer_stats.prompt_token_stats.cached_tokens == 4096
    assert producer_stats.prompt_token_stats.local_cache_hit == 0
    assert producer_stats.prompt_token_stats.external_kv_transfer == 4096
    assert producer_stats.prompt_token_stats.computed == 4864 - 4096
    assert producer_stats.prompt_token_stats.total == 4864


@pytest.mark.parametrize(
    "transfer,local,external,expected_api_cached,expected_prom_cached",
    [
        ({"do_remote_prefill": True}, 0, 4096, 0, 0),
        ({"do_remote_prefill": True}, 1024, 3072, 1024, 1024),
        (
            {"do_remote_prefill": True, "remote_prefill_cached_tokens": 2048},
            0,
            4096,
            2048,
            0,
        ),
        ({"do_remote_decode": True}, 0, 4096, 4096, 4096),
    ],
    ids=["remote_cold", "remote_local_hit", "remote_override", "producer_cpu"],
)
def test_prometheus_prefill_kv_computed_tokens_preserved(
    transfer, local, external, expected_api_cached, expected_prom_cached
):
    processor = OutputProcessor(tokenizer=None, log_stats=True)
    add_request(processor, "req", transfer)
    req_state = processor.request_states["req"]
    iter_stats = IterationStats()
    result = processor.process_outputs(
        [output("req", local, external)],
        engine_core_timestamp=1.0,
        iteration_stats=iter_stats,
    ).request_outputs[0]

    prom = _make_prom_logger()
    prom.record(scheduler_stats=None, iteration_stats=iter_stats)

    assert result.num_cached_tokens == expected_api_cached
    assert req_state.num_cached_tokens == expected_api_cached
    assert prom.counter_prompt_tokens_cached[0].inc_values == [expected_prom_cached]
    assert prom.histogram_prefill_kv_computed_request[0].observed == [768]


@pytest.mark.parametrize("log_stats", [False, True])
def test_multistep_decode_keeps_api_usage_and_computed_metric(log_stats):
    processor = OutputProcessor(tokenizer=None, log_stats=log_stats)
    add_request(processor, "req", {"do_remote_prefill": True})
    req_state = processor.request_states["req"]

    step1_stats = IterationStats() if log_stats else None
    r1 = processor.process_outputs(
        [output("req", 1024, 3072, finish_reason=None)],
        engine_core_timestamp=1.0 if log_stats else None,
        iteration_stats=step1_stats,
    ).request_outputs[0]
    assert r1.num_cached_tokens == 1024
    assert req_state.num_cached_tokens == 1024

    step2_stats = IterationStats() if log_stats else None
    r2 = processor.process_outputs(
        [EngineCoreOutput(request_id="req", new_token_ids=[43], finish_reason=None)],
        engine_core_timestamp=1.1 if log_stats else None,
        iteration_stats=step2_stats,
    ).request_outputs[0]
    assert r2.num_cached_tokens == 1024

    step3_stats = IterationStats() if log_stats else None
    r3 = processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="req",
                new_token_ids=[44],
                finish_reason=FinishReason.LENGTH,
            )
        ],
        engine_core_timestamp=1.2 if log_stats else None,
        iteration_stats=step3_stats,
    ).request_outputs[0]
    assert r3.num_cached_tokens == 1024
    assert req_state.num_cached_tokens == 1024

    if log_stats:
        prom = _make_prom_logger()
        prom.record(scheduler_stats=None, iteration_stats=step1_stats)
        prom.record(scheduler_stats=None, iteration_stats=step3_stats)
        assert prom.counter_prompt_tokens_cached[0].inc_values == [1024, 0]
        assert prom.histogram_prefill_kv_computed_request[0].observed == [768]


@pytest.mark.parametrize("glm_first", [True, False], ids=["glm_then_pd", "pd_then_glm"])
def test_composes_with_glm_mtp_update_stats_hook(glm_first):
    processor = OutputProcessor(tokenizer=None, log_stats=True)
    failed_streams = []
    if glm_first:
        processor._update_stats_from_output = make_update_stats_from_output(
            processor._update_stats_from_output, failed_streams
        )
    add_request(processor, "req", {"do_remote_prefill": True})
    if not glm_first:
        processor._update_stats_from_output = make_update_stats_from_output(
            processor._update_stats_from_output, failed_streams
        )

    req_state = processor.request_states["req"]
    req_state.queue = object.__new__(GlmStreamingOutputCollector)
    req_state.queue.output = None
    req_state.queue.ready = SimpleNamespace(set=lambda: None)
    req_state.queue.aggregate = True
    req_state.queue.close = lambda: None
    req_state.prompt_token_ids = [1] * 4865
    req_state.prompt_len = 4865
    req_state._ilu_pending_splice = (4860, 4, 99)

    iter_stats = IterationStats()
    processor.process_outputs(
        [output("req", 1024, 3072, finish_reason=FinishReason.LENGTH)],
        engine_core_timestamp=1.0,
        iteration_stats=iter_stats,
    )
    prom = _make_prom_logger()
    prom.record(scheduler_stats=None, iteration_stats=iter_stats)

    assert req_state.prompt_len == 4864
    assert req_state.num_cached_tokens == 1024
    assert prom.counter_prompt_tokens_cached[0].inc_values == [1024]
    assert prom.histogram_prefill_kv_computed_request[0].observed == [768]


@pytest.mark.parametrize(
    "extra_args",
    [None, {}, {"kv_transfer_params": None}],
    ids=["none", "empty_extra", "none_transfer"],
)
def test_empty_extra_args_and_idempotent_apply(extra_args):
    wrapped_add = OutputProcessor.add_request
    patch_pd_transfer_cached_tokens._apply()
    assert OutputProcessor.add_request is wrapped_add
    assert not getattr(OutputProcessor.process_outputs, "_ilu_pd_transfer_usage", False)

    processor = OutputProcessor(tokenizer=None, log_stats=False)
    add_request(processor, "req", None, extra_args=extra_args)
    assert not getattr(processor, "_ilu_pd_transfer_hooks", False)
    result = processor.process_outputs([output("req", 0, 4096)]).request_outputs[0]
    assert result.num_cached_tokens == 4096

    discovered = dict(ilu_patch._iter_patch_modules())
    assert patch_pd_transfer_cached_tokens.__name__ in discovered
