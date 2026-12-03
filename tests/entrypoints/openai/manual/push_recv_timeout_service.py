# SPDX-License-Identifier: Apache-2.0
"""Real Push scheduler + OpenAI generators; synthetic KV, no model execution."""

import ast
import asyncio
import hashlib
import json
import os
import textwrap
import uuid
from http import HTTPStatus
from pathlib import Path
from types import MethodType

import torch
import uvicorn
from fastapi import FastAPI
from fastapi import Request as HTTPRequest
from fastapi.responses import JSONResponse, StreamingResponse
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.entrypoints.openai.chat_completion import serving
from vllm.exceptions import GenerationError
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched import scheduler as sched
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

# CPU-only integration deliberately omits IxFormer/model OOT registrations.
# Register the exact two production wiring modules used by this test.
from vllm_iluvatar.ilu_patch.general_patches import (
    patch_chat_stream_errors,
    patch_push_recv_timeout,
)

patch_push_recv_timeout.register()
patch_chat_stream_errors.register()

ROOT = Path(os.environ.get("KV_TIMEOUT_PROBE_DIR", "/tmp/ilu-kv-timeout-probe"))
MODEL = ROOT / "synthetic-model-config"
MODEL.mkdir(parents=True, exist_ok=True)
(MODEL / "config.json").write_text(
    json.dumps(
        {
            "architectures": ["OPTForCausalLM"],
            "model_type": "opt",
            "hidden_size": 64,
            "ffn_dim": 128,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "max_position_embeddings": 128,
            "vocab_size": 128,
            "word_embed_proj_dim": 64,
        }
    )
)
init_none_hash(sha256)
app = FastAPI()

# Compile the unmodified installed method for a negative control. No source
# files are edited, and each control uses its own scheduler instance.
source_path = Path(sched.__file__)
source = source_path.read_text()
tree = ast.parse(source)
cls = next(
    n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Scheduler"
)
method = next(
    n
    for n in cls.body
    if isinstance(n, ast.FunctionDef) and n.name == "update_from_output"
)
namespace = dict(vars(sched))
exec(
    compile(
        textwrap.dedent(ast.get_source_segment(source, method)),
        str(source_path),
        "exec",
    ),
    namespace,
)
baseline_update = namespace["update_from_output"]


def new_scheduler(baseline=False):
    model = ModelConfig(model=str(MODEL), max_model_len=128, skip_tokenizer_init=True)
    cache = CacheConfig(block_size=16, enable_prefix_caching=False)
    cache.num_gpu_blocks = 11
    config = VllmConfig(
        model_config=model,
        cache_config=cache,
        device_config=DeviceConfig("cpu"),
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=128,
            max_num_seqs=4,
            max_model_len=128,
            async_scheduling=False,
            is_encoder_decoder=model.is_encoder_decoder,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="IluNixlPushConnector",
            kv_connector_module_path="vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push",
            kv_role="kv_consumer",
            kv_connector_extra_config={"push_registration_timeout": 2},
        ),
    )
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float32
    )
    kv = KVCacheConfig(
        num_blocks=11,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    register_all_kvcache_specs(config)
    scheduler = sched.Scheduler(
        vllm_config=config,
        kv_cache_config=kv,
        block_size=16,
        structured_output_manager=StructuredOutputManager(config),
        log_stats=False,
    )
    if baseline:
        scheduler.update_from_output = MethodType(baseline_update, scheduler)
    return scheduler


def empty_result(completed=()):
    return ModelRunnerOutput(
        req_ids=[],
        req_id_to_index={},
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        kv_connector_output=KVConnectorOutput(finished_recving=set(completed)),
    )


async def exercise(case):
    baseline = case == "baseline"
    scheduler = new_scheduler(baseline)
    rid = "recv-timeout-" + uuid.uuid4().hex
    request = Request(
        rid,
        [1] * 80,
        SamplingParams(max_tokens=1, ignore_eos=True),
        None,
        block_hasher=get_request_block_hasher(16, sha256),
    )
    request.kv_transfer_params = dict(
        do_remote_prefill=True,
        do_remote_decode=False,
        remote_engine_id="synthetic-no-write",
        remote_request_id=rid,
        remote_host="127.0.0.1",
        remote_port=19999,
        remote_block_ids=[[1, 2, 3, 4, 5]],
        remote_num_tokens=80,
        tp_size=1,
        pp_size=1,
        dcp_size=1,
    )
    scheduler.add_request(request)
    first = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS, request.status
    assert scheduler.connector.connector_scheduler._push_registration_deadlines
    scheduler.update_from_output(first, empty_result())
    before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    start = asyncio.get_running_loop().time()
    await asyncio.sleep(0.1 if case == "healthy" else 2.1)
    output = scheduler.schedule()
    complete = [rid] if case in ("healthy", "race") else []
    response = scheduler.update_from_output(output, empty_result(complete))
    outputs = [item for eco in response.values() for item in eco.outputs]
    if complete:
        step = scheduler.schedule()
        result = ModelRunnerOutput(
            req_ids=[rid],
            req_id_to_index={rid: 0},
            sampled_token_ids=[[42]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        response = scheduler.update_from_output(step, result)
        outputs = [item for eco in response.values() for item in eco.outputs]
        assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    elapsed = asyncio.get_running_loop().time() - start
    row = dict(
        case=case,
        request_id=rid,
        elapsed=elapsed,
        status=request.status.name,
        free_before=before,
        free_after=scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
        running=len(scheduler.running),
        waiting=len(scheduler.waiting) + len(scheduler.kv_holding_waiting),
        upstream_scheduler_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
    )
    if baseline:
        assert not outputs and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        row["baseline_still_waiting"] = True
        scheduler.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
    elif case == "timeout":
        assert request.status == RequestStatus.FINISHED_ERROR and len(outputs) == 1
        assert row["free_after"] == before and not row["running"] and not row["waiting"]
    if case in ("timeout", "baseline"):
        scheduler._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_recving={rid})
        )
        row["free_after_late_completion"] = (
            scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        )
        assert row["free_after_late_completion"] == 10
    with (ROOT / "synthetic-events.jsonl").open("a") as target:
        target.write(json.dumps(row) + "\n")
    if baseline:
        return row
    (engine_output,) = outputs
    finish = str(engine_output.finish_reason)
    token_ids = list(engine_output.new_token_ids)
    completion = CompletionOutput(
        0,
        "" if finish == "error" else "OK",
        token_ids,
        None,
        None,
        finish_reason=finish,
    )
    return RequestOutput(rid, "synthetic", [1] * 80, None, [completion], True)


def handler():
    obj = object.__new__(serving.OpenAIServingChat)
    obj.response_role = "assistant"
    obj.parser_cls = None
    obj.system_fingerprint = None
    obj.enable_force_include_usage = False
    obj.enable_prompt_tokens_details = False
    obj.enable_per_request_metrics = False
    obj._include_reasoning_tokens_details = False
    obj.enable_log_outputs = False
    obj.enable_auto_tools = False
    return obj


@app.get("/health")
def health():
    return dict(
        ready=True,
        patched=getattr(
            sched.Scheduler.update_from_output, "_ilu_push_recv_timeout", False
        ),
        vllm_source=str(source_path),
        upstream_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
    )


@app.post("/reproduce-baseline")
async def reproduce():
    return await exercise("baseline")


@app.post("/v1/chat/completions")
async def chat(raw: HTTPRequest):
    body = await raw.json()
    request = serving.ChatCompletionRequest(**body)
    case = raw.query_params.get("case", "timeout")
    obj = handler()
    metadata = serving.RequestResponseMetadata(
        request_id="chatcmpl-" + uuid.uuid4().hex
    )

    async def generate():
        yield await exercise(case)

    args = (
        request,
        generate(),
        metadata.request_id,
        "synthetic",
        [],
        object(),
        metadata,
    )
    if request.stream:
        return StreamingResponse(
            obj.chat_completion_stream_generator(*args), media_type="text/event-stream"
        )
    try:
        response = await obj.chat_completion_full_generator(*args)
    except GenerationError:
        response = obj.create_error_response(
            "Internal server error",
            err_type="InternalServerError",
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        )
    data = response.model_dump()
    return JSONResponse(data, status_code=data.get("error", {}).get("code", 200))


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("KV_TIMEOUT_PROBE_PORT", "16645")),
        log_level="info",
    )
