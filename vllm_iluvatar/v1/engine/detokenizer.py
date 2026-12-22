# SPDX-License-Identifier: Apache-2.0
"""Keep long-prompt decoding off the API event loop without dropping context."""

from __future__ import annotations

import asyncio
import operator

from tokenizers import Tokenizer
from vllm.v1.engine.detokenizer import FastIncrementalDetokenizer

_ASYNC_PROMPT_LENGTH = 4096


class _DecodeStream:
    """DecodeStream 0.22/0.23 state transitions using GIL-releasing decode_batch.

    The full prompt is required: truncating it changes incomplete UTF-8 and
    tokenizer-specific prefix behavior. This state belongs to one request;
    no prompt or generated text is shared or memoized across requests.
    """

    def __init__(self, ids, skip_special_tokens):
        self.ids = list(ids)
        self.skip_special_tokens = skip_special_tokens
        self.prefix = ""
        self.prefix_index = 0

    def step(self, tokenizer, token_id):
        token_id = operator.index(token_id)
        if not 0 <= token_id <= 0xFFFFFFFF:
            raise OverflowError("token id is outside the unsigned 32-bit range")

        def decode(ids):
            # Unlike decode()/DecodeStream.step(), decode_batch() releases
            # the GIL even for a single sequence and with Rayon disabled.
            return tokenizer.decode_batch([ids], self.skip_special_tokens)[0]

        if not self.prefix and self.ids:
            prefix = decode(self.ids)
            if not prefix.endswith("\ufffd"):
                self.prefix = prefix
                self.prefix_index = len(self.ids)
        self.ids.append(token_id)
        text = decode(self.ids)
        # Rust compares UTF-8 byte lengths, including for invalid-prefix
        # recovery. Code-point lengths alone would miss some error cases.
        if len(text.encode("utf-8")) > len(
            self.prefix.encode("utf-8")
        ) and not text.endswith("\ufffd"):
            if not text.startswith(self.prefix):
                raise ValueError("Invalid prefix encountered while decoding stream")
            next_text = text[len(self.prefix) :]
            next_index = len(self.ids) - self.prefix_index
            self.ids = self.ids[self.prefix_index :]
            self.prefix = decode(self.ids)
            self.prefix_index = next_index
            return next_text
        return None


class AsyncFastIncrementalDetokenizer(FastIncrementalDetokenizer):
    """Prepare one output batch asynchronously, then deliver it exactly once.

    Stop handling, special-token spacing, invalid-prefix recovery, and delta
    text all remain in the original FastIncrementalDetokenizer. Only long
    decoding work is moved to a thread. Synchronous engines and streaming
    inputs retain the native stream.
    """

    def __init__(self, tokenizer, request):
        super().__init__(tokenizer, request)
        ids = request.prompt_token_ids
        self._prompt_ids = (
            ids
            if ids
            and len(ids) >= _ASYNC_PROMPT_LENGTH
            and not getattr(request, "resumable", False)
            and type(self.stream).__module__ == "tokenizers.decoders"
            and type(self.tokenizer) is Tokenizer
            else None
        )
        self._prepared = None

    def needs_async_update(self):
        return self._prompt_ids is not None or (
            isinstance(self.stream, _DecodeStream)
            and len(self.stream.ids) >= _ASYNC_PROMPT_LENGTH
        )

    async def prepare(self, token_ids, stop_terminated):
        assert self._prepared is None
        if self._prompt_ids is not None:
            self.stream = _DecodeStream(self._prompt_ids, self.skip_special_tokens)
            self._prompt_ids = None
        # Snapshot just the generated IDs; they are normally a handful of
        # tokens. No output-processor dictionaries/asyncio queues cross threads.
        ids = list(token_ids)
        result = await asyncio.to_thread(super().update, ids, stop_terminated)
        self._prepared = (ids, stop_terminated, result)

    def update(self, new_token_ids, stop_terminated):
        if self._prepared is not None:
            ids, stop, result = self._prepared
            self._prepared = None
            if ids != new_token_ids or stop != stop_terminated:
                raise RuntimeError(
                    "Prepared detokenizer output does not match delivery"
                )
            return result
        # A synchronous engine must never switch streams after it has begun
        # decoding: the native stream already owns its incremental state.
        if new_token_ids:
            self._prompt_ids = None
        return super().update(new_token_ids, stop_terminated)


async def prepare_detokenizers(processor, outputs):
    """Bound CPU work while keeping request bookkeeping on the event loop."""
    from vllm.v1.engine import FinishReason

    limit = asyncio.Semaphore(2)

    async def prepare(detokenizer, output):
        async with limit:
            await detokenizer.prepare(
                output.new_token_ids, output.finish_reason == FinishReason.STOP
            )

    pending = []
    seen = set()
    for output in outputs:
        state = processor.request_states.get(output.request_id)
        if state is None or state.streaming_input or output.pooling_output is not None:
            continue
        detokenizer = state.detokenizer
        if (
            isinstance(detokenizer, AsyncFastIncrementalDetokenizer)
            and detokenizer.needs_async_update()
            and output.new_token_ids
        ):
            # EngineCore emits at most one output per request per batch.
            # Refuse malformed batches rather than mutating one stream twice.
            if output.request_id in seen:
                raise RuntimeError("Duplicate request in detokenizer output batch")
            seen.add(output.request_id)
            pending.append((detokenizer, output))
    if pending:
        await asyncio.gather(*(prepare(detok, out) for detok, out in pending))
