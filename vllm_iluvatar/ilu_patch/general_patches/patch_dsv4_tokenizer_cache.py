# SPDX-License-Identifier: Apache-2.0
"""Lossless special-token-chunk LRU cache for DeepSeek-V4 / V4.1 tokenizers.

DeepSeek-V4 / V4.1 use an empty normalizer and literal added turn delimiters
(BOS / EOS / User / Assistant with fullwidth bars U+FF5C and block U+2581)
with single_word=lstrip=rstrip=False. Splitting long multi-turn prompts on
these boundaries before invoking Rust BPE is bit-for-bit identical to encoding
the whole string while avoiding redundant re-tokenization of shared
conversation history across agentic turns.
"""

from __future__ import annotations

import functools
import importlib
import re
import threading
from collections import OrderedDict

from vllm.logger import init_logger

from vllm_iluvatar import envs as ilu_envs

logger = init_logger(__name__)

_BOS_TOK = "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
_EOS_TOK = "<\uff5cend\u2581of\u2581sentence\uff5c>"
_USER_TOK = "<\uff5cUser\uff5c>"
_ASST_TOK = "<\uff5cAssistant\uff5c>"

_TURN_SPLIT_RE = re.compile(
    "("
    + "|".join(re.escape(tok) for tok in (_BOS_TOK, _USER_TOK, _ASST_TOK, _EOS_TOK))
    + ")"
)
_MIN_CACHE_CHARS = 1024
_MAX_ENTRIES = 16384
_MAX_CACHED_TOKENS = 24_000_000
_INSTALLED = False


class _ChunkTokenCache:
    """Thread-safe bounded LRU cache mapping prompt segments to token tuples."""

    __slots__ = ("_lock", "_entries", "_total_tokens")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[int, ...]] = OrderedDict()
        self._total_tokens = 0

    def get(self, key: str) -> tuple[int, ...] | None:
        with self._lock:
            val = self._entries.get(key)
            if val is not None:
                self._entries.move_to_end(key)
            return val

    def put(self, key: str, val: tuple[int, ...]) -> None:
        n = len(val)
        if n > _MAX_CACHED_TOKENS // 4:
            return
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._total_tokens -= len(old)
            self._entries[key] = val
            self._total_tokens += n
            while (
                len(self._entries) > _MAX_ENTRIES
                or self._total_tokens > _MAX_CACHED_TOKENS
            ):
                _, evicted = self._entries.popitem(last=False)
                self._total_tokens -= len(evicted)


def _split_is_exact(orig_encode) -> bool:
    """Verify delimiter-split encoding matches full encoding on probe strings."""
    probes = (
        f"{_BOS_TOK}System{_USER_TOK}Hello world!{_ASST_TOK}Hi{_EOS_TOK}{_USER_TOK}abc",
        f"foo{_USER_TOK}bar{_ASST_TOK}baz{_EOS_TOK}123",
    )
    try:
        for probe in probes:
            full = orig_encode(probe, add_special_tokens=False)
            split_ids: list[int] = []
            for part in _TURN_SPLIT_RE.split(probe):
                if part:
                    split_ids.extend(orig_encode(part, add_special_tokens=False))
            if full != split_ids:
                return False
        return True
    except Exception:
        return False


def _rebuild_cached_tokenizer(mod_name: str, attr_name: str, tokenizer):
    """Top-level pickle reconstructor for chunk-cached DeepSeek tokenizers."""
    register()
    mod = importlib.import_module(mod_name)
    factory = getattr(mod, attr_name)
    return factory(tokenizer)


def _wrap_factory(mod, attr_name: str, label: str) -> None:
    orig_factory = getattr(mod, attr_name, None)
    if orig_factory is None or getattr(orig_factory, "_ilu_chunk_cache_wrapped", False):
        return
    mod_name = mod.__name__

    @functools.wraps(orig_factory)
    def _wrapped_factory(tokenizer):
        wrapped = orig_factory(tokenizer)
        base_cls = wrapped.__class__
        orig_encode = base_cls.encode
        if not _split_is_exact(lambda s, **kw: orig_encode(wrapped, s, **kw)):
            return wrapped

        cache = _ChunkTokenCache()

        class _CachedChunkDSTokenizer(base_cls):  # type: ignore[misc,valid-type]
            def encode(self, text, *args, **kwargs):
                if (
                    isinstance(text, str)
                    and len(text) >= _MIN_CACHE_CHARS
                    and not args
                    and kwargs.get("add_special_tokens") is False
                    and len(kwargs) == 1
                ):
                    parts = _TURN_SPLIT_RE.split(text)
                    if len(parts) > 1:
                        out: list[int] = []
                        for part in parts:
                            if not part:
                                continue
                            cached = cache.get(part)
                            if cached is None:
                                ids = orig_encode(self, part, add_special_tokens=False)
                                cached = tuple(ids)
                                cache.put(part, cached)
                            out.extend(cached)
                        return out
                return orig_encode(self, text, *args, **kwargs)

            def __reduce__(self):
                return _rebuild_cached_tokenizer, (mod_name, attr_name, tokenizer)

        _CachedChunkDSTokenizer.__name__ = base_cls.__name__
        wrapped.__class__ = _CachedChunkDSTokenizer
        logger.info_once(
            "Enabled lossless special-token-chunk LRU cache for %s tokenizer", label
        )
        return wrapped

    _wrapped_factory.__module__ = mod_name
    _wrapped_factory.__name__ = attr_name
    _wrapped_factory.__qualname__ = attr_name
    _wrapped_factory._ilu_chunk_cache_wrapped = True
    setattr(mod, attr_name, _wrapped_factory)


def register() -> None:
    global _INSTALLED
    if _INSTALLED or not ilu_envs.VLLM_ILU_V4_TOKENIZER_CACHE:
        return
    for mod_name, fn_name, label in (
        ("vllm.tokenizers.deepseek_v41", "get_deepseek_v41_tokenizer", "DeepSeek-V4.1"),
        ("vllm.tokenizers.deepseek_v4", "get_deepseek_v4_tokenizer", "DeepSeek-V4"),
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        _wrap_factory(mod, fn_name, label)
    _INSTALLED = True
