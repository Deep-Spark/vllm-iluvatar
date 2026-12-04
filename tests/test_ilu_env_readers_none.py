# SPDX-License-Identifier: Apache-2.0
"""Opt-in ``default=None`` semantics for typed Iluvatar env readers."""

from __future__ import annotations

import pytest

from vllm_iluvatar.envs import (
    _bool_reader,
    _bool_reader_names,
    _float_reader,
    _int_reader,
    _str_reader,
)


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (_bool_reader, {}),
        (_int_reader, {}),
        (_float_reader, {}),
        (_str_reader, {}),
    ],
)
def test_default_none_unset_and_blank(monkeypatch, factory, kwargs):
    name = "VLLM_ILU_TEST_OPTIONAL_NONE"
    monkeypatch.delenv(name, raising=False)
    read = factory(name, None, **kwargs)
    assert read() is None

    monkeypatch.setenv(name, "  ")
    assert read() is None


def test_bool_default_none_parses_tokens(monkeypatch):
    name = "VLLM_ILU_TEST_BOOL_NONE"
    read = _bool_reader(name, None)
    monkeypatch.setenv(name, "1")
    assert read() is True
    monkeypatch.setenv(name, "0")
    assert read() is False


def test_bool_reader_names_default_none(monkeypatch):
    a, b = "VLLM_ILU_TEST_BOOL_A", "VLLM_ILU_TEST_BOOL_B"
    monkeypatch.delenv(a, raising=False)
    monkeypatch.delenv(b, raising=False)
    read = _bool_reader_names(a, b, default=None)
    assert read() is None
    monkeypatch.setenv(b, "yes")
    assert read() is True


def test_int_float_str_default_none_parses(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_TEST_INT_NONE", "7")
    assert _int_reader("VLLM_ILU_TEST_INT_NONE", None)() == 7

    monkeypatch.setenv("VLLM_ILU_TEST_FLOAT_NONE", "1.5")
    assert _float_reader("VLLM_ILU_TEST_FLOAT_NONE", None)() == 1.5

    monkeypatch.setenv("VLLM_ILU_TEST_STR_NONE", " Abc ")
    assert _str_reader("VLLM_ILU_TEST_STR_NONE", None)() == "Abc"


def test_existing_string_default_unchanged(monkeypatch):
    name = "VLLM_ILU_TEST_STR_EMPTY_DEFAULT"
    monkeypatch.delenv(name, raising=False)
    assert _str_reader(name, "")() == ""
    assert _bool_reader(name, "0")() is False


def test_str_default_none_skips_valid_when_unset(monkeypatch):
    name = "VLLM_ILU_TEST_STR_VALID_NONE"
    monkeypatch.delenv(name, raising=False)
    read = _str_reader(name, None, valid=("A", "B"))
    assert read() is None
    monkeypatch.setenv(name, "A")
    assert read() == "A"
    monkeypatch.setenv(name, "Z")
    with pytest.raises(ValueError, match=name):
        read()


def test_bool_default_none_illegal_token_warns_false(monkeypatch, caplog):
    name = "VLLM_ILU_TEST_BOOL_ILLEGAL_NONE"
    read = _bool_reader(name, None, raise_error=False)
    monkeypatch.setenv(name, "abc")
    with caplog.at_level("WARNING"):
        assert read() is False
    assert any(name in r.message for r in caplog.records)
