# SPDX-License-Identifier: Apache-2.0
import logging

import pytest

from vllm_iluvatar.ilu_logger import _keep_indexer_log, configure_ilu_logging

_LOGGER = "vllm.model_executor.layers.indexer_topk"
_MESSAGE = "Failed to import the DeepSelect extension (vllm._deepselect_C): %s"
_MISSING = ModuleNotFoundError(
    "No module named 'vllm._deepselect_C'", name="vllm._deepselect_C"
)


@pytest.mark.parametrize(
    ("changes", "visible"),
    [
        ({}, False),
        ({"name": "vllm.other"}, True),
        ({"name": _LOGGER + ".child"}, True),
        ({"level": logging.DEBUG}, True),
        ({"level": logging.INFO}, True),
        ({"level": logging.ERROR}, True),
        ({"level": logging.CRITICAL}, True),
        ({"msg": "Other warning: %s"}, True),
        ({"msg": _MESSAGE + " (additional diagnostics)"}, True),
        (
            {"args": (ModuleNotFoundError("missing dependency", name="dependency"),)},
            True,
        ),
        ({"args": (ImportError("undefined symbol"),)}, True),
        (
            {
                "args": (
                    ModuleNotFoundError("extra diagnostics", name="vllm._deepselect_C"),
                )
            },
            True,
        ),
        ({"args": (str(_MISSING),)}, True),
        ({"exc_info": (ModuleNotFoundError, _MISSING, None)}, True),
        ({"stack_info": "stack diagnostics"}, True),
    ],
)
def test_only_expected_deepselect_warning_is_filtered(
    monkeypatch, caplog, changes, visible
):
    fields = dict(
        name=_LOGGER,
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg=_MESSAGE,
        args=(_MISSING,),
        exc_info=None,
    )
    stack_info = changes.get("stack_info")
    fields.update({key: value for key, value in changes.items() if key != "stack_info"})
    record = logging.LogRecord(**fields, sinfo=stack_info)
    before = record.__dict__.copy()
    if record.name == _LOGGER:
        assert _keep_indexer_log(record) == visible
    assert record.__dict__ == before

    logger = logging.getLogger(record.name)
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "filters", [])
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(logger, "disabled", False)
    target = logging.getLogger(_LOGGER)
    if target is not logger:
        monkeypatch.setattr(target, "filters", [])
    configure_ilu_logging()
    configure_ilu_logging()
    assert target.filters.count(_keep_indexer_log) == 1
    logger.handle(record)
    assert caplog.records == ([record] if visible else [])
