# SPDX-License-Identifier: Apache-2.0
"""CPU wire regression for Python Router recovery callback encoding."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


def _load_write_recovery():
    source = (
        Path(__file__).resolve().parents[5]
        / "vllm_iluvatar"
        / "distributed"
        / "kv_transfer"
        / "kv_connector"
        / "v1"
        / "ilu_nixl_push"
        / "write_recovery.py"
    )
    spec = importlib.util.spec_from_file_location("pd096_wire_write_recovery", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


wr = _load_write_recovery()


class _Recorder:
    def __init__(self, responder):
        self.responder = responder
        self.requests = []
        self.lock = threading.Lock()


class _Handler(BaseHTTPRequestHandler):
    recorder: _Recorder

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        record = {
            "method": "POST",
            "path": self.path,
            "headers": {key.lower(): value for key, value in self.headers.items()},
            "body": json.loads(raw.decode()) if raw else None,
        }
        with self.recorder.lock:
            self.recorder.requests.append(record)
        result = self.recorder.responder(record)
        status, payload = result[0], result[1]
        extra_headers = result[2] if len(result) > 2 else {}
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in extra_headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args):
        pass


@contextlib.contextmanager
def _mock_router(responder):
    recorder = _Recorder(responder)

    class Handler(_Handler):
        pass

    Handler.recorder = recorder
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        yield f"http://{host}:{port}", recorder
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


def _scope(url: str, **overrides):
    fields = {
        "logical_request_id": "lreq-1",
        "route_attempt_id": "att-1",
        "authorizer_url": url,
        "credential": "secret-cred",
    }
    fields.update(overrides)
    return wr.RecoveryScope(**fields)


def _failure(reason=None, epoch="write-epoch-7", rank=3, detail=""):
    return wr.WriteFailure(
        reason or wr.WriteFailureReason.WRITE_FAILED,
        "engine-request-1",
        epoch,
        rank,
        detail,
    )


def test_report_failure_default_sends_unproven_route_epoch_wire():
    with _mock_router(
        lambda _record: (
            200,
            {"accepted": True, "code": "recorded", "safe_to_reroute": False},
        )
    ) as (url, recorder):
        client = wr.RouterRecoveryAuthorizer(timeout_s=2)
        scope = _scope(url)
        failure = _failure(detail="native state unknown")
        assert client.report_failure(scope, failure) == "delivered"
        assert len(recorder.requests) == 1
        request = recorder.requests[0]
        assert request["method"] == "POST"
        assert request["path"] == wr.RECOVERY_FAILURE_PATH
        assert request["headers"]["content-type"] == "application/json"
        assert request["headers"][wr.RECOVERY_CREDENTIAL_HEADER] == "secret-cred"
        body = request["body"]
        assert set(body) == {
            "logical_request_id",
            "route_attempt_id",
            "action_id",
            "failure_kind",
            "epoch",
            "legs",
        }
        assert body["logical_request_id"] == "lreq-1"
        assert body["route_attempt_id"] == "att-1"
        assert body["action_id"] == "nixl_write_retry"
        assert body["failure_kind"] == "write_failed"
        assert body["epoch"] == "att-1"
        assert body["epoch"] != failure.epoch
        assert "secret-cred" not in json.dumps(body)
        assert set(body["legs"]) == {"prefill"}
        leg = body["legs"]["prefill"]
        assert leg["state"] == "unproven"
        assert leg["ranks_total"] == 0
        assert leg["ranks_confirmed"] == []
        assert "write_epoch=write-epoch-7" in leg["detail"]
        assert "reason=write_failed" in leg["detail"]
        assert "request_id=engine-request-1" in leg["detail"]
        assert "rank=3" in leg["detail"]
        assert "native state unknown" in leg["detail"]


def test_report_failure_explicit_proof_sends_only_evidenced_side():
    with _mock_router(
        lambda _record: (
            200,
            {"accepted": True, "code": "recorded", "safe_to_reroute": False},
        )
    ) as (url, recorder):
        client = wr.RouterRecoveryAuthorizer(timeout_s=2)
        scope = _scope(url)
        client.report_failure(
            scope,
            _failure(wr.WriteFailureReason.DRAIN_UNPROVEN),
            leg=wr.RecoveryLeg.PREFILL,
            evidence=wr.FailureLegEvidence(
                state=wr.RecoveryLegState.TERMINATED,
                ranks_total=2,
                ranks_confirmed=("0", "1"),
                detail="all writer ranks native drained",
            ),
        )
        client.report_failure(
            scope,
            _failure(wr.WriteFailureReason.WRITE_FAILED, epoch="write-epoch-8"),
            leg="decode",
            evidence=wr.FailureLegEvidence(
                state=wr.RecoveryLegState.ISOLATED,
                ranks_total=1,
                ranks_confirmed=("0",),
            ),
        )
        assert len(recorder.requests) == 2
        first = recorder.requests[0]["body"]
        assert set(first["legs"]) == {"prefill"}
        prefill = first["legs"]["prefill"]
        assert prefill["state"] == "terminated"
        assert prefill["ranks_total"] == 2
        assert prefill["ranks_confirmed"] == ["0", "1"]
        assert first["failure_kind"] == "drain_unproven"
        assert "write_epoch=write-epoch-7" in prefill["detail"]
        assert "all writer ranks native drained" in prefill["detail"]
        second = recorder.requests[1]["body"]
        assert set(second["legs"]) == {"decode"}
        decode = second["legs"]["decode"]
        assert decode["state"] == "isolated"
        assert decode["ranks_total"] == 1
        assert decode["ranks_confirmed"] == ["0"]
        assert "write_epoch=write-epoch-8" in decode["detail"]


def test_authorize_same_action_is_idempotent_over_real_http():
    grants = []

    def responder(record):
        body = record["body"]
        key = (
            body["logical_request_id"],
            body["route_attempt_id"],
            body["action_id"],
        )
        if key in grants:
            return 200, {
                "granted": True,
                "code": "already_granted",
                "remaining_extra_attempts": 0,
            }
        if grants:
            return 409, {
                "granted": False,
                "code": "budget_exhausted",
                "remaining_extra_attempts": 0,
            }
        grants.append(key)
        return 200, {
            "granted": True,
            "code": "granted",
            "remaining_extra_attempts": 0,
        }

    with _mock_router(responder) as (url, recorder):
        client = wr.RouterRecoveryAuthorizer(timeout_s=2)
        scope = _scope(url)
        failure = _failure()
        assert client.authorize(scope, failure) is wr.PermitDecision.GRANT_RETRY
        assert client.authorize(scope, failure) is wr.PermitDecision.GRANT_RETRY
        assert client.authorize(scope, failure) is wr.PermitDecision.GRANT_RETRY
        other = _scope(url, route_attempt_id="att-2")
        assert client.authorize(other, failure) is wr.PermitDecision.DENY
        assert len(recorder.requests) == 4
        assert grants == [("lreq-1", "att-1", "nixl_write_retry")]
        for request in recorder.requests:
            assert request["path"] == wr.RECOVERY_AUTHORIZE_PATH
            assert request["headers"]["content-type"] == "application/json"
            assert request["headers"][wr.RECOVERY_CREDENTIAL_HEADER] == "secret-cred"
            body = request["body"]
            assert body["logical_request_id"] == "lreq-1"
            assert body["action_id"] == "nixl_write_retry"
            assert body["failure"]["reason"] == "write_failed"
            assert body["failure"]["epoch"] == "write-epoch-7"


def test_failure_evidence_validation_and_typed_wire():
    with pytest.raises(ValueError):
        wr.FailureLegEvidence(
            state=wr.RecoveryLegState.TERMINATED,
            ranks_total=2,
            ranks_confirmed=("0",),
        )
    with pytest.raises(ValueError):
        wr.FailureLegEvidence(
            state=wr.RecoveryLegState.TERMINATED,
            ranks_total=2,
            ranks_confirmed=("0", "0"),
        )
    with pytest.raises(ValueError):
        wr.FailureLegEvidence(
            state=wr.RecoveryLegState.ISOLATED,
            ranks_total=1,
            ranks_confirmed=("bad rank",),
        )
    with pytest.raises(ValueError):
        wr.FailureLegEvidence(ranks_total=-1)
    with pytest.raises(ValueError):
        wr.FailureLegEvidence(state="unknown")
    unproven = wr.FailureLegEvidence()
    assert unproven.state is wr.RecoveryLegState.UNPROVEN
    assert unproven.to_wire() == {
        "state": "unproven",
        "ranks_total": 0,
        "ranks_confirmed": [],
    }
    partial = wr.FailureLegEvidence(
        state=wr.RecoveryLegState.HTTP_DISCONNECT,
        ranks_total=2,
        ranks_confirmed=("0",),
    )
    assert partial.to_wire()["state"] == "http_disconnect"
    assert partial.to_wire()["ranks_confirmed"] == ["0"]


def test_failure_report_builder_rejects_arbitrary_action_url_and_leg():
    scope = wr.RecoveryScope(
        "lreq-1", "att-1", authorizer_url="http://127.0.0.1:9", credential="c"
    )
    report = wr.build_failure_report(scope, _failure())
    wire = report.to_wire()
    assert wire["epoch"] == "att-1"
    assert set(wire["legs"]) == {"prefill"}
    assert "write_epoch=write-epoch-7" in wire["legs"]["prefill"]["detail"]
    with pytest.raises(ValueError):
        wr.build_failure_report(scope, _failure(), leg="pair")
    with pytest.raises(ValueError):
        wr.build_failure_report(scope, _failure(), evidence={"state": "terminated"})
    with pytest.raises(ValueError):
        wr.build_failure_report(
            scope, wr.WriteFailure("unknown_reason", "req", "we", 0)
        )
    with pytest.raises(ValueError):
        wr.RecoveryScope("lreq-1", "att-1", action_id="arbitrary_action")
    with pytest.raises(ValueError):
        wr.RecoveryScope("lreq-1", "att-1", authorizer_url="file:///tmp/router")
    with pytest.raises(ValueError):
        wr.RecoveryScope(
            "lreq-1", "att-1", authorizer_url="http://user:pass@127.0.0.1:9"
        )
    with pytest.raises(ValueError):
        wr.RecoveryScope("lreq-1", "att-1", authorizer_url="http://h:9?x=1")
    with pytest.raises(ValueError):
        wr.RecoveryScope("bad id", "att-1")


def test_report_failure_does_not_follow_redirects_or_send_invalid_url():
    with _mock_router(
        lambda _record: (302, {"code": "redirect"}, {"Location": "/redirected"})
    ) as (url, recorder):
        client = wr.RouterRecoveryAuthorizer(timeout_s=2)
        scope = _scope(url)
        assert client.report_failure(scope, _failure()) == "permanent"
        assert client.authorize(scope, _failure()) is wr.PermitDecision.DENY
        assert [r["path"] for r in recorder.requests] == [
            wr.RECOVERY_FAILURE_PATH,
            wr.RECOVERY_AUTHORIZE_PATH,
        ]
    invalid = wr.RecoveryScope("lreq-1", "att-1", authorizer_url="")
    client = wr.RouterRecoveryAuthorizer(timeout_s=1)
    assert client.report_failure(invalid, _failure()) == "permanent"
    assert client.authorize(invalid, _failure()) is wr.PermitDecision.DENY


def test_scope_parse_ignores_client_url_and_pins_action():
    parsed = wr.parse_recovery_scope(
        {
            "recovery_protocol": "pd-pre-output-recovery/v1",
            "logical_request_id": "logical-1",
            "route_attempt_id": "attempt-1",
            "recovery_credential": "secret",
            "authorizer_url": "http://client-supplied.invalid",
        },
        router_url="http://127.0.0.1:9000",
    )
    assert parsed is not None
    assert parsed.authorizer_url == "http://127.0.0.1:9000"
    assert parsed.action_id == wr.WRITE_RECOVERY_ACTION_ID
    assert parsed.to_wire()["recovery_credential"] == "secret"
    assert "authorizer_url" not in parsed.to_wire()
    assert "credential" not in repr(parsed)
    assert (
        wr.parse_recovery_scope(
            {
                "logical_request_id": "logical-1",
                "route_attempt_id": "attempt-1",
            }
        )
        is None
    )
    pinned = wr.parse_recovery_scope(
        {
            "recovery_protocol": "pd-pre-output-recovery/v1",
            "logical_request_id": "logical-1",
            "route_attempt_id": "attempt-1",
            "action_id": "other_action",
            "recovery_credential": "secret",
        },
        router_url="http://127.0.0.1:9000",
    )
    assert pinned is None or pinned.action_id == wr.WRITE_RECOVERY_ACTION_ID


def test_legacy_three_arg_post_override_still_receives_default_failure_body():
    with _mock_router(
        lambda _record: (
            200,
            {"accepted": True, "code": "recorded", "safe_to_reroute": False},
        )
    ) as (url, recorder):

        class CapturedAuthorizer(wr.RouterRecoveryAuthorizer):
            def _post(self, scope, failure, path):
                payload = super()._post(scope, failure, path)
                self.observation = payload
                return payload

        client = CapturedAuthorizer(timeout_s=2)
        client.report_failure(_scope(url), _failure())
        assert client.observation == {
            "accepted": True,
            "code": "recorded",
            "safe_to_reroute": False,
        }
        body = recorder.requests[0]["body"]
        assert body["epoch"] == "att-1"
        assert set(body["legs"]) == {"prefill"}
        assert body["legs"]["prefill"]["state"] == "unproven"


def test_authorize_http_errors_log_code_without_credential(
    caplog,
):
    def responder(record):
        if record["body"]["route_attempt_id"] == "att-409":
            return 409, {
                "granted": False,
                "code": "budget_exhausted",
                "detail": "shared retry budget is already consumed",
            }
        return 410, {
            "granted": False,
            "code": "stale_attempt",
            "detail": "route attempt is no longer current",
        }

    with _mock_router(responder) as (url, _recorder):
        client = wr.RouterRecoveryAuthorizer(timeout_s=2)
        with caplog.at_level("WARNING", logger=wr.logger.name):
            assert (
                client.authorize(_scope(url, route_attempt_id="att-409"), _failure())
                is wr.PermitDecision.DENY
            )
            assert (
                client.authorize(_scope(url, route_attempt_id="att-410"), _failure())
                is wr.PermitDecision.DENY
            )
    text = caplog.text
    assert "code=budget_exhausted" in text
    assert "code=stale_attempt" in text
    assert "http_status=409" in text
    assert "http_status=410" in text
    assert "endpoint=" in text and wr.RECOVERY_AUTHORIZE_PATH in text
    assert "logical_request_id=lreq-1" in text
    assert "route_attempt_id=att-409" in text
    assert "route_attempt_id=att-410" in text
    assert "secret-cred" not in text


def test_redact_router_url_drops_path_query_and_userinfo():
    assert (
        wr.redact_router_url("http://127.0.0.1:9000/internal/pd/recovery?x=1")
        == "http://127.0.0.1:9000"
    )
    assert (
        wr.redact_router_url("https://user:pass@router.internal:9443/path#frag")
        == "https://router.internal:9443"
    )
    assert wr.redact_router_url("not a url") == ""
    assert wr.redact_router_url(None) == ""


def test_callback_authorizer_keeps_two_arg_report_compat():
    calls = []

    def report(scope, failure, **kwargs):
        calls.append((scope, failure, kwargs))

    authorizer = wr.CallbackAuthorizer(
        lambda _scope, _failure: "grant_retry", report=report
    )
    scope = wr.RecoveryScope("lreq-1", "att-1")
    failure = _failure()
    assert authorizer.authorize(scope, failure) is wr.PermitDecision.GRANT_RETRY
    authorizer.report_failure(scope, failure)
    assert calls[0][2] == {}
    evidence = wr.FailureLegEvidence(
        state=wr.RecoveryLegState.ISOLATED,
        ranks_total=1,
        ranks_confirmed=("0",),
    )
    authorizer.report_failure(scope, failure, leg="decode", evidence=evidence)
    assert calls[1][2] == {"leg": "decode", "evidence": evidence}
