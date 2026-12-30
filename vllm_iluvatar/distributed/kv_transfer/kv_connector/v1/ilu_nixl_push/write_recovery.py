# SPDX-License-Identifier: Apache-2.0
"""Bounded pre-output NIXL WRITE recovery shared contract (NIXL side).

The switch is explicit and defaults off. Recovery only runs for the reliable
``epoch``/``reg_seq`` registration protocol when the peer advertised
``supports_write_recovery``. The Router owns the single shared extra-attempt
budget; NIXL only asks on failure paths and reports a typed failure signal.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from vllm.logger import init_logger

logger = init_logger(__name__)

WRITE_RECOVERY_CONFIG_KEY = "enable_preoutput_recovery"
WRITE_RECOVERY_ACTION_ID = "nixl_write_retry"
RECOVERY_PROTOCOL = "pd-pre-output-recovery/v1"
RECOVERY_AUTHORIZE_PATH = "/internal/pd/recovery/authorize"
RECOVERY_FAILURE_PATH = "/internal/pd/recovery/failure"
RECOVERY_CREDENTIAL_HEADER = "x-pd-recovery-credential"
RECOVERY_ROUTER_URL_KEY = "recovery_router_url"
RECOVERY_ROUTER_URL_ENV = "VLLM_ILU_RECOVERY_ROUTER_URL"

# Compatible, colon-free result status carrying an authorized retry drain.
WRITE_RETRY_STATUS = "RETRY"
WRITE_RETRY_REASON = "write_retry"


class WriteFailureReason(str, Enum):
    WRITE_FAILED = "write_failed"
    SOURCE_KV_UNAVAILABLE = "source_kv_unavailable"
    DRAIN_UNPROVEN = "drain_unproven"
    TARGET_NOT_ISOLATED = "target_not_isolated"
    RELIABLE_UNSUPPORTED = "reliable_unsupported"
    BUDGET_DENIED = "budget_denied"
    RETRY_EXHAUSTED = "retry_exhausted"


class PermitDecision(str, Enum):
    GRANT_RETRY = "grant_retry"
    RERUN_PREFILL = "rerun_prefill"
    DENY = "deny"


class RecoveryLeg(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"


class RecoveryLegState(str, Enum):
    TERMINATED = "terminated"
    ISOLATED = "isolated"
    UNPROVEN = "unproven"
    HTTP_DISCONNECT = "http_disconnect"
    ABORT_SUBMITTED = "abort_submitted"

    def is_safe_proof(self) -> bool:
        return self in (RecoveryLegState.TERMINATED, RecoveryLegState.ISOLATED)


def _is_token(value: Any, max_len: int) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= max_len
        and all(c.isascii() and (c.isalnum() or c in "_-.:") for c in value)
    )


def _valid_router_base_url(url: Any) -> bool:
    if not isinstance(url, str) or not url:
        return False
    try:
        parts = urllib.parse.urlsplit(url)
        hostname = parts.hostname
        _ = parts.port
    except ValueError:
        return False
    return (
        parts.scheme in ("http", "https")
        and bool(hostname)
        and parts.username is None
        and parts.password is None
        and not parts.query
        and not parts.fragment
    )


def redact_router_url(url: Any) -> str:
    """Return scheme://host[:port] only; never include userinfo or a path."""
    if not isinstance(url, str) or not url:
        return ""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return ""
    if not parts.scheme or not host:
        return ""
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        return f"{parts.scheme}://{netloc}:{port}"
    return f"{parts.scheme}://{netloc}"


def _sanitize_log_text(value: Any, secret: str = "", limit: int = 256) -> str:
    text = "" if value is None else str(value)
    if secret:
        text = text.replace(secret, "***")
    text = " ".join(text.split())
    return text[:limit]


def _http_error_code_detail(error: urllib.error.HTTPError) -> tuple[str, str]:
    """Read a bounded JSON body; never inspect headers or credentials."""
    try:
        raw = error.read(2048)
    except Exception:
        raw = b""
    finally:
        with contextlib.suppress(Exception):
            error.close()
    if not raw:
        return "", ""
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        payload = None
    if isinstance(payload, dict):
        return (
            _sanitize_log_text(payload.get("code"), limit=128),
            _sanitize_log_text(
                payload.get("detail") or payload.get("error"), limit=256
            ),
        )
    return "", _sanitize_log_text(raw[:256].decode("utf-8", "replace"), limit=256)


@dataclass(frozen=True)
class RecoveryScope:
    """Router-issued recovery identity, carried in internal P/D request params.

    Never accept these fields from a client API body. ``credential`` is the
    per-logical-request server credential and is excluded from repr.
    """

    logical_request_id: str
    route_attempt_id: str
    action_id: str = WRITE_RECOVERY_ACTION_ID
    authorizer_url: str = ""
    credential: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        if not _is_token(self.logical_request_id, 256):
            raise ValueError("invalid write recovery scope logical_request_id")
        if not _is_token(self.route_attempt_id, 512):
            raise ValueError("invalid write recovery scope route_attempt_id")
        if self.action_id != WRITE_RECOVERY_ACTION_ID:
            raise ValueError("invalid write recovery scope action_id")
        if self.authorizer_url and not _valid_router_base_url(self.authorizer_url):
            raise ValueError("invalid write recovery scope authorizer_url")

    def to_wire(self) -> dict[str, Any]:
        out = {
            "recovery_protocol": RECOVERY_PROTOCOL,
            "logical_request_id": self.logical_request_id,
            "route_attempt_id": self.route_attempt_id,
            "action_id": self.action_id,
        }
        if self.credential:
            out["recovery_credential"] = self.credential
        return out


@dataclass(frozen=True)
class WriteFailure:
    reason: WriteFailureReason
    request_id: str
    epoch: str
    rank: int = -1
    detail: str = ""

    def to_wire(self) -> dict[str, Any]:
        return {
            "reason": self.reason.value,
            "request_id": self.request_id,
            "epoch": self.epoch,
            "rank": self.rank,
            "detail": self.detail[:512],
        }


@dataclass(frozen=True)
class FailureLegEvidence:
    """Typed per-leg termination/isolation evidence for Router ``/failure``.

    A failure reason or connector return never implies ``terminated``. Only a
    caller that truly aggregated complete rank proof passes a safe state with
    ``ranks_total`` and every confirmed rank; otherwise ``unproven`` is sent.
    """

    state: RecoveryLegState = RecoveryLegState.UNPROVEN
    ranks_total: int = 0
    ranks_confirmed: tuple[str, ...] = ()
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.state, RecoveryLegState):
            try:
                state = RecoveryLegState(str(self.state))
            except ValueError:
                raise ValueError("invalid recovery leg evidence state") from None
            object.__setattr__(self, "state", state)
        if isinstance(self.ranks_total, bool) or not isinstance(self.ranks_total, int):
            raise ValueError("invalid recovery leg ranks_total")
        if not 0 <= self.ranks_total <= 1024:
            raise ValueError("invalid recovery leg ranks_total")
        if isinstance(self.ranks_confirmed, str) or not isinstance(
            self.ranks_confirmed, (tuple, list)
        ):
            raise ValueError("invalid recovery leg ranks_confirmed")
        ranks = tuple(self.ranks_confirmed)
        if len(ranks) > 1024 or any(not _is_token(rank, 64) for rank in ranks):
            raise ValueError("invalid recovery leg ranks_confirmed")
        if len(set(ranks)) != len(ranks) or len(ranks) > self.ranks_total:
            raise ValueError("invalid recovery leg ranks_confirmed")
        object.__setattr__(self, "ranks_confirmed", ranks)
        if self.state.is_safe_proof() and (
            self.ranks_total < 1 or len(ranks) != self.ranks_total
        ):
            raise ValueError("safe recovery leg evidence must confirm all ranks")
        if not isinstance(self.detail, str):
            raise ValueError("invalid recovery leg evidence detail")

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "state": self.state.value,
            "ranks_total": self.ranks_total,
            "ranks_confirmed": list(self.ranks_confirmed),
        }
        if self.detail:
            out["detail"] = self.detail[:512]
        return out


@dataclass(frozen=True)
class FailureReportRequest:
    """Typed Router ``/internal/pd/recovery/failure`` request body."""

    logical_request_id: str
    route_attempt_id: str
    action_id: str
    failure_kind: str
    epoch: str
    legs: dict[str, FailureLegEvidence]

    def __post_init__(self) -> None:
        if not _is_token(self.logical_request_id, 256):
            raise ValueError("invalid failure report logical_request_id")
        if not _is_token(self.route_attempt_id, 512):
            raise ValueError("invalid failure report route_attempt_id")
        if self.action_id != WRITE_RECOVERY_ACTION_ID:
            raise ValueError("invalid failure report action_id")
        if not _is_token(self.failure_kind, 64):
            raise ValueError("invalid failure report failure_kind")
        if self.epoch != self.route_attempt_id:
            raise ValueError("failure report epoch must match route attempt")
        if not isinstance(self.legs, dict) or len(self.legs) != 1:
            raise ValueError("failure report must cover exactly one leg")
        for leg, evidence in self.legs.items():
            if leg not in (RecoveryLeg.PREFILL.value, RecoveryLeg.DECODE.value):
                raise ValueError("invalid failure report leg")
            if not isinstance(evidence, FailureLegEvidence):
                raise ValueError("invalid failure report leg evidence")

    def to_wire(self) -> dict[str, Any]:
        return {
            "logical_request_id": self.logical_request_id,
            "route_attempt_id": self.route_attempt_id,
            "action_id": self.action_id,
            "failure_kind": self.failure_kind,
            "epoch": self.epoch,
            "legs": {leg: ev.to_wire() for leg, ev in self.legs.items()},
        }


def _failure_kind(failure: WriteFailure) -> str:
    reason = failure.reason
    if isinstance(reason, WriteFailureReason):
        return reason.value
    try:
        return WriteFailureReason(str(reason)).value
    except ValueError:
        raise ValueError("invalid write failure reason") from None


def _failure_detail(failure: WriteFailure, extra: str = "") -> str:
    parts = [
        f"write_epoch={failure.epoch}",
        f"reason={_failure_kind(failure)}",
        f"request_id={failure.request_id}",
        f"rank={failure.rank}",
    ]
    if failure.detail:
        parts.append(f"failure_detail={failure.detail}")
    if extra:
        parts.append(f"evidence_detail={extra}")
    return "; ".join(parts)[:512]


def build_failure_report(
    scope: RecoveryScope,
    failure: WriteFailure,
    *,
    leg: RecoveryLeg | str = RecoveryLeg.PREFILL,
    evidence: FailureLegEvidence | None = None,
) -> FailureReportRequest:
    if isinstance(leg, RecoveryLeg):
        resolved = leg
    else:
        try:
            resolved = RecoveryLeg(str(leg))
        except ValueError:
            raise ValueError("invalid failure report leg") from None
    if evidence is None:
        evidence = FailureLegEvidence()
    elif not isinstance(evidence, FailureLegEvidence):
        raise ValueError("invalid failure report leg evidence")
    merged = FailureLegEvidence(
        state=evidence.state,
        ranks_total=evidence.ranks_total,
        ranks_confirmed=evidence.ranks_confirmed,
        detail=_failure_detail(failure, evidence.detail),
    )
    return FailureReportRequest(
        logical_request_id=scope.logical_request_id,
        route_attempt_id=scope.route_attempt_id,
        action_id=scope.action_id,
        failure_kind=_failure_kind(failure),
        epoch=scope.route_attempt_id,
        legs={resolved.value: merged},
    )


class RecoveryAuthorizer(Protocol):
    def authorize(
        self, scope: RecoveryScope, failure: WriteFailure
    ) -> PermitDecision: ...

    def report_failure(
        self,
        scope: RecoveryScope,
        failure: WriteFailure,
        *,
        leg: RecoveryLeg | str = RecoveryLeg.PREFILL,
        evidence: FailureLegEvidence | None = None,
    ) -> None: ...


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return False


def write_recovery_enabled(config: Any) -> bool:
    if config is None:
        return False
    get = getattr(config, "get_from_extra_config", None)
    if callable(get):
        raw = get(WRITE_RECOVERY_CONFIG_KEY, False)
    else:
        extra = getattr(config, "kv_connector_extra_config", None)
        raw = (
            extra.get(WRITE_RECOVERY_CONFIG_KEY, False)
            if isinstance(extra, dict)
            else False
        )
    return _as_bool(raw)


def write_recovery_topology_supported(config: Any) -> bool:
    """Only topologies with an unambiguous P/D rank set support write retry."""
    parallel = getattr(config, "parallel_config", None)
    if parallel is None:
        return True
    try:
        pcp = int(getattr(parallel, "prefill_context_parallel_size", 1) or 1)
        dcp = int(getattr(parallel, "decode_context_parallel_size", 1) or 1)
    except (TypeError, ValueError):
        return False
    return pcp == 1 and dcp == 1


def recovery_router_url(config: Any) -> str:
    """Resolve the fixed internal Router address from deployment config only."""
    get = getattr(config, "get_from_extra_config", None)
    raw = None
    if callable(get):
        raw = get(RECOVERY_ROUTER_URL_KEY, None)
    else:
        extra = getattr(config, "kv_connector_extra_config", None)
        if isinstance(extra, dict):
            raw = extra.get(RECOVERY_ROUTER_URL_KEY)
    if raw:
        return str(raw)
    return os.environ.get(RECOVERY_ROUTER_URL_ENV, "")


def parse_recovery_scope(params: Any, *, router_url: str = "") -> RecoveryScope | None:
    if not isinstance(params, dict):
        return None
    if params.get("recovery_protocol") != RECOVERY_PROTOCOL:
        return None
    try:
        return RecoveryScope(
            logical_request_id=str(params.get("logical_request_id") or ""),
            route_attempt_id=str(params.get("route_attempt_id") or ""),
            action_id=WRITE_RECOVERY_ACTION_ID,
            authorizer_url=str(router_url or ""),
            credential=str(params.get("recovery_credential") or ""),
        )
    except ValueError:
        return None


class CallbackAuthorizer:
    """Injectable authorizer for CPU tests and local integration."""

    def __init__(self, callback, report=None) -> None:
        self.callback = callback
        self.report = report
        self.calls: list[tuple[RecoveryScope, WriteFailure]] = []
        self.failures: list[tuple[RecoveryScope, WriteFailure]] = []

    def authorize(self, scope: RecoveryScope, failure: WriteFailure) -> PermitDecision:
        self.calls.append((scope, failure))
        decision = self.callback(scope, failure)
        if isinstance(decision, PermitDecision):
            return decision
        if isinstance(decision, bool):
            return PermitDecision.GRANT_RETRY if decision else PermitDecision.DENY
        try:
            return PermitDecision(str(decision))
        except ValueError:
            return PermitDecision.DENY

    def report_failure(
        self,
        scope: RecoveryScope,
        failure: WriteFailure,
        *,
        leg: RecoveryLeg | str = RecoveryLeg.PREFILL,
        evidence: FailureLegEvidence | None = None,
    ) -> None:
        self.failures.append((scope, failure))
        if self.report is not None:
            if evidence is None and leg == RecoveryLeg.PREFILL:
                self.report(scope, failure)
            else:
                self.report(scope, failure, leg=leg, evidence=evidence)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class RouterRecoveryAuthorizer:
    """Internal Router recovery endpoint client (failure path only)."""

    def __init__(self, *, timeout_s: float = 2.0) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("invalid write recovery authorizer timeout")
        self.timeout_s = float(timeout_s)
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler,
        )

    def _endpoint_url(self, scope: RecoveryScope, path: str) -> str | None:
        if path not in (RECOVERY_AUTHORIZE_PATH, RECOVERY_FAILURE_PATH):
            raise ValueError("invalid recovery endpoint path")
        if not _valid_router_base_url(scope.authorizer_url):
            return None
        return scope.authorizer_url.rstrip("/") + path

    def _post(
        self,
        scope: RecoveryScope,
        failure: WriteFailure,
        path: str,
        *,
        leg: RecoveryLeg | str = RecoveryLeg.PREFILL,
        evidence: FailureLegEvidence | None = None,
    ) -> Any:
        url = self._endpoint_url(scope, path)
        if url is None:
            return None
        if path == RECOVERY_FAILURE_PATH:
            body_obj = build_failure_report(
                scope, failure, leg=leg, evidence=evidence
            ).to_wire()
        else:
            body_obj = {
                "logical_request_id": scope.logical_request_id,
                "route_attempt_id": scope.route_attempt_id,
                "action_id": scope.action_id,
                "failure": failure.to_wire(),
            }
        body = json.dumps(body_obj).encode()
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                RECOVERY_CREDENTIAL_HEADER: scope.credential,
            },
            method="POST",
        )
        with self._opener.open(req, timeout=self.timeout_s) as resp:
            raw = resp.read(65537)
        if not raw:
            return None
        if len(raw) > 65536:
            raise ValueError("recovery response body exceeded 64 KiB limit")
        return json.loads(raw)

    def _log_result(
        self,
        *,
        ok: bool,
        operation: str,
        endpoint: str | None,
        scope: RecoveryScope,
        http_status: int,
        code: str,
        detail: str,
        error: str,
    ) -> None:
        secret = scope.credential
        message = (
            "PUSH_REG recovery %s endpoint=%s logical_request_id=%s "
            "route_attempt_id=%s http_status=%s code=%s detail=%s error=%s"
        )
        args = (
            operation,
            _sanitize_log_text(endpoint, secret),
            scope.logical_request_id,
            scope.route_attempt_id,
            http_status,
            _sanitize_log_text(code, secret, 128),
            _sanitize_log_text(detail, secret, 256),
            _sanitize_log_text(error, secret, 256),
        )
        if ok:
            logger.info(message, *args)
        else:
            logger.warning(message, *args)

    def authorize(self, scope: RecoveryScope, failure: WriteFailure) -> PermitDecision:
        endpoint = self._endpoint_url(scope, RECOVERY_AUTHORIZE_PATH)
        if endpoint is None:
            self._log_result(
                ok=False,
                operation="authorize",
                endpoint=None,
                scope=scope,
                http_status=0,
                code="",
                detail="",
                error="invalid_router_url",
            )
            return PermitDecision.DENY
        try:
            payload = self._post(scope, failure, RECOVERY_AUTHORIZE_PATH)
        except urllib.error.HTTPError as exc:
            http_status = int(getattr(exc, "code", 0) or 0)
            code, detail = _http_error_code_detail(exc)
            self._log_result(
                ok=False,
                operation="authorize",
                endpoint=endpoint,
                scope=scope,
                http_status=http_status,
                code=code,
                detail=detail,
                error="",
            )
            return PermitDecision.DENY
        except Exception as exc:
            self._log_result(
                ok=False,
                operation="authorize",
                endpoint=endpoint,
                scope=scope,
                http_status=0,
                code="",
                detail="",
                error=f"{type(exc).__name__}: {exc}",
            )
            return PermitDecision.DENY
        if not isinstance(payload, dict):
            self._log_result(
                ok=False,
                operation="authorize",
                endpoint=endpoint,
                scope=scope,
                http_status=200,
                code="",
                detail="",
                error="empty_response" if payload is None else "invalid_response",
            )
            return PermitDecision.DENY
        code = str(payload.get("code") or "")
        detail = str(payload.get("detail") or payload.get("error") or "")
        decision = PermitDecision.DENY
        decision_error = ""
        if payload.get("decision") is not None:
            try:
                decision = PermitDecision(str(payload.get("decision")))
            except ValueError:
                decision_error = "invalid_decision"
        elif payload.get("granted") is True or code in ("granted", "already_granted"):
            decision = PermitDecision.GRANT_RETRY
        granted = decision is PermitDecision.GRANT_RETRY
        self._log_result(
            ok=granted,
            operation="authorize",
            endpoint=endpoint,
            scope=scope,
            http_status=200,
            code=code,
            detail=detail,
            error="" if granted else (decision_error or "denied"),
        )
        return decision

    def report_failure(
        self,
        scope: RecoveryScope,
        failure: WriteFailure,
        *,
        leg: RecoveryLeg | str = RecoveryLeg.PREFILL,
        evidence: FailureLegEvidence | None = None,
    ) -> str:
        endpoint = self._endpoint_url(scope, RECOVERY_FAILURE_PATH)
        if endpoint is None:
            self._log_result(
                ok=False,
                operation="failure",
                endpoint=None,
                scope=scope,
                http_status=0,
                code="",
                detail="",
                error="invalid_router_url",
            )
            return "permanent"
        try:
            if evidence is None and leg == RecoveryLeg.PREFILL:
                payload = self._post(scope, failure, RECOVERY_FAILURE_PATH)
            else:
                payload = self._post(
                    scope,
                    failure,
                    RECOVERY_FAILURE_PATH,
                    leg=leg,
                    evidence=evidence,
                )
        except urllib.error.HTTPError as exc:
            http_status = int(getattr(exc, "code", 0) or 0)
            code, detail = _http_error_code_detail(exc)
            self._log_result(
                ok=False,
                operation="failure",
                endpoint=endpoint,
                scope=scope,
                http_status=http_status,
                code=code,
                detail=detail,
                error="",
            )
            if http_status in (408, 429) or http_status >= 500:
                return "retryable"
            return "permanent"
        except Exception as exc:
            self._log_result(
                ok=False,
                operation="failure",
                endpoint=endpoint,
                scope=scope,
                http_status=0,
                code="",
                detail="",
                error=f"{type(exc).__name__}: {exc}",
            )
            return "retryable"
        if payload is not None and not isinstance(payload, dict):
            self._log_result(
                ok=False,
                operation="failure",
                endpoint=endpoint,
                scope=scope,
                http_status=200,
                code="",
                detail="",
                error="invalid_response",
            )
            return "retryable"
        code = str((payload or {}).get("code") or "")
        detail = str(
            (payload or {}).get("detail") or (payload or {}).get("error") or ""
        )
        self._log_result(
            ok=True,
            operation="failure",
            endpoint=endpoint,
            scope=scope,
            http_status=200,
            code=code,
            detail=detail,
            error="",
        )
        return "delivered"


_STATUS_BY_REASON = {
    WriteFailureReason.WRITE_FAILED: "ERR_WRITE_FAILED",
    WriteFailureReason.SOURCE_KV_UNAVAILABLE: "ERR_SOURCE_UNAVAILABLE",
    WriteFailureReason.DRAIN_UNPROVEN: "ERR_DRAIN_UNPROVEN",
    WriteFailureReason.TARGET_NOT_ISOLATED: "ERR_TARGET_NOT_ISOLATED",
    WriteFailureReason.RELIABLE_UNSUPPORTED: "ERR_RELIABLE_UNSUPPORTED",
    WriteFailureReason.BUDGET_DENIED: "ERR_BUDGET_DENIED",
    WriteFailureReason.RETRY_EXHAUSTED: "ERR_RETRY_EXHAUSTED",
}
_REASON_BY_STATUS = {
    status: reason.value for reason, status in _STATUS_BY_REASON.items()
}


def split_typed_status(status: str) -> tuple[str, str]:
    if status == WRITE_RETRY_STATUS:
        return "ERR", WRITE_RETRY_REASON
    if status in _REASON_BY_STATUS:
        return "ERR", _REASON_BY_STATUS[status]
    if status.startswith("ERR:"):
        return "ERR", status[4:]
    return status, ""


def typed_error_status(reason: WriteFailureReason | str | None) -> str:
    if reason is None:
        return "ERR"
    if isinstance(reason, WriteFailureReason):
        return _STATUS_BY_REASON[reason]
    value = str(reason)
    if value in (WRITE_RETRY_STATUS, WRITE_RETRY_REASON):
        return WRITE_RETRY_STATUS
    try:
        return _STATUS_BY_REASON[WriteFailureReason(value)]
    except ValueError:
        return "ERR"


def normalize_authorizer(authorizer: Any) -> RecoveryAuthorizer | None:
    if authorizer is None:
        return None
    if hasattr(authorizer, "authorize") and hasattr(authorizer, "report_failure"):
        return authorizer
    if callable(authorizer):
        return CallbackAuthorizer(authorizer)
    return None
