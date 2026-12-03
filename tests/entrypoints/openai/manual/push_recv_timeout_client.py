# SPDX-License-Identifier: Apache-2.0
"""Check receive deadlines through real HTTP JSON and SSE responses."""

import json
import os
import time
import urllib.error
import urllib.request

BASE = os.environ.get("KV_TIMEOUT_PROBE_URL", "http://127.0.0.1:16645")
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

for attempt in range(60):
    try:
        with http.open(BASE + "/health", timeout=2) as response:
            health = json.load(response)
        if health["patched"]:
            print(json.dumps(dict(health=health)), flush=True)
            break
    except (OSError, ValueError):
        pass
    time.sleep(1)
else:
    raise SystemExit("Patched service did not become ready")


def call(path, data):
    request = urllib.request.Request(
        BASE + path,
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    try:
        response = http.open(request, timeout=60)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        status, raw = response.status, response.read()
    return status, raw, time.monotonic() - started


status, raw, elapsed = call("/reproduce-baseline", {})
baseline = json.loads(raw)
assert status == 200 and baseline["baseline_still_waiting"]
assert baseline["status"] == "WAITING_FOR_REMOTE_KVS"
print(json.dumps(dict(test="baseline", seconds=elapsed, result=baseline)), flush=True)
for case in ["timeout", "race", "healthy"]:
    for stream in [False, True]:
        body = dict(
            model="synthetic",
            messages=[dict(role="user", content="synthetic KV request")],
            max_tokens=1,
            stream=stream,
        )
        status, raw, elapsed = call("/v1/chat/completions?case=" + case, body)
        if stream:
            assert status == 200
            assert raw.count(b"data: [DONE]") == 1
            events = [
                json.loads(line[6:])
                for line in raw.decode().splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
        else:
            events = [json.loads(raw)]
        errors = [event["error"] for event in events if "error" in event]
        if case == "timeout":
            assert len(errors) == 1 and errors[0]["code"] == 500, (status, raw)
            assert status == (200 if stream else 500)
            assert 1.8 <= elapsed < 10, elapsed
        else:
            assert status == 200 and not errors, (status, raw)
            assert any(
                choice.get("finish_reason") in ("length", "stop")
                for event in events
                for choice in event.get("choices", [])
            ), raw
        print(
            json.dumps(
                dict(
                    case=case,
                    stream=stream,
                    status=status,
                    seconds=elapsed,
                    events=events,
                    done_count=raw.count(b"data: [DONE]"),
                )
            ),
            flush=True,
        )
print(json.dumps(dict(passed=True, count=7)), flush=True)
