# Push KV receive deadlines

`IluNixlPushConnector` treats an expired `push_registration_timeout` as a
request failure. Previously the upstream watchdog removed its registration
and logged a warning while the request remained in `WAITING_FOR_REMOTE_KVS`.
The client could wait until the Router's much longer HTTP deadline.

The plugin records registrations removed by that watchdog. During the next
`Scheduler.update_from_output`, a scoped plugin patch merges their IDs into
the existing request-error path. It uses `FINISHED_ERROR` and the ordinary
`EngineCoreOutput` error delivery. It does not enable local recomputation,
change another connector's failure policy, or fail a receive whose real
completion was returned in the same worker output. Nested MultiConnector
children are discovered through their public `sub_connectors` property.

JSON requests receive the existing OpenAI internal-error response (HTTP 500).
Chat SSE also checks terminal errors before its empty-prefill-chunk skip;
therefore a failure before token zero emits one existing OpenAI error frame
followed by `[DONE]`. Completion SSE already has that error check.

A timer is not evidence that remote RMA has stopped. The error uses the
scheduler's existing async-write fence: destination blocks remain owned by
the finished request until real receive completion or worker teardown. A
late completion releases those blocks through the existing path. This change
does not synthesize `finished_recving`, cancel remote WRITEs, or introduce a
new endpoint-teardown protocol. Permanently missing completions still need
transport/service recovery to reclaim the quarantined capacity safely.

CPU regressions use the installed Scheduler and BlockPool, and the real Chat
SSE generator. They cover failure with recomputation otherwise enabled,
block retention and late release, a same-step successful completion, normal
waiting, stale deadlines, MultiConnector traversal, zero-token errors,
normal tool calls, and cancellation propagation. A failed receive returned in
the same step cannot mask the deadline and trigger local recomputation.

For a wire-level integration check, run the following with the matching vLLM
and plugin packages on `PYTHONPATH`:

```sh
CUDA_VISIBLE_DEVICES='' python tests/entrypoints/openai/manual/push_recv_timeout_service.py
KV_TIMEOUT_PROBE_URL=http://SERVER:16645 python tests/entrypoints/openai/manual/push_recv_timeout_client.py
```

The service uses the real Push connector scheduler, Scheduler, BlockPool and
OpenAI response generators. It allocates a small synthetic KV budget and
supplies synthetic runner output; it loads no model weights and performs no
native GPU/RDMA transfers. Its negative control compiles the unmodified
installed `Scheduler.update_from_output` for a separate scheduler instance.
The seven checks cover the old waiting state, JSON and SSE timeout failures,
successful completion racing with a deadline, and subsequent healthy calls.
The receive deadline is two seconds. The temporary directory and listening
port can be set with `KV_TIMEOUT_PROBE_DIR` and `KV_TIMEOUT_PROBE_PORT`.
