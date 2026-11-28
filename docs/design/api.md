# API contract (v1)

JSON over HTTP. Every response carries `X-Request-ID`. Errors use one shape:

```json
{ "error": { "code": "overloaded", "message": "queue is full", "request_id": "..." } }
```

## Submit

`POST /v1/completions`

Headers: `Idempotency-Key` (optional, recommended), `Authorization` (optional hook).

```json
{
  "model": "sim-small",
  "prompt": "Explain backpressure.",
  "max_tokens": 128,
  "priority": "normal"
}
```

`202 Accepted`

```json
{ "id": "req_01J...", "state": "QUEUED", "attempt": 1, "created_at": "2026-11-27T10:00:00Z" }
```

| Status | Meaning |
|---|---|
| 202 | Admitted and durably queued. The request will not be silently dropped. |
| 200 | Repeat of an existing idempotency key and payload. Returns the original request. |
| 409 | Idempotency key reused with a different payload. |
| 422 | Validation failure (unknown model, `max_tokens` out of range, prompt too large). |
| 429 | Per-client rate limit exceeded. Includes `Retry-After`. |
| 503 | Load shed: queue depth or age over the limit. Includes `Retry-After`. |

A 202 means the request is in Redis. If Redis is unavailable the gateway returns 503 instead, so a
client never holds an id for a request that was not stored.

## Read

`GET /v1/requests/{id}` returns the state and, when finished, the result.

```json
{
  "id": "req_01J...",
  "state": "SUCCEEDED",
  "attempt": 1,
  "model": "sim-small",
  "result": { "text": "...", "tokens": 97, "finish_reason": "stop" },
  "timings": { "queued_ms": 120, "ttft_ms": 340, "total_ms": 2100 }
}
```

`404` for an unknown or expired id (results expire after a configurable retention, default 1h).

## Stream

`GET /v1/requests/{id}/events` returns `text/event-stream`.

| Event | Data | Notes |
|---|---|---|
| `state` | `{"state":"RUNNING","attempt":1}` | Sent on every transition. |
| `token` | `{"index":0,"text":"Back"}` | One per generated token. |
| `reset` | `{"attempt":2}` | Sent when a retry begins. Clients discard tokens received so far. |
| `done` | final request body | Terminal. The stream closes. |

Clients reconnect with `Last-Event-ID`, and the gateway resumes from the token stream.

## Cancel

`DELETE /v1/requests/{id}` returns `202`. Cancellation is **cooperative**: a queued request is
cancelled immediately, and a running one is cancelled when the worker next observes the flag
(between tokens). A request that already finished returns `409`.

## Operations

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | Liveness. The process is up. |
| `GET /readyz` | Readiness. Redis is reachable and not in shed mode. |
| `GET /metrics` | Prometheus exposition. |
