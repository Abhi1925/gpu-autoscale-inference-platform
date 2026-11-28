# Request state machine

```mermaid
stateDiagram-v2
    [*] --> QUEUED: admitted (XADD + state written)
    QUEUED --> RUNNING: worker claims entry
    QUEUED --> CANCELLED: client cancels
    RUNNING --> SUCCEEDED: worker commits result
    RUNNING --> RETRY_WAIT: attempt failed or timed out, attempts left
    RUNNING --> FAILED: attempt failed, no attempts left (to DLQ)
    RUNNING --> CANCELLED: client cancels
    RETRY_WAIT --> QUEUED: backoff elapsed, attempt += 1
    RETRY_WAIT --> CANCELLED: client cancels
    SUCCEEDED --> [*]
    FAILED --> [*]
    CANCELLED --> [*]
```

Terminal states: `SUCCEEDED`, `FAILED`, `CANCELLED`. A terminal state never changes.

## Fencing rules (ADR-0003)

Every write is `transition(id, expected_state, expected_attempt, new_state, ...)` in one Lua
script. It applies only if the stored `(state, attempt)` match.

| Situation | What happens |
|---|---|
| Worker A stalls, entry is reclaimed, worker B starts attempt 2, A wakes and reports success for attempt 1 | Rejected: stored attempt is 2. A drops its result. |
| Client cancels while a worker is mid-generation | State becomes `CANCELLED`. The worker's commit is rejected, and it stops at its next cancellation check. |
| Reclaimer and worker both act on the same entry | One transition wins. The other sees a state mismatch and does nothing. |
| Two control-plane replicas both reclaim the same entry | `XAUTOCLAIM` hands it to only one of them, and the transition is fenced anyway. |

## Request keys

| Key | Type | Purpose |
|---|---|---|
| `req:{id}` | hash | state, attempt, priority, payload ref, timings, result or error |
| `stream:{priority}` | stream | work queue, one per priority class |
| `retry:due` | sorted set | request ids scored by due time (backoff) |
| `idem:{key}` | string | maps idempotency key to request id, with a payload hash |
| `tokens:{id}` | stream | generated tokens, for SSE and resume |
| `worker:{id}` | hash + TTL | heartbeat, capacity, model, status |
| `dlq` | stream | requests that exhausted their attempts |

## Reconciliation

Redis can lose recent writes after a crash, so the state hash and the stream can disagree. A
periodic loop repairs the two cases that matter:

- State is `QUEUED` but the entry is absent from the stream: re-add it.
- State is `RUNNING` but the worker heartbeat has expired: treat as a failed attempt.
