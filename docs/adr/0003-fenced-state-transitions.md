# ADR-0003: Request state in Redis with fenced transitions

- Status: Accepted
- Date: 2026-11-27

## Context

Delivery is at-least-once (ADR-0001), so two workers can briefly hold the same request: worker A
stalls, the entry is reclaimed, worker B starts, then A wakes up and tries to report a result.
Without a guard, the late report from A could overwrite B's, or mark a cancelled request done.

## Decision

- Each request has a hash `req:{id}` holding `state`, `attempt`, `priority`, timestamps and the
  result or error. **This hash is the source of truth for request state**, not the stream.
- `attempt` starts at 1 and increments on every retry. It is the **fencing token**. Every worker
  write carries the attempt it was delivered with.
- State transitions run as **Lua scripts** (atomic in Redis) that check `(state, attempt)` before
  writing. A mismatch is rejected and the caller drops its work.
- Idempotency: `idem:{key}` is set with `SET NX EX` to the request id, with a hash of the payload.
  A repeat key with the same payload returns the original request. A repeat key with a different
  payload returns 409.

## Consequences

- Duplicate executions can still happen (we do not claim exactly-once execution), but at most one
  attempt can **commit a result**. The outcome is effectively-once.
- Side effects outside Redis are not fenced. For inference this is acceptable: the only side
  effects are wasted compute and extra tokens streamed to a request that is already moving on.
- All transitions share one script module, so the state machine lives in one place.
- Lua scripts need Redis single-node or same-slot keys. Request keys use a hash tag in Cluster
  mode (`req:{id}`), and we do not target Cluster in this project.
