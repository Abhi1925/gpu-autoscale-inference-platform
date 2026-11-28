# ADR-0001: Redis Streams with consumer groups for the request queue

- Status: Accepted
- Date: 2026-11-27

## Context

Inference requests are slow (seconds to minutes) and a worker can die mid-request. The queue must
survive worker crashes without losing requests, expose queue depth for autoscaling and
backpressure, and run locally with free tooling. Redis is already in the stack for request state,
idempotency keys and the worker registry.

Options considered:

1. **Redis Streams with consumer groups.**
2. **Redis list or sorted set with Lua scripts**, with our own visibility timeout and reclaim.
3. **Kafka.** Excluded: heavy to run locally and in kind, and partition-based assignment fits
   long-running, uneven work poorly.

## Decision

Use Redis Streams with consumer groups.

- Producers `XADD` requests. Consumers read with `XREADGROUP` and acknowledge with `XACK` only
  after the work finishes.
- Unacknowledged entries stay in the group's pending entries list (PEL). Entries idle longer than
  the visibility timeout are reclaimed with `XAUTOCLAIM`, and the PEL delivery count bounds retries.
- Queue depth is read from `XLEN` and `XPENDING`, which is what the autoscaler and admission
  control consume.

## Consequences

Good:

- At-least-once delivery and crash recovery come from the data structure, not custom code.
- Consumers share load per entry, not per partition, so one slow request does not block a
  partition.
- Backlog and in-flight counts are cheap to read.

Costs we must handle ourselves:

- **No priorities.** Use one stream per priority class, read in weighted order.
- **No delayed delivery.** Retry backoff needs a sorted set of due times that moves entries back
  onto the stream.
- **No built-in dead-letter queue.** Move entries over the max delivery count to a DLQ stream.
- **Redis is not a durable log.** With AOF `everysec` or async replication, a crash can lose recent
  writes. Mitigation: the request state hash is the source of truth, and the reclaim/reconcile loop
  re-enqueues anything that is QUEUED in state but missing from the stream.
- **At-least-once means duplicates.** Handled by idempotency keys and state-machine transition
  checks (effectively-once outcomes, not exactly-once execution).
- **Unbounded growth.** Acknowledged entries must be trimmed (`XTRIM` or `XDEL`).
- A single stream lives on one Redis Cluster shard, so throughput is bounded by one node. Fine for
  this project's scale and documented as a limitation.
