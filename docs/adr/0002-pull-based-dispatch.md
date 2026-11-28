# ADR-0002: Pull-based dispatch, scheduler as control plane

- Status: Accepted
- Date: 2026-11-27

## Context

Two ways to get a queued request onto a worker:

- **Push:** a scheduler reads the queue, tracks per-worker capacity, picks a worker, calls it.
- **Pull:** each worker reads the consumer group itself, only when it has a free slot.

## Decision

Workers **pull** from Redis Streams. The scheduler is a **control-plane** component and is not in
the dispatch path. Its jobs are:

1. Admission signals (queue depth and age feed the gateway's load-shedding decision).
2. Reclaiming entries whose worker stopped heartbeating (`XAUTOCLAIM`).
3. Scheduling retries with backoff (sorted set of due times, moved back onto the stream).
4. Dead-lettering requests that exhausted their attempts.
5. Publishing queue-depth metrics for the autoscaler.

Smart placement (model-aware, later KV-cache-aware) is added in the vLLM phase, either with
per-model streams or an optional push path for requests that need affinity.

## Consequences

Good:

- **Backpressure is structural.** A worker takes work only when it has a free slot, so it cannot be
  overloaded by the queue.
- No stale view of worker capacity, and no scheduler on the hot path to scale or fail over.
- Fewer moving parts for the first reliable version.

Costs:

- No placement control in the base design. Any idle worker takes the next entry, so heterogeneous
  workers or cache-aware routing need extra mechanisms (separate streams per model or worker class).
- Latency-optimal assignment is not possible. Pulling gives work-conserving, not optimal, balance.
- The control-plane loops (reclaim, retry, DLQ) must be safe to run on several replicas at once.
  They use idempotent Redis operations and fenced state transitions (ADR-0003) instead of leader
  election.
