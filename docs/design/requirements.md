# Requirements

Targets below are **design targets to validate with benchmarks**, not measured results.

## Functional

| ID | Requirement |
|---|---|
| F1 | Accept an inference request (`model`, `prompt`, `max_tokens`, `priority`) and return a request id without waiting for completion. |
| F2 | Let clients fetch status and result by request id. |
| F3 | Stream generated tokens to the client as they are produced (SSE). |
| F4 | Let clients cancel a queued or running request. |
| F5 | Honour client-supplied idempotency keys so retries do not create duplicate requests. |
| F6 | Support priority classes (`high`, `normal`, `low`) with bounded starvation of lower classes. |
| F7 | Distribute work across a dynamic pool of workers with per-worker concurrency limits. |
| F8 | Retry failed attempts with backoff, then dead-letter after a maximum number of attempts. |
| F9 | Shed load when the system is saturated, with a clear response and `Retry-After`. |
| F10 | Scale the worker pool from queue depth, including down to zero. |
| F12 | Model the GPU-node layer in simulation: pending workers trigger node provisioning after a delay, idle nodes are released. |
| F11 | Expose health, readiness and metrics endpoints. |

## Non-functional

| ID | Requirement | Design target |
|---|---|---|
| N1 | **No admitted request is lost** across a worker crash or gateway restart. | Zero lost requests in fault-injection tests |
| N2 | **Delivery** is at-least-once, outcomes are effectively-once. | At most one committed result per request |
| N3 | **Recovery time** after a worker crash. | Reclaim within one visibility timeout (default 30s) plus backoff |
| N4 | **Bounded queues.** Admission stops before memory or latency grows without limit. | Max queue depth and max queue age, both configurable |
| N5 | **Graceful shutdown** drains or hands back in-flight work. | No request lost on SIGTERM within the grace period |
| N6 | **Observability.** Every request is traceable and every failure visible. | Request id on all logs and spans, metrics for each component |
| N7 | **Local-first.** Everything runs on a laptop, free of cloud cost. | `docker compose up` and `kind` only |
| N8 | **Honesty.** Simulated numbers are labelled as simulated. | Metric label `backend="simulated"` |

## Out of scope

- Model execution internals (batching, kernels), which vLLM provides.
- Multi-region deployment and Redis Cluster.
- Real authentication. The gateway has an auth hook, with no identity provider.
- Billing, quotas per tenant beyond a basic rate limit.
- Provisioning real GPU nodes. Local autoscaling changes worker processes or pods, not hardware. Node provisioning is modelled by a clearly labelled simulation (ADR-0004).
