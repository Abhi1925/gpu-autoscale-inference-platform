# distributed-llm-inference-platform

A production-inspired **distributed LLM inference platform**: it accepts concurrent inference
requests, queues them reliably, spreads them across workers, survives failures, sheds load under
pressure, and scales workers with demand.

The focus is **distributed-systems engineering around inference**, not model serving itself.
Inference is **simulated by default**, so the whole platform runs on a laptop with no GPU and no
cloud spend. A real [vLLM](https://github.com/vllm-project/vllm) backend is an optional adapter.

> **Status: Phase 0 (scaffolding). The architecture below is the design target, not the current
> implementation.** See [Roadmap](#roadmap) for what exists. Every claim in this README will be
> backed by tests or reproducible benchmarks, and no performance numbers are published until they
> are measured.

## Overview

This project is a **control plane for LLM inference**. It is the layer between clients and a pool
of model workers, and it decides what happens when demand, latency, or failures don't cooperate.

A client submits a prompt. The platform authenticates and validates it, decides whether to admit
it, queues it durably, picks a worker with spare capacity, streams tokens back, and recovers if
the worker dies partway through. As the backlog grows or shrinks, it adds or removes workers.

**What it is**

- A Python/asyncio system built from an API gateway, a scheduler, Redis-backed queues,
  pluggable workers, a reliability layer, an autoscaler and an observability stack.
- A working study of the problems production inference platforms face: scarce accelerators,
  long-running requests, slow cold starts, overload, and partial failure.
- Runnable end to end on a laptop, using simulated workers that model latency, token generation
  and failure, so no GPU or cloud account is required.

**What it is not**

- Not an inference engine. It does not reimplement model execution, batching internals, or
  attention kernels. For real inference it integrates with vLLM through a worker adapter.
- Not a production service. It is production-*inspired*: the designs and failure handling are
  real, but it has not been run under production traffic, and its simulated GPU numbers are not
  hardware measurements.
- Not a managed-cloud deployment. It targets Docker Compose and a local kind cluster, and never
  provisions paid infrastructure.

**What you can do with it**

- Send concurrent inference requests and watch them spread across a worker pool.
- Kill workers or Redis mid-request and observe retries, reclaiming, and idempotent recovery.
- Overload the system and see backpressure and load shedding keep it healthy.
- Watch queue depth drive scale-up, scale-down and scale-to-zero, locally and later through KEDA.
- Inspect latency percentiles, time-to-first-token and queue depth in Prometheus and Grafana.
- Run reproducible Locust benchmarks and compare results before and after an optimisation.

**Who it's for**

Engineers who want to see how the infrastructure *around* LLM serving is designed, and anyone
reviewing the trade-offs. Each major decision is recorded as an ADR under `docs/adr/`. The ADRs
are not written yet and will be added in Phase 1.

### Key capabilities (target)

| Area | Capability |
|---|---|
| Ingress | Validation, request IDs, rate limiting, admission control, streaming responses |
| Queueing | Durable Redis Streams queue, priorities, acknowledgements, retries, idempotency |
| Scheduling | Capacity-aware worker selection, stuck-work reclaim, overload protection |
| Reliability | Backoff with jitter, circuit breakers, timeouts, load shedding, graceful degradation |
| Scaling | Queue-depth autoscaling, cooldowns, scale-to-zero, cold-start handling |
| Observability | Metrics, dashboards, traces and structured logs, with simulated metrics labelled as such |
| Inference | Simulated workers by default, optional vLLM adapter |

None of these exist yet. See the [Roadmap](#roadmap) for what has been built.

## The problem

LLM inference differs from typical request/response services:

- **Requests are slow and variable.** Latency runs from hundreds of milliseconds to minutes,
  depending on output length, so queue depth is a better load signal than CPU.
- **Capacity is scarce and expensive.** GPUs are the bottleneck, so you must queue, prioritise and
  shed load instead of letting every request in.
- **Workers are slow to start.** Loading model weights makes cold starts expensive, which makes
  scale-to-zero and scale-up policy a real trade-off.
- **Responses stream.** Time-to-first-token and tokens/sec matter as much as total latency.

This project builds the control plane that handles those constraints.

## Target architecture

```mermaid
flowchart LR
    Client([Client])

    subgraph GW[API Gateway - FastAPI]
        direction TB
        MW["Middleware: request ID, auth hook, rate limit"]
        ADM["Admission control and load shedding"]
        MW --> ADM
    end

    subgraph RD[Redis]
        direction TB
        STREAM[("Request stream per priority<br/>consumer group")]
        STATE[("Request state and<br/>idempotency keys")]
        REG[("Worker registry<br/>and heartbeats")]
    end

    SCH["Scheduler<br/>capacity-aware dispatch,<br/>retries, reclaim of stuck work"]

    subgraph POOL[Worker pool]
        direction TB
        W1["Worker: Simulated"]
        W2["Worker: Simulated"]
        W3["Worker: vLLM adapter - optional"]
    end

    AS["Autoscaler<br/>local controller, later KEDA"]
    OBS["Observability<br/>Prometheus, Grafana, OpenTelemetry"]

    Client -->|"POST /v1/completions"| MW
    ADM -->|"enqueue"| STREAM
    ADM <-->|"idempotency and state"| STATE
    STREAM -->|"consume"| SCH
    SCH <-->|"capacity and health"| REG
    SCH -->|"dispatch"| W1
    SCH -->|"dispatch"| W2
    SCH -->|"dispatch"| W3
    W1 & W2 & W3 -->|"heartbeat"| REG
    W1 & W2 & W3 -->|"tokens, result, ack"| STATE
    STATE -.->|"result and token stream"| Client

    STREAM -. "queue depth" .-> AS
    AS -. "scale up and down" .-> POOL

    GW -.-> OBS
    SCH -.-> OBS
    POOL -.-> OBS
```

### Components

| Component | Responsibility |
|---|---|
| **API Gateway** | Validation, request IDs, auth-ready middleware, rate limiting, admission control, streaming responses |
| **Request Scheduler** | Picks a worker based on tracked capacity, prioritises requests, handles worker failure, avoids overloading workers |
| **Redis** | Reliable queue (Streams and consumer groups), request state machine, idempotency, retry bookkeeping, worker registry |
| **Workers** | Pluggable `Worker` interface. `SimulatedWorker` is the default (CPU, models latency and token generation). `VLLMWorker` is optional. Both support health checks, cancellation, graceful shutdown and failure injection |
| **Reliability layer** | Retries with exponential backoff and jitter, circuit breakers, timeouts, idempotency keys, backpressure, load shedding, graceful degradation |
| **Autoscaler** | Pluggable. First a local controller driven by queue depth. Later Kubernetes replicas via KEDA, with scale-to-zero, cooldowns and cold-start handling |
| **Observability** | Prometheus metrics, Grafana dashboards, OpenTelemetry traces, structured logs |

### Request lifecycle (target)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant G as Gateway
    participant R as Redis
    participant S as Scheduler
    participant W as Worker

    C->>G: POST /v1/completions (Idempotency-Key)
    G->>G: validate, assign request ID, rate limit
    alt queue full or system overloaded
        G-->>C: 429 / 503 with Retry-After (load shed)
    else admitted
        G->>R: record state=QUEUED, XADD to stream
        G-->>C: 202 Accepted + request ID
    end

    S->>R: XREADGROUP (claim request)
    S->>S: choose worker with free capacity
    S->>W: dispatch(request)
    W->>R: state=RUNNING, stream tokens
    alt worker finishes
        W->>R: state=SUCCEEDED, result
        S->>R: XACK
    else worker crashes or times out
        Note over S,R: entry stays in the pending list,<br/>reclaimed after the visibility timeout
        S->>R: retry with backoff, or state=FAILED after max attempts
    end

    C->>G: GET /v1/requests/{id} or stream
    G->>R: read state and tokens
    G-->>C: result
```

### Delivery guarantees

The queue is designed for **at-least-once** delivery. A request is acknowledged only after the
worker finishes, so a crash can cause re-delivery. Duplicate executions are made harmless with
idempotency keys and state-machine checks, which gives **effectively-once outcomes**, not
exactly-once execution. Inference is not transactional, so this project does not claim
exactly-once processing.

## Design principles

- **Simulate honestly.** Simulated GPU metrics are labelled as simulated. Pod autoscaling on a
  laptop is not GPU node provisioning, and the docs say so.
- **Queue depth over CPU.** Autoscaling signals come from backlog and latency, because inference
  workers are rarely CPU-bound.
- **Fail visibly.** Every failure mode (worker crash, Redis blip, slow worker, overload) gets a
  test and a documented recovery behaviour.
- **Free and local by default.** Docker, kind, and open-source tooling only.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Repo, tooling, CI scaffolding | In progress |
| 1 | Requirements, API contracts, worker interface, ADRs | Planned |
| 2 | FastAPI gateway | Planned |
| 3 | Worker abstraction and simulated workers | Planned |
| 4 | Redis Streams queue, scheduler, retries, idempotency, backpressure | Planned |
| 5 | Fault tolerance: crashes, circuit breakers, timeouts, graceful shutdown | Planned |
| 6 | Local autoscaling controller, scale-to-zero, cold starts | Planned |
| 7 | Docker and Docker Compose | Planned |
| 8 | Kubernetes (kind), Helm, KEDA | Planned |
| 9 | Prometheus, Grafana, OpenTelemetry | Planned |
| 10 | Load testing (Locust) and performance engineering | Planned |
| 11 | Optional real inference with vLLM | Planned |
| 12 | Final polish and clean-checkout verification | Planned |

## Technology

Python 3.12+, FastAPI, Pydantic, asyncio, httpx, Redis (Streams), Docker, Kubernetes (kind), Helm,
KEDA, Prometheus, Grafana, OpenTelemetry, pytest, Locust, GitHub Actions, Ruff, mypy.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
make install   # create .venv and install dev tools
make check     # ruff + mypy + pytest
```

## Known limitations

- Nothing is implemented yet beyond project scaffolding.
- Simulated workers model latency and token generation. They do not measure real GPU behaviour.

## License

MIT
