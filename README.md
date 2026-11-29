# gpu-autoscale-inference-platform

A production-inspired **GPU autoscaling inference platform**: it accepts concurrent LLM inference
requests, queues them reliably, spreads them across workers, survives failures, sheds load under
pressure, and scales workers with demand, down to zero when idle.

The focus is **distributed-systems engineering around inference**, not model serving itself.
Inference is **simulated by default**, so the whole platform runs on a laptop with no GPU and no
cloud spend. A real [vLLM](https://github.com/vllm-project/vllm) backend is an optional adapter.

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
reviewing the trade-offs. Each major decision is recorded as an ADR under `docs/adr/`.

### Key capabilities (target)

| Area | Capability |
|---|---|
| Ingress | Validation, request IDs, rate limiting, admission control, streaming responses |
| Queueing | Durable Redis Streams queue, priorities, acknowledgements, retries, idempotency |
| Scheduling | Pull-based dispatch with structural backpressure, stuck-work reclaim, retries, dead-lettering |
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

Workers **pull** from Redis Streams. The scheduler is a **control plane** and is not in the
dispatch path ([ADR-0002](docs/adr/0002-pull-based-dispatch.md)).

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
        STREAM[("Priority streams<br/>consumer group")]
        STATE[("Request state, tokens,<br/>idempotency keys")]
        REG[("Worker registry<br/>and heartbeats")]
    end

    SCH["Scheduler - control plane<br/>reclaim stuck work, retries with backoff,<br/>dead-letter, queue metrics"]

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
    ADM -. "reads queue depth and age" .-> STREAM

    W1 & W2 & W3 -->|"pull when a slot is free"| STREAM
    W1 & W2 & W3 -->|"heartbeat"| REG
    W1 & W2 & W3 -->|"fenced state, tokens, ack"| STATE
    STATE -.->|"result and token stream"| Client

    SCH -->|"XAUTOCLAIM, requeue, DLQ"| STREAM
    SCH <-->|"fenced transitions"| STATE
    SCH <-->|"worker liveness"| REG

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
| **Scheduler (control plane)** | Reclaims work from dead workers, schedules retries with backoff, dead-letters exhausted requests, publishes queue metrics. Safe to run as several replicas |
| **Redis** | Reliable queue (Streams and consumer groups), request state machine, idempotency, retry bookkeeping, worker registry |
| **Workers** | Pull work only when a concurrency slot is free, so backpressure is structural. Pluggable backend: `SimulatedBackend` (default) or `VLLMBackend` (optional). Health checks, cancellation, graceful shutdown, failure injection |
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
    participant W as Worker
    participant S as Scheduler

    C->>G: POST /v1/completions (Idempotency-Key)
    G->>G: validate, assign request ID, rate limit
    alt queue too deep or too old
        G-->>C: 503 with Retry-After (load shed)
    else admitted
        G->>R: state=QUEUED, XADD to priority stream
        G-->>C: 202 Accepted + request ID
    end

    W->>R: XREADGROUP (only when a slot is free)
    W->>R: fenced QUEUED to RUNNING (attempt n)
    W->>R: stream tokens
    alt worker finishes
        W->>R: fenced commit SUCCEEDED, then XACK
    else worker crashes or hangs
        Note over R: entry stays in the pending list
        S->>R: XAUTOCLAIM after visibility timeout
        S->>R: fenced RETRY_WAIT, requeue with attempt n+1, or FAILED and DLQ
    end

    C->>G: GET /v1/requests/{id} or SSE events
    G->>R: read state and tokens
    G-->>C: result
```

### Delivery guarantees

The queue is designed for **at-least-once** delivery. A request is acknowledged only after the
worker finishes, so a crash can cause re-delivery. Duplicate executions are made harmless with
idempotency keys and state-machine checks, which gives **effectively-once outcomes**, not
exactly-once execution. Inference is not transactional, so this project does not claim
exactly-once processing.

## Relationship to prior work

This project is inspired by [adityonugrohoid/gpu-autoscale-inference](https://github.com/adityonugrohoid/gpu-autoscale-inference),
a scale-to-zero Kubernetes inference stack that pairs KEDA pod autoscaling with the GKE Cluster
Autoscaler on a real GPU. It is a separate implementation and shares no code with that project.

| | That project | This project |
|---|---|---|
| Emphasis | Real GPU node provisioning and measured cold starts on GKE | Delivery semantics, fencing, idempotency, retries and circuit breakers |
| GPU nodes | Real, on cloud spot instances (costs money) | **Simulated** node autoscaler, clearly labelled. Real GPUs only via the optional vLLM phase |
| Default environment | Cloud or a local k3d cluster | Docker Compose and a local kind cluster, free |

Every number published here comes from this project's own runs.

## Design documents

- [Requirements](docs/design/requirements.md)
- [API contract](docs/design/api.md)
- [Request state machine](docs/design/state-machine.md)
- [Worker interface](docs/design/worker-interface.md)
- [Failure scenarios](docs/design/failure-scenarios.md)
- ADRs: [0001 Redis Streams](docs/adr/0001-redis-streams-for-request-queue.md),
  [0002 pull-based dispatch](docs/adr/0002-pull-based-dispatch.md),
  [0003 fenced state transitions](docs/adr/0003-fenced-state-transitions.md),
  [0004 platform layout and simulated node autoscaler](docs/adr/0004-platform-layout-and-node-autoscaler.md)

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
| 0 | Repo, tooling, CI scaffolding | Done |
| 1 | Requirements, API contracts, worker interface, ADRs | Done |
| 2 | FastAPI gateway | Done |
| 3 | Worker abstraction and simulated workers | Done |
| 4 | Redis Streams queue, scheduler, retries, idempotency, backpressure | 4a done (store, queue, priorities), 4b planned (retries, reclaimer, DLQ) |
| 5 | Fault tolerance: crashes, circuit breakers, timeouts, graceful shutdown | Planned |
| 6 | Local autoscaling controller, scale-to-zero, cold-start study, **simulated GPU-node autoscaler** | Planned |
| 7 | Docker and Docker Compose, lifecycle scripts | Planned |
| 8 | Kubernetes (kind), Helm, KEDA, lifecycle scripts | Planned |
| 9 | Prometheus, Grafana, OpenTelemetry | Planned |
| 10 | Load testing (Locust), performance engineering, archived benchmark runs with plots | Planned |
| 11 | Optional real inference with vLLM | Planned |
| 12 | Final polish and clean-checkout verification | Planned |

### Planned repository layout

One Python package holds the shared code, and platform concerns live in top-level directories
([ADR-0004](docs/adr/0004-platform-layout-and-node-autoscaler.md)). Directories appear as the
phase that needs them lands.

```
src/inference_platform/   gateway, worker, scheduler and autoscaler entrypoints, shared models and store
deploy/                   docker compose, kubernetes manifests, helm chart, KEDA ScaledObjects
monitoring/               prometheus config, grafana dashboards
loadtest/                 locust scenarios
scripts/                  deploy, destroy, full-cycle benchmark run, plotting
docs/                     design docs, ADRs, runs/ (archived benchmark runs with methodology)
```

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
- The GPU-node autoscaler is a simulation of node provisioning delay and scale-down. It is not a cloud autoscaler and never creates real nodes.

## License

MIT
