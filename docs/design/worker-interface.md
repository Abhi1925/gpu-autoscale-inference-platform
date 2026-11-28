# Worker interface

Workers are pluggable. The pull loop, fencing, heartbeats and shutdown handling are shared. Only
the **backend** that produces tokens differs.

```python
class InferenceBackend(Protocol):
    name: str  # "simulated", "vllm"
    max_concurrency: int  # concurrent requests this worker accepts

    async def start(self) -> None: ...  # load model / connect (cold start lives here)
    async def stop(self) -> None: ...
    async def healthy(self) -> bool: ...
    def generate(self, req: GenerateRequest) -> AsyncIterator[Token]: ...
```

Cancelling the task that iterates `generate` cancels generation. A backend must release its
resources when cancelled.

## Worker runtime responsibilities

1. Register and heartbeat to `worker:{id}` with a TTL.
2. Pull only when a concurrency slot is free (the semaphore is the backpressure).
3. Transition `QUEUED → RUNNING` (fenced) before starting, and stop if that is rejected.
4. Stream tokens to `tokens:{id}` and check the cancellation flag between tokens.
5. Commit the result (fenced) and then `XACK`. Ack comes last, so a crash before it means redelivery.
6. On SIGTERM: stop pulling, finish or time out in-flight work within the grace period, and hand
   back anything unfinished as a failed attempt so it is retried promptly.

## Backends

| Backend | Default | Purpose |
|---|---|---|
| `SimulatedBackend` | yes | Latency model (prefill plus per-token decode), configurable concurrency, injected failures. Reports metrics labelled `backend="simulated"`. |
| `VLLMBackend` | no | HTTP adapter to a vLLM OpenAI-compatible server. Added in Phase 11. |

Simulated failure modes: crash (process exits), hang (stops producing tokens), slow (latency
multiplier), error (raises after N tokens), and cold start delay.
