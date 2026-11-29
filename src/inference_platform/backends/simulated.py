"""A CPU-only backend that imitates an LLM server's timing and failure behaviour.

Everything here is SIMULATED. The numbers are knobs, not measurements of any real GPU, and any
metric derived from this backend must be labelled `backend="simulated"`.

Latency model. Prefill costs time per prompt token. Decode costs time per output token, and the
per-token time grows with the number of requests currently being decoded:

    token_time(n) = decode_ms * (1 + contention * (n - 1))
    throughput(n) = n / token_time(n)

Throughput rises with concurrency but flattens towards 1 / (decode_ms * contention), which is the
shape you get from a GPU sharing its compute between batched requests. Without this, a worker
would never saturate and autoscaling and load tests would look unrealistically easy.
"""

import asyncio
import random
from collections.abc import AsyncGenerator
from dataclasses import dataclass

from inference_platform.backends.base import BackendError, GenerateRequest, Token


class SimulatedBackendError(BackendError):
    """Raised by failure injection."""


@dataclass
class SimulatedConfig:
    """Mutable on purpose: a test or demo can flip failure modes on a running backend."""

    max_concurrency: int = 4
    prefill_ms_per_token: float = 0.5
    decode_ms: float = 20.0
    contention: float = 0.15
    jitter: float = 0.1  # +/- fraction applied to each token delay
    cold_start_seconds: float = 0.0
    time_scale: float = 1.0  # multiplies every sleep. 0.01 makes tests 100x faster.
    seed: int | None = None

    # Failure injection
    slow_factor: float = 1.0  # multiplies token delay, simulating a degraded worker
    error_after_tokens: int | None = None  # raise once this many tokens were produced
    error_probability: float = 0.0  # per request, fail at a random token
    error_retryable: bool = True  # whether injected errors may be retried
    fail_first_attempts: int = 0  # fail the first N attempts of every request, then succeed
    hang_after_tokens: int | None = None  # stop producing, never finish
    unhealthy: bool = False  # healthy() returns False

    def decode_delay(self, active: int) -> float:
        """Seconds per output token with `active` requests decoding (before jitter and scale)."""
        n = max(active, 1)
        return self.decode_ms / 1000 * (1 + self.contention * (n - 1)) * self.slow_factor

    def prefill_delay(self, prompt_tokens: int) -> float:
        return self.prefill_ms_per_token / 1000 * prompt_tokens * self.slow_factor


def estimate_prompt_tokens(prompt: str) -> int:
    return max(1, len(prompt) // 4)


class SimulatedBackend:
    name = "simulated"

    def __init__(self, config: SimulatedConfig | None = None) -> None:
        self.config = config or SimulatedConfig()
        self._rng = random.Random(self.config.seed)
        self._active = 0
        self._kv_tokens = 0
        self.peak_active = 0
        self.requests_started = 0

    @property
    def max_concurrency(self) -> int:
        return self.config.max_concurrency

    @property
    def active(self) -> int:
        return self._active

    @property
    def simulated_kv_tokens(self) -> int:
        """Simulated KV-cache occupancy: prompt tokens plus tokens generated so far."""
        return self._kv_tokens

    async def start(self) -> None:
        await self._sleep(self.config.cold_start_seconds)

    async def stop(self) -> None:
        return None

    async def healthy(self) -> bool:
        return not self.config.unhealthy

    async def generate(self, req: GenerateRequest) -> AsyncGenerator[Token, None]:
        cfg = self.config
        prompt_tokens = estimate_prompt_tokens(req.prompt)
        emitted = 0
        self.requests_started += 1
        self._active += 1
        self.peak_active = max(self.peak_active, self._active)
        self._kv_tokens += prompt_tokens
        try:
            await self._sleep(cfg.prefill_delay(prompt_tokens))

            fail_at = cfg.error_after_tokens
            if fail_at is None and self._rng.random() < cfg.error_probability:
                fail_at = self._rng.randrange(req.max_tokens)
            if fail_at is None and req.attempt <= cfg.fail_first_attempts:
                fail_at = min(1, req.max_tokens - 1)

            for i in range(req.max_tokens):
                if fail_at is not None and i >= fail_at:
                    raise SimulatedBackendError(
                        f"injected failure after {i} tokens", retryable=cfg.error_retryable
                    )
                if cfg.hang_after_tokens is not None and i >= cfg.hang_after_tokens:
                    await asyncio.Event().wait()  # until cancelled
                delay = cfg.decode_delay(self._active)
                delay *= 1 + self._rng.uniform(-cfg.jitter, cfg.jitter)
                await self._sleep(delay)
                emitted += 1
                self._kv_tokens += 1
                yield Token(f"tok{i}" if i == 0 else f" tok{i}")
        finally:
            # Runs on normal completion, error, aclose() and task cancellation alike.
            self._active -= 1
            self._kv_tokens -= prompt_tokens + emitted

    async def _sleep(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds) * self.config.time_scale)
