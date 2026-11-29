"""Retry policy: how many times a request is tried, and how long to wait between tries.

Backoff uses FULL JITTER: the wait before the next attempt is uniform in [0, ceiling], where

    ceiling(attempt) = min(max_delay, base_delay * 2 ** (attempt - 1))

Without jitter, every request that failed together retries together, and the recovering
dependency is hit by the same spike again and again. Randomising the wait spreads the retries out.
The cost is that an individual request can retry almost immediately, which is acceptable here.

The policy lives in Python so it is easy to test. The stores only carry out its decisions.
"""

import random
from dataclasses import dataclass, field

# Recorded as the error when a worker disappears mid-request.
WORKER_LOST_ERROR = "worker stopped responding"


@dataclass(frozen=True)
class RetryDecision:
    delay: float | None  # seconds to wait before the next attempt. None means: do not retry.
    dead_letter: bool = False  # no retry because attempts ran out, so keep it for inspection


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    rng: random.Random = field(default_factory=random.Random, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay <= 0 or self.max_delay < self.base_delay:
            raise ValueError("need 0 < base_delay <= max_delay")

    def ceiling(self, attempt: int) -> float:
        # The exponent is capped so a huge attempt number cannot overflow the float.
        return min(self.max_delay, self.base_delay * 2.0 ** min(attempt - 1, 62))

    def backoff(self, attempt: int) -> float:
        return self.rng.uniform(0, self.ceiling(attempt))

    def decide(
        self, attempt: int, *, retryable: bool = True, immediate: bool = False
    ) -> RetryDecision:
        """Decide what to do after `attempt` failed.

        * `retryable=False`: retrying cannot help, so the request fails at once and is NOT
          dead-lettered (it is not a mystery, the backend said why).
        * `immediate=True`: a worker handed the request back during shutdown. The request did
          nothing wrong, so it retries with no wait and without counting against `max_attempts`.
          (`attempt` is a delivery counter and does rise, but a hand-back never dead-letters.)
        * Otherwise: retry with backoff until `max_attempts`, then dead-letter.
        """
        if not retryable:
            return RetryDecision(delay=None)
        if immediate:
            return RetryDecision(delay=0.0)
        if attempt >= self.max_attempts:
            return RetryDecision(delay=None, dead_letter=True)
        return RetryDecision(delay=self.backoff(attempt))
