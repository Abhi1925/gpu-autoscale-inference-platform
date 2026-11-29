import random

import pytest

from inference_platform.retry import RetryPolicy


def policy(**kw: float) -> RetryPolicy:
    return RetryPolicy(rng=random.Random(7), **kw)  # type: ignore[arg-type]


def test_ceiling_doubles_then_caps():
    p = policy(base_delay=1, max_delay=10)
    assert [p.ceiling(a) for a in (1, 2, 3, 4, 5, 6)] == [1, 2, 4, 8, 10, 10]


def test_huge_attempt_numbers_do_not_overflow():
    assert policy(base_delay=1, max_delay=60).ceiling(10_000) == 60


def test_backoff_is_full_jitter_between_zero_and_the_ceiling():
    p = policy(base_delay=1, max_delay=60)
    draws = [p.backoff(4) for _ in range(2000)]  # ceiling 8
    assert all(0 <= d <= 8 for d in draws)
    assert min(draws) < 0.5 and max(draws) > 7.5  # it really spreads across the whole range
    assert 3.5 < sum(draws) / len(draws) < 4.5  # roughly uniform, so the mean is about half


def test_jitter_spreads_a_synchronised_burst_over_the_window():
    """The reason for jitter: 1000 requests that failed together must not retry together."""
    p = policy(base_delay=4, max_delay=60)
    waits = sorted(p.backoff(1) for _ in range(1000))
    buckets = [sum(1 for w in waits if i <= w < i + 1) for i in range(4)]
    assert all(150 < b < 350 for b in buckets), buckets  # about 250 per second, not 1000 at once


def test_retries_until_max_attempts_then_dead_letters():
    p = policy(max_attempts=3)
    assert p.decide(1).delay is not None and not p.decide(1).dead_letter
    assert p.decide(2).delay is not None
    last = p.decide(3)
    assert last.delay is None and last.dead_letter


def test_non_retryable_fails_without_dead_lettering():
    d = policy(max_attempts=5).decide(1, retryable=False)
    assert d.delay is None and not d.dead_letter


def test_shutdown_hand_back_is_immediate_and_never_dead_letters():
    p = policy(max_attempts=1)
    d = p.decide(1, immediate=True)  # attempts are "used up", yet a hand-back is still retried
    assert d.delay == 0.0 and not d.dead_letter


def test_single_attempt_policy_dead_letters_on_first_failure():
    assert policy(max_attempts=1).decide(1).dead_letter


@pytest.mark.parametrize(
    "kw", [{"max_attempts": 0}, {"base_delay": 0}, {"base_delay": 5, "max_delay": 1}]
)
def test_invalid_policies_are_rejected(kw):
    with pytest.raises(ValueError):
        RetryPolicy(**kw)
