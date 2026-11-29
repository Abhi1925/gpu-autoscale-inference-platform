"""Weighted priority selection, shared by every queue implementation.

Strict priority starves low-priority work whenever high-priority work is backlogged. Instead,
each pull starts from a rotating position in a weighted schedule, and falls back to the other
lanes in priority order if the preferred lane is empty:

    schedule = high x4, normal x2, low x1   (per 7 pulls)

With every lane backlogged, high gets 4/7 of pulls, normal 2/7, low 1/7. With only high and low
backlogged, low still gets 1 pull in 7, so its wait is bounded. A lane that is empty never wastes
a pull, because the fallback moves on to the next lane.
"""

from inference_platform.models import Priority

ORDER: tuple[Priority, ...] = (Priority.HIGH, Priority.NORMAL, Priority.LOW)
SCHEDULE: tuple[Priority, ...] = (Priority.HIGH,) * 4 + (Priority.NORMAL,) * 2 + (Priority.LOW,)


class PriorityPicker:
    """Not shared between processes: each worker rotates on its own, which is fine because the
    guarantee is about the long-run mix, not an exact global sequence."""

    def __init__(self) -> None:
        self._i = 0

    def next_order(self) -> list[Priority]:
        first = SCHEDULE[self._i % len(SCHEDULE)]
        self._i += 1
        return [first] + [p for p in ORDER if p is not first]
