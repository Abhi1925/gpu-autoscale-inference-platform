"""TEMPORARY. A single in-process worker so the gateway's read, cancel and SSE paths can be
tested end to end in Phase 2. It is deleted in Phase 3, when real workers exist.

It talks to the store only through the public `RequestStore` operations, so it exercises the
same fenced-transition rules real workers will use.
"""

import asyncio

from inference_platform.models import Result, State
from inference_platform.store import InMemoryRequestStore


class FakeWorker:
    def __init__(self, store: InMemoryRequestStore, token_delay: float = 0.005) -> None:
        self._store = store
        self._token_delay = token_delay

    async def run(self) -> None:
        while True:
            request_id = await self._store.claim_next()
            await self._process(request_id)

    async def _process(self, request_id: str) -> None:
        record = await self._store.get(request_id)
        if record is None:
            return
        attempt = record.attempt
        running = await self._store.transition(
            request_id,
            expected_state=State.QUEUED,
            expected_attempt=attempt,
            new_state=State.RUNNING,
        )
        if running is None:  # cancelled while queued: the fence rejects us, so we drop it
            return

        total = min(running.request.max_tokens, 8)
        words: list[str] = []
        for i in range(total):
            await asyncio.sleep(self._token_delay)
            if not await self._store.append_token(request_id, attempt, f"tok{i} "):
                return  # cancelled or superseded mid-generation: stop producing
            words.append(f"tok{i}")

        await self._store.transition(
            request_id,
            expected_state=State.RUNNING,
            expected_attempt=attempt,
            new_state=State.SUCCEEDED,
            result=Result(
                text=" ".join(words),
                tokens=total,
                finish_reason="length" if running.request.max_tokens <= 8 else "stop",
            ),
        )
