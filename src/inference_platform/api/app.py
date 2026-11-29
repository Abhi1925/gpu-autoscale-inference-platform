"""The FastAPI application: routes, wiring and lifecycle. Contract: docs/design/api.md."""

import asyncio
import contextlib
import dataclasses
import hashlib
import json
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import FastAPI, Header, Response
from fastapi.responses import JSONResponse, StreamingResponse

from inference_platform.api.errors import ApiError, install_error_handlers
from inference_platform.api.middleware import RequestIdMiddleware
from inference_platform.backends import SimulatedBackend, SimulatedConfig
from inference_platform.config import Settings
from inference_platform.factory import build_store_and_registry
from inference_platform.models import (
    CompletionRequest,
    RequestRecord,
    RequestView,
    SubmitResponse,
)
from inference_platform.registry import InMemoryWorkerRegistry
from inference_platform.store import (
    CancelOutcome,
    IdempotencyConflict,
    QueueFull,
    RequestStore,
    StoreUnavailable,
)
from inference_platform.worker import Worker

MAX_IDEMPOTENCY_KEY_LENGTH = 255


def _payload_hash(body: CompletionRequest) -> str:
    # Hash the parsed model, not the raw bytes, so key order and defaults don't change identity.
    canonical = json.dumps(body.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _sse(event_id: int, event: str, data: object) -> str:
    return f"id: {event_id}\nevent: {event}\ndata: {json.dumps(data)}\n\n"


def create_app(
    *,
    store: RequestStore | None = None,
    settings: Settings | None = None,
    worker_count: int = 0,
    backend_config: SimulatedConfig | None = None,
) -> FastAPI:
    settings = settings or Settings()
    if store is None:
        store, registry = build_store_and_registry(settings)
    else:
        registry = InMemoryWorkerRegistry()

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # In-process workers for development and tests. In deployment, workers are separate
        # processes (Phase 4 onward) and this stays at zero.
        workers = [
            Worker(
                store,
                SimulatedBackend(dataclasses.replace(backend_config or SimulatedConfig())),
                registry,
                retry_policy=settings.retry_policy(),
            )
            for _ in range(worker_count)
        ]
        try:
            for w in workers:
                await w.start()
            yield
        finally:
            await asyncio.gather(*(w.stop(grace=1.0) for w in workers))
            await store.aclose()

    app = FastAPI(title="Distributed LLM Inference Platform", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestIdMiddleware)
    install_error_handlers(app)

    async def _get_or_503(request_id: str) -> RequestRecord | None:
        try:
            return await store.get(request_id)
        except StoreUnavailable:
            raise ApiError(
                503,
                "unavailable",
                "storage is unavailable, retry later",
                headers={"Retry-After": str(settings.retry_after_seconds)},
            ) from None

    @app.post("/v1/completions", status_code=202, response_model=SubmitResponse)
    async def submit(
        body: CompletionRequest,
        response: Response,
        idempotency_key: Annotated[str | None, Header()] = None,
    ) -> SubmitResponse:
        if body.model not in settings.allowed_models:
            raise ApiError(
                422,
                "invalid_request",
                f"model: unknown model; allowed: {', '.join(settings.allowed_models)}",
            )
        if idempotency_key is not None and not (
            0 < len(idempotency_key) <= MAX_IDEMPOTENCY_KEY_LENGTH
        ):
            raise ApiError(422, "invalid_request", "Idempotency-Key: must be 1-255 characters")

        try:
            record, created = await store.create(
                body, idempotency_key, _payload_hash(body), settings.max_queue_depth
            )
        except IdempotencyConflict:
            raise ApiError(
                409,
                "idempotency_conflict",
                "Idempotency-Key was already used with a different request body",
            ) from None
        except StoreUnavailable:
            # A 202 must mean "durably stored", so with no store we refuse instead of guessing.
            raise ApiError(
                503,
                "unavailable",
                "storage is unavailable, retry later",
                headers={"Retry-After": str(settings.retry_after_seconds)},
            ) from None
        except QueueFull:
            raise ApiError(
                503,
                "overloaded",
                "queue is full, retry later",
                headers={"Retry-After": str(settings.retry_after_seconds)},
            ) from None

        if not created:
            response.status_code = 200
        return SubmitResponse(
            id=record.id,
            state=record.state,
            attempt=record.attempt,
            created_at=record.created_at,
        )

    @app.get("/v1/requests/{request_id}", response_model=RequestView)
    async def read(request_id: str) -> RequestView:
        record = await _get_or_503(request_id)
        if record is None:
            raise ApiError(404, "not_found", "request not found")
        return RequestView.from_record(record)

    @app.delete("/v1/requests/{request_id}", status_code=202, response_model=RequestView)
    async def cancel(request_id: str) -> RequestView:
        outcome = await store.cancel(request_id)
        if outcome is CancelOutcome.NOT_FOUND:
            raise ApiError(404, "not_found", "request not found")
        if outcome is CancelOutcome.ALREADY_TERMINAL:
            raise ApiError(409, "already_finished", "request already finished")
        record = await store.get(request_id)
        assert record is not None
        return RequestView.from_record(record)

    @app.get("/v1/requests/{request_id}/events")
    async def events(
        request_id: str,
        last_event_id: Annotated[str | None, Header()] = None,
    ) -> StreamingResponse:
        if await store.get(request_id) is None:
            raise ApiError(404, "not_found", "request not found")
        try:
            after = max(0, int(last_event_id)) if last_event_id else 0
        except ValueError:
            after = 0

        async def stream() -> AsyncIterator[str]:
            cursor = after
            while True:
                batch = await store.events_after(request_id, cursor, settings.sse_keepalive_seconds)
                if not batch:
                    yield ": keepalive\n\n"  # keeps proxies from closing an idle connection
                    continue
                for ev in batch:
                    cursor = ev.id
                    if ev.type == "done":
                        record = await store.get(request_id)
                        assert record is not None
                        view = RequestView.from_record(record)
                        yield _sse(ev.id, "done", view.model_dump(mode="json"))
                        return
                    yield _sse(ev.id, ev.type, ev.data)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", response_model=None)
    async def readyz() -> JSONResponse:
        if not await store.ping():
            return JSONResponse({"status": "unavailable", "reason": "store"}, status_code=503)
        if await store.queue_depth() >= settings.max_queue_depth:
            return JSONResponse({"status": "shedding", "reason": "queue_full"}, status_code=503)
        return JSONResponse({"status": "ready"})

    app.state.store = store
    app.state.registry = registry
    app.state.settings = settings
    return app
