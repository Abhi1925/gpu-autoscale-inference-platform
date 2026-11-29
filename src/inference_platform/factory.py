"""Builds the configured store and registry. Both share one Redis client when using Redis."""

from inference_platform.config import Settings
from inference_platform.redis_store import RedisRequestStore, RedisWorkerRegistry
from inference_platform.registry import InMemoryWorkerRegistry, WorkerRegistry
from inference_platform.store import InMemoryRequestStore, RequestStore


def build_store_and_registry(settings: Settings) -> tuple[RequestStore, WorkerRegistry]:
    if settings.store_backend == "redis":
        store = RedisRequestStore(
            settings.redis_url,
            prefix=settings.redis_prefix,
            retention_seconds=settings.retention_seconds,
        )
        return store, RedisWorkerRegistry(store.client, settings.redis_prefix)
    return InMemoryRequestStore(), InMemoryWorkerRegistry()
