"""Redis implementations of the request store and worker registry.

Every mutation of a request is ONE Lua script. Redis runs a script as a single indivisible step,
so this gives us what the in-memory store got from its lock: the (state, attempt) fence, the
admission depth check and the enqueue happen atomically, with no window for another client to
interleave. (ADR-0003)

Keys, with `{p}` the configured prefix:

    {p}:req:{id}           hash    the request record, source of truth for state
    {p}:events:{id}        stream  event log, entry ids are 1-0, 2-0, ... so they double as SSE ids
    {p}:stream:{priority}  stream  work queue, one per priority, one consumer group
    {p}:queued             string  count of requests in QUEUED, kept in step by the scripts
    {p}:idem:{key}         string  "payload-hash|request-id", expires after the retention period
    {p}:worker:{id}        string  JSON worker info with a TTL: the heartbeat lease

Timestamps come from Redis TIME, not from the caller, so timings stay consistent across hosts.
"""

import contextlib
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any, cast

import redis.asyncio as aioredis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisError, ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError
from ulid import ULID

from inference_platform.models import (
    ALLOWED_TRANSITIONS,
    CompletionRequest,
    Event,
    Priority,
    RequestRecord,
    Result,
    State,
)
from inference_platform.priority import ORDER, PriorityPicker
from inference_platform.registry import WorkerInfo, WorkerStatus
from inference_platform.retry import RetryDecision
from inference_platform.store import (
    CancelOutcome,
    Claim,
    DeadLetter,
    FailOutcome,
    IdempotencyConflict,
    Orphan,
    QueueFull,
    RecoverOutcome,
    StoreUnavailable,
)

GROUP = "workers"
CLAIM_BLOCK_MS = 1000
# Must stay below the client socket timeout, or a quiet blocking read looks like a dead server.
MAX_WAIT_SECONDS = 25.0
SOCKET_TIMEOUT = 30.0

_COMMON = """
local TERMINAL = {SUCCEEDED = true, FAILED = true, CANCELLED = true}

local function now()
  local t = redis.call('TIME')
  return t[1] .. '.' .. string.format('%06d', tonumber(t[2]))
end

-- Every script receives the same eight keys, in this order, starting at offset `o`.
local function ctx_from(keys, o)
  return {req = keys[o], events = keys[o + 1], counter = keys[o + 2], retry = keys[o + 3],
          dlq = keys[o + 4],
          streams = {high = keys[o + 5], normal = keys[o + 6], low = keys[o + 7]}}
end

local function emit(events, typ, data)
  local n = redis.call('XLEN', events) + 1
  redis.call('XADD', events, n .. '-0', 't', typ, 'd', cjson.encode(data))
end

-- Apply a transition the caller has already validated. Mirrors InMemoryRequestStore._apply.
local function apply(ctx, id, new_state, result, err, retention)
  local cur = redis.call('HMGET', ctx.req, 'state', 'attempt', 'priority')
  local from_state, attempt, priority = cur[1], tonumber(cur[2]), cur[3]
  local ts = now()
  if new_state == 'RUNNING' then
    redis.call('HSET', ctx.req, 'started_at', ts, 'token_count', 0)
    redis.call('HDEL', ctx.req, 'first_token_at')
    if attempt > 1 then emit(ctx.events, 'reset', {attempt = attempt}) end
  elseif from_state == 'RETRY_WAIT' and new_state == 'QUEUED' then
    attempt = attempt + 1
    redis.call('HSET', ctx.req, 'attempt', attempt)
    redis.call('XADD', ctx.streams[priority], '*', 'id', id, 'attempt', attempt)
  end
  if from_state == 'RETRY_WAIT' then redis.call('ZREM', ctx.retry, id) end
  if from_state == 'QUEUED' then redis.call('DECR', ctx.counter) end
  if new_state == 'QUEUED' then redis.call('INCR', ctx.counter) end
  redis.call('HSET', ctx.req, 'state', new_state)
  if TERMINAL[new_state] then
    redis.call('HSET', ctx.req, 'finished_at', ts)
    if result ~= '' then redis.call('HSET', ctx.req, 'result', result) end
    if err ~= '' then redis.call('HSET', ctx.req, 'error', err) end
  end
  emit(ctx.events, 'state', {state = new_state, attempt = attempt})
  if TERMINAL[new_state] then
    emit(ctx.events, 'done', {state = new_state})
    redis.call('EXPIRE', ctx.req, retention)
    redis.call('EXPIRE', ctx.events, retention)
  end
end

-- A RUNNING request's attempt failed: schedule a retry, fail it, or dead-letter it.
-- delay >= 0 means retry after that many seconds. dead_letter == '1' means attempts ran out.
local function fail(ctx, id, err, delay, dead_letter, retention)
  if delay >= 0 then
    redis.call('HSET', ctx.req, 'last_error', err)
    apply(ctx, id, 'RETRY_WAIT', '', '', retention)
    redis.call('ZADD', ctx.retry, tonumber(now()) + delay, id)
    return 'retry_scheduled'
  end
  apply(ctx, id, 'FAILED', '', err, retention)
  if dead_letter == '1' then
    local attempt = redis.call('HGET', ctx.req, 'attempt')
    redis.call('XADD', ctx.dlq, 'MAXLEN', '~', 10000, '*',
      'id', id, 'attempt', attempt, 'error', err)
    return 'dead_lettered'
  end
  return 'failed'
end
"""

# KEYS: idem, then the eight shared keys.
# ARGV: has_idem, idem_hash, max_depth, id, payload, priority, retention, prefix
_CREATE = (
    _COMMON
    + """
local has_idem, idem_hash, max_depth, id, payload, priority, retention, prefix =
  ARGV[1], ARGV[2], tonumber(ARGV[3]), ARGV[4], ARGV[5], ARGV[6], tonumber(ARGV[7]), ARGV[8]
local ctx = ctx_from(KEYS, 2)

if has_idem == '1' then
  local v = redis.call('GET', KEYS[1])
  if v then
    local sep = string.find(v, '|', 1, true)
    local known_hash, known_id = string.sub(v, 1, sep - 1), string.sub(v, sep + 1)
    local existing = redis.call('HGETALL', prefix .. ':req:' .. known_id)
    if #existing > 0 then
      if known_hash ~= idem_hash then return {'conflict'} end
      return {'existing', unpack(existing)}
    end
  end
end

local depth = tonumber(redis.call('GET', ctx.counter) or '0')
if depth >= max_depth then return {'full'} end

redis.call('HSET', ctx.req, 'id', id, 'state', 'QUEUED', 'attempt', 1, 'request', payload,
  'priority', priority, 'created_at', now(), 'token_count', 0)
redis.call('XADD', ctx.streams[priority], '*', 'id', id, 'attempt', 1)
redis.call('INCR', ctx.counter)
emit(ctx.events, 'state', {state = 'QUEUED', attempt = 1})
if has_idem == '1' then
  redis.call('SET', KEYS[1], idem_hash .. '|' .. id, 'EX', retention)
end
return {'created', unpack(redis.call('HGETALL', ctx.req))}
"""
)

# KEYS: the eight shared keys.
# ARGV: expected_state, expected_attempt, new_state, allowed_csv, result, error, retention, id
_TRANSITION = (
    _COMMON
    + """
local ctx = ctx_from(KEYS, 1)
local cur = redis.call('HMGET', ctx.req, 'state', 'attempt')
if not cur[1] then return {'miss'} end
if cur[1] ~= ARGV[1] or tonumber(cur[2]) ~= tonumber(ARGV[2]) then return {'fenced'} end
local legal = false
for s in string.gmatch(ARGV[4], '[^,]+') do
  if s == ARGV[3] then legal = true end
end
if not legal then return {'illegal'} end
apply(ctx, ARGV[8], ARGV[3], ARGV[5], ARGV[6], tonumber(ARGV[7]))
return {'ok', unpack(redis.call('HGETALL', ctx.req))}
"""
)

# KEYS: req, events    ARGV: attempt, text
_APPEND_TOKEN = (
    _COMMON
    + """
local cur = redis.call('HMGET', KEYS[1], 'state', 'attempt', 'token_count', 'first_token_at')
if cur[1] ~= 'RUNNING' or tonumber(cur[2]) ~= tonumber(ARGV[1]) then return 0 end
local idx = tonumber(cur[3])
redis.call('HSET', KEYS[1], 'token_count', idx + 1)
if not cur[4] then redis.call('HSET', KEYS[1], 'first_token_at', now()) end
emit(KEYS[2], 'token', {index = idx, text = ARGV[2]})
return 1
"""
)

# KEYS: the eight shared keys.    ARGV: retention, id
_CANCEL = (
    _COMMON
    + """
local ctx = ctx_from(KEYS, 1)
local cur = redis.call('HMGET', ctx.req, 'state')
if not cur[1] then return 'not_found' end
if TERMINAL[cur[1]] then return 'terminal' end
apply(ctx, ARGV[2], 'CANCELLED', '', '', tonumber(ARGV[1]))
return 'cancelled'
"""
)

# KEYS: the eight shared keys.    ARGV: attempt, error, delay, dead_letter, retention, id
_FAIL = (
    _COMMON
    + """
local ctx = ctx_from(KEYS, 1)
local cur = redis.call('HMGET', ctx.req, 'state', 'attempt')
if cur[1] ~= 'RUNNING' or tonumber(cur[2]) ~= tonumber(ARGV[1]) then return 'fenced' end
return fail(ctx, ARGV[6], ARGV[2], tonumber(ARGV[3]), ARGV[4], tonumber(ARGV[5]))
"""
)

# KEYS: retry, counter, stream_high, stream_normal, stream_low    ARGV: limit, prefix, retention
# Each due request gets its own key set, derived from the prefix.
_PROMOTE = (
    _COMMON
    + """
local limit, prefix, retention = tonumber(ARGV[1]), ARGV[2], tonumber(ARGV[3])
local due = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', tonumber(now()), 'LIMIT', 0, limit)
local promoted = 0
for _, id in ipairs(due) do
  local ctx = {req = prefix .. ':req:' .. id, events = prefix .. ':events:' .. id,
               counter = KEYS[2], retry = KEYS[1], dlq = '',
               streams = {high = KEYS[3], normal = KEYS[4], low = KEYS[5]}}
  if redis.call('HGET', ctx.req, 'state') == 'RETRY_WAIT' then
    apply(ctx, id, 'QUEUED', '', '', retention)
    promoted = promoted + 1
  else
    redis.call('ZREM', KEYS[1], id)  -- cancelled or expired while waiting
  end
end
return promoted
"""
)

# KEYS: the eight shared keys.
# ARGV: lane, entry_id, group, claim_attempt, error, delay, dead_letter, retention, id
_RECOVER = (
    _COMMON
    + """
local ctx = ctx_from(KEYS, 1)
local lane, entry_id, group = ARGV[1], ARGV[2], ARGV[3]
local stream = ctx.streams[lane]
-- Whoever acknowledges the entry owns the recovery. A second scheduler replica gets 0 here.
if redis.call('XACK', stream, group, entry_id) == 0 then return 'already_handled' end
redis.call('XDEL', stream, entry_id)

local cur = redis.call('HMGET', ctx.req, 'state', 'attempt')
if not cur[1] or tonumber(cur[2]) ~= tonumber(ARGV[4]) then return 'dropped' end
if cur[1] == 'QUEUED' then
  -- The worker died after claiming but before starting. Same attempt, fresh queue entry.
  redis.call('XADD', stream, '*', 'id', ARGV[9], 'attempt', ARGV[4])
  return 'requeued'
end
if cur[1] == 'RUNNING' then
  return fail(ctx, ARGV[9], ARGV[5], tonumber(ARGV[6]), ARGV[7], tonumber(ARGV[8]))
end
return 'dropped'
"""
)


@contextlib.contextmanager
def _translate_errors() -> Iterator[None]:
    """Connection-level failures become StoreUnavailable. Logic errors are left alone."""
    try:
        yield
    except (RedisConnectionError, RedisTimeoutError, OSError) as exc:
        raise StoreUnavailable(str(exc)) from exc


def _ts(value: str | None) -> datetime | None:
    return datetime.fromtimestamp(float(value), UTC) if value else None


def _record(flat: list[str]) -> RequestRecord:
    f = dict(zip(flat[::2], flat[1::2], strict=True))
    return RequestRecord(
        id=f["id"],
        state=State(f["state"]),
        attempt=int(f["attempt"]),
        request=CompletionRequest.model_validate_json(f["request"]),
        created_at=_ts(f["created_at"]) or datetime.now(UTC),
        started_at=_ts(f.get("started_at")),
        first_token_at=_ts(f.get("first_token_at")),
        finished_at=_ts(f.get("finished_at")),
        token_count=int(f.get("token_count", 0)),
        result=Result.model_validate_json(f["result"]) if f.get("result") else None,
        error=f.get("error") or None,
        last_error=f.get("last_error") or None,
    )


class RedisRequestStore:
    def __init__(
        self,
        url: str,
        *,
        prefix: str = "ip",
        retention_seconds: int = 3600,
        client: "aioredis.Redis | None" = None,
    ) -> None:
        self._r: aioredis.Redis = client or aioredis.Redis.from_url(
            url,
            decode_responses=True,
            socket_timeout=SOCKET_TIMEOUT,
            socket_connect_timeout=5,
            health_check_interval=15,
        )
        self._p = prefix
        self._retention = retention_seconds
        self._picker = PriorityPicker()
        self._ready = False
        self._create = self._r.register_script(_CREATE)
        self._transition = self._r.register_script(_TRANSITION)
        self._append = self._r.register_script(_APPEND_TOKEN)
        self._cancel = self._r.register_script(_CANCEL)
        self._fail = self._r.register_script(_FAIL)
        self._promote = self._r.register_script(_PROMOTE)
        self._recover = self._r.register_script(_RECOVER)

    @property
    def client(self) -> "aioredis.Redis":
        return self._r

    @property
    def prefix(self) -> str:
        return self._p

    # --- key helpers -----------------------------------------------------------------------

    def _req(self, rid: str) -> str:
        return f"{self._p}:req:{rid}"

    def _events(self, rid: str) -> str:
        return f"{self._p}:events:{rid}"

    def _stream(self, priority: Priority) -> str:
        return f"{self._p}:stream:{priority.value}"

    @property
    def _counter(self) -> str:
        return f"{self._p}:queued"

    @property
    def _retry_key(self) -> str:
        return f"{self._p}:retry:due"

    @property
    def _dlq_key(self) -> str:
        return f"{self._p}:dlq"

    def _stream_keys(self) -> list[str]:
        return [self._stream(p) for p in ORDER]

    def _keys(self, rid: str) -> list[str]:
        """The eight keys every script receives, in the order the scripts expect."""
        return [
            self._req(rid),
            self._events(rid),
            self._counter,
            self._retry_key,
            self._dlq_key,
            *self._stream_keys(),
        ]

    async def _ensure_groups(self) -> None:
        if self._ready:
            return
        for priority in ORDER:
            try:
                # id="0" so entries added before the group existed are still delivered.
                await self._r.xgroup_create(self._stream(priority), GROUP, id="0", mkstream=True)
            except ResponseError as exc:
                if "BUSYGROUP" not in str(exc):
                    raise
        self._ready = True

    # --- RequestStore ----------------------------------------------------------------------

    async def create(
        self,
        request: CompletionRequest,
        idempotency_key: str | None,
        payload_hash: str,
        max_queue_depth: int,
    ) -> tuple[RequestRecord, bool]:
        rid = f"req_{ULID()}"
        with _translate_errors():
            await self._ensure_groups()
            out = await self._create(
                keys=[f"{self._p}:idem:{idempotency_key or '-'}", *self._keys(rid)],
                args=[
                    "1" if idempotency_key is not None else "0",
                    payload_hash,
                    max_queue_depth,
                    rid,
                    request.model_dump_json(),
                    request.priority.value,
                    self._retention,
                    self._p,
                ],
            )
        kind = out[0]
        if kind == "conflict":
            raise IdempotencyConflict(idempotency_key)
        if kind == "full":
            raise QueueFull
        return _record([str(x) for x in out[1:]]), kind == "created"

    async def get(self, request_id: str) -> RequestRecord | None:
        with _translate_errors():
            flat = await self._r.hgetall(self._req(request_id))
        if not flat:
            return None
        return _record([str(x) for kv in flat.items() for x in kv])

    async def transition(
        self,
        request_id: str,
        *,
        expected_state: State,
        expected_attempt: int,
        new_state: State,
        result: Result | None = None,
        error: str | None = None,
    ) -> RequestRecord | None:
        allowed = ",".join(s.value for s in ALLOWED_TRANSITIONS[expected_state])
        with _translate_errors():
            out = await self._transition(
                keys=self._keys(request_id),
                args=[
                    expected_state.value,
                    expected_attempt,
                    new_state.value,
                    allowed,
                    result.model_dump_json() if result else "",
                    error or "",
                    self._retention,
                    request_id,
                ],
            )
        if out[0] in ("miss", "fenced"):
            return None
        if out[0] == "illegal":
            raise ValueError(f"illegal transition {expected_state} -> {new_state}")
        return _record([str(x) for x in out[1:]])

    async def append_token(self, request_id: str, attempt: int, text: str) -> bool:
        with _translate_errors():
            ok = await self._append(
                keys=[self._req(request_id), self._events(request_id)], args=[attempt, text]
            )
        return bool(ok)

    async def cancel(self, request_id: str) -> CancelOutcome:
        with _translate_errors():
            out = await self._cancel(
                keys=self._keys(request_id),
                args=[self._retention, request_id],
            )
        return {
            "cancelled": CancelOutcome.CANCELLED,
            "terminal": CancelOutcome.ALREADY_TERMINAL,
        }.get(out, CancelOutcome.NOT_FOUND)

    async def events_after(self, request_id: str, after: int, wait_seconds: float) -> list[Event]:
        key, cursor = self._events(request_id), f"{after}-0"
        with _translate_errors():
            if wait_seconds > 0:
                block = max(1, int(min(wait_seconds, MAX_WAIT_SECONDS) * 1000))
                res = cast(Any, await self._r.xread({key: cursor}, count=100, block=block))
            else:
                res = cast(Any, await self._r.xread({key: cursor}, count=100))
        events: list[Event] = []
        for _, entries in res or []:
            for entry_id, fields in entries:
                events.append(
                    Event(int(entry_id.split("-")[0]), fields["t"], json.loads(fields["d"]))
                )
        return events

    async def claim_next(self, worker_id: str) -> Claim:
        """XREADGROUP: the entry becomes pending for `worker_id` until `ack`.

        Lanes are tried in weighted order without blocking. Only when all are empty do we block,
        briefly, on all of them at once.
        """
        with _translate_errors():
            await self._ensure_groups()
            while True:
                for priority in self._picker.next_order():
                    claim = await self._read(worker_id, [priority], block=None)
                    if claim:
                        return claim
                claim = await self._read(worker_id, list(ORDER), block=CLAIM_BLOCK_MS)
                if claim:
                    return claim

    async def _read(self, worker_id: str, lanes: list[Priority], block: int | None) -> Claim | None:
        streams: dict[Any, Any] = {self._stream(p): ">" for p in lanes}
        try:
            res = cast(
                Any,
                await self._r.xreadgroup(GROUP, worker_id, streams, count=1, block=block),
            )
        except ResponseError as exc:
            if "NOGROUP" not in str(exc):
                raise
            # Redis lost the stream (restart without persistence, or a flush). Recreate and retry.
            self._ready = False
            await self._ensure_groups()
            return None
        for stream, entries in res or []:
            for entry_id, fields in entries:
                lane = stream.rsplit(":", 1)[1]
                return Claim(
                    request_id=fields["id"],
                    attempt=int(fields.get("attempt", 1)),
                    token=f"{lane}|{entry_id}",
                )
        return None

    async def ack(self, claim: Claim) -> None:
        lane, entry_id = claim.token.split("|", 1)
        stream = f"{self._p}:stream:{lane}"
        with _translate_errors():
            async with self._r.pipeline(transaction=True) as pipe:
                # XACK removes it from the pending list, XDEL from the stream, so the stream
                # holds only unfinished work and cannot grow without bound.
                pipe.xack(stream, GROUP, entry_id)
                pipe.xdel(stream, entry_id)
                await pipe.execute()

    async def fail_attempt(
        self, request_id: str, attempt: int, error: str, decision: RetryDecision
    ) -> FailOutcome:
        with _translate_errors():
            out = await self._fail(
                keys=self._keys(request_id),
                args=[
                    attempt,
                    error,
                    -1 if decision.delay is None else decision.delay,
                    "1" if decision.dead_letter else "0",
                    self._retention,
                    request_id,
                ],
            )
        return FailOutcome(out)

    async def promote_due(self, limit: int = 100) -> int:
        with _translate_errors():
            return int(
                await self._promote(
                    keys=[self._retry_key, self._counter, *self._stream_keys()],
                    args=[limit, self._p, self._retention],
                )
            )

    async def pending_claims(self, min_idle_seconds: float, limit: int = 100) -> list[Orphan]:
        found: list[Orphan] = []
        with _translate_errors():
            await self._ensure_groups()
            for priority in ORDER:
                stream = self._stream(priority)
                rows = cast(
                    Any,
                    await self._r.xpending_range(
                        stream,
                        GROUP,
                        min="-",
                        max="+",
                        count=limit,
                        idle=int(min_idle_seconds * 1000),
                    ),
                )
                for row in rows:
                    entry_id = row["message_id"]
                    entries = cast(Any, await self._r.xrange(stream, entry_id, entry_id))
                    if not entries:
                        # Deleted from the stream but still pending: nothing to recover.
                        await self._r.xack(stream, GROUP, entry_id)
                        continue
                    fields = entries[0][1]
                    found.append(
                        Orphan(
                            claim=Claim(
                                request_id=fields["id"],
                                attempt=int(fields.get("attempt", 1)),
                                token=f"{priority.value}|{entry_id}",
                            ),
                            owner=row["consumer"],
                            idle_seconds=row["time_since_delivered"] / 1000,
                        )
                    )
        return sorted(found, key=lambda o: -o.idle_seconds)[:limit]

    async def recover(self, orphan: Orphan, error: str, decision: RetryDecision) -> RecoverOutcome:
        lane, entry_id = orphan.claim.token.split("|", 1)
        rid = orphan.claim.request_id
        with _translate_errors():
            out = await self._recover(
                keys=self._keys(rid),
                args=[
                    lane,
                    entry_id,
                    GROUP,
                    orphan.claim.attempt,
                    error,
                    -1 if decision.delay is None else decision.delay,
                    "1" if decision.dead_letter else "0",
                    self._retention,
                    rid,
                ],
            )
        return RecoverOutcome(out)

    async def dead_letters(self, limit: int = 100) -> list[DeadLetter]:
        with _translate_errors():
            rows = cast(Any, await self._r.xrevrange(self._dlq_key, count=limit))
        return [DeadLetter(f["id"], int(f["attempt"]), f["error"]) for _, f in rows]

    async def retry_depth(self) -> int:
        with _translate_errors():
            return int(await self._r.zcard(self._retry_key))

    async def queue_depth(self) -> int:
        with _translate_errors():
            return max(0, int(await self._r.get(self._counter) or 0))

    async def ping(self) -> bool:
        try:
            return bool(await self._r.ping())
        except (RedisError, OSError):
            return False

    async def aclose(self) -> None:
        await self._r.aclose()


class RedisWorkerRegistry:
    """A worker's entry is a key with a TTL. Each heartbeat rewrites it, so a worker that dies
    simply stops renewing and the key expires, with no one needing to notice."""

    def __init__(self, client: "aioredis.Redis", prefix: str = "ip") -> None:
        self._r = client
        self._p = prefix

    def _key(self, worker_id: str) -> str:
        return f"{self._p}:worker:{worker_id}"

    async def heartbeat(self, info: WorkerInfo, ttl: float) -> None:
        payload = json.dumps(
            {
                "worker_id": info.worker_id,
                "backend": info.backend,
                "status": info.status.value,
                "capacity": info.capacity,
                "in_flight": info.in_flight,
                "healthy": info.healthy,
            }
        )
        with _translate_errors():
            await self._r.set(self._key(info.worker_id), payload, px=max(1, int(ttl * 1000)))

    async def deregister(self, worker_id: str) -> None:
        with _translate_errors():
            await self._r.delete(self._key(worker_id))

    async def alive(self) -> list[WorkerInfo]:
        with _translate_errors():
            keys = [k async for k in self._r.scan_iter(match=f"{self._p}:worker:*")]
            values = await self._r.mget(keys) if keys else []
        out: list[WorkerInfo] = []
        for raw in values:
            if raw is None:  # expired between SCAN and MGET
                continue
            d = json.loads(raw)
            out.append(
                WorkerInfo(
                    worker_id=d["worker_id"],
                    backend=d["backend"],
                    status=WorkerStatus(d["status"]),
                    capacity=d["capacity"],
                    in_flight=d["in_flight"],
                    healthy=d["healthy"],
                )
            )
        return sorted(out, key=lambda i: i.worker_id)
