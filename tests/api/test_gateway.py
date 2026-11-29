import asyncio
import json
from typing import Any

import httpx

from tests.api.conftest import BODY


async def wait_for_state(client: httpx.AsyncClient, rid: str, state: str) -> dict[str, Any]:
    for _ in range(200):
        data = (await client.get(f"/v1/requests/{rid}")).json()
        if data["state"] == state:
            return dict(data)
        await asyncio.sleep(0.01)
    raise AssertionError(f"{rid} never reached {state}, last: {data}")


def parse_sse(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in text.strip().split("\n\n"):
        if block.startswith(":"):
            continue
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append(
            {"id": int(fields["id"]), "event": fields["event"], "data": json.loads(fields["data"])}
        )
    return events


# --- submit & validation -----------------------------------------------------------------------


async def test_submit_returns_202_and_id(client):
    r = await client.post("/v1/completions", json=BODY)
    assert r.status_code == 202
    body = r.json()
    assert body["id"].startswith("req_") and body["state"] == "QUEUED" and body["attempt"] == 1


async def test_request_runs_to_completion(client):
    rid = (await client.post("/v1/completions", json=BODY)).json()["id"]
    done = await wait_for_state(client, rid, "SUCCEEDED")
    assert done["result"]["tokens"] == 4
    assert done["timings"]["total_ms"] is not None and done["timings"]["ttft_ms"] is not None


async def test_validation_errors_use_the_error_shape_and_do_not_echo_the_prompt(client):
    secret = "my-secret-prompt"
    r = await client.post(
        "/v1/completions", json={"model": "sim-small", "prompt": secret, "max_tokens": 0}
    )
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "invalid_request" and "max_tokens" in err["message"]
    assert err["request_id"] == r.headers["x-request-id"]
    assert secret not in r.text


async def test_unknown_model_rejected(client):
    r = await client.post("/v1/completions", json={**BODY, "model": "gpt-9000"})
    assert r.status_code == 422 and "unknown model" in r.json()["error"]["message"]


async def test_extra_fields_rejected(client):
    r = await client.post("/v1/completions", json={**BODY, "temperature": 2})
    assert r.status_code == 422


async def test_oversized_prompt_rejected(client):
    r = await client.post("/v1/completions", json={**BODY, "prompt": "x" * 8001})
    assert r.status_code == 422


# --- request ids -------------------------------------------------------------------------------


async def test_request_id_generated_and_echoed(client):
    r = await client.get("/healthz")
    assert r.headers["x-request-id"]


async def test_valid_caller_request_id_is_kept(client):
    r = await client.get("/healthz", headers={"X-Request-ID": "trace-abc_123"})
    assert r.headers["x-request-id"] == "trace-abc_123"


async def test_unsafe_caller_request_id_is_replaced(client):
    r = await client.get("/healthz", headers={"X-Request-ID": "bad id with spaces"})
    assert r.headers["x-request-id"] != "bad id with spaces"


async def test_unhandled_error_is_generic_500_with_request_id(idle_client):
    app = idle_client._transport.app

    @app.get("/boom")
    async def boom():
        raise RuntimeError("database password is hunter2")

    r = await idle_client.get("/boom")
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    assert "hunter2" not in r.text
    assert r.headers["x-request-id"]


async def test_unknown_route_uses_error_shape(client):
    r = await client.get("/nope")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


# --- idempotency -------------------------------------------------------------------------------


async def test_idempotent_resubmit_returns_200_and_same_id(client):
    h = {"Idempotency-Key": "abc"}
    first = await client.post("/v1/completions", json=BODY, headers=h)
    second = await client.post("/v1/completions", json=BODY, headers=h)
    assert (first.status_code, second.status_code) == (202, 200)
    assert first.json()["id"] == second.json()["id"]


async def test_idempotency_key_reuse_with_different_body_is_409(client):
    h = {"Idempotency-Key": "abc"}
    await client.post("/v1/completions", json=BODY, headers=h)
    r = await client.post("/v1/completions", json={**BODY, "prompt": "different"}, headers=h)
    assert r.status_code == 409 and r.json()["error"]["code"] == "idempotency_conflict"


async def test_idempotency_ignores_json_key_order(client):
    h = {"Idempotency-Key": "order"}
    a = await client.post(
        "/v1/completions",
        content=json.dumps(BODY),
        headers={**h, "content-type": "application/json"},
    )
    reordered = dict(reversed(list(BODY.items())))
    b = await client.post(
        "/v1/completions",
        content=json.dumps(reordered),
        headers={**h, "content-type": "application/json"},
    )
    assert b.status_code == 200 and a.json()["id"] == b.json()["id"]


# --- load shedding -----------------------------------------------------------------------------


async def test_full_queue_sheds_with_503_and_retry_after(idle_client):
    for _ in range(2):
        assert (await idle_client.post("/v1/completions", json=BODY)).status_code == 202
    r = await idle_client.post("/v1/completions", json=BODY)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "overloaded" and r.headers["retry-after"] == "5"


async def test_idempotent_retry_is_not_shed_when_queue_is_full(idle_client):
    h = {"Idempotency-Key": "k"}
    first = await idle_client.post("/v1/completions", json=BODY, headers=h)
    await idle_client.post("/v1/completions", json=BODY)  # fills the queue (limit 2)
    again = await idle_client.post("/v1/completions", json=BODY, headers=h)
    assert again.status_code == 200 and again.json()["id"] == first.json()["id"]


async def test_readyz_reports_shedding(idle_client):
    assert (await idle_client.get("/readyz")).status_code == 200
    for _ in range(2):
        await idle_client.post("/v1/completions", json=BODY)
    r = await idle_client.get("/readyz")
    assert r.status_code == 503 and r.json()["status"] == "shedding"
    assert (await idle_client.get("/healthz")).status_code == 200  # liveness unaffected


# --- read & cancel -----------------------------------------------------------------------------


async def test_read_unknown_request_is_404(client):
    r = await client.get("/v1/requests/req_missing")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


async def test_view_never_exposes_the_prompt(client):
    rid = (await client.post("/v1/completions", json={**BODY, "prompt": "classified"})).json()["id"]
    r = await client.get(f"/v1/requests/{rid}")
    assert "classified" not in r.text


async def test_cancel_queued_request(idle_client):
    rid = (await idle_client.post("/v1/completions", json=BODY)).json()["id"]
    r = await idle_client.delete(f"/v1/requests/{rid}")
    assert r.status_code == 202 and r.json()["state"] == "CANCELLED"
    assert (await idle_client.get("/readyz")).status_code == 200  # cancelling freed queue space


async def test_cancel_finished_request_is_409(client):
    rid = (await client.post("/v1/completions", json=BODY)).json()["id"]
    await wait_for_state(client, rid, "SUCCEEDED")
    r = await client.delete(f"/v1/requests/{rid}")
    assert r.status_code == 409 and r.json()["error"]["code"] == "already_finished"


async def test_cancel_unknown_is_404(client):
    assert (await client.delete("/v1/requests/req_missing")).status_code == 404


# --- SSE ---------------------------------------------------------------------------------------


async def test_sse_streams_state_tokens_then_done(client):
    rid = (await client.post("/v1/completions", json=BODY)).json()["id"]
    r = await client.get(f"/v1/requests/{rid}/events")
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert [e["id"] for e in events] == list(range(1, len(events) + 1))
    assert events[0]["event"] == "state" and events[0]["data"]["state"] == "QUEUED"
    assert sum(e["event"] == "token" for e in events) == 4
    assert events[-1]["event"] == "done" and events[-1]["data"]["state"] == "SUCCEEDED"
    assert events[-1]["data"]["result"]["tokens"] == 4


async def test_sse_resumes_from_last_event_id(client):
    rid = (await client.post("/v1/completions", json=BODY)).json()["id"]
    full = parse_sse((await client.get(f"/v1/requests/{rid}/events")).text)
    resumed = parse_sse(
        (await client.get(f"/v1/requests/{rid}/events", headers={"Last-Event-ID": "3"})).text
    )
    assert [e["id"] for e in resumed] == [e["id"] for e in full if e["id"] > 3]


async def test_sse_on_cancelled_request_ends_with_done(idle_client):
    rid = (await idle_client.post("/v1/completions", json=BODY)).json()["id"]
    await idle_client.delete(f"/v1/requests/{rid}")
    events = parse_sse((await idle_client.get(f"/v1/requests/{rid}/events")).text)
    assert events[-1]["event"] == "done" and events[-1]["data"]["state"] == "CANCELLED"


async def test_sse_unknown_request_is_404(client):
    assert (await client.get("/v1/requests/req_missing/events")).status_code == 404


# --- storage outage ----------------------------------------------------------------------------


async def test_store_outage_is_503_never_a_false_202():
    """A 202 means durably stored. With Redis unreachable the gateway must refuse, so a client
    never holds an id for a request that was not saved."""
    from inference_platform.api.app import create_app
    from inference_platform.config import Settings
    from inference_platform.redis_store import RedisRequestStore

    dead = RedisRequestStore("redis://127.0.0.1:1/0")
    app = create_app(store=dead, settings=Settings())
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        r = await c.post("/v1/completions", json=BODY)
        assert r.status_code == 503 and r.json()["error"]["code"] == "unavailable"
        assert r.headers["retry-after"] == "5"
        assert (await c.get("/v1/requests/req_x")).status_code == 503
        assert (await c.get("/readyz")).status_code == 503
        assert (await c.get("/healthz")).status_code == 200  # process is fine, only storage is down
    await dead.aclose()
