# Failure scenarios

Each row becomes an automated test or a documented demo. "Phase" says when it is verified.

| # | Failure | Detection | Recovery | Guarantee | Phase |
|---|---|---|---|---|---|
| 1 | Worker crashes mid-request | Entry idle in PEL past the visibility timeout, heartbeat expired | Reclaim, bump attempt, retry with backoff | No lost request, late result from the dead worker is fenced out | 5 |
| 2 | Worker hangs (alive but stuck) | Per-attempt timeout, no token progress | Cancel attempt, retry on another worker | Same as above | 5 |
| 3 | Worker slow or degraded | Latency and error metrics, circuit breaker | Breaker opens, traffic shifts, half-open probes | Healthy workers keep serving | 5 |
| 4 | Duplicate delivery (reclaim races a slow worker) | Fenced transition mismatch | Loser drops its work | At most one committed result | 5 |
| 5 | Poison request (always fails) | Attempt count at the max | Move to `dlq`, state `FAILED` | Does not retry forever or block others | 4 |
| 6 | Client retries a submit | Idempotency key | Return the original request | No duplicate request | 4 |
| 7 | Traffic exceeds capacity | Queue depth and age over the limit | 503 with `Retry-After`, low priority shed first | Latency of admitted work stays bounded | 4 |
| 8 | Redis restarts | Gateway/worker connection errors | Gateway returns 503, workers reconnect with backoff, reconciler repairs state/stream drift | Admitted requests survive if persisted (AOF), residual loss window documented | 5 |
| 9 | Gateway crashes after enqueue, before replying | Client times out | Client retries with the same idempotency key | One request | 4 |
| 10 | Worker receives SIGTERM | Signal handler | Stop pulling, drain, hand back leftovers | No lost request | 5 |
| 11 | Client disconnects mid-stream | SSE connection closed | Request continues. Client resumes with `Last-Event-ID` or cancels | Result not lost | 2 |
| 12 | Scale to zero, then a request arrives | Queue depth above zero with no workers | Autoscaler starts a worker, request waits through the cold start | Request waits, not dropped. Admission accounts for cold start | 6 |
| 13 | Control-plane replica dies | Peers continue the loops | Idempotent reclaim and retry, no leader election | No gap in recovery | 5 |

## Known residual risks

- **Redis persistence window.** With AOF `everysec`, up to about a second of acknowledged writes
  can be lost on a Redis crash. We document it and do not claim to eliminate it.
- **Side effects are not transactional.** A duplicate attempt wastes compute and may stream tokens
  twice. The `reset` event handles the client view.
