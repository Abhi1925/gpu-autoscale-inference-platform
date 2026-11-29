# ADR-0004: Single package with platform directories, and a simulated node autoscaler

- Status: Accepted
- Date: 2026-11-28

## Context

The project is being shaped as a platform in the style of existing scale-to-zero inference stacks:
separate gateway, worker, scheduler and autoscaler services, plus deployment, monitoring, load
testing and benchmark archives. Two questions followed.

1. **Layout.** One shared Python package, or a package per service with its own `pyproject` and
   Dockerfile?
2. **Node scaling.** Real GPU node autoscaling (for example GKE Cluster Autoscaler with spot GPUs)
   costs money and cannot run on kind. Pod autoscaling alone hides half the scale-to-zero story.

## Decision

**Layout.** One package, `inference_platform`, with a separate entrypoint per service
(`python -m inference_platform.gateway`, `.worker`, `.scheduler`, `.autoscaler`). Platform
concerns live in top-level `deploy/`, `monitoring/`, `loadtest/`, `scripts/` and `docs/runs/`.
Each service still gets its own container image from the same source tree.

**Node autoscaler.** Add a `NodeAutoscaler` that models the second scaling layer in simulation:

- A worker that cannot be scheduled (no node capacity) marks the pool as pending.
- After a configurable provisioning delay a simulated node appears and admits workers.
- A node that has been empty for a configurable period is released.
- Every metric and log line from it carries `simulated="true"`.

It never calls a cloud API. Real node provisioning stays out of scope unless you explicitly
approve a paid cloud run.

## Consequences

Good:

- Models, store and contract tests are shared, so mypy and the test suite run once.
- Services still scale and deploy independently, because each has its own entrypoint and image.
- The pod-versus-node distinction can be demonstrated and tested at no cost.

Costs:

- Services share a dependency set, so the worker image carries FastAPI it does not need. We accept
  that for simplicity and can split extras later (`pip install .[worker]`).
- A simulated node layer proves the control logic and timing, not cloud behaviour. Provisioning
  delays are parameters, not measurements, and the docs must say so wherever a result is shown.
