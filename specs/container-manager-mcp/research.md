# CONN-CONTAINER-MANAGER-MCP — Research

## Grounding

- Caller: the arbora triage loop calls `rollout_restart`, `rollout_status`, `rollout_undo` and `cronjob_rerun` as governed heal actions (`contracts/heal-provider.md:1`).
- Entry point: `container_manager_mcp/multi_context_manager.py` holds the pool of named contexts; a heal call is scoped to one context.
- Data store: none; the connector keeps the heal key and receipt digest as a workload annotation written in the same patch (`CONN-CONTAINER-MANAGER-MCP-R035`).
- Contract: `contracts/heal-provider.md:1` and `contracts/machine-observer.md:1`.
- Existing row: `CONN-CONTAINER-MANAGER-MCP-R030` to `CONN-CONTAINER-MANAGER-MCP-R036` (digest-guarded restart, status, undo, CronJob rerun, effect classes, idempotency).
- Cross-repo row: `SCION-CONNECTOR-CONTROL-R944` (approval proof port, on a parked branch of the SDK repository).

## Assumptions

- A-1: A workload is data-bearing when its template mounts a persistent volume claim or a host path. Status: decided D-1. Decision: refuse an unproven heal of such a workload (`CONN-CONTAINER-MANAGER-MCP-R033`); a workload that keeps state on another volume type is treated as stateless, and the row says so.
- A-2: A floating image tag can change between the check and the restart. Status: decided D-2. Decision: read the running digest of every pod and refuse a floating tag with `IMAGE_NOT_PINNED` (`CONN-CONTAINER-MANAGER-MCP-R030`).
- A-3: The effect classes of the SDK closed set are `read`, `write_safe` and `destructive`. Status: decided D-3. Decision: declare one class per action (`CONN-CONTAINER-MANAGER-MCP-R034`); the SDK source check stays an open item of the build.

## Gap sweep

- crud: CONN-CONTAINER-MANAGER-MCP-R030
- consumers: CONN-CONTAINER-MANAGER-MCP-R036
- config: n/a: the heal rows add no setting beyond the existing context pool
- docs: n/a: the packaged skills document the tools
- observability: CONN-CONTAINER-MANAGER-MCP-R035
- security-privacy: CONN-CONTAINER-MANAGER-MCP-R033
- performance: CONN-CONTAINER-MANAGER-MCP-R031
- deploy: n/a: the connector image carries the rows with no new service
- non-goals: CONN-CONTAINER-MANAGER-MCP-R033

## Contradictions

- same-repo: none found against the earlier rows, which hold the context pool and the generic tools
- cross-repo-index: none found with `pipelines-hook spec-id-index`
- constitution: none found
- ecosystem-boundaries: none found; the connector owns the cluster calls, arbora owns the triage loop and medulla owns the playbooks

## Alternatives

- Restart through a generic patch tool with no digest guard. Rejected: a floating tag or a changed image makes the restart a deploy.
- Let the caller declare data-bearing alone. Rejected: the connector refuses `DATA_BEARING_MISMATCH` when the caller says false and the template says true.
- Keep the key in connector memory. Rejected: a connector restart would forget it; the annotation survives.

## Review

- Author: the container-manager-mcp spec lane
- Reviewer: independent spec red-team, 2026-12-18
- R-1: C-B1 the guards were optional. Closed by: CONN-CONTAINER-MANAGER-MCP-R033
- R-2: C-B2 a floating tag could pass. Closed by: CONN-CONTAINER-MANAGER-MCP-R030
- R-3: C-B3 no provider for a rerun and no proof for an undo. Closed by: CONN-CONTAINER-MANAGER-MCP-R036
