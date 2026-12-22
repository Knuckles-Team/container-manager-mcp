# CONN-CONTAINER-MANAGER-MCP — Research

This file covers the worker join (`CONN-CONTAINER-MANAGER-MCP-R038`). The external facts were read on 2026-12-21.

## Grounding

- CONN-CONTAINER-MANAGER-MCP-R038.1: `docker_swarm_join` exists (container_manager_mcp/container_manager.py:1849) and takes the token as a plain parameter.
- CONN-CONTAINER-MANAGER-MCP-R038.1: a Kubernetes bootstrap token is a Secret of the type `bootstrap.kubernetes.io/token` in `kube-system` with a 6-character id, a 16-character secret and an end time (Kubernetes reference, "Authenticating with Bootstrap Tokens").
- CONN-CONTAINER-MANAGER-MCP-R038.1: the cluster distribution accepts bootstrap tokens for agents and not for servers. An agent that joined keeps its access after the token ended (distribution decision record "Support kubeadm-style Bootstrap Token Secrets").
- CONN-CONTAINER-MANAGER-MCP-R038.2: a rotation of the Swarm join token stops new joins with the old token and does not touch nodes that joined (container engine reference, "swarm join-token").
- CONN-CONTAINER-MANAGER-MCP-R038.3: `drain_node` names each pod that did not leave (CONN-CONTAINER-MANAGER-MCP-R028.3). `remove_node` with `force` removes the node also after an incomplete or failed drain (container_manager_mcp/k8s/cluster_nodes.py:268).
- CONN-CONTAINER-MANAGER-MCP-R038.4: one table gives every served tool its effect (CONN-CONTAINER-MANAGER-MCP-R028).

## Assumptions

- A-1: A bootstrap Secret that is written through the cluster API works like one that the distribution's own command writes. Status: decided D-2. Decision: the command writes the same Secret type; the test of CONN-CONTAINER-MANAGER-MCP-R038.5 proves it on a disposable cluster.
- A-2: The secret store makes the value. Status: resolved-by-fact `CONN-OPENBAO-MCP-DATA-PLATFORM-OPERATIONS-R001.2`. Decision: the connector resolves a reference and writes no secret to the store.

## Decisions

- D-1: Workers only. A control-plane join needs the permanent server token, which gives full rights over the cluster, so a person does it.
- D-2: The credential ends after 15 minutes by itself, also when nobody closes the join.
- D-3: The leave has no `force`. A person confirms the names of the pods that are lost, so nobody accepts a loss that was not shown.

## Gap sweep

- crud: CONN-CONTAINER-MANAGER-MCP-R038.1, CONN-CONTAINER-MANAGER-MCP-R038.3.
- consumers: CONN-CONTAINER-MANAGER-MCP-R038.4.
- config: CONN-CONTAINER-MANAGER-MCP-R038.1 (`K8S_JOIN_SERVER`, `K8S_JOIN_GROUP`).
- docs: n/a: the packaged skill lists the actions from the served tool.
- observability: CONN-CONTAINER-MANAGER-MCP-R038.2, CONN-CONTAINER-MANAGER-MCP-R038.3 (each answer names what is left).
- security-privacy: CONN-CONTAINER-MANAGER-MCP-R038.1, CONN-CONTAINER-MANAGER-MCP-R038.2, CONN-CONTAINER-MANAGER-MCP-R038.4.
- performance: CONN-CONTAINER-MANAGER-MCP-R038.2, CONN-CONTAINER-MANAGER-MCP-R038.3 (time limits).
- deploy: CONN-CONTAINER-MANAGER-MCP-R038.5.
- non-goals: n/a: the join of a control-plane node and the installation of the agent package are not part of this family.

## Contradictions

- same-repo: C-1: `remove_node` with `force` removes a node that still holds pods, and a leave must not. Resolution: CONN-CONTAINER-MANAGER-MCP-R038.3 has its own confirmation and never uses that parameter.
- cross-repo-index: none found with the row index of 2026-12-21.
- constitution: none found.
- ecosystem-boundaries: none found; the host connector starts the agent on the host.

## Alternatives

- Return the join token to the caller. Rejected: the token would be in an answer, a plan and an audit record.
- Use `remove_node` with `force` for the leave. Rejected: it removes the node also when the drain failed, so a pod can be lost that nobody saw.
- Use the permanent agent token. Rejected: it does not end, and a change of it needs a restart of each server.

## Review

- Author: spec writer group hosts.
- Reviewer: independent review lane (spec-red-team), review before merge.
- R-1: A failed wait left the credential valid. Closed by: CONN-CONTAINER-MANAGER-MCP-R038.2

- Caller: the arbora triage loop calls `rollout_restart`, `rollout_status`, `rollout_undo` and `cronjob_rerun` as governed heal actions (`contracts/heal-provider.md:1`).
- Entry point: `container_manager_mcp/multi_context_manager.py` holds the pool of named contexts; a heal call is scoped to one context.
- Data store: none; the connector keeps the heal key and receipt digest as a workload annotation written in the same patch (`CONN-CONTAINER-MANAGER-MCP-R035`).
- Contract: `contracts/heal-provider.md:1` and `contracts/machine-observer.md:1`.
- Existing row: `CONN-CONTAINER-MANAGER-MCP-R030` to `CONN-CONTAINER-MANAGER-MCP-R036` (digest-guarded restart, status, undo, CronJob rerun, effect classes, idempotency).
- Cross-repo row: `SCION-CONNECTOR-CONTROL-R944` (approval proof port, lands with release 0.18.0).


- A-1: A workload is data-bearing when its template mounts a persistent volume claim or a host path. Status: decided D-1. Decision: refuse an unproven heal of such a workload (`CONN-CONTAINER-MANAGER-MCP-R033`); a workload that keeps state on another volume type is treated as stateless, and the row says so.
- A-2: A floating image tag can change between the check and the restart. Status: decided D-2. Decision: read the running digest of every pod and refuse a floating tag with `IMAGE_NOT_PINNED` (`CONN-CONTAINER-MANAGER-MCP-R030`).
- A-3: The effect classes of the SDK closed set are `read`, `write_safe` and `destructive`. Status: decided D-3. Decision: declare one class per action (`CONN-CONTAINER-MANAGER-MCP-R034`); the SDK source check stays an open item of the build.


- crud: CONN-CONTAINER-MANAGER-MCP-R030
- consumers: CONN-CONTAINER-MANAGER-MCP-R036
- config: n/a: the heal rows add no setting beyond the existing context pool
- docs: n/a: the packaged skills document the tools
- observability: CONN-CONTAINER-MANAGER-MCP-R035
- security-privacy: CONN-CONTAINER-MANAGER-MCP-R033
- performance: CONN-CONTAINER-MANAGER-MCP-R031
- deploy: n/a: the connector image carries the rows with no new service
- non-goals: CONN-CONTAINER-MANAGER-MCP-R033


- same-repo: none found against the earlier rows, which hold the context pool and the generic tools
- cross-repo-index: none found with `pipelines-hook spec-id-index`
- constitution: none found
- ecosystem-boundaries: none found; the connector owns the cluster calls, arbora owns the triage loop and medulla owns the playbooks


- Restart through a generic patch tool with no digest guard. Rejected: a floating tag or a changed image makes the restart a deploy.
- Let the caller declare data-bearing alone. Rejected: the connector refuses `DATA_BEARING_MISMATCH` when the caller says false and the template says true.
- Keep the key in connector memory. Rejected: a connector restart would forget it; the annotation survives.


- Author: the container-manager-mcp spec lane
- Reviewer: independent spec red-team, 2026-12-18
- R-1: C-B1 the guards were optional. Closed by: CONN-CONTAINER-MANAGER-MCP-R033
- R-2: C-B2 a floating tag could pass. Closed by: CONN-CONTAINER-MANAGER-MCP-R030
- R-3: C-B3 no provider for a rerun and no proof for an undo. Closed by: CONN-CONTAINER-MANAGER-MCP-R036
