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
