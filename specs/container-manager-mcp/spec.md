# CONN-CONTAINER-MANAGER-MCP — Container manager call context

## Outcome

The generic `docker_*` and `k8s_*` tools must accept an optional `context` argument.
The argument names the context of the multi-context pool that runs the call.

## Scope and owner

The `container-manager-mcp` repository owns this behavior. The shared connector SDK owns the tool-surface mechanism.
The shared pipelines repository owns quality gates and delivery rendering.

Component: Connector integration
Part: conn.infra.container-manager-mcp — container-manager-mcp
References: [Connector SDK](https://github.com/Knuckles-Team/scion-sdk/blob/main/README.md)
Code: ../../container_manager_mcp/call_context.py ../../container_manager_mcp/mcp_server.py:1602 ../../container_manager_mcp/mcp_server.py:1634 ../../tests/test_call_context.py

## Non-goals

This specification grants no service access, credential creation, deployment, or approval exception.
The connector must not implement a graph engine, a policy authority, or a duplicate SDK runtime.

## Why a new spec

The search `git grep -n context -- specs` found no spec in this repository. The `specs/` tree holds only the template. No other repository owns this behavior.

## Requirements

See [requirements.md](requirements.md), [plan.md](plan.md), and [test-spec.md](test-spec.md).

## Scope and interfaces

In scope: the rows of [requirements.md](requirements.md). Out of scope: the SDK modules and the engine, which own the shared capabilities.

## User Scenarios & Testing

### User Story 1 - Container manager call context (Priority: P1)

The generic `docker_*` and `k8s_*` tools must accept an optional `context` argument.

**Acceptance Scenarios**:

1. **Given** the connector is configured, **When** the behaviour of row `CONN-CONTAINER-MANAGER-MCP-R001` (per-call context) is exercised, **Then** `tests/test_call_context.py` rows R001.1 to R001.5 pass.
2. **Given** the connector is configured, **When** the behaviour of row `CONN-CONTAINER-MANAGER-MCP-R002` (deployed workload access contract) is exercised, **Then** `tests/test_access_contracts.py` parses the contract and compares its fields with a controlled MCP tool response. Test: `tests/test_access_contracts.py::test_served_deployment_access_contract_matches_fixture`.
3. **Given** the connector is configured, **When** the behaviour of row `CONN-CONTAINER-MANAGER-MCP-R003` (inventory privacy) is exercised, **Then** `tests/test_inventory_hosts.py` covers configured and missing users and the generated SSH authority. `tests/test_served_actor_binding.py` serves the real connector in memory and over uvicorn with and without a JWT. Test: `tests/test_inventory_hosts.py::test_docker_host_preserves_only_configured_user`.

### Edge Cases

- If `CONN-CONTAINER-MANAGER-MCP-R001` is not met, its proving test fails: per-call context.
- If `CONN-CONTAINER-MANAGER-MCP-R002` is not met, its proving test fails: deployed workload access contract.
- If `CONN-CONTAINER-MANAGER-MCP-R003` is not met, its proving test fails: inventory privacy.

## Requirements

- **FR-001**: Per-call context. Rows: `CONN-CONTAINER-MANAGER-MCP-R001`.
- **FR-002**: Deployed workload access contract. Rows: `CONN-CONTAINER-MANAGER-MCP-R002`.
- **FR-003**: Inventory privacy. Rows: `CONN-CONTAINER-MANAGER-MCP-R003`.
- **FR-004**: Shared inventory path. Rows: `CONN-CONTAINER-MANAGER-MCP-R004`.
- **FR-005**: Workload recorded response. Rows: `CONN-CONTAINER-MANAGER-MCP-R005`.
- **FR-006**: k8s_list_services matches the declared Deployment contract. Rows: `CONN-CONTAINER-MANAGER-MCP-R008`.
- **FR-007**: Windows portability. Rows: `CONN-CONTAINER-MANAGER-MCP-R006`.
- **FR-008**: Destructive confirmation fails closed. Rows: `CONN-CONTAINER-MANAGER-MCP-R007`.
- **FR-009**: A partition report states what two stacks on one host share. Rows: `CONN-CONTAINER-MANAGER-MCP-R037`.
- **FR-010**: A worker joins with a credential for one join, and a node leaves only when it is drained. Rows: `CONN-CONTAINER-MANAGER-MCP-R038`, `CONN-CONTAINER-MANAGER-MCP-R038.1`, `CONN-CONTAINER-MANAGER-MCP-R038.2`, `CONN-CONTAINER-MANAGER-MCP-R038.3`, `CONN-CONTAINER-MANAGER-MCP-R038.4`, `CONN-CONTAINER-MANAGER-MCP-R038.5`.
- **FR-011**: Web routes on the Ingress do the work of a reverse proxy. Rows: `CONN-CONTAINER-MANAGER-MCP-R040`, `CONN-CONTAINER-MANAGER-MCP-R041`, `CONN-CONTAINER-MANAGER-MCP-R042`, `CONN-CONTAINER-MANAGER-MCP-R043`, `CONN-CONTAINER-MANAGER-MCP-R044`, `CONN-CONTAINER-MANAGER-MCP-R045`, `CONN-CONTAINER-MANAGER-MCP-R046`, `CONN-CONTAINER-MANAGER-MCP-R047`, `CONN-CONTAINER-MANAGER-MCP-R048`.

## Success Criteria

- **SC-001**: `tests/test_call_context.py` rows R001.1 to R001.5 pass. Rows: `CONN-CONTAINER-MANAGER-MCP-R001`.
- **SC-002**: `tests/test_access_contracts.py` parses the contract and compares its fields with a controlled MCP tool response. Rows: `CONN-CONTAINER-MANAGER-MCP-R002`.
- **SC-003**: `tests/test_inventory_hosts.py` covers configured and missing users and the generated SSH authority. `tests/test_served_actor_binding.py` serves the real connector in memory and over uvicorn with and without a JWT. Rows: `CONN-CONTAINER-MANAGER-MCP-R003`.
- **SC-004**: `tests/test_inventory_hosts.py::test_tunnel_inventory_env_selects_the_shared_inventory` passes with an empty XDG default and a populated `$TUNNEL_INVENTORY`. Rows: `CONN-CONTAINER-MANAGER-MCP-R004`.
- **SC-005**: `tests/test_access_contracts.py` reads the recorded response through the declared contract and compares the rows. Rows: `CONN-CONTAINER-MANAGER-MCP-R005`.
- **SC-006**: K8s_list_services matches the declared Deployment contract. Rows: `CONN-CONTAINER-MANAGER-MCP-R008`.
- **SC-007**: `tests/test_windows_portability.py` passes, and `.github/workflows/windows-ci.yml` runs the suite on `windows-latest`. Rows: `CONN-CONTAINER-MANAGER-MCP-R006`.
- **SC-008**: `tests/test_destructive_confirmation_transports.py` proves it over stdio, HTTP without auth and JWT HTTP. Rows: `CONN-CONTAINER-MANAGER-MCP-R007`.
- **SC-009**: `tests/test_partition_report.py` (planned) reports the shared ports, volumes, networks and names of overlapping stacks and none for disjoint ones. Rows: `CONN-CONTAINER-MANAGER-MCP-R037`.
- **SC-010**: 0 join credentials work after a close, and 0 nodes are removed with a left pod that no person named. Rows: `CONN-CONTAINER-MANAGER-MCP-R038.2`, `CONN-CONTAINER-MANAGER-MCP-R038.3`.
- **SC-011**: `tests/test_web_routes.py` passes: a served name is never published twice, no reply carries a client address or query string, and an import writes nothing. Rows: `CONN-CONTAINER-MANAGER-MCP-R040`, `CONN-CONTAINER-MANAGER-MCP-R041`, `CONN-CONTAINER-MANAGER-MCP-R042`, `CONN-CONTAINER-MANAGER-MCP-R043`, `CONN-CONTAINER-MANAGER-MCP-R044`, `CONN-CONTAINER-MANAGER-MCP-R045`, `CONN-CONTAINER-MANAGER-MCP-R046`, `CONN-CONTAINER-MANAGER-MCP-R047`, `CONN-CONTAINER-MANAGER-MCP-R048`.

## Assumptions

- The external system is reachable with operator-supplied credentials.
- The SDK and engine contracts the rows cite are at the floors declared in `pyproject.toml`.

## Traceability

| Label | Rows | Design section | Test ID | Evidence |
|---|---|---|---|---|
| FR-001 | `CONN-CONTAINER-MANAGER-MCP-R001` | [plan.md](plan.md) | T-001 | [test-spec.md](test-spec.md) |
| FR-002 | `CONN-CONTAINER-MANAGER-MCP-R002` | [plan.md](plan.md) | T-002 | [test-spec.md](test-spec.md) |
| FR-003 | `CONN-CONTAINER-MANAGER-MCP-R003` | [plan.md](plan.md) | T-003 | [test-spec.md](test-spec.md) |
| FR-004 | `CONN-CONTAINER-MANAGER-MCP-R004` | [plan.md](plan.md) | T-004 | [test-spec.md](test-spec.md) |
| FR-005 | `CONN-CONTAINER-MANAGER-MCP-R005` | [plan.md](plan.md) | T-005 | [test-spec.md](test-spec.md) |
| FR-006 | `CONN-CONTAINER-MANAGER-MCP-R008` | [plan.md](plan.md) | T-006 | [test-spec.md](test-spec.md) |
| FR-007 | `CONN-CONTAINER-MANAGER-MCP-R006` | [plan.md](plan.md) | T-007 | [test-spec.md](test-spec.md) |
| FR-008 | `CONN-CONTAINER-MANAGER-MCP-R007` | [plan.md](plan.md) | T-008 | [test-spec.md](test-spec.md) |
| FR-009 | `CONN-CONTAINER-MANAGER-MCP-R037` | [plan.md](plan.md) | T-009 | [test-spec.md](test-spec.md) |
| FR-010 | `CONN-CONTAINER-MANAGER-MCP-R038`, `CONN-CONTAINER-MANAGER-MCP-R038.1`, `CONN-CONTAINER-MANAGER-MCP-R038.2`, `CONN-CONTAINER-MANAGER-MCP-R038.3`, `CONN-CONTAINER-MANAGER-MCP-R038.4`, `CONN-CONTAINER-MANAGER-MCP-R038.5` | [plan.md](plan.md) | T-040 | [test-spec.md](test-spec.md) |
| FR-011 | `CONN-CONTAINER-MANAGER-MCP-R040`, `CONN-CONTAINER-MANAGER-MCP-R041`, `CONN-CONTAINER-MANAGER-MCP-R042`, `CONN-CONTAINER-MANAGER-MCP-R043`, `CONN-CONTAINER-MANAGER-MCP-R044`, `CONN-CONTAINER-MANAGER-MCP-R045`, `CONN-CONTAINER-MANAGER-MCP-R046`, `CONN-CONTAINER-MANAGER-MCP-R047`, `CONN-CONTAINER-MANAGER-MCP-R048` | [plan.md](plan.md) | T-041 | [test-spec.md](test-spec.md) |

## Overlap check

- `portainer-agent` works through a Portainer server and its users, stacks and access rules. This connector talks to the Docker, Podman or Kubernetes engine itself and needs no such server.
- `systems-manager` manages the operating system of a host, not the containers on it.
- Neither can carry these operations, so this connector stays separate.

## Cross-connector use cases

The container-manager-mcp connector's served record classes join with the classes other fleet connectors serve through the identities below. Each competency question joins a class this connector serves with a declared core class the fleet's queries read; the same joins are specified for the content spec in [connector-content/spec.md](../connector-content/spec.md).

### CQ-1 Which served container volume records do the fleet's storage container queries cover?

- Join keys: the served container volume identity to the storage container catalog it rolls up onto.
- OWL: :ContainerVolume rdfs:subClassOf core:StorageContainer.
- SHACL: every served container volume resolves to its declared core:StorageContainer parent.
- UQL: SELECT ?x WHERE { ?x a container:ContainerVolume }.

### CQ-2 Which served container network records do the fleet's resource group queries cover?

- Join keys: the served container network identity to the resource group catalog it rolls up onto.
- OWL: :ContainerNetwork rdfs:subClassOf core:ResourceGroup.
- SHACL: every served container network resolves to its declared core:ResourceGroup parent.
- UQL: SELECT ?x WHERE { ?x a container:ContainerNetwork }.

### CQ-3 Which served swarm node records do the fleet's infrastructure host queries cover?

- Join keys: the served swarm node identity to the infrastructure host catalog it rolls up onto.
- OWL: :SwarmNode rdfs:subClassOf core:InfrastructureHost.
- SHACL: every served swarm node resolves to its declared core:InfrastructureHost parent.
- UQL: SELECT ?x WHERE { ?x a container:SwarmNode }.
