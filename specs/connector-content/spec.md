# CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT — The connector serves its packaged content

Part: conn.infra.container-manager-mcp — container-manager-mcp

Owner: container-manager-mcp. Cross-repo IDs: `SCION-CONNECTOR-CONTROL-R071`, `SCION-CONNECTOR-CONTROL-R073`.

## Purpose and user stories

The `container-manager-mcp` server serves its packaged skills, prompts and ontology to any client, with no wiring of its own.

## Why a new spec

The specs of this repository were read; none owns this capability. This spec states it for this connector only.

## Scope and interfaces

In scope: the rows of [requirements.md](requirements.md). Out of scope: the SDK modules and the engine, which own the shared capabilities.

## User Scenarios & Testing

### User Story 1 - The connector serves its packaged content (Priority: P1)

The `container-manager-mcp` server serves its packaged skills, prompts and ontology to any client, with no wiring of its own.

**Acceptance Scenarios**:

1. **Given** the connector is configured, **When** the behaviour of row `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R001` (default content) is exercised, **Then** `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt. Test: `tests/test_default_content_surfaces.py::test_default_content_surfaces`.
2. **Given** the connector is configured, **When** the behaviour of row `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R002` (declare access contracts for the competency reads of container-manager-mcp) is exercised, **Then** declare access contracts for the competency reads of container-manager-mcp.
3. **Given** the connector is configured, **When** the behaviour of row `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R003` (add access contracts for pods, containers and images) is exercised, **Then** add access contracts for pods, containers and images.

### Edge Cases

- If `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R001` is not met, its proving test fails: default content.
- If `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R002` is not met, its proving test fails: declare access contracts for the competency reads of container-manager-mcp.
- If `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R003` is not met, its proving test fails: add access contracts for pods, containers and images.

## Requirements

- **FR-001**: Default content. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R001`.
- **FR-002**: Declare access contracts for the competency reads of container-manager-mcp. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R002`.
- **FR-003**: Add access contracts for pods, containers and images. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R003`.
- **FR-004**: Serve sandbox_provision from the container runtime. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R004`.
- **FR-005**: Serve desktop actions from the gui-sandbox container. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R005`.
- **FR-006**: Container manager operator agent. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R007`.
- **FR-007**: Platform observer agent. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R008`.
- **FR-008**: Platform reliability engineer agent. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R009`.
- **FR-009**: Kubernetes cluster operator agent. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R010`.
- **FR-010**: Platform reliability engineer agent. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R011`.

## Success Criteria

- **SC-001**: `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R001`.
- **SC-002**: Declare access contracts for the competency reads of container-manager-mcp. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R002`.
- **SC-003**: Add access contracts for pods, containers and images. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R003`.
- **SC-004**: Serve sandbox_provision from the container runtime. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R004`.
- **SC-005**: Serve desktop actions from the gui-sandbox container. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R005`.
- **SC-006**: The prompt `container-manager-mcp-operator` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R007`.
- **SC-007**: The prompt `container-manager-mcp-platform-observer` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R008`.
- **SC-008**: The prompt `container-manager-mcp-platform-reliability` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R009`.
- **SC-009**: The prompt `kubernetes-operator` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R010`.
- **SC-010**: The prompt `platform-reliability-engineer` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R011`.

## Assumptions

- The external system is reachable with operator-supplied credentials.
- The SDK and engine contracts the rows cite are at the floors declared in `pyproject.toml`.

## Traceability

| Label | Rows | Design section | Test ID | Evidence |
|---|---|---|---|---|
| FR-001 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R001` | [plan.md](plan.md) | T-001 | [test-spec.md](test-spec.md) |
| FR-002 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R002` | [plan.md](plan.md) | T-002 | [test-spec.md](test-spec.md) |
| FR-003 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R003` | [plan.md](plan.md) | T-003 | [test-spec.md](test-spec.md) |
| FR-004 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R004` | [plan.md](plan.md) | T-004 | [test-spec.md](test-spec.md) |
| FR-005 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R005` | [plan.md](plan.md) | T-005 | [test-spec.md](test-spec.md) |
| FR-006 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R007` | [plan.md](plan.md) | T-004 | [test-spec.md](test-spec.md) |
| FR-007 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R008` | [plan.md](plan.md) | T-005 | [test-spec.md](test-spec.md) |
| FR-008 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R009` | [plan.md](plan.md) | T-006 | [test-spec.md](test-spec.md) |
| FR-009 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R010` | [plan.md](plan.md) | T-007 | [test-spec.md](test-spec.md) |
| FR-010 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R011` | [plan.md](plan.md) | T-008 | [test-spec.md](test-spec.md) |

## Cross-connector use cases

The container-manager-mcp connector's served record classes join with the classes other fleet connectors serve through the identities below. Each competency question joins a class this connector serves with a declared core class the fleet's queries read.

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
