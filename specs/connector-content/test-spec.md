# CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Proving test | Expected observation |
|---|---|---|---|
| T-001 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R001` | `tests/test_default_content_surfaces.py`, `tests/test_ontology_one_schema.py` | The listings include the packaged skills, ontology and prompts. |
| T-002 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R001` | `tests/test_semantic_core_mappings.py`, `tests/test_ontology_one_schema.py` | The approved connector classes reach their shared core parents and every ontology/shape resource is served with exact packaged bytes. |
| T-003 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R002` | connector ontology certification | Connector ontology certification passes. |
| T-004 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R007` | `tests/test_agent_rows.py` | The prompt `container-manager-mcp-operator` has exactly one row and the row names only tools the prompt holds. |
| T-005 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R008` | `tests/test_agent_rows.py` | The prompt `container-manager-mcp-platform-observer` has exactly one row and the row names only tools the prompt holds. |
| T-006 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R009` | `tests/test_agent_rows.py` | The prompt `container-manager-mcp-platform-reliability` has exactly one row and the row names only tools the prompt holds. |
| T-007 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R010` | `tests/test_agent_rows.py` | The prompt `kubernetes-operator` has exactly one row and the row names only tools the prompt holds. |
| T-008 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R011` | `tests/test_agent_rows.py` | The prompt `platform-reliability-engineer` has exactly one row and the row names only tools the prompt holds. |
| T-009 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R012` | `tests/test_connector_declaration.py::test_the_declaration_names_only_what_the_connector_serves` | Test: every named tool and parameter is served. |
| T-010 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R013` | `tests/test_first_generation_tools_removed.py` | The removed first-generation tools are not served, the surviving names are, and no prompt or contract names a removed tool. The previous release's tool names are each served, retired with a declared successor, or declared removed. |

## Rows awaiting bound tests
- `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R003`: planned proof `tests/test_access_contracts.py::test_pod_container_image_contracts`. Expected: The ttl parses into four contracts and the three new ones name list_pods, list_containers and list_images with key and class set.. Refusal: A contract missing ac:keyField or ac:classIri, or naming an unregistered operation, fails certification..
- `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R004`: planned proof `tests/test_sandbox_provision_served.py::test_sandbox_provision_passes_conformance`. Expected: sandbox_provision creates a container on a disposable runtime and run_sandbox_conformance reports every check passed.. Refusal: A provision request with an unknown image or without confirmation is refused and no container is created..
- `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R005`: planned proof `tests/test_desktop_served.py::test_desktop_tools_pass_conformance`. Expected: desktop_click, desktop_type and desktop_verify act on the sandbox container and run_desktop_conformance passes.. Refusal: A call when no gui-sandbox container is running returns a typed not-found error and executes nothing..

## Row test entries

- `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R006`: `tests/test_surface_aggregator.py::test_the_served_surface_is_byte_identical` (planned): the served surface reads byte-identical through the declaration module alone and through the aggregator's reachable modules.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R006` | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R006` (a malformed aggregator re-export refuses at the reader, naming the module and the line). | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R006` (the reader follows the aggregator's in-package imports; without the reachable modules it reads nothing rather than a partial surface). | n/a: the audit reads the package offline and holds no shared state. | n/a: the audit reads every reachable module in one run and reports all gaps at once. | n/a: the read is deterministic over the package content. | n/a: the read sets no limit and walks the package only. | n/a: the audit reads the package and holds no credentials. | n/a: the re-export is a module shape inside the package; a rollback restores the single-module declaration file. |
| `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R007` | n/a: the declaration is authored code | n/a: it needs only the SDK | n/a: read once at start | n/a: built whole | n/a: deterministic | n/a: bounded | n/a: it gates certification only | n/a: older SDKs never import the module |
| T-014 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R014` | `tests/test_tool_effects.py` | A served tool that states no effect fails the proving test; each declared destructive tool is served destructive. |
