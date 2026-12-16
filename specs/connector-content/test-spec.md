# CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Proving test | Expected observation |
|---|---|---|---|
| T-001 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R001` | `tests/test_default_content_surfaces.py`, `tests/test_ontology_one_schema.py` | The listings include the packaged skills, ontology and prompts. |
| T-002 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R001` | `tests/test_semantic_core_mappings.py`, `tests/test_ontology_one_schema.py` | The approved connector classes reach their shared core parents and every ontology/shape resource is served with exact packaged bytes. |
| T-003 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R002` | connector ontology certification | Connector ontology certification passes. |
| T-004 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R007` | `tests/test_repo_video_source.py::test_the_video_source_shape_is_valid` |
| T-005 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R007` | `tests/test_repo_video_source.py::test_the_video_source_stays_inside_the_sentence_ceiling` |
| T-006 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R007` | `tests/test_repo_video_source.py::test_the_video_source_names_its_grounding` |
| T-007 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R007` | `tests/test_repo_video_source.py::test_the_video_source_holds_no_private_content` |
| T-008 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R008` | `tests/test_repo_video_source.py::test_the_scene_content_digest_matches_the_sources` |
| T-009 | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R008` | `tests/test_repo_video_source.py::test_the_readme_links_the_video_by_release_asset_url` |

## Rows awaiting bound tests
- `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R003`: planned proof `tests/test_access_contracts.py::test_pod_container_image_contracts`. Expected: The ttl parses into four contracts and the three new ones name list_pods, list_containers and list_images with key and class set.. Refusal: A contract missing ac:keyField or ac:classIri, or naming an unregistered operation, fails certification..
- `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R004`: planned proof `tests/test_sandbox_provision_served.py::test_sandbox_provision_passes_conformance`. Expected: sandbox_provision creates a container on a disposable runtime and run_sandbox_conformance reports every check passed.. Refusal: A provision request with an unknown image or without confirmation is refused and no container is created..
- `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R005`: planned proof `tests/test_desktop_served.py::test_desktop_tools_pass_conformance`. Expected: desktop_click, desktop_type and desktop_verify act on the sandbox container and run_desktop_conformance passes.. Refusal: A call when no gui-sandbox container is running returns a typed not-found error and executes nothing..

## Row test entries

- `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R007`: `tests/test_repo_video_source.py::test_the_video_source_shape_is_valid` (with the ceiling, grounding and privacy tests beside it): the committed source validates against its shape, stays inside the sentence ceiling, names the document each sentence echoes, and holds no private content.
- `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R008`: `tests/test_repo_video_source.py::test_the_scene_content_digest_matches_the_sources` (with the release-asset embed test beside it): the recorded scene content digest matches the committed scene sources, and the README links the video by release asset URL.

- `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R006`: `tests/test_surface_aggregator.py::test_the_served_surface_is_byte_identical` (planned): the served surface reads byte-identical through the declaration module alone and through the aggregator's reachable modules.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R006` | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R006` (a malformed aggregator re-export refuses at the reader, naming the module and the line). | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R006` (the reader follows the aggregator's in-package imports; without the reachable modules it reads nothing rather than a partial surface). | n/a: the audit reads the package offline and holds no shared state. | n/a: the audit reads every reachable module in one run and reports all gaps at once. | n/a: the read is deterministic over the package content. | n/a: the read sets no limit and walks the package only. | n/a: the audit reads the package and holds no credentials. | n/a: the re-export is a module shape inside the package; a rollback restores the single-module declaration file. |
| `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R007` | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R007` (an empty sentence or a broken palette color refuses, named by the bound test) | n/a: the bound test reads no external service | n/a: one test process reads the files | n/a: validation refuses before any upload | n/a: the suite reruns identically | n/a: the suite bounds the run | n/a: the test reads the checkout only | n/a: no state persists between releases |
| `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R008` | `CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R008` (a stale digest refuses before any upload) | n/a: the README holds a plain release URL | n/a: one release cuts per version | n/a: a missing asset fails the release procedure | n/a: cutting the release is idempotent | n/a: the release procedure bounds the run | n/a: only the owner cuts a release | n/a: a removed release fails the embed check |
