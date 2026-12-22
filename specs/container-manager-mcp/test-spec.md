# CONN-CONTAINER-MANAGER-MCP — Test specification

Governing spec: [spec.md](spec.md).

| Requirement | Level | Proving test |
|---|---|---|
| `CONN-CONTAINER-MANAGER-MCP-R001` | Unit | `tests/test_call_context.py` rows R001.1 to R001.5 pass. |
| `CONN-CONTAINER-MANAGER-MCP-R001.1` | Unit | `tests/test_call_context.py::test_generic_tools_advertise_context` must pass. |
| `CONN-CONTAINER-MANAGER-MCP-R001.2` | Unit | `tests/test_call_context.py::test_context_argument_selects_the_named_context` must pass. |
| `CONN-CONTAINER-MANAGER-MCP-R001.3` | Unit | `tests/test_call_context.py::test_without_context_the_default_manager_is_used` must pass. |
| `CONN-CONTAINER-MANAGER-MCP-R001.4` | Integration | `tests/test_call_context.py::test_context_argument_selects_the_named_context` must reach those call sites. |
| `CONN-CONTAINER-MANAGER-MCP-R001.5` | Integration | `tests/test_call_context.py::test_context_argument_selects_the_named_context` must pass. |
| `CONN-CONTAINER-MANAGER-MCP-R002` | Integration | `tests/test_access_contracts.py::test_served_deployment_access_contract_matches_fixture` checks a synthetic provider through MCP. |
| `CONN-CONTAINER-MANAGER-MCP-R003` | Integration | `tests/test_inventory_hosts.py::test_docker_host_preserves_only_configured_user` checks both SSH authority forms; `tests/test_served_actor_binding.py` proves host listing and refusal per transport. |
| `CONN-CONTAINER-MANAGER-MCP-R004` | Unit | `tests/test_inventory_hosts.py::test_tunnel_inventory_env_selects_the_shared_inventory` proves `$TUNNEL_INVENTORY` wins over the XDG default for listing and resolution. |
| `CONN-CONTAINER-MANAGER-MCP-R006` | Unit | `tests/test_windows_portability.py::test_docker_default_endpoint_is_named_pipe_on_windows` and `tests/test_windows_portability.py::test_cluster_dump_on_windows_branch` prove the Windows branches by monkeypatching. |
| `CONN-CONTAINER-MANAGER-MCP-R007` | Integration | `tests/test_destructive_confirmation_transports.py` calls a destructive action through real stdio, HTTP and JWT HTTP clients, with and without elicitation. |
| `CONN-CONTAINER-MANAGER-MCP-R009` | Unit | `tests/test_k8s_management.py::test_pods_and_events_list_every_namespace` |
| `CONN-CONTAINER-MANAGER-MCP-R010` | Unit | `tests/test_k8s_management.py::test_secret_values_are_redacted_unless_revealed` |
| `CONN-CONTAINER-MANAGER-MCP-R011` | Unit | `tests/test_k8s_management.py::test_rollout_undo_restores_the_previous_replicaset_template` |
| `CONN-CONTAINER-MANAGER-MCP-R012` | Unit | `tests/test_k8s_management.py::test_force_sync_recreates_the_target_when_asked` |
| `CONN-CONTAINER-MANAGER-MCP-R026` | Unit | `tests/test_container_manager_mcp_pull_reference.py::test_image_reference` |
| `CONN-CONTAINER-MANAGER-MCP-R013` | Unit | `tests/test_k8s_management.py::test_diff_reports_drift_paths_and_absent_objects` |
| `CONN-CONTAINER-MANAGER-MCP-R014` | Unit | `tests/test_k8s_management.py::test_apply_manifest_server_side_applies_each_document` |
| `CONN-CONTAINER-MANAGER-MCP-R014` | Unit | `tests/test_k8s_management.py::test_a_dry_run_apply_says_nothing_was_applied` |
| `CONN-CONTAINER-MANAGER-MCP-R015` | Unit | `tests/test_k8s_management.py::test_served_surface_has_the_management_tools_prompts_skills_and_ontology` |
| `CONN-CONTAINER-MANAGER-MCP-R016` | Unit | `tests/test_k8s_management.py::test_contracts_name_served_tools_prompts_and_skills_and_roll_up_to_core` |
| `CONN-CONTAINER-MANAGER-MCP-R017` | Unit | `tests/test_k8s_management.py::test_deployment_describe_scale_and_pod_logs_take_a_namespace` |
| `CONN-CONTAINER-MANAGER-MCP-R018` | Unit | `tests/test_k8s_management.py::test_context_pool_is_built_once_per_process` |
| `CONN-CONTAINER-MANAGER-MCP-R019` | Unit | `tests/test_inventory_hosts.py::test_docker_host_passes_the_inventory_identity_file` |
| `CONN-CONTAINER-MANAGER-MCP-R020` | Unit | `tests/test_inventory_hosts.py::test_docker_host_passes_the_inventory_proxy_command` |
| `CONN-CONTAINER-MANAGER-MCP-R021` | Unit | `tests/test_compose_remote.py::test_compose_up_sets_docker_host_for_a_remote_manager` |
| `CONN-CONTAINER-MANAGER-MCP-R022` | Unit | `tests/test_inventory_hosts.py::test_cm_list_hosts_text_names_the_resolved_inventory_path` |
| `CONN-CONTAINER-MANAGER-MCP-R023` | Unit | `tests/test_doctor_rbac.py::test_role_manifests_contain_no_wildcard_and_the_doctor_reports_reachable_groups` |
| `CONN-CONTAINER-MANAGER-MCP-R024` | Unit | `tests/test_multi_context_manager.py::test_context_verifies_the_tls_server_name_and_fails_closed` |

The tests run against the production server object. They need no vendor requests.

## Rows awaiting bound tests
- `CONN-CONTAINER-MANAGER-MCP-R005`: proof `tests/test_access_contracts.py::test_served_deployment_access_contract_matches_fixture`; the test carries the row's `spec` marker when it lands.
- `CONN-CONTAINER-MANAGER-MCP-R008`: proof `tests/test_access_contracts.py::test_deployment_contract_matches_served_fixture`; the test carries the row's `spec` marker when it lands.

## Machine roll-up proofs

- `CONN-CONTAINER-MANAGER-MCP-R025`: `tests/test_cluster_membership.py::test_served_membership_actions_return_the_probe_schema` (planned; the owning change adds the test)
- `CONN-CONTAINER-MANAGER-MCP-R025.1`: `tests/test_machine_rollup.py::test_node_classes_roll_up_to_machine_and_ingest_emits_observes_links` (planned; the owning change adds the test)
- `CONN-CONTAINER-MANAGER-MCP-R025.2`: `tests/test_cluster_membership.py::test_membership_payload_matches_the_probe_schema` (planned; the owning change adds the test)
- `CONN-CONTAINER-MANAGER-MCP-R025.3`: `tests/test_cluster_membership.py::test_both_tools_accept_the_membership_action` (planned; the owning change adds the test)
- `CONN-CONTAINER-MANAGER-MCP-R025.4`: `tests/test_cluster_membership.py::test_served_membership_actions_return_the_probe_schema` (planned; the owning change adds the test)

## Row test entries

- `CONN-CONTAINER-MANAGER-MCP-R027`: `tests/test_dependency_repin.py::test_lock_records_the_released_versions` (planned; the re-pin change adds the test): the committed lock resolves the released tunnel-manager and records medulla 3.3.6 or later, and `uv lock --upgrade` resolves without source changes.
- `CONN-CONTAINER-MANAGER-MCP-R028.1`: `tests/test_tool_effects.py::test_closed_output_models_drop_fields_outside_the_allowlist`: feeds every closed model a fake upstream payload carrying an extra field whose value is minted at run time with `secrets.token_hex(16)`, and observes the exact allowlisted fields come back, the extra field is dropped, and no served field is named secret/token/password/key/credential.
- `CONN-CONTAINER-MANAGER-MCP-R028.2`: `tests/test_tool_effects.py::test_value_bearing_tools_are_declared_destructive`: observes k8s_create_service_account_token and k8s_delete_service_account_token (and docker_stop_container) are served destructive_hint True with read_only_hint False and carry their explicit `destructive_operation` declaration.
- `CONN-CONTAINER-MANAGER-MCP-R028.3`: `tests/test_node_drain.py::test_a_drain_evicts_and_waits_until_the_pods_are_gone`: a fake cluster records each eviction with its grace period, and the answer is `drained` only after the pods are gone. The other tests of the file cover budgets, `force`, local data, API errors and the callers.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-CONTAINER-MANAGER-MCP-R014` | `CONN-CONTAINER-MANAGER-MCP-R014` (every document needs apiVersion and kind; all are checked before the first request) | `CONN-CONTAINER-MANAGER-MCP-R014` (a kind the API server does not serve raises, nothing is reported applied) | `CONN-CONTAINER-MANAGER-MCP-R014` (the API server owns the field conflicts; `force_conflicts=false` lets it refuse) | `CONN-CONTAINER-MANAGER-MCP-R014` (a document that fails raises; the documents before it stay applied, and a repeat applies all again) | `CONN-CONTAINER-MANAGER-MCP-R014` (server-side apply is idempotent; a dry run stores nothing) | n/a: the Kubernetes client's own timeout applies | `CONN-CONTAINER-MANAGER-MCP-R014` (the caller's kubeconfig credential authorizes each request) | n/a: `applied` keeps its name and type; only its value in a dry run changes |
| `CONN-CONTAINER-MANAGER-MCP-R027` | n/a: the re-lock validates the declared ranges before it changes the lock | n/a: the trigger release on PyPI is the dependency; until it lands the row refuses the re-pin | n/a: the re-lock is a single build-time pass; no runtime state | `CONN-CONTAINER-MANAGER-MCP-R027` (a lock that does not resolve is never committed; the pass is all-or-nothing and the suite must stay green) | `CONN-CONTAINER-MANAGER-MCP-R027` (the re-lock is deterministic: same indexes, same result) | n/a: no runtime limit; the re-lock budget is set by the resolver, not the served surface | n/a: the lock is build-time state; upstream auth stays with the existing handling | `CONN-CONTAINER-MANAGER-MCP-R027` (a later release supersedes the trigger: the row re-proves against the next released tunnel-manager) |
| `CONN-CONTAINER-MANAGER-MCP-R028.1` | n/a: `from_upstream` picks allowlisted keys and never fails on upstream shape; a malformed row validates to the fixed fields | n/a: the models are in-process pydantic/TypedDict views; no external dependency | n/a: the pick is a pure function of the response; no shared state | `CONN-CONTAINER-MANAGER-MCP-R028.1` (a manager method that raises still raises; the wrapper never turns a failure into a partial model) | n/a: reads are retried by the client; the pick is deterministic | n/a: no runtime limit; the list length stays the upstream length | `CONN-CONTAINER-MANAGER-MCP-R028.1` (the model drops every field outside the allowlist, so a response that gained a credential field cannot leak through the tool) | n/a: the schema is served, not stored; a revert returns the prior open shape |
| `CONN-CONTAINER-MANAGER-MCP-R028.2` | n/a: the declaration is a served annotation; invalid input fails in the body as before | n/a: no external dependency | n/a: the declaration is fixed at import time | `CONN-CONTAINER-MANAGER-MCP-R028.2` (a table-destructive tool served without its declaration fails the build closed; no partial surface is served) | `CONN-CONTAINER-MANAGER-MCP-R028.2` (the SDK guard refuses an unconfirmed call before the manager is reached; a confirmed retry behaves as the operation) | n/a: no runtime limit | `CONN-CONTAINER-MANAGER-MCP-R028.2` (the value-bearing token tools are served destructive; an unconfirmed caller is refused by the SDK guard) | n/a: reverting a declaration fails the enumeration test and the effect check |
| `CONN-CONTAINER-MANAGER-MCP-R028.3` | `CONN-CONTAINER-MANAGER-MCP-R028.3` (a negative grace period is refused before the node is cordoned) | n/a: the eviction API is part of every supported cluster | `CONN-CONTAINER-MANAGER-MCP-R028.3` (the node is read again after each pass, so a pod that left or arrived is seen) | `CONN-CONTAINER-MANAGER-MCP-R028.3` (each pod that did not leave is named with a reason; the node stays cordoned) | `CONN-CONTAINER-MANAGER-MCP-R028.3` (a second drain continues with the pods that are left) | `CONN-CONTAINER-MANAGER-MCP-R028.3` (blocked evictions and terminating pods are waited for until `timeout_seconds`) | `CONN-CONTAINER-MANAGER-MCP-R028.3` (a refused eviction is reported as failed) | n/a: no stored state |
