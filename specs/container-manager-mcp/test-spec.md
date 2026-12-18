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
- `CONN-CONTAINER-MANAGER-MCP-R030`: `tests/test_rollout_heal.py::test_restart_receipt_keeps_the_digest` (planned; the owning change adds the test): The restart refuses a changed or floating image and returns the digest, revision and pod uids before and after.
- `CONN-CONTAINER-MANAGER-MCP-R031`: `tests/test_rollout_heal.py::test_status_returns_verify_facts_and_times_out` (planned; the owning change adds the test): The call returns the verify facts and times out at 120 seconds at most.
- `CONN-CONTAINER-MANAGER-MCP-R032`: `tests/test_rollout_heal.py::test_undo_refuses_an_unknown_revision_and_needs_proof` (planned; the owning change adds the test): The undo refuses an absent revision and a call without an approval proof.
- `CONN-CONTAINER-MANAGER-MCP-R033`: `tests/test_rollout_heal.py::test_heal_scope_and_data_bearing_guard_without_case_id` (planned; the owning change adds the test): A restart without a case id of a data-bearing workload refuses; a mismatched declaration refuses; a wide name refuses.
- `CONN-CONTAINER-MANAGER-MCP-R034`: `tests/test_rollout_heal.py::test_rollout_actions_declare_effect_classes` (planned; the owning change adds the test): Each action carries read, write_safe or destructive and no other class.
- `CONN-CONTAINER-MANAGER-MCP-R035`: `tests/test_rollout_heal.py::test_retry_with_same_key_returns_first_receipt_after_restart` (planned; the owning change adds the test): A repeat key returns the stored receipt after a simulated connector restart; a new attempt number acts.
- `CONN-CONTAINER-MANAGER-MCP-R036`: `tests/test_rollout_heal.py::test_cronjob_rerun_is_idempotent_and_refuses_a_running_job` (planned; the owning change adds the test): One failure yields one Job; a running or succeeded CronJob refuses.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-CONTAINER-MANAGER-MCP-R027` | n/a: the re-lock validates the declared ranges before it changes the lock | n/a: the trigger release on PyPI is the dependency; until it lands the row refuses the re-pin | n/a: the re-lock is a single build-time pass; no runtime state | `CONN-CONTAINER-MANAGER-MCP-R027` (a lock that does not resolve is never committed; the pass is all-or-nothing and the suite must stay green) | `CONN-CONTAINER-MANAGER-MCP-R027` (the re-lock is deterministic: same indexes, same result) | n/a: no runtime limit; the re-lock budget is set by the resolver, not the served surface | n/a: the lock is build-time state; upstream auth stays with the existing handling | `CONN-CONTAINER-MANAGER-MCP-R027` (a later release supersedes the trigger: the row re-proves against the next released tunnel-manager) |
| `CONN-CONTAINER-MANAGER-MCP-R030` | `CONN-CONTAINER-MANAGER-MCP-R030` (IMAGE_DIGEST_CHANGED, IMAGE_NOT_PINNED, INVALID_ARGUMENT) | n/a: a cluster API outage refuses the call before any patch | `CONN-CONTAINER-MANAGER-MCP-R035` (the key annotation is written in the same patch) | `CONN-CONTAINER-MANAGER-MCP-R030` (the receipt states the state reached) | `CONN-CONTAINER-MANAGER-MCP-R035` | `CONN-CONTAINER-MANAGER-MCP-R031` (bounded wait) | `CONN-CONTAINER-MANAGER-MCP-R033` | `CONN-CONTAINER-MANAGER-MCP-R032` |
| `CONN-CONTAINER-MANAGER-MCP-R031` | `CONN-CONTAINER-MANAGER-MCP-R031` (INVALID_ARGUMENT for a negative or over-limit wait) | n/a: a cluster API outage refuses the call | n/a: a read; a concurrent restart changes the facts and the next poll shows it | n/a: a read returns no partial state | n/a: a read is safe to repeat | `CONN-CONTAINER-MANAGER-MCP-R031` (ROLLOUT_TIMEOUT at 120 seconds) | n/a: a read; the caller needs only read scope | n/a: the facts dict adds fields and removes none |
| `CONN-CONTAINER-MANAGER-MCP-R032` | `CONN-CONTAINER-MANAGER-MCP-R032` (ROLLBACK_REVISION_UNKNOWN, INVALID_ARGUMENT) | n/a: a cluster API outage refuses the call | `CONN-CONTAINER-MANAGER-MCP-R035` | `CONN-CONTAINER-MANAGER-MCP-R030` (the receipt states the state reached) | `CONN-CONTAINER-MANAGER-MCP-R035` | `CONN-CONTAINER-MANAGER-MCP-R031` | `CONN-CONTAINER-MANAGER-MCP-R032` (APPROVAL_REQUIRED) | n/a: the undo is the rollback; a failed undo escalates in arbora |
| `CONN-CONTAINER-MANAGER-MCP-R033` | `CONN-CONTAINER-MANAGER-MCP-R033` (HEAL_SCOPE_TOO_BROAD) | `CONN-CONTAINER-MANAGER-MCP-R033` (the template read fails closed) | n/a: the guard reads the template once per call | n/a: the guard refuses before any patch | `CONN-CONTAINER-MANAGER-MCP-R035` | n/a: the guard makes no waiting call | `CONN-CONTAINER-MANAGER-MCP-R033` (APPROVAL_REQUIRED, DATA_BEARING_MISMATCH) | n/a: a new workload kind refuses until the guard lists it |
| `CONN-CONTAINER-MANAGER-MCP-R034` | n/a: the table is built at start; no caller input | n/a: the table has no dependency | n/a: a build-time table | n/a: a build-time table | n/a: a build-time table | n/a: no waiting call | `CONN-CONTAINER-MANAGER-MCP-R034` (the class decides the gate) | n/a: a renamed class fails the table test |
| `CONN-CONTAINER-MANAGER-MCP-R035` | `CONN-CONTAINER-MANAGER-MCP-R035` (IDEMPOTENCY_KEY_CONFLICT) | n/a: a cluster API outage refuses the call | `CONN-CONTAINER-MANAGER-MCP-R035` (the annotation patch is atomic) | `CONN-CONTAINER-MANAGER-MCP-R035` (a replayed failed receipt returns without acting) | `CONN-CONTAINER-MANAGER-MCP-R035` | `CONN-CONTAINER-MANAGER-MCP-R031` | `CONN-CONTAINER-MANAGER-MCP-R033` | n/a: an older workload without the annotation acts once and writes it |
| `CONN-CONTAINER-MANAGER-MCP-R036` | `CONN-CONTAINER-MANAGER-MCP-R036` (INVALID_ARGUMENT) | n/a: a cluster API outage refuses the call | `CONN-CONTAINER-MANAGER-MCP-R036` (CRONJOB_RUNNING; a deterministic Job name makes a concurrent create return the first) | `CONN-CONTAINER-MANAGER-MCP-R036` (the returned Job name states the state reached) | `CONN-CONTAINER-MANAGER-MCP-R036` (the Job name derives from the key) | `CONN-CONTAINER-MANAGER-MCP-R031` | `CONN-CONTAINER-MANAGER-MCP-R033` | n/a: a new CronJob API version refuses until mapped |
