# CONN-CONTAINER-MANAGER-MCP — Implementation tasks

Governing spec: [spec.md](spec.md). Design: [plan.md](plan.md). Rows: [requirements.md](requirements.md).

Each task line reads `- [ ] T001 [P] [US1] <ID>-R012.4 description`. Order is producer first.

- [x] T001 [US1] CONN-CONTAINER-MANAGER-MCP-R001 Per-call context.
- [x] T002 [US1] CONN-CONTAINER-MANAGER-MCP-R001.1 Advertised argument.
- [x] T003 [US1] CONN-CONTAINER-MANAGER-MCP-R001.2 Named context selects the manager.
- [x] T004 [US1] CONN-CONTAINER-MANAGER-MCP-R001.3 Default manager.
- [x] T005 [US1] CONN-CONTAINER-MANAGER-MCP-R001.4 Wiring.
- [x] T006 [US1] CONN-CONTAINER-MANAGER-MCP-R001.5 Hot-path proof.
- [x] T007 [US1] CONN-CONTAINER-MANAGER-MCP-R002 Deployed workload access contract.
- [x] T008 [US1] CONN-CONTAINER-MANAGER-MCP-R003 Inventory privacy.
- [x] T009 [US1] CONN-CONTAINER-MANAGER-MCP-R004 Shared inventory path.
- [ ] T010 [US1] CONN-CONTAINER-MANAGER-MCP-R005 Workload recorded response.
- [ ] T011 [US1] CONN-CONTAINER-MANAGER-MCP-R008 k8s_list_services matches the declared Deployment contract.
- [x] T012 [US1] CONN-CONTAINER-MANAGER-MCP-R006 Windows portability.
- [x] T013 [US1] CONN-CONTAINER-MANAGER-MCP-R007 Destructive confirmation fails closed.
- [x] T014 [US1] CONN-CONTAINER-MANAGER-MCP-R009 Cluster-wide reads.
- [x] T015 [US1] CONN-CONTAINER-MANAGER-MCP-R010 Secret values stay hidden by default.
- [x] T016 [US1] CONN-CONTAINER-MANAGER-MCP-R011 Rollouts behave like kubectl.
- [x] T017 [US1] CONN-CONTAINER-MANAGER-MCP-R012 ExternalSecret force-sync proves the refresh.
- [x] T018 [US1] CONN-CONTAINER-MANAGER-MCP-R013 GitOps tie-in.
- [x] T019 [US1] CONN-CONTAINER-MANAGER-MCP-R014 Any-kind apply, read and delete.
- [x] T020 [US1] CONN-CONTAINER-MANAGER-MCP-R015 Served content.
- [x] T021 [US1] CONN-CONTAINER-MANAGER-MCP-R016 Ontology contracts and core roll-up.
- [x] T022 [US1] CONN-CONTAINER-MANAGER-MCP-R017 Deployments and logs in any namespace.
- [x] T023 [US1] CONN-CONTAINER-MANAGER-MCP-R018 One context pool per process.
- [ ] T024 [US1] CONN-CONTAINER-MANAGER-MCP-R019 Inventory identity file reaches Docker over SSH.
- [ ] T025 [US1] CONN-CONTAINER-MANAGER-MCP-R020 Inventory proxy command reaches Docker over SSH.
- [ ] T026 [US1] CONN-CONTAINER-MANAGER-MCP-R021 Compose targets the selected host.
- [ ] T027 [US1] CONN-CONTAINER-MANAGER-MCP-R022 Inventory path text names the served path.
- [ ] T028 [US1] CONN-CONTAINER-MANAGER-MCP-R023 Least-privilege role per target context.
- [ ] T029 [US1] CONN-CONTAINER-MANAGER-MCP-R024 A remote single-node context keeps its TLS identity.
- [ ] T030 [US1] CONN-CONTAINER-MANAGER-MCP-R025 Machine roll-up and cluster membership (rollup).
- [ ] T031 [US1] CONN-CONTAINER-MANAGER-MCP-R025.1 Node classes roll up to the machine class.
- [ ] T032 [US1] CONN-CONTAINER-MANAGER-MCP-R025.2 Membership actions.
- [ ] T033 [US1] CONN-CONTAINER-MANAGER-MCP-R025.3 Wiring.
- [ ] T034 [US1] CONN-CONTAINER-MANAGER-MCP-R025.4 Hot-path proof: the served actions return the schema.
- [x] T035 [US1] CONN-CONTAINER-MANAGER-MCP-R026 Pull accepts a digest.
- [ ] T036 [US1] CONN-CONTAINER-MANAGER-MCP-R027 Fire the held re-pin when the trigger release lands: re-lock within the declared ranges (no source change), commit the re-locked `uv.lock`, and add `tests/test_dependency_repin.py::test_lock_records_the_released_versions` (planned); the row refuses the re-pin until medulla 3.3.6 is on PyPI and the matching tunnel-manager release exists.
- [x] T037 [US1] CONN-CONTAINER-MANAGER-MCP-R028.1 Closed named output models: output_views.py holds the 20 allowlist models (pydantic wrappers and TypedDict item views), the manager methods return them, and tool_effects serves each schema as the tool output_schema.
- [x] T038 [US1] CONN-CONTAINER-MANAGER-MCP-R028.2 Value-bearing tools are destructive: the tool_effects table declares them and k8s_create_service_account_token / k8s_delete_service_account_token carry their explicit declaration.
- [x] T039 [US1] CONN-CONTAINER-MANAGER-MCP-R028.3 Drain a node through the eviction API and report every pod that did not leave.
- [ ] T046 [US1] CONN-CONTAINER-MANAGER-MCP-R037 A partition report states what two stacks on one host share: add the read method `partition_report` to `cm_system_operations`, the `PartitionReport` type in `container_manager_mcp/partition.py` and `tests/test_partition_report.py` (planned).
- [ ] T040 [US1] CONN-CONTAINER-MANAGER-MCP-R038 Deliver the worker join through its children.
- [ ] T041 [US1] CONN-CONTAINER-MANAGER-MCP-R038.1 open a worker join; bind `tests/test_node_join.py::test_open_gives_one_worker_join_and_no_token` (planned).
- [ ] T042 [US1] CONN-CONTAINER-MANAGER-MCP-R038.2 close a worker join; bind `tests/test_node_join.py::test_close_ends_the_credential_for_a_ready_and_a_late_node` (planned).
- [ ] T043 [US1] CONN-CONTAINER-MANAGER-MCP-R038.3 add the leave on top of the honest drain; bind `tests/test_node_join.py::test_a_left_pod_blocks_the_leave_until_a_person_names_it` (planned).
- [ ] T044 [US1] CONN-CONTAINER-MANAGER-MCP-R038.4 declare the join and leave actions; bind `tests/test_tool_effects.py::test_the_join_and_leave_actions_are_destructive` (planned).
- [ ] T045 [US1] CONN-CONTAINER-MANAGER-MCP-R038.5 prove the join through the served tool; bind `tests/integration/test_node_join_hot_path.py::test_a_worker_joins_once_and_leaves` (planned).
- [ ] T047 [US1] CONN-CONTAINER-MANAGER-MCP-R030 A heal restart returns a receipt and keeps the image digest.
- [ ] T048 [US1] CONN-CONTAINER-MANAGER-MCP-R031 Rollout status returns the verify facts within a wait bound below the transport limit.
- [ ] T049 [US1] CONN-CONTAINER-MANAGER-MCP-R032 Rollback targets only a recorded revision and needs an approval proof.
- [ ] T050 [US1] CONN-CONTAINER-MANAGER-MCP-R033 A heal touches one declared workload and spares data-bearing workloads without approval, with or without a case id.
- [ ] T051 [US1] CONN-CONTAINER-MANAGER-MCP-R034 Each rollout action declares an effect class from the SDK closed set.
- [ ] T052 [US1] CONN-CONTAINER-MANAGER-MCP-R035 A retried heal never acts twice, across a connector restart.
- [ ] T053 [US1] CONN-CONTAINER-MANAGER-MCP-R036 A failed CronJob reruns once, idempotent by key.
