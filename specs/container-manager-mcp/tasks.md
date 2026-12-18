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
- [ ] T037 [US1] CONN-CONTAINER-MANAGER-MCP-R030 A heal restart returns a receipt and keeps the image digest.
- [ ] T038 [US1] CONN-CONTAINER-MANAGER-MCP-R031 Rollout status returns the verify facts within a wait bound below the transport limit.
- [ ] T039 [US1] CONN-CONTAINER-MANAGER-MCP-R032 Rollback targets only a recorded revision and needs an approval proof.
- [ ] T040 [US1] CONN-CONTAINER-MANAGER-MCP-R033 A heal touches one declared workload and spares data-bearing workloads without approval, with or without a case id.
- [ ] T041 [US1] CONN-CONTAINER-MANAGER-MCP-R034 Each rollout action declares an effect class from the SDK closed set.
- [ ] T042 [US1] CONN-CONTAINER-MANAGER-MCP-R035 A retried heal never acts twice, across a connector restart.
- [ ] T043 [US1] CONN-CONTAINER-MANAGER-MCP-R036 A failed CronJob reruns once, idempotent by key.
