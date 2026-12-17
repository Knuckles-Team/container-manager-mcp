# Container Manager

[Pages](https://knuckles-team.github.io/container-manager-mcp/) | [Canopy](https://knuckles-team.github.io/architecture/#repo=container-manager-mcp) | [Organization](https://knuckles-team.github.io/)

[![PyPI](https://img.shields.io/pypi/v/container-manager-mcp)](https://pypi.org/project/container-manager-mcp/) [![License](https://img.shields.io/pypi/l/container-manager-mcp)](LICENSE) [![CI](https://github.com/Knuckles-Team/container-manager-mcp/actions/workflows/connector.yml/badge.svg)](https://github.com/Knuckles-Team/container-manager-mcp/actions/workflows/connector.yml)

Run and inspect containers, swarm services, pods and Kubernetes clusters on Docker, Podman and Kubernetes hosts, with every destructive call refused until you confirm it.

## What you can ask

- Which containers are running on my build host, and what did the web one log in the last hour?
- Scale the checkout deployment in the staging namespace to three replicas and show me its rollout status.
- Which pods in the payments namespace are crash-looping, and what do their events say?

## Use it through Arbora

```bash
arbora plugin install --harness <harness>
```

`<harness>` is one of `claude-code`, `opencode`, `codex`, `grok`. Then ask your harness to find the tools: `find(intent="Container Manager tools")`. Arbora serves this connector as the fleet server `container-manager-mcp`.

If `find` does not list the tools, the connector is not enabled in your Arbora yet. Ask the operator of your Arbora to enable `container-manager-mcp`, or start it yourself as below.

Without Arbora, install the package and start the server yourself:

```bash
pip install container-manager-mcp
container-manager-mcp --transport stdio
```

## Example

Lists the pods in the default namespace with their phase and node; nothing changes.

```python
act(
    op="fleet.call",
    params={
        "server": "container-manager-mcp",
        "tool": "k8s_list_pods",
        "arguments": {"namespace": "default"},
    },
)
```

## Tools by purpose

357 tools; 180 only read and change nothing. The last column names every tool that changes or removes data.

| Purpose | What you can do | Tools that change or remove data |
|---|---|---|
| Host checks and inventory | List the hosts you can target, diagnose each Docker, Podman and Kubernetes backend, find which container holds a port, and load the container inventory into the knowledge graph. | `cm_swarm_operations_host` |
| Docker containers | Run, inspect, stop, remove and prune containers, read their logs and run a command inside one. | `docker_exec_in_container`, `docker_prune_containers`, `docker_remove_container`, `docker_run_container`, `docker_stop_container` |
| Docker images, networks and volumes | List, pull, create, remove and prune images, networks and volumes. | `docker_create_network`, `docker_create_volume`, `docker_prune_images`, `docker_prune_networks`, `docker_prune_volumes`, `docker_pull_image`, `docker_remove_image`, `docker_remove_network`, `docker_remove_volume` |
| Docker Compose | Bring a Compose project up or down and read its status and logs. | `docker_compose_down`, `docker_compose_up` |
| Docker Swarm | Initialise, join and leave a swarm, manage nodes, services, stacks, configs and secrets, and read service tasks and logs. | `docker_config_create`, `docker_create_service`, `docker_init_swarm`, `docker_leave_swarm`, `docker_remove_node`, `docker_remove_service`, `docker_scale_service`, `docker_secret_create`, `docker_stack_deploy`, `docker_stack_rm`, `docker_swarm_join`, `docker_update_node`, `docker_update_service` |
| Docker engine | Read the Docker engine version and information and prune everything unused. | `docker_prune_system` |
| Podman containers | Run, inspect, stop, remove and prune containers, read their logs and run a command inside one. | `podman_exec_in_container`, `podman_prune_containers`, `podman_remove_container`, `podman_run_container`, `podman_stop_container` |
| Podman images, networks and volumes | List, pull, create, inspect, remove and prune images, networks and volumes. | `podman_create_network`, `podman_create_volume`, `podman_prune_images`, `podman_prune_networks`, `podman_prune_volumes`, `podman_pull_image`, `podman_remove_image`, `podman_remove_network`, `podman_remove_volume` |
| Podman pods and Kubernetes YAML | Create, inspect, stop and remove pods, read their logs, stats and processes, and generate or replay Kubernetes YAML. | `podman_play_kube_yaml`, `podman_pod_create`, `podman_pod_rm`, `podman_pod_stop` |
| Podman compose, checkpoint and health | Run Compose projects, checkpoint and restore a container, and run a container health check. | `podman_checkpoint`, `podman_compose_down`, `podman_compose_up`, `podman_restore` |
| Podman engine and services | Read Podman information, prune everything unused, and use the shared swarm-style service and node calls. | `podman_create_service`, `podman_init_swarm`, `podman_leave_swarm`, `podman_prune_system`, `podman_remove_node`, `podman_remove_service`, `podman_scale_service`, `podman_update_node`, `podman_update_service` |
| Kubernetes workloads | List, describe, scale, restart and roll back Deployments, StatefulSets, DaemonSets, ReplicaSets, Jobs and CronJobs, and work with pods (exec, attach, port-forward, copy). | `k8s_attach_pod`, `k8s_copy_from_pod`, `k8s_copy_to_pod`, `k8s_create_cron_job`, `k8s_create_daemon_set`, `k8s_create_job`, `k8s_create_stateful_set`, `k8s_delete_cron_job`, `k8s_delete_job`, `k8s_exec_pod`, `k8s_port_forward_pod`, `k8s_rollout_pause`, `k8s_rollout_restart`, `k8s_rollout_resume`, `k8s_rollout_undo`, `k8s_scale_deployment`, `k8s_scale_replica_set`, `k8s_scale_statefulset`, `k8s_set_daemonset_update_strategy`, `k8s_set_deployment_strategy`, `k8s_set_statefulset_update_strategy` |
| Kubernetes config and resources | Manage ConfigMaps, Secrets, namespaces and external secrets, and get, list, patch, label, diff, apply, export or delete any resource. | `k8s_annotate_resource`, `k8s_apply_manifest`, `k8s_create_configmap`, `k8s_create_namespace`, `k8s_create_secret`, `k8s_delete_namespace`, `k8s_delete_resource`, `k8s_force_sync_external_secret`, `k8s_label_resource`, `k8s_patch_resource`, `k8s_sync_configmap_from_file` |
| Kubernetes networking | Manage ingresses, ingress classes, network policies, endpoints and core Services, and test DNS and policy connectivity. | `k8s_create_ingress`, `k8s_create_ingress_class`, `k8s_create_native_service`, `k8s_create_network_policy_with_cidr`, `k8s_create_networkpolicy`, `k8s_delete_ingress`, `k8s_delete_native_service`, `k8s_delete_networkpolicy`, `k8s_set_default_ingress_class`, `k8s_update_network_policy_rules` |
| Kubernetes storage | Manage volumes, claims, storage classes, snapshots and CSI drivers, and expand a claim. | `k8s_create_persistent_volume`, `k8s_create_persistent_volume_claim`, `k8s_create_storage_class`, `k8s_create_volume_snapshot`, `k8s_delete_persistent_volume_claim`, `k8s_expand_persistent_volume`, `k8s_set_default_storage_class` |
| Kubernetes access control | Manage roles, bindings, service accounts, tokens and pod security policies, and run access reviews. | `k8s_create_aggregated_cluster_role`, `k8s_create_cluster_rolebinding`, `k8s_create_pod_security_policy`, `k8s_create_role`, `k8s_create_rolebinding`, `k8s_create_service_account_token`, `k8s_create_serviceaccount`, `k8s_delete_cluster_rolebinding`, `k8s_delete_pod_security_policy`, `k8s_delete_role`, `k8s_delete_rolebinding`, `k8s_delete_service_account_token`, `k8s_delete_serviceaccount`, `k8s_map_secret_to_service_account`, `k8s_unmap_secret_from_service_account`, `k8s_update_aggregated_cluster_role` |
| Kubernetes cluster and nodes | Inspect nodes, contexts, API resources, CRDs and cluster plugins, cordon, drain and taint nodes, review certificate requests, and save a kubeconfig context. | `cm_k8s_cluster_save_context`, `k8s_approve_csr`, `k8s_cluster_info_dump`, `k8s_cordon_node`, `k8s_deny_csr`, `k8s_drain_node`, `k8s_rename_context`, `k8s_set_node_affinity`, `k8s_set_pod_anti_affinity`, `k8s_taint_node`, `k8s_uncordon_node`, `k8s_untaint_node`, `k8s_update_node`, `k8s_use_context` |
| Kubernetes quotas and autoscaling | Manage resource quotas, limit ranges, priority classes, disruption budgets and horizontal pod autoscalers. | `k8s_create_horizontal_pod_autoscaler`, `k8s_create_limit_range`, `k8s_create_pod_disruption_budget`, `k8s_create_priority_class`, `k8s_create_resource_quota`, `k8s_delete_horizontal_pod_autoscaler`, `k8s_delete_limit_range`, `k8s_delete_pod_disruption_budget`, `k8s_delete_priority_class`, `k8s_delete_resource_quota`, `k8s_scale_deployment_autoscaler`, `k8s_set_autoscaler_metrics`, `k8s_update_horizontal_pod_autoscaler`, `k8s_update_resource_quota` |
| Kubernetes observability | Read pod logs, events, metrics and top usage, watch a resource, and run debug checks on pods, nodes, services and deployments. | none |
| Docker-style calls on Kubernetes | Use the container-runtime and Compose style calls on a Kubernetes backend, where Deployments stand in for swarm services. | `k8s_compose_down`, `k8s_compose_up`, `k8s_create_network`, `k8s_create_service`, `k8s_create_volume`, `k8s_exec_in_container`, `k8s_prune_containers`, `k8s_prune_images`, `k8s_prune_networks`, `k8s_prune_system`, `k8s_prune_volumes`, `k8s_pull_image`, `k8s_remove_container`, `k8s_remove_image`, `k8s_remove_network`, `k8s_remove_node`, `k8s_remove_service`, `k8s_remove_volume`, `k8s_run_container`, `k8s_scale_service`, `k8s_stop_container`, `k8s_update_service` |

## Settings

| Setting | Required | What it does |
|---|---|---|
| `CONTAINER_MANAGER_TYPE` | no | Default runtime: docker, podman, docker-swarm or kubernetes. |
| `CONTAINER_MANAGER_HOST` | no | Default remote host alias from your tunnel inventory; empty means the local socket. |
| `CONTAINER_MANAGER_PODMAN_BASE_URL` | no | Explicit Podman socket URL when it cannot be detected. |
| `KUBECONFIG` | no | Kubeconfig file to read for Kubernetes access. |
| `CONTAINER_MANAGER_KUBECONTEXT` | no | Kubeconfig context to use; empty means the current context. |
| `CONTAINER_MANAGER_K8S_NAMESPACE` | no | Default namespace for Kubernetes calls. |
| `K8S_CONTEXTS` | no | Several Kubernetes targets as name=context pairs separated by semicolons. |
| `MULTI_CONTEXT_MODE` | no | Set to true to fan calls out across all configured contexts. |

Transport, port, TLS profile and telemetry settings that every connector shares come from the SDK (`SCION_*` and `MCP_*`; see the scion-sdk documentation). Secrets are never written to logs.

## Development

```bash
scripts/bootstrap.sh
uv run pytest
```

Architecture and the full environment-variable reference are in [`docs/`](docs/).

## License

MIT. See [LICENSE](LICENSE).
