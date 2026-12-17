# Kubernetes

`container-manager-mcp` provides **full Kubernetes coverage** (RKE2 / k3s / vanilla) built on the
**official `kubernetes` Python client**, exposed as 8 themed, action-routed MCP tools. This replaces an
earlier, messier tool sprawl with one consolidated module per resource domain — consistent with the
condensed, action-routed pattern used for Docker/Podman (`cm_container_operations`,
`cm_image_operations`, etc.).

## The 8 tool modules

| Tool | Toggle | Covers |
|------|--------|--------|
| `cm_k8s_workloads` | `K8SWORKLOADSTOOL` | Pods, Deployments, StatefulSets, DaemonSets, ReplicaSets, Jobs, CronJobs; rollout status/history/restart/undo/pause/resume; deployment/daemonset/statefulset update strategies; `exec`/`logs`/`attach`/`copy` into pods |
| `cm_k8s_config` | `K8SCONFIGTOOL` | ConfigMaps, Secrets, Namespaces, Events, CRDs and custom resources, `label_resource`/`annotate_resource`, generic `patch_resource`, and config/secret state tracking (`compare_configmap_state`, `get_secret_state_hash`, `track_resource_version`, `wait_for_resource_version`) |
| `cm_k8s_networking` | `K8SNETWORKINGTOOL` | Ingress, IngressClasses, NetworkPolicies (incl. CIDR helpers and connectivity tests), Endpoints/EndpointSlices, DNS resolution/connectivity checks, and true core Kubernetes Services |
| `cm_k8s_storage` | `K8SSTORAGETOOL` | PersistentVolumes, PersistentVolumeClaims (incl. `expand_persistent_volume`), StorageClasses, VolumeSnapshots, CSI driver inspection |
| `cm_k8s_rbac` | `K8SRBACTOOL` | Roles, ClusterRoles, RoleBindings, ClusterRoleBindings, ServiceAccounts and tokens, `auth_can_i`, `subject_access_review`, pod-security evaluation, service-account-to-secret mapping |
| `cm_k8s_cluster` | `K8SCLUSTERTOOL` | Nodes (`cordon_node`/`uncordon_node`/`drain_node`/`taint_node`/affinity), kubeconfig contexts (`list_contexts`/`use_context`/`validate_kubeconfig`), CertificateSigningRequests, API resources, cluster-info, admission plugins |
| `cm_k8s_governance` | `K8SGOVERNANCETOOL` | ResourceQuotas, LimitRanges, PriorityClasses, PodDisruptionBudgets, HorizontalPodAutoscalers — full CRUD |
| `cm_k8s_observability` | `K8SOBSERVABILITYTOOL` | `top_pods`/`top_nodes`, pod/node/cluster metrics, autoscaler metrics and history, `watch_resource`, `get_resource_events`, and `debug_pod`/`debug_node`/`debug_service`/`debug_deployment` helpers |

Every action is routed through a single `action` parameter per tool (the same condensed pattern as the
Docker/Podman tools), keeping the exposed tool count small in either case of how multiple operations a domain covers.

## `patch_resource`: the generic escalation hatch

`cm_k8s_config`'s `patch_resource` action applies a `strategic`, `merge`, or `json` patch to **any** resource
kind and name. Use it whenever a domain tool doesn't have a dedicated action for the field the operator must change
(for example, an ad-hoc field on a CRD instance, or a spec field not covered by a themed helper action).

## True core Services vs. Swarm-parity services

`cm_k8s_networking`'s `list_native_services` / `get_native_service` / `create_native_service` / `delete_native_service`
operate on **real Kubernetes `Service` objects**. This is intentionally distinct from the Swarm-parity
`list_services` exposed by `cm_multi_context` (and `cm_docker_swarm`/`cm_swarm_operations`), which is
**Deployment-shaped** so it can be compared uniformly across Docker Swarm and Kubernetes backends in a single
multi-context call. If the operator need the literal `Service` resource (`ClusterIP`/`NodePort`/`LoadBalancer`,
selectors, ports), use the `cm_k8s_networking` actions; if the operator need a cross-backend "what's running" view,
use `cm_multi_context`.

## Configuration

| Variable | Purpose |
|----------|---------|
| `CONTAINER_MANAGER_TYPE=kubernetes` | Route `cm_k8s_*` calls at a Kubernetes cluster |
| `CONTAINER_MANAGER_KUBECONTEXT` | kubeconfig context name; empty = current-context |
| `K8S_CONTEXTS` / `DEFAULT_K8S_CONTEXT` | Multi-cluster context map for `cm_multi_context` |

See [Multi-Host → Kubernetes Kubeconfig Contexts](multi_host.md#kubernetes-kubeconfig-contexts) for how this
differs from the Docker/Podman remote-host inventory model, and [Usage → Kubernetes](usage.md#kubernetes) for
worked examples of each tool.

Setting a cluster up for the first time? Run the **doctor** to check the kubeconfig is
found, valid, and each context reaches its API server — with concrete remediation when it
does not:

```bash
container-manager-doctor --backend kubernetes --context prod   # or: cm_doctor action=check_kubernetes context=prod
```

It checks kubeconfig presence (`KUBECONFIG` / `~/.kube/config` / in-cluster), runs
`validate_kubeconfig`, lists contexts, and probes each target context via
`get_version`/`list_nodes` — pointing the operator at `K8S_CONTEXTS`/`DEFAULT_K8S_CONTEXT` or the
`kubernetes-mesh-provisioner` skill when a context is unreachable.

## Save a Kubernetes context

`container-manager-save-context` adds a kube context to the kubeconfig that
container-manager reads (the first entry of `KUBECONFIG`, else `~/.kube/config`), so
you can use it later through `use_context`, `CONTAINER_MANAGER_KUBECONTEXT` or
`K8S_CONTEXTS`. The same core function backs the `cm_k8s_cluster_save_context` tool.

The merge never clobbers existing entries. A context-name collision is an error unless
you pass `--overwrite`. Tokens and key data are kept out of logs and out of the returned
summary; certificate and key files are embedded as base64 so the saved context is
portable. There are four ways to supply credentials:

1. **URL and token.** A server URL and a bearer token (a ServiceAccount token or an OIDC id-token).
2. **URL, client certificate, client key and CA (mTLS).** This is how an RKE2 admin
   kubeconfig authenticates. Certificates accept file paths or inline PEM or base64.
3. **URL, username and password, through OIDC.** The Kubernetes API server does not
   accept plain username and password, so this mode runs an OIDC resource-owner
   password grant against the issuer and embeds the resulting id-token. It requires
   `--oidc-issuer` and `--oidc-client-id` and fails with a clear error without them.
4. **Import a kubeconfig.** Merge an existing file or raw YAML, or capture the cluster
   you are currently on (the in-cluster service-account token and CA, or the current
   kubeconfig context with its certificates embedded).

```bash
# 1. URL + token
container-manager-save-context --name prod --server https://k8s.example.com:6443 \
    --token "$TOKEN" --ca-cert ./ca.crt --namespace default --use

# 2. mTLS
container-manager-save-context --name rke2 --server https://k8s.example.com:6443 \
    --client-cert ./client.crt --client-key ./client.key --ca-cert ./ca.crt

# 3. username + password through OIDC
container-manager-save-context --name oidc-dev --server https://k8s.example.com:6443 \
    --username alice --password "$PW" \
    --oidc-issuer https://idp.example.com/realms/example --oidc-client-id kubernetes

# 4. import and merge an existing kubeconfig (file, or raw YAML on stdin)
container-manager-save-context --from-file ./other-kubeconfig
cat cluster.yaml | container-manager-save-context --from-yaml -

# capture the cluster you are on and save a portable copy under a new name
container-manager-save-context --name exported --capture-current --use
```

After saving, the context is loaded and `list_nodes` is called to prove it can reach
the cluster; the node count or a clear error is returned. Skip that check with
`--no-validate`. Other flags: `--kubeconfig`, `--insecure-skip-tls-verify`,
`--oidc-client-secret`, `--oidc-scope`, `--source-context`, `--json`.

## Multi-context operation

`cm_multi_context` (toggle `MULTICONTEXTTOOL`) lets one call fan out across multiple Docker, Podman, Swarm,
and/or Kubernetes contexts in parallel (`ThreadPoolExecutor`-backed), with per-backend health checks and lazy
reconnect. Configure the pool via `K8S_CONTEXTS`, `DOCKER_CONTEXTS`, `SWARM_CONTEXTS`, and their
`DEFAULT_*_CONTEXT` values, or set `MULTI_CONTEXT_MODE=True` to route every call through it. See
[Usage → Multi-context](usage.md#multi-context) for examples.

## Knowledge Graph ingestion

`cm_ingest_inventory` supports Kubernetes modalities `pods`, `deployments`, `namespaces`, and `k8s_services`
when the active manager is Kubernetes (`manager_type=kubernetes` or `CONTAINER_MANAGER_TYPE=kubernetes`),
mapping them to typed `:Pod` / `:Deployment` / `:Namespace` / `:K8sService` nodes in the ontology
(`container_manager_mcp/ontology/container.ttl`). See [Concepts](concepts.md#kubernetes-ontology-classes) and
[Concepts → KG ingestion modalities](concepts.md#knowledge-graph-ingestion-modalities) for the full class and
modality reference.

## Skill

The [`container-manager-kubernetes-operations`](https://github.com/Knuckles-Team/container-manager-mcp/tree/main/container_manager_mcp/skills/container-manager-kubernetes-operations)
Universal Skill walks an agent through driving real cluster operations across all 8 tool modules. For
onboarding a new cluster/context, start with
[`container-manager-config-walkthrough`](https://github.com/Knuckles-Team/container-manager-mcp/tree/main/container_manager_mcp/skills/container-manager-config-walkthrough);
for parallel multi-cluster work, see
[`container-manager-multi-context`](https://github.com/Knuckles-Team/container-manager-mcp/tree/main/container_manager_mcp/skills/container-manager-multi-context).
