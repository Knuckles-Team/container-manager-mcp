"""Capability-parity matrix — the objective 100% coverage gate + regression guard.

This test introspects the ACTUAL registered MCP tools (built via
``get_mcp_instance``) and asserts that every action in an explicit
expected-capability matrix is present on the live tool's ``action`` enum. It is
what makes "100% docker / podman / kubernetes coverage incl. swarm/pod use cases"
an objective, enforced property rather than a claim: if a themed tool loses an
action (a refactor drops a dispatch branch), this test FAILS.

Adding a capability = add its action to the matrix below (and to the tool). The
matrix is deliberately explicit and readable so the coverage surface is auditable
in one place.
"""

from __future__ import annotations

import asyncio
import sys
from functools import lru_cache

import pytest

from container_manager_mcp.mcp_server import get_mcp_instance


@lru_cache(maxsize=1)
def _tool_names() -> set[str]:
    """Names of every registered tool (one per manager operation)."""
    # get_mcp_instance() parses sys.argv for server flags (--port, etc.); isolate it
    # so the test is hermetic under any pytest invocation.
    _saved_argv = sys.argv
    sys.argv = [_saved_argv[0] if _saved_argv else "container-manager-mcp"]
    try:
        mcp, _args, _mw = get_mcp_instance()
    finally:
        sys.argv = _saved_argv
    return {tool.name for tool in asyncio.run(mcp.list_tools())}


def _operation_tool(tool: str, action: str) -> str:
    """The per-operation tool serving a matrix action of a retired themed tool."""
    if tool.startswith("cm_k8s_"):
        prefix = "k8s"
    elif tool == "cm_docker_swarm":
        prefix = "docker"
    else:
        prefix = "podman"
    if action.startswith(f"{prefix}_"):
        return action
    return f"{prefix}_{action}"


# --- The 10 user-checklist actions that MUST exist (tool -> actions) ----------
CHECKLIST: dict[str, list[str]] = {
    "cm_k8s_workloads": ["list_pods", "describe_pod"],
    "cm_k8s_config": [
        "list_secrets",
        "create_secret",
        "list_namespaces",
        "patch_resource",
        "annotate_resource",
    ],
    "cm_k8s_networking": ["list_native_services", "list_ingresses"],
    "cm_k8s_rbac": ["list_roles"],
}


# --- Full expected-capability matrix (the coverage gate) ----------------------
# KUBERNETES — the 8 themed cm_k8s_* tools' key actions (workloads/config/
# networking/storage/rbac/cluster/governance/observability), covering full ops.
KUBE_MATRIX: dict[str, list[str]] = {
    "cm_k8s_workloads": [
        "list_pods",
        "describe_pod",
        "exec_pod",
        "port_forward_pod",
        "list_stateful_sets",
        "create_stateful_set",
        "scale_statefulset",
        "list_daemon_sets",
        "create_daemon_set",
        "list_replica_sets",
        "list_jobs",
        "create_job",
        "list_cron_jobs",
        "create_cron_job",
        "rollout_status",
        "rollout_restart",
        "rollout_undo",
    ],
    "cm_k8s_config": [
        "list_configmaps",
        "create_configmap",
        "list_secrets",
        "create_secret",
        "list_namespaces",
        "create_namespace",
        "delete_namespace",
        "list_events",
        "list_crds",
        "list_custom_resources",
        "label_resource",
        "annotate_resource",
        "patch_resource",
    ],
    "cm_k8s_networking": [
        "list_ingresses",
        "create_ingress",
        "delete_ingress",
        "list_ingress_classes",
        "list_networkpolicies",
        "create_networkpolicy",
        "list_endpoints",
        "check_dns_resolution",
        "list_native_services",
        "get_native_service",
        "create_native_service",
        "delete_native_service",
    ],
    "cm_k8s_storage": [
        "list_persistent_volumes",
        "create_persistent_volume",
        "list_persistent_volume_claims",
        "create_persistent_volume_claim",
        "delete_persistent_volume_claim",
        "expand_persistent_volume",
        "list_storage_classes",
        "create_storage_class",
        "list_volume_snapshots",
        "create_volume_snapshot",
        "list_csi_drivers",
    ],
    "cm_k8s_rbac": [
        "list_roles",
        "create_role",
        "delete_role",
        "list_cluster_roles",
        "list_rolebindings",
        "create_rolebinding",
        "list_cluster_rolebindings",
        "list_serviceaccounts",
        "create_serviceaccount",
        "auth_can_i",
        "subject_access_review",
        "list_pod_security_policies",
    ],
    "cm_k8s_cluster": [
        "list_nodes",
        "inspect_node",
        "cordon_node",
        "uncordon_node",
        "drain_node",
        "taint_node",
        "untaint_node",
        "list_contexts",
        "use_context",
        "get_config",
        "list_certificate_signing_requests",
        "approve_csr",
        "list_api_resources",
    ],
    "cm_k8s_governance": [
        "list_resource_quotas",
        "create_resource_quota",
        "delete_resource_quota",
        "list_limit_ranges",
        "create_limit_range",
        "list_priority_classes",
        "create_priority_class",
        "list_pod_disruption_budgets",
        "create_pod_disruption_budget",
        "list_horizontal_pod_autoscalers",
        "create_horizontal_pod_autoscaler",
    ],
    "cm_k8s_observability": [
        "top_pods",
        "top_nodes",
        "get_pod_metrics",
        "get_node_metrics",
        "get_cluster_resource_summary",
        "watch_resource",
        "read_pod_logs",
        "get_resource_events",
        "debug_pod",
        "debug_node",
        "debug_deployment",
    ],
}

# DOCKER — the full cm_docker_swarm surface (swarm / service / stack / config /
# secret / node). Enumerated from mcp/mcp_docker_swarm.py.
DOCKER_MATRIX: dict[str, list[str]] = {
    "cm_docker_swarm": [
        "docker_init_swarm",
        "docker_swarm_join",
        "docker_leave_swarm",
        "docker_create_service",
        "docker_list_services",
        "docker_update_service",
        "docker_remove_service",
        "docker_service_logs",
        "docker_service_ps",
        "docker_stack_deploy",
        "docker_stack_services",
        "docker_stack_rm",
        "docker_config_create",
        "docker_config_list",
        "docker_secret_create",
        "docker_secret_list",
        "docker_list_nodes",
        "docker_update_node",
        "docker_inspect_node",
    ],
}

# PODMAN — the full cm_podman surface (kube gen/play, checkpoint/restore,
# pods, networks, volumes, system). Enumerated from mcp/mcp_podman.py.
PODMAN_MATRIX: dict[str, list[str]] = {
    "cm_podman": [
        "podman_generate_kube_yaml",
        "podman_play_kube_yaml",
        "podman_checkpoint",
        "podman_restore",
        "podman_pod_create",
        "podman_pod_list",
        "podman_pod_stats",
        "podman_pod_top",
        "podman_pod_inspect",
        "podman_pod_logs",
        "podman_pod_stop",
        "podman_pod_rm",
        "podman_create_network",
        "podman_list_networks",
        "podman_network_inspect",
        "podman_create_volume",
        "podman_list_volumes",
        "podman_volume_inspect",
        "podman_prune_system",
        "podman_health_check",
    ],
}

# The whole coverage surface across the three runtimes.
CAPABILITY_MATRIX: dict[str, list[str]] = {
    **KUBE_MATRIX,
    **DOCKER_MATRIX,
    **PODMAN_MATRIX,
}


def _cases() -> list[tuple[str, str]]:
    return [
        (tool, action)
        for tool, actions in CAPABILITY_MATRIX.items()
        for action in actions
    ]


@pytest.mark.parametrize("tool,action", _cases(), ids=lambda v: v)
def test_capability_action_present(tool: str, action: str):
    """Coverage gate: each expected capability is served as its own tool."""
    name = _operation_tool(tool, action)
    assert name in _tool_names(), (
        f"MISSING capability: {name} - the surface no longer exposes {tool}.{action} "
        "(coverage regression)"
    )


@pytest.mark.parametrize(
    "tool,action",
    [(t, a) for t, acts in CHECKLIST.items() for a in acts],
    ids=lambda v: v,
)
def test_user_checklist_action_present(tool: str, action: str):
    """The user-checklist capabilities must all exist as operation tools."""
    assert _operation_tool(tool, action) in _tool_names()


def test_matrix_guards_every_runtime():
    """Sanity: the matrix covers all three runtimes with a meaningful surface."""
    assert len(DOCKER_MATRIX["cm_docker_swarm"]) >= 15
    assert len(PODMAN_MATRIX["cm_podman"]) >= 15
    # all 8 themed kubernetes tools represented
    assert len([t for t in KUBE_MATRIX if t.startswith("cm_k8s_")]) == 8
