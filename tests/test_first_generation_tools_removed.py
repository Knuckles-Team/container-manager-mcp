"""CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R013: each container tool is served once, in the runtime-prefixed scheme."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from container_manager_mcp.mcp_server import get_mcp_instance

pytestmark = pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R013")

PACKAGE = Path(__file__).resolve().parents[1] / "container_manager_mcp"

#: removed tool -> the tools that serve the same job
FIRST_GENERATION = {
    "cm_k8s_networking_list_k8s_services": ("k8s_list_native_services",),
    "cm_k8s_networking_get_k8s_service": ("k8s_get_native_service",),
    "cm_k8s_networking_create_k8s_service": ("k8s_create_native_service",),
    "cm_k8s_networking_delete_k8s_service": ("k8s_delete_native_service",),
    "cm_k8s_workloads_describe_replicaset": ("k8s_describe_replica_set",),
    "cm_k8s_workloads_scale_replicaset": ("k8s_scale_replica_set",),
    "cm_k8s_cluster_list_csr": ("k8s_list_certificate_signing_requests",),
    "k8s_list_statefulsets": ("k8s_list_stateful_sets",),
    "k8s_list_daemonsets": ("k8s_list_daemon_sets",),
    "k8s_list_replicasets": ("k8s_list_replica_sets",),
    "k8s_list_ingress": ("k8s_list_ingresses",),
    "k8s_expand_pvc": ("k8s_expand_persistent_volume",),
    "k8s_api_resources": ("k8s_list_api_resources",),
    "k8s_cp_pod": ("k8s_copy_to_pod", "k8s_copy_from_pod"),
    "k8s_get_top_pods": ("k8s_top_pods",),
    "k8s_get_top_nodes": ("k8s_top_nodes",),
    "k8s_stream_pod_logs": ("k8s_read_pod_logs",),
    "docker_swarm_init": ("docker_init_swarm",),
    "docker_swarm_leave": ("docker_leave_swarm",),
    "docker_service_create": ("docker_create_service",),
    "docker_service_list": ("docker_list_services",),
    "docker_service_update": ("docker_update_service",),
    "docker_service_rm": ("docker_remove_service",),
    "docker_swarm_service_logs": ("docker_service_logs",),
    "docker_node_ls": ("docker_list_nodes",),
    "docker_node_update": ("docker_update_node",),
    "docker_node_inspect": ("docker_inspect_node",),
    "podman_network_create": ("podman_create_network",),
    "podman_network_list": ("podman_list_networks",),
    "podman_volume_create": ("podman_create_volume",),
    "podman_volume_list": ("podman_list_volumes",),
    "podman_system_prune": ("podman_prune_system",),
    "podman_network_inspect": ("podman_inspect_network",),
    "podman_volume_inspect": ("podman_inspect_volume",),
    "trace_port_namespace": ("cm_trace_port_namespace",),
}


def _served() -> set[str]:
    saved = sys.argv
    sys.argv = [saved[0] if saved else "container-manager-mcp"]
    try:
        server, _args, _middlewares = get_mcp_instance()
    finally:
        sys.argv = saved
    return {tool.name for tool in asyncio.run(server.list_tools())}


def test_the_first_generation_tools_are_not_served() -> None:
    served = _served()
    assert sorted(served & set(FIRST_GENERATION)) == []
    survivors = {name for names in FIRST_GENERATION.values() for name in names}
    assert sorted(survivors - served) == []


def test_every_served_tool_is_in_the_runtime_prefixed_scheme() -> None:
    assert sorted(
        name
        for name in _served()
        if not name.startswith(("docker_", "podman_", "k8s_", "cm_"))
    ) == []


def test_no_prompt_or_contract_names_a_first_generation_tool() -> None:
    text = (PACKAGE / "connector_contracts.py").read_text(encoding="utf-8")
    for prompt in sorted((PACKAGE / "prompts").glob("*.json")):
        text += json.dumps(json.loads(prompt.read_text(encoding="utf-8")))
    assert [name for name in FIRST_GENERATION if f'"{name}"' in text] == []
