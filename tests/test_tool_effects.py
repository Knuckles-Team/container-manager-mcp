"""Enumeration tests for the declared tool-effect mechanism (R028 family).

Rows: CONN-CONTAINER-MANAGER-MCP-R028, CONN-CONTAINER-MANAGER-MCP-R028.1,
CONN-CONTAINER-MANAGER-MCP-R028.2.

The effect table below is written out explicitly in this file: an
independent second source for the served surface. The production table
(``container_manager_mcp.tool_effects.EFFECTS``) must equal it exactly, so
neither side can drift without a test failing. Leak values are minted at
run time with ``secrets.token_hex(16)`` and must never appear in a served
schema or a model dump.
"""

import asyncio
import json
import secrets
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastmcp import Client
from mcp.shared.exceptions import MCPError
from scion_sdk.connector import build_server
from scion_sdk.mcp.destructive import (
    declared_destructive_actions,
    is_declared_destructive,
)
from scion_sdk.mcp.method_tools import operation_tool_names
from scion_sdk.mcp.tool_surface import registered_tools

from container_manager_mcp.container_manager import DockerManager
from container_manager_mcp.k8s.manager import KubernetesManager
from container_manager_mcp.mcp import (
    mcp_doctor,
    mcp_k8s_cluster,
    mcp_k8s_networking,
    mcp_k8s_workloads,
)
from container_manager_mcp.mcp_server import get_mcp_instance
from container_manager_mcp.output_views import (
    AnnotateResourceView,
    ConfigMapComparisonView,
    CrdDescriptionView,
    DockerConfigListView,
    K8sConfigMapListView,
    K8sCrdListView,
    K8sCustomResourceListView,
    K8sEventListView,
    K8sFieldSelectorListView,
    K8sNamespaceListView,
    K8sResourceEventListView,
    K8sSecretListView,
    KubeconfigValidationView,
    KubeconfigView,
    LabelResourceView,
    PodLogView,
    ResourceVersionView,
    ResourceVersionWaitView,
    ResourceWatchView,
    SecretStateHashView,
)
from container_manager_mcp.surface import VERBOSE_TARGETS
from container_manager_mcp.tool_effects import (
    CLOSED_MODELS,
    EFFECTS,
    enforce_tool_effects,
    tool_only_schema,
)

TEST_LOCAL_EFFECTS: dict[str, str] = {
    "cm_doctor_backend": "read",
    "cm_doctor_check_backends": "read",
    "cm_doctor_check_docker": "read",
    "cm_doctor_check_inventory": "read",
    "cm_doctor_check_kubernetes": "read",
    "cm_doctor_check_podman": "read",
    "cm_doctor_run": "destructive",
    "cm_ingest_inventory": "destructive",
    "cm_k8s_cluster_list_csr": "read",
    "cm_k8s_cluster_membership": "read",
    "cm_k8s_cluster_save_context": "destructive",
    "cm_k8s_networking_create_k8s_service": "destructive",
    "cm_k8s_networking_delete_k8s_service": "destructive",
    "cm_k8s_networking_get_k8s_service": "read",
    "cm_k8s_networking_list_k8s_services": "read",
    "cm_k8s_workloads_describe_replicaset": "read",
    "cm_k8s_workloads_scale_replicaset": "destructive",
    "cm_list_hosts": "read",
    "cm_multi_context_list_deployments": "read",
    "cm_swarm_operations_host": "read",
    "cm_swarm_operations_membership": "read",
    "docker_compose_down": "destructive",
    "docker_compose_logs": "read",
    "docker_compose_ps": "read",
    "docker_compose_up": "destructive",
    "docker_config_create": "destructive",
    "docker_config_list": "read",
    "docker_create_network": "destructive",
    "docker_create_service": "destructive",
    "docker_create_volume": "destructive",
    "docker_exec_in_container": "destructive",
    "docker_get_container_logs": "read",
    "docker_get_info": "read",
    "docker_get_version": "read",
    "docker_init_swarm": "destructive",
    "docker_inspect_container": "destructive",
    "docker_inspect_node": "read",
    "docker_inspect_service": "destructive",
    "docker_leave_swarm": "destructive",
    "docker_list_containers": "read",
    "docker_list_images": "read",
    "docker_list_networks": "read",
    "docker_list_nodes": "read",
    "docker_list_services": "read",
    "docker_list_volumes": "read",
    "docker_node_inspect": "read",
    "docker_node_ls": "read",
    "docker_node_update": "destructive",
    "docker_prune_containers": "destructive",
    "docker_prune_images": "destructive",
    "docker_prune_networks": "destructive",
    "docker_prune_system": "destructive",
    "docker_prune_volumes": "destructive",
    "docker_pull_image": "destructive",
    "docker_remove_container": "destructive",
    "docker_remove_image": "destructive",
    "docker_remove_network": "destructive",
    "docker_remove_node": "destructive",
    "docker_remove_service": "destructive",
    "docker_remove_volume": "destructive",
    "docker_run_container": "destructive",
    "docker_scale_service": "destructive",
    "docker_secret_create": "destructive",
    "docker_secret_list": "read",
    "docker_service_create": "destructive",
    "docker_service_list": "read",
    "docker_service_logs": "read",
    "docker_service_ps": "read",
    "docker_service_rm": "destructive",
    "docker_service_update": "destructive",
    "docker_stack_deploy": "destructive",
    "docker_stack_rm": "destructive",
    "docker_stack_services": "read",
    "docker_stop_container": "destructive",
    "docker_swarm_init": "destructive",
    "docker_swarm_join": "destructive",
    "docker_swarm_leave": "destructive",
    "docker_swarm_service_logs": "read",
    "docker_swarm_service_ps": "read",
    "docker_update_node": "destructive",
    "docker_update_service": "destructive",
    "k8s_annotate_resource": "destructive",
    "k8s_api_resources": "read",
    "k8s_apply_manifest": "destructive",
    "k8s_approve_csr": "destructive",
    "k8s_attach_pod": "destructive",
    "k8s_auth_can_i": "read",
    "k8s_check_dns_resolution": "destructive",
    "k8s_check_web_route": "read",
    "k8s_cluster_info_dump": "destructive",
    "k8s_cluster_topology": "read",
    "k8s_compare_configmap_state": "destructive",
    "k8s_compose_down": "destructive",
    "k8s_compose_logs": "read",
    "k8s_compose_ps": "read",
    "k8s_compose_up": "destructive",
    "k8s_copy_from_pod": "destructive",
    "k8s_copy_to_pod": "destructive",
    "k8s_cordon_node": "destructive",
    "k8s_cp_pod": "destructive",
    "k8s_create_aggregated_cluster_role": "destructive",
    "k8s_create_cluster_rolebinding": "destructive",
    "k8s_create_configmap": "destructive",
    "k8s_create_cron_job": "destructive",
    "k8s_create_daemon_set": "destructive",
    "k8s_create_horizontal_pod_autoscaler": "destructive",
    "k8s_create_ingress": "destructive",
    "k8s_create_ingress_class": "destructive",
    "k8s_create_job": "destructive",
    "k8s_create_limit_range": "destructive",
    "k8s_create_namespace": "destructive",
    "k8s_create_native_service": "destructive",
    "k8s_create_network": "destructive",
    "k8s_create_network_policy_with_cidr": "destructive",
    "k8s_create_networkpolicy": "destructive",
    "k8s_create_persistent_volume": "destructive",
    "k8s_create_persistent_volume_claim": "destructive",
    "k8s_create_pod_disruption_budget": "destructive",
    "k8s_create_pod_security_policy": "destructive",
    "k8s_create_priority_class": "destructive",
    "k8s_create_resource_quota": "destructive",
    "k8s_create_role": "destructive",
    "k8s_create_rolebinding": "destructive",
    "k8s_create_secret": "destructive",
    "k8s_create_service": "destructive",
    "k8s_create_service_account_token": "destructive",
    "k8s_create_serviceaccount": "destructive",
    "k8s_create_stateful_set": "destructive",
    "k8s_create_storage_class": "destructive",
    "k8s_create_volume": "destructive",
    "k8s_create_volume_snapshot": "destructive",
    "k8s_debug_deployment": "read",
    "k8s_debug_node": "read",
    "k8s_debug_pod": "read",
    "k8s_debug_service": "read",
    "k8s_delete_cluster_rolebinding": "destructive",
    "k8s_delete_cron_job": "destructive",
    "k8s_delete_horizontal_pod_autoscaler": "destructive",
    "k8s_delete_ingress": "destructive",
    "k8s_delete_job": "destructive",
    "k8s_delete_limit_range": "destructive",
    "k8s_delete_namespace": "destructive",
    "k8s_delete_native_service": "destructive",
    "k8s_delete_networkpolicy": "destructive",
    "k8s_delete_persistent_volume_claim": "destructive",
    "k8s_delete_pod_disruption_budget": "destructive",
    "k8s_delete_pod_security_policy": "destructive",
    "k8s_delete_priority_class": "destructive",
    "k8s_delete_resource": "destructive",
    "k8s_delete_resource_quota": "destructive",
    "k8s_delete_role": "destructive",
    "k8s_delete_rolebinding": "destructive",
    "k8s_delete_service_account_token": "destructive",
    "k8s_delete_serviceaccount": "destructive",
    "k8s_deny_csr": "destructive",
    "k8s_describe_api_resource": "read",
    "k8s_describe_cluster_plugin": "read",
    "k8s_describe_crd": "read",
    "k8s_describe_cron_job": "read",
    "k8s_describe_csi_driver": "read",
    "k8s_describe_deployment": "read",
    "k8s_describe_horizontal_pod_autoscaler": "read",
    "k8s_describe_ingress_class": "read",
    "k8s_describe_job": "read",
    "k8s_describe_limit_range": "read",
    "k8s_describe_pod": "destructive",
    "k8s_describe_pod_disruption_budget": "read",
    "k8s_describe_pod_security_policy": "read",
    "k8s_describe_priority_class": "read",
    "k8s_describe_replica_set": "destructive",
    "k8s_describe_resource_quota": "read",
    "k8s_diff_manifest": "read",
    "k8s_drain_node": "destructive",
    "k8s_evaluate_pod_security": "read",
    "k8s_exec_in_container": "destructive",
    "k8s_exec_pod": "destructive",
    "k8s_expand_persistent_volume": "destructive",
    "k8s_expand_pvc": "destructive",
    "k8s_export_manifest": "destructive",
    "k8s_force_sync_external_secret": "destructive",
    "k8s_get_api_server_info": "read",
    "k8s_get_autoscaler_history": "read",
    "k8s_get_autoscaler_metrics": "read",
    "k8s_get_cluster_info": "read",
    "k8s_get_cluster_resource_summary": "read",
    "k8s_get_config": "read",
    "k8s_get_container_logs": "read",
    "k8s_get_csi_driver_capacity": "read",
    "k8s_get_daemonset_update_strategy": "destructive",
    "k8s_get_deployment_strategy": "read",
    "k8s_get_native_service": "read",
    "k8s_get_node_affinity": "read",
    "k8s_get_node_conditions": "read",
    "k8s_get_node_metrics": "read",
    "k8s_get_pod_metrics": "read",
    "k8s_get_pod_resource_usage": "read",
    "k8s_get_resource": "destructive",
    "k8s_get_resource_events": "read",
    "k8s_get_secret": "destructive",
    "k8s_get_secret_state_hash": "read",
    "k8s_get_statefulset_update_strategy": "destructive",
    "k8s_get_storage_class_provisioner": "read",
    "k8s_get_top_nodes": "read",
    "k8s_get_top_pods": "read",
    "k8s_get_web_route": "read",
    "k8s_inspect_container": "destructive",
    "k8s_inspect_node": "read",
    "k8s_inspect_service": "destructive",
    "k8s_label_resource": "destructive",
    "k8s_list_api_resources": "read",
    "k8s_list_certificate_signing_requests": "read",
    "k8s_list_cluster_plugins": "read",
    "k8s_list_cluster_rolebindings": "read",
    "k8s_list_cluster_roles": "read",
    "k8s_list_configmaps": "read",
    "k8s_list_containers": "read",
    "k8s_list_contexts": "read",
    "k8s_list_crds": "read",
    "k8s_list_cron_jobs": "read",
    "k8s_list_csi_drivers": "read",
    "k8s_list_custom_resources": "read",
    "k8s_list_daemon_sets": "read",
    "k8s_list_daemonsets": "read",
    "k8s_list_dns_endpoints": "read",
    "k8s_list_endpoints": "read",
    "k8s_list_endpointslices": "read",
    "k8s_list_events": "read",
    "k8s_list_external_secrets": "read",
    "k8s_list_field_selector": "read",
    "k8s_list_horizontal_pod_autoscalers": "read",
    "k8s_list_images": "read",
    "k8s_list_ingress": "read",
    "k8s_list_ingress_classes": "read",
    "k8s_list_ingresses": "read",
    "k8s_list_jobs": "read",
    "k8s_list_limit_ranges": "read",
    "k8s_list_namespaces": "read",
    "k8s_list_native_services": "read",
    "k8s_list_networkpolicies": "read",
    "k8s_list_networks": "read",
    "k8s_list_node_conditions": "read",
    "k8s_list_node_taints": "read",
    "k8s_list_nodes": "read",
    "k8s_list_persistent_volume_claims": "read",
    "k8s_list_persistent_volumes": "read",
    "k8s_list_pod_disruption_budgets": "read",
    "k8s_list_pod_security_policies": "read",
    "k8s_list_pods": "read",
    "k8s_list_priority_classes": "read",
    "k8s_list_replica_sets": "read",
    "k8s_list_replicasets": "read",
    "k8s_list_resource_quotas": "read",
    "k8s_list_resources": "read",
    "k8s_list_rolebindings": "read",
    "k8s_list_roles": "read",
    "k8s_list_secrets": "read",
    "k8s_list_service_account_mapped_secrets": "read",
    "k8s_list_service_account_tokens": "destructive",
    "k8s_list_serviceaccounts": "read",
    "k8s_list_services": "read",
    "k8s_list_stateful_sets": "read",
    "k8s_list_statefulsets": "read",
    "k8s_list_storage_classes": "read",
    "k8s_list_volume_snapshots": "read",
    "k8s_list_volumes": "read",
    "k8s_list_web_routes": "read",
    "k8s_local_subject_access_review": "read",
    "k8s_map_secret_to_service_account": "destructive",
    "k8s_patch_resource": "destructive",
    "k8s_port_forward_pod": "destructive",
    "k8s_propose_caddyfile_routes": "read",
    "k8s_prune_containers": "destructive",
    "k8s_prune_images": "destructive",
    "k8s_prune_networks": "destructive",
    "k8s_prune_system": "destructive",
    "k8s_prune_volumes": "destructive",
    "k8s_publish_web_route": "destructive",
    "k8s_pull_image": "destructive",
    "k8s_read_pod_logs": "read",
    "k8s_remove_container": "destructive",
    "k8s_remove_image": "destructive",
    "k8s_remove_network": "destructive",
    "k8s_remove_node": "destructive",
    "k8s_remove_service": "destructive",
    "k8s_remove_volume": "destructive",
    "k8s_remove_web_route": "destructive",
    "k8s_rename_context": "destructive",
    "k8s_rollout_history": "read",
    "k8s_rollout_pause": "destructive",
    "k8s_rollout_restart": "destructive",
    "k8s_rollout_resume": "destructive",
    "k8s_rollout_status": "read",
    "k8s_rollout_undo": "destructive",
    "k8s_run_container": "destructive",
    "k8s_scale_deployment": "destructive",
    "k8s_scale_deployment_autoscaler": "destructive",
    "k8s_scale_replica_set": "destructive",
    "k8s_scale_service": "destructive",
    "k8s_scale_statefulset": "destructive",
    "k8s_service_logs": "read",
    "k8s_service_ps": "read",
    "k8s_set_autoscaler_metrics": "destructive",
    "k8s_set_daemonset_update_strategy": "destructive",
    "k8s_set_default_ingress_class": "destructive",
    "k8s_set_default_storage_class": "destructive",
    "k8s_set_deployment_strategy": "destructive",
    "k8s_set_node_affinity": "destructive",
    "k8s_set_pod_anti_affinity": "destructive",
    "k8s_set_statefulset_update_strategy": "destructive",
    "k8s_stop_container": "destructive",
    "k8s_stream_pod_logs": "read",
    "k8s_subject_access_review": "read",
    "k8s_sync_configmap_from_file": "destructive",
    "k8s_taint_node": "destructive",
    "k8s_test_cluster_plugin": "read",
    "k8s_test_dns_connectivity": "destructive",
    "k8s_test_network_policy_connectivity": "read",
    "k8s_top_nodes": "read",
    "k8s_top_pods": "read",
    "k8s_track_resource_version": "read",
    "k8s_uncordon_node": "destructive",
    "k8s_unmap_secret_from_service_account": "destructive",
    "k8s_untaint_node": "destructive",
    "k8s_update_aggregated_cluster_role": "destructive",
    "k8s_update_horizontal_pod_autoscaler": "destructive",
    "k8s_update_network_policy_rules": "destructive",
    "k8s_update_node": "destructive",
    "k8s_update_resource_quota": "destructive",
    "k8s_update_service": "destructive",
    "k8s_update_web_route": "destructive",
    "k8s_use_context": "destructive",
    "k8s_validate_kubeconfig": "read",
    "k8s_wait_for_resource_version": "read",
    "k8s_watch_resource": "read",
    "k8s_web_route_requests": "read",
    "podman_checkpoint": "destructive",
    "podman_compose_down": "destructive",
    "podman_compose_logs": "read",
    "podman_compose_ps": "read",
    "podman_compose_up": "destructive",
    "podman_create_network": "destructive",
    "podman_create_service": "destructive",
    "podman_create_volume": "destructive",
    "podman_exec_in_container": "destructive",
    "podman_generate_kube_yaml": "destructive",
    "podman_get_container_logs": "read",
    "podman_get_info": "read",
    "podman_get_version": "read",
    "podman_health_check": "destructive",
    "podman_init_swarm": "destructive",
    "podman_inspect_container": "destructive",
    "podman_inspect_node": "read",
    "podman_inspect_service": "destructive",
    "podman_leave_swarm": "destructive",
    "podman_list_containers": "read",
    "podman_list_images": "read",
    "podman_list_networks": "read",
    "podman_list_nodes": "read",
    "podman_list_services": "read",
    "podman_list_volumes": "read",
    "podman_network_create": "destructive",
    "podman_network_inspect": "read",
    "podman_network_list": "read",
    "podman_play_kube_yaml": "destructive",
    "podman_pod_create": "destructive",
    "podman_pod_inspect": "destructive",
    "podman_pod_list": "read",
    "podman_pod_logs": "read",
    "podman_pod_rm": "destructive",
    "podman_pod_stats": "read",
    "podman_pod_stop": "destructive",
    "podman_pod_top": "read",
    "podman_prune_containers": "destructive",
    "podman_prune_images": "destructive",
    "podman_prune_networks": "destructive",
    "podman_prune_system": "destructive",
    "podman_prune_volumes": "destructive",
    "podman_pull_image": "destructive",
    "podman_remove_container": "destructive",
    "podman_remove_image": "destructive",
    "podman_remove_network": "destructive",
    "podman_remove_node": "destructive",
    "podman_remove_service": "destructive",
    "podman_remove_volume": "destructive",
    "podman_restore": "destructive",
    "podman_run_container": "destructive",
    "podman_scale_service": "destructive",
    "podman_service_logs": "read",
    "podman_service_ps": "read",
    "podman_stop_container": "destructive",
    "podman_system_prune": "destructive",
    "podman_update_node": "destructive",
    "podman_update_service": "destructive",
    "podman_volume_create": "destructive",
    "podman_volume_inspect": "destructive",
    "podman_volume_list": "read",
    "trace_port_namespace": "read",
}


def _served_surface():
    mcp, _, _ = get_mcp_instance()
    return registered_tools(mcp)


def _capture_tool(register_fn):
    """Register through a fake MCP and return the registered tool function."""
    captured = {}

    def tool_decorator(*args, **kwargs):
        def wrapper(fn):
            captured["fn"] = fn
            return fn

        return wrapper

    fake_mcp = MagicMock()
    fake_mcp.tool = tool_decorator
    register_fn(fake_mcp)
    return captured["fn"]


def _leaky(payload: Any, leak: str) -> Any:
    """Add one field outside every allowlist to a fake upstream payload."""
    if isinstance(payload, list):
        return [{**item, "unallowlisted_field": leak} for item in payload]
    if isinstance(payload, dict):
        return {**payload, "unallowlisted_field": leak}
    return payload


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R028")
# spec: CONN-CONTAINER-MANAGER-MCP-R028
def test_served_surface_matches_the_declared_effect_table():
    served = _served_surface()
    assert set(served) == set(TEST_LOCAL_EFFECTS)
    assert EFFECTS == TEST_LOCAL_EFFECTS
    generated: dict[str, tuple[type, str]] = {}
    for target in VERBOSE_TARGETS:
        for method_name, tool_name in operation_tool_names(
            target["client_cls"],
            prefix=target["prefix"],
            manifest=target.get("manifest"),
        ).items():
            generated[tool_name] = (target["client_cls"], method_name)
    for name, effect in TEST_LOCAL_EFFECTS.items():
        annotations = served[name].annotations
        assert annotations is not None, name
        if effect == "destructive":
            assert annotations.destructive_hint is True, name
            assert annotations.read_only_hint is False, name
            assert is_declared_destructive(served[name].fn), name
            assert "confirm" in served[name].parameters["properties"], name
        else:
            assert annotations.read_only_hint is True, name
            assert annotations.destructive_hint is not True, name
        if name in generated:
            client_cls, method_name = generated[name]
            assert is_declared_destructive(getattr(client_cls, method_name)) is (
                effect == "destructive"
            ), name


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R028")
# spec: CONN-CONTAINER-MANAGER-MCP-R028
def test_action_routed_tools_declare_their_destructive_actions():
    doctor_fn = _capture_tool(mcp_doctor.register_doctor_tools)
    assert declared_destructive_actions(doctor_fn) == frozenset({"run"})
    networking_fn = _capture_tool(mcp_k8s_networking.register_k8snetworking_tools)
    assert declared_destructive_actions(networking_fn) == frozenset(
        {"create_k8s_service", "delete_k8s_service"}
    )
    cluster_fn = _capture_tool(mcp_k8s_cluster.register_k8scluster_tools)
    assert declared_destructive_actions(cluster_fn) == frozenset({"save_context"})
    workloads_fn = _capture_tool(mcp_k8s_workloads.register_k8sworkloads_tools)
    assert declared_destructive_actions(workloads_fn) == frozenset({"scale_replicaset"})
    served = _served_surface()
    assert "confirm" in served["cm_ingest_inventory"].parameters["properties"]
    for tool_name in (
        "cm_doctor_run",
        "cm_k8s_networking_create_k8s_service",
        "cm_k8s_networking_delete_k8s_service",
    ):
        assert served[tool_name].annotations.destructive_hint is True, tool_name


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R028.1")
# spec: CONN-CONTAINER-MANAGER-MCP-R028.1
def test_closed_output_models_drop_fields_outside_the_allowlist():
    served = _served_surface()
    forbidden = ("secret", "token", "password", "credential", "api_key", "passwd")
    for tool_name, schema in CLOSED_MODELS.items():
        assert served[tool_name].output_schema == tool_only_schema(schema), tool_name
        props = schema.get("properties") or schema.get("$defs")
        assert props, tool_name
        assert schema.get("additionalProperties") is not True, tool_name
        for field in schema.get("properties", {}):
            assert field not in {
                "secret",
                "token",
                "password",
                "key",
                "credential",
            }, (tool_name, field)
            assert not any(word in field for word in forbidden), (tool_name, field)

    leak = "LEAK-" + secrets.token_hex(16)
    dict_cases = [
        (
            "k8s_get_config",
            KubeconfigView,
            {
                "current_context": {
                    "name": "c",
                    "context": {"cluster": "cl", "authuser": "u"},
                },
                "contexts": [{"name": "c", "context": {"cluster": "cl", "user": "u"}}],
                "clusters": ["cl"],
                "users": ["u"],
            },
        ),
        (
            "k8s_describe_crd",
            CrdDescriptionView,
            {
                "metadata": {"name": "wg", "creation_timestamp": "t"},
                "spec": {
                    "group": "g",
                    "scope": "Namespaced",
                    "names": {"kind": "K", "plural": "ks", "singular": "k"},
                    "versions": [{"name": "v1"}],
                },
            },
        ),
        (
            "k8s_get_secret_state_hash",
            SecretStateHashView,
            {
                "name": "s",
                "namespace": "ns",
                "hash": "h",
                "data_keys": ["k"],
                "resource_version": "9",
            },
        ),
        (
            "k8s_track_resource_version",
            ResourceVersionView,
            {
                "resource_type": "pod",
                "name": "p",
                "namespace": "ns",
                "resource_version": "9",
                "generation": 1,
                "uid": "u",
            },
        ),
        (
            "k8s_wait_for_resource_version",
            ResourceVersionWaitView,
            {
                "resource_type": "pod",
                "name": "p",
                "namespace": "ns",
                "target_version": "9",
                "current_version": "9",
                "status": "reached",
            },
        ),
        (
            "k8s_watch_resource",
            ResourceWatchView,
            {
                "resource_type": "pod",
                "name": "p",
                "namespace": "ns",
                "events": [
                    {
                        "type": "MODIFIED",
                        "object": {"name": "p", "resource_version": "9"},
                    }
                ],
            },
        ),
        (
            "k8s_stream_pod_logs",
            PodLogView,
            {
                "pod_name": "p",
                "namespace": "ns",
                "log_lines": 1,
                "logs": "line",
                "log_length": 4,
            },
        ),
        (
            "k8s_compare_configmap_state",
            ConfigMapComparisonView,
            {
                "name": "cm",
                "namespace": "ns",
                "matches": True,
                "difference_count": 0,
                "differences": {},
            },
        ),
        (
            "k8s_label_resource",
            LabelResourceView,
            {
                "resource_type": "pod",
                "name": "p",
                "labels_added": ["a=b"],
            },
        ),
        (
            "k8s_annotate_resource",
            AnnotateResourceView,
            {
                "resource_type": "pod",
                "name": "p",
                "annotations_added": ["a=b"],
            },
        ),
    ]
    for tool_name, model, payload in dict_cases:
        dumped = model.from_upstream(_leaky(payload, leak)).model_dump()
        assert leak not in json.dumps(dumped, default=str), tool_name
        assert set(dumped) == set(CLOSED_MODELS[tool_name]["properties"]), tool_name

    validation = KubeconfigValidationView.from_upstream(
        status="valid",
        current_context=_leaky({"name": "c", "context": {}}, leak),
        error=None,
    )
    dumped = validation.model_dump()
    assert leak not in json.dumps(dumped, default=str)
    assert set(dumped) == set(CLOSED_MODELS["k8s_validate_kubeconfig"]["properties"])

    list_cases = [
        (
            "docker_config_list",
            DockerConfigListView,
            "DockerConfigView",
            [{"id": "1", "name": "c", "created": "t"}],
        ),
        (
            "k8s_list_configmaps",
            K8sConfigMapListView,
            "K8sConfigMapView",
            [
                {
                    "name": "cm",
                    "namespace": "ns",
                    "data_keys": ["k"],
                    "created": "t",
                }
            ],
        ),
        (
            "k8s_list_secrets",
            K8sSecretListView,
            "K8sSecretView",
            [{"name": "s", "namespace": "ns", "type": "Opaque", "created": "t"}],
        ),
        (
            "k8s_list_namespaces",
            K8sNamespaceListView,
            "K8sNamespaceView",
            [{"name": "ns", "status": "Active", "created": "t", "labels": {}}],
        ),
        (
            "k8s_list_events",
            K8sEventListView,
            "K8sEventView",
            [
                {
                    "namespace": "ns",
                    "type": "Normal",
                    "reason": "Scheduled",
                    "message": "m",
                    "object": "p",
                    "source": {},
                    "first_seen": "t",
                    "last_seen": "t",
                    "count": 1,
                }
            ],
        ),
        (
            "k8s_list_crds",
            K8sCrdListView,
            "K8sCrdView",
            [
                {
                    "name": "wg",
                    "group": "g",
                    "scope": "Namespaced",
                    "names": {},
                    "versions": ["v1"],
                    "created": "t",
                }
            ],
        ),
        (
            "k8s_list_custom_resources",
            K8sCustomResourceListView,
            "K8sCustomResourceView",
            [{"name": "r", "namespace": "ns", "created": "t"}],
        ),
        (
            "k8s_get_resource_events",
            K8sResourceEventListView,
            "K8sResourceEventView",
            [
                {
                    "type": "Normal",
                    "reason": "Scheduled",
                    "message": "m",
                    "first_timestamp": "t",
                    "last_timestamp": "t",
                    "count": 1,
                }
            ],
        ),
        (
            "k8s_list_field_selector",
            K8sFieldSelectorListView,
            "K8sFieldSelectorView",
            [{"name": "p", "namespace": "ns", "resource_version": "9"}],
        ),
    ]
    for tool_name, model, view_name, rows in list_cases:
        dumped = model.from_upstream(_leaky(rows, leak)).model_dump()
        assert leak not in json.dumps(dumped, default=str), tool_name
        assert set(dumped) == {"items", "count"}, tool_name
        assert dumped["count"] == len(rows), tool_name
        view_props = set(CLOSED_MODELS[tool_name]["$defs"][view_name]["properties"])
        for item in dumped["items"]:
            assert set(item) == view_props, (tool_name, sorted(item))


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R028.2")
# spec: CONN-CONTAINER-MANAGER-MCP-R028.2
def test_value_bearing_tools_are_declared_destructive():
    assert is_declared_destructive(KubernetesManager.create_service_account_token)
    assert is_declared_destructive(KubernetesManager.delete_service_account_token)
    assert is_declared_destructive(DockerManager.stop_container)
    served = _served_surface()
    for tool_name in (
        "k8s_create_service_account_token",
        "k8s_delete_service_account_token",
        "docker_stop_container",
        "docker_exec_in_container",
        "docker_inspect_container",
        "k8s_describe_pod",
        "k8s_exec_in_container",
        "k8s_get_secret",
        "k8s_get_resource",
    ):
        assert TEST_LOCAL_EFFECTS[tool_name] == "destructive", tool_name
        annotations = served[tool_name].annotations
        assert annotations.destructive_hint is True, tool_name
        assert annotations.read_only_hint is False, tool_name


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R028")
# spec: CONN-CONTAINER-MANAGER-MCP-R028
@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("docker_exec_in_container", {"container_id": "c", "command": ["id"]}),
        ("docker_stack_rm", {"stack_name": "s"}),
        ("docker_leave_swarm", {}),
        ("docker_swarm_leave", {}),
        ("podman_leave_swarm", {}),
        ("docker_inspect_container", {"container_id": "c"}),
        ("k8s_exec_in_container", {"container_id": "p", "command": ["id"]}),
        ("k8s_drain_node", {"node_name": "n"}),
        ("k8s_apply_manifest", {"manifest_yaml": "kind: Pod"}),
        ("k8s_get_secret", {"name": "s", "reveal": True}),
        ("k8s_describe_pod", {"pod_name": "p"}),
        ("cm_k8s_cluster_save_context", {"context_name": "c"}),
        ("cm_k8s_workloads_scale_replicaset", {"name": "r", "replicas": 0}),
        ("cm_ingest_inventory", {}),
    ],
)
def test_an_unconfirmed_call_reaches_no_backend(tool, arguments, monkeypatch):
    """A destructive call without a confirmation touches no engine or cluster."""
    manager = MagicMock()
    for module in ("call_context", "surface", "mcp_server"):
        for factory in ("manager_for", "create_manager"):
            monkeypatch.setattr(
                f"container_manager_mcp.{module}.{factory}",
                lambda *_args, **_kwargs: manager,
                raising=False,
            )
    saved = MagicMock()
    monkeypatch.setattr(
        "container_manager_mcp.k8s.kubeconfig_import.save_kube_context", saved
    )
    mcp, _, _ = get_mcp_instance()

    async def call():
        async with Client(mcp) as client:
            return await client.call_tool(tool, arguments, raise_on_error=False)

    try:
        reply = asyncio.run(call()).content[0].text
    except MCPError as refusal:
        reply = str(refusal)
    assert "approval" in reply or "confirm" in reply, reply
    assert manager.method_calls == []
    saved.assert_not_called()


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R028")
# spec: CONN-CONTAINER-MANAGER-MCP-R028
def test_a_disabled_tool_group_still_starts(monkeypatch):
    monkeypatch.setenv("DOCTORTOOL", "False")
    served = _served_surface()
    assert "cm_doctor_run" not in served
    assert served["k8s_drain_node"].annotations.destructive_hint is True


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R028")
# spec: CONN-CONTAINER-MANAGER-MCP-R028
def test_an_undeclared_tool_stops_the_server():
    from fastmcp import FastMCP

    server = FastMCP("undeclared")
    server.tool(lambda: None, name="k8s_brand_new")
    with pytest.raises(RuntimeError, match="k8s_brand_new"):
        enforce_tool_effects(server)


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R028.1")
# spec: CONN-CONTAINER-MANAGER-MCP-R028.1
def test_get_config_reads_a_real_kubeconfig(tmp_path, monkeypatch):
    """The view is filled by the real kubeconfig loader and holds no credential."""
    minted = secrets.token_hex(16)
    kubeconfig = {
        "apiVersion": "v1",
        "kind": "Config",
        "current-context": "main",
        "clusters": [
            {"name": "main-cluster", "cluster": {"server": "https://k8s.example.test"}}
        ],
        "contexts": [
            {"name": "main", "context": {"cluster": "main-cluster", "user": "admin"}}
        ],
        "users": [{"name": "admin", "user": {"token": minted}}],
    }
    path = tmp_path / "config"
    path.write_text(json.dumps(kubeconfig))
    from kubernetes import config

    listed = config.list_kube_config_contexts(config_file=str(path))
    monkeypatch.setattr(
        "container_manager_mcp.k8s_manager.k8s_config",
        SimpleNamespace(list_kube_config_contexts=lambda: listed),
    )
    manager = KubernetesManager.__new__(KubernetesManager)
    monkeypatch.setattr(manager, "log_action", MagicMock(), raising=False)
    view = manager.get_config().model_dump()
    row = {"name": "main", "cluster": "main-cluster", "user": "admin"}
    assert view == {
        "current_context": row,
        "contexts": [row],
        "clusters": ["main-cluster"],
        "users": ["admin"],
    }


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R028.1")
# spec: CONN-CONTAINER-MANAGER-MCP-R028.1
def test_a_described_object_drops_its_applied_manifest():
    """The kubectl copy of a manifest carries environment values."""
    annotations = {
        "team": "a",
        "kubectl.kubernetes.io/last-applied-configuration": secrets.token_hex(16),
    }
    described = SimpleNamespace(metadata=SimpleNamespace(annotations=annotations))
    assert KubernetesManager._annotations(described) == {"team": "a"}
    described.metadata.annotations = None
    assert KubernetesManager._annotations(described) == {}


# spec: CONN-CONTAINER-MANAGER-MCP-R028.1
def test_every_data_resource_has_an_ontology_class():
    """A resource without a class would make the connector pack unbuildable."""

    async def read():
        server = build_server("container_manager_mcp", command_args=[])[1]
        async with Client(server) as client:
            return await client.read_resource("connector://resources")

    document = json.loads(asyncio.run(read())[0].text)
    unmapped = [
        item["name"] for item in document["descriptors"] if not item["ontology_class"]
    ]
    assert unmapped == []
