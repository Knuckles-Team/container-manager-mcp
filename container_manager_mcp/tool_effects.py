"""The one declared mechanism for served tool effects (R028 family).

Rows: CONN-CONTAINER-MANAGER-MCP-R028, CONN-CONTAINER-MANAGER-MCP-R028.1,
CONN-CONTAINER-MANAGER-MCP-R028.2.

One explicit table gives every served tool its effect. A tool that changes a
cluster, an engine, a host or the graph is ``destructive``, whatever its name
says. So is a read that returns a value which can be a secret: a Secret with
``reveal``, a pod or container with its environment, a manifest, a ConfigMap
difference, a service-account token. Every other tool is ``read``.

At import the table declares the manager methods with the SDK
``destructive_operation``, so registration serves the hint and the runtime
confirmation. After registration :func:`enforce_tool_effects` refuses to start
when a served tool is not in the table or a destructive one is served without
that confirmation. A tool of a switched-off group is simply not served.

The closed models of R028.1 are served as ``output_schema``, so a new upstream
field cannot leak through a configuration read.
"""

from typing import Any

from scion_sdk.mcp.destructive import destructive_operation
from scion_sdk.mcp.method_tools import operation_tool_names
from scion_sdk.mcp.tool_surface import registered_tools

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

EFFECTS: dict[str, str] = {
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

#: The closed named output models (R028.1), served as ``output_schema``.
#: Every schema carries top-level ``properties``; a list model adds ``count``.
CLOSED_MODELS: dict[str, dict[str, Any]] = {
    "docker_config_list": DockerConfigListView.model_json_schema(),
    "k8s_annotate_resource": AnnotateResourceView.model_json_schema(),
    "k8s_compare_configmap_state": ConfigMapComparisonView.model_json_schema(),
    "k8s_describe_crd": CrdDescriptionView.model_json_schema(),
    "k8s_get_config": KubeconfigView.model_json_schema(),
    "k8s_get_resource_events": K8sResourceEventListView.model_json_schema(),
    "k8s_get_secret_state_hash": SecretStateHashView.model_json_schema(),
    "k8s_label_resource": LabelResourceView.model_json_schema(),
    "k8s_list_configmaps": K8sConfigMapListView.model_json_schema(),
    "k8s_list_crds": K8sCrdListView.model_json_schema(),
    "k8s_list_custom_resources": K8sCustomResourceListView.model_json_schema(),
    "k8s_list_events": K8sEventListView.model_json_schema(),
    "k8s_list_field_selector": K8sFieldSelectorListView.model_json_schema(),
    "k8s_list_namespaces": K8sNamespaceListView.model_json_schema(),
    "k8s_list_secrets": K8sSecretListView.model_json_schema(),
    "k8s_stream_pod_logs": PodLogView.model_json_schema(),
    "k8s_track_resource_version": ResourceVersionView.model_json_schema(),
    "k8s_validate_kubeconfig": KubeconfigValidationView.model_json_schema(),
    "k8s_wait_for_resource_version": ResourceVersionWaitView.model_json_schema(),
    "k8s_watch_resource": ResourceWatchView.model_json_schema(),
}


#: Field names from which the SDK recognises a record.
_RECORD_KEYS = frozenset({"id", "key", "name", "number", "slug", "uuid"})


def tool_only_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """The same schema, not offered to the graph as a data resource.

    The SDK turns every read whose schema describes keyed records into a data
    resource, and refuses the connector pack when no ontology class matches.
    A closed reply is for the caller; publishing its records to the graph is a
    separate decision. ``allOf`` with one member means the same to a client and
    keeps the read out of that derivation.
    """
    properties = {
        name: {"allOf": [value]}
        if value.get("type") == "array" or name in _RECORD_KEYS or name.endswith("_id")
        else value
        for name, value in schema["properties"].items()
    }
    return {**schema, "properties": properties}


def _declare_manager_methods() -> None:
    """Declare every manager method whose served tool is table-destructive.

    Runs at import time so the declaration flows through registration:
    ``register_method_tools`` reads ``is_declared_destructive`` (and the
    manifest) while building each tool's annotations.
    """
    for target in VERBOSE_TARGETS:
        client_cls = target["client_cls"]
        names = operation_tool_names(
            client_cls, prefix=target["prefix"], manifest=target.get("manifest")
        )
        for method_name, tool_name in names.items():
            if EFFECTS.get(tool_name) == "destructive":
                destructive_operation(getattr(client_cls, method_name))


def enforce_tool_effects(mcp: Any) -> None:
    """Make the served surface match the declared effect table, fail-closed."""
    served = registered_tools(mcp)
    undeclared = sorted(set(served) - set(EFFECTS))
    if undeclared:
        raise RuntimeError(
            f"tool_effects: served tools with no declared effect: {undeclared}"
        )
    for name, tool in served.items():
        destructive = EFFECTS[name] == "destructive"
        annotations = tool.annotations
        if annotations is None:
            raise RuntimeError(f"tool_effects: {name} is served without annotations")
        if destructive:
            if (
                annotations.destructive_hint is not True
                or "confirm" not in tool.parameters["properties"]
            ):
                raise RuntimeError(
                    f"tool_effects: {name} is destructive but is served without "
                    "the confirmation; the declaration did not reach it"
                )
            destructive_operation(tool.fn)
        annotations.read_only_hint = not destructive
        annotations.destructive_hint = destructive
        if name in CLOSED_MODELS:
            tool.output_schema = tool_only_schema(CLOSED_MODELS[name])
        elif (tool.output_schema or {}).get("x-fastmcp-wrap-result"):
            # A union return hint yields one ``result`` field of any shape.
            # That describes nothing, so serve no schema, as the SDK does for
            # the open dict and list replies of the manager methods.
            tool.output_schema = None


def enforce_registered_surface(context: Any) -> None:
    """Connector extra-registration adapter for :func:`enforce_tool_effects`."""
    enforce_tool_effects(context.server)


_declare_manager_methods()
