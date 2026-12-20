"""MCP tools for Kubernetes networking operations.

Themed dispatcher covering ingress, ingress classes, network policies (incl.
CIDR / connectivity tests), endpoints/endpointslices, DNS debugging, and native
(core/v1) Services.
"""

import json
import logging
from collections.abc import Callable, Coroutine
from typing import Any, Literal

from fastmcp import Context, FastMCP
from pydantic import Field
from scion_sdk.mcp.concurrency import run_blocking
from scion_sdk.mcp.destructive import destructive_actions

from container_manager_mcp.container_manager import create_manager
from container_manager_mcp.mcp_server import ctx_log

_UNHANDLED = object()  # sentinel: this action doesn't belong to this dispatch group


async def _dispatch_ingress_action(
    action, manager, ns, ingress_name, ingress_spec, namespace
):
    if action == "list_ingress":
        return await run_blocking(manager.list_ingress, namespace=namespace)
    elif action == "create_ingress":
        if not ingress_name:
            return "Error: 'ingress_name' is required for create_ingress"
        ing_spec = json.loads(ingress_spec) if ingress_spec else None
        return await run_blocking(
            manager.create_ingress,
            name=ingress_name,
            namespace=namespace,
            spec=ing_spec,
        )
    elif action == "delete_ingress":
        if not ingress_name:
            return "Error: 'ingress_name' is required for delete_ingress"
        return await run_blocking(
            manager.delete_ingress, name=ingress_name, namespace=namespace
        )
    return _UNHANDLED


async def _dispatch_ingress_class_action(action, manager, ns, name, spec):
    if action == "list_ingress_classes":
        return await run_blocking(manager.list_ingress_classes)
    elif action == "describe_ingress_class":
        if not name:
            return "Error: 'name' is required for describe_ingress_class"
        return await run_blocking(manager.describe_ingress_class, name)
    elif action == "create_ingress_class":
        if not name or not spec:
            return "Error: 'name' and 'spec' are required for create_ingress_class"
        return await run_blocking(manager.create_ingress_class, name, spec)
    elif action == "set_default_ingress_class":
        if not name:
            return "Error: 'name' is required for set_default_ingress_class"
        return await run_blocking(manager.set_default_ingress_class, name)
    return _UNHANDLED


async def _create_networkpolicy_action(manager, netpol_name, namespace, netpol_spec):
    if not netpol_name:
        return "Error: 'netpol_name' is required for create_networkpolicy"
    np_spec = json.loads(netpol_spec) if netpol_spec else None
    return await run_blocking(
        manager.create_networkpolicy,
        name=netpol_name,
        namespace=namespace,
        spec=np_spec,
    )


async def _delete_networkpolicy_action(manager, netpol_name, namespace):
    if not netpol_name:
        return "Error: 'netpol_name' is required for delete_networkpolicy"
    return await run_blocking(
        manager.delete_networkpolicy, name=netpol_name, namespace=namespace
    )


async def _create_network_policy_with_cidr_action(manager, name, ns, spec):
    if not name or not spec:
        return (
            "Error: 'name' and 'spec' are required for create_network_policy_with_cidr"
        )
    return await run_blocking(manager.create_network_policy_with_cidr, name, ns, spec)


async def _update_network_policy_rules_action(manager, name, ns, rules):
    if not name or not rules:
        return "Error: 'name' and 'rules' are required for update_network_policy_rules"
    return await run_blocking(manager.update_network_policy_rules, name, ns, rules)


async def _test_network_policy_connectivity_action(manager, namespace, name):
    if not namespace or not name:
        return "Error: 'namespace' and 'name' (policy_name) are required for test_network_policy_connectivity"
    return await run_blocking(manager.test_network_policy_connectivity, namespace, name)


async def _dispatch_networkpolicy_action(
    action, manager, ns, name, namespace, netpol_name, netpol_spec, rules, spec
):
    if action == "list_networkpolicies":
        return await run_blocking(manager.list_networkpolicies, namespace=namespace)
    if action == "create_networkpolicy":
        return await _create_networkpolicy_action(
            manager, netpol_name, namespace, netpol_spec
        )
    if action == "delete_networkpolicy":
        return await _delete_networkpolicy_action(manager, netpol_name, namespace)
    if action == "create_network_policy_with_cidr":
        return await _create_network_policy_with_cidr_action(manager, name, ns, spec)
    if action == "update_network_policy_rules":
        return await _update_network_policy_rules_action(manager, name, ns, rules)
    if action == "test_network_policy_connectivity":
        return await _test_network_policy_connectivity_action(manager, namespace, name)
    return _UNHANDLED


async def _dispatch_endpoint_action(action, manager, ns, namespace):
    if action == "list_endpoints":
        return await run_blocking(manager.list_endpoints, namespace=namespace)
    elif action == "list_endpointslices":
        return await run_blocking(manager.list_endpointslices, namespace=namespace)
    return _UNHANDLED


_DNS_ACTIONS = {
    "check_dns_resolution": (
        ("namespace", "pod_name", "hostname"),
        "'namespace', 'pod_name', and 'hostname' are required for check_dns_resolution",
    ),
    "list_dns_endpoints": (
        ("namespace", "service_name"),
        "'namespace' and 'service_name' are required for list_dns_endpoints",
    ),
    "test_dns_connectivity": (
        ("namespace", "target"),
        "'namespace' and 'target' are required for test_dns_connectivity",
    ),
}


async def _dispatch_dns_action(
    action, manager, ns, hostname, namespace, pod_name, service_name, target
):
    """Dispatch a DNS-debug action via `_DNS_ACTIONS`; method name == action."""
    spec = _DNS_ACTIONS.get(action)
    if spec is None:
        return _UNHANDLED
    required, error_message = spec
    values = {
        "namespace": namespace,
        "pod_name": pod_name,
        "hostname": hostname,
        "service_name": service_name,
        "target": target,
    }
    if not all(values[name] for name in required):
        return f"Error: {error_message}"
    return await run_blocking(
        getattr(manager, action), *(values[name] for name in required)
    )


async def _dispatch_native_service_action(
    action,
    manager,
    ns,
    name,
    namespace,
    service_ports,
    service_selector,
    service_spec,
    service_type,
):
    if action == "list_k8s_services":
        return await run_blocking(manager.list_native_services, namespace=namespace)
    elif action == "get_k8s_service":
        if not name:
            return "Error: 'name' is required for get_k8s_service"
        return await run_blocking(manager.get_native_service, name, namespace)
    elif action == "create_k8s_service":
        if not name:
            return "Error: 'name' is required for create_k8s_service"
        return await run_blocking(
            manager.create_native_service,
            name=name,
            namespace=namespace,
            spec=service_spec,
            ports=service_ports,
            selector=service_selector,
            type=service_type,
        )
    elif action == "delete_k8s_service":
        if not name:
            return "Error: 'name' is required for delete_k8s_service"
        return await run_blocking(manager.delete_native_service, name, namespace)
    return _UNHANDLED


_ACTION_GROUPS: dict[str, str] = {
    "list_ingress": "ingress",
    "create_ingress": "ingress",
    "delete_ingress": "ingress",
    "list_ingress_classes": "ingress_class",
    "describe_ingress_class": "ingress_class",
    "create_ingress_class": "ingress_class",
    "set_default_ingress_class": "ingress_class",
    "list_networkpolicies": "networkpolicy",
    "create_networkpolicy": "networkpolicy",
    "delete_networkpolicy": "networkpolicy",
    "create_network_policy_with_cidr": "networkpolicy",
    "update_network_policy_rules": "networkpolicy",
    "test_network_policy_connectivity": "networkpolicy",
    "list_endpoints": "endpoint",
    "list_endpointslices": "endpoint",
    "check_dns_resolution": "dns",
    "list_dns_endpoints": "dns",
    "test_dns_connectivity": "dns",
    "list_k8s_services": "native_service",
    "get_k8s_service": "native_service",
    "create_k8s_service": "native_service",
    "delete_k8s_service": "native_service",
}

_GROUP_FUNCS: dict[str, Callable[..., Coroutine[Any, Any, Any]]] = {
    "ingress": _dispatch_ingress_action,
    "ingress_class": _dispatch_ingress_class_action,
    "networkpolicy": _dispatch_networkpolicy_action,
    "endpoint": _dispatch_endpoint_action,
    "dns": _dispatch_dns_action,
    "native_service": _dispatch_native_service_action,
}

_GROUP_PARAM_NAMES: dict[str, tuple[str, ...]] = {
    "ingress": (
        "ingress_name",
        "ingress_spec",
        "namespace",
    ),
    "ingress_class": (
        "name",
        "spec",
    ),
    "networkpolicy": (
        "name",
        "namespace",
        "netpol_name",
        "netpol_spec",
        "rules",
        "spec",
    ),
    "endpoint": ("namespace",),
    "dns": (
        "hostname",
        "namespace",
        "pod_name",
        "service_name",
        "target",
    ),
    "native_service": (
        "name",
        "namespace",
        "service_ports",
        "service_selector",
        "service_spec",
        "service_type",
    ),
}


def register_k8snetworking_tools(mcp: FastMCP):
    # Row: CONN-CONTAINER-MANAGER-MCP-R028 -- create/delete_k8s_service are
    # writes under the fleet arbiter's name-token rule; the SDK-native
    # declaration flows through the split into the served destructiveHint.
    @mcp.tool(
        annotations={
            "title": "Kubernetes Networking Operations",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        tags={"kubernetes", "networking"},
    )
    @destructive_actions("create_k8s_service", "delete_k8s_service")
    async def cm_k8s_networking(
        action: Literal[
            # Ingress
            "list_ingress",
            "create_ingress",
            "delete_ingress",
            # Ingress classes
            "list_ingress_classes",
            "describe_ingress_class",
            "create_ingress_class",
            "set_default_ingress_class",
            # Network policies
            "list_networkpolicies",
            "create_networkpolicy",
            "delete_networkpolicy",
            "create_network_policy_with_cidr",
            "update_network_policy_rules",
            "test_network_policy_connectivity",
            # Endpoints
            "list_endpoints",
            "list_endpointslices",
            # DNS debugging
            "check_dns_resolution",
            "list_dns_endpoints",
            "test_dns_connectivity",
            # Native (core/v1) Services
            "list_k8s_services",
            "get_k8s_service",
            "create_k8s_service",
            "delete_k8s_service",
        ] = Field(
            description="Networking action to perform (ingress, ingress classes, network policies, endpoints, DNS, native services)."
        ),
        namespace: str | None = Field(
            default=None, description="Target namespace (default: from config)"
        ),
        ingress_name: str | None = Field(default=None, description="Ingress name"),
        ingress_spec: str | None = Field(
            default=None, description="Ingress spec as JSON string"
        ),
        netpol_name: str | None = Field(default=None, description="NetworkPolicy name"),
        netpol_spec: str | None = Field(
            default=None, description="NetworkPolicy spec as JSON string"
        ),
        name: str | None = Field(
            default=None,
            description="Resource name (ingress class, network policy, service)",
        ),
        spec: dict | None = Field(
            default=None,
            description="Specification for NetworkPolicy CIDR/rule and service ops",
        ),
        rules: list | None = Field(
            default=None,
            description="NetworkPolicy rules for update_network_policy_rules",
        ),
        pod_name: str | None = Field(
            default=None, description="Pod name for DNS operations"
        ),
        hostname: str | None = Field(
            default=None, description="Hostname for DNS resolution"
        ),
        service_name: str | None = Field(
            default=None, description="Service name for DNS endpoint lookup"
        ),
        target: str | None = Field(
            default=None, description="Target for DNS connectivity test"
        ),
        service_spec: dict | None = Field(
            default=None, description="Full spec dict for create_k8s_service"
        ),
        service_ports: list | None = Field(
            default=None, description="Ports list for create_k8s_service"
        ),
        service_selector: dict | None = Field(
            default=None, description="Selector for create_k8s_service"
        ),
        service_type: str = Field(
            default="ClusterIP", description="Service type for create_k8s_service"
        ),
        manager_type: str | None = Field(
            default=None,
            description="Container manager: kubernetes (default: auto-detect)",
        ),
        confirm: bool = Field(
            default=False,
            description="Confirm a destructive action without elicitation.",
        ),
        ctx: Context | None = None,
    ) -> dict | list | str:
        """Manage Kubernetes networking (ingress, ingress classes, network policies, endpoints, DNS, native services)."""
        manager = create_manager(manager_type or "kubernetes")
        if ctx:
            ctx_log(ctx, logging.INFO, f"Executing cm_k8s_networking: {action}")

        try:
            ns = namespace or getattr(manager, "namespace", namespace)

            group = _ACTION_GROUPS.get(action)
            if group is None:
                return f"Error: Unknown action '{action}'"
            all_values = {
                "hostname": hostname,
                "ingress_name": ingress_name,
                "ingress_spec": ingress_spec,
                "name": name,
                "namespace": namespace,
                "netpol_name": netpol_name,
                "netpol_spec": netpol_spec,
                "pod_name": pod_name,
                "rules": rules,
                "service_name": service_name,
                "service_ports": service_ports,
                "service_selector": service_selector,
                "service_spec": service_spec,
                "service_type": service_type,
                "spec": spec,
                "target": target,
            }
            group_kwargs = {n: all_values[n] for n in _GROUP_PARAM_NAMES[group]}
            return await _GROUP_FUNCS[group](action, manager, ns, **group_kwargs)
        except Exception as e:
            if ctx:
                ctx_log(
                    ctx, logging.ERROR, f"Error executing {action}: {type(e).__name__}"
                )
            return f"Error executing {action}: {type(e).__name__}"
