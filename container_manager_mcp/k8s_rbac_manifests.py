"""Least-privilege Kubernetes role manifests, one per tool group (row R023).

The single source of truth: ``TOOL_GROUPS`` maps each served tool group to
explicit ``apiGroups``/``resources``/``verbs`` rules — never ``*``. The role
manifests under ``docs/k8s-roles/`` are rendered from this table, and
``container-manager-doctor`` probes each ``K8S_CONTEXTS`` entry against the
same table through ``auth_can_i`` (a SelfSubjectAccessReview), so the doctor
reports which groups a context's credential can actually reach. A deployment
may bind a different group set to each context; the probe reflects it.
"""

from __future__ import annotations

from typing import Any

#: The served tool groups, in report order.
TOOL_GROUPS: dict[str, list[dict[str, list[str]]]] = {
    "read-only": [
        {
            "apiGroups": [""],
            "resources": [
                "pods",
                "services",
                "endpoints",
                "namespaces",
                "nodes",
                "persistentvolumeclaims",
                "persistentvolumes",
                "events",
                "replicationcontrollers",
                "resourcequotas",
                "limitranges",
            ],
            "verbs": ["get", "list", "watch"],
        },
    ],
    "workloads": [
        {
            "apiGroups": [""],
            "resources": ["pods", "replicationcontrollers"],
            "verbs": [
                "get",
                "list",
                "watch",
                "create",
                "update",
                "patch",
                "delete",
            ],
        },
        {
            "apiGroups": ["apps"],
            "resources": ["deployments", "statefulsets", "daemonsets", "replicasets"],
            "verbs": [
                "get",
                "list",
                "watch",
                "create",
                "update",
                "patch",
                "delete",
            ],
        },
        {
            "apiGroups": ["batch"],
            "resources": ["jobs", "cronjobs"],
            "verbs": [
                "get",
                "list",
                "watch",
                "create",
                "update",
                "patch",
                "delete",
            ],
        },
    ],
    "config-and-secrets": [
        {
            "apiGroups": [""],
            "resources": ["configmaps", "secrets"],
            "verbs": [
                "get",
                "list",
                "watch",
                "create",
                "update",
                "patch",
                "delete",
            ],
        },
    ],
    "networking": [
        {
            "apiGroups": [""],
            "resources": ["services", "endpoints"],
            "verbs": [
                "get",
                "list",
                "watch",
                "create",
                "update",
                "patch",
                "delete",
            ],
        },
        {
            "apiGroups": ["networking.k8s.io"],
            "resources": ["ingresses", "ingressclasses", "networkpolicies"],
            "verbs": [
                "get",
                "list",
                "watch",
                "create",
                "update",
                "patch",
                "delete",
            ],
        },
        {
            "apiGroups": ["discovery.k8s.io"],
            "resources": ["endpointslices"],
            "verbs": ["get", "list", "watch"],
        },
        {
            "apiGroups": ["cert-manager.io"],
            "resources": ["certificates", "issuers", "clusterissuers"],
            "verbs": ["get", "list"],
        },
    ],
    "storage": [
        {
            "apiGroups": [""],
            "resources": ["persistentvolumeclaims", "persistentvolumes"],
            "verbs": [
                "get",
                "list",
                "watch",
                "create",
                "update",
                "patch",
                "delete",
            ],
        },
        {
            "apiGroups": ["storage.k8s.io"],
            "resources": ["storageclasses", "volumeattributesclasses"],
            "verbs": [
                "get",
                "list",
                "watch",
                "create",
                "update",
                "patch",
                "delete",
            ],
        },
    ],
    "rbac": [
        {
            "apiGroups": ["rbac.authorization.k8s.io"],
            "resources": [
                "roles",
                "rolebindings",
                "clusterroles",
                "clusterrolebindings",
            ],
            "verbs": [
                "get",
                "list",
                "watch",
                "create",
                "update",
                "patch",
                "delete",
            ],
        },
    ],
    "cluster": [
        {
            "apiGroups": [""],
            "resources": ["nodes"],
            "verbs": ["get", "list", "watch", "patch", "update"],
        },
        {
            "apiGroups": [""],
            "resources": ["namespaces"],
            "verbs": [
                "get",
                "list",
                "watch",
                "create",
                "update",
                "patch",
                "delete",
            ],
        },
    ],
}

#: One representative (verb, resource) per group for the ``auth_can_i`` probe.
#: ``auth_can_i`` reviews a single resource name, so each group is probed with
#: its first namespaced resource and a verb the group exists for.
PROBES: dict[str, tuple[str, str]] = {
    "read-only": ("get", "pods"),
    "workloads": ("create", "deployments"),
    "config-and-secrets": ("get", "configmaps"),
    "networking": ("get", "services"),
    "storage": ("get", "persistentvolumeclaims"),
    "rbac": ("get", "roles"),
    "cluster": ("patch", "nodes"),
}


def render_role(group: str) -> dict[str, Any]:
    """The least-privilege Role manifest for one tool group."""
    if group not in TOOL_GROUPS:
        raise KeyError(f"unknown tool group: {group}")
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {"name": f"container-manager-{group}"},
        "rules": [dict(rule) for rule in TOOL_GROUPS[group]],
    }


def render_all() -> dict[str, dict[str, Any]]:
    """Every shipped role manifest, keyed by tool group."""
    return {group: render_role(group) for group in TOOL_GROUPS}
