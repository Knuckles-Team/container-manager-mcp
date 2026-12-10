"""Membership probes for the inventory build (rows R025.2/.3/.4).

Maps Swarm and Kubernetes cluster membership onto the arbora contract schema
``inventory-probe-membership/v1``: one read-only envelope per orchestrator
with the membership facts the arbora inventory build needs. Nothing here
mutates a cluster; an orchestrator that is not configured reports
``configured`` false and carries no nodes.
"""

from __future__ import annotations

from typing import Any

#: The arbora contract schema (specs/hosted-api-operations/contracts/
#: inventory-probe-membership.md in the arbora repository).
SCHEMA = "inventory-probe-membership/v1"


def payload(
    orchestrator: str, configured: bool, nodes: list[dict] | None = None
) -> dict[str, Any]:
    """The contract envelope; an unconfigured orchestrator carries no nodes."""
    return {
        "schema": SCHEMA,
        "orchestrator": orchestrator,
        "configured": configured,
        "nodes": list(nodes) if configured else [],
    }


def swarm_nodes(
    records: list[dict], running_task_counts: dict[str, int]
) -> list[dict[str, Any]]:
    """Map ``DockerManager.list_nodes`` records + running tasks per node.

    ``name`` is the node's ``Description.Hostname``, ``addresses`` its
    ``Status.Addr``, ``ready`` its ``Status.State == "ready"``, and
    ``availability`` its ``Spec.Availability``. ``workload_count`` counts
    the running tasks scheduled on the node; ``system_uuid`` is null — a
    swarm node carries none.
    """
    result: list[dict[str, Any]] = []
    for rec in records:
        node_id = rec.get("node_id") or rec.get("id") or ""
        result.append(
            {
                "name": rec.get("name") or rec.get("hostname") or "",
                "addresses": list(rec.get("addresses") or []),
                "system_uuid": None,
                "ready": rec.get("status") == "ready",
                "availability": rec.get("availability") or "unknown",
                "workload_count": int(running_task_counts.get(node_id, 0)),
                "disk_pressure": False,
                "memory_pressure": False,
            }
        )
    return result


def k8s_nodes(node_items: list, pod_items: list) -> list[dict[str, Any]]:
    """Map Kubernetes node objects + all pods onto the same node shape.

    ``addresses`` are the node's own addresses, ``system_uuid`` its
    ``status.nodeInfo.systemUUID``, ``ready`` its ``Ready`` condition, and
    ``spec.unschedulable`` maps to availability ``cordoned``. The two
    pressure conditions map to the two pressure flags. ``workload_count``
    counts the pods on the node that no DaemonSet owns and that are not
    kubelet static (mirror) pods.
    """
    result: list[dict[str, Any]] = []
    for node in node_items:
        name = node.metadata.name
        conditions = getattr(node.status, "conditions", None) or []
        addresses = [
            addr.address
            for addr in getattr(node.status, "addresses", None) or []
            if getattr(addr, "address", None)
        ]
        node_info = getattr(node.status, "node_info", None)
        result.append(
            {
                "name": name,
                "addresses": addresses,
                "system_uuid": getattr(node_info, "system_uuid", None)
                if node_info
                else None,
                "ready": _condition(conditions, "Ready"),
                "availability": "cordoned"
                if getattr(node.spec, "unschedulable", False)
                else "active",
                "workload_count": sum(
                    1
                    for pod in pod_items
                    if _pod_on(pod, name) and _counts_as_workload(pod)
                ),
                "disk_pressure": _condition(conditions, "DiskPressure"),
                "memory_pressure": _condition(conditions, "MemoryPressure"),
            }
        )
    return result


def _condition(conditions: list, type_name: str) -> bool:
    return any(
        getattr(c, "type", None) == type_name and getattr(c, "status", None) == "True"
        for c in conditions
    )


def _pod_on(pod, node_name: str) -> bool:
    spec = getattr(pod, "spec", None)
    return getattr(spec, "node_name", None) == node_name


def _counts_as_workload(pod) -> bool:
    """A pod counts unless a DaemonSet owns it or it is kubelet-static."""
    metadata = getattr(pod, "metadata", None)
    for owner in getattr(metadata, "owner_references", None) or []:
        if getattr(owner, "kind", None) == "DaemonSet":
            return False
    annotations = getattr(metadata, "annotations", None) or {}
    if any(str(key).startswith("kubernetes.io/config.") for key in annotations):
        return False  # kubelet static (mirror) pod
    return True
