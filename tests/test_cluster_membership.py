"""Membership probes for the inventory build (rows R025.2/.3/.4, rollup R025)."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastmcp import Client

from container_manager_mcp import membership
from container_manager_mcp.mcp_server import get_mcp_instance

#: Two swarm nodes as ``DockerManager.list_nodes`` returns them.
SWARM_RECORDS = [
    {
        "id": "abc123def456",
        "node_id": "full-node-id-1",
        "hostname": "worker-a",
        "name": "worker-a",
        "addresses": ["192.0.2.10"],
        "role": "worker",
        "status": "ready",
        "availability": "active",
    },
    {
        "id": "789ghi012j34",
        "node_id": "full-node-id-2",
        "hostname": "worker-b",
        "name": "worker-b",
        "addresses": [],
        "role": "worker",
        "status": "down",
        "availability": "drain",
    },
]
SWARM_TASK_COUNTS = {"full-node-id-1": 3}

NODE_FIELDS = {
    "name",
    "addresses",
    "system_uuid",
    "ready",
    "availability",
    "workload_count",
    "disk_pressure",
    "memory_pressure",
}


def _k8s_node(
    name,
    *,
    unschedulable=False,
    ready=True,
    disk=False,
    memory=False,
    system_uuid="uuid-1",
    addresses=("192.0.2.20",),
):
    return SimpleNamespace(
        metadata=SimpleNamespace(name=name),
        spec=SimpleNamespace(unschedulable=unschedulable),
        status=SimpleNamespace(
            conditions=[
                SimpleNamespace(type="Ready", status="True" if ready else "False"),
                SimpleNamespace(
                    type="DiskPressure", status="True" if disk else "False"
                ),
                SimpleNamespace(
                    type="MemoryPressure", status="True" if memory else "False"
                ),
            ],
            addresses=[SimpleNamespace(address=a) for a in addresses],
            node_info=SimpleNamespace(system_uuid=system_uuid),
        ),
    )


def _k8s_pod(node_name, *, owner_kind=None, static=False):
    annotations = {"kubernetes.io/config.source": "file"} if static else {}
    return SimpleNamespace(
        spec=SimpleNamespace(node_name=node_name),
        metadata=SimpleNamespace(
            owner_references=[SimpleNamespace(kind=owner_kind)] if owner_kind else [],
            annotations=annotations,
        ),
    )


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R025.2")
def test_membership_payload_matches_the_probe_schema():
    """Both orchestrators map onto the arbora probe schema."""
    swarm = membership.payload(
        "swarm", True, membership.swarm_nodes(SWARM_RECORDS, SWARM_TASK_COUNTS)
    )
    assert swarm["schema"] == "inventory-probe-membership/v1"
    assert swarm["orchestrator"] == "swarm"
    assert swarm["configured"] is True
    assert len(swarm["nodes"]) == 2
    first = swarm["nodes"][0]
    assert set(first) == NODE_FIELDS
    assert first["name"] == "worker-a"
    assert first["addresses"] == ["192.0.2.10"]
    assert first["system_uuid"] is None  # a swarm node carries none
    assert first["ready"] is True
    assert first["availability"] == "active"
    assert first["workload_count"] == 3  # running tasks on the node
    assert first["disk_pressure"] is False
    assert first["memory_pressure"] is False
    assert swarm["nodes"][1]["ready"] is False
    assert swarm["nodes"][1]["workload_count"] == 0

    pods = [
        _k8s_pod("worker-c"),  # counts
        _k8s_pod("worker-c", owner_kind="DaemonSet"),  # node-level daemon
        _k8s_pod("worker-c", static=True),  # kubelet static pod
        _k8s_pod("worker-d"),  # not on this node
    ]
    k8s = membership.payload(
        "kubernetes",
        True,
        membership.k8s_nodes([_k8s_node("worker-c", disk=True, memory=False)], pods),
    )
    assert k8s["schema"] == "inventory-probe-membership/v1"
    assert k8s["orchestrator"] == "kubernetes"
    assert k8s["configured"] is True
    node = k8s["nodes"][0]
    assert set(node) == NODE_FIELDS
    assert node["name"] == "worker-c"
    assert node["addresses"] == ["192.0.2.20"]
    assert node["system_uuid"] == "uuid-1"
    assert node["ready"] is True
    assert node["availability"] == "active"
    assert node["workload_count"] == 1  # DaemonSet + static pods excluded
    assert node["disk_pressure"] is True
    assert node["memory_pressure"] is False


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R025.2")
def test_cordoned_and_drained_nodes_map_to_availability():
    """unschedulable maps to cordoned; swarm availability passes through."""
    payload = membership.payload(
        "kubernetes",
        True,
        membership.k8s_nodes([_k8s_node("worker-c", unschedulable=True)], []),
    )
    assert payload["nodes"][0]["availability"] == "cordoned"

    records = [
        dict(SWARM_RECORDS[1], availability="pause"),
        dict(SWARM_RECORDS[0]),
    ]
    mapped = membership.swarm_nodes(records, {})
    assert mapped[0]["availability"] == "pause"
    assert mapped[1]["availability"] == "active"


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R025.2")
def test_unconfigured_cluster_returns_configured_false():
    """A node that is not in a swarm / a cluster the connector cannot read."""
    from container_manager_mcp.mcp.mcp_k8s_cluster import _k8s_membership_payload
    from container_manager_mcp.mcp_server import _membership_swarm_action

    class _NotASwarmManager:
        client = None

        def list_nodes(self):
            raise RuntimeError("This node is not part of a swarm")

    swarm = asyncio.run(_membership_swarm_action(_NotASwarmManager()))
    assert swarm["schema"] == "inventory-probe-membership/v1"
    assert swarm["orchestrator"] == "swarm"
    assert swarm["configured"] is False
    assert swarm["nodes"] == []

    class _UnreachableCore:
        def list_node(self):
            raise RuntimeError("no kubeconfig")

    class _NoClusterManager:
        core = _UnreachableCore()

    k8s = _k8s_membership_payload(_NoClusterManager())
    assert k8s["orchestrator"] == "kubernetes"
    assert k8s["configured"] is False
    assert k8s["nodes"] == []


class _FakeSwarmManager:
    def __init__(self):
        self.client = SimpleNamespace(
            tasks=SimpleNamespace(
                list=lambda **kwargs: [
                    SimpleNamespace(attrs={"NodeID": "full-node-id-1"}),
                    SimpleNamespace(attrs={"NodeID": "full-node-id-1"}),
                    SimpleNamespace(attrs={"NodeID": "full-node-id-2"}),
                ]
            )
        )

    def list_nodes(self):
        return [dict(record) for record in SWARM_RECORDS]


class _FakeK8sManager:
    core = SimpleNamespace(
        list_node=lambda: SimpleNamespace(
            items=[_k8s_node("worker-c", unschedulable=True)]
        ),
        list_pod_for_all_namespaces=lambda: SimpleNamespace(
            items=[
                _k8s_pod("worker-c"),
                _k8s_pod("worker-c", owner_kind="DaemonSet"),
                _k8s_pod("worker-c", static=True),
            ]
        ),
    )


def _served_membership_calls(swarm_result_holder, k8s_result_holder):
    """Call both served membership tools against fake managers."""

    async def call():
        server, _, _ = get_mcp_instance()
        with (
            patch(
                "container_manager_mcp.mcp_server.create_manager",
                return_value=_FakeSwarmManager(),
            ),
            patch(
                "container_manager_mcp.mcp.mcp_k8s_cluster.create_manager",
                return_value=_FakeK8sManager(),
            ),
        ):
            async with Client(server) as client:
                swarm = await client.call_tool(
                    "cm_swarm_operations_membership", {}, raise_on_error=False
                )
                k8s = await client.call_tool(
                    "cm_k8s_cluster_membership", {}, raise_on_error=False
                )
        swarm_result_holder.append(swarm)
        k8s_result_holder.append(k8s)

    asyncio.run(call())


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R025.3")
def test_both_tools_accept_the_membership_action():
    """Both tools' served surfaces accept the membership action."""
    from container_manager_mcp.mcp.mcp_k8s_cluster import _ACTION_GROUPS

    assert _ACTION_GROUPS.get("membership") == "membership"
    server_tools = asyncio.run(_served_tool_names())
    assert "cm_swarm_operations_membership" in server_tools
    assert "cm_k8s_cluster_membership" in server_tools

    swarm, k8s = [], []
    _served_membership_calls(swarm, k8s)
    assert not swarm[0].is_error
    assert not k8s[0].is_error


async def _served_tool_names():
    server, _, _ = get_mcp_instance()
    return sorted(tool.name for tool in await server._list_tools())


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R025")
@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R025.4")
def test_served_membership_actions_return_the_probe_schema():
    """Root proof: the served actions return the arbora probe schema."""
    swarm, k8s = [], []
    _served_membership_calls(swarm, k8s)

    for result, orchestrator in (
        (swarm[0], "swarm"),
        (k8s[0], "kubernetes"),
    ):
        assert not result.is_error
        payload = json.loads(result.content[0].text)
        assert payload["schema"] == "inventory-probe-membership/v1"
        assert payload["orchestrator"] == orchestrator
        assert payload["configured"] is True
        assert payload["nodes"]
        for node in payload["nodes"]:
            assert set(node) == NODE_FIELDS

    swarm_payload = json.loads(swarm[0].content[0].text)
    assert swarm_payload["nodes"][0]["workload_count"] == 2
    k8s_payload = json.loads(k8s[0].content[0].text)
    assert k8s_payload["nodes"][0]["availability"] == "cordoned"
    assert k8s_payload["nodes"][0]["workload_count"] == 1
