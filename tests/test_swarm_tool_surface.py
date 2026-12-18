"""The swarm action tool serves one tool per action it owns, and no invented one.

The SDK reads the actions of an action-routed tool from its ``action`` argument,
including every quoted word in that argument's description. A quoted ``host`` in
the description once became a served tool ``cm_swarm_operations_host`` that took
no action and did nothing useful.
"""

import asyncio

import pytest

from container_manager_mcp.mcp_server import get_mcp_instance

# spec: CONN-CONTAINER-MANAGER-MCP-R029


@pytest.fixture(scope="module")
def served_tools():
    mcp = get_mcp_instance()[0]
    tools = asyncio.run(mcp.list_tools())
    return {t.name: t for t in (tools.values() if isinstance(tools, dict) else tools)}


def test_no_swarm_tool_is_invented_from_the_description(served_tools):
    assert "cm_swarm_operations_host" not in served_tools


def test_every_served_swarm_operations_tool_is_a_declared_action(served_tools):
    declared = {
        "init_swarm",
        "leave_swarm",
        "list_nodes",
        "membership",
        "inspect_node",
        "update_node",
        "remove_node",
        "list_services",
        "inspect_service",
        "create_service",
        "update_service",
        "scale_service",
        "service_ps",
        "service_logs",
        "remove_service",
    }
    served = {
        name.removeprefix("cm_swarm_operations_")
        for name in served_tools
        if name.startswith("cm_swarm_operations_")
    }
    assert served <= declared
    assert "membership" in served


def test_the_membership_tool_is_read_only(served_tools):
    tool = served_tools["cm_swarm_operations_membership"]
    assert tool.annotations.readOnlyHint is True
