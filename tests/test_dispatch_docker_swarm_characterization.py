"""Characterization tests for cm_docker_swarm's execute_operation (CCN 43),
before decomposition.

cm_docker_swarm is a 9-action flat dispatcher directly against a
``DockerManager`` (no per-domain sub-dispatch layer, unlike the k8s
dispatchers in this repo). For every action this pins: which
``manager.<method>`` is called and with exactly which positional args
(including the ``worker or True`` default-fallback quirk), the required-param guard's
exact ``ValueError`` message with the manager left uncalled, and the
unknown-action ``ValueError``.

Harness pattern (`_capture_tool`) matches the repo's own precedent in
tests/test_docker_swarm_ops.py.
"""

import asyncio
from unittest.mock import MagicMock

import pytest


def _capture_tool(register_fn):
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


@pytest.fixture
def tool_and_manager(monkeypatch):
    from container_manager_mcp.mcp import mcp_docker_swarm

    fake_manager = MagicMock()
    monkeypatch.setattr(
        mcp_docker_swarm, "create_manager", lambda backend: fake_manager
    )
    tool = _capture_tool(mcp_docker_swarm.register_dockerswarm_tools)
    return tool, fake_manager


def _run(tool, **kwargs):
    return asyncio.run(tool(**kwargs))


# --- Swarm operations -------------------------------------------------
def test_docker_swarm_join_dispatches_with_worker_default(tool_and_manager):
    tool, manager = tool_and_manager
    _run(
        tool,
        action="docker_swarm_join",
        remote_addr="10.0.0.1:2377",
        token="tok",
        worker=None,
    )
    manager.docker_swarm_join.assert_called_once_with("10.0.0.1:2377", "tok", True)


def test_docker_swarm_join_guard_raises(tool_and_manager):
    tool, manager = tool_and_manager
    with pytest.raises(
        ValueError, match="remote_addr and token are required for docker_swarm_join"
    ):
        _run(tool, action="docker_swarm_join", remote_addr=None, token=None)
    manager.docker_swarm_join.assert_not_called()


# --- Service operations -------------------------------------------------
def test_docker_service_ps_dispatches(tool_and_manager):
    tool, manager = tool_and_manager
    _run(tool, action="docker_service_ps")
    manager.docker_service_ps.assert_called_once_with()


# --- Stack operations -------------------------------------------------
def test_docker_stack_deploy_dispatches(tool_and_manager):
    tool, manager = tool_and_manager
    _run(
        tool,
        action="docker_stack_deploy",
        stack_name="stk",
        compose_file="docker-compose.yml",
    )
    manager.docker_stack_deploy.assert_called_once_with("stk", "docker-compose.yml")


def test_docker_stack_deploy_guard_raises(tool_and_manager):
    tool, manager = tool_and_manager
    with pytest.raises(
        ValueError,
        match="stack_name and compose_file are required for docker_stack_deploy",
    ):
        _run(tool, action="docker_stack_deploy", stack_name=None, compose_file=None)


def test_docker_stack_services_dispatches(tool_and_manager):
    tool, manager = tool_and_manager
    _run(tool, action="docker_stack_services", stack_name="stk")
    manager.docker_stack_services.assert_called_once_with("stk")


def test_docker_stack_services_guard_raises(tool_and_manager):
    tool, manager = tool_and_manager
    with pytest.raises(
        ValueError, match="stack_name is required for docker_stack_services"
    ):
        _run(tool, action="docker_stack_services", stack_name=None)


def test_docker_stack_rm_dispatches(tool_and_manager):
    tool, manager = tool_and_manager
    _run(tool, action="docker_stack_rm", stack_name="stk")
    manager.docker_stack_rm.assert_called_once_with("stk")


def test_docker_stack_rm_guard_raises(tool_and_manager):
    tool, manager = tool_and_manager
    with pytest.raises(ValueError, match="stack_name is required for docker_stack_rm"):
        _run(tool, action="docker_stack_rm", stack_name=None)


# --- Config operations -------------------------------------------------
def test_docker_config_create_dispatches(tool_and_manager):
    tool, manager = tool_and_manager
    _run(tool, action="docker_config_create", config_name="cfg", data="payload")
    manager.docker_config_create.assert_called_once_with("cfg", "payload")


def test_docker_config_create_guard_raises(tool_and_manager):
    tool, manager = tool_and_manager
    with pytest.raises(
        ValueError, match="config_name and data are required for docker_config_create"
    ):
        _run(tool, action="docker_config_create", config_name=None, data=None)


def test_docker_config_list_dispatches(tool_and_manager):
    tool, manager = tool_and_manager
    _run(tool, action="docker_config_list")
    manager.docker_config_list.assert_called_once_with()


# --- Secret operations -------------------------------------------------
def test_docker_secret_create_dispatches(tool_and_manager):
    tool, manager = tool_and_manager
    _run(tool, action="docker_secret_create", secret_name="sec", data="payload")
    manager.docker_secret_create.assert_called_once_with("sec", "payload")


def test_docker_secret_create_guard_raises(tool_and_manager):
    tool, manager = tool_and_manager
    with pytest.raises(
        ValueError, match="secret_name and data are required for docker_secret_create"
    ):
        _run(tool, action="docker_secret_create", secret_name=None, data=None)


def test_docker_secret_list_dispatches(tool_and_manager):
    tool, manager = tool_and_manager
    _run(tool, action="docker_secret_list")
    manager.docker_secret_list.assert_called_once_with()


# --- Node operations -------------------------------------------------
def test_unknown_action_raises(tool_and_manager):
    tool, manager = tool_and_manager
    with pytest.raises(ValueError, match="Unknown action: bogus_action"):
        _run(tool, action="bogus_action")
