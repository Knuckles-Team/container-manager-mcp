"""Compose subprocesses target the manager's own daemon (row R021)."""

import subprocess
from unittest.mock import patch

import pytest
import yaml
from scion_sdk.identity import SYSTEM_ACTOR, use_actor


@pytest.fixture
def inventory(request, tmp_path, monkeypatch):
    """Point the real tunnel-manager HostManager at a flat inventory file."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    local = use_actor(SYSTEM_ACTOR)
    local.__enter__()
    request.addfinalizer(lambda: local.__exit__(None, None, None))
    path = tmp_path / "scion-sdk" / "inventory.yml"
    path.parent.mkdir()

    def write(hosts):
        path.write_text(yaml.safe_dump(hosts))
        return str(path)

    return write


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R021")
def test_compose_up_sets_docker_host_for_a_remote_manager(
    inventory, tmp_path, monkeypatch
):
    """A compose subprocess receives DOCKER_HOST for the manager's daemon.

    A manager built from a host alias runs ``docker compose`` against that
    remote daemon; a manager on the local socket keeps today's inherited
    environment. The compose file path is read where the connector runs.
    """
    from container_manager_mcp.container_manager import DockerManager

    monkeypatch.delenv("TUNNEL_INVENTORY", raising=False)
    inventory({"compose-host": {"hostname": "10.0.0.40", "user": "fixture-user"}})

    completed = subprocess.CompletedProcess(["docker"], 0, stdout="started", stderr="")
    compose_file = tmp_path / "compose.yml"
    compose_file.write_text("services: {}\n")

    with (
        patch("container_manager_mcp.container_manager.docker"),
        patch("container_manager_mcp.ssh_transport.OptionsFileSSHHTTPAdapter"),
        patch(
            "container_manager_mcp.container_manager.subprocess.run",
            return_value=completed,
        ) as run,
    ):
        manager = DockerManager(host="compose-host")
        manager.compose_up(str(compose_file))

    env = run.call_args.kwargs["env"]
    assert env["DOCKER_HOST"] == "ssh://fixture-user@10.0.0.40:22"
    # the compose file path stays a path on the machine that runs the connector
    assert str(compose_file) in run.call_args.args[0]

    # a local-socket manager keeps today's inherited environment
    with (
        patch("container_manager_mcp.container_manager.docker"),
        patch(
            "container_manager_mcp.container_manager.subprocess.run",
            return_value=completed,
        ) as run,
    ):
        local_manager = DockerManager()
        local_manager.compose_up(str(compose_file))

    assert run.call_args.kwargs["env"] is None
