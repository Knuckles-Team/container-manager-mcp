"""Discoverable remote-host targeting (cm_list_hosts + clear errors)."""

import importlib
from unittest.mock import patch

import pytest
import yaml
from scion_sdk.identity import SYSTEM_ACTOR, use_actor

from container_manager_mcp.container_manager import (
    DockerManager,
    list_inventory_hosts,
    resolve_host_from_inventory,
)


@pytest.fixture
def settings(monkeypatch):
    """A settings store the connector and tunnel-manager read instead of the environment.

    The process environment is never touched: the settings reader is replaced
    where each module calls it.
    """
    values: dict[str, str] = {}

    def setting(key, default=None, cast=None):
        return values.get(key, default)

    for target in (
        "scion_sdk.config",
        "container_manager_mcp.container_manager",
        "tunnel_manager.tunnel_manager",
        "tunnel_manager.proxy_security",
    ):
        monkeypatch.setattr(importlib.import_module(target), "setting", setting)
    return values


@pytest.fixture
def inventory(request, tmp_path, settings):
    """Point the real tunnel-manager HostManager at a flat inventory file."""
    settings["XDG_CONFIG_HOME"] = str(tmp_path)
    local = use_actor(SYSTEM_ACTOR)
    local.__enter__()
    request.addfinalizer(lambda: local.__exit__(None, None, None))
    path = tmp_path / "scion-sdk" / "inventory.yml"
    path.parent.mkdir()

    def write(hosts):
        path.write_text(yaml.safe_dump(hosts))
        return str(path)

    return write


def test_list_inventory_hosts_shapes_aliases(inventory):
    path = inventory(
        {
            "node-a": {"hostname": "10.0.0.20", "user": "fixture-user", "port": 22},
            "node-b": {"hostname": "10.0.0.10"},  # user/port default
        }
    )
    out = list_inventory_hosts()
    assert out["count"] == 2
    assert out["inventory_path"] == path
    assert out["hosts"]["node-a"]["hostname"] == "10.0.0.20"
    assert out["hosts"]["node-b"]["user"] is None  # no implicit account
    assert out["hosts"]["node-b"]["port"] == 22  # default


def test_list_inventory_hosts_empty(inventory):
    path = inventory({})
    assert list_inventory_hosts() == {
        "inventory_path": path,
        "count": 0,
        "hosts": {},
    }


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R003")
@pytest.mark.parametrize(
    ("configured_user", "expected_authority"),
    [("fixture-user", "fixture-user@"), (None, "")],
)
def test_docker_host_preserves_only_configured_user(
    inventory, configured_user, expected_authority
):
    item = {"hostname": "example.invalid", "port": 22}
    if configured_user is not None:
        item["user"] = configured_user
    inventory({"example-host": item})
    with patch("container_manager_mcp.container_manager.docker") as docker:
        DockerManager(host="example-host")
    docker.DockerClient.assert_called_once_with(
        base_url=f"ssh://{expected_authority}example.invalid:22"
    )


def test_resolve_unknown_host_lists_available(inventory):
    inventory({"node-a": {"hostname": "10.0.0.20"}})
    with pytest.raises(ValueError) as exc:
        resolve_host_from_inventory("does-not-exist")
    msg = str(exc.value)
    assert "node-a" in msg  # tells you what IS available
    assert "cm_list_hosts" in msg  # points at the discovery tool


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R004")
def test_tunnel_inventory_env_selects_the_shared_inventory(
    inventory, tmp_path, settings
):
    """A deployment mounts the shared inventory at ``$TUNNEL_INVENTORY`` (as
    tunnel-manager does); cm_list_hosts and host resolution must read it rather
    than the empty XDG default."""
    inventory({})  # the XDG default exists but is empty
    shared = tmp_path / "mounted" / "inventory.yml"
    shared.parent.mkdir()
    shared.write_text(yaml.safe_dump({"node-a": {"hostname": "10.0.0.20"}}))
    settings["TUNNEL_INVENTORY"] = str(shared)
    out = list_inventory_hosts()
    assert out["inventory_path"] == str(shared)
    assert out["count"] == 1
    assert resolve_host_from_inventory("node-a")["hostname"] == "10.0.0.20"


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R019")
def test_docker_host_passes_the_inventory_identity_file(
    inventory, tmp_path, settings, caplog
):
    """An inventory identity file reaches Docker over SSH as an options file.

    The manager renders an owner-only SSH options file naming the identity
    file with ``IdentitiesOnly yes``, hands it to the SSH transport, never
    logs its path or content, and removes it when the manager closes.
    """
    import logging
    import os
    import stat
    from pathlib import Path

    settings.pop("TUNNEL_INVENTORY", None)
    identity = tmp_path / "fixture_identity"
    identity.write_text("fixture key material, never a real key")
    inventory(
        {
            "remote-node": {
                "hostname": "10.0.0.30",
                "user": "fixture-user",
                "port": 22,
                "key_path": str(identity),
            }
        }
    )

    with (
        patch("container_manager_mcp.container_manager.docker") as docker,
        patch("container_manager_mcp.ssh_transport.OptionsFileSSHHTTPAdapter"),
        caplog.at_level(logging.DEBUG),
    ):
        manager = DockerManager(host="remote-node")

    path = manager._ssh_options_path
    assert path, "an identity file must produce an SSH options file"
    text = Path(path).read_text()
    assert f"IdentityFile {identity}" in text
    assert "IdentitiesOnly yes" in text
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600

    # the client is built against the remote daemon without a premature
    # paramiko connection; the options-file adapter takes over the transport
    docker.DockerClient.assert_called_once_with(
        base_url="ssh://fixture-user@10.0.0.30:22", use_ssh_client=True
    )
    # the path and content are never logged
    assert str(path) not in caplog.text
    assert "IdentityFile" not in caplog.text

    manager.close()
    assert not os.path.exists(path)

    # the adapter authenticates paramiko with exactly the inventory key
    from container_manager_mcp.container_manager import _write_ssh_options_file
    from container_manager_mcp.ssh_transport import OptionsFileSSHHTTPAdapter

    adapter_path = _write_ssh_options_file(resolve_host_from_inventory("remote-node"))
    assert adapter_path
    with patch("paramiko.SSHClient.connect") as connect:
        OptionsFileSSHHTTPAdapter("ssh://fixture-user@10.0.0.30:22", adapter_path)
    kwargs = connect.call_args.kwargs
    assert kwargs["key_filename"] == [str(identity)]
    assert kwargs["username"] == "fixture-user"
    os.unlink(adapter_path)


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R020")
def test_docker_host_passes_the_inventory_proxy_command(inventory, tmp_path, settings):
    """The inventory proxy command reaches Docker over SSH as ProxyCommand.

    A proxy command the tunnel-manager inventory refuses is refused here with
    the same typed error before any SSH process starts.
    """
    import os
    from pathlib import Path

    from tunnel_manager.proxy_security import ProxyCommandError

    settings.pop("TUNNEL_INVENTORY", None)
    bin_dir = tmp_path / "trusted-bin"
    bin_dir.mkdir()
    fake_ssh = bin_dir / ("ssh.exe" if os.name == "nt" else "ssh")
    fake_ssh.write_text("#!/bin/sh\nexit 0\n")
    fake_ssh.chmod(0o755)
    settings["TUNNEL_PROXY_TRUSTED_DIRS"] = str(bin_dir)

    inventory(
        {
            "tunnelled": {
                "hostname": "10.1.0.5",
                "user": "fixture-user",
                "port": 2222,
                "proxy_command": "ssh -W %h:%p jump.example.invalid",
            }
        }
    )

    with (
        patch("container_manager_mcp.container_manager.docker") as docker,
        patch("container_manager_mcp.ssh_transport.OptionsFileSSHHTTPAdapter"),
    ):
        manager = DockerManager(host="tunnelled")

    path = manager._ssh_options_path
    assert path, "a proxy command must produce an SSH options file"
    text = Path(path).read_text()
    assert "ProxyCommand " in text
    assert "jump.example.invalid" in text
    manager.close()
    assert not os.path.exists(path)

    inventory(
        {
            "refused": {
                "hostname": "10.1.0.6",
                "user": "fixture-user",
                "proxy_command": "ssh -F /evil/config target",
            }
        }
    )
    with patch("container_manager_mcp.container_manager.docker") as docker:
        with pytest.raises(ProxyCommandError):
            DockerManager(host="refused")
        docker.DockerClient.assert_not_called()


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R022")
def test_cm_list_hosts_text_names_the_resolved_inventory_path(
    inventory, tmp_path, settings
):
    """The served texts name the path ``inventory_path()`` resolves.

    The tool description and the ``list_inventory_hosts`` docstring name the
    ``$TUNNEL_INVENTORY`` variable only — no path the code does not read —
    while the failure hint is built from ``inventory_path()`` itself, for a
    set and an unset variable.
    """
    import asyncio
    import json

    from fastmcp import Client

    from container_manager_mcp.container_manager import (
        inventory_path,
        list_inventory_hosts,
    )
    from container_manager_mcp.mcp_server import get_mcp_instance

    server, _, _ = get_mcp_instance()

    async def description():
        tool = await server.get_tool("cm_list_hosts")
        return tool.description or ""

    async def failure_hint():
        with patch(
            "container_manager_mcp.mcp_server.list_inventory_hosts",
            side_effect=RuntimeError("fixture failure"),
        ):
            async with Client(server) as client:
                result = await client.call_tool(
                    "cm_list_hosts", {}, raise_on_error=False
                )
        return json.loads(result.content[0].text)["hint"]

    # the texts name the variable only; no path the code does not read
    desc = asyncio.run(description())
    assert "$TUNNEL_INVENTORY" in desc
    assert "inventory.yaml" not in desc
    assert "$TUNNEL_INVENTORY" in list_inventory_hosts.__doc__
    assert "inventory.yaml" not in list_inventory_hosts.__doc__

    # unset variable: the hint names the tunnel-manager default
    settings.pop("TUNNEL_INVENTORY", None)
    hint = asyncio.run(failure_hint())
    assert inventory_path() in hint
    assert "inventory.yaml" not in hint

    # set variable: the hint names the mounted shared inventory
    custom = tmp_path / "shared" / "inventory.yml"
    custom.parent.mkdir()
    settings["TUNNEL_INVENTORY"] = str(custom)
    assert inventory_path() == str(custom)
    hint = asyncio.run(failure_hint())
    assert str(custom) in hint
