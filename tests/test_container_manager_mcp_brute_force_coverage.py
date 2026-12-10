import asyncio
import inspect
import logging
import subprocess
import sys
import types
from typing import Any
from unittest.mock import MagicMock, patch

import pytest


# Ensure 'docker' and 'podman' modules exist in sys.modules so patch() can resolve them
# even when docker-py or podman-py is not installed. The production code handles this
# with try/except ImportError, but unittest.mock.patch needs the parent module to be importable.
def _fake_module(name: str, **attributes: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    vars(module).update(attributes)
    return module


if "docker" not in sys.modules or not hasattr(sys.modules.get("docker"), "from_env"):
    _fake_docker_errors = _fake_module("docker.errors", DockerException=Exception)
    sys.modules["docker"] = _fake_module(
        "docker", from_env=MagicMock, errors=_fake_docker_errors
    )
    sys.modules["docker.errors"] = _fake_docker_errors

if "podman" not in sys.modules:
    _fake_errors = _fake_module("podman.errors", PodmanError=Exception)
    sys.modules["podman"] = _fake_module(
        "podman", PodmanClient=MagicMock, errors=_fake_errors
    )
    sys.modules["podman.errors"] = _fake_errors


@pytest.fixture
def mock_container_deps():
    mock_docker = MagicMock()
    mock_podman = MagicMock()
    with (
        patch(
            "container_manager_mcp.container_manager.docker", mock_docker, create=True
        ),
        patch(
            "container_manager_mcp.container_manager.podman", mock_podman, create=True
        ),
        patch("shutil.which", return_value="/usr/bin/docker"),
    ):
        # Mock Docker Client
        docker_client = mock_docker.from_env.return_value
        docker_client.containers.list.return_value = []
        docker_client.images.list.return_value = []
        docker_client.volumes.list.return_value = []
        docker_client.networks.list.return_value = []

        # Mock Podman Client
        podman_client = mock_podman.PodmanClient.return_value
        podman_client.containers.list.return_value = []

        yield mock_docker.from_env, mock_podman.PodmanClient


def _build_manager_method_call_kwargs(method, common_kwargs: dict) -> dict:
    """Synthesize kwargs for `method` from `common_kwargs`, filling any other
    required (no-default) params with a plain 'test' string or 1."""
    sig = inspect.signature(method)
    has_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if has_kwargs:
        return common_kwargs.copy()
    kwargs = {k: v for k, v in common_kwargs.items() if k in sig.parameters}
    for p_name, p in sig.parameters.items():
        if p.default == inspect.Parameter.empty and p_name not in kwargs:
            kwargs[p_name] = "test" if p.annotation is str else 1
    return kwargs


def _brute_force_call_manager_method(
    manager, name, method, common_kwargs: dict
) -> None:
    """Call one manager method with synthesized kwargs; this is a smoke sweep
    (does the call not blow up in an unexpected way), so any exception is
    swallowed rather than asserted on."""
    manager_name = manager.__class__.__name__
    print(f"Calling {manager_name}.{name}...")
    kwargs = _build_manager_method_call_kwargs(method, common_kwargs)
    try:
        method(**kwargs)
    except Exception:
        pass


class _FakeCommandRunner:
    """Injected command runner: every container-CLI call succeeds with no output.

    The sweep must never depend on the host's docker or podman installation,
    so no real process is spawned.
    """

    def __init__(self) -> None:
        self.commands: list[Any] = []

    def __call__(self, cmd, *args, **kwargs):
        self.commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


def test_container_manager_brute_force(mock_container_deps):
    from container_manager_mcp.container_manager import DockerManager, PodmanManager

    # PodmanClient is None at module level when podman-py isn't installed.
    # Patch it to a MagicMock so PodmanManager.__init__'s guard check passes.
    with (
        patch(
            "container_manager_mcp.container_manager.PodmanClient",
            MagicMock(),
        ),
        patch.object(
            PodmanManager,
            "_autodetect_podman_url",
            return_value="unix:///tmp/dummy.sock",
        ),
    ):
        managers = [DockerManager(silent=True), PodmanManager(silent=True)]

    common_kwargs = {
        "container_id": "test_id",
        "image": "nginx:latest",
        "command": ["ls"],
        "name": "test_name",
        "force": True,
        "all": True,
        "tail": "100",
        "timeout": 10,
        "detach": True,
        "network_id": "test_net",
        "driver": "bridge",
    }

    runner = _FakeCommandRunner()
    with patch("container_manager_mcp.container_manager.subprocess.run", runner):
        for manager in managers:
            for name, method in inspect.getmembers(manager, predicate=inspect.ismethod):
                if name.startswith("_") or name == "setup_logging":
                    continue
                _brute_force_call_manager_method(manager, name, method, common_kwargs)
    assert runner.commands, "the sweep reached the command runner"


def _fill_missing_required_tool_params(target_params: dict, sig) -> None:
    for p_name, p in sig.parameters.items():
        if p.default != inspect.Parameter.empty or p_name in ("_client", "context"):
            continue
        if p_name not in target_params:
            target_params[p_name] = "test" if p.annotation is str else 1


def _build_tool_call_params(tool) -> dict:
    """Synthesize call params for a registered MCP `tool` from its signature,
    filling any other required (no-default) param with a plain 'test' string
    or 1, and trimming to declared params when the tool takes no **kwargs."""
    target_params: dict[str, Any] = {
        "container_id": "test_id",
        "image": "nginx",
        "tag": "latest",
        "command": ["ls"],
        "manager_type": "docker",
        "network_id": "test_net",
        "volume_name": "test_vol",
    }
    sig = inspect.signature(tool.fn)
    _fill_missing_required_tool_params(target_params, sig)

    has_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if not has_kwargs:
        target_params = {k: v for k, v in target_params.items() if k in sig.parameters}
    return target_params


async def _call_registered_tool_smoke(mcp, tool) -> None:
    """Call one registered tool through the real MCP dispatch path; this is a
    smoke sweep, so any exception is swallowed rather than asserted on."""
    try:
        target_params = _build_tool_call_params(tool)
        await mcp.call_tool(tool.name, target_params)
    except Exception:
        pass


def test_mcp_server_coverage(mock_container_deps):
    _ = mock_container_deps
    from fastmcp.server.middleware.rate_limiting import RateLimitingMiddleware

    from container_manager_mcp.mcp_server import get_mcp_instance

    # Patch RateLimitingMiddleware to do nothing
    async def mock_on_request(self, context, call_next):
        return await call_next(context)

    with patch.object(RateLimitingMiddleware, "on_request", mock_on_request):
        # Patch create_manager in mcp_server to return a mock manager
        with patch("container_manager_mcp.mcp_server.create_manager") as mock_cm:
            mock_manager = MagicMock()
            mock_cm.return_value = mock_manager

            mcp_data = get_mcp_instance()
            mcp = mcp_data[0] if isinstance(mcp_data, tuple) else mcp_data

            async def run_tools():
                tool_objs = (
                    await mcp.list_tools()
                    if inspect.iscoroutinefunction(mcp.list_tools)
                    else mcp.list_tools()
                )
                for tool in tool_objs:
                    await _call_registered_tool_smoke(mcp, tool)

            # The sweep deliberately drives every tool with synthetic arguments, so
            # most calls fail and log an exception; rendering each one as a rich
            # traceback (pygments-lexed source) dominates the runtime and trips the
            # per-test timeout. Nothing here asserts on logs, so silence them.
            logging.disable(logging.CRITICAL)
            try:
                # No real command and no host kubeconfig: the sweep must not
                # depend on the machine's container tooling or cluster files.
                with (
                    patch(
                        "container_manager_mcp.container_manager.subprocess.run",
                        _FakeCommandRunner(),
                    ),
                    patch.multiple(
                        "kubernetes.config",
                        load_kube_config=MagicMock(),
                        load_incluster_config=MagicMock(),
                        list_kube_config_contexts=MagicMock(return_value=([], None)),
                    ),
                ):
                    asyncio.run(run_tools())
            finally:
                logging.disable(logging.NOTSET)


def test_main_coverage():
    from container_manager_mcp.container_manager import container_manager

    with (
        patch("sys.argv", ["container_manager.py", "--get-version"]),
        patch("container_manager_mcp.container_manager.create_manager") as mock_cm,
    ):
        mock_manager = mock_cm.return_value
        mock_manager.get_version.return_value = {"version": "test"}
        try:
            container_manager()
        except SystemExit:
            pass
