"""MCP tools for Docker Swarm operations.

This module provides Docker Swarm operations including swarm join, service tasks,
stacks, configs and secrets — dispatched directly onto the real
``DockerManager`` (docker SDK + ``docker stack`` CLI).
"""

import logging
from collections.abc import Callable
from typing import Any, Literal

from fastmcp import Context, FastMCP
from pydantic import Field
from scion_sdk.mcp.concurrency import run_blocking

from container_manager_mcp.container_manager import create_manager
from container_manager_mcp.mcp_server import ctx_log

# Every action's manager method name equals the action name; only the
# required fields, guard message, and positional call args differ. The third
# tuple element builds the manager method's positional args from the request
# `values` dict (see `_dispatch_docker_swarm_action` below).
_SWARM_ACTIONS: dict[
    str, tuple[tuple[str, ...], str | None, Callable[[dict[str, Any]], tuple]]
] = {
    "docker_swarm_join": (
        ("remote_addr", "token"),
        "remote_addr and token are required for docker_swarm_join",
        lambda v: (v["remote_addr"], v["token"], v["worker"] or True),
    ),
    "docker_service_ps": ((), None, lambda v: ()),
    "docker_stack_deploy": (
        ("stack_name", "compose_file"),
        "stack_name and compose_file are required for docker_stack_deploy",
        lambda v: (v["stack_name"], v["compose_file"]),
    ),
    "docker_stack_services": (
        ("stack_name",),
        "stack_name is required for docker_stack_services",
        lambda v: (v["stack_name"],),
    ),
    "docker_stack_rm": (
        ("stack_name",),
        "stack_name is required for docker_stack_rm",
        lambda v: (v["stack_name"],),
    ),
    "docker_config_create": (
        ("config_name", "data"),
        "config_name and data are required for docker_config_create",
        lambda v: (v["config_name"], v["data"]),
    ),
    "docker_config_list": ((), None, lambda v: ()),
    "docker_secret_create": (
        ("secret_name", "data"),
        "secret_name and data are required for docker_secret_create",
        lambda v: (v["secret_name"], v["data"]),
    ),
    "docker_secret_list": ((), None, lambda v: ()),
}


def _dispatch_docker_swarm_action(action, manager, values):
    """Look up and invoke the manager method for `action` via `_SWARM_ACTIONS`."""
    spec = _SWARM_ACTIONS.get(action)
    if spec is None:
        raise ValueError(f"Unknown action: {action}")
    required, error_message, build_args = spec
    if required and not all(values[field] for field in required):
        raise ValueError(error_message)
    return getattr(manager, action)(*build_args(values))


def register_dockerswarm_tools(mcp: FastMCP):
    @mcp.tool(
        annotations={
            "title": "Docker Swarm Operations",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        tags={"docker", "swarm"},
    )
    async def cm_docker_swarm(
        action: Literal[
            # Swarm Operations
            "docker_swarm_join",
            # Service Operations
            "docker_service_ps",
            # Stack Operations
            "docker_stack_deploy",
            "docker_stack_services",
            "docker_stack_rm",
            # Config Operations
            "docker_config_create",
            "docker_config_list",
            # Secret Operations
            "docker_secret_create",
            "docker_secret_list",
        ] = Field(
            description="Action to perform. Docker Swarm/service/stack operations."
        ),
        # Common parameters
        remote_addr: str | None = Field(
            default=None, description="Remote swarm address"
        ),
        token: str | None = Field(default=None, description="Swarm join token"),
        worker: bool | None = Field(default=True, description="Join as worker"),
        stack_name: str | None = Field(default=None, description="Stack name"),
        compose_file: str | None = Field(default=None, description="Compose file path"),
        config_name: str | None = Field(default=None, description="Config name"),
        secret_name: str | None = Field(default=None, description="Secret name"),
        data: str | None = Field(default=None, description="Config/secret data"),
        ctx: Context | None = None,
    ) -> dict | list:
        """Manage Docker Swarm operations (join, service tasks, stacks, configs, secrets)."""

        if ctx:
            ctx_log(ctx, logging.INFO, f"Executing cm_docker_swarm: {action}")

        def execute_operation():
            manager = create_manager("docker")
            values = {
                "remote_addr": remote_addr,
                "token": token,
                "worker": worker,
                "stack_name": stack_name,
                "compose_file": compose_file,
                "config_name": config_name,
                "secret_name": secret_name,
                "data": data,
            }
            return _dispatch_docker_swarm_action(action, manager, values)

        return await run_blocking(execute_operation)
