#!/usr/bin/env python

import importlib
import inspect
from typing import Any

__all__: list[str] = []

# Core module is import-light (docker/podman/compose client) — safe to load eagerly.
CORE_MODULES: list[str] = [
    "container_manager_mcp.container_manager",
]

# Optional modules pull heavier extras and are loaded lazily on first attribute access,
# so `import container_manager_mcp` under the slim `[mcp]` extra never imports the agent
# runtime (`pydantic-ai`). Each maps to the pip extra that provides its dependencies.
OPTIONAL_MODULES = {
    "container_manager_mcp.mcp_server": "mcp",
}


def _expose_members(module):
    """Expose public classes and functions from a module into globals and __all__.

    A member whose name is also a submodule of this package is never exposed
    as a global: doing so would shadow the submodule attribute (the package
    defines a CLI function ``mcp_server`` inside the ``mcp_server`` module),
    and ``import container_manager_mcp.mcp_server as mcp_server`` would then
    bind the function instead of the module.
    """
    submodule_names = _submodule_names()
    for name, obj in inspect.getmembers(module):
        if (
            (inspect.isclass(obj) or inspect.isfunction(obj))
            and not name.startswith("_")
            and name not in submodule_names
        ):
            globals()[name] = obj
            if name not in __all__:
                __all__.append(name)


_submodule_cache: set[str] | None = None


def _submodule_names() -> set[str]:
    """The package's submodule names, computed once from the package path."""
    global _submodule_cache
    if _submodule_cache is None:
        import pkgutil

        _submodule_cache = {info.name for info in pkgutil.iter_modules(list(__path__))}
    return _submodule_cache


# Eagerly import core modules (keeps the client fast & light).
for module_name in CORE_MODULES:
    if module_name:
        module = importlib.import_module(module_name)
        _expose_members(module)

# Dynamic/lazy loading of optional modules (mcp_server, agent_server).
_loaded_optional_modules: dict[str, Any] = {}


def _import_module_safely(module_name: str):
    """Try to import a module and return it, or None if not available."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _mcp_available() -> bool:
    mcp_key = next((k for k in OPTIONAL_MODULES if "mcp_server" in k), None)
    return bool(mcp_key and _import_module_safely(mcp_key) is not None)


def _agent_available() -> bool:
    agent_key = next((k for k in OPTIONAL_MODULES if "agent_server" in k), None)
    return bool(agent_key and _import_module_safely(agent_key) is not None)


def _lookup_in_optional_modules(name: str) -> Any:
    for module_name in OPTIONAL_MODULES:
        if module_name not in _loaded_optional_modules:
            module = _import_module_safely(module_name)
            if module is not None:
                _loaded_optional_modules[module_name] = module
                _expose_members(module)

        module = _loaded_optional_modules.get(module_name)
        if module is not None and hasattr(module, name):
            return getattr(module, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __getattr__(name: str) -> Any:
    # Availability flags resolved without eager imports.
    if name == "_MCP_AVAILABLE":
        return _mcp_available()
    return _lookup_in_optional_modules(name)


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)


"""
container-manager

Manage your containers using docker, podman, compose, or docker swarm!
"""


from scion_sdk.connector import Connector

from container_manager_mcp.surface import (
    VERBOSE_TARGETS,
    wire_call_context,
)


def _enforce_tool_effects(context):
    """Enforce the declared tool-effect table on the served surface (R028)."""
    from container_manager_mcp.tool_effects import enforce_tool_effects

    enforce_tool_effects(context.server)


connector = Connector(
    tools="container_manager_mcp.mcp_server",
    verbose_targets=VERBOSE_TARGETS,
    extra_registrations=(wire_call_context, _enforce_tool_effects),
    instructions="Container Manager MCP Server - Manage Docker and Podman containers, images, volumes, networks, and swarm.",
)
