"""Every ``scion_sdk`` import resolves on the pinned release.

Row ``CONN-CONTAINER-MANAGER-MCP-SDK-CENTRALIZATION-R002``: the connector
imports only paths that exist in the pinned ``scion-sdk`` release. The 0.10
line removed the pre-layer module paths without an alias, so a removed path
must fail this test rather than break at runtime.
"""

import ast
import importlib
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-SDK-CENTRALIZATION-R002")


def _python_files():
    yield from sorted((ROOT / "container_manager_mcp").rglob("*.py"))
    yield from sorted((ROOT / "tests").rglob("*.py"))


def _resolves(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, AttributeError, ValueError, TypeError):
        return False


def _unresolved(source: str, path: Path) -> list[str]:
    """Return every imported ``scion_sdk`` path that does not resolve."""
    unresolved: list[str] = []
    relative = path.relative_to(ROOT)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not (
                    alias.name == "scion_sdk" or alias.name.startswith("scion_sdk.")
                ):
                    continue
                if not _resolves(alias.name):
                    unresolved.append(f"{relative}: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if not (module == "scion_sdk" or module.startswith("scion_sdk.")):
                continue
            if not _resolves(module):
                unresolved.append(f"{relative}: {module}")
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                if _resolves(f"{module}.{alias.name}"):
                    continue  # submodule import; the candidate resolves
                try:
                    ships = hasattr(importlib.import_module(module), alias.name)
                except ImportError:
                    ships = False
                if not ships:
                    # ``from scion_sdk.x import name``: the name must ship
                    # on the module, so a removed path fails here.
                    unresolved.append(f"{relative}: {module}.{alias.name}")
    return unresolved


def test_every_scion_sdk_import_resolves_on_the_pinned_release():
    pyproject = (ROOT / "pyproject.toml").read_text()
    match = re.search(r"scion-sdk[^\"']*>=\s*(\d+)\.(\d+)", pyproject)
    assert match, "pyproject.toml must declare a scion-sdk floor"
    major, minor = int(match.group(1)), int(match.group(2))
    assert (major, minor) >= (0, 10), (
        f"the scion-sdk floor must be 0.10.0 or later, got {major}.{minor}"
    )

    unresolved: list[str] = []
    for path in _python_files():
        unresolved.extend(_unresolved(path.read_text(), path))
    assert not unresolved, "unresolved scion_sdk imports:\n" + "\n".join(unresolved)
