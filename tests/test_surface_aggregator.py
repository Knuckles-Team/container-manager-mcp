"""CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R006: the served surface reads through the package aggregator.

The connector-surface audit's declaration reader (PIPE-GATES-R014.17) starts at
``<package>/connector_contracts.py`` and follows the imports inside the package.
This test builds, in temporary copies, the single-module form and the split
(aggregator) form of this package's declaration and checks that the audit reads
the same served surface from both. It also checks that a star import, a missing
module or a dynamically constructed tuple refuses at the reader, and that a
missing reachable module is refused rather than read as a partial surface.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-CONNECTOR-CONTENT-R006")

ROOT = Path(__file__).resolve().parent.parent
DECLARED = {"CONTRACTS", "LINKS", "LOCATIONS", "ROLES", "UPSTREAM_TOOLS"}
IGNORE = shutil.ignore_patterns(
    ".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"
)


def _hook() -> list[str]:
    """The connector-surface audit command: the installed hook, else the published one."""
    found = shutil.which("pipelines-hook")
    if found:
        return [found]
    return [
        shutil.which("uvx") or "uvx",
        "--from",
        "git+https://github.com/Knuckles-Team/pipelines.git@main",
        "pipelines-hook",
    ]


def _audit(root: Path) -> tuple[int, dict | None, str]:
    done = subprocess.run(
        [*_hook(), "connector-surface-audit", "--root", str(root)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ},
    )
    record = None
    if done.stdout.strip().startswith("{"):
        record = json.loads(done.stdout)["connectors"][0]
    return done.returncode, record, done.stdout + done.stderr


def _package(root: Path) -> Path:
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "connector_contracts.py").is_file():
            return path
    raise AssertionError(f"no connector_contracts.py under {root}")


def _copy(src: Path, dest: Path) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=IGNORE)
    return dest


def _module_file(root: Path, parts: list[str]) -> Path | None:
    base = root.joinpath(*parts)
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    module = base.with_suffix(".py")
    return module if module.is_file() else None


def _in_package_imports(
    path: Path, tree: ast.Module, pkg: Path, root: Path
) -> list[ast.stmt]:
    found: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                if base.is_relative_to(pkg):
                    found.append(node)
            elif node.module and node.module.split(".")[0] == pkg.name:
                found.append(node)
        elif isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == pkg.name for alias in node.names):
                found.append(node)
    return found


def _targets(node: ast.stmt, path: Path, pkg: Path, root: Path) -> list[Path]:
    out: list[Path] = []
    if isinstance(node, ast.ImportFrom):
        if node.level:
            base = path.parent
            for _ in range(node.level - 1):
                base = base.parent
            parts = list(base.relative_to(root).parts) + (
                node.module.split(".") if node.module else []
            )
        else:
            parts = (node.module or "").split(".")
        module = _module_file(root, parts)
        if module:
            out.append(module)
        for alias in node.names:
            submodule = _module_file(root, parts + [alias.name])
            if submodule:
                out.append(submodule)
    elif isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name.split(".")[0] == pkg.name:
                module = _module_file(root, alias.name.split("."))
                if module:
                    out.append(module)
    return out


def _reachable(pkg: Path, root: Path) -> list[Path]:
    order: list[Path] = []
    seen: set[Path] = set()

    def walk(path: Path) -> None:
        if path in seen:
            return
        seen.add(path)
        order.append(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in _in_package_imports(path, tree, pkg, root):
            for target in _targets(node, path, pkg, root):
                walk(target)

    walk(pkg / "connector_contracts.py")
    return order


def _strip(path: Path, pkg: Path, root: Path) -> str:
    """The module without its in-package imports and the re-exports built from them."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    imports = _in_package_imports(path, tree, pkg, root)
    imported = {alias.asname or alias.name for node in imports for alias in node.names}
    kill: set[int] = set()
    for node in imports:
        kill.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = {t.id for t in targets if isinstance(t, ast.Name)}
        used = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
        calls = any(isinstance(n, ast.Call) for n in ast.walk(node.value))
        if names & DECLARED and used and used <= imported and not calls:
            kill.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    lines = src.splitlines(keepends=True)
    return "".join(line for i, line in enumerate(lines, start=1) if i not in kill)


def _single_module_form(src: Path, dest: Path) -> Path:
    """A copy whose declaration module holds every reachable declaration itself."""
    _copy(src, dest)
    pkg = _package(dest)
    modules = _reachable(pkg, dest)
    pieces = [_strip(module, pkg, dest) for module in modules]
    (pkg / "connector_contracts.py").write_text("\n\n".join(pieces), encoding="utf-8")
    return dest


def _split_form(single: Path, dest: Path) -> Path:
    """A copy whose declaration module only re-exports one in-package module."""
    _copy(single, dest)
    pkg = _package(dest)
    source = (pkg / "connector_contracts.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    bound: list[str] = []
    for node in tree.body:
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, ast.AnnAssign)
            else []
        )
        for target in targets:
            if (
                isinstance(target, ast.Name)
                and target.id in DECLARED
                and target.id not in bound
            ):
                bound.append(target.id)
    (pkg / "surface_declarations.py").write_text(source, encoding="utf-8")
    lines = ['"""The declaration module re-exports the served tuples."""', ""]
    lines.append("from .surface_declarations import (")
    lines += [f"    {name} as _{name}," for name in bound]
    lines.append(")")
    lines.append("")
    lines += [f"{name} = _{name}" for name in bound]
    (pkg / "connector_contracts.py").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return dest


def _surface(record: dict) -> str:
    """The audit record without the list of modules the declarations were read from."""
    trimmed = json.loads(json.dumps(record))
    trimmed["declarations"].pop("sources", None)
    # The audit names the checkout directory, which differs between the copies.
    trimmed.pop("repository", None)
    return json.dumps(trimmed, sort_keys=True)


def test_the_served_surface_is_byte_identical(tmp_path: Path) -> None:
    single = _single_module_form(ROOT, tmp_path / "single")
    split = _split_form(single, tmp_path / "split")
    shipped_code, shipped, shipped_log = _audit(ROOT)
    single_code, single_record, single_log = _audit(single)
    split_code, split_record, split_log = _audit(split)
    assert shipped_code == 0, shipped_log
    assert single_code == 0, single_log
    assert split_code == 0, split_log
    assert (
        shipped is not None and single_record is not None and split_record is not None
    )
    assert _surface(single_record) == _surface(split_record)
    assert _surface(shipped) == _surface(single_record)
    assert split_record["declarations"]["sources"] != ["connector_contracts.py"]
    assert "surface_declarations.py" in split_record["declarations"]["sources"]


def _split_package(tmp_path: Path) -> tuple[Path, Path]:
    single = _single_module_form(ROOT, tmp_path / "single")
    split = _split_form(single, tmp_path / "split")
    return split, _package(split)


def test_a_star_import_refuses_at_the_reader(tmp_path: Path) -> None:
    split, pkg = _split_package(tmp_path)
    (pkg / "connector_contracts.py").write_text(
        "from .surface_declarations import *\n", encoding="utf-8"
    )
    code, _, log = _audit(split)
    assert code == 2, log
    assert "connector_contracts.py:1: star import" in log


def test_a_missing_module_refuses_rather_than_reading_a_partial_surface(
    tmp_path: Path,
) -> None:
    split, pkg = _split_package(tmp_path)
    (pkg / "surface_declarations.py").unlink()
    code, record, log = _audit(split)
    assert code == 2, log
    assert record is None
    assert "surface_declarations does not exist inside the package" in log


def test_a_dynamically_constructed_tuple_refuses_at_the_reader(tmp_path: Path) -> None:
    split, pkg = _split_package(tmp_path)
    declaration = pkg / "surface_declarations.py"
    declaration.write_text(
        declaration.read_text(encoding="utf-8")
        + "\n\ndef _build():\n    return ()\n\n\nLINKS = _build()\n",
        encoding="utf-8",
    )
    code, _, log = _audit(split)
    assert code == 2, log
    assert (
        "surface_declarations.py:" in log and "LINKS is constructed dynamically" in log
    )
