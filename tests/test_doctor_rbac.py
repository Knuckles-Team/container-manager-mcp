"""Least-privilege role manifests + the doctor's per-context reach report."""

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from container_manager_mcp.k8s_rbac_manifests import (
    PROBES,
    TOOL_GROUPS,
    render_all,
)

ROOT = Path(__file__).resolve().parent.parent
ROLE_DIR = ROOT / "docs" / "k8s-roles"


def _load_shipped_roles():
    return {
        path.stem: yaml.safe_load(path.read_text())
        for path in sorted(ROLE_DIR.glob("*.yaml"))
    }


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R023")
def test_role_manifests_contain_no_wildcard_and_the_doctor_reports_reachable_groups(
    monkeypatch,
):
    """Every shipped role is explicit, and the doctor reports reach per context.

    The role manifests under ``docs/k8s-roles/`` name explicit resources and
    verbs — never ``*`` — and match the table the doctor probes. Feeding fake
    SubjectAccessReview responses to the doctor proves it reports, per
    ``K8S_CONTEXTS`` entry, which tool groups the credential can reach.
    """
    shipped = _load_shipped_roles()
    assert shipped, "no role manifests shipped under docs/k8s-roles/"
    assert set(shipped) == set(TOOL_GROUPS)

    for group, manifest in shipped.items():
        assert manifest["kind"] == "Role"
        assert manifest["metadata"]["name"]
        rules = manifest["rules"]
        assert rules, f"{group}: role has no rules"
        for rule in rules:
            for field in ("apiGroups", "resources", "verbs"):
                values = rule.get(field) or []
                assert values, f"{group}: rule missing {field}"
                assert "*" not in values, f"{group}: {field} contains a wildcard"

    # the shipped files are the rendered table — no drift
    assert shipped == render_all()

    # fake review responses: ctx-a reaches read-only + workloads only,
    # ctx-b reaches every group
    allowed_by_context = {
        "ctx-a": {("get", "pods"), ("create", "deployments")},
        "ctx-b": set(PROBES.values()),
    }

    class _FakeRbacManager:
        def __init__(self, context: str):
            self._context = context

        def auth_can_i(self, verb, resource, namespace=None):
            return {
                "allowed": (verb, resource) in allowed_by_context[self._context],
                "verb": verb,
                "resource": resource,
            }

    def fake_create_manager(backend, host=None, **kwargs):
        assert backend == "kubernetes"
        return _FakeRbacManager(host)

    monkeypatch.setenv("K8S_CONTEXTS", "edge=ctx-a;core=ctx-b")
    from container_manager_mcp import doctor

    with patch.object(doctor, "create_manager", side_effect=fake_create_manager):
        checks = doctor._check_k8s_rbac()

    by_label = {check["name"]: check for check in checks}
    edge = by_label["RBAC roles: edge"]
    assert edge["status"] == "ok"
    assert "read-only" in edge["detail"] and "workloads" in edge["detail"]
    unreachable_part = edge["detail"].split("not reachable")[1]
    assert "storage" in unreachable_part  # ctx-a cannot reach storage

    core = by_label["RBAC roles: core"]
    assert core["status"] == "ok"
    for group in TOOL_GROUPS:
        assert group in core["detail"]
    assert "not reachable" not in core["detail"]
