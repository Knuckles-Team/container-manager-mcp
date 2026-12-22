"""A node drain evicts, respects budgets and reports what did not leave."""

import types
from unittest.mock import MagicMock

import pytest
from kubernetes.client.rest import ApiException
from test_k8s_ops import _fake_node, _make_manager

import container_manager_mcp.k8s.cluster_nodes as module
import container_manager_mcp.k8s_manager as k8s_mod

pytestmark = pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R028.3")


@pytest.fixture(autouse=True)
def _no_kubeconfig(monkeypatch):
    """No test reads a kubeconfig; the API objects are the real classes."""
    monkeypatch.setattr(k8s_mod, "k8s_config", MagicMock())


def _pod(name, *, owner="ReplicaSet", local=False, phase="Running", mirror=False):
    owners = [types.SimpleNamespace(kind=owner, controller=True)] if owner else None
    return types.SimpleNamespace(
        metadata=types.SimpleNamespace(
            name=name,
            namespace="apps",
            uid=f"uid-{name}",
            owner_references=owners,
            annotations={"kubernetes.io/config.mirror": "x"} if mirror else None,
        ),
        spec=types.SimpleNamespace(
            volumes=[types.SimpleNamespace(empty_dir=object() if local else None)]
        ),
        status=types.SimpleNamespace(phase=phase),
    )


class Cluster:
    """A fake node: an accepted eviction removes the pod after one more look."""

    def __init__(self, monkeypatch, *pods, answers=None, sticky=()):
        self.pods = {pod.metadata.name: pod for pod in pods}
        self.answers = answers or {}
        self.sticky = set(sticky)
        self.leaving: set[str] = set()
        self.evictions: list[tuple[str, int | None]] = []
        self.now = 0.0
        monkeypatch.setattr(k8s_mod, "ApiException", ApiException)
        monkeypatch.setattr(
            module,
            "time",
            types.SimpleNamespace(monotonic=lambda: self.now, sleep=self._sleep),
        )
        self.manager = _make_manager()
        self.core = self.manager.core
        self.core.read_node.return_value = _fake_node()
        self.core.list_pod_for_all_namespaces.side_effect = self._list
        self.core.create_namespaced_pod_eviction.side_effect = self._evict

    def _sleep(self, seconds):
        self.now += seconds
        for name in self.leaving - self.sticky:
            self.pods.pop(name, None)

    def _list(self, field_selector):
        assert field_selector == "spec.nodeName=n1"
        return types.SimpleNamespace(items=list(self.pods.values()))

    def _evict(self, name, namespace, body):
        assert (namespace, body.metadata.name) == ("apps", name)
        self.evictions.append((name, body.delete_options.grace_period_seconds))
        answers = self.answers.get(name)
        if answers:
            raise ApiException(status=answers.pop(0), reason="no")
        self.leaving.add(name)


def _names(rows):
    return sorted(row["name"] for row in rows)


# spec: CONN-CONTAINER-MANAGER-MCP-R028.3
def test_a_drain_evicts_and_waits_until_the_pods_are_gone(monkeypatch):
    cluster = Cluster(
        monkeypatch,
        _pod("web"),
        _pod("done", owner=None, local=True, phase="Succeeded"),
        _pod("agent", owner="DaemonSet"),
        _pod("static", owner="Node", mirror=True),
    )
    result = cluster.manager.drain_node("n1", grace_period_seconds=7)

    assert cluster.evictions == [("web", 7), ("done", 7)]
    cluster.core.delete_namespaced_pod.assert_not_called()
    cluster.core.patch_node.assert_called_once_with(
        "n1", {"spec": {"unschedulable": True}}
    )
    assert result["status"] == "drained"
    assert _names(result["evicted"]) == ["done", "web"]
    assert result["evicted_pods"] == 2
    assert _names(result["skipped"]) == ["agent", "static"]
    assert result["failed"] == result["remaining"] == []


# spec: CONN-CONTAINER-MANAGER-MCP-R028.3
def test_a_pod_keeps_its_own_grace_period_unless_one_is_given(monkeypatch):
    cluster = Cluster(monkeypatch, _pod("web"))
    cluster.manager.drain_node("n1")
    assert cluster.evictions == [("web", None)]
    cluster = Cluster(monkeypatch, _pod("web"))
    cluster.manager.drain_node("n1", grace_period_seconds=0)
    assert cluster.evictions == [("web", 0)]
    with pytest.raises(ValueError, match="grace_period_seconds"):
        cluster.manager.drain_node("n1", grace_period_seconds=-1)


# spec: CONN-CONTAINER-MANAGER-MCP-R028.3
@pytest.mark.parametrize(
    ("force", "local", "left"),
    [
        (False, False, ["cache", "lone"]),
        (True, False, ["cache"]),
        (False, True, ["lone"]),
        (True, True, []),
    ],
)
def test_force_and_local_data_are_separate_permissions(monkeypatch, force, local, left):
    cluster = Cluster(
        monkeypatch, _pod("web"), _pod("lone", owner=None), _pod("cache", local=True)
    )
    result = cluster.manager.drain_node("n1", force=force, delete_local_data=local)
    assert _names(result["remaining"]) == _names(result["skipped"]) == left
    assert result["status"] == ("incomplete" if left else "drained")
    assert all(row["reason"].endswith("is required") for row in result["skipped"])
    assert ("cordoned" in result.get("note", "")) is bool(left)


# spec: CONN-CONTAINER-MANAGER-MCP-R028.3
def test_a_disruption_budget_is_waited_for(monkeypatch):
    cluster = Cluster(monkeypatch, _pod("db"), answers={"db": [429, 429]})
    result = cluster.manager.drain_node("n1")
    assert len(cluster.evictions) == 3
    assert result["status"] == "drained"
    assert result["failed"] == []


# spec: CONN-CONTAINER-MANAGER-MCP-R028.3
def test_pods_that_do_not_leave_are_named(monkeypatch):
    cluster = Cluster(
        monkeypatch,
        _pod("db"),
        _pod("denied"),
        _pod("slow"),
        _pod("web"),
        answers={"db": [429] * 99, "denied": [403] * 99},
        sticky=["slow"],
    )
    result = cluster.manager.drain_node("n1", timeout_seconds=20)
    assert result["status"] == "incomplete"
    assert result["unschedulable"] is True
    assert _names(result["evicted"]) == ["web"]
    assert _names(result["remaining"]) == ["db", "denied", "slow"]
    reasons = {row["name"]: row["reason"] for row in result["failed"]}
    assert "disruption budget" in reasons["db"]
    assert "403" in reasons["denied"]
    assert "terminating" in reasons["slow"]
    assert cluster.now <= 25


# spec: CONN-CONTAINER-MANAGER-MCP-R028.3
def test_a_failed_drain_says_that_the_node_stays_cordoned(monkeypatch):
    cluster = Cluster(monkeypatch, _pod("web"))
    cluster.core.list_pod_for_all_namespaces.side_effect = ApiException(
        status=500, reason="Internal"
    )
    result = cluster.manager.drain_node("n1")
    assert result["status"] == "failed"
    assert result["unschedulable"] is True
    assert "stays cordoned" in result["error"]
    assert result["remaining"] is None
    cluster.core.patch_node.assert_called_once()


# spec: CONN-CONTAINER-MANAGER-MCP-R028.3
def test_a_node_with_pods_left_is_not_removed(monkeypatch):
    cluster = Cluster(monkeypatch, _pod("lone", owner=None))
    result = cluster.manager.remove_node("n1")
    assert result["removed"] is None
    assert result["drain"]["status"] == "incomplete"
    cluster.core.delete_node.assert_not_called()

    assert cluster.manager.remove_node("n1", force=True)["removed"] == "n1"
    cluster.core.delete_node.assert_called_once_with("n1")


# spec: CONN-CONTAINER-MANAGER-MCP-R028.3
def test_an_update_to_drain_reports_the_drain(monkeypatch):
    cluster = Cluster(monkeypatch, _pod("lone", owner=None))
    result = cluster.manager.update_node("n1", availability="drain")
    assert result["drain"]["status"] == "incomplete"


# spec: CONN-CONTAINER-MANAGER-MCP-R028
def test_leaving_a_swarm_is_destructive_and_asks_first():
    """Leaving changes the membership of the cluster."""
    from container_manager_mcp.tool_effects import EFFECTS

    for tool in ("docker_leave_swarm", "docker_swarm_leave", "podman_leave_swarm"):
        assert EFFECTS[tool] == "destructive", tool


# spec: CONN-CONTAINER-MANAGER-MCP-R028
def test_checking_a_kubeconfig_leaves_the_default_client_alone(monkeypatch):
    from kubernetes import config

    load = MagicMock()
    monkeypatch.setattr(config, "load_kube_config", load)
    monkeypatch.setattr(config, "new_client_from_config", MagicMock())
    monkeypatch.setattr(
        config, "list_kube_config_contexts", lambda: ([], {"name": "a"})
    )
    view = _make_manager().validate_kubeconfig()
    assert view.model_dump()["status"] == "valid"
    load.assert_not_called()
