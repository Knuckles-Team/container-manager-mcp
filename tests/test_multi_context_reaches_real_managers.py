"""The multi-context tool reaches methods the real manager classes define.

The older dispatch tests hand the tool a MagicMock, which accepts any method
and any argument. These tests give it the real classes: a real
KubernetesManager over a fake API, and autospecced Docker and Podman managers
that refuse a method or an argument the class lacks.
"""

import types
from datetime import datetime
from unittest.mock import MagicMock, create_autospec, patch

import pytest

import container_manager_mcp.k8s_manager as k8s_mod
from container_manager_mcp.container_manager import DockerManager, PodmanManager
from container_manager_mcp.k8s_manager import KubernetesManager
from container_manager_mcp.mcp.mcp_multi_context import (
    _dispatch_container_action,
    _dispatch_kubernetes_only_action,
    _dispatch_network_action,
    _dispatch_volume_action,
)


@pytest.fixture
def k8s():
    with (
        patch.object(k8s_mod, "k8s_client", MagicMock()),
        patch.object(k8s_mod, "k8s_config", MagicMock()),
    ):
        manager = KubernetesManager(namespace="default")
        manager.core = MagicMock()
        manager.apps = MagicMock()
        yield manager


def _deployment(name):
    container = types.SimpleNamespace(
        image="caddy:2", ports=[types.SimpleNamespace(container_port=80)]
    )
    return types.SimpleNamespace(
        metadata=types.SimpleNamespace(
            name=name,
            uid="dep111222333",
            namespace="web",
            creation_timestamp=datetime(2026, 6, 1),
        ),
        spec=types.SimpleNamespace(
            replicas=2,
            template=types.SimpleNamespace(
                spec=types.SimpleNamespace(containers=[container])
            ),
        ),
    )


def test_list_deployments_reads_the_namespace_through_the_real_manager(k8s):
    k8s.apps.list_namespaced_deployment.return_value = types.SimpleNamespace(
        items=[_deployment("caddy")]
    )
    result = _dispatch_kubernetes_only_action(
        "list_deployments", k8s, "kubernetes", None, "web", None
    )
    k8s.apps.list_namespaced_deployment.assert_called_once_with("web")
    assert [d["name"] for d in result] == ["caddy"]


def test_scale_deployment_patches_the_scale_of_the_named_namespace(k8s):
    result = _dispatch_kubernetes_only_action(
        "scale_deployment", k8s, "kubernetes", "caddy", "web", 3
    )
    k8s.apps.patch_namespaced_deployment_scale.assert_called_once_with(
        "caddy", "web", {"spec": {"replicas": 3}}
    )
    assert result["replicas"] == 3


@pytest.mark.parametrize("backend_cls", [DockerManager, PodmanManager])
def test_container_volume_and_network_actions_fit_the_real_signatures(backend_cls):
    manager = create_autospec(backend_cls, instance=True)
    _dispatch_container_action(
        "stop_container", manager, False, None, None, True, None, "web", None, None
    )
    manager.stop_container.assert_called_once_with("web")
    _dispatch_volume_action("create_volume", manager, None, False, "data")
    manager.create_volume.assert_called_once_with("data")
    _dispatch_network_action("remove_network", manager, None, True, "net1")
    manager.remove_network.assert_called_once_with("net1")


def test_a_volume_driver_is_refused_because_the_managers_take_none():
    manager = create_autospec(DockerManager, instance=True)
    with pytest.raises(ValueError, match="driver is not supported"):
        _dispatch_volume_action("create_volume", manager, "local", False, "data")
