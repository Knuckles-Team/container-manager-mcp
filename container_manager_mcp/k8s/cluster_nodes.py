"""ClusterNodesMixin for KubernetesManager (split from k8s_manager.py)."""

import json
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import container_manager_mcp.k8s_manager as _km
from container_manager_mcp.output_views import (
    KubeconfigValidationView,
    KubeconfigView,
)
from container_manager_mcp.platform_compat import restrict_to_owner, write_private_text

if TYPE_CHECKING:
    # See k8s/base.py / k8s/manager.py: type-checking-only ancestor, never
    # part of the real MRO.
    from container_manager_mcp.k8s.base import _K8sBase as _Base
else:
    _Base = object


#: Seconds between two looks at the pods that still have to leave.
_DRAIN_POLL_SECONDS = 5


def _api_reason(error: Any) -> str:
    """The status line of an API error, without its body."""
    return f"API error {error.status} {error.reason or ''}".strip()


class _Drain:
    """One drain of one cordoned node.

    Row: CONN-CONTAINER-MANAGER-MCP-R028.3
    """

    def __init__(
        self,
        core: Any,
        node_name: str,
        force: bool,
        grace_period_seconds: int | None,
        delete_local_data: bool,
    ) -> None:
        self.core = core
        self.node_name = node_name
        self.force = force
        self.grace_period_seconds = grace_period_seconds
        self.delete_local_data = delete_local_data
        self.accepted: dict[str, dict] = {}
        self.evicted: list[dict] = []
        self.failed: dict[str, dict] = {}
        self.staying: list[dict] = []
        self.blocked: list[dict] = []
        self.remaining: list[dict] | None = None

    @staticmethod
    def _name(pod: Any) -> dict:
        return {"name": pod.metadata.name, "namespace": pod.metadata.namespace}

    @staticmethod
    def _stays(pod: Any) -> str | None:
        """Why a drain leaves this pod on the node by design, or None."""
        if (pod.metadata.annotations or {}).get("kubernetes.io/config.mirror"):
            return "mirror pod"
        owners = pod.metadata.owner_references or []
        if any(owner.kind == "DaemonSet" for owner in owners):
            return "managed by a DaemonSet"
        return None

    def _blocked(self, pod: Any) -> str | None:
        """Why this pod should leave but needs a further permission, or None."""
        if pod.status.phase in ("Succeeded", "Failed"):
            return None
        owners = pod.metadata.owner_references or []
        if not self.force and not any(owner.controller for owner in owners):
            return "no controller manages it; force is required"
        if not self.delete_local_data and any(
            volume.empty_dir is not None for volume in pod.spec.volumes or []
        ):
            return "it has emptyDir data; delete_local_data is required"
        return None

    def _evict(self, pod: Any) -> None:
        """Ask for one eviction and record the answer."""
        uid, name = pod.metadata.uid, self._name(pod)
        client = _km.k8s_client
        eviction = client.V1Eviction(
            metadata=client.V1ObjectMeta(**name),
            delete_options=client.V1DeleteOptions(
                grace_period_seconds=self.grace_period_seconds
            ),
        )
        try:
            self.core.create_namespaced_pod_eviction(
                name["name"], name["namespace"], eviction
            )
        except _km.ApiException as e:
            if e.status == 404:
                self.accepted[uid] = name
            elif e.status == 429:
                self.failed[uid] = {**name, "reason": "blocked by a disruption budget"}
            else:
                self.failed[uid] = {**name, "reason": _api_reason(e)}
            return
        self.failed.pop(uid, None)
        self.accepted[uid] = name

    def _look(self) -> list[Any]:
        """Read the node again; return the pods that can be asked to leave."""
        pods = self.core.list_pod_for_all_namespaces(
            field_selector=f"spec.nodeName={self.node_name}"
        ).items
        present = {pod.metadata.uid for pod in pods}
        for uid in [uid for uid in self.accepted if uid not in present]:
            self.evicted.append(self.accepted.pop(uid))
        for uid in [uid for uid in self.failed if uid not in present]:
            del self.failed[uid]
        self.staying, self.blocked, self.remaining = [], [], []
        ready = []
        for pod in pods:
            name = self._name(pod)
            if reason := self._stays(pod):
                self.staying.append({**name, "reason": reason})
                continue
            self.remaining.append(name)
            if reason := self._blocked(pod):
                self.blocked.append({**name, "reason": reason})
            else:
                ready.append(pod)
        return ready

    def run(self, deadline: float) -> None:
        """Evict until nothing more can leave or the deadline has passed."""
        while ready := self._look():
            refused = set()
            for pod in ready:
                uid = pod.metadata.uid
                if uid in self.accepted:
                    continue
                self._evict(pod)
                if uid in self.failed and "budget" not in self.failed[uid]["reason"]:
                    refused.add(uid)
            if len(refused) == len(ready) or time.monotonic() >= deadline:
                return
            time.sleep(_DRAIN_POLL_SECONDS)

    def result(self, error: Any = None) -> dict:
        """The outcome, with every pod that did not leave and why."""
        leaving = [
            {**name, "reason": "evicted, but still terminating"}
            for name in self.accepted.values()
        ]
        status = "incomplete" if self.remaining else "drained"
        result = {
            "node": self.node_name,
            "status": "failed" if error is not None else status,
            "unschedulable": True,
            "evicted_pods": len(self.evicted),
            "evicted": self.evicted,
            "skipped": self.staying + self.blocked,
            "failed": [*self.failed.values(), *leaving],
            "remaining": self.remaining,
        }
        if error is not None:
            result["error"] = f"{_api_reason(error)}; the node stays cordoned"
        elif self.remaining:
            result["note"] = "Pods are left on the node; the node stays cordoned"
        return result


class ClusterNodesMixin(_Base):
    def _summarize_node_for_list(self, node) -> dict:
        meta = node.metadata
        labels = meta.labels or {}
        conditions = (node.status.conditions or []) if node.status else []
        ready = next((c.status for c in conditions if c.type == "Ready"), "Unknown")
        return {
            "id": (meta.uid or "unknown")[:12],
            "hostname": meta.name,
            "role": self._node_role(labels),
            "status": "ready" if ready == "True" else "not ready",
            "availability": "drain" if node.spec.unschedulable else "active",
            "created": self._ts(meta.creation_timestamp),
            "updated": "unknown",
        }

    def list_nodes(self) -> list[dict]:
        params: dict[str, Any] = {}
        try:
            result = [
                self._summarize_node_for_list(node)
                for node in self.core.list_node().items
            ]
            self.log_action("list_nodes", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("list_nodes", params, error=e)
            raise RuntimeError("Failed to list nodes") from e

    def inspect_node(self, node_id: str) -> dict:
        params = {"node_id": node_id}
        try:
            node = self.core.read_node(node_id)
            result = self._node_summary(node)
            self.log_action("inspect_node", params, {"id": node_id})
            return result
        except _km.ApiException as e:
            self.log_action("inspect_node", params, error=e)
            raise RuntimeError("Failed to inspect node") from e

    def update_node(
        self,
        node_id: str,
        labels: dict[str, str] | None = None,
        role: str | None = None,
        availability: str | None = None,
        replace_labels: bool = False,
    ) -> dict:
        """Update a node's labels, cordon state, or control-plane role label.

        ``availability``: ``active`` uncordons; ``pause``/``drain`` cordon
        (``drain`` also runs ``drain_node``, whose answer is in ``drain``).
        ``role`` toggles the
        ``node-role.kubernetes.io/control-plane`` label.
        """
        params = {
            "node_id": node_id,
            "labels": labels,
            "role": role,
            "availability": availability,
            "replace_labels": replace_labels,
        }
        try:
            node = self.core.read_node(node_id)
            current = dict(node.metadata.labels or {})
            new_labels: dict[str, str | None] = dict(current)
            if labels is not None:
                if replace_labels:
                    # null out existing labels not in the new set
                    new_labels = {k: None for k in current}
                    new_labels.update(labels)
                else:
                    new_labels = {**current, **labels}
            if role == "manager":
                new_labels["node-role.kubernetes.io/control-plane"] = ""
            elif role == "worker":
                new_labels["node-role.kubernetes.io/control-plane"] = None

            body: dict[str, Any] = {"metadata": {"labels": new_labels}}
            if availability is not None:
                body["spec"] = {"unschedulable": availability in ("pause", "drain")}
            self.core.patch_node(node_id, body)

            drain = self._drain_cordoned(node_id) if availability == "drain" else None

            result = self._node_summary(self.core.read_node(node_id))
            if drain is not None:
                result["drain"] = drain
            self.log_action("update_node", params, {"id": node_id})
            return result
        except _km.ApiException as e:
            self.log_action("update_node", params, error=e)
            raise RuntimeError("Failed to update node") from e

    def remove_node(self, node_id: str, force: bool = False) -> dict:
        """Drain a node and remove it from the cluster.

        The node is removed only after a complete drain; otherwise ``removed`` is
        null and the node stays cordoned. ``force`` removes it in any case, and
        also evicts pods without a controller and pods with ``emptyDir`` data.
        """
        params = {"node_id": node_id, "force": force}
        try:
            drain = self.drain_node(node_id, force=force, delete_local_data=force)
            removed = force or drain["status"] == "drained"
            if removed:
                self.core.delete_node(node_id)
            result = {"removed": node_id if removed else None, "drain": drain}
            self.log_action("remove_node", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("remove_node", params, error=e)
            raise RuntimeError("Failed to remove node") from e

    def taint_node(self, node_name: str, taints: list[dict]) -> dict:
        """Taint a node with specified taints."""
        params = {"node_name": node_name, "taints": taints}
        try:
            node = self.core.read_node(node_name)
            current_taints = node.spec.taints or []
            new_taints = [_km.k8s_client.V1Taint(**taint) for taint in taints]
            self.core.patch_node(
                node_name,
                {"spec": {"taints": current_taints + new_taints}},
            )
            result = {"node": node_name, "taints_added": len(taints)}
            self.log_action("taint_node", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("taint_node", params, error=e)
            raise RuntimeError("Failed to taint node") from e

    def list_contexts(self) -> list[dict]:
        """List kubeconfig contexts."""
        params: dict[str, Any] = {}
        try:
            contexts, current_context = _km.k8s_config.list_kube_config_contexts()
            result = [
                {"name": name, "is_current": name == current_context}
                for name in contexts
            ]
            self.log_action("list_contexts", params, {"count": len(result)})
            return result
        except Exception as e:
            self.log_action("list_contexts", params, error=e)
            raise RuntimeError("Failed to list contexts") from e

    def use_context(self, context_name: str) -> dict:
        """Switch kubeconfig context."""
        params = {"context_name": context_name}
        try:
            _km.k8s_config.load_kube_config(context=context_name)
            result = {"current_context": context_name}
            self.log_action("use_context", params, result)
            return result
        except Exception as e:
            self.log_action("use_context", params, error=e)
            raise RuntimeError("Failed to use context") from e

    def get_config(self) -> KubeconfigView:
        """Get kubeconfig information."""
        params: dict[str, Any] = {}
        try:
            contexts, current_context = _km.k8s_config.list_kube_config_contexts()
            bodies = [entry.get("context") or {} for entry in contexts]
            result = {
                "current_context": current_context,
                "contexts": contexts,
                "clusters": sorted({b["cluster"] for b in bodies if b.get("cluster")}),
                "users": sorted({b["user"] for b in bodies if b.get("user")}),
            }
            self.log_action("get_config", params, result)
            return KubeconfigView.from_upstream(result)
        except Exception as e:
            self.log_action("get_config", params, error=e)
            raise RuntimeError("Failed to get config") from e

    def rename_context(self, current_name: str, new_name: str) -> dict:
        """Rename a kubeconfig context."""
        params = {"current_name": current_name, "new_name": new_name}
        try:
            _km.k8s_config.rename_context(current_name, new_name)
            result = {"renamed": f"{current_name} -> {new_name}"}
            self.log_action("rename_context", params, result)
            return result
        except Exception as e:
            self.log_action("rename_context", params, error=e)
            raise RuntimeError("Failed to rename context") from e

    def cordon_node(self, node_name: str, unschedulable: bool = True) -> dict:
        """Mark a node as unschedulable (cordon) or schedulable (uncordon)."""
        params = {"node_name": node_name, "unschedulable": unschedulable}
        try:
            body = {"spec": {"unschedulable": unschedulable}}
            self.core.patch_node(node_name, body)
            result = {
                "node": node_name,
                "unschedulable": unschedulable,
                "status": "cordoned" if unschedulable else "uncordoned",
            }
            self.log_action("cordon_node", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("cordon_node", params, error=e)
            raise RuntimeError("Failed to cordon/uncordon node") from e

    def drain_node(
        self,
        node_name: str,
        force: bool = False,
        grace_period_seconds: int | None = None,
        delete_local_data: bool = False,
        timeout_seconds: int = 300,
    ) -> dict:
        """Cordon a node and evict its pods; disruption budgets are respected.

        DaemonSet pods and mirror pods stay, as in a normal drain. A pod that no
        controller manages would not come back: it is skipped unless ``force``
        is true. A pod with an ``emptyDir`` volume would lose its data: it is
        skipped unless ``delete_local_data`` is true; ``force`` does not cover
        it. ``grace_period_seconds`` replaces the grace period of each pod; leave
        it out to keep the pod's own. An eviction that a disruption budget blocks
        is tried again until ``timeout_seconds`` have passed.

        ``status`` is ``drained`` only when no pod that should leave is left.
        Otherwise it is ``incomplete`` or, after an API error, ``failed``;
        ``remaining`` names the pods and the node stays cordoned.
        """
        if grace_period_seconds is not None and grace_period_seconds < 0:
            raise ValueError("grace_period_seconds must be 0 or more")
        self.cordon_node(node_name, unschedulable=True)
        return self._drain_cordoned(
            node_name, force, grace_period_seconds, delete_local_data, timeout_seconds
        )

    def _drain_cordoned(
        self,
        node_name: str,
        force: bool = False,
        grace_period_seconds: int | None = None,
        delete_local_data: bool = False,
        timeout_seconds: int = 300,
    ) -> dict:
        """The drain of a node that is already cordoned."""
        params = {
            "node_name": node_name,
            "force": force,
            "grace_period_seconds": grace_period_seconds,
            "delete_local_data": delete_local_data,
            "timeout_seconds": timeout_seconds,
        }
        drain = _Drain(
            self.core, node_name, force, grace_period_seconds, delete_local_data
        )
        error = None
        try:
            drain.run(time.monotonic() + timeout_seconds)
        except _km.ApiException as e:
            error = e
        result = drain.result(error)
        self.log_action("drain_node", params, result, error=error)
        return result

    def cluster_info_dump(self, output_dir: str | None = None) -> dict:
        """Dump cluster information for debugging."""
        params = {"custom_output_dir": output_dir is not None}
        try:
            target = (
                Path(output_dir).expanduser()
                if output_dir is not None
                else Path(tempfile.mkdtemp(prefix="k8s-cluster-dump-"))
            )
            if target.is_symlink():
                raise ValueError("output directory cannot be a symbolic link")
            target.mkdir(mode=0o700, parents=True, exist_ok=True)
            restrict_to_owner(target, 0o700)

            dump_info: dict[str, Any] = {}

            # Get nodes
            nodes = self.core.list_node().items
            dump_info["nodes"] = [node.metadata.name for node in nodes]

            # Get namespaces
            namespaces = self.core.list_namespace().items
            dump_info["namespaces"] = [ns.metadata.name for ns in namespaces]

            # Get pods per namespace
            dump_info["pods"] = {}
            for ns in namespaces:
                pods = self.core.list_namespaced_pod(ns.metadata.name).items
                dump_info["pods"][ns.metadata.name] = [
                    pod.metadata.name for pod in pods
                ]

            # Get services
            services = self.core.list_service_for_all_namespaces().items
            dump_info["services"] = [
                {"name": svc.metadata.name, "namespace": svc.metadata.namespace}
                for svc in services
            ]

            # Write to file
            write_private_text(
                target / "cluster-dump.json", json.dumps(dump_info, indent=2)
            )

            dump_file = target / "cluster-dump.json"
            result = {
                "output_dir": str(target),
                "file": str(dump_file),
                "status": "dumped",
            }
            self.log_action("cluster_info_dump", params, result)
            return result
        except Exception as e:
            self.log_action("cluster_info_dump", params, error=e)
            raise RuntimeError("Failed to dump cluster info") from e

    def list_node_conditions(self, node_name: str | None = None) -> list[dict]:
        """List node conditions for all nodes or a specific node."""
        params = {"node_name": node_name}
        try:
            if node_name:
                node = self.core.read_node(node_name)
                nodes = [node]
            else:
                nodes = self.core.list_node().items

            result = []
            for node in nodes:
                if node.status and node.status.conditions:
                    conditions = [
                        {
                            "type": cond.type,
                            "status": cond.status,
                            "reason": cond.reason,
                            "message": cond.message,
                            "last_transition_time": self._ts(cond.last_transition_time),
                        }
                        for cond in node.status.conditions
                    ]
                    result.append(
                        {
                            "node": node.metadata.name,
                            "conditions": conditions,
                        }
                    )

            self.log_action("list_node_conditions", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("list_node_conditions", params, error=e)
            raise RuntimeError("Failed to list node conditions") from e

    def api_resources(self) -> list[dict]:
        """List all API resources available in the cluster."""
        params: dict[str, Any] = {}
        try:
            resources = self.core.get_api_resources()
            result = [
                {
                    "name": res.name,
                    "namespaced": (
                        res.namespaced if hasattr(res, "namespaced") else False
                    ),
                    "kind": res.kind,
                    "verbs": res.verbs if hasattr(res, "verbs") else [],
                    "short_names": (
                        res.short_names if hasattr(res, "short_names") else []
                    ),
                }
                for res in resources.resources
                if hasattr(res, "resources")
            ]
            self.log_action("api_resources", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("api_resources", params, error=e)
            raise RuntimeError("Failed to list API resources") from e

    def list_certificate_signing_requests(self) -> list[dict]:
        """List CertificateSigningRequests."""
        params: dict[str, Any] = {}
        try:
            cert_api = self.certificates
            csrs = cert_api.list_certificate_signing_request().items
            result = [
                {
                    "name": csr.metadata.name,
                    "requester": csr.spec.requester_name if csr.spec else "",
                    "signer_name": csr.spec.signer_name if csr.spec else "",
                    "usages": csr.spec.usages if csr.spec else [],
                    "status": csr.status.conditions if csr.status else [],
                    "created": self._ts(csr.metadata.creation_timestamp),
                }
                for csr in csrs
            ]
            self.log_action(
                "list_certificate_signing_requests", params, {"count": len(result)}
            )
            return result
        except ImportError:
            raise RuntimeError("Certificates client not available") from None
        except _km.ApiException as e:
            self.log_action("list_certificate_signing_requests", params, error=e)
            raise RuntimeError("Failed to list CSRs") from e

    def approve_csr(self, csr_name: str) -> dict:
        """Approve a CertificateSigningRequest."""
        params = {"csr_name": csr_name}
        try:
            cert_api = self.certificates
            body = {
                "status": {
                    "conditions": [
                        {
                            "type": "Approved",
                            "status": "True",
                            "reason": "Approved by MCP",
                            "message": "This CSR was approved programmatically",
                        }
                    ]
                }
            }
            cert_api.approve_certificate_signing_request(csr_name, body)
            result = {"name": csr_name, "status": "approved"}
            self.log_action("approve_csr", params, result)
            return result
        except ImportError:
            raise RuntimeError("Certificates client not available") from None
        except _km.ApiException as e:
            self.log_action("approve_csr", params, error=e)
            raise RuntimeError("Failed to approve CSR") from e

    def deny_csr(self, csr_name: str, reason: str = "Denied by MCP") -> dict:
        """Deny a CertificateSigningRequest."""
        params = {"csr_name": csr_name, "reason": reason}
        try:
            cert_api = self.certificates
            body = {
                "status": {
                    "conditions": [
                        {
                            "type": "Denied",
                            "status": "True",
                            "reason": "Denied by MCP",
                            "message": reason,
                        }
                    ]
                }
            }
            cert_api.deny_certificate_signing_request(csr_name, body)
            result = {"name": csr_name, "status": "denied", "reason": reason}
            self.log_action("deny_csr", params, result)
            return result
        except ImportError:
            raise RuntimeError("Certificates client not available") from None
        except _km.ApiException as e:
            self.log_action("deny_csr", params, error=e)
            raise RuntimeError("Failed to deny CSR") from e

    def uncordon_node(self, node_name: str) -> dict:
        """Uncordon a node (mark it as schedulable)."""
        params = {"node_name": node_name}
        try:
            body = {"spec": {"unschedulable": False}}
            self.core.patch_node(node_name, body)
            result = {"node_name": node_name, "status": "uncordoned"}
            self.log_action("uncordon_node", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("uncordon_node", params, error=e)
            raise RuntimeError("Failed to uncordon node") from e

    def get_node_conditions(self, node_name: str) -> dict:
        """Get detailed conditions for a node."""
        params = {"node_name": node_name}
        try:
            node = self.core.read_node(node_name)
            conditions = []
            if node.status and node.status.conditions:
                for condition in node.status.conditions:
                    conditions.append(
                        {
                            "type": condition.type,
                            "status": condition.status,
                            "reason": condition.reason,
                            "message": condition.message,
                            "last_transition_time": self._ts(
                                condition.last_transition_time
                            ),
                        }
                    )

            result = {
                "node_name": node_name,
                "conditions": conditions,
                "ready": all(
                    c["type"] == "Ready" and c["status"] == "True"
                    for c in conditions
                    if c["type"] == "Ready"
                ),
            }
            self.log_action("get_node_conditions", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("get_node_conditions", params, error=e)
            raise RuntimeError("Failed to get node conditions") from e

    def list_api_resources(self) -> list[dict]:
        """List all available API resources."""
        params: dict[str, Any] = {}
        try:
            discovery_api = _km.k8s_client.DiscoveryV1API()
            resources = discovery_api.server_resources_for_all_api_groups()

            result = []
            for group in resources.resources:
                for api_resource in group.api_resources:
                    result.append(
                        {
                            "name": api_resource.name,
                            "namespaced": api_resource.namespaced,
                            "kind": api_resource.kind,
                            "group": group.group_version,
                            "verbs": api_resource.verbs,
                            "short_names": api_resource.short_names or [],
                        }
                    )

            self.log_action("list_api_resources", params, {"count": len(result)})
            return result
        except ImportError:
            raise RuntimeError("Discovery client not available") from None
        except _km.ApiException as e:
            self.log_action("list_api_resources", params, error=e)
            raise RuntimeError("Failed to list API resources") from e

    def describe_api_resource(self, resource_name: str) -> dict:
        """Describe a specific API resource."""
        params = {"resource_name": resource_name}
        try:
            discovery_api = _km.k8s_client.DiscoveryV1API()
            resources = discovery_api.server_resources_for_all_api_groups()

            for group in resources.resources:
                for api_resource in group.api_resources:
                    if api_resource.name == resource_name:
                        result = {
                            "name": api_resource.name,
                            "namespaced": api_resource.namespaced,
                            "kind": api_resource.kind,
                            "group": group.group_version,
                            "verbs": api_resource.verbs,
                            "short_names": api_resource.short_names or [],
                            "categories": api_resource.categories or [],
                        }
                        self.log_action("describe_api_resource", params, result)
                        return result

            raise ValueError(f"API resource '{resource_name}' not found")
        except ImportError:
            raise RuntimeError("Discovery client not available") from None
        except _km.ApiException as e:
            self.log_action("describe_api_resource", params, error=e)
            raise RuntimeError("Failed to describe API resource") from e

    def untaint_node(self, node_name: str, taint_key: str) -> dict:
        """Remove a taint from a node."""
        params = {"node_name": node_name, "taint_key": taint_key}
        try:
            node = self.core.read_node(node_name)

            # Remove the specified taint
            if node.spec and node.spec.taints:
                node.spec.taints = [t for t in node.spec.taints if t.key != taint_key]

            self.core.patch_node(node_name, node)
            result = {
                "node_name": node_name,
                "taint_key": taint_key,
                "status": "untainted",
            }
            self.log_action("untaint_node", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("untaint_node", params, error=e)
            raise RuntimeError("Failed to untaint node") from e

    def list_node_taints(self) -> list[dict]:
        """List all node taints."""
        params: dict[str, Any] = {}
        try:
            nodes = self.core.list_node().items
            result = []
            for node in nodes:
                if node.spec and node.spec.taints:
                    for taint in node.spec.taints:
                        result.append(
                            {
                                "node_name": node.metadata.name,
                                "taint_key": taint.key,
                                "taint_value": taint.value,
                                "taint_effect": taint.effect,
                            }
                        )

            self.log_action("list_node_taints", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("list_node_taints", params, error=e)
            raise RuntimeError("Failed to list node taints") from e

    def set_node_affinity(self, pod_name: str, namespace: str, affinity: dict) -> dict:
        """Set node affinity for a pod."""
        params = {"pod_name": pod_name, "namespace": namespace, "affinity": affinity}
        try:
            pod = self.core.read_namespaced_pod(pod_name, namespace)

            # Initialize affinity if not present
            if not pod.spec:
                pod.spec = _km.k8s_client.V1PodSpec()
            if not pod.spec.affinity:
                pod.spec.affinity = _km.k8s_client.V1Affinity()

            # Set node affinity
            pod.spec.affinity.node_affinity = _km.k8s_client.V1NodeAffinity(**affinity)

            self.core.patch_namespaced_pod(pod_name, namespace, pod)
            result = {
                "pod_name": pod_name,
                "namespace": namespace,
                "status": "affinity_set",
            }
            self.log_action("set_node_affinity", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("set_node_affinity", params, error=e)
            raise RuntimeError("Failed to set node affinity") from e

    def get_node_affinity(self, pod_name: str, namespace: str) -> dict:
        """Get node affinity for a pod."""
        params = {"pod_name": pod_name, "namespace": namespace}
        try:
            pod = self.core.read_namespaced_pod(pod_name, namespace)

            result = {
                "pod_name": pod_name,
                "namespace": namespace,
                "node_affinity": (
                    pod.spec.affinity.node_affinity._asdict()
                    if (pod.spec.affinity and pod.spec.affinity.node_affinity)
                    else None
                ),
            }
            self.log_action("get_node_affinity", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("get_node_affinity", params, error=e)
            raise RuntimeError("Failed to get node affinity") from e

    def set_pod_anti_affinity(
        self, pod_name: str, namespace: str, anti_affinity: dict
    ) -> dict:
        """Set pod anti-affinity for a pod."""
        params = {
            "pod_name": pod_name,
            "namespace": namespace,
            "anti_affinity": anti_affinity,
        }
        try:
            pod = self.core.read_namespaced_pod(pod_name, namespace)

            # Initialize affinity if not present
            if not pod.spec:
                pod.spec = _km.k8s_client.V1PodSpec()
            if not pod.spec.affinity:
                pod.spec.affinity = _km.k8s_client.V1Affinity()

            # Set pod anti-affinity
            pod.spec.affinity.pod_anti_affinity = _km.k8s_client.V1PodAntiAffinity(
                **anti_affinity
            )

            self.core.patch_namespaced_pod(pod_name, namespace, pod)
            result = {
                "pod_name": pod_name,
                "namespace": namespace,
                "status": "anti_affinity_set",
            }
            self.log_action("set_pod_anti_affinity", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("set_pod_anti_affinity", params, error=e)
            raise RuntimeError("Failed to set pod anti-affinity") from e

    def list_cluster_plugins(self) -> list[dict]:
        """List cluster plugins (dynamic admission controllers)."""
        params: dict[str, Any] = {}
        try:
            admission_api = self.admission
            validating_webhooks = (
                admission_api.list_validating_webhook_configuration().items
            )
            mutating_webhooks = (
                admission_api.list_mutating_webhook_configuration().items
            )

            result = []
            for webhook in validating_webhooks:
                result.append(
                    {
                        "name": webhook.metadata.name,
                        "type": "validating",
                        "webhooks": len(webhook.webhooks or []),
                        "created": self._ts(webhook.metadata.creation_timestamp),
                    }
                )

            for webhook in mutating_webhooks:
                result.append(
                    {
                        "name": webhook.metadata.name,
                        "type": "mutating",
                        "webhooks": len(webhook.webhooks or []),
                        "created": self._ts(webhook.metadata.creation_timestamp),
                    }
                )

            self.log_action("list_cluster_plugins", params, {"count": len(result)})
            return result
        except ImportError:
            raise RuntimeError("Admission client not available") from None
        except _km.ApiException as e:
            self.log_action("list_cluster_plugins", params, error=e)
            raise RuntimeError("Failed to list cluster plugins") from e

    def describe_cluster_plugin(self, name: str, plugin_type: str) -> dict:
        """Describe a cluster plugin."""
        params = {"name": name, "plugin_type": plugin_type}
        try:
            admission_api = self.admission

            if plugin_type == "validating":
                plugin = admission_api.read_validating_webhook_configuration(name)
            elif plugin_type == "mutating":
                plugin = admission_api.read_mutating_webhook_configuration(name)
            else:
                raise ValueError(f"Invalid plugin type: {plugin_type}")

            result = {
                "name": name,
                "type": plugin_type,
                "webhooks": plugin.webhooks if plugin.webhooks else [],
                "created": self._ts(plugin.metadata.creation_timestamp),
                "labels": plugin.metadata.labels,
                "annotations": self._annotations(plugin),
            }
            self.log_action("describe_cluster_plugin", params, result)
            return result
        except ImportError:
            raise RuntimeError("Admission client not available") from None
        except _km.ApiException as e:
            self.log_action("describe_cluster_plugin", params, error=e)
            raise RuntimeError("Failed to describe cluster plugin") from e

    def test_cluster_plugin(
        self, name: str, plugin_type: str, test_resource: dict
    ) -> dict:
        """Test a cluster plugin with a test resource."""
        params = {
            "name": name,
            "plugin_type": plugin_type,
            "test_resource": test_resource,
        }
        try:
            # This is a simplified test - in production would create actual test resource
            plugin_info = self.describe_cluster_plugin(name, plugin_type)

            result = {
                "name": name,
                "type": plugin_type,
                "test_result": "simulated",
                "webhook_count": len(plugin_info["webhooks"]),
                "test_resource": test_resource,
            }
            self.log_action("test_cluster_plugin", params, result)
            return result
        except Exception as e:
            self.log_action("test_cluster_plugin", params, error=e)
            raise RuntimeError("Failed to test cluster plugin") from e

    def get_cluster_info(self) -> dict:
        """Get cluster information."""
        params: dict[str, Any] = {}
        try:
            version = self.version_api.get_code()
            nodes = self.core.list_node().items

            result = {
                "version": version.git_version,
                "platform": version.platform,
                "nodes_count": len(nodes),
                "kubernetes_version": f"{version.major}.{version.minor}",
            }
            self.log_action("get_cluster_info", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("get_cluster_info", params, error=e)
            raise RuntimeError("Failed to get cluster info") from e

    def get_api_server_info(self) -> dict:
        """Get API server information."""
        params: dict[str, Any] = {}
        try:
            discovery_api = _km.k8s_client.DiscoveryV1API()
            server_groups = discovery_api.server_groups()

            result = {
                "api_groups": [group.name for group in server_groups.groups],
                "api_groups_count": len(server_groups.groups),
                "server_version": server_groups.server_version,
            }
            self.log_action("get_api_server_info", params, result)
            return result
        except ImportError:
            raise RuntimeError("Discovery client not available") from None
        except _km.ApiException as e:
            self.log_action("get_api_server_info", params, error=e)
            raise RuntimeError("Failed to get API server info") from e

    def validate_kubeconfig(self) -> KubeconfigValidationView:
        """Validate kubeconfig."""
        params: dict[str, Any] = {}
        try:
            from kubernetes import config

            # Loads and checks the file; the default client of the process stays.
            config.new_client_from_config()

            current_context = config.list_kube_config_contexts()[1]
            result = KubeconfigValidationView.from_upstream(
                status="valid", current_context=current_context, error=None
            )
            self.log_action("validate_kubeconfig", params, result.model_dump())
            return result
        except Exception as e:
            self.log_action("validate_kubeconfig", params, error=e)
            return KubeconfigValidationView.from_upstream(
                status="invalid", current_context=None, error="Operation failed"
            )
