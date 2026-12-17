"""WorkloadsMixin for KubernetesManager (split from k8s_manager.py)."""

import os
import subprocess
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import container_manager_mcp.k8s_manager as _km

if TYPE_CHECKING:
    # Type-checking-only ancestor providing the attribute/method surface this
    # mixin assumes once composed into KubernetesManager (self.core, self.apps,
    # self.namespace, self.log_action, self._ts, ...). Never part of the real
    # MRO -- see k8s/base.py and k8s/manager.py for the full explanation and
    # the before/after MRO proof.
    from container_manager_mcp.k8s.base import _K8sBase as _Base
else:
    _Base = object


class WorkloadsMixin(_Base):
    def list_services(self) -> list[dict]:
        params: dict[str, Any] = {}
        try:
            deps = self.apps.list_deployment_for_all_namespaces().items
            result = [self._deployment_summary(d) for d in deps]
            self.log_action("list_services", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("list_services", params, error=e)
            raise RuntimeError("Failed to list services") from e

    def create_service(
        self,
        name: str,
        image: str,
        replicas: int = 1,
        ports: dict[str, str] | None = None,
        mounts: list[str] | None = None,
    ) -> dict:
        params = {
            "name": name,
            "image": image,
            "replicas": replicas,
            "ports": ports,
            "mounts": mounts,
        }
        try:
            volumes, volume_mounts = self._parse_mounts(mounts)
            container_ports = []
            if ports:
                container_ports = [
                    _km.k8s_client.V1ContainerPort(container_port=int(cp.split("/")[0]))
                    for cp in ports
                ]
            container = _km.k8s_client.V1Container(
                name=name,
                image=image,
                ports=container_ports or None,
                volume_mounts=volume_mounts or None,
            )
            pod_spec = _km.k8s_client.V1PodSpec(
                containers=[container], volumes=volumes or None
            )
            template = _km.k8s_client.V1PodTemplateSpec(
                metadata=_km.k8s_client.V1ObjectMeta(labels={"app": name}),
                spec=pod_spec,
            )
            dep = _km.k8s_client.V1Deployment(
                metadata=_km.k8s_client.V1ObjectMeta(name=name, labels={"app": name}),
                spec=_km.k8s_client.V1DeploymentSpec(
                    replicas=replicas,
                    selector=_km.k8s_client.V1LabelSelector(match_labels={"app": name}),
                    template=template,
                ),
            )
            created = self.apps.create_namespaced_deployment(self.namespace, dep)

            if ports:
                svc_ports = [
                    _km.k8s_client.V1ServicePort(
                        port=int(host_port),
                        target_port=int(container_port.split("/")[0]),
                    )
                    for container_port, host_port in ports.items()
                ]
                svc = _km.k8s_client.V1Service(
                    metadata=_km.k8s_client.V1ObjectMeta(name=name),
                    spec=_km.k8s_client.V1ServiceSpec(
                        selector={"app": name}, ports=svc_ports
                    ),
                )
                self.core.create_namespaced_service(self.namespace, svc)

            result = self._deployment_summary(created)
            self.log_action("create_service", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("create_service", params, error=e)
            raise RuntimeError("Failed to create service") from e

    def remove_service(self, service_id: str) -> dict:
        params = {"service_id": service_id}
        try:
            self.apps.delete_namespaced_deployment(service_id, self.namespace)
            try:
                self.core.delete_namespaced_service(service_id, self.namespace)
            except _km.ApiException:
                pass
            result = {"removed": service_id}
            self.log_action("remove_service", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("remove_service", params, error=e)
            raise RuntimeError("Failed to remove service") from e

    def inspect_service(self, service_id: str) -> dict:
        params = {"service_id": service_id}
        try:
            dep = self.apps.read_namespaced_deployment(service_id, self.namespace)
            result = dep.to_dict()
            self.log_action("inspect_service", params, {"id": service_id})
            return result
        except _km.ApiException as e:
            self.log_action("inspect_service", params, error=e)
            raise RuntimeError("Failed to inspect service") from e

    def list_deployments(self, namespace: str | None = None) -> list[dict]:
        """List the deployments of a namespace, one summary per deployment."""
        params = {"namespace": namespace}
        try:
            deps = self.apps.list_namespaced_deployment(
                namespace or self.namespace
            ).items
            result = [self._deployment_summary(d) for d in deps]
            self.log_action("list_deployments", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("list_deployments", params, error=e)
            raise RuntimeError("Failed to list deployments") from e

    def scale_service(
        self, service_id: str, replicas: int, namespace: str | None = None
    ) -> dict:
        params = {"service_id": service_id, "replicas": replicas, "namespace": namespace}
        try:
            self.apps.patch_namespaced_deployment_scale(
                service_id, namespace or self.namespace, {"spec": {"replicas": replicas}}
            )
            result = {"service": service_id, "replicas": replicas, "scaled": True}
            self.log_action("scale_service", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("scale_service", params, error=e)
            raise RuntimeError("Failed to scale service") from e

    def _update_service_container(
        self, service_id: str, image: str | None, env: list[str] | None
    ) -> dict:
        container: dict[str, Any] = {"name": service_id}
        if image:
            container["image"] = image
        if env is not None:
            container["env"] = [
                {"name": k, "value": v} for k, _, v in (e.partition("=") for e in env)
            ]
        return container

    def _update_service_pod_spec(
        self, container: dict, constraints: list[str] | None
    ) -> dict:
        pod_spec: dict[str, Any] = {"containers": [container]}
        if constraints is not None:
            pod_spec["nodeSelector"] = self._constraints_to_node_selector(constraints)
        return pod_spec

    def _update_service_body(
        self,
        service_id: str,
        image: str | None,
        replicas: int | None,
        env: list[str] | None,
        constraints: list[str] | None,
        labels: dict[str, str] | None,
        force: bool,
    ) -> dict:
        container = self._update_service_container(service_id, image, env)
        pod_spec = self._update_service_pod_spec(container, constraints)
        template_meta: dict[str, Any] = {}
        if force:
            template_meta["annotations"] = {"container-manager/restartedAt": "force"}
        spec: dict[str, Any] = {"template": {"spec": pod_spec}}
        if template_meta:
            spec["template"]["metadata"] = template_meta
        if replicas is not None:
            spec["replicas"] = replicas
        body: dict[str, Any] = {"spec": spec}
        if labels is not None:
            body["metadata"] = {"labels": labels}
        return body

    def update_service(
        self,
        service_id: str,
        image: str | None = None,
        replicas: int | None = None,
        env: list[str] | None = None,
        constraints: list[str] | None = None,
        labels: dict[str, str] | None = None,
        force: bool = False,
    ) -> dict:
        """Patch a Deployment in place (image, replicas, env, nodeSelector)."""
        params = {
            "service_id": service_id,
            "image": image,
            "replicas": replicas,
            "env": env,
            "constraints": constraints,
            "labels": labels,
            "force": force,
        }
        try:
            body = self._update_service_body(
                service_id, image, replicas, env, constraints, labels, force
            )
            self.apps.patch_namespaced_deployment(service_id, self.namespace, body)
            result = {"service": service_id, "updated": True, "image": image}
            self.log_action("update_service", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("update_service", params, error=e)
            raise RuntimeError("Failed to update service") from e

    def _service_ps_pod_error(self, status) -> str:
        for cs in (status.container_statuses or []) if status else []:
            waiting = cs.state.waiting if cs.state else None
            if waiting and waiting.reason:
                return waiting.reason
        return ""

    def _service_ps_summary(self, pod) -> dict:
        status = pod.status
        state = status.phase if status else "unknown"
        return {
            "id": pod.metadata.name,
            "node": pod.spec.node_name or "",
            "desired_state": "Running",
            "state": state,
            "error": self._service_ps_pod_error(status),
            "timestamp": self._ts(pod.metadata.creation_timestamp),
        }

    def service_ps(self, service_id: str) -> list[dict]:
        params = {"service_id": service_id}
        try:
            pods = self.core.list_namespaced_pod(
                self.namespace, label_selector=f"app={service_id}"
            ).items
            result = [self._service_ps_summary(pod) for pod in pods]
            self.log_action("service_ps", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("service_ps", params, error=e)
            raise RuntimeError("Failed to list service tasks") from e

    def _service_logs_pods(self, service_id: str):
        return self.core.list_namespaced_pod(
            self.namespace, label_selector=f"app={service_id}"
        ).items

    def _service_streaming_logs(self, pods, tail: int) -> str:
        from kubernetes.stream import stream

        chunks = []
        for pod in pods:
            try:
                logs = stream(
                    self.core.read_namespaced_pod_log,
                    pod.metadata.name,
                    self.namespace,
                    tail_lines=tail,
                    follow=True,
                    timestamps=True,
                )
                chunks.append(
                    f"=== {pod.metadata.name} (streaming) ===\n{logs if isinstance(logs, str) else str(logs)}"
                )
            except _km.ApiException:
                chunks.append(f"=== {pod.metadata.name} ===\nNo logs available")
        return "\n".join(chunks)

    def _service_regular_logs(self, pods, tail: int) -> str:
        chunks = []
        for pod in pods:
            try:
                log = self.core.read_namespaced_pod_log(
                    pod.metadata.name,
                    self.namespace,
                    tail_lines=tail,
                    timestamps=True,
                )
            except _km.ApiException:
                log = ""
            chunks.append(f"=== {pod.metadata.name} ===\n{log}")
        return "\n".join(chunks)

    def service_logs(
        self, service_id: str, tail: int = 100, follow: bool = False
    ) -> dict:
        params = {"service_id": service_id, "tail": tail, "follow": follow}
        try:
            pods = self._service_logs_pods(service_id)

            if follow:
                result = {
                    "service": service_id,
                    "logs": self._service_streaming_logs(pods, tail),
                    "streaming": True,
                    "tail": tail,
                }
            else:
                result = {
                    "service": service_id,
                    "logs": self._service_regular_logs(pods, tail),
                    "streaming": False,
                    "tail": tail,
                }

            self.log_action("service_logs", params, {"service": service_id})
            return result
        except ImportError:
            # Fallback to regular logs if stream not available
            pods = self._service_logs_pods(service_id)
            result = {
                "service": service_id,
                "logs": self._service_regular_logs(pods, tail),
                "streaming": False,
                "tail": tail,
                "note": "Streaming not available",
            }
            self.log_action("service_logs", params, {"service": service_id})
            return result
        except _km.ApiException as e:
            self.log_action("service_logs", params, error=e)
            raise RuntimeError("Failed to get service logs") from e

    def list_pods(
        self,
        namespace: str | None = None,
        label_selector: str | None = None,
        all_namespaces: bool = False,
    ) -> list[dict]:
        """List pods in a namespace, or in every namespace with ``all_namespaces``."""
        params = {
            "namespace": namespace,
            "label_selector": label_selector,
            "all_namespaces": all_namespaces,
        }
        try:
            ns = namespace or self.namespace
            kwargs = {"label_selector": label_selector} if label_selector else {}
            if all_namespaces:
                pods = self.core.list_pod_for_all_namespaces(**kwargs).items
            else:
                pods = self.core.list_namespaced_pod(ns, **kwargs).items
            result = [
                {
                    "name": pod.metadata.name,
                    "namespace": pod.metadata.namespace,
                    "status": pod.status.phase if pod.status else "unknown",
                    "node": pod.spec.node_name or "",
                    "created": self._ts(pod.metadata.creation_timestamp),
                    "labels": pod.metadata.labels or {},
                    "restarts": sum(
                        cs.restart_count or 0
                        for cs in (
                            getattr(pod.status, "container_statuses", None) or []
                        )
                    ),
                }
                for pod in pods
            ]
            self.log_action("list_pods", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("list_pods", params, error=e)
            raise RuntimeError("Failed to list pods") from e

    def describe_pod(self, pod_name: str, namespace: str | None = None) -> dict:
        """Get detailed pod information."""
        params = {"pod_name": pod_name, "namespace": namespace}
        try:
            ns = namespace or self.namespace
            pod = self.core.read_namespaced_pod(pod_name, ns)
            result = pod.to_dict()
            self.log_action("describe_pod", params, {"name": pod_name})
            return result
        except _km.ApiException as e:
            self.log_action("describe_pod", params, error=e)
            raise RuntimeError("Failed to describe pod") from e

    def exec_pod(
        self,
        pod_name: str,
        namespace: str | None = None,
        command: list[str] | None = None,
        container: str | None = None,
    ) -> dict:
        """Execute command in pod using WebSocket streaming."""
        params = {
            "pod_name": pod_name,
            "namespace": namespace,
            "command": command,
            "container": container,
        }
        try:
            from kubernetes.stream import stream

            ns = namespace or self.namespace
            if not command:
                command = ["/bin/sh"]

            resp = stream(
                self.core.connect_get_namespaced_pod_exec,
                pod_name,
                ns,
                command=command,
                container=container,
                stderr=True,
                stdin=False,
                stdout=True,
                tty=False,
            )

            result = {
                "pod": pod_name,
                "namespace": ns,
                "container": container or "",
                "command": command,
                "output": resp if isinstance(resp, str) else str(resp),
                "exit_code": 0,
            }
            self.log_action("exec_pod", params, result)
            return result
        except ImportError:
            raise RuntimeError(
                "kubernetes.stream module not available - install kubernetes package with websocket support"
            ) from None
        except _km.ApiException as e:
            self.log_action("exec_pod", params, error=e)
            raise RuntimeError("Failed to exec in pod") from e

    def port_forward_pod(
        self,
        pod_name: str,
        namespace: str | None = None,
        local_port: int = 8080,
        remote_port: int = 80,
    ) -> dict:
        """Port forward to a pod using WebSocket streaming."""
        params = {
            "pod_name": pod_name,
            "namespace": namespace,
            "local_port": local_port,
            "remote_port": remote_port,
        }
        try:
            from kubernetes.stream import stream

            ns = namespace or self.namespace

            # Start port forwarding
            stream(
                self.core.connect_get_namespaced_pod_portforward,
                pod_name,
                ns,
                ports=f"{local_port}:{remote_port}",
            )

            result = {
                "pod": pod_name,
                "namespace": ns,
                "local_port": local_port,
                "remote_port": remote_port,
                "status": "forwarding",
                "note": "Port forwarding requires long-running connection - this is a synchronous implementation",
            }
            self.log_action("port_forward_pod", params, result)
            return result
        except ImportError:
            raise RuntimeError(
                "kubernetes.stream module not available - install kubernetes package with websocket support"
            ) from None
        except _km.ApiException as e:
            self.log_action("port_forward_pod", params, error=e)
            raise RuntimeError("Failed to port forward to pod") from e

    def attach_pod(
        self, pod_name: str, namespace: str | None = None, container: str | None = None
    ) -> dict:
        """Attach to a running container in a pod."""
        params = {"pod_name": pod_name, "namespace": namespace, "container": container}
        try:
            from kubernetes.stream import stream

            ns = namespace or self.namespace

            resp = stream(
                self.core.connect_get_namespaced_pod_attach,
                pod_name,
                ns,
                container=container,
                stderr=True,
                stdin=True,
                stdout=True,
                tty=True,
            )

            result = {
                "pod": pod_name,
                "namespace": ns,
                "container": container or "",
                "output": resp if isinstance(resp, str) else str(resp),
                "status": "attached",
            }
            self.log_action("attach_pod", params, result)
            return result
        except ImportError:
            raise RuntimeError(
                "kubernetes.stream module not available - install kubernetes package with websocket support"
            ) from None
        except _km.ApiException as e:
            self.log_action("attach_pod", params, error=e)
            raise RuntimeError("Failed to attach to pod") from e

    def cp_pod(
        self,
        pod_name: str,
        namespace: str | None = None,
        source: str | None = None,
        destination: str | None = None,
    ) -> dict:
        """Copy files to/from a pod, delegating to :meth:`copy_to_pod` /
        :meth:`copy_from_pod`.

        Direction is inferred from the paths (an absolute pod ``source`` or a
        non-absolute local ``destination`` means pod-to-local). The real
        ``kubectl cp`` transfer — and its path-traversal safety — lives in the
        two delegate methods; this wrapper carries no tar logic of its own.
        """
        if not source or not destination:
            raise ValueError("Both source and destination must be provided")
        ns = namespace or self.namespace
        is_pod_to_local = source.startswith("/") or not destination.startswith("/")
        if is_pod_to_local:
            return self.copy_from_pod(pod_name, ns, source, destination)
        return self.copy_to_pod(pod_name, ns, source, destination)

    def list_statefulsets(self, namespace: str | None = None) -> list[dict]:
        """List StatefulSets in a namespace."""
        params = {"namespace": namespace}
        try:
            ns = namespace or self.namespace
            statefulsets = self.apps.list_namespaced_stateful_set(ns).items
            result = [
                {
                    "name": sts.metadata.name,
                    "namespace": sts.metadata.namespace,
                    "replicas": sts.spec.replicas if sts.spec else 0,
                    "ready_replicas": sts.status.ready_replicas if sts.status else 0,
                    "created": self._ts(sts.metadata.creation_timestamp),
                }
                for sts in statefulsets
            ]
            self.log_action("list_statefulsets", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("list_statefulsets", params, error=e)
            raise RuntimeError("Failed to list statefulsets") from e

    def scale_statefulset(
        self, name: str, namespace: str | None = None, replicas: int = 1
    ) -> dict:
        """Scale a StatefulSet."""
        params = {"name": name, "namespace": namespace, "replicas": replicas}
        try:
            ns = namespace or self.namespace
            self.apps.patch_namespaced_stateful_set_scale(
                name, ns, {"spec": {"replicas": replicas}}
            )
            result = {"name": name, "replicas": replicas, "scaled": True}
            self.log_action("scale_statefulset", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("scale_statefulset", params, error=e)
            raise RuntimeError("Failed to scale statefulset") from e

    def list_daemonsets(self, namespace: str | None = None) -> list[dict]:
        """List DaemonSets in a namespace."""
        params = {"namespace": namespace}
        try:
            ns = namespace or self.namespace
            daemonsets = self.apps.list_namespaced_daemon_set(ns).items
            result = [
                {
                    "name": ds.metadata.name,
                    "namespace": ds.metadata.namespace,
                    "desired_number_scheduled": (
                        ds.status.desired_number_scheduled if ds.status else 0
                    ),
                    "current_number_scheduled": (
                        ds.status.current_number_scheduled if ds.status else 0
                    ),
                    "number_ready": ds.status.number_ready if ds.status else 0,
                    "created": self._ts(ds.metadata.creation_timestamp),
                }
                for ds in daemonsets
            ]
            self.log_action("list_daemonsets", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("list_daemonsets", params, error=e)
            raise RuntimeError("Failed to list daemonsets") from e

    # Rollouts follow kubectl's semantics: a restart stamps the POD TEMPLATE
    # (spec.template.metadata.annotations), history and undo read the
    # Deployment's ReplicaSets or the StatefulSet/DaemonSet ControllerRevisions.
    _ROLLOUT_KINDS = ("deployment", "statefulset", "daemonset")
    _REVISION = "deployment.kubernetes.io/revision"

    _ROLLOUT_ALIASES = {
        "deploy": "deployment",
        "deployments": "deployment",
        "sts": "statefulset",
        "statefulsets": "statefulset",
        "ds": "daemonset",
        "daemonsets": "daemonset",
    }
    _ROLLOUT_SUFFIX = {
        "deployment": "deployment",
        "statefulset": "stateful_set",
        "daemonset": "daemon_set",
    }

    def _rollout_kind(self, resource_type: str) -> str:
        kind = resource_type.lower().replace("-", "").replace("_", "")
        kind = self._ROLLOUT_ALIASES.get(kind, kind)
        if kind not in self._ROLLOUT_KINDS:
            raise ValueError(
                f"rollouts apply to {', '.join(self._ROLLOUT_KINDS)}; got {resource_type!r}"
            )
        return kind

    def _read_rollout(self, kind: str, name: str, ns: str):
        return getattr(self.apps, f"read_namespaced_{self._ROLLOUT_SUFFIX[kind]}")(
            name, ns
        )

    def _patch_rollout(self, kind: str, name: str, ns: str, body):
        return getattr(self.apps, f"patch_namespaced_{self._ROLLOUT_SUFFIX[kind]}")(
            name, ns, body
        )

    @staticmethod
    def _owned_by(obj, uid: str) -> bool:
        return any(o.uid == uid for o in (obj.metadata.owner_references or []))

    def _deployment_revisions(self, dep, ns: str) -> list:
        replica_sets = self.apps.list_namespaced_replica_set(ns).items
        owned = [rs for rs in replica_sets if self._owned_by(rs, dep.metadata.uid)]
        return sorted(
            owned,
            key=lambda rs: int(
                (rs.metadata.annotations or {}).get(self._REVISION, "0")
            ),
        )

    def _controller_revisions(self, obj, ns: str) -> list:
        revisions = self.apps.list_namespaced_controller_revision(ns).items
        owned = [r for r in revisions if self._owned_by(r, obj.metadata.uid)]
        return sorted(owned, key=lambda r: r.revision)

    @staticmethod
    def _rollout_complete(kind: str, obj) -> tuple[bool, str]:
        spec, status, meta = obj.spec, obj.status, obj.metadata
        observed = getattr(status, "observed_generation", None) or 0
        if observed < (meta.generation or 0):
            return False, "waiting for the controller to observe the new generation"
        if kind == "daemonset":
            want = status.desired_number_scheduled or 0
            updated = status.updated_number_scheduled or 0
            ready = status.number_available or 0
            if updated < want:
                return False, f"{updated} of {want} updated pods scheduled"
            if ready < want:
                return False, f"{ready} of {want} updated pods available"
            return True, "daemon set rolled out"
        want = spec.replicas if spec.replicas is not None else 1
        updated = status.updated_replicas or 0
        if kind == "statefulset":
            ready = status.ready_replicas or 0
            if updated < want or ready < want:
                return False, f"{min(updated, ready)} of {want} pods updated and ready"
            if (
                status.update_revision
                and status.current_revision != status.update_revision
            ):
                return False, "waiting for the partitioned roll out to finish"
            return True, "stateful set rolled out"
        total = status.replicas or 0
        available = status.available_replicas or 0
        if updated < want:
            return False, f"{updated} of {want} new replicas updated"
        if total > updated:
            return False, f"{total - updated} old replicas pending termination"
        if available < updated:
            return False, f"{available} of {updated} updated replicas available"
        return True, "deployment successfully rolled out"

    def rollout_status(
        self, resource_type: str, name: str, namespace: str | None = None
    ) -> dict:
        """Report whether a Deployment/StatefulSet/DaemonSet rollout is complete."""
        params = {"resource_type": resource_type, "name": name, "namespace": namespace}
        try:
            ns = namespace or self.namespace
            kind = self._rollout_kind(resource_type)
            obj = self._read_rollout(kind, name, ns)
            complete, message = self._rollout_complete(kind, obj)
            status = obj.status
            result = {
                "name": name,
                "namespace": ns,
                "resource_type": kind,
                "complete": complete,
                "message": message,
                "generation": obj.metadata.generation,
                "observed_generation": getattr(status, "observed_generation", None),
                "replicas": getattr(obj.spec, "replicas", None),
                "ready_replicas": getattr(status, "ready_replicas", None)
                or getattr(status, "number_ready", None)
                or 0,
                "updated_replicas": getattr(status, "updated_replicas", None)
                or getattr(status, "updated_number_scheduled", None)
                or 0,
                "revision": (obj.metadata.annotations or {}).get(self._REVISION),
            }
            self.log_action("rollout_status", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("rollout_status", params, error=e)
            raise RuntimeError("Failed to check rollout status") from e

    def rollout_history(
        self, resource_type: str, name: str, namespace: str | None = None
    ) -> list[dict]:
        """List the revisions of a rollout with their images and change cause."""
        params = {"resource_type": resource_type, "name": name, "namespace": namespace}
        try:
            ns = namespace or self.namespace
            kind = self._rollout_kind(resource_type)
            obj = self._read_rollout(kind, name, ns)
            result = []
            if kind == "deployment":
                current = (obj.metadata.annotations or {}).get(self._REVISION)
                for rs in self._deployment_revisions(obj, ns):
                    annotations = rs.metadata.annotations or {}
                    revision = annotations.get(self._REVISION)
                    result.append(
                        {
                            "revision": int(revision or 0),
                            "replica_set": rs.metadata.name,
                            "images": [
                                c.image for c in rs.spec.template.spec.containers
                            ],
                            "change_cause": annotations.get(
                                "kubernetes.io/change-cause"
                            ),
                            "current": revision == current,
                            "created": self._ts(rs.metadata.creation_timestamp),
                        }
                    )
            else:
                revisions = self._controller_revisions(obj, ns)
                for rev in revisions:
                    result.append(
                        {
                            "revision": rev.revision,
                            "controller_revision": rev.metadata.name,
                            "current": rev is revisions[-1],
                            "created": self._ts(rev.metadata.creation_timestamp),
                        }
                    )
            self.log_action("rollout_history", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("rollout_history", params, error=e)
            raise RuntimeError("Failed to get rollout history") from e

    def rollout_restart(
        self, resource_type: str, name: str, namespace: str | None = None
    ) -> dict:
        """Restart a rollout (kubectl rollout restart): stamp the pod template."""
        params = {"resource_type": resource_type, "name": name, "namespace": namespace}
        try:
            ns = namespace or self.namespace
            kind = self._rollout_kind(resource_type)
            stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            body = {
                "spec": {
                    "template": {
                        "metadata": {
                            "annotations": {"kubectl.kubernetes.io/restartedAt": stamp}
                        }
                    }
                }
            }
            self._patch_rollout(kind, name, ns, body)
            result = {
                "name": name,
                "namespace": ns,
                "resource_type": kind,
                "restarted": True,
                "restarted_at": stamp,
            }
            self.log_action("rollout_restart", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("rollout_restart", params, error=e)
            raise RuntimeError("Failed to restart rollout") from e

    def rollout_undo(
        self,
        resource_type: str,
        name: str,
        namespace: str | None = None,
        revision: int | None = None,
    ) -> dict:
        """Roll back to a revision (default: the previous one), like kubectl rollout undo."""
        params = {
            "resource_type": resource_type,
            "name": name,
            "namespace": namespace,
            "revision": revision,
        }
        try:
            ns = namespace or self.namespace
            kind = self._rollout_kind(resource_type)
            obj = self._read_rollout(kind, name, ns)
            if kind == "deployment":
                history = self._deployment_revisions(obj, ns)
                current = int((obj.metadata.annotations or {}).get(self._REVISION, "0"))
                by_rev = {
                    int((rs.metadata.annotations or {}).get(self._REVISION, "0")): rs
                    for rs in history
                }
                target = revision or max(
                    (r for r in by_rev if r < current), default=None
                )
                if target is None or target not in by_rev:
                    raise ValueError(
                        f"no revision {revision or 'before ' + str(current)} for {name}"
                    )
                template = self.core.api_client.sanitize_for_serialization(
                    by_rev[target].spec.template
                )
                (template.get("metadata") or {}).get("labels", {}).pop(
                    "pod-template-hash", None
                )
                self.apps.patch_namespaced_deployment(
                    name,
                    ns,
                    [{"op": "replace", "path": "/spec/template", "value": template}],
                )
            else:
                revisions = self._controller_revisions(obj, ns)
                by_rev = {r.revision: r for r in revisions}
                current = revisions[-1].revision if revisions else 0
                target = revision or max(
                    (r for r in by_rev if r < current), default=None
                )
                if target is None or target not in by_rev:
                    raise ValueError(
                        f"no revision {revision or 'before ' + str(current)} for {name}"
                    )
                self._patch_rollout(kind, name, ns, by_rev[target].data)
            result = {
                "name": name,
                "namespace": ns,
                "resource_type": kind,
                "undone": True,
                "from_revision": current,
                "to_revision": target,
            }
            self.log_action("rollout_undo", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("rollout_undo", params, error=e)
            raise RuntimeError("Failed to undo rollout") from e

    def rollout_pause(
        self, resource_type: str, name: str, namespace: str | None = None
    ) -> dict:
        """Pause a rollout."""
        params = {"resource_type": resource_type, "name": name, "namespace": namespace}
        try:
            ns = namespace or self.namespace
            if resource_type == "deployment":
                apps_ext = self.apps
                apps_ext.patch_namespaced_deployment(
                    name, ns, {"spec": {"paused": True}}
                )
            result = {"name": name, "resource_type": resource_type, "paused": True}
            self.log_action("rollout_pause", params, result)
            return result
        except ImportError:
            raise RuntimeError("Apps extension API not available") from None
        except _km.ApiException as e:
            self.log_action("rollout_pause", params, error=e)
            raise RuntimeError("Failed to pause rollout") from e

    def rollout_resume(
        self, resource_type: str, name: str, namespace: str | None = None
    ) -> dict:
        """Resume a paused rollout."""
        params = {"resource_type": resource_type, "name": name, "namespace": namespace}
        try:
            ns = namespace or self.namespace
            if resource_type == "deployment":
                apps_ext = self.apps
                apps_ext.patch_namespaced_deployment(
                    name, ns, {"spec": {"paused": False}}
                )
            result = {"name": name, "resource_type": resource_type, "resumed": True}
            self.log_action("rollout_resume", params, result)
            return result
        except ImportError:
            raise RuntimeError("Apps extension API not available") from None
        except _km.ApiException as e:
            self.log_action("rollout_resume", params, error=e)
            raise RuntimeError("Failed to resume rollout") from e

    def list_jobs(self, namespace: str | None = None) -> list[dict]:
        """List Jobs in a namespace."""
        params = {"namespace": namespace}
        try:
            ns = namespace or self.namespace
            jobs = self.batch.list_namespaced_job(ns).items
            result = [
                {
                    "name": job.metadata.name,
                    "namespace": job.metadata.namespace,
                    "completions": job.spec.completions if job.spec else 0,
                    "parallelism": job.spec.parallelism if job.spec else 0,
                    "succeeded": job.status.succeeded if job.status else 0,
                    "failed": job.status.failed if job.status else 0,
                    "active": job.status.active if job.status else 0,
                    "created": self._ts(job.metadata.creation_timestamp),
                }
                for job in jobs
            ]
            self.log_action("list_jobs", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("list_jobs", params, error=e)
            raise RuntimeError("Failed to list jobs") from e

    def list_cron_jobs(self, namespace: str | None = None) -> list[dict]:
        """List CronJobs in a namespace."""
        params = {"namespace": namespace}
        try:
            batch_api = self.batch
            ns = namespace or self.namespace
            cronjobs = batch_api.list_namespaced_cron_job(ns).items
            result = [
                {
                    "name": cj.metadata.name,
                    "namespace": cj.metadata.namespace,
                    "schedule": cj.spec.schedule if cj.spec else "",
                    "suspend": cj.spec.suspend if cj.spec else False,
                    "active": cj.status.active if cj.status else 0,
                    "last_schedule": (
                        self._ts(cj.status.last_schedule_time)
                        if cj.status and cj.status.last_schedule_time
                        else None
                    ),
                    "created": self._ts(cj.metadata.creation_timestamp),
                }
                for cj in cronjobs
            ]
            self.log_action("list_cron_jobs", params, {"count": len(result)})
            return result
        except ImportError:
            raise RuntimeError("Batch client not available") from None
        except _km.ApiException as e:
            self.log_action("list_cron_jobs", params, error=e)
            raise RuntimeError("Failed to list cron jobs") from e

    def list_replicasets(self, namespace: str | None = None) -> list[dict]:
        """List ReplicaSets in a namespace."""
        params = {"namespace": namespace}
        try:
            ns = namespace or self.namespace
            replicasets = self.apps.list_namespaced_replica_set(ns).items
            result = [
                {
                    "name": rs.metadata.name,
                    "namespace": rs.metadata.namespace,
                    "replicas": rs.spec.replicas if rs.spec else 0,
                    "available_replicas": (
                        rs.status.available_replicas if rs.status else 0
                    ),
                    "ready_replicas": rs.status.ready_replicas if rs.status else 0,
                    "created": self._ts(rs.metadata.creation_timestamp),
                }
                for rs in replicasets
            ]
            self.log_action("list_replicasets", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("list_replicasets", params, error=e)
            raise RuntimeError("Failed to list replicasets") from e

    def describe_job(self, name: str, namespace: str) -> dict:
        """Describe a Job."""
        params = {"name": name, "namespace": namespace}
        try:
            batch_api = self.batch
            job = batch_api.read_namespaced_job(name, namespace)
            result = {
                "name": job.metadata.name,
                "namespace": job.metadata.namespace,
                "spec": job.spec,
                "status": job.status,
                "created": self._ts(job.metadata.creation_timestamp),
                "labels": job.metadata.labels,
                "annotations": job.metadata.annotations,
            }
            self.log_action("describe_job", params, result)
            return result
        except ImportError:
            raise RuntimeError("Batch client not available") from None
        except _km.ApiException as e:
            self.log_action("describe_job", params, error=e)
            raise RuntimeError("Failed to describe Job") from e

    def create_job(self, name: str, namespace: str, spec: dict) -> dict:
        """Create a Job."""
        params = {"name": name, "namespace": namespace, "spec": spec}
        try:
            batch_api = self.batch
            job_spec = _km.k8s_client.V1JobSpec(**spec)
            job = _km.k8s_client.V1Job(
                metadata=_km.k8s_client.V1ObjectMeta(name=name), spec=job_spec
            )
            created = batch_api.create_namespaced_job(namespace, job)
            result = {
                "name": created.metadata.name,
                "namespace": created.metadata.namespace,
                "status": "created",
                "created": self._ts(created.metadata.creation_timestamp),
            }
            self.log_action("create_job", params, result)
            return result
        except ImportError:
            raise RuntimeError("Batch client not available") from None
        except _km.ApiException as e:
            self.log_action("create_job", params, error=e)
            raise RuntimeError("Failed to create Job") from e

    def delete_job(self, name: str, namespace: str) -> dict:
        """Delete a Job."""
        params = {"name": name, "namespace": namespace}
        try:
            batch_api = self.batch
            batch_api.delete_namespaced_job(name, namespace)
            result = {"name": name, "namespace": namespace, "status": "deleted"}
            self.log_action("delete_job", params, result)
            return result
        except ImportError:
            raise RuntimeError("Batch client not available") from None
        except _km.ApiException as e:
            self.log_action("delete_job", params, error=e)
            raise RuntimeError("Failed to delete Job") from e

    def describe_cron_job(self, name: str, namespace: str) -> dict:
        """Describe a CronJob."""
        params = {"name": name, "namespace": namespace}
        try:
            batch_api = self.batch
            cron_job = batch_api.read_namespaced_cron_job(name, namespace)
            result = {
                "name": cron_job.metadata.name,
                "namespace": cron_job.metadata.namespace,
                "spec": cron_job.spec,
                "status": cron_job.status,
                "created": self._ts(cron_job.metadata.creation_timestamp),
                "labels": cron_job.metadata.labels,
                "annotations": cron_job.metadata.annotations,
            }
            self.log_action("describe_cron_job", params, result)
            return result
        except ImportError:
            raise RuntimeError("Batch client not available") from None
        except _km.ApiException as e:
            self.log_action("describe_cron_job", params, error=e)
            raise RuntimeError("Failed to describe CronJob") from e

    def create_cron_job(self, name: str, namespace: str, spec: dict) -> dict:
        """Create a CronJob."""
        params = {"name": name, "namespace": namespace, "spec": spec}
        try:
            batch_api = self.batch
            cron_job_spec = _km.k8s_client.V1CronJobSpec(**spec)
            cron_job = _km.k8s_client.V1CronJob(
                metadata=_km.k8s_client.V1ObjectMeta(name=name), spec=cron_job_spec
            )
            created = batch_api.create_namespaced_cron_job(namespace, cron_job)
            result = {
                "name": created.metadata.name,
                "namespace": created.metadata.namespace,
                "status": "created",
                "created": self._ts(created.metadata.creation_timestamp),
            }
            self.log_action("create_cron_job", params, result)
            return result
        except ImportError:
            raise RuntimeError("Batch client not available") from None
        except _km.ApiException as e:
            self.log_action("create_cron_job", params, error=e)
            raise RuntimeError("Failed to create CronJob") from e

    def delete_cron_job(self, name: str, namespace: str) -> dict:
        """Delete a CronJob."""
        params = {"name": name, "namespace": namespace}
        try:
            batch_api = self.batch
            batch_api.delete_namespaced_cron_job(name, namespace)
            result = {"name": name, "namespace": namespace, "status": "deleted"}
            self.log_action("delete_cron_job", params, result)
            return result
        except ImportError:
            raise RuntimeError("Batch client not available") from None
        except _km.ApiException as e:
            self.log_action("delete_cron_job", params, error=e)
            raise RuntimeError("Failed to delete CronJob") from e

    def list_replica_sets(self, namespace: str | None = None) -> list[dict]:
        """List ReplicaSets."""
        params: dict[str, Any] = {"namespace": namespace}
        try:
            replica_sets = self.apps.list_namespaced_replica_set(
                namespace=namespace or self.namespace
            ).items
            result = [
                {
                    "name": rs.metadata.name,
                    "namespace": rs.metadata.namespace,
                    "replicas": rs.spec.replicas if rs.spec else None,
                    "ready_replicas": rs.status.ready_replicas if rs.status else None,
                    "status": rs.status,
                    "created": self._ts(rs.metadata.creation_timestamp),
                }
                for rs in replica_sets
            ]
            self.log_action("list_replica_sets", params, {"count": len(result)})
            return result
        except _km.ApiException as e:
            self.log_action("list_replica_sets", params, error=e)
            raise RuntimeError("Failed to list ReplicaSets") from e

    def describe_replica_set(self, name: str, namespace: str) -> dict:
        """Describe a ReplicaSet."""
        params = {"name": name, "namespace": namespace}
        try:
            rs = self.apps.read_namespaced_replica_set(name, namespace)
            result = {
                "name": rs.metadata.name,
                "namespace": rs.metadata.namespace,
                "spec": rs.spec,
                "status": rs.status,
                "created": self._ts(rs.metadata.creation_timestamp),
                "labels": rs.metadata.labels,
                "annotations": rs.metadata.annotations,
            }
            self.log_action("describe_replica_set", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("describe_replica_set", params, error=e)
            raise RuntimeError("Failed to describe ReplicaSet") from e

    def set_deployment_strategy(
        self, name: str, namespace: str, strategy: dict
    ) -> dict:
        """Set deployment strategy (recreate, rolling, custom)."""
        params = {"name": name, "namespace": namespace, "strategy": strategy}
        try:
            deployment = self.apps.read_namespaced_deployment(name, namespace)
            strategy_spec = _km.k8s_client.V1DeploymentStrategy(**strategy)
            deployment.spec.strategy = strategy_spec
            self.apps.patch_namespaced_deployment(name, namespace, deployment)
            result = {
                "name": name,
                "namespace": namespace,
                "status": "updated",
                "strategy": strategy,
            }
            self.log_action("set_deployment_strategy", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("set_deployment_strategy", params, error=e)
            raise RuntimeError("Failed to set deployment strategy") from e

    def get_deployment_strategy(self, name: str, namespace: str) -> dict:
        """Get current deployment strategy."""
        params = {"name": name, "namespace": namespace}
        try:
            deployment = self.apps.read_namespaced_deployment(name, namespace)
            result = {
                "name": name,
                "namespace": namespace,
                "strategy": (
                    deployment.spec.strategy._asdict()
                    if deployment.spec.strategy
                    else None
                ),
            }
            self.log_action("get_deployment_strategy", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("get_deployment_strategy", params, error=e)
            raise RuntimeError("Failed to get deployment strategy") from e

    def set_daemonset_update_strategy(
        self, name: str, namespace: str, strategy: dict
    ) -> dict:
        """Set DaemonSet update strategy."""
        params = {"name": name, "namespace": namespace, "strategy": strategy}
        try:
            daemonset = self.apps.read_namespaced_daemon_set(name, namespace)
            strategy_spec = _km.k8s_client.V1DaemonSetUpdateStrategy(**strategy)
            daemonset.spec.updateStrategy = strategy_spec
            self.apps.patch_namespaced_daemon_set(name, namespace, daemonset)
            result = {
                "name": name,
                "namespace": namespace,
                "status": "updated",
                "strategy": strategy,
            }
            self.log_action("set_daemonset_update_strategy", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("set_daemonset_update_strategy", params, error=e)
            raise RuntimeError(
                f"Failed to set DaemonSet update strategy: {type(e).__name__}"
            ) from e

    def get_daemonset_update_strategy(self, name: str, namespace: str) -> dict:
        """Get current DaemonSet update strategy."""
        params = {"name": name, "namespace": namespace}
        try:
            daemonset = self.apps.read_namespaced_daemon_set(name, namespace)
            result = {
                "name": name,
                "namespace": namespace,
                "strategy": (
                    daemonset.spec.updateStrategy._asdict()
                    if daemonset.spec.updateStrategy
                    else None
                ),
            }
            self.log_action("get_daemonset_update_strategy", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("get_daemonset_update_strategy", params, error=e)
            raise RuntimeError(
                f"Failed to get DaemonSet update strategy: {type(e).__name__}"
            ) from e

    def set_statefulset_update_strategy(
        self, name: str, namespace: str, strategy: dict
    ) -> dict:
        """Set StatefulSet update strategy."""
        params = {"name": name, "namespace": namespace, "strategy": strategy}
        try:
            statefulset = self.apps.read_namespaced_stateful_set(name, namespace)
            strategy_spec = _km.k8s_client.V1StatefulSetUpdateStrategy(**strategy)
            statefulset.spec.updateStrategy = strategy_spec
            self.apps.patch_namespaced_stateful_set(name, namespace, statefulset)
            result = {
                "name": name,
                "namespace": namespace,
                "status": "updated",
                "strategy": strategy,
            }
            self.log_action("set_statefulset_update_strategy", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("set_statefulset_update_strategy", params, error=e)
            raise RuntimeError(
                f"Failed to set StatefulSet update strategy: {type(e).__name__}"
            ) from e

    def get_statefulset_update_strategy(self, name: str, namespace: str) -> dict:
        """Get current StatefulSet update strategy."""
        params = {"name": name, "namespace": namespace}
        try:
            statefulset = self.apps.read_namespaced_stateful_set(name, namespace)
            result = {
                "name": name,
                "namespace": namespace,
                "strategy": (
                    statefulset.spec.updateStrategy._asdict()
                    if statefulset.spec.updateStrategy
                    else None
                ),
            }
            self.log_action("get_statefulset_update_strategy", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("get_statefulset_update_strategy", params, error=e)
            raise RuntimeError(
                f"Failed to get StatefulSet update strategy: {type(e).__name__}"
            ) from e

    def scale_replica_set(self, name: str, namespace: str, replicas: int) -> dict:
        """Scale a ReplicaSet to the specified number of replicas."""
        params = {"name": name, "namespace": namespace, "replicas": replicas}
        try:
            replica_set = self.apps.read_namespaced_replica_set(name, namespace)
            replica_set.spec.replicas = replicas
            self.apps.patch_namespaced_replica_set(name, namespace, replica_set)
            result = {
                "name": name,
                "namespace": namespace,
                "replicas": replicas,
                "status": "scaled",
            }
            self.log_action("scale_replica_set", params, result)
            return result
        except _km.ApiException as e:
            self.log_action("scale_replica_set", params, error=e)
            raise RuntimeError("Failed to scale ReplicaSet") from e

    def _kubectl_cp(self, src: str, dst: str, action: str) -> str:
        """Run ``kubectl cp <src> <dst>`` (binary-safe) and return stdout.

        Adds ``--context`` only when the manager carries one. Raises
        ``RuntimeError`` with stderr on a non-zero exit. ``kubectl cp`` streams
        a tar over the pod exec channel and extracts it itself, so path
        traversal from a malicious pod is handled by kubectl, not us.
        """
        cmd = ["kubectl", "cp", src, dst]
        context = getattr(self, "context", None)
        if context:
            cmd += ["--context", context]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", "replace").strip()
            stdout = proc.stdout.decode("utf-8", "replace").strip()
            raise RuntimeError(stderr or stdout or f"kubectl cp failed for {action}")
        return proc.stdout.decode("utf-8", "replace")

    def copy_to_pod(
        self, pod_name: str, namespace: str, source: str, destination: str
    ) -> dict:
        """Copy a local file/dir into a pod via ``kubectl cp``."""
        params = {
            "pod_name": pod_name,
            "namespace": namespace,
            "source": source,
            "destination": destination,
        }
        try:
            if not os.path.exists(source):
                raise FileNotFoundError(f"Source file not found: {source}")
            self._kubectl_cp(
                source, f"{namespace}/{pod_name}:{destination}", "copy_to_pod"
            )
            result = {
                "pod_name": pod_name,
                "namespace": namespace,
                "source": source,
                "destination": destination,
                "status": "copied",
                "direction": "local_to_pod",
            }
            self.log_action("copy_to_pod", params, result)
            return result
        except Exception as e:
            self.log_action("copy_to_pod", params, error=e)
            raise RuntimeError("Failed to copy to pod") from e

    def copy_from_pod(
        self, pod_name: str, namespace: str, source: str, destination: str
    ) -> dict:
        """Copy a file/dir out of a pod to the local host via ``kubectl cp``."""
        params = {
            "pod_name": pod_name,
            "namespace": namespace,
            "source": source,
            "destination": destination,
        }
        try:
            self._kubectl_cp(
                f"{namespace}/{pod_name}:{source}", destination, "copy_from_pod"
            )
            result = {
                "pod_name": pod_name,
                "namespace": namespace,
                "source": source,
                "destination": destination,
                "status": "copied",
                "direction": "pod_to_local",
            }
            self.log_action("copy_from_pod", params, result)
            return result
        except Exception as e:
            self.log_action("copy_from_pod", params, error=e)
            raise RuntimeError("Failed to copy from pod") from e

    def create_stateful_set(self, name: str, namespace: str, spec: dict) -> dict:
        """Create a StatefulSet."""
        params = {"name": name, "namespace": namespace, "spec": spec}
        try:
            apps_api = self.apps
            statefulset_spec = _km.k8s_client.V1StatefulSetSpec(**spec)
            statefulset = _km.k8s_client.V1StatefulSet(
                metadata=_km.k8s_client.V1ObjectMeta(name=name), spec=statefulset_spec
            )
            apps_api.create_namespaced_stateful_set(namespace, statefulset)
            result = {"name": name, "namespace": namespace, "status": "created"}
            self.log_action("create_stateful_set", params, result)
            return result
        except Exception as e:
            self.log_action("create_stateful_set", params, error=e)
            raise RuntimeError("Failed to create stateful set") from e

    def list_stateful_sets(self, namespace: str | None = None) -> list[dict]:
        """List StatefulSets."""
        params: dict[str, Any] = {"namespace": namespace}
        try:
            apps_api = self.apps
            statefulsets = apps_api.list_namespaced_stateful_set(
                namespace=namespace or self.namespace
            ).items
            result = [
                {
                    "name": sts.metadata.name,
                    "namespace": sts.metadata.namespace,
                    "replicas": sts.spec.replicas if sts.spec else 0,
                    "ready_replicas": sts.status.ready_replicas if sts.status else 0,
                    "created": self._ts(sts.metadata.creation_timestamp),
                }
                for sts in statefulsets
            ]
            self.log_action("list_stateful_sets", params, {"count": len(result)})
            return result
        except Exception as e:
            self.log_action("list_stateful_sets", params, error=e)
            raise RuntimeError("Failed to list stateful sets") from e

    def create_daemon_set(self, name: str, namespace: str, spec: dict) -> dict:
        """Create a DaemonSet."""
        params = {"name": name, "namespace": namespace, "spec": spec}
        try:
            apps_api = self.apps
            daemonset_spec = _km.k8s_client.V1DaemonSetSpec(**spec)
            daemonset = _km.k8s_client.V1DaemonSet(
                metadata=_km.k8s_client.V1ObjectMeta(name=name), spec=daemonset_spec
            )
            apps_api.create_namespaced_daemon_set(namespace, daemonset)
            result = {"name": name, "namespace": namespace, "status": "created"}
            self.log_action("create_daemon_set", params, result)
            return result
        except Exception as e:
            self.log_action("create_daemon_set", params, error=e)
            raise RuntimeError("Failed to create daemon set") from e

    def list_daemon_sets(self, namespace: str | None = None) -> list[dict]:
        """List DaemonSets."""
        params: dict[str, Any] = {"namespace": namespace}
        try:
            apps_api = self.apps
            daemonsets = apps_api.list_namespaced_daemon_set(
                namespace=namespace or self.namespace
            ).items
            result = [
                {
                    "name": ds.metadata.name,
                    "namespace": ds.metadata.namespace,
                    "desired_number_scheduled": (
                        ds.status.desired_number_scheduled if ds.status else 0
                    ),
                    "current_number_scheduled": (
                        ds.status.current_number_scheduled if ds.status else 0
                    ),
                    "created": self._ts(ds.metadata.creation_timestamp),
                }
                for ds in daemonsets
            ]
            self.log_action("list_daemon_sets", params, {"count": len(result)})
            return result
        except Exception as e:
            self.log_action("list_daemon_sets", params, error=e)
            raise RuntimeError("Failed to list daemon sets") from e
