"""Web routes: what a reverse proxy did, on top of the Kubernetes Ingress.

Rows: CONN-CONTAINER-MANAGER-MCP-R040, CONN-CONTAINER-MANAGER-MCP-R041,
CONN-CONTAINER-MANAGER-MCP-R042, CONN-CONTAINER-MANAGER-MCP-R043,
CONN-CONTAINER-MANAGER-MCP-R044, CONN-CONTAINER-MANAGER-MCP-R045,
CONN-CONTAINER-MANAGER-MCP-R046, CONN-CONTAINER-MANAGER-MCP-R047,
CONN-CONTAINER-MANAGER-MCP-R048.

The Ingress calls are those of the one networking client of the manager.
"""

import base64
import functools
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

from cryptography import x509

import container_manager_mcp.k8s_manager as _km
from container_manager_mcp.k8s import caddyfile as _caddyfile
from container_manager_mcp.k8s import ingress_log, web_probe
from container_manager_mcp.k8s import web_route_rules as rules

if TYPE_CHECKING:
    from container_manager_mcp.k8s.management import ManagementMixin as _Base
else:
    _Base = object

_CERT_MANAGER = ("cert-manager.io", "v1")
_CONTROLLER_SELECTOR = (
    "app.kubernetes.io/component=controller,"
    "app.kubernetes.io/name in (ingress-nginx,rke2-ingress-nginx)"
)
_MAX_ROUTES = 500
_MAX_CONTROLLERS = 10
_LOG_LINES = 2000
#: The backend name of a route that only redirects; no such Service is needed.
_REDIRECT_ONLY = "redirect-only"


def _answers_refusals(method: Callable[..., dict]) -> Callable[..., dict]:
    """A refusal is the reply; a failed cluster call is a plain error."""

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> dict:
        try:
            return method(*args, **kwargs)
        except rules.Refused as refusal:
            return refusal.reply
        except _km.ApiException as error:
            raise RuntimeError(
                f"{method.__name__} failed: the cluster answered "
                f"{getattr(error, 'status', 'an error')}"
            ) from error

    return wrapper


def _rule(name: str, path: str, service: str, port: int | str) -> dict[str, Any]:
    key = "number" if isinstance(port, int) else "name"
    backend = {"service": {"name": service, "port": {key: port}}}
    return {
        "host": name,
        "http": {"paths": [{"path": path, "pathType": "Prefix", "backend": backend}]},
    }


def _port(value: int | str) -> int | str:
    if isinstance(value, int) or value.isdigit():
        number = int(value)
        if not 1 <= number <= 65535:
            raise rules.Refused("INVALID_VALUE", "not a port", field="port")
        return number
    return rules.checked("port_name", value)


def _slug(name: str) -> str:
    return name.replace(".", "-")[:63].strip("-")


def _given(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


class WebRoutesMixin(_Base):
    # ------------------------------------------------------------- helpers
    def _all_routes(self, namespace: str | None = None) -> list[Any]:
        if namespace:
            return list(self.networking.list_namespaced_ingress(namespace).items)
        return list(self.networking.list_ingress_for_all_namespaces().items)

    def _claimed(self, names: list[str], own: str) -> None:
        """Refuse a name that another route serves."""
        routes = [
            ingress
            for ingress in self._all_routes()
            if rules.route_id(ingress) != own and not rules.is_canary(ingress)
        ]
        taken = {}
        for name in names:
            owners = [rules.route_id(i) for i in routes if rules.serves(i, name)]
            if owners:
                taken[name] = owners
        if taken:
            raise rules.Refused(
                "NAME_ALREADY_SERVED",
                "Another route already serves a name. Change that route instead.",
                served_by=taken,
            )

    def _service_has_port(self, service: str, namespace: str, port: Any) -> None:
        try:
            found = self.core.read_namespaced_service(service, namespace)
        except _km.ApiException as error:
            if getattr(error, "status", None) != 404:
                raise
            raise rules.Refused(
                "SERVICE_NOT_FOUND", f"no Service {namespace}/{service}"
            ) from error
        ports = [(p.port, p.name) for p in found.spec.ports or []]
        if not any(port in pair for pair in ports):
            raise rules.Refused(
                "PORT_NOT_FOUND",
                f"Service {namespace}/{service} has no port {port}",
                ports=[number for number, _ in ports],
            )

    def _tls_source(
        self, issuer: str | None, kind: str, secret: str | None, namespace: str
    ) -> list[str]:
        """Check the named issuer or secret; return what could not be checked."""
        try:
            if issuer:
                rules.checked("tls_issuer", issuer)
                if kind == "ClusterIssuer":
                    self.custom_objects.get_cluster_custom_object(
                        *_CERT_MANAGER, "clusterissuers", issuer
                    )
                else:
                    self.custom_objects.get_namespaced_custom_object(
                        *_CERT_MANAGER, namespace, "issuers", issuer
                    )
            else:
                found = self.core.read_namespaced_secret(secret, namespace)
                if found.type != "kubernetes.io/tls":
                    raise rules.Refused(
                        "TLS_SECRET_WRONG_TYPE", "the secret is not a TLS secret"
                    )
        except _km.ApiException as error:
            status = getattr(error, "status", None)
            source = "issuer" if issuer else "secret"
            if status == 404:
                raise rules.Refused(
                    f"TLS_{source.upper()}_NOT_FOUND", f"the {source} does not exist"
                ) from error
            if status != 403:
                raise
            return [f"the {source} was not checked: the credential may not read it"]
        return []

    def _ready_endpoints(self, namespace: str | None) -> dict[tuple, int]:
        """(namespace, service) -> ready endpoints."""
        api = self.discovery
        slices = (
            api.list_namespaced_endpoint_slice(namespace)
            if namespace
            else api.list_endpoint_slice_for_all_namespaces()
        ).items
        ready: dict[tuple, int] = {}
        for piece in slices:
            labels = piece.metadata.labels or {}
            key = (
                piece.metadata.namespace,
                labels.get("kubernetes.io/service-name"),
            )
            ready[key] = ready.get(key, 0) + sum(
                1
                for endpoint in piece.endpoints or []
                if endpoint.conditions is None or endpoint.conditions.ready is not False
            )
        return ready

    def _certificate_expiry(self) -> dict[tuple, str]:
        """(namespace, secret) -> expiry, from the cert-manager Certificates."""
        try:
            listed = self.custom_objects.list_cluster_custom_object(
                *_CERT_MANAGER, "certificates"
            )
        except _km.ApiException:
            return {}
        return {
            (item["metadata"]["namespace"], item["spec"]["secretName"]): item["status"][
                "notAfter"
            ]
            for item in listed.get("items", [])
            if item.get("status", {}).get("notAfter")
        }

    def _secret_expiry(self, namespace: str, secret: str) -> str:
        """The expiry of the public certificate in a secret; nothing else."""
        try:
            data = self.core.read_namespaced_secret(secret, namespace).data or {}
            pem = base64.b64decode(data["tls.crt"])
            return x509.load_pem_x509_certificate(pem).not_valid_after_utc.isoformat()
        except (_km.ApiException, KeyError, ValueError):
            return "unknown"

    def _described(
        self, ingress: Any, ready: dict[tuple, int], expiry: dict[tuple, str]
    ) -> dict[str, Any]:
        namespace = ingress.metadata.namespace
        view = rules.plain_view(ingress)
        if "redirect_to" in view["settings"]:
            view["targets"] = [
                t for t in view["targets"] if t["service"] != _REDIRECT_ONLY
            ]
        for target in view["targets"]:
            target["ready_endpoints"] = ready.get((namespace, target["service"]), 0)
        for entry in view["tls"]:
            entry["expires"] = expiry.get((namespace, entry["secret"]), "unknown")
        return view

    def _read_route(self, name: str, namespace: str) -> Any:
        try:
            return self.networking.read_namespaced_ingress(name, namespace)
        except _km.ApiException as error:
            if getattr(error, "status", None) != 404:
                raise
            raise rules.Refused(
                "ROUTE_NOT_FOUND", f"no route {namespace}/{name}"
            ) from error

    def _routes_serving(self, name: str) -> list[Any]:
        found = sorted(
            (i for i in self._all_routes() if rules.serves(i, name)),
            key=lambda i: (name not in rules.names_of(i), rules.is_canary(i)),
        )
        if not found:
            raise rules.Refused("ROUTE_NOT_FOUND", f"no route serves {name}")
        return found

    # --------------------------------------------------------------- write
    @_answers_refusals
    def publish_web_route(
        self,
        hostnames: list[str],
        service: str | None = None,
        port: int | str | None = None,
        namespace: str | None = None,
        name: str | None = None,
        path: str = "/",
        tls_issuer: str | None = None,
        tls_issuer_kind: Literal["ClusterIssuer", "Issuer"] = "ClusterIssuer",
        tls_secret: str | None = None,
        backend_protocol: Literal["HTTP", "HTTPS"] = "HTTP",
        body_size: str | None = None,
        connect_timeout: int | None = None,
        read_timeout: int | None = None,
        send_timeout: int | None = None,
        buffering: bool | None = None,
        request_buffering: bool | None = None,
        host_header: str | None = None,
        force_https: bool | None = None,
        redirect_to: str | None = None,
        redirect_permanent: bool = False,
        redirect_keep_path: bool = False,
        allow_external: bool = False,
        plain_http: bool = False,
    ) -> dict:
        """Publish names to a Service port with TLS (cert-manager issuer or secret).

        Give service and port, or redirect_to for a name that only redirects.
        Give one of tls_issuer, tls_secret or plain_http=true (no TLS).
        A name another route serves is refused. A name outside the configured
        internal domains needs allow_external=true.
        """
        names = list(dict.fromkeys(rules.hostname(h) for h in hostnames))
        if not names:
            raise rules.Refused("INVALID_VALUE", "give at least one name")
        rules.require_internal(names, allow_external)
        namespace = rules.checked("namespace", namespace or self.namespace)
        name = rules.checked("name", name or _slug(names[0]))
        path = rules.checked("path", path)
        if sum((bool(tls_issuer), bool(tls_secret), plain_http)) != 1:
            raise rules.Refused(
                "TLS_SOURCE", "give one of tls_issuer, tls_secret or plain_http"
            )
        if tls_secret:
            rules.checked("tls_secret", tls_secret)
        annotations: dict[str, str] = {
            rules.PREFIX + rules.ANNOTATED[key]: rules.annotation_value(key, value)
            for key, value in _given(
                {
                    "backend_protocol": backend_protocol,
                    "body_size": body_size,
                    "connect_timeout": connect_timeout,
                    "read_timeout": read_timeout,
                    "send_timeout": send_timeout,
                    "buffering": buffering,
                    "request_buffering": request_buffering,
                    "host_header": host_header,
                    "force_https": force_https,
                }
            ).items()
        }
        if redirect_to:
            redirect = rules.redirect_annotations(
                redirect_to, redirect_permanent, redirect_keep_path
            )
            annotations.update(_given(redirect))
        if service is None and not redirect_to:
            raise rules.Refused(
                "TARGET_MISSING", "give service and port, or redirect_to"
            )
        if service is None:
            # The controller answers the redirect before it looks for a backend.
            service, port = _REDIRECT_ONLY, 80
        else:
            if port is None:
                raise rules.Refused("TARGET_MISSING", "give the port of the Service")
            service, port = rules.checked("service", service), _port(port)
            self._service_has_port(service, namespace, port)
        self._claimed(names, f"{namespace}/{name}")
        warnings = []
        if not plain_http:
            warnings = self._tls_source(
                tls_issuer, tls_issuer_kind, tls_secret, namespace
            )
        if tls_issuer:
            key = rules.CLUSTER_ISSUER
            if tls_issuer_kind == "Issuer":
                key = rules.ISSUER
            annotations[key] = tls_issuer
        secret = None if plain_http else tls_secret or f"{name}-tls"[:253]
        body = {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "Ingress",
            "metadata": {"name": name, "annotations": annotations},
            "spec": {
                "ingressClassName": os.environ.get(
                    "CONTAINER_MANAGER_INGRESS_CLASS", "nginx"
                ),
                **({"tls": [{"hosts": names, "secretName": secret}]} if secret else {}),
                "rules": [_rule(host, path, service, port) for host in names],
            },
        }
        try:
            self.networking.create_namespaced_ingress(namespace, body)
        except _km.ApiException as error:
            if getattr(error, "status", None) != 409:
                raise
            raise rules.Refused(
                "ROUTE_EXISTS", f"route {namespace}/{name} exists; change it instead"
            ) from error
        self.log_action("publish_web_route", {"route": f"{namespace}/{name}"}, {})
        return {
            "status": "published",
            "route": f"{namespace}/{name}",
            "names": names,
            "tls_secret": secret,
            "warnings": warnings,
        }

    @_answers_refusals
    def update_web_route(
        self,
        name: str,
        namespace: str | None = None,
        service: str | None = None,
        port: int | str | None = None,
        path: str | None = None,
        add_hostnames: list[str] | None = None,
        remove_hostnames: list[str] | None = None,
        tls_issuer: str | None = None,
        tls_issuer_kind: Literal["ClusterIssuer", "Issuer"] = "ClusterIssuer",
        tls_secret: str | None = None,
        backend_protocol: Literal["HTTP", "HTTPS"] | None = None,
        body_size: str | None = None,
        connect_timeout: int | None = None,
        read_timeout: int | None = None,
        send_timeout: int | None = None,
        buffering: bool | None = None,
        request_buffering: bool | None = None,
        host_header: str | None = None,
        force_https: bool | None = None,
        redirect_to: str | None = None,
        redirect_permanent: bool = False,
        redirect_keep_path: bool = False,
        unset: list[str] | None = None,
        allow_external: bool = False,
    ) -> dict:
        """Change single settings of a route; all other annotations stay.

        add_hostnames gives the route a further name (alias). redirect_to makes
        it redirect, permanent (301) or temporary (302). unset removes settings
        by name, for example ["body_size", "redirect"].
        """
        namespace = rules.checked("namespace", namespace or self.namespace)
        ingress = self._read_route(rules.checked("name", name), namespace)
        annotations: dict[str, str | None] = {
            rules.PREFIX + rules.ANNOTATED[key]: rules.annotation_value(key, value)
            for key, value in _given(
                {
                    "backend_protocol": backend_protocol,
                    "body_size": body_size,
                    "connect_timeout": connect_timeout,
                    "read_timeout": read_timeout,
                    "send_timeout": send_timeout,
                    "buffering": buffering,
                    "request_buffering": request_buffering,
                    "host_header": host_header,
                    "force_https": force_https,
                }
            ).items()
        }
        for setting in unset or []:
            if setting == "redirect":
                annotations |= {rules.PERMANENT: None, rules.TEMPORARY: None}
            elif setting in rules.ANNOTATED:
                annotations[rules.PREFIX + rules.ANNOTATED[setting]] = None
            else:
                raise rules.Refused(
                    "INVALID_VALUE",
                    "not a setting that can be removed",
                    field="unset",
                    settings=[*rules.ANNOTATED, "redirect"],
                )
        if redirect_to:
            annotations |= rules.redirect_annotations(
                redirect_to, redirect_permanent, redirect_keep_path
            )
        warnings: list[str] = []
        if tls_issuer and tls_secret:
            raise rules.Refused("TLS_SOURCE", "give tls_issuer or tls_secret, one")
        if tls_issuer or tls_secret:
            if tls_secret:
                rules.checked("tls_secret", tls_secret)
            warnings = self._tls_source(
                tls_issuer, tls_issuer_kind, tls_secret, namespace
            )
            issuer_key = (
                rules.ISSUER if tls_issuer_kind == "Issuer" else rules.CLUSTER_ISSUER
            )
            annotations |= {rules.CLUSTER_ISSUER: None, rules.ISSUER: None}
            if tls_issuer:
                annotations[issuer_key] = tls_issuer
        spec = self._changed_spec(
            ingress,
            service=service,
            port=port,
            path=path,
            add=add_hostnames or [],
            remove=remove_hostnames or [],
            tls_secret=tls_secret,
            tls_issuer=tls_issuer,
            allow_external=allow_external,
        )
        if not annotations and not spec:
            raise rules.Refused("NOTHING_TO_CHANGE", "no setting was given")
        metadata: dict[str, Any] = {
            "resourceVersion": ingress.metadata.resource_version
        }
        if annotations:
            metadata["annotations"] = annotations
        body: dict[str, Any] = {"metadata": metadata}
        if spec:
            body["spec"] = spec
        before = rules.plain_view(ingress)
        try:
            after = self.networking.patch_namespaced_ingress(name, namespace, body)
        except _km.ApiException as error:
            if getattr(error, "status", None) != 409:
                raise
            raise rules.Refused(
                "ROUTE_CHANGED", "the route changed meanwhile; read it and try again"
            ) from error
        self.log_action("update_web_route", {"route": f"{namespace}/{name}"}, {})
        renewed = tls_issuer or any(entry["issuer"] for entry in before["tls"])
        if add_hostnames and before["tls"] and not renewed:
            warnings.append(
                "no issuer renews this certificate; check that it covers the new name"
            )
        return {
            "status": "updated",
            "route": f"{namespace}/{name}",
            "before": before,
            "after": rules.plain_view(after),
            "warnings": warnings,
        }

    def _changed_spec(
        self,
        ingress: Any,
        *,
        service: str | None,
        port: int | str | None,
        path: str | None,
        add: list[str],
        remove: list[str],
        tls_secret: str | None,
        tls_issuer: str | None,
        allow_external: bool,
    ) -> dict[str, Any]:
        """The new rules and TLS list, or nothing when neither changes."""
        retarget = service is not None or port is not None or path is not None
        if not (retarget or add or remove or tls_secret or tls_issuer):
            return {}
        added = [rules.hostname(h) for h in add]
        removed = [rules.hostname(h) for h in remove]
        rules.require_internal(added, allow_external)
        if added:
            self._claimed(added, rules.route_id(ingress))
        current = [r.host for r in ingress.spec.rules or [] if r.host]
        kept = [n for n in current if n not in removed]
        names = list(dict.fromkeys([*kept, *added]))
        spec: dict[str, Any] = {}
        if retarget or added or removed:
            spec["rules"] = self._changed_rules(ingress, names, service, port, path)
        entries = [
            {"hosts": list(entry.hosts or []), "secretName": entry.secret_name}
            for entry in ingress.spec.tls or []
        ]
        if (tls_secret or tls_issuer) and not entries:
            entries = [{"hosts": [], "secretName": f"{ingress.metadata.name}-tls"}]
        for index, entry in enumerate(entries):
            hosts = [h for h in entry["hosts"] if h not in removed]
            if index == 0:
                hosts = list(dict.fromkeys([*hosts, *added]))
                if tls_secret or tls_issuer:
                    hosts = names
                    entry["secretName"] = tls_secret or entry["secretName"]
            entry["hosts"] = hosts
        if entries:
            spec["tls"] = [entry for entry in entries if entry["hosts"]]
        return spec

    def _changed_rules(
        self,
        ingress: Any,
        names: list[str],
        service: str | None,
        port: int | str | None,
        path: str | None,
    ) -> list[dict[str, Any]]:
        """One rule per name, each with the route's own paths and path type."""
        found = ingress.spec.rules or []
        targets = rules.backends(ingress)
        shapes = {str(r.http) for r in found}
        if len(targets) != 1 or len(shapes) != 1 or not all(r.host for r in found):
            raise rules.Refused(
                "ROUTE_NOT_SIMPLE",
                "The route has several paths or targets. Change it with a manifest.",
                targets=targets,
            )
        if not names:
            raise rules.Refused("LAST_NAME", "a route keeps a name; remove the route")
        http = _km.k8s_client.ApiClient().sanitize_for_serialization(found[0].http)
        if service is not None or port is not None or path is not None:
            target = targets[0]
            service = rules.checked("service", service or target["service"])
            port = _port(port if port is not None else target["port"])
            self._service_has_port(service, ingress.metadata.namespace, port)
            changed = _rule("", path or target["path"], service, port)["http"]["paths"]
            changed[0]["path"] = rules.checked("path", changed[0]["path"])
            changed[0]["pathType"] = http["paths"][0]["pathType"]
            http = {"paths": changed}
        return [{"host": name, "http": http} for name in names]

    @_answers_refusals
    def remove_web_route(self, name: str, namespace: str | None = None) -> dict:
        """Remove one route; the reply holds the manifest that restores it."""
        namespace = rules.checked("namespace", namespace or self.namespace)
        ingress = self._read_route(rules.checked("name", name), namespace)
        restore = _km.k8s_client.ApiClient().sanitize_for_serialization(ingress)
        restore.pop("status", None)
        metadata = restore["metadata"]
        restore["metadata"] = {
            key: metadata[key]
            for key in ("name", "namespace", "labels", "annotations")
            if key in metadata
        }
        restore["metadata"].get("annotations", {}).pop(rules.LAST_APPLIED, None)
        restore |= {"apiVersion": "networking.k8s.io/v1", "kind": "Ingress"}
        self.networking.delete_namespaced_ingress(name, namespace)
        self.log_action("remove_web_route", {"route": f"{namespace}/{name}"}, {})
        return {
            "status": "removed",
            "route": f"{namespace}/{name}",
            "names": rules.names_of(ingress),
            "restore": restore,
            "restore_with": "k8s_apply_manifest; the TLS secret is not removed",
        }

    # ---------------------------------------------------------------- read
    @_answers_refusals
    def list_web_routes(
        self,
        namespace: str | None = None,
        hostname: str | None = None,
        limit: int = 100,
    ) -> dict:
        """List routes in plain words: names, targets, ready endpoints, TLS expiry.

        Also reports names that several routes claim. All namespaces by default.
        """
        every = self._all_routes()
        claims: dict[str, list[str]] = {}
        for ingress in every:
            if not rules.is_canary(ingress):
                for served in rules.names_of(ingress):
                    claims.setdefault(served, []).append(rules.route_id(ingress))
        wanted = rules.hostname(hostname) if hostname else None
        chosen = [
            ingress
            for ingress in every
            if (not namespace or ingress.metadata.namespace == namespace)
            and (not wanted or rules.serves(ingress, wanted))
        ]
        limit = max(1, min(limit, _MAX_ROUTES))
        ready = self._ready_endpoints(namespace)
        expiry = self._certificate_expiry()
        return {
            "routes": [self._described(i, ready, expiry) for i in chosen[:limit]],
            "count": len(chosen),
            "truncated": len(chosen) > limit,
            "names_claimed_twice": {
                served: owners
                for served, owners in sorted(claims.items())
                if len(owners) > 1 and (not wanted or served == wanted)
            },
        }

    @_answers_refusals
    def get_web_route(
        self,
        hostname: str | None = None,
        name: str | None = None,
        namespace: str | None = None,
    ) -> dict:
        """Read one route by a served name, or by route name and namespace."""
        if hostname:
            found = self._routes_serving(rules.hostname(hostname))
        elif name:
            namespace = rules.checked("namespace", namespace or self.namespace)
            found = [self._read_route(rules.checked("name", name), namespace)]
        else:
            raise rules.Refused("INVALID_VALUE", "give hostname or name")
        expiry = self._certificate_expiry()
        views = []
        for ingress in found:
            own = ingress.metadata.namespace
            for entry in ingress.spec.tls or []:
                key = (own, entry.secret_name)
                if entry.secret_name and key not in expiry:
                    expiry[key] = self._secret_expiry(*key)
            view = self._described(ingress, self._ready_endpoints(own), expiry)
            view["other_annotations"] = rules.other_annotation_keys(ingress)
            views.append(view)
        return {"routes": views, "claimed_twice": bool(hostname) and len(views) > 1}

    @_answers_refusals
    def check_web_route(self, hostname: str, path: str | None = None) -> dict:
        """Check a served name: DNS, HTTP status, certificate, ready endpoints.

        Looks from the connector host. No redirect is followed.
        """
        wanted = rules.hostname(hostname)
        ingress = self._routes_serving(wanted)[0]
        targets = self._described(
            ingress, self._ready_endpoints(ingress.metadata.namespace), {}
        )["targets"]
        path = rules.checked("path", path or (targets[0]["path"] if targets else "/"))
        dns = web_probe.resolve(wanted)
        balancer = ingress.status and ingress.status.load_balancer
        entries = (balancer and balancer.ingress) or []
        addresses = [e.ip or e.hostname for e in entries]
        result: dict[str, Any] = {
            "name": wanted,
            "route": rules.route_id(ingress),
            "dns": {
                "addresses": dns,
                "points_at_ingress": bool(set(dns) & set(addresses))
                if addresses
                else None,
            },
            "targets": targets,
        }
        address = next(iter(addresses or dns), None)
        if address is None:
            result["http"] = {"error": "no ingress address and no DNS answer"}
            return result
        tls = bool(ingress.spec.tls)
        result["http"] = web_probe.fetch(address, wanted, path, tls, 443 if tls else 80)
        return result

    @_answers_refusals
    def web_route_requests(
        self,
        hostname: str,
        since_seconds: int = 3600,
        limit: int = 50,
        errors_only: bool = False,
    ) -> dict:
        """Recent requests and errors of one served name from the ingress log.

        No query strings, cookies, tokens or client addresses are returned.
        errors_only keeps requests with status 400 and above.
        """
        wanted = rules.hostname(hostname)
        routes = self._routes_serving(wanted)
        upstreams = {
            f"{i.metadata.namespace}-{t['service']}-{t['port']}"
            for i in routes
            for t in rules.backends(i)
        }
        shared = sorted(
            {
                other
                for i in self._all_routes()
                for t in rules.backends(i)
                if f"{i.metadata.namespace}-{t['service']}-{t['port']}" in upstreams
                for other in rules.names_of(i)
                if other != wanted
            }
        )
        since = max(60, min(since_seconds, 86400))
        limit = max(1, min(limit, 200))
        pods = self.core.list_pod_for_all_namespaces(
            label_selector=os.environ.get("CONTAINER_MANAGER_INGRESS_SELECTOR")
            or _CONTROLLER_SELECTOR
        ).items
        if not pods:
            raise rules.Refused("INGRESS_LOG_NOT_FOUND", "no ingress controller pod")
        requests: list[dict] = []
        errors: list[dict] = []
        for pod in pods[:_MAX_CONTROLLERS]:
            logs = self.read_pod_logs(
                pod.metadata.name,
                pod.metadata.namespace,
                tail_lines=_LOG_LINES,
                since_seconds=since,
            )["logs"]
            for line in (logs or "").splitlines():
                request = ingress_log.access_entry(line, upstreams)
                if request and (not errors_only or request["status"] >= 400):
                    requests.append(request)
                error = ingress_log.error_entry(line, wanted)
                if error:
                    errors.append(error)
        requests.sort(key=lambda r: r["time"])
        errors.sort(key=lambda r: r["time"])
        return {
            "name": wanted,
            "since_seconds": since,
            "requests": requests[-limit:],
            "errors": errors[-limit:],
            "requests_are_by_backend": True,
            "names_sharing_the_backend": shared[:20],
            "log_lines_read_per_controller": _LOG_LINES,
        }

    @_answers_refusals
    def propose_caddyfile_routes(self, caddyfile: str) -> dict:
        """Read Caddyfile text and propose the routes it needs; writes nothing.

        Everything that cannot be carried over is named with its line.
        """
        return _caddyfile.propose(caddyfile)
