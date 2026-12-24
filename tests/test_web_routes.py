"""Web routes on the Ingress, against a faked cluster client."""

import asyncio
import base64
import datetime
import json
import ssl
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from fastmcp import Client
from kubernetes import client as k8s
from kubernetes.client.rest import ApiException
from test_k8s_ops import _make_manager

import container_manager_mcp.k8s_manager as k8s_mod
from container_manager_mcp.k8s import caddyfile, ingress_log, web_probe
from container_manager_mcp.k8s import web_route_rules as rules
from container_manager_mcp.mcp_server import get_mcp_instance

PREFIX = rules.PREFIX
SNIPPET = PREFIX + "configuration-snippet"


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    monkeypatch.setattr(k8s_mod, "k8s_config", MagicMock())
    monkeypatch.setattr(k8s_mod, "k8s_client", k8s)
    monkeypatch.setattr(k8s_mod, "ApiException", ApiException)
    for name in (
        "CONTAINER_MANAGER_INTERNAL_DOMAINS",
        "CONTAINER_MANAGER_INGRESS_CLASS",
        "CONTAINER_MANAGER_INGRESS_SELECTOR",
    ):
        monkeypatch.delenv(name, raising=False)


def _ingress(
    name,
    *hosts,
    namespace="apps",
    service="web",
    port=80,
    annotations=None,
    secret="tls",
    paths=("/",),
):
    backend = k8s.V1IngressBackend(
        service=k8s.V1IngressServiceBackend(
            name=service, port=k8s.V1ServiceBackendPort(number=port)
        )
    )
    http = k8s.V1HTTPIngressRuleValue(
        paths=[
            k8s.V1HTTPIngressPath(path=p, path_type="Prefix", backend=backend)
            for p in paths
        ]
    )
    return k8s.V1Ingress(
        metadata=k8s.V1ObjectMeta(
            name=name,
            namespace=namespace,
            annotations=annotations,
            resource_version="7",
            uid="uid-1",
        ),
        spec=k8s.V1IngressSpec(
            ingress_class_name="nginx",
            rules=[k8s.V1IngressRule(host=h, http=http) for h in hosts],
            tls=[k8s.V1IngressTLS(hosts=list(hosts), secret_name=secret)],
        ),
        status=k8s.V1IngressStatus(
            load_balancer=k8s.V1IngressLoadBalancerStatus(
                ingress=[k8s.V1IngressLoadBalancerIngress(ip="192.0.2.10")]
            )
        ),
    )


def _slice(namespace, service, *ready):
    return types.SimpleNamespace(
        metadata=types.SimpleNamespace(
            namespace=namespace, labels={"kubernetes.io/service-name": service}
        ),
        endpoints=[
            types.SimpleNamespace(conditions=types.SimpleNamespace(ready=r))
            for r in ready
        ],
    )


def _cluster(*routes):
    manager = _make_manager()
    manager.namespace = "apps"
    manager.custom_objects = MagicMock()
    manager.discovery = MagicMock()
    manager.networking = MagicMock()
    manager.core = MagicMock()
    listed = types.SimpleNamespace(items=list(routes))
    manager.networking.list_ingress_for_all_namespaces.return_value = listed
    manager.networking.list_namespaced_ingress.return_value = listed
    by_name = {(r.metadata.name, r.metadata.namespace): r for r in routes}

    def read(name, namespace):
        if (name, namespace) not in by_name:
            raise ApiException(status=404)
        return by_name[(name, namespace)]

    manager.networking.read_namespaced_ingress.side_effect = read
    manager.core.read_namespaced_service.return_value = types.SimpleNamespace(
        spec=types.SimpleNamespace(ports=[types.SimpleNamespace(port=80, name="http")])
    )
    slices = types.SimpleNamespace(items=[_slice("apps", "web", True, False, None)])
    manager.discovery.list_endpoint_slice_for_all_namespaces.return_value = slices
    manager.discovery.list_namespaced_endpoint_slice.return_value = slices
    manager.custom_objects.list_cluster_custom_object.return_value = {
        "items": [
            {
                "metadata": {"namespace": "apps"},
                "spec": {"secretName": "tls"},
                "status": {"notAfter": "2027-01-01T00:00:00Z"},
            }
        ]
    }
    return manager


def _publish(manager, **arguments):
    given = {
        "hostnames": ["app.corp.test"],
        "service": "web",
        "port": 80,
        "tls_issuer": "internal-ca",
    }
    return manager.publish_web_route(**{**given, **arguments})


def _created(manager):
    namespace, body = manager.networking.create_namespaced_ingress.call_args.args
    return namespace, body


def _patched(manager):
    return manager.networking.patch_namespaced_ingress.call_args.args[2]


# ------------------------------------------------------------------ publish


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R040")
def test_publish_writes_one_ingress_with_the_typed_settings():
    manager = _cluster()
    reply = _publish(
        manager,
        path="/api",
        backend_protocol="HTTPS",
        body_size="50m",
        read_timeout=600,
        buffering=False,
        host_header="web.corp.test",
        force_https=True,
    )
    assert reply["status"] == "published"
    assert reply["route"] == "apps/app-corp-test"
    namespace, body = _created(manager)
    assert namespace == "apps"
    assert body["metadata"]["annotations"] == {
        PREFIX + "backend-protocol": "HTTPS",
        PREFIX + "proxy-body-size": "50m",
        PREFIX + "proxy-read-timeout": "600",
        PREFIX + "proxy-buffering": "off",
        PREFIX + "upstream-vhost": "web.corp.test",
        PREFIX + "ssl-redirect": "true",
        rules.CLUSTER_ISSUER: "internal-ca",
    }
    spec = body["spec"]
    assert spec["ingressClassName"] == "nginx"
    assert spec["tls"] == [
        {"hosts": ["app.corp.test"], "secretName": "app-corp-test-tls"}
    ]
    path = spec["rules"][0]["http"]["paths"][0]
    assert path["path"] == "/api"
    assert path["backend"]["service"] == {"name": "web", "port": {"number": 80}}


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R040")
@pytest.mark.parametrize(
    "other",
    [
        _ingress("old", "app.corp.test", namespace="legacy"),
        _ingress("wild", "*.corp.test", namespace="legacy"),
        _ingress(
            "alias",
            "other.corp.test",
            namespace="legacy",
            annotations={PREFIX + "server-alias": "a.corp.test, app.corp.test"},
        ),
    ],
)
def test_publish_refuses_a_served_name_and_names_the_route(other):
    manager = _cluster(other)
    reply = _publish(manager)
    assert reply["error"] == "NAME_ALREADY_SERVED"
    assert reply["served_by"] == {"app.corp.test": [f"legacy/{other.metadata.name}"]}
    manager.networking.create_namespaced_ingress.assert_not_called()


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R040")
@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"tls_issuer": None}, "TLS_SOURCE"),
        ({"tls_secret": "s"}, "TLS_SOURCE"),
        ({"plain_http": True}, "TLS_SOURCE"),
        ({"service": None}, "TARGET_MISSING"),
        ({"port": None}, "TARGET_MISSING"),
        ({"port": 81}, "PORT_NOT_FOUND"),
        ({"hostnames": []}, "INVALID_VALUE"),
        ({"hostnames": ["192.0.2.1"]}, "INVALID_VALUE"),
    ],
)
def test_publish_refuses_an_incomplete_or_wrong_request(arguments, error):
    manager = _cluster()
    assert _publish(manager, **arguments)["error"] == error
    manager.networking.create_namespaced_ingress.assert_not_called()


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R040")
def test_a_plain_http_route_is_an_explicit_choice():
    manager = _cluster()
    reply = _publish(manager, tls_issuer=None, plain_http=True)
    assert reply["status"] == "published" and reply["tls_secret"] is None
    _, body = _created(manager)
    assert "tls" not in body["spec"]
    assert rules.CLUSTER_ISSUER not in body["metadata"]["annotations"]


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R040")
def test_publish_checks_the_service_the_issuer_and_the_secret():
    manager = _cluster()
    manager.custom_objects.get_cluster_custom_object.side_effect = ApiException(
        status=404
    )
    assert _publish(manager)["error"] == "TLS_ISSUER_NOT_FOUND"

    manager.core.read_namespaced_secret.return_value = types.SimpleNamespace(
        type="Opaque"
    )
    reply = _publish(manager, tls_issuer=None, tls_secret="s")
    assert reply["error"] == "TLS_SECRET_WRONG_TYPE"

    manager.core.read_namespaced_secret.side_effect = ApiException(status=403)
    reply = _publish(manager, tls_issuer=None, tls_secret="s")
    assert reply["status"] == "published"
    assert "not checked" in reply["warnings"][0]

    manager.core.read_namespaced_service.side_effect = ApiException(status=404)
    assert _publish(manager)["error"] == "SERVICE_NOT_FOUND"


# ------------------------------------------------------- guard: names, raw


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R048")
def test_a_name_outside_the_internal_domains_needs_the_parameter(monkeypatch):
    manager = _cluster()
    reply = _publish(manager, hostnames=["app.example.com"])
    assert reply["error"] == "EXTERNAL_NAME"
    assert reply["names"] == ["app.example.com"]
    manager.networking.create_namespaced_ingress.assert_not_called()
    reply = _publish(manager, hostnames=["app.example.com"], allow_external=True)
    assert reply["status"] == "published"

    monkeypatch.setenv("CONTAINER_MANAGER_INTERNAL_DOMAINS", "example.com")
    assert _publish(manager, hostnames=["b.example.com"])["status"] == "published"
    assert _publish(manager)["error"] == "EXTERNAL_NAME"

    routed = _cluster(_ingress("app", "app.corp.test"))
    reply = routed.update_web_route("app", add_hostnames=["app.example.org"])
    assert reply["error"] == "EXTERNAL_NAME"
    routed.networking.patch_namespaced_ingress.assert_not_called()


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R048")
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("host_header", "a;\nreturn 200"),
        ("body_size", "1m; deny all"),
        ("path", "/a{ }"),
        ("redirect_to", "https://a.corp.test/;return"),
        ("redirect_to", "https://a.corp.test/$http_cookie"),
        ("tls_issuer", "x y"),
    ],
)
def test_no_value_carries_proxy_configuration(field, value):
    manager = _cluster()
    assert _publish(manager, **{field: value})["error"] == "INVALID_VALUE"
    manager.networking.create_namespaced_ingress.assert_not_called()


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R048")
def test_no_route_tool_takes_an_annotation_and_snippets_are_reported():
    import inspect

    for method in ("publish_web_route", "update_web_route"):
        parameters = inspect.signature(
            getattr(k8s_mod.KubernetesManager, method)
        ).parameters
        assert not any("annotation" in p or "snippet" in p for p in parameters)
    manager = _cluster(
        _ingress("app", "app.corp.test", annotations={SNIPPET: "secret text"})
    )
    listed = manager.list_web_routes()
    assert listed["routes"][0]["raw_configuration_annotations"] == [SNIPPET]
    assert "secret text" not in json.dumps(listed)


# ------------------------------------------------------------ list and read


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R041")
def test_list_gives_plain_routes_readiness_expiry_and_double_claims():
    canary = _ingress(
        "canary", "app.corp.test", annotations={PREFIX + "canary": "true"}
    )
    manager = _cluster(
        _ingress("a", "app.corp.test"),
        _ingress("b", "app.corp.test", "b.corp.test", service="none"),
        canary,
    )
    reply = manager.list_web_routes()
    assert reply["count"] == 3 and not reply["truncated"]
    first, second, third = reply["routes"]
    assert first["targets"] == [
        {"path": "/", "service": "web", "port": 80, "ready_endpoints": 2}
    ]
    assert first["tls"][0]["expires"] == "2027-01-01T00:00:00Z"
    assert second["targets"][0]["ready_endpoints"] == 0
    assert third["canary"] is True
    assert reply["names_claimed_twice"] == {"app.corp.test": ["apps/a", "apps/b"]}
    one = manager.list_web_routes(hostname="b.corp.test", limit=1)
    assert [r["route"] for r in one["routes"]] == ["apps/b"]


def _certificate(name="app.corp.test"):
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), False)
        .sign(key, hashes.SHA256())
    )
    return cert, key


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R041")
def test_read_by_name_takes_the_expiry_from_the_secret_and_shows_no_values():
    manager = _cluster(
        _ingress("a", "app.corp.test", secret="own", annotations={"x/y": "private"})
    )
    cert, _ = _certificate()
    pem = cert.public_bytes(serialization.Encoding.PEM)
    manager.core.read_namespaced_secret.return_value = types.SimpleNamespace(
        data={"tls.crt": base64.b64encode(pem).decode(), "tls.key": "a2V5"}
    )
    reply = manager.get_web_route(hostname="app.corp.test")
    route = reply["routes"][0]
    assert route["tls"][0]["expires"] == cert.not_valid_after_utc.isoformat()
    assert route["other_annotations"] == ["x/y"]
    assert "private" not in json.dumps(reply) and "a2V5" not in json.dumps(reply)
    assert manager.get_web_route(name="a")["routes"][0]["route"] == "apps/a"
    assert manager.get_web_route(name="no")["error"] == "ROUTE_NOT_FOUND"
    assert manager.get_web_route(hostname="no.corp.test")["error"] == "ROUTE_NOT_FOUND"
    manager.core.read_namespaced_secret.side_effect = ApiException(status=403)
    reply = manager.get_web_route(name="a")
    assert reply["routes"][0]["tls"][0]["expires"] == "unknown"


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R041")
def test_a_failed_cluster_call_is_an_error_without_the_body():
    manager = _cluster()
    manager.networking.list_ingress_for_all_namespaces.side_effect = ApiException(
        status=500, reason="private"
    )
    with pytest.raises(RuntimeError, match="500") as raised:
        manager.list_web_routes()
    assert "private" not in str(raised.value)


# ------------------------------------------------------------------ update


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R042")
def test_update_patches_only_the_named_settings():
    route = _ingress("a", "app.corp.test", annotations={"x/y": "keep"})
    manager = _cluster(route)
    manager.networking.patch_namespaced_ingress.return_value = route
    reply = manager.update_web_route("a", body_size="1g", unset=["read_timeout"])
    assert reply["status"] == "updated"
    assert _patched(manager) == {
        "metadata": {
            "resourceVersion": "7",
            "annotations": {
                PREFIX + "proxy-body-size": "1g",
                PREFIX + "proxy-read-timeout": None,
            },
        }
    }


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R042")
def test_update_retargets_and_refuses_what_it_cannot_keep():
    route = _ingress("a", "app.corp.test")
    manager = _cluster(route)
    manager.networking.patch_namespaced_ingress.return_value = route
    manager.update_web_route("a", path="/v")
    spec = _patched(manager)["spec"]
    assert spec["rules"][0]["http"]["paths"][0]["path"] == "/v"

    assert manager.update_web_route("a")["error"] == "NOTHING_TO_CHANGE"
    assert manager.update_web_route("a", unset=["x"])["error"] == "INVALID_VALUE"
    manager.networking.patch_namespaced_ingress.side_effect = ApiException(status=409)
    assert manager.update_web_route("a", body_size="1m")["error"] == "ROUTE_CHANGED"

    many = _cluster(_ingress("a", "app.corp.test", paths=("/", "/b")))
    assert many.update_web_route("a", port=80)["error"] == "ROUTE_NOT_SIMPLE"
    many.networking.patch_namespaced_ingress.assert_not_called()


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R042")
def test_a_new_name_keeps_the_path_type():
    route = _ingress("a", "app.corp.test")
    route.spec.rules[0].http.paths[0].path_type = "Exact"
    manager = _cluster(route)
    manager.networking.patch_namespaced_ingress.return_value = route
    manager.update_web_route("a", add_hostnames=["www.corp.test"])
    rows = _patched(manager)["spec"]["rules"]
    assert [r["http"]["paths"][0]["pathType"] for r in rows] == ["Exact", "Exact"]


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R042")
def test_update_changes_the_certificate_source():
    route = _ingress("a", "app.corp.test", annotations={rules.CLUSTER_ISSUER: "old"})
    manager = _cluster(route)
    manager.networking.patch_namespaced_ingress.return_value = route
    manager.core.read_namespaced_secret.return_value = types.SimpleNamespace(
        type="kubernetes.io/tls"
    )
    manager.update_web_route("a", tls_secret="given")
    body = _patched(manager)
    assert body["metadata"]["annotations"] == {
        rules.CLUSTER_ISSUER: None,
        rules.ISSUER: None,
    }
    assert body["spec"]["tls"] == [{"hosts": ["app.corp.test"], "secretName": "given"}]


# ------------------------------------------------------------------- remove


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R043")
def test_remove_answers_with_the_manifest_that_restores_the_route():
    route = _ingress(
        "a",
        "app.corp.test",
        annotations={"x/y": "keep", rules.LAST_APPLIED: "whole manifest"},
    )
    manager = _cluster(route)
    reply = manager.remove_web_route("a")
    manager.networking.delete_namespaced_ingress.assert_called_once_with("a", "apps")
    restore = reply["restore"]
    assert restore["apiVersion"] == "networking.k8s.io/v1"
    assert restore["metadata"] == {
        "name": "a",
        "namespace": "apps",
        "annotations": {"x/y": "keep"},
    }
    assert restore["spec"]["ingressClassName"] == "nginx"
    assert restore["spec"]["tls"][0]["secretName"] == "tls"
    assert "status" not in restore
    assert manager.remove_web_route("no")["error"] == "ROUTE_NOT_FOUND"


# -------------------------------------------------------- alias and redirect


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R044")
def test_alias_adds_a_name_to_rules_and_certificate():
    route = _ingress("a", "app.corp.test", annotations={rules.CLUSTER_ISSUER: "ca"})
    manager = _cluster(route)
    manager.networking.patch_namespaced_ingress.return_value = route
    reply = manager.update_web_route("a", add_hostnames=["www.corp.test"])
    assert reply["warnings"] == []
    spec = _patched(manager)["spec"]
    assert [r["host"] for r in spec["rules"]] == ["app.corp.test", "www.corp.test"]
    assert spec["tls"][0]["hosts"] == ["app.corp.test", "www.corp.test"]
    reply = manager.update_web_route("a", remove_hostnames=["app.corp.test"])
    assert reply["error"] == "LAST_NAME"

    taken = _cluster(route, _ingress("b", "www.corp.test"))
    reply = taken.update_web_route("a", add_hostnames=["www.corp.test"])
    assert reply["served_by"] == {"www.corp.test": ["apps/b"]}


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R044")
@pytest.mark.parametrize(
    ("permanent", "kept", "dropped"),
    [
        (True, rules.PERMANENT, rules.TEMPORARY),
        (False, rules.TEMPORARY, rules.PERMANENT),
    ],
)
def test_redirect_is_permanent_or_temporary(permanent, kept, dropped):
    route = _ingress("a", "app.corp.test")
    manager = _cluster(route)
    manager.networking.patch_namespaced_ingress.return_value = route
    manager.update_web_route(
        "a",
        redirect_to="https://new.corp.test/",
        redirect_permanent=permanent,
        redirect_keep_path=True,
    )
    annotations = _patched(manager)["metadata"]["annotations"]
    assert annotations == {
        kept: "https://new.corp.test$request_uri",
        dropped: None,
    }


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R044")
def test_a_name_can_be_published_only_to_redirect():
    manager = _cluster()
    reply = _publish(
        manager, service=None, port=None, redirect_to="https://new.corp.test"
    )
    assert reply["status"] == "published"
    _, body = _created(manager)
    assert body["metadata"]["annotations"][rules.TEMPORARY] == "https://new.corp.test"
    manager.core.read_namespaced_service.assert_not_called()


# ------------------------------------------------------------------- check


class _Handler(BaseHTTPRequestHandler):
    seen: list = []

    def do_GET(self):
        self.seen.append((self.headers["Host"], self.path))
        self.send_response(302)
        self.send_header("Location", "https://elsewhere.example.com/in?token=abc")
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def tls_server(tmp_path):
    cert, key = _certificate()
    pem = tmp_path / "server.pem"
    pem.write_bytes(
        cert.public_bytes(serialization.Encoding.PEM)
        + key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(pem)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address[1]
    server.shutdown()


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R045")
def test_the_probe_reads_status_and_certificate_and_follows_nothing(tls_server):
    _Handler.seen.clear()
    reply = web_probe.fetch("127.0.0.1", "app.corp.test", "/x", True, tls_server)
    assert reply["status"] == 302
    assert reply["redirects_to"] == "https://elsewhere.example.com/in"
    assert reply["redirect_followed"] is False
    assert _Handler.seen == [("app.corp.test", "/x")]
    certificate = reply["certificate"]
    assert certificate["matches_name"] is True
    assert certificate["names"] == ["app.corp.test"]
    assert 28 <= certificate["days_left"] <= 30
    assert certificate["trusted_by_connector_host"] is False


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R045")
def test_the_probe_reports_a_dead_address_and_an_unknown_name():
    reply = web_probe.fetch("127.0.0.1", "app.corp.test", "/", False, 1)
    assert reply["error"] == "ConnectionRefusedError"
    assert web_probe.resolve("name.invalid") == []


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R045")
def test_check_asks_the_ingress_address_for_a_served_name_only(monkeypatch):
    asked = []
    monkeypatch.setattr(web_probe, "resolve", lambda name: ["192.0.2.10"])
    monkeypatch.setattr(
        web_probe, "fetch", lambda *a: asked.append(a) or {"status": 200}
    )
    manager = _cluster(_ingress("a", "app.corp.test"))
    reply = manager.check_web_route("app.corp.test")
    assert asked == [("192.0.2.10", "app.corp.test", "/", True, 443)]
    assert reply["dns"]["points_at_ingress"] is True
    assert reply["targets"][0]["ready_endpoints"] == 2
    reply = manager.check_web_route("metadata.corp.test")
    assert reply["error"] == "ROUTE_NOT_FOUND"
    assert len(asked) == 1


# ---------------------------------------------------------------- requests

_ACCESS = (
    '192.0.2.77 - alice [23/Dec/2026:10:00:0{n} +0000] "GET {path} HTTP/1.1" '
    '{status} 12 "https://ref.example.com/?t=1" "agent/1" 100 0.004 '
    "[{upstream}] [] 192.0.2.20:8080 12 0.004 {status} 0a1b2c"
)
_ERRORS = (
    "2026/12/23 10:00:05 [error] 1#1: *9 connect() failed (111: Connection refused) "
    "while connecting to upstream, client: 192.0.2.77, server: app.corp.test, "
    'request: "GET /a?password=1 HTTP/1.1", upstream: "http://192.0.2.20:8080/", '
    'host: "app.corp.test"\n'
    '2026/12/23 10:00:06 [warn] 1#1: *9 client sent invalid header: "Cookie: s=1", '
    "client: 192.0.2.77, server: app.corp.test\n"
    "2026/12/23 10:00:07 [error] 1#1: *9 other, client: 192.0.2.77, "
    "server: other.corp.test\n"
)


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R046")
def test_requests_of_a_name_carry_no_private_data():
    route = _ingress("a", "app.corp.test")
    twin = _ingress("b", "twin.corp.test")
    manager = _cluster(route, twin)
    pod = types.SimpleNamespace(
        metadata=types.SimpleNamespace(name="ingress-0", namespace="kube-system")
    )
    manager.core.list_pod_for_all_namespaces.return_value = types.SimpleNamespace(
        items=[pod]
    )
    lines = [
        _ACCESS.format(
            n=1,
            path="/reset/a8f3k2m9q1x7z4c6v0b5?token=abc",
            status=200,
            upstream="apps-web-80",
        ),
        _ACCESS.format(n=2, path="/down", status=502, upstream="apps-web-80"),
        _ACCESS.format(n=3, path="/no", status=200, upstream="apps-db-80"),
    ]
    manager.core.read_namespaced_pod_log.return_value = (
        "\n".join(lines) + "\n" + _ERRORS
    )
    reply = manager.web_route_requests("app.corp.test")
    assert [(r["path"], r["status"]) for r in reply["requests"]] == [
        ("/reset/{redacted}", 200),
        ("/down", 502),
    ]
    assert reply["names_sharing_the_backend"] == ["twin.corp.test"]
    assert [e["message"] for e in reply["errors"]] == [
        "connect() failed (111: Connection refused) while connecting to upstream",
        "message withheld: it names a credential",
    ]
    text = json.dumps(reply)
    for private in ("192.0.2", "alice", "token=", "password", "s=1", "ref.example"):
        assert private not in text
    only = manager.web_route_requests("app.corp.test", errors_only=True, limit=1)
    assert [r["status"] for r in only["requests"]] == [502]
    assert len(only["errors"]) == 1
    kwargs = manager.core.read_namespaced_pod_log.call_args.kwargs
    assert kwargs["tail_lines"] == 2000 and kwargs["since_seconds"] == 3600


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R046")
def test_log_reading_is_bounded_and_needs_a_controller():
    manager = _cluster(_ingress("a", "app.corp.test"))
    manager.core.list_pod_for_all_namespaces.return_value = types.SimpleNamespace(
        items=[]
    )
    reply = manager.web_route_requests("app.corp.test")
    assert reply["error"] == "INGRESS_LOG_NOT_FOUND"
    assert ingress_log.access_entry("noise", {"a"}) is None
    assert ingress_log.clean_path("/a;jsessionid=1#f") == "/a"
    assert ingress_log.clean_message("from 2001:db8:0:0::1 ok") == "from {address} ok"


# --------------------------------------------------------------- caddyfile

_CADDYFILE = """
{
    email admin@example.com
}
(common) {
    encode gzip
}
app.corp.test, www.corp.test {
    import common
    tls internal
    request_body {
        max_size 50MB
    }
    reverse_proxy https://web.apps.svc:8443 {
        header_up Host backend.corp.test
        header_up X-Real-IP {remote_host}
        flush_interval -1
        transport http {
            tls_insecure_skip_verify
            read_timeout 10m
        }
    }
    basic_auth {
        bob $2a$14$notarealhash
    }
}
old.corp.test {
    redir https://app.corp.test{uri} permanent
}
files.example.com {
    handle_path /static/* {
        reverse_proxy files:80
    }
    file_server
    reverse_proxy @api other:1
}
"""


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R047")
def test_a_caddyfile_becomes_a_proposal_and_every_loss_is_named():
    manager = _cluster()
    reply = manager.propose_caddyfile_routes(_CADDYFILE)
    assert reply["written"] is False
    app, old, files = reply["proposals"]
    assert app == {
        "hostnames": ["app.corp.test", "www.corp.test"],
        "body_size": "50m",
        "path": "/",
        "service": "web",
        "namespace": "apps",
        "port": 8443,
        "backend_protocol": "HTTPS",
        "host_header": "backend.corp.test",
        "buffering": False,
        "read_timeout": 600,
        "needs": ["tls_issuer or tls_secret"],
        "line": 8,
    }
    assert old["redirect_to"] == "https://app.corp.test"
    assert old["redirect_permanent"] and old["redirect_keep_path"]
    assert files["path"] == "/static"
    assert files["needs"] == [
        "tls_issuer or tls_secret",
        "namespace",
        "allow_external and approval",
    ]
    lost = {row["directive"] for row in reply["not_carried"]}
    assert lost == {
        "email",
        "encode",
        "tls",
        "header_up",
        "basic_auth",
        "handle_path",
        "file_server",
        "reverse_proxy",
    }
    assert "notarealhash" not in json.dumps(reply)
    assert not manager.networking.method_calls


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R047")
def test_a_plain_http_site_is_proposed_as_plain():
    reply = caddyfile.propose("http://app.corp.test {\n  reverse_proxy web:80\n}\n")
    assert reply["proposals"][0]["plain_http"] is True
    assert reply["proposals"][0]["needs"] == ["namespace"]
    assert reply["not_carried"] == []


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R047")
def test_a_bare_site_is_read_and_broken_text_is_refused():
    reply = caddyfile.propose("app.corp.test\nreverse_proxy web:80\n")
    assert reply["proposals"][0]["service"] == "web"
    reply = caddyfile.propose("*.corp.test {\n  respond ok\n}\n")
    assert reply["proposals"] == []
    assert {r["directive"] for r in reply["not_carried"]} == {"site_address", "site"}
    manager = _cluster()
    assert manager.propose_caddyfile_routes("a {")["error"] == "CADDYFILE_INVALID"
    reply = manager.propose_caddyfile_routes("#" * (caddyfile.MAX_BYTES + 1))
    assert reply["error"] == "CADDYFILE_TOO_LARGE"


# ------------------------------------------------------------- served tools


def _call(monkeypatch, manager, tool, arguments):
    monkeypatch.setattr(
        "container_manager_mcp.surface.manager_for", lambda _backend: manager
    )
    server = get_mcp_instance()[0]

    async def call():
        async with Client(server) as client:
            return await client.call_tool(tool, arguments, raise_on_error=False)

    return asyncio.run(call()).content[0].text


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R040")
def test_the_served_publish_tool_acts_only_after_the_approval(monkeypatch):
    monkeypatch.delenv("SCION_ALLOW_DESTRUCTIVE", raising=False)
    manager = _cluster()
    arguments = {
        "hostnames": ["app.corp.test"],
        "service": "web",
        "port": 80,
        "tls_issuer": "ca",
    }
    try:
        refused = _call(monkeypatch, manager, "k8s_publish_web_route", arguments)
    except Exception as error:  # an elicitation the test client cannot answer
        refused = str(error)
    assert "confirm" in refused or "approval" in refused
    manager.networking.create_namespaced_ingress.assert_not_called()
    reply = _call(
        monkeypatch,
        manager,
        "k8s_publish_web_route",
        {**arguments, "confirm": True},
    )
    assert json.loads(reply)["status"] == "published"


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R041")
def test_the_served_list_tool_is_a_read(monkeypatch):
    manager = _cluster(_ingress("a", "app.corp.test"))
    reply = _call(monkeypatch, manager, "k8s_list_web_routes", {})
    assert json.loads(reply)["routes"][0]["route"] == "apps/a"
