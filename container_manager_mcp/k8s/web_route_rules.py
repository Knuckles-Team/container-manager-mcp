"""Rules of web routes: accepted values, names, and the plain view of an Ingress.

Rows: CONN-CONTAINER-MANAGER-MCP-R040, CONN-CONTAINER-MANAGER-MCP-R041,
CONN-CONTAINER-MANAGER-MCP-R048.

A route is an Ingress of the ingress-nginx controller. Every value that reaches
an annotation or a rule is checked here, so no value can carry proxy
configuration of its own.
"""

import os
import re
from typing import Any

PREFIX = "nginx.ingress.kubernetes.io/"
CLUSTER_ISSUER = "cert-manager.io/cluster-issuer"
ISSUER = "cert-manager.io/issuer"
LAST_APPLIED = "kubectl.kubernetes.io/last-applied-configuration"
DEFAULT_INTERNAL_DOMAINS = "internal,local,localhost,test"

#: setting name -> annotation suffix.
ANNOTATED = {
    "backend_protocol": "backend-protocol",
    "body_size": "proxy-body-size",
    "connect_timeout": "proxy-connect-timeout",
    "read_timeout": "proxy-read-timeout",
    "send_timeout": "proxy-send-timeout",
    "buffering": "proxy-buffering",
    "request_buffering": "proxy-request-buffering",
    "host_header": "upstream-vhost",
    "force_https": "ssl-redirect",
}
PERMANENT = PREFIX + "permanent-redirect"
TEMPORARY = PREFIX + "temporal-redirect"

_LABEL = r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?"
_HOST = re.compile(rf"(?=.{{1,253}}$){_LABEL}(\.{_LABEL})*")
_PATTERNS = {
    "name": re.compile(rf"(?=.{{1,253}}$){_LABEL}(\.{_LABEL})*"),
    "namespace": re.compile(_LABEL),
    "service": re.compile(_LABEL),
    "tls_issuer": _HOST,
    "tls_secret": _HOST,
    "path": re.compile(r"/[A-Za-z0-9._~/-]{0,200}"),
    "body_size": re.compile(r"\d{1,9}[kKmMgG]?"),
    "host_header": re.compile(rf"{_LABEL}(\.{_LABEL})*(:\d{{1,5}})?"),
    "redirect_to": re.compile(r"https?://[A-Za-z0-9._~:/?&=%+,@!-]{1,1000}"),
    "port_name": re.compile(r"[a-z0-9-]{1,15}"),
}
_TIMEOUTS = ("connect_timeout", "read_timeout", "send_timeout")


class Refused(Exception):
    """A request the connector refuses, with a stable code."""

    def __init__(self, code: str, message: str, **details: Any):
        super().__init__(message)
        self.reply = {
            "status": "refused",
            "error": code,
            "message": message,
            **details,
        }


def checked(field: str, value: str) -> str:
    """``value`` when it is a plain value of ``field``, else a refusal."""
    if not _PATTERNS[field].fullmatch(value):
        raise Refused(
            "INVALID_VALUE",
            f"'{field}' has characters or a form that is not accepted; "
            "raw proxy configuration is never accepted.",
            field=field,
        )
    return value


def hostname(value: str) -> str:
    """A normalised DNS name. Wildcards and addresses are refused."""
    name = value.strip().lower().rstrip(".")
    if not _HOST.fullmatch(name) or name.rsplit(".", 1)[-1].isdigit():
        raise Refused("INVALID_VALUE", "not a DNS name", field="hostname")
    return name


def internal_domains() -> list[str]:
    raw = os.environ.get("CONTAINER_MANAGER_INTERNAL_DOMAINS", DEFAULT_INTERNAL_DOMAINS)
    return [d.strip().lower().strip(".") for d in raw.split(",") if d.strip(". ")]


def is_internal(name: str) -> bool:
    """A single label, or a name under one of the configured internal domains."""
    return "." not in name or any(
        name == domain or name.endswith("." + domain) for domain in internal_domains()
    )


def require_internal(names: list[str], allow_external: bool) -> None:
    external = [name for name in names if not is_internal(name)]
    if external and not allow_external:
        raise Refused(
            "EXTERNAL_NAME",
            "These names are outside the internal domains of the configuration. "
            "Set allow_external=true and approve the call to serve them.",
            names=external,
            internal_domains=internal_domains(),
        )


def annotation_value(setting: str, value: Any) -> str:
    """The annotation text of one typed setting."""
    if setting in _TIMEOUTS:
        if not 1 <= int(value) <= 86400:
            raise Refused(
                "INVALID_VALUE",
                "a timeout is 1 to 86400 seconds",
                field=setting,
            )
        return str(int(value))
    if setting in ("buffering", "request_buffering"):
        return "on" if value else "off"
    if setting == "force_https":
        return "true" if value else "false"
    if setting == "backend_protocol":
        if value not in ("HTTP", "HTTPS"):
            raise Refused("INVALID_VALUE", "HTTP or HTTPS", field=setting)
        return value
    return checked(setting, str(value))


def redirect_annotations(
    target: str, permanent: bool, keep_path: bool
) -> dict[str, str | None]:
    """The two redirect annotations; the one not wanted is removed."""
    value = checked("redirect_to", target)
    if keep_path:
        value = value.rstrip("/") + "$request_uri"
    return {
        PERMANENT: value if permanent else None,
        TEMPORARY: None if permanent else value,
    }


def annotations_of(ingress: Any) -> dict[str, str]:
    return dict(ingress.metadata.annotations or {})


def raw_configuration(ingress: Any) -> list[str]:
    """Annotation keys of this route that inject raw proxy configuration."""
    return sorted(key for key in annotations_of(ingress) if key.endswith("-snippet"))


def is_canary(ingress: Any) -> bool:
    return annotations_of(ingress).get(PREFIX + "canary") == "true"


def names_of(ingress: Any) -> list[str]:
    """Every name the route serves: rule hosts and server aliases."""
    names = [rule.host for rule in (ingress.spec.rules or []) if rule.host]
    alias = annotations_of(ingress).get(PREFIX + "server-alias", "")
    names += [part for part in re.split(r"[,\s]+", alias) if part]
    return list(dict.fromkeys(name.lower() for name in names))


def serves(ingress: Any, name: str) -> bool:
    """True when the route serves ``name``, by itself or by a wildcard."""
    parent = name.split(".", 1)[-1] if "." in name else ""
    served = names_of(ingress)
    return name in served or f"*.{parent}" in served


def route_id(ingress: Any) -> str:
    return f"{ingress.metadata.namespace}/{ingress.metadata.name}"


def backends(ingress: Any) -> list[dict[str, Any]]:
    """Every distinct (path, service, port) of the route."""
    rows: list[dict[str, Any]] = []
    for rule in ingress.spec.rules or []:
        for path in rule.http.paths if rule.http else []:
            service = path.backend.service
            if service is None:
                continue
            port = service.port.number or service.port.name
            row = {"path": path.path or "/", "service": service.name, "port": port}
            if row not in rows:
                rows.append(row)
    return rows


def settings_of(ingress: Any) -> dict[str, Any]:
    """The settings this connector knows, read back from the annotations."""
    found = annotations_of(ingress)
    settings: dict[str, Any] = {
        setting: found[PREFIX + suffix]
        for setting, suffix in ANNOTATED.items()
        if PREFIX + suffix in found
    }
    for key, permanent in ((PERMANENT, True), (TEMPORARY, False)):
        if key in found:
            settings["redirect_to"] = found[key]
            settings["redirect_permanent"] = permanent
    return settings


def plain_view(ingress: Any) -> dict[str, Any]:
    """One route in plain words, without readiness or expiry."""
    found = annotations_of(ingress)
    tls = [
        {
            "names": list(entry.hosts or []),
            "secret": entry.secret_name,
            "issuer": found.get(CLUSTER_ISSUER) or found.get(ISSUER),
        }
        for entry in ingress.spec.tls or []
    ]
    view = {
        "route": route_id(ingress),
        "names": names_of(ingress),
        "targets": backends(ingress),
        "tls": tls,
        "settings": settings_of(ingress),
    }
    if is_canary(ingress):
        view["canary"] = True
    if raw_configuration(ingress):
        view["raw_configuration_annotations"] = raw_configuration(ingress)
    return view


def other_annotation_keys(ingress: Any) -> list[str]:
    """Keys that are not a setting of this connector (values are not shown)."""
    known = {PREFIX + suffix for suffix in ANNOTATED.values()}
    known |= {PERMANENT, TEMPORARY, CLUSTER_ISSUER, ISSUER, LAST_APPLIED}
    return sorted(set(annotations_of(ingress)) - known)
