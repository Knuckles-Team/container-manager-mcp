"""Read a Caddyfile and propose the routes it would need. Nothing is written.

Rows: CONN-CONTAINER-MANAGER-MCP-R047.

Every directive is either carried into a proposal or named in ``not_carried``
with its line. Arguments of directives that are not carried are never repeated,
because they can hold passwords or keys.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from container_manager_mcp.k8s.web_route_rules import (
    Refused,
    checked,
    hostname,
    is_internal,
)

MAX_BYTES = 256 * 1024
_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|`[^`]*`|\S+')
_DURATION = re.compile(r"(\d+)(s|m|h)?")
_SIZE = re.compile(r"(\d+)\s*([kmg]?)i?b?", re.IGNORECASE)
_MAX_IMPORT_DEPTH = 5


@dataclass
class Node:
    line: int
    words: list[str]
    children: list["Node"] | None = None


@dataclass
class _Reading:
    snippets: dict[str, list[Node]] = field(default_factory=dict)
    proposals: list[dict[str, Any]] = field(default_factory=list)
    not_carried: list[dict[str, Any]] = field(default_factory=list)

    def lose(self, node: Node, reason: str, directive: str | None = None) -> None:
        word = directive or (node.words[0] if node.words else "block")
        if not re.fullmatch(r"[A-Za-z0-9_@().*-]{1,40}", word):
            word = "unrecognised"
        row = {"line": node.line, "directive": word, "reason": reason}
        if row not in self.not_carried:
            self.not_carried.append(row)


def _words(line: str) -> list[str]:
    words = []
    for token in _TOKEN.findall(line):
        if token.startswith("#"):
            break
        words.append(token[1:-1] if token[0] in '"`' and len(token) > 1 else token)
    return words


def parse(text: str) -> list[Node]:
    """The block tree of a Caddyfile."""
    root: list[Node] = []
    stack = [root]
    heredoc = ""
    for number, line in enumerate(text.splitlines(), 1):
        if heredoc:
            heredoc = "" if line.strip() == heredoc else heredoc
            continue
        words = _words(line)
        if not words:
            continue
        if words == ["}"]:
            if len(stack) == 1:
                raise Refused("CADDYFILE_INVALID", f"line {number}: stray brace")
            stack.pop()
            continue
        marker = next((w for w in words if w.startswith("<<")), "")
        heredoc = marker[2:]
        if words[-1] == "{":
            node = Node(number, words[:-1], [])
            stack[-1].append(node)
            stack.append(node.children)
        else:
            stack[-1].append(Node(number, words))
    if len(stack) != 1 or heredoc:
        raise Refused("CADDYFILE_INVALID", "a block or heredoc is not closed")
    return root


def _expand(reading: _Reading, nodes: list[Node], depth: int = 0) -> list[Node]:
    result: list[Node] = []
    for node in nodes:
        if node.words[:1] != ["import"]:
            result.append(node)
        elif (
            len(node.words) == 2
            and node.words[1] in reading.snippets
            and depth < _MAX_IMPORT_DEPTH
        ):
            result += _expand(reading, reading.snippets[node.words[1]], depth + 1)
        else:
            reading.lose(node, "imports a file, or passes arguments to a snippet")
    return result


def _seconds(value: str) -> int | None:
    match = _DURATION.fullmatch(value)
    if not match:
        return None
    return int(match[1]) * {"m": 60, "h": 3600}.get(match[2] or "s", 1)


def _matcher(words: list[str]) -> tuple[str | None, list[str]]:
    """Split a leading matcher from the arguments. None: a named matcher."""
    if words and words[0].startswith("@"):
        return None, words[1:]
    if words and (words[0] == "*" or words[0].startswith("/")):
        path = words[0].rstrip("*").rstrip("/") or "/"
        return (path if "*" not in path else None), words[1:]
    return "/", words


def _upstream(reading: _Reading, node: Node, route: dict, address: str) -> bool:
    scheme, _, rest = address.rpartition("://")
    host, _, port = rest.rstrip("/").rpartition(":")
    if not host:
        host, port = rest.rstrip("/"), "443" if scheme == "https" else "80"
    if not port.isdigit() or not re.fullmatch(r"[A-Za-z0-9_.-]+", host):
        reading.lose(node, "the backend address is not a plain host and port")
        return False
    labels = host.lower().split(".")
    if host == "localhost" or labels[-1].isdigit():
        reading.lose(node, "the backend is an address, not a Kubernetes Service")
        return False
    route["service"] = labels[0].replace("_", "-")
    route["namespace"] = labels[1] if len(labels) > 1 else None
    route["port"] = int(port)
    if scheme == "https":
        route["backend_protocol"] = "HTTPS"
    return True


def _transport(reading: _Reading, node: Node, route: dict) -> None:
    timeouts = {
        "dial_timeout": "connect_timeout",
        "read_timeout": "read_timeout",
        "write_timeout": "send_timeout",
    }
    for child in node.children or []:
        key, value = child.words[0], child.words[1:]
        if key in ("tls", "tls_insecure_skip_verify") and not value:
            route["backend_protocol"] = "HTTPS"
        elif key in timeouts and value and _seconds(value[0]):
            route[timeouts[key]] = _seconds(value[0])
        else:
            reading.lose(child, "no Ingress setting for this transport option")


def _proxy_option(reading: _Reading, node: Node, route: dict) -> None:
    words = node.words
    if words[0] == "header_up" and len(words) == 3 and words[1] == "Host":
        if words[2] not in ("{host}", "{http.request.host}"):
            try:
                route["host_header"] = checked("host_header", words[2])
            except Refused:
                reading.lose(node, "a computed Host header", "header_up")
    elif words == ["flush_interval", "-1"]:
        route["buffering"] = False
    elif words[:2] == ["transport", "http"]:
        _transport(reading, node, route)
    else:
        reading.lose(node, "no Ingress setting for this proxy option")


def _reverse_proxy(reading: _Reading, node: Node, path: str, routes: list) -> None:
    matcher, addresses = _matcher(node.words[1:])
    if matcher is None:
        reading.lose(node, "a named or wildcard matcher has no Ingress form")
        return
    for child in node.children or []:
        if child.words[0] == "to":
            addresses = addresses + child.words[1:]
    route: dict[str, Any] = {"path": path if matcher == "/" else matcher}
    if not addresses or not _upstream(reading, node, route, addresses[0]):
        if not addresses:
            reading.lose(node, "no backend address")
        return
    if len(addresses) > 1:
        reading.lose(node, "only the first backend is kept; a Service balances")
    for child in node.children or []:
        if child.words[0] != "to":
            _proxy_option(reading, child, route)
    routes.append(route)


def _redir(reading: _Reading, node: Node, path: str, routes: list) -> None:
    words = node.words[1:]
    if len(words) > 1 and (words[0] == "*" or words[0].startswith(("@", "/"))):
        if words[0] != "*" and "://" not in words[0]:
            reading.lose(node, "a redirect of one path only")
            return
        words = words[1:]
    code = words[1] if len(words) > 1 else "temporary"
    if not words or path != "/" or code not in ("permanent", "temporary", "301", "302"):
        reading.lose(node, "only a redirect of the whole name, 301 or 302")
        return
    target = words[0]
    keep = target.endswith("{uri}")
    try:
        target = checked("redirect_to", target.removesuffix("{uri}"))
    except Refused:
        reading.lose(node, "the target is not a plain http or https address")
        return
    routes.append(
        {
            "path": "/",
            "redirect_to": target,
            "redirect_permanent": code in ("permanent", "301"),
            "redirect_keep_path": keep,
        }
    )


def _tls(reading: _Reading, node: Node) -> None:
    reading.lose(node, "choose tls_issuer or tls_secret for the route")


def _request_body(reading: _Reading, node: Node, shared: dict) -> None:
    for child in node.children or []:
        size = _SIZE.fullmatch("".join(child.words[1:]))
        if child.words[0] == "max_size" and size:
            shared["body_size"] = size[1] + size[2].lower()
        else:
            reading.lose(child, "no Ingress setting for this body option")


def _block(
    reading: _Reading, nodes: list[Node], path: str, routes: list, shared: dict
) -> None:
    for node in _expand(reading, nodes):
        name = node.words[0] if node.words else ""
        if name == "reverse_proxy":
            _reverse_proxy(reading, node, path, routes)
        elif name == "redir":
            _redir(reading, node, path, routes)
        elif name == "request_body":
            _request_body(reading, node, shared)
        elif name == "tls":
            _tls(reading, node)
        elif name in ("handle", "handle_path", "route"):
            inner, _ = _matcher(node.words[1:])
            if inner is None:
                reading.lose(node, "a named or wildcard matcher has no Ingress form")
                continue
            if name == "handle_path":
                reading.lose(node, "the path prefix is not stripped by the Ingress")
            _block(
                reading,
                node.children or [],
                path if inner == "/" else inner,
                routes,
                shared,
            )
        else:
            reading.lose(node, "not supported by this import")


def _names(reading: _Reading, node: Node) -> tuple[list[str], bool]:
    """The names of a site block, and whether it is served without TLS."""
    names, schemes = [], set()
    for address in " ".join(node.words).replace(",", " ").split():
        scheme, _, rest = address.rpartition("://")
        host, _, port = rest.partition(":")
        host, slash, _ = host.partition("/")
        if slash or port not in ("", "80", "443"):
            reading.lose(node, "a site on its own port or path", "site_address")
            continue
        try:
            names.append(hostname(host))
        except Refused:
            reading.lose(node, "a wildcard, address or placeholder", "site_address")
            continue
        schemes.add(scheme == "http" or port == "80")
    if len(schemes) > 1:
        reading.lose(
            node, "plain HTTP and TLS names in one block; TLS is proposed", "site"
        )
    return names, schemes == {True}


def _site(reading: _Reading, node: Node) -> None:
    names, plain = _names(reading, node)
    if not names:
        reading.lose(node, "the whole site block is left out", "site")
        return
    routes: list[dict[str, Any]] = []
    shared: dict[str, Any] = {}
    _block(reading, node.children or [], "/", routes, shared)
    if not routes:
        reading.lose(node, "no backend and no redirect to propose", "site")
    for route in routes:
        needs = [] if plain else ["tls_issuer or tls_secret"]
        if plain:
            route = {**route, "plain_http": True}
        if "service" in route and route["namespace"] is None:
            needs.append("namespace")
        if not all(is_internal(name) for name in names):
            needs.append("allow_external and approval")
        reading.proposals.append(
            {"hostnames": names, **shared, **route, "needs": needs, "line": node.line}
        )


def propose(text: str) -> dict[str, Any]:
    """The routes a Caddyfile would need, and all that is left out."""
    if len(text.encode()) > MAX_BYTES:
        raise Refused("CADDYFILE_TOO_LARGE", "at most 256 KiB")
    nodes = parse(text)
    reading = _Reading()
    for node in nodes:
        head = node.words[0] if node.words else ""
        if head.startswith("(") and head.endswith(")"):
            reading.snippets[head[1:-1]] = node.children or []
    sites: list[Node] = []
    for index, node in enumerate(nodes):
        if not node.words:
            for option in node.children or []:
                reading.lose(option, "a global option of the proxy")
        elif node.words[0].startswith("("):
            continue
        elif node.children is not None:
            sites.append(node)
        elif node.words[0] == "import":
            reading.lose(node, "imports another file; import that text too")
        else:
            sites.append(Node(node.line, node.words, nodes[index + 1 :]))
            break
    for node in sites:
        _site(reading, node)
    return {
        "proposals": reading.proposals,
        "not_carried": reading.not_carried,
        "written": False,
    }
