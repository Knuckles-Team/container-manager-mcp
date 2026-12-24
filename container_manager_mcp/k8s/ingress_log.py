"""Lines of the ingress-nginx controller log for one name, without private data.

Rows: CONN-CONTAINER-MANAGER-MCP-R046.

A reply carries no client address, user, referrer, user agent, query string,
cookie or token. Path parts that look like a secret are replaced.
"""

import re
from typing import Any

_ACCESS = re.compile(
    r'^\S+ - \S+ \[(?P<time>[^\]]+)\] "(?P<method>[A-Z]+) (?P<path>\S+) [^"]*" '
    r'(?P<status>\d{3}) \d+ "[^"]*" "[^"]*" \d+ (?P<seconds>[\d.]+) '
    r"\[(?P<upstream>[^\]]*)\] \[[^\]]*\] (?P<tail>.*)$"
)
_ERROR = re.compile(
    r"^(?P<time>\d{4}/\d\d/\d\d \d\d:\d\d:\d\d) \[(?P<level>\w+)\] \S+ (?:\*\d+ )?"
    r"(?P<message>.*?), client: [^,]*, server: (?P<server>[^,]*)"
    r'(?:, request: "(?P<method>[A-Z]+) (?P<path>[^ "]+)[^"]*")?'
)
_HOST = re.compile(r'host: "([^":]+)')
_ADDRESS = re.compile(
    r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b|\[?\b(?:[0-9a-fA-F]{0,4}:){3,}[0-9a-fA-F]{0,4}\]?"
)
_QUOTED = re.compile(r'"[^"]*"?')
_CREDENTIAL = re.compile(
    r"cookie|token|authori[sz]ation|passw|secret|bearer|api.?key", re.IGNORECASE
)


def _secret_like(part: str) -> bool:
    if len(part) >= 32:
        return True
    return (
        len(part) >= 16
        and any(c.isdigit() for c in part)
        and any(c.isalpha() for c in part)
    ) or "@" in part


def clean_path(path: str) -> str:
    """The path without query, fragment, parameters or secret-like parts."""
    bare = re.split(r"[?#;]", path, maxsplit=1)[0]
    if "://" in bare:
        bare = "/" + bare.split("://", 1)[1].partition("/")[2]
    return "/".join(
        "{redacted}" if _secret_like(part) else part for part in bare.split("/")
    )[:200]


def clean_message(message: str) -> str:
    if _CREDENTIAL.search(message):
        return "message withheld: it names a credential"
    text = _ADDRESS.sub("{address}", _QUOTED.sub('"..."', message))
    return re.sub(r"\?\S*", "", text)[:200]


def access_entry(line: str, upstreams: set[str]) -> dict[str, Any] | None:
    """One request line of these upstreams, or None."""
    match = _ACCESS.match(line)
    if not match or match["upstream"] not in upstreams:
        return None
    tail = match["tail"].split()
    return {
        "time": match["time"],
        "method": match["method"],
        "path": clean_path(match["path"]),
        "status": int(match["status"]),
        "seconds": float(match["seconds"]),
        "backend_status": tail[-2] if len(tail) >= 2 else "-",
    }


def error_entry(line: str, name: str) -> dict[str, Any] | None:
    """One warning or error line about this name, or None."""
    match = _ERROR.match(line)
    if not match:
        return None
    host = _HOST.search(line)
    if name not in (match["server"], host[1] if host else None):
        return None
    entry = {
        "time": match["time"],
        "level": match["level"],
        "message": clean_message(match["message"]),
    }
    if match["path"]:
        entry["method"] = match["method"]
        entry["path"] = clean_path(match["path"])
    return entry
