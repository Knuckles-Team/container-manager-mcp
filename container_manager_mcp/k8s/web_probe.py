"""One bounded look at a served name: DNS, HTTP status and certificate.

Rows: CONN-CONTAINER-MANAGER-MCP-R045.

The request goes to the ingress address with the name as SNI and ``Host``.
No redirect is followed, so the look never leaves the given name.
"""

import datetime
import http.client
import socket
import ssl
from typing import Any
from urllib.parse import urlsplit

from cryptography import x509

TIMEOUT_SECONDS = 5


def resolve(name: str) -> list[str]:
    """The addresses the resolver of the connector host gives for ``name``."""
    try:
        found = socket.getaddrinfo(name, None, type=socket.SOCK_STREAM)
    except OSError:
        return []
    return sorted({str(row[4][0]) for row in found})[:8]


def certificate_facts(der: bytes, name: str) -> dict[str, Any]:
    """Names, expiry and match of one certificate."""
    cert = x509.load_der_x509_certificate(der)
    try:
        extension = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        names = [n.lower() for n in extension.value.get_values_for_type(x509.DNSName)]
    except x509.ExtensionNotFound:
        names = []
    parent = name.split(".", 1)[-1]
    expires = cert.not_valid_after_utc
    left = expires - datetime.datetime.now(datetime.UTC)
    return {
        "names": names[:20],
        "matches_name": name in names or f"*.{parent}" in names,
        "expires": expires.isoformat(),
        "days_left": left.days,
    }


def _trusted(address: str, port: int, name: str) -> bool:
    context = ssl.create_default_context()
    try:
        with socket.create_connection((address, port), TIMEOUT_SECONDS) as raw:
            with context.wrap_socket(raw, server_hostname=name):
                return True
    except OSError:
        return False


def _without_query(location: str | None) -> str | None:
    if location is None:
        return None
    parts = urlsplit(location)
    host = parts.hostname or ""
    prefix = f"{parts.scheme}://{host}" if parts.scheme else ""
    return (prefix + parts.path)[:300]


class _Connection(http.client.HTTPConnection):
    """A connection to one address that speaks for another name."""

    def __init__(self, address: str, port: int, name: str, tls: bool):
        super().__init__(address, port, timeout=TIMEOUT_SECONDS)
        self.name, self.tls, self.der = name, tls, b""

    def connect(self) -> None:
        super().connect()
        if not self.tls:
            return
        # The certificate is reported, also a bad one; trust is judged apart.
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        self.sock = context.wrap_socket(self.sock, server_hostname=self.name)
        self.der = self.sock.getpeercert(binary_form=True) or b""


def fetch(address: str, name: str, path: str, tls: bool, port: int) -> dict[str, Any]:
    """The status of one ``GET``; the body is not read."""
    connection = _Connection(address, port, name, tls)
    result: dict[str, Any] = {"url": f"{'https' if tls else 'http'}://{name}{path}"}
    try:
        connection.request("GET", path, headers={"Host": name})
        response = connection.getresponse()
        result["status"] = response.status
        location = _without_query(response.getheader("Location"))
        if location:
            result["redirects_to"] = location
            result["redirect_followed"] = False
    except (OSError, http.client.HTTPException) as error:
        result["error"] = type(error).__name__
    finally:
        connection.close()
    if connection.der:
        facts = certificate_facts(connection.der, name)
        facts["trusted_by_connector_host"] = _trusted(address, port, name)
        result["certificate"] = facts
    return result
