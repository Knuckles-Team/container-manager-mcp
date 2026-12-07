"""Per-context TLS identity: what the kubernetes client actually verifies (row R024).

A ``K8S_CONTEXTS`` entry that reaches a cluster through a private tunnel must
verify the API server certificate against the cluster's own name (the
kubeconfig ``tls-server-name``), not the tunnel address. The python client
honors both cluster fields — ``_load_cluster_info`` copies ``tls-server-name``
into ``Configuration.tls_server_name`` and the REST pool passes it as
urllib3's ``server_hostname``; ``certificate-authority-data`` becomes
``Configuration.ssl_ca_cert`` — so the connector loads each context the same
way ``_K8sBase`` does and reports the effective identity; it patches nothing
the client already honors, and a context whose verification fails raises
instead of falling back to another context's credentials.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit


def _host_of(server: str | None) -> str | None:
    if not server:
        return None
    host = urlsplit(server).hostname
    return host or None


def context_tls_identity(
    context: str | None = None, kubeconfig: str | None = None
) -> dict[str, Any]:
    """The effective TLS identity the kubernetes client will use for a context.

    Loads the context exactly like :class:`_K8sBase` (``load_kube_config``)
    and returns the server URL, the name the server certificate is verified
    against (``tls-server-name`` when set, else the server's host), and the
    CA source key name (``certificate-authority-data`` / ``certificate-authority``
    / ``None``) — never the CA content. Raises ``RuntimeError`` when the
    context cannot be loaded: a context fails closed, it never falls back.
    """
    try:
        from kubernetes import client, config
    except ImportError as e:
        raise RuntimeError(
            "Please install the kubernetes client: "
            "pip install container-manager-mcp[kubernetes]"
        ) from e

    configuration = client.Configuration()
    try:
        config.load_kube_config(
            config_file=kubeconfig,
            context=context,
            client_configuration=configuration,
            persist_config=False,
        )
    except Exception as e:
        raise RuntimeError("Could not load configured Kubernetes context") from e

    ca_source = _ca_source(context, kubeconfig)
    server_name = configuration.tls_server_name or _host_of(configuration.host)
    return {
        "server": configuration.host,
        "server_name": server_name,
        "tls_server_name_honored": bool(configuration.tls_server_name),
        "ca_source": ca_source,
        "verify_ssl": bool(configuration.verify_ssl),
        "ssl_ca_cert": configuration.ssl_ca_cert,
    }


def _ca_source(context: str | None, kubeconfig: str | None) -> str | None:
    """Which kubeconfig cluster key supplies the CA — the key name only."""
    import yaml

    path = kubeconfig or os.environ.get("KUBECONFIG")
    if not path:
        default = os.path.join(os.path.expanduser("~"), ".kube", "config")
        path = default if os.path.exists(default) else None
    if not path:
        return None
    try:
        raw = yaml.safe_load(open(path)) or {}
    except Exception:
        return None
    contexts = {c["name"]: c for c in raw.get("contexts", []) if "name" in c}
    entry = contexts.get(context) if context else None
    cluster_name = (entry or {}).get("context", {}).get("cluster")
    clusters = {c["name"]: c for c in raw.get("clusters", []) if "name" in c}
    cluster = (clusters.get(cluster_name) or {}).get("cluster") or {}
    if "certificate-authority-data" in cluster:
        return "certificate-authority-data"
    if "certificate-authority" in cluster:
        return "certificate-authority"
    return None
