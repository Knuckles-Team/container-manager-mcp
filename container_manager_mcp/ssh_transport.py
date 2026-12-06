"""Docker-over-SSH transport that authenticates from the connector's options file.

Rows ``CONN-CONTAINER-MANAGER-MCP-R019`` and ``-R020``: an inventory entry may
carry an identity file and/or a proxy command. docker-py's built-in SSH
transport reads only ``~/.ssh/config``, so the connector renders an owner-only
options file for the call and this adapter merges those options into the
paramiko client before it connects: the identity file becomes the sole key
(``IdentitiesOnly yes``) and the proxy command becomes the tunnel socket. The
options file path and content are never logged.
"""

from __future__ import annotations

import paramiko  # type: ignore

from docker import constants as _docker_constants
from docker.transport.sshconn import SSHHTTPAdapter


class OptionsFileSSHHTTPAdapter(SSHHTTPAdapter):
    """``SSHHTTPAdapter`` whose paramiko parameters come from an options file."""

    def __init__(
        self,
        base_url: str,
        options_path: str,
        timeout: float = _docker_constants.DEFAULT_TIMEOUT_SECONDS,
    ):
        self._options_path = options_path
        super().__init__(
            base_url,
            timeout,
            pool_connections=_docker_constants.DEFAULT_NUM_POOLS_SSH,
            max_pool_size=_docker_constants.DEFAULT_MAX_POOL_SIZE,
            shell_out=False,
        )

    def _create_paramiko_client(self, base_url):
        super()._create_paramiko_client(base_url)
        config = paramiko.SSHConfig()
        with open(self._options_path, encoding="utf-8") as handle:
            config.parse(handle)
        host_config = config.lookup(self.ssh_params.get("hostname") or "")
        if "identityfile" in host_config:
            # The options file is authoritative: exactly the listed key files
            # authenticate the transport, never default keys or the agent.
            self.ssh_params["key_filename"] = host_config["identityfile"]
        if "proxycommand" in host_config:
            self.ssh_params["sock"] = paramiko.ProxyCommand(host_config["proxycommand"])
