# Seam: a worker joins a cluster

Provider: container-manager-mcp CONN-CONTAINER-MANAGER-MCP-R038.1
Consumer: arbora ARBORA-DEPLOY-R612.3
Provider: container-manager-mcp CONN-CONTAINER-MANAGER-MCP-R038.2
Consumer: arbora ARBORA-DEPLOY-R612.3
Provider: container-manager-mcp CONN-CONTAINER-MANAGER-MCP-R038.3
Consumer: arbora ARBORA-DEPLOY-R612.3
Provider: openbao-mcp CONN-OPENBAO-MCP-DATA-PLATFORM-OPERATIONS-R001.2
Consumer: container-manager-mcp CONN-CONTAINER-MANAGER-MCP-R038.1

## Wire shape

The three calls are actions of `cm_swarm_operations`. `node_join_open` takes `host_id`, `node_name` and `join_ref` and answers `method`, `node_name`, `server`, `ca_hash` and `expires_at`. `node_join_close` answers `ready`, `node_id` and `credential_ended`. `node_leave` takes `node_name` and `confirm_lost` and answers `drained`, `left` and `removed`; `left` holds the namespace and name of each pod or task. The secret behind `join_ref` is one generated value of 24 to 128 lowercase letters and digits. Its characters 1 to 6 are the token id, and its characters 7 to 22 are the token secret.

## Refusal codes

`JOIN_NOT_CONFIGURED`, `JOIN_REF_INVALID`, `NODE_NAME_TAKEN`, `JOIN_CREDENTIAL_LEFT`, `NODE_NOT_DRAINED` and `NODE_DRAIN_FAILED`.

## Authoritative types

The types are in `container_manager_mcp/node_join.py` (new). No answer holds a token.

## Test vectors

`tests/test_node_join.py` (planned) holds a direct join, an agent join, a late node and a node with a pod that stays.
