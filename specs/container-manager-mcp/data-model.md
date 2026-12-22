# CONN-CONTAINER-MANAGER-MCP — Data model

Governing spec: [spec.md](spec.md).

## Partition report

The method `partition_report` of `cm_system_operations` (`CONN-CONTAINER-MANAGER-MCP-R037`) returns one object `PartitionReport`, schema name `partition-report/v1`, defined in `container_manager_mcp/partition.py` (planned).

| Field | Type | Meaning |
|---|---|---|
| `schema` | string | Always `partition-report/v1` |
| `stack_a`, `stack_b` | string | The two references as given |
| `shared.ports[]` | object | `port` (integer 1 to 65535) and `protocol` (`tcp` or `udp`); a published host port that both stacks bind |
| `shared.networks[]`, `shared.volumes[]`, `shared.names[]` | string | An object or name that both stacks use or that collides; each list is sorted ascending and holds no duplicate |
| `separate.ports`, `separate.networks`, `separate.volumes`, `separate.names` | integer | The count of that kind that only one of the two stacks uses |

The type holds no environment value, secret or address. The refusal `PARTITION_REPORT_TARGET_UNKNOWN` carries the reference that names no stack.

## Worker join

The join has no stored state in the connector. The bootstrap Secret of the cluster is the only record, and its name comes from the token id (CONN-CONTAINER-MANAGER-MCP-R038.1). The settings `K8S_JOIN_SERVER` and `K8S_JOIN_GROUP` name the join address and the group; both are needed for a Kubernetes context. The join token is secret-bearing: it is resolved by reference, used in the process and redacted from errors and logs.
