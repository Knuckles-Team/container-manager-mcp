# CONN-CONTAINER-MANAGER-MCP — Data model

Governing spec: [spec.md](spec.md).

## Partition report

The method `partition_report` of `cm_system_operations` (`CONN-CONTAINER-MANAGER-MCP-R028`) returns one object `PartitionReport`, schema name `partition-report/v1`, defined in `container_manager_mcp/partition.py` (planned).

| Field | Type | Meaning |
|---|---|---|
| `schema` | string | Always `partition-report/v1` |
| `stack_a`, `stack_b` | string | The two references as given |
| `shared.ports[]` | object | `port` (integer 1 to 65535) and `protocol` (`tcp` or `udp`); a published host port that both stacks bind |
| `shared.networks[]`, `shared.volumes[]`, `shared.names[]` | string | An object or name that both stacks use or that collides; each list is sorted ascending and holds no duplicate |
| `separate.ports`, `separate.networks`, `separate.volumes`, `separate.names` | integer | The count of that kind that only one of the two stacks uses |

The type holds no environment value, secret or address. The refusal `PARTITION_REPORT_TARGET_UNKNOWN` carries the reference that names no stack.
