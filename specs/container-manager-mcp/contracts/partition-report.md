# Seam: what two stacks on one host share

Provider: container-manager-mcp CONN-CONTAINER-MANAGER-MCP-R037
Consumer: arbora ARBORA-DEPLOY-R605.5

## Wire shape

The call is `fleet.call` of the tool `cm_system_operations` with `action` `partition_report`, `stack_a`, `stack_b` and the optional `host`. The result is `PartitionReport`, schema `partition-report/v1`: `shared` with the sorted, duplicate-free lists `ports` (`{port, protocol}`), `networks`, `volumes` and `names`, and `separate` with the counts `ports`, `networks`, `volumes` and `names`. The report holds no environment value, secret or address.

## Refusal codes

`PARTITION_REPORT_TARGET_UNKNOWN` (a reference names no stack on the host).

## Authoritative types

`PartitionReport` in `container_manager_mcp/partition.py` (planned). The consumer reads `shared` empty on every list as proof that the two stacks are isolated.

## Test vectors

`tests/test_partition_report.py` (planned) holds the vectors `overlap.json` (one shared port and one shared volume) and `disjoint.json` (none shared). The arbora tests share them.
