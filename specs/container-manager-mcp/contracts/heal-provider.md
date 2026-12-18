# Heal provider calls

Provider: container-manager-mcp CONN-CONTAINER-MANAGER-MCP-R030, CONN-CONTAINER-MANAGER-MCP-R031, CONN-CONTAINER-MANAGER-MCP-R032, CONN-CONTAINER-MANAGER-MCP-R033, CONN-CONTAINER-MANAGER-MCP-R034, CONN-CONTAINER-MANAGER-MCP-R035, CONN-CONTAINER-MANAGER-MCP-R036
Consumer: arbora governed heal actions of the alert triage agent (rows `ARBORA-MONITORING-R021` to `ARBORA-MONITORING-R027`)

## Wire shape

The caller sends the tool `cm_k8s_workloads` with `action` set to `rollout_restart`, `rollout_status`, `rollout_history`, `rollout_undo` or `cronjob_rerun`. Each write call carries `target_id` and `data_bearing` from the caller's inventory record, `heal_key` (case id, phase, attempt number), and, for a restart, `expected_image_digest`. A call that needs approval carries an approval proof. The restart and rerun return a receipt: image digest before and after, revision before and after, pod uids or Job name and uid, and the key. The status call returns ready, desired, observed generation and unavailable replicas and waits at most 120 seconds.

## Refusal codes

`IMAGE_DIGEST_CHANGED`, `IMAGE_NOT_PINNED`, `ROLLOUT_TIMEOUT`, `ROLLBACK_REVISION_UNKNOWN`, `APPROVAL_REQUIRED`, `HEAL_SCOPE_TOO_BROAD`, `DATA_BEARING_MISMATCH`, `IDEMPOTENCY_KEY_CONFLICT`, `CRONJOB_RUNNING`, `CRONJOB_NOT_FAILED`, `INVALID_ARGUMENT`.

## Authoritative types

- `RolloutReceipt` and `heal_scope_guard` in `container_manager_mcp/k8s/workloads.py` (planned).
- The approval proof port of `SCION-CONNECTOR-CONTROL-R944`.

## Test vectors

- `tests/test_rollout_heal.py` (planned): one case per row of this contract.
