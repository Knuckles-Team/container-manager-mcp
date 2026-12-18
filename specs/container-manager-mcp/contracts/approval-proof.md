# Seam: the approval proof for a destructive heal

Provider: scion-sdk SCION-CONNECTOR-CONTROL-R944
Consumer: container-manager-mcp CONN-CONTAINER-MANAGER-MCP-R032
Consumer: container-manager-mcp CONN-CONTAINER-MANAGER-MCP-R033

## Wire shape

A destructive call carries an `ApprovalProof` that binds the tool, the digest of the arguments, the caller and an expiry. The SDK verifier port checks it and spends it once. `rollout_undo` and any heal of a data-bearing workload are the consumers. Auto-approval produces no proof, so a data-bearing workload never heals without a person.

## Refusal codes

`APPROVAL_REQUIRED`: no valid proof. `APPROVAL_EXPIRED`: the proof is past its expiry. `APPROVAL_SPENT`: the proof was used. `APPROVAL_MISMATCH`: the proof binds another tool, argument digest or caller.

## Authoritative types

The proof and the verifier port: scion-sdk `SCION-CONNECTOR-CONTROL-R944`, on a parked branch of the SDK repository that lands before these rows ship. The effect table: `CONN-CONTAINER-MANAGER-MCP-R034`.

## Test vectors

`tests/test_heal_guard.py::test_undo_and_data_bearing_heal_require_a_proof` (planned).
