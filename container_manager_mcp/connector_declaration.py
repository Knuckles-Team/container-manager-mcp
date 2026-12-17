"""What Container Manager provides to the core (SCION-CONNECTOR-CONTROL-R075.9).

Declared in typed code; the served ``connector://resources`` is derived from it.
"""

from __future__ import annotations

from scion_sdk.manifest.connector_declaration import (
    CapabilityClaim,
    ConnectorDeclaration,
    DashboardCard,
)

DECLARATION = ConnectorDeclaration(
    title="Container Manager",
    capabilities=(
        CapabilityClaim(id="cluster.swarm.membership", tool="cm_swarm_operations_membership"),
        CapabilityClaim(id="cluster.k8s.membership", tool="cm_k8s_cluster_membership"),
        CapabilityClaim(id="workload.scale.deployment", tool="k8s_scale_deployment", arguments={'cluster': 'context'}),
        CapabilityClaim(id="workload.scale.statefulset", tool="k8s_scale_statefulset", arguments={'cluster': 'context'}),
        CapabilityClaim(id="workload.rollback", tool="k8s_rollout_undo", arguments={'cluster': 'context'}, fixed={'resource_type': 'deployment'}),
    ),
    dashboard=DashboardCard(widget_type="container_manager", name="Container Manager", category="Infrastructure", icon="box", env_prefix="CONTAINER_MANAGER"),
)
