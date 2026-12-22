"""Closed named output models for configuration/credential-capable read tools.

Row: CONN-CONTAINER-MANAGER-MCP-R028.1

Every model here has FIXED fields and is built by picking an ALLOWLIST from
the upstream response, so a new upstream field never leaks through a tool
that returns configuration or credential-capable data. Dict-shaped results
are named pydantic models whose ``from_upstream`` picks the allowlisted
keys; list-shaped results are named wrappers carrying their ``count`` and an
``items`` list of TypedDict item views -- pydantic validates each item against the view and
drops every field outside it. ``container_manager_mcp/tool_effects.py``
serves each model's schema as the tool ``output_schema``.
"""

from typing import Any, TypedDict

from pydantic import BaseModel


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# TypedDict item views for list-shaped tools (runtime values stay plain dicts)
# ---------------------------------------------------------------------------


class K8sConfigMapView(TypedDict, total=False):
    """One allowlisted ConfigMap metadata row (k8s_list_configmaps)."""

    name: str
    namespace: str | None
    data_keys: list[str]
    created: str


class K8sSecretView(TypedDict, total=False):
    """One allowlisted Secret metadata row (k8s_list_secrets); never data values."""

    name: str
    namespace: str | None
    type: str | None
    created: str


class K8sNamespaceView(TypedDict, total=False):
    """One allowlisted namespace row (k8s_list_namespaces)."""

    name: str
    status: str
    created: str
    labels: dict[str, str]


class K8sEventView(TypedDict, total=False):
    """One allowlisted event row (k8s_list_events)."""

    namespace: str | None
    type: str | None
    reason: str | None
    message: str | None
    object: str
    source: dict[str, Any]
    first_seen: str
    last_seen: str
    count: int | None


class K8sCrdView(TypedDict, total=False):
    """One allowlisted CRD row (k8s_list_crds)."""

    name: str
    group: str
    scope: str
    names: dict[str, Any]
    versions: list[str]
    created: str


class K8sCustomResourceView(TypedDict, total=False):
    """One allowlisted custom-resource row (k8s_list_custom_resources)."""

    name: str
    namespace: str | None
    created: str


class K8sResourceEventView(TypedDict, total=False):
    """One allowlisted event for a resource (k8s_get_resource_events)."""

    type: str | None
    reason: str | None
    message: str | None
    first_timestamp: str
    last_timestamp: str
    count: int | None


class K8sFieldSelectorView(TypedDict, total=False):
    """One allowlisted field-selector row (k8s_list_field_selector)."""

    name: str | None
    namespace: str | None
    resource_version: str | None


class DockerConfigView(TypedDict, total=False):
    """One allowlisted swarm-config row (docker_config_list)."""

    id: str
    name: str
    created: str


class KubeconfigContextItem(TypedDict):
    """One allowlisted kubeconfig context (name + cluster + user only)."""

    name: str
    cluster: str | None
    user: str | None


class WatchEventObjectView(TypedDict):
    """The watched object identity inside a watch event."""

    name: str | None
    resource_version: str | None


class WatchEventView(TypedDict):
    """One allowlisted watch event (k8s_watch_resource)."""

    type: str
    object: WatchEventObjectView


# ---------------------------------------------------------------------------
# Named wrappers for list-shaped tools (items validated against the views)
# ---------------------------------------------------------------------------


class K8sConfigMapListView(BaseModel):
    """Closed ConfigMap list (k8s_list_configmaps)."""

    items: list[K8sConfigMapView]
    count: int

    @staticmethod
    def from_upstream(rows: Any) -> "K8sConfigMapListView":
        rows = rows or []
        return K8sConfigMapListView(items=rows, count=len(rows))


class K8sSecretListView(BaseModel):
    """Closed Secret metadata list (k8s_list_secrets); never data values."""

    items: list[K8sSecretView]
    count: int

    @staticmethod
    def from_upstream(rows: Any) -> "K8sSecretListView":
        rows = rows or []
        return K8sSecretListView(items=rows, count=len(rows))


class K8sNamespaceListView(BaseModel):
    """Closed namespace list (k8s_list_namespaces)."""

    items: list[K8sNamespaceView]
    count: int

    @staticmethod
    def from_upstream(rows: Any) -> "K8sNamespaceListView":
        rows = rows or []
        return K8sNamespaceListView(items=rows, count=len(rows))


class K8sEventListView(BaseModel):
    """Closed event list (k8s_list_events)."""

    items: list[K8sEventView]
    count: int

    @staticmethod
    def from_upstream(rows: Any) -> "K8sEventListView":
        rows = rows or []
        return K8sEventListView(items=rows, count=len(rows))


class K8sCrdListView(BaseModel):
    """Closed CRD list (k8s_list_crds)."""

    items: list[K8sCrdView]
    count: int

    @staticmethod
    def from_upstream(rows: Any) -> "K8sCrdListView":
        rows = rows or []
        return K8sCrdListView(items=rows, count=len(rows))


class K8sCustomResourceListView(BaseModel):
    """Closed custom-resource list (k8s_list_custom_resources)."""

    items: list[K8sCustomResourceView]
    count: int

    @staticmethod
    def from_upstream(rows: Any) -> "K8sCustomResourceListView":
        rows = rows or []
        return K8sCustomResourceListView(items=rows, count=len(rows))


class K8sResourceEventListView(BaseModel):
    """Closed event list for one resource (k8s_get_resource_events)."""

    items: list[K8sResourceEventView]
    count: int

    @staticmethod
    def from_upstream(rows: Any) -> "K8sResourceEventListView":
        rows = rows or []
        return K8sResourceEventListView(items=rows, count=len(rows))


class K8sFieldSelectorListView(BaseModel):
    """Closed field-selector list (k8s_list_field_selector)."""

    items: list[K8sFieldSelectorView]
    count: int

    @staticmethod
    def from_upstream(rows: Any) -> "K8sFieldSelectorListView":
        rows = rows or []
        return K8sFieldSelectorListView(items=rows, count=len(rows))


class DockerConfigListView(BaseModel):
    """Closed swarm-config list (docker_config_list)."""

    items: list[DockerConfigView]
    count: int

    @staticmethod
    def from_upstream(rows: Any) -> "DockerConfigListView":
        rows = rows or []
        return DockerConfigListView(items=rows, count=len(rows))


def _context_item(raw: Any) -> KubeconfigContextItem:
    """Pick one allowlisted kubeconfig context row from an upstream context."""
    raw = raw if isinstance(raw, dict) else {}
    context = raw.get("context")
    context = context if isinstance(context, dict) else {}
    return KubeconfigContextItem(
        name=_text(raw.get("name")),
        cluster=_text(context.get("cluster")) or None,
        user=_text(context.get("authuser")) or _text(context.get("user")) or None,
    )


def _names(mapping_or_list: Any) -> list[str]:
    if not mapping_or_list:
        return []
    if isinstance(mapping_or_list, dict):
        return [str(key) for key in mapping_or_list]
    return [str(item) for item in mapping_or_list]


# ---------------------------------------------------------------------------
# Named pydantic wrappers for dict-shaped tools (from_upstream allowlist pick)
# ---------------------------------------------------------------------------


class KubeconfigView(BaseModel):
    """Closed kubeconfig summary (k8s_get_config)."""

    current_context: KubeconfigContextItem | None
    contexts: list[KubeconfigContextItem]
    clusters: list[str]
    users: list[str]

    @staticmethod
    def from_upstream(result: Any) -> "KubeconfigView":
        result = result if isinstance(result, dict) else {}
        current = result.get("current_context")
        return KubeconfigView(
            current_context=_context_item(current) if current else None,
            contexts=[_context_item(item) for item in result.get("contexts") or []],
            clusters=_names(result.get("clusters")),
            users=_names(result.get("users")),
        )


class KubeconfigValidationView(BaseModel):
    """Closed kubeconfig validation result (k8s_validate_kubeconfig)."""

    status: str
    current_context: str | None
    error: str | None

    @staticmethod
    def from_upstream(
        status: Any, current_context: Any, error: Any
    ) -> "KubeconfigValidationView":
        name = None
        if isinstance(current_context, dict):
            name = _text(current_context.get("name")) or None
        return KubeconfigValidationView(
            status=_text(status),
            current_context=name,
            error=_text(error) or None,
        )


class CrdDescriptionView(BaseModel):
    """Closed CRD description (k8s_describe_crd)."""

    name: str
    group: str
    scope: str
    kind: str
    plural: str
    singular: str
    versions: list[str]
    created: str

    @staticmethod
    def from_upstream(crd: Any) -> "CrdDescriptionView":
        crd = crd if isinstance(crd, dict) else {}
        metadata = crd.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        spec = crd.get("spec")
        spec = spec if isinstance(spec, dict) else {}
        names = spec.get("names")
        names = names if isinstance(names, dict) else {}
        versions = [
            _text(item.get("name")) if isinstance(item, dict) else _text(item)
            for item in spec.get("versions") or []
        ]
        return CrdDescriptionView(
            name=_text(metadata.get("name")),
            group=_text(spec.get("group")),
            scope=_text(spec.get("scope")),
            kind=_text(names.get("kind")),
            plural=_text(names.get("plural")),
            singular=_text(names.get("singular")),
            versions=versions,
            created=_text(metadata.get("creation_timestamp")),
        )


class SecretStateHashView(BaseModel):
    """Closed Secret state hash (k8s_get_secret_state_hash); never data values."""

    name: str
    namespace: str
    hash: str
    data_keys: list[str]
    resource_version: str | None

    @staticmethod
    def from_upstream(result: Any) -> "SecretStateHashView":
        result = result if isinstance(result, dict) else {}
        return SecretStateHashView(
            name=_text(result.get("name")),
            namespace=_text(result.get("namespace")),
            hash=_text(result.get("hash")),
            data_keys=[str(key) for key in result.get("data_keys") or []],
            resource_version=_text(result.get("resource_version")) or None,
        )


class ResourceVersionView(BaseModel):
    """Closed resource version snapshot (k8s_track_resource_version)."""

    resource_type: str
    name: str
    namespace: str | None
    resource_version: str | None
    generation: int | None
    uid: str | None

    @staticmethod
    def from_upstream(result: Any) -> "ResourceVersionView":
        result = result if isinstance(result, dict) else {}
        return ResourceVersionView(
            resource_type=_text(result.get("resource_type")),
            name=_text(result.get("name")),
            namespace=_text(result.get("namespace")) or None,
            resource_version=_text(result.get("resource_version")) or None,
            generation=_int(result.get("generation"), 0)
            if result.get("generation") is not None
            else None,
            uid=_text(result.get("uid")) or None,
        )


class ResourceVersionWaitView(BaseModel):
    """Closed resource version wait result (k8s_wait_for_resource_version)."""

    resource_type: str
    name: str
    namespace: str
    target_version: str
    current_version: str | None
    status: str

    @staticmethod
    def from_upstream(result: Any) -> "ResourceVersionWaitView":
        result = result if isinstance(result, dict) else {}
        return ResourceVersionWaitView(
            resource_type=_text(result.get("resource_type")),
            name=_text(result.get("name")),
            namespace=_text(result.get("namespace")),
            target_version=_text(result.get("target_version")),
            current_version=_text(result.get("current_version")) or None,
            status=_text(result.get("status")),
        )


class ResourceWatchView(BaseModel):
    """Closed watch result (k8s_watch_resource)."""

    resource_type: str
    name: str
    namespace: str | None
    events: list[WatchEventView]
    event_count: int

    @staticmethod
    def from_upstream(result: Any) -> "ResourceWatchView":
        result = result if isinstance(result, dict) else {}
        events = [
            WatchEventView(
                type=_text(event.get("type")),
                object=WatchEventObjectView(
                    name=_text((event.get("object") or {}).get("name")) or None,
                    resource_version=_text(
                        (event.get("object") or {}).get("resource_version")
                    )
                    or None,
                ),
            )
            for event in result.get("events") or []
            if isinstance(event, dict)
        ]
        return ResourceWatchView(
            resource_type=_text(result.get("resource_type")),
            name=_text(result.get("name")),
            namespace=_text(result.get("namespace")) or None,
            events=events,
            event_count=len(events),
        )


class PodLogView(BaseModel):
    """Closed log envelope (k8s_stream_pod_logs); ``logs`` is free-form text."""

    pod_name: str
    namespace: str
    log_lines: int
    logs: str
    log_length: int

    @staticmethod
    def from_upstream(result: Any) -> "PodLogView":
        result = result if isinstance(result, dict) else {}
        logs = _text(result.get("logs"))
        return PodLogView(
            pod_name=_text(result.get("pod_name")),
            namespace=_text(result.get("namespace")),
            log_lines=_int(result.get("log_lines")),
            logs=logs,
            log_length=_int(result.get("log_length"), len(logs)),
        )


class ConfigMapDifference(BaseModel):
    """One allowlisted difference entry (k8s_compare_configmap_state)."""

    expected: Any
    actual: Any
    extra: bool = False


class ConfigMapComparisonView(BaseModel):
    """Closed ConfigMap comparison (k8s_compare_configmap_state)."""

    name: str
    namespace: str
    matches: bool
    difference_count: int
    differences: dict[str, ConfigMapDifference]

    @staticmethod
    def from_upstream(result: Any) -> "ConfigMapComparisonView":
        result = result if isinstance(result, dict) else {}
        differences = {
            _text(key): ConfigMapDifference(
                expected=entry.get("expected"),
                actual=entry.get("actual"),
                extra=bool(entry.get("extra", False)),
            )
            for key, entry in (result.get("differences") or {}).items()
            if isinstance(entry, dict)
        }
        return ConfigMapComparisonView(
            name=_text(result.get("name")),
            namespace=_text(result.get("namespace")),
            matches=bool(result.get("matches")),
            difference_count=_int(result.get("difference_count"), len(differences)),
            differences=differences,
        )


class LabelResourceView(BaseModel):
    """Closed label result (k8s_label_resource)."""

    resource_type: str
    name: str
    labels_added: list[str]

    @staticmethod
    def from_upstream(result: Any) -> "LabelResourceView":
        result = result if isinstance(result, dict) else {}
        return LabelResourceView(
            resource_type=_text(result.get("resource_type")),
            name=_text(result.get("name")),
            labels_added=[str(key) for key in result.get("labels_added") or []],
        )


class AnnotateResourceView(BaseModel):
    """Closed annotation result (k8s_annotate_resource)."""

    resource_type: str
    name: str
    annotations_added: list[str]

    @staticmethod
    def from_upstream(result: Any) -> "AnnotateResourceView":
        result = result if isinstance(result, dict) else {}
        return AnnotateResourceView(
            resource_type=_text(result.get("resource_type")),
            name=_text(result.get("name")),
            annotations_added=[
                str(key) for key in result.get("annotations_added") or []
            ],
        )
