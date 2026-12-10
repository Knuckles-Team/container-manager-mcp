"""Pull references: tags, embedded refs and digests."""

import pytest

from container_manager_mcp.container_manager import (
    _image_reference,
    _split_repository_tag,
)


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R026")
@pytest.mark.parametrize(
    ("image", "tag", "expected"),
    [
        ("busybox", "latest", "busybox:latest"),
        ("busybox:1.37", "latest", "busybox:1.37"),
        ("busybox", "sha256:" + "a" * 64, "busybox@sha256:" + "a" * 64),
        ("busybox@sha256:" + "b" * 64, "latest", "busybox@sha256:" + "b" * 64),
    ],
)
def test_image_reference(image, tag, expected):
    assert _image_reference(image, tag) == expected


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R026")
def test_pulled_digest_reports_repository_and_digest():
    digest = "sha256:" + "c" * 64
    assert _split_repository_tag(f"busybox@{digest}", "busybox", digest) == (
        "busybox",
        digest,
    )
    assert _split_repository_tag("busybox:1", "busybox", "x") == ("busybox", "1")
    assert _split_repository_tag("busybox", "busybox", "x") == ("busybox", "x")
