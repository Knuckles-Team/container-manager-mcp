import pytest

import container_manager_mcp


def test_mcp_available_flag_resolves_without_raising():
    assert isinstance(container_manager_mcp._MCP_AVAILABLE, bool)


def test_known_mcp_server_symbol_is_reachable():
    assert hasattr(container_manager_mcp, "ctx_log")
    assert callable(container_manager_mcp.ctx_log)


def test_known_core_symbol_is_reachable():
    assert hasattr(container_manager_mcp, "create_manager")
    assert callable(container_manager_mcp.create_manager)


def test_unknown_attribute_raises_with_exact_message():
    try:
        _ = container_manager_mcp.totally_bogus_symbol_xyz
    except AttributeError as e:
        assert (
            str(e)
            == "module 'container_manager_mcp' has no attribute 'totally_bogus_symbol_xyz'"
        )
    else:
        raise AssertionError("expected AttributeError")


@pytest.mark.spec("CONN-CONTAINER-MANAGER-MCP-R025.2")
def test_exposing_optional_members_never_shadows_a_submodule():
    """The package attribute of a submodule stays the module.

    Exposing the members of an optional module must never overwrite a global
    that names one of the package's submodules: the ``mcp_server`` module
    defines a same-named CLI function, and shadowing it made
    ``import container_manager_mcp.mcp_server as mcp_server`` bind the
    function instead of the module. Importing the shared membership module
    through the package triggers the lazy exposure path.
    """
    import container_manager_mcp.mcp_server as mcp_server
    from container_manager_mcp import membership  # noqa: F401

    assert mcp_server is container_manager_mcp.mcp_server
    assert type(mcp_server).__name__ == "module"
    assert hasattr(mcp_server, "get_mcp_instance")
    assert membership.SCHEMA == "inventory-probe-membership/v1"
