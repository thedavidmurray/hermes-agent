"""Availability diagnostics must identify the gate without disclosing auth material."""

import importlib
import logging
from types import SimpleNamespace

import pytest


def test_registry_drop_names_dynamic_connector_check(monkeypatch, caplog):
    reg = importlib.import_module("tools.registry")
    tool = importlib.import_module("tools.connectors.tool")
    entry = reg.registry.get_entry("manage_connections")
    monkeypatch.setattr(reg, "check_fn_cache_scope", lambda: "diagnostic-test")
    monkeypatch.setattr(reg, "_core_tools_gated_by", lambda fn: {"manage_connections"})
    monkeypatch.setattr(reg, "_check_fn_cache", {})
    monkeypatch.setattr(reg, "_check_fn_last_good", {})
    monkeypatch.setattr(reg, "_check_fn_ever_good", set())
    monkeypatch.setattr(reg, "_check_fn_core_drop_warned", set())
    monkeypatch.setattr(tool.gateway_config, "connectors_available", lambda: True)
    assert reg._check_fn_cached(entry.check_fn)
    reg._check_fn_cache.clear()
    reg._check_fn_last_good.clear()
    monkeypatch.setattr(tool.gateway_config, "connectors_available", lambda: False)
    with caplog.at_level(logging.WARNING):
        assert not reg._check_fn_cached(entry.check_fn)
    assert "check_fn check_manage_connections_available returned False" in caplog.text
    assert "manage_connections dropped" in caplog.text


@pytest.mark.parametrize("rolled_out", [False, True])
def test_quarantine_reason_and_healthy_rollout(monkeypatch, caplog, rolled_out):
    from tools.connectors.gateway import config
    from tools import managed_tool_gateway
    from hermes_cli import anon_auth, nous_account

    tombstone = {"last_auth_error": {"relogin_required": True, "code": "invalid_grant", "detail": "SECRET"}}
    monkeypatch.setattr(managed_tool_gateway, "_read_nous_provider_state", lambda: tombstone)
    monkeypatch.setattr(anon_auth, "guest_allowed", lambda: True)
    monkeypatch.setattr(managed_tool_gateway, "peek_nous_access_token", lambda: None)
    monkeypatch.setattr(anon_auth, "last_mint_failure", lambda: None)
    monkeypatch.setattr(nous_account, "get_nous_portal_account_info", lambda: SimpleNamespace(
        logged_in=rolled_out, managed_tools_rolled_out=rolled_out))
    with caplog.at_level(logging.INFO):
        assert config.connectors_available(config_loader=lambda: config.ConnectorConfig()) is rolled_out
    assert "SECRET" not in caplog.text and "invalid_grant" not in caplog.text
    if not rolled_out:
        assert "reason=auth_relogin_required" in caplog.text
    else:
        assert "returned False" not in caplog.text


def test_config_error_diagnostic_does_not_log_exception_payload(monkeypatch, caplog):
    from hermes_cli import config as cli_config
    from tools.connectors.gateway.config import load_config

    def broken_config():
        raise RuntimeError("SECRET-CONFIG")

    monkeypatch.setattr(cli_config, "load_config_readonly", broken_config)
    with caplog.at_level(logging.DEBUG):
        assert load_config().enabled
    assert "Failed to load connector config" in caplog.text
    assert "SECRET-CONFIG" not in caplog.text


def test_lookup_error_diagnostic_does_not_log_exception_payload(caplog):
    from tools.connectors.gateway.config import ConnectorConfig, connectors_available

    def broken_lookup():
        raise RuntimeError("SECRET-TOKEN")

    with caplog.at_level(logging.DEBUG):
        assert not connectors_available(config_loader=lambda: ConnectorConfig(), entitlement_check=broken_lookup)
    assert "reason=availability_check_error" in caplog.text
    assert "SECRET-TOKEN" not in caplog.text
