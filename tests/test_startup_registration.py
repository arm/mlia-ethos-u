# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Target registration must not inspect installed execution tools."""

from unittest.mock import MagicMock

from mlia.target.ethos_u import config
from mlia.target.ethos_u.plugin import EthosUTargetPlugin


def test_target_registration_defers_backend_availability(monkeypatch):
    """Preserve installed-backend defaults while resolving them only on demand."""
    probe = MagicMock(return_value=["vela", "corstone-300"])
    monkeypatch.setattr(config, "get_available_backends", probe)
    registry = MagicMock()
    EthosUTargetPlugin.register(registry)
    probe.assert_not_called()
    target = registry.register.call_args_list[-1].args[1]
    assert target.resolve_default_backends() == ["vela", "corstone-300"]
    probe.assert_called_once()
