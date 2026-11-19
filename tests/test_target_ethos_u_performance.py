# SPDX-FileCopyrightText: Copyright 2022-2024, 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Performance estimation tests."""

from pathlib import Path
from unittest.mock import MagicMock

from mlia.target.ethos_u.performance import PerformanceMetrics


def test_performance_metrics_to_standardized_output_without_corstone_metrics(
    tmp_path: Path,
) -> None:
    """Return None when no Corstone metrics are attached."""
    target_cfg = MagicMock(target="ethos-u55", mac=256)
    metrics = PerformanceMetrics(target_cfg, None, None, None)

    model_path = tmp_path / "model.tflite"
    model_path.touch()

    assert metrics.to_standardized_output(model_path) is None


def test_performance_metrics_to_standardized_output_uses_default_backend_name(
    tmp_path: Path,
) -> None:
    """Use default backend name and build target config."""
    target_cfg = MagicMock(profile_name="ethos-u55-256", target="ethos-u55", mac=256)
    backend_metrics = MagicMock()

    metrics = PerformanceMetrics(
        target_cfg, None, None, None, corstone_metrics=backend_metrics
    )

    model_path = tmp_path / "model.tflite"
    model_path.touch()

    result = metrics.to_standardized_output(model_path)

    backend_metrics.to_standardized_output.assert_called_once()
    _, kwargs = backend_metrics.to_standardized_output.call_args
    assert kwargs["backend_name"] == "corstone-300"
    assert kwargs["target_config"] == {
        "profile_name": "ethos-u55-256",
        "target": "ethos-u55",
        "mac": 256,
    }
    assert result is backend_metrics.to_standardized_output.return_value
