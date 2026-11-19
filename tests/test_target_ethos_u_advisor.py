# SPDX-FileCopyrightText: Copyright 2022-2024, 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Ethos-U MLIA module."""

from __future__ import annotations

from pathlib import Path

import pytest
from mlia.core.common import AdviceCategory
from mlia.core.context import ExecutionContext
from mlia.core.errors import ConfigurationError

from mlia.target.ethos_u.advisor import (
    EthosUInferenceAdvisor,
    _get_config_parameters,
    configure_and_get_ethosu_advisor,
)
from mlia.target.ethos_u.data_collection import (
    EthosUOperatorCompatibility,
    EthosUPerformance,
)


def test_advisor_metadata() -> None:
    """Test advisor metadata."""
    assert EthosUInferenceAdvisor.name() == "ethos_u_inference_advisor"


def test_get_collectors_uses_overridden_performance_collector(
    tmp_path: Path,
    test_tflite_model: Path,
) -> None:
    """Performance collection should honor a subclass collector override."""

    class CustomPerformanceCollector(EthosUPerformance):
        """Test collector override."""

    class CustomAdvisor(EthosUInferenceAdvisor):
        """Advisor subclass using a custom performance collector."""

        performance_collector_cls = CustomPerformanceCollector

    ctx = ExecutionContext(
        output_dir=tmp_path,
        advice_category={AdviceCategory.PERFORMANCE},
        config_parameters={
            "ethos_u_inference_advisor": {
                "model": str(test_tflite_model),
                "target_profile": "ethos-u55-256",
                "backends": ["vela"],
            }
        },
    )

    collectors = CustomAdvisor().get_collectors(ctx)

    assert [type(collector) for collector in collectors] == [CustomPerformanceCollector]


@pytest.mark.parametrize(
    "categories,expected_collectors",
    [
        ({AdviceCategory.COMPATIBILITY}, [EthosUOperatorCompatibility]),
        ({AdviceCategory.PERFORMANCE}, [EthosUPerformance]),
        (
            {AdviceCategory.COMPATIBILITY, AdviceCategory.PERFORMANCE},
            [EthosUOperatorCompatibility, EthosUPerformance],
        ),
    ],
)
def test_get_collectors_for_supported_categories(
    tmp_path, test_tflite_model, categories, expected_collectors
):
    """Compatibility and performance remain available without legacy integration."""
    context = ExecutionContext(output_dir=tmp_path, advice_category=categories)
    advisor = configure_and_get_ethosu_advisor(
        context, "ethos-u55-256", str(test_tflite_model)
    )
    assert [
        type(item) for item in advisor.get_collectors(context)
    ] == expected_collectors


def test_advisor_returns_no_core_managed_analysis_components(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """Advice analysis is owned by each complete target result."""
    ctx = ExecutionContext(output_dir=tmp_path)
    model: Path = request.getfixturevalue("test_tflite_model")
    advisor = configure_and_get_ethosu_advisor(ctx, "ethos-u55-256", str(model))

    assert advisor.get_analyzers(ctx) == []
    assert advisor.get_pattern_analyzers(ctx) == []


def test_configure_and_get_ethosu_advisor_does_not_update_context_unnecessarily(
    tmp_path: Path,
):
    """Test that advisor configuration does not update context when parameters are not None."""
    context = ExecutionContext(output_dir=tmp_path)
    context.config_parameters = {"preconfigured": True}

    original_config = context.config_parameters

    target_profile = "tgt_profile"
    model = "model"

    advisor = configure_and_get_ethosu_advisor(
        context,
        target_profile,
        model,
    )

    assert isinstance(advisor, EthosUInferenceAdvisor)
    assert context.config_parameters is original_config


def test_configure_and_get_ethosu_advisor_correctly_updates_context(
    tmp_path: Path,
):
    """Test that advisor configuration updates context when parameters None."""
    context = ExecutionContext(output_dir=tmp_path)

    target_profile = "tgt_profile"
    model = "model"

    advisor = configure_and_get_ethosu_advisor(
        context,
        target_profile,
        model,
    )

    assert isinstance(advisor, EthosUInferenceAdvisor)

    expected_params = _get_config_parameters(model, target_profile)
    assert context.config_parameters == expected_params


def test_configure_and_get_ethosu_advisor_passes_backends(tmp_path: Path) -> None:
    """Test that backends are forwarded into config parameters."""
    context = ExecutionContext(output_dir=tmp_path)
    target_profile = "tgt_profile"
    model = "model"
    backends = ["vela", "corstone-310"]

    configure_and_get_ethosu_advisor(
        context,
        target_profile,
        model,
        backends=backends,
    )

    assert context.config_parameters is not None
    advisor_params = context.config_parameters["ethos_u_inference_advisor"]
    assert advisor_params["backends"] == backends


def test_configure_and_get_ethosu_advisor_invalid_backends(tmp_path: Path) -> None:
    """Test that invalid backends format raises a ValueError."""
    context = ExecutionContext(output_dir=tmp_path)

    with pytest.raises(ValueError, match="Backends value has wrong format."):
        configure_and_get_ethosu_advisor(
            context,
            "tgt_profile",
            "model",
            backends="vela",
        )


@pytest.mark.parametrize(
    "category,filename,expected",
    [
        (AdviceCategory.OPTIMIZATION, "model.tflite", "optimization"),
        (AdviceCategory.COMPATIBILITY, "model.h5", "Input must"),
        (AdviceCategory.PERFORMANCE, "saved_model", "Input must"),
    ],
)
def test_removed_legacy_workflows_fail_explicitly(
    tmp_path, category, filename, expected
):
    """Removed workflows must fail before collecting data or invoking a backend."""
    model = tmp_path / filename
    if filename == "saved_model":
        model.mkdir()
        (model / "saved_model.pb").touch()
    else:
        model.touch()
    context = ExecutionContext(
        output_dir=tmp_path / "output", advice_category={category}
    )
    advisor = configure_and_get_ethosu_advisor(context, "ethos-u55-256", str(model))
    with pytest.raises(ConfigurationError, match=expected):
        advisor.get_collectors(context)
