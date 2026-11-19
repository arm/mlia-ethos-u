# SPDX-FileCopyrightText: Copyright 2022-2024, 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Ethos-U advisor ownership and isolated collector configuration."""

from pathlib import Path
import json
from types import SimpleNamespace

import pytest
from mlia.core.common import AdviceCategory
from mlia.core.context import ExecutionContext
from mlia.core.errors import ConfigurationError
from mlia.target.ethos_u.advisor import (
    EthosUInferenceAdvisor,
    _get_config_parameters,
    configure_and_get_ethosu_advisor,
)
from mlia.target.ethos_u.data_collection import EthosURuntimeCollector
from mlia.target.ethos_u.execution import (
    validate_execution_profile,
)
from mlia.backend.vela.compat import Operators
from mlia.backend.vela.results import serialize_operators
from mlia.target.ethos_u.config import EthosUConfiguration


def test_advisor_metadata() -> None:
    """Test advisor metadata."""
    assert EthosUInferenceAdvisor.name() == "ethos_u_inference_advisor"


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
    "categories",
    [
        {AdviceCategory.COMPATIBILITY},
        {AdviceCategory.PERFORMANCE},
        {AdviceCategory.COMPATIBILITY, AdviceCategory.PERFORMANCE},
    ],
)
def test_advisor_collects_once_for_selected_categories(
    tmp_path, test_tflite_model, categories
):
    """A complete toolchain collection serves compatibility and performance."""
    context = ExecutionContext(output_dir=tmp_path, advice_category=categories)
    advisor = configure_and_get_ethosu_advisor(
        context, "ethos-u55-256", str(test_tflite_model), backends=["vela"]
    )
    collectors = advisor.get_collectors(context)
    assert len(collectors) == 1
    assert isinstance(collectors[0], EthosURuntimeCollector)
    assert collectors[0].model == test_tflite_model
    assert collectors[0].backends == ["vela"]


def test_legacy_optimization_rejected_before_execution():
    """Removed in-process optimization must fail explicitly before installation."""
    with pytest.raises(
        ConfigurationError, match="no longer supports model optimization"
    ):
        validate_execution_profile(
            SimpleNamespace(), "model.tflite", {AdviceCategory.OPTIMIZATION}
        )


def test_compatibility_retains_partial_tosa_diagnostics(tmp_path, monkeypatch):
    """Compatibility results survive a compiler failure without a forced retry."""
    model = tmp_path / "model.tosa"
    model.touch()
    evidence = Operators([], incomplete_reason="Compiler stopped early")

    def invoke(operation, payload):
        assert operation == "ethos-u/vela"
        if payload["compile"]:
            raise RuntimeError("Compilation retry discards partial diagnostics")
        return {
            "payload": {
                "version": "test",
                "compatibility": serialize_operators(evidence),
            }
        }

    monkeypatch.setattr("mlia.target.ethos_u.execution.invoke", invoke)
    collector = EthosURuntimeCollector(
        model, EthosUConfiguration.load_profile("ethos-u55-256"), ["vela"]
    )
    collector.set_context(
        ExecutionContext(
            output_dir=tmp_path, advice_category={AdviceCategory.COMPATIBILITY}
        )
    )
    result = collector.collect_data()
    assert "Compiler stopped early" in json.dumps(result.standardized_output)


@pytest.mark.parametrize(
    "target, backend",
    [("ethos-u55-256", "corstone-300"), ("ethos-u85-256", "corstone-320")],
)
@pytest.mark.parametrize("backends", [None, []])
def test_direct_advisor_uses_pte_default(tmp_path, target, backend, backends):
    """Direct advisor construction follows the same model defaults as core."""
    model = tmp_path / "model.pte"
    model.touch()
    context = ExecutionContext(
        output_dir=tmp_path, advice_category={AdviceCategory.PERFORMANCE}
    )
    advisor = configure_and_get_ethosu_advisor(
        context, target, str(model), backends=backends
    )
    assert advisor.get_collectors(context)[0].backends == (
        [backend] if backends is None else backends
    )


@pytest.mark.parametrize(
    "category, operations, target",
    [
        (
            AdviceCategory.COMPATIBILITY,
            {"alternative/to-tosa": "model/1", "ethos-u/vela": "ethos-u/1"},
            "ethos-u85",
        ),
        (
            AdviceCategory.PERFORMANCE,
            {"alternative/to-pte": "model/1", "ethos-u/corstone-300": "ethos-u/1"},
            "ethos-u55",
        ),
    ],
)
def test_pt2_requires_only_operations_used_by_category(
    category, operations, target, monkeypatch
):
    """Compatibility needs no simulator app; direct PTE simulation needs no Vela."""
    from mlia.runtime.transformer import RuntimeTransformer
    from mlia.utils.registry import Registry

    config = EthosUConfiguration.load_profile(f"{target}-256")
    pte_options = {
        "executorch_target_config": {
            "target": config.target,
            "mac": config.mac,
            "system_config": config.compiler_options.system_config,
            "memory_mode": config.compiler_options.memory_mode,
        }
    }

    class Converter:
        def __init__(self, output):
            self.output = output

        def supports(self, model, target_format, options):
            return (
                model.suffix == ".pt2"
                and target_format == self.output
                and (options == (pte_options if target_format == "pte" else {}))
            )

        def __call__(self, *args, **kwargs):
            pytest.fail("Validation must not execute a converter")

    converters = Registry()
    for output in ("tosa", "pte"):
        converters.register(
            output, RuntimeTransformer(Converter(output), f"alternative/to-{output}")
        )
    monkeypatch.setattr("mlia.transformers.registry.transformer_registry", converters)
    definition = SimpleNamespace(
        data={
            "operations": {
                op: {"result_schema": schema} for op, schema in operations.items()
            }
        }
    )
    profile = SimpleNamespace(
        data={
            "id": "test/ethos-u",
            "backend": "corstone-300",
            "stages": {op: {} for op in operations},
        },
        stages={op: (op, definition) for op in operations},
    )
    validate_execution_profile(profile, "model.pt2", {category}, config, target=target)


def test_tosa_compatibility_ignores_selected_simulator():
    """Selecting a simulator must not prevent a Vela-only compatibility check."""
    definition = SimpleNamespace(
        data={"operations": {"ethos-u/vela": {"result_schema": "ethos-u/1"}}}
    )
    profile = SimpleNamespace(
        data={"backend": "corstone-300"},
        stages={"compile": ("ethos-u/vela", definition)},
    )
    validate_execution_profile(profile, "model.tosa", {AdviceCategory.COMPATIBILITY})


@pytest.mark.parametrize(
    "backend,target", [("corstone-320", "ethos-u55"), ("corstone-300", "ethos-u85")]
)
def test_tflite_profile_rejects_incompatible_simulator(backend, target):
    """Reject an explicit simulator pairing before installing or executing tools."""
    operations = {
        "ethos-u/vela": {"result_schema": "ethos-u/1"},
        f"ethos-u/{backend}": {"result_schema": "ethos-u/1"},
    }
    definition = SimpleNamespace(data={"operations": operations})
    profile = SimpleNamespace(
        data={"backend": backend}, stages={op: (op, definition) for op in operations}
    )
    with pytest.raises(
        ConfigurationError, match=f"backend '{backend}'.*target '{target}'"
    ):
        validate_execution_profile(
            profile, "model.tflite", {AdviceCategory.PERFORMANCE}, target=target
        )
