# SPDX-FileCopyrightText: Copyright 2022-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the data collection module for Ethos-U."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from mlia.backend.corstone.performance import (
    CorstoneModelPerformanceMetrics,
    CorstonePerformanceMetrics as CorstonePerf,
)
from mlia.backend.errors import BackendUnavailableError
from mlia.backend.vela.compat import Operators, VelaCompatibilityResult
from mlia.backend.vela.performance import LayerwisePerfInfo
from mlia.backend.vela.performance import PerformanceMetrics as VelaPerf
from mlia.core.common import AdviceCategory
from mlia.core.context import Context, ExecutionContext
from mlia.core.data_collection import DataCollector
from mlia.core.output_validation import validate_standardized_output
from mlia.core.errors import ConfigurationError
from mlia.target.ethos_u.config import EthosUConfiguration
from mlia.target.ethos_u.data_collection import (
    EthosUOperatorCompatibility,
    EthosUPerformance,
)
from mlia.target.ethos_u.performance import (
    CombinedPerformanceResult,
    CorstonePerformanceResult,
    MemoryUsage,
    NPUCycles,
    NpuPerformanceUnavailableError,
    PerformanceMetrics,
    VelaPerformanceResult,
)


@pytest.mark.parametrize(
    "collector, expected_name",
    [
        (
            EthosUOperatorCompatibility,
            "ethos_u_operator_compatibility",
        ),
        (
            EthosUPerformance,
            "ethos_u_performance",
        ),
    ],
)
def test_collectors_metadata(
    collector: DataCollector,
    expected_name: str,
) -> None:
    """Test collectors metadata."""
    assert collector.name() == expected_name


def mock_corstone_backend_configuration(
    monkeypatch: pytest.MonkeyPatch, profile: str = "default"
) -> MagicMock:
    """Mock the effective Corstone backend configuration."""
    backend_repository = MagicMock()
    backend_repository.get_backend_settings.return_value = (
        Path("backend"),
        {"profile": profile},
    )
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.get_backend_repository",
        MagicMock(return_value=backend_repository),
    )
    return backend_repository


def test_operator_compatibility_collector(
    sample_context: Context, test_tflite_model: Path
) -> None:
    """Test operator compatibility data collector."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")

    collector = EthosUOperatorCompatibility(test_tflite_model, target)
    collector.set_context(sample_context)

    try:
        result = collector.collect_data()
        assert isinstance(result, VelaCompatibilityResult)
        validate_standardized_output(result.standardized_output)
        assert set(vars(result)) == {"standardized_output"}
    except BackendUnavailableError:
        # If Vela is not available, the test should pass (expected behavior)
        pytest.skip("Vela backend not available, skipping operator compatibility test")


def test_performance_collector(
    monkeypatch: pytest.MonkeyPatch, sample_context: Context, test_tflite_model: Path
) -> None:
    """Test performance data collector."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")

    mock_performance_estimation(monkeypatch, target)

    collector = EthosUPerformance(test_tflite_model, target)
    collector.set_context(sample_context)

    result = collector.collect_data()

    assert isinstance(result, VelaPerformanceResult)
    assert set(vars(result)) == {"standardized_output"}
    validate_standardized_output(result.standardized_output)


def test_performance_collector_with_vela(
    monkeypatch: pytest.MonkeyPatch, sample_context: Context, test_tflite_model: Path
) -> None:
    """Test performance data collector with Vela backend."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")

    mock_performance_estimation_with_vela(monkeypatch, target)
    attach_advice = MagicMock()
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.attach_result_advice", attach_advice
    )

    collector = EthosUPerformance(test_tflite_model, target, backends=["vela"])
    collector.set_context(sample_context)

    result = collector.collect_data()
    # With only Vela backend, collector returns VelaPerformanceResult
    assert isinstance(result, VelaPerformanceResult)
    assert set(vars(result)) == {"standardized_output"}
    assert isinstance(result.standardized_output, dict)
    attach_advice.assert_called_once_with(
        result.standardized_output, result, sample_context
    )


def test_performance_collector_with_corstone(
    monkeypatch: pytest.MonkeyPatch, sample_context: Context, test_tflite_model: Path
) -> None:
    """Test performance data collector with Corstone backend."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")

    serializer = mock_performance_estimation_with_corstone(
        monkeypatch, target, profile="AVH"
    )

    collector = EthosUPerformance(test_tflite_model, target, backends=["corstone-310"])
    collector.set_context(sample_context)

    result = collector.collect_data()
    # With only Corstone backend, collector returns CorstonePerformanceResult
    assert isinstance(result, CorstonePerformanceResult)
    assert set(vars(result)) == {"standardized_output"}
    assert isinstance(result.standardized_output, dict)
    assert serializer.call_args.kwargs["backend_config"] == {
        "fvp": "corstone-310",
        "target": "ethos-u55",
        "mac": 256,
        "profile": "AVH",
    }


def test_performance_collector_with_both_backends(
    monkeypatch: pytest.MonkeyPatch, sample_context: Context, test_tflite_model: Path
) -> None:
    """Test performance data collector with both Vela and Corstone backends."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")

    mock_performance_estimation_with_both(monkeypatch, target)

    collector = EthosUPerformance(
        test_tflite_model, target, backends=["vela", "corstone-310"]
    )
    collector.set_context(sample_context)

    result = collector.collect_data()
    # With both backends, collector returns CombinedPerformanceResult
    assert isinstance(result, CombinedPerformanceResult)
    assert set(vars(result)) == {"standardized_output"}
    assert isinstance(result.standardized_output, dict)
    # Check that both backends are present
    assert len(result.standardized_output["backends"]) == 2
    # Check that both results are present
    assert len(result.standardized_output["results"]) == 2


@pytest.mark.parametrize("has_fp32", [True, False], ids=["fp32", "integer"])
@pytest.mark.parametrize(
    "backends",
    [["corstone-300"], ["vela", "corstone-300"]],
    ids=["corstone", "vela-and-corstone"],
)
def test_performance_collector_reports_npu_error_and_advice(
    monkeypatch: pytest.MonkeyPatch,
    sample_context: ExecutionContext,
    test_tflite_model: Path,
    has_fp32: bool,
    backends: list[str],
) -> None:
    """Preserve Corstone errors and advice alongside available Vela results."""
    target = EthosUConfiguration.load_profile("ethos-u55-128")
    mock_corstone_backend_configuration(monkeypatch)
    if "vela" in backends:
        vela_metrics = VelaPerf(
            npu_cycles=3,
            sram_access_cycles=1,
            dram_access_cycles=2,
            on_chip_flash_access_cycles=3,
            off_chip_flash_access_cycles=4,
            total_cycles=4,
            batch_inference_time=1.0,
            inferences_per_second=1000.0,
            batch_size=1,
            sram_memory_area_size=1,
            dram_memory_area_size=2,
            on_chip_flash_memory_area_size=3,
            off_chip_flash_memory_area_size=4,
            layerwise_performance_info=LayerwisePerfInfo(layerwise_info=[]),
        )
        monkeypatch.setattr(
            "mlia.target.ethos_u.performance.vela_perf.estimate_performance",
            MagicMock(return_value=vela_metrics),
        )
    error = NpuPerformanceUnavailableError(
        "Cannot estimate NPU performance: no operations were mapped to Ethos-U.",
        has_fp32,
    )
    monkeypatch.setattr(
        "mlia.target.ethos_u.performance.CorstonePerformanceEstimator.estimate",
        MagicMock(side_effect=error),
    )
    sample_context.advice_category = {AdviceCategory.PERFORMANCE}
    collector = EthosUPerformance(test_tflite_model, target, backends=backends)
    collector.set_context(sample_context)

    collected = collector.collect_data()
    output = collected.standardized_output

    validate_standardized_output(output)
    results = {result["producer"]: result for result in output["results"]}
    if "vela" in backends:
        vela = results["vela"]
        assert vela["status"] == "ok"
        metrics = {metric["name"]: metric for metric in vela["metrics"]}
        assert metrics["total_cycles"]["value"] == 4

    corstone = results["corstone-300"]
    assert corstone["status"] == "incompatible"
    assert corstone["errors"] == [str(error)]
    assert "metrics" not in corstone
    [advice] = corstone["advice"]
    assert (advice["category"], advice["severity"]) == ("compatibility", "warning")
    assert "--compatibility" in advice["message"]
    assert ("FP32" in advice["message"]) is has_fp32


def test_performance_collector_rejects_multiple_corstone_backends(
    monkeypatch: pytest.MonkeyPatch,
    sample_context: Context,
    test_tflite_model: Path,
) -> None:
    """Reject configurations the single Corstone metrics slot cannot represent."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")
    estimator = MagicMock()
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.EthosUPerformanceEstimator", estimator
    )
    collector = EthosUPerformance(
        test_tflite_model,
        target,
        backends=["corstone-300", "corstone-310"],
    )
    collector.set_context(sample_context)

    with pytest.raises(
        ConfigurationError,
        match="at most one Corstone backend.*corstone-300, corstone-310",
    ):
        collector.collect_data()

    estimator.assert_not_called()


@pytest.mark.parametrize(
    ("backends", "error"),
    [
        (["vela"], "Vela performance metrics were not produced"),
        (["corstone-310"], "corstone-310 performance metrics were not produced"),
    ],
)
def test_performance_collector_requires_backend_metrics(
    monkeypatch: pytest.MonkeyPatch,
    sample_context: Context,
    test_tflite_model: Path,
    backends: list[str],
    error: str,
) -> None:
    """Requested backends must provide their native metrics."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")
    metrics = PerformanceMetrics(
        target,
        NPUCycles(1, 2, 3, 4, 5, 6),
        MemoryUsage(1, 2, 3, 4),
        LayerwisePerfInfo(layerwise_info=[]),
    )

    class MockEstimator:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def estimate(self, _model: object) -> PerformanceMetrics:
            return metrics

    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.EthosUPerformanceEstimator",
        MockEstimator,
    )
    collector = EthosUPerformance(test_tflite_model, target, backends=backends)
    collector.set_context(sample_context)

    with pytest.raises(ConfigurationError, match=error):
        collector.collect_data()


def test_vela_serializer_failure_propagates(
    monkeypatch: pytest.MonkeyPatch,
    sample_context: Context,
    test_tflite_model: Path,
) -> None:
    """Vela serialization errors must not fall back to target-level metrics."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")
    estimator = MagicMock()
    estimator.estimate.return_value = PerformanceMetrics(
        target,
        NPUCycles(1, 2, 3, 4, 5, 6),
        MemoryUsage(1, 2, 3, 4),
        LayerwisePerfInfo(layerwise_info=[]),
    )
    estimator.vela_perf_metrics.to_standardized_output.side_effect = RuntimeError(
        "Vela serialization failed"
    )
    estimator.vela_compiler_options = None
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.EthosUPerformanceEstimator",
        MagicMock(return_value=estimator),
    )
    collector = EthosUPerformance(test_tflite_model, target, backends=["vela"])
    collector.set_context(sample_context)

    with pytest.raises(RuntimeError, match="Vela serialization failed"):
        collector.collect_data()


def test_corstone_serializer_failure_propagates(
    monkeypatch: pytest.MonkeyPatch,
    sample_context: Context,
    test_tflite_model: Path,
) -> None:
    """Corstone serialization errors must not fabricate canonical output."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")
    metrics = PerformanceMetrics(
        target,
        NPUCycles(1, 2, 3, 4, 5, 6),
        MemoryUsage(1, 2, 3, 4),
        LayerwisePerfInfo(layerwise_info=[]),
        corstone_metrics=MagicMock(spec=CorstonePerf),
    )
    metrics.to_standardized_output = MagicMock(
        side_effect=RuntimeError("Corstone serialization failed")
    )
    estimator = MagicMock()
    estimator.estimate.return_value = metrics
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.EthosUPerformanceEstimator",
        MagicMock(return_value=estimator),
    )
    mock_corstone_backend_configuration(monkeypatch)
    collector = EthosUPerformance(test_tflite_model, target, backends=["corstone-310"])
    collector.set_context(sample_context)

    with pytest.raises(RuntimeError, match="Corstone serialization failed"):
        collector.collect_data()


def mock_performance_estimation(
    monkeypatch: pytest.MonkeyPatch, target: EthosUConfiguration
) -> None:
    """Mock performance estimation with native Vela output."""
    metrics = PerformanceMetrics(
        target,
        NPUCycles(1, 2, 3, 4, 5, 6),
        MemoryUsage(1, 2, 3, 4),
        LayerwisePerfInfo(layerwise_info=[]),
    )
    vela_metrics = VelaPerf(
        npu_cycles=3,
        sram_access_cycles=1,
        dram_access_cycles=2,
        on_chip_flash_access_cycles=3,
        off_chip_flash_access_cycles=4,
        total_cycles=4,
        batch_inference_time=1.0,
        inferences_per_second=1000.0,
        batch_size=1,
        sram_memory_area_size=1,
        dram_memory_area_size=2,
        on_chip_flash_memory_area_size=3,
        off_chip_flash_memory_area_size=4,
        layerwise_performance_info=LayerwisePerfInfo(layerwise_info=[]),
    )
    estimator = MagicMock()
    estimator.estimate.return_value = metrics
    estimator.vela_perf_metrics = vela_metrics
    estimator.vela_compiler_options = None
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.EthosUPerformanceEstimator",
        MagicMock(return_value=estimator),
    )


def mock_performance_estimation_with_vela(
    monkeypatch: pytest.MonkeyPatch, target: EthosUConfiguration
) -> None:
    """Mock performance estimation with Vela metrics."""
    metrics = PerformanceMetrics(
        target,
        NPUCycles(1, 2, 3, 4, 5, 6),
        MemoryUsage(1, 2, 3, 4),
        LayerwisePerfInfo(layerwise_info=[]),
    )

    mock_estimator = MagicMock()
    mock_estimator.estimate.return_value = metrics
    mock_estimator.vela_perf_metrics = MagicMock(spec=VelaPerf)
    mock_estimator.vela_perf_metrics.to_standardized_output.return_value = {
        "schema_version": "1.0.0",
        "backends": [{"id": "vela"}],
        "results": [{"kind": "performance"}],
    }
    mock_estimator.vela_compiler_options = None

    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.EthosUPerformanceEstimator",
        MagicMock(return_value=mock_estimator),
    )


def mock_performance_estimation_with_corstone(
    monkeypatch: pytest.MonkeyPatch,
    target: EthosUConfiguration,
    profile: str = "default",
) -> MagicMock:
    """Mock performance estimation with Corstone metrics."""
    mock_corstone_backend_configuration(monkeypatch, profile)
    metrics = PerformanceMetrics(
        target,
        NPUCycles(1, 2, 3, 4, 5, 6),
        MemoryUsage(1, 2, 3, 4),
        LayerwisePerfInfo(layerwise_info=[]),
    )
    metrics.corstone_metrics = MagicMock(spec=CorstonePerf)
    serializer = MagicMock(
        return_value={
            "schema_version": "1.0.0",
            "backends": [{"id": "corstone-310"}],
            "results": [{"kind": "performance"}],
        }
    )
    setattr(metrics, "to_standardized_output", serializer)

    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.EthosUPerformanceEstimator.estimate",
        MagicMock(return_value=metrics),
    )
    return serializer


def mock_performance_estimation_with_both(
    monkeypatch: pytest.MonkeyPatch, target: EthosUConfiguration
) -> None:
    """Mock performance estimation with both Vela and Corstone metrics."""
    mock_corstone_backend_configuration(monkeypatch)
    metrics = PerformanceMetrics(
        target,
        NPUCycles(1, 2, 3, 4, 5, 6),
        MemoryUsage(1, 2, 3, 4),
        LayerwisePerfInfo(layerwise_info=[]),
    )
    metrics.corstone_metrics = MagicMock(spec=CorstonePerf)
    setattr(
        metrics,
        "to_standardized_output",
        MagicMock(
            return_value={
                "schema_version": "1.0.0",
                "backends": [{"id": "corstone-310"}],
                "results": [{"kind": "performance", "producer": "corstone-310"}],
            }
        ),
    )

    mock_estimator = MagicMock()
    mock_estimator.estimate.return_value = metrics
    mock_estimator.vela_perf_metrics = MagicMock(spec=VelaPerf)
    mock_estimator.vela_perf_metrics.to_standardized_output.return_value = {
        "schema_version": "1.0.0",
        "backends": [{"id": "vela"}],
        "results": [{"kind": "performance", "producer": "vela"}],
    }
    mock_estimator.vela_compiler_options = None

    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.EthosUPerformanceEstimator",
        MagicMock(return_value=mock_estimator),
    )


def test_operator_compatibility_pytorch_model(
    monkeypatch: pytest.MonkeyPatch, sample_context: Context, tmp_path: Path
) -> None:
    """Test operator compatibility with PyTorch model."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")

    pytorch_model = tmp_path / "model.pt2"
    pytorch_model.write_text("mock pytorch model")

    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.is_pytorch_file",
        MagicMock(return_value=True),
    )

    operators = MagicMock(spec=Operators)
    operators.to_standardized_output.return_value = {}
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.supported_operators",
        MagicMock(return_value=operators),
    )

    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.attach_result_advice",
        MagicMock(),
    )

    collector = EthosUOperatorCompatibility(pytorch_model, target)
    collector.set_context(sample_context)

    result = collector.collect_data()
    assert isinstance(result, VelaCompatibilityResult)


def test_operator_compatibility_tosa_model(
    monkeypatch: pytest.MonkeyPatch, sample_context: Context, tmp_path: Path
) -> None:
    """Test operator compatibility with TOSA model."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")

    tosa_model = tmp_path / "model.tosa"
    tosa_model.write_text("mock tosa model")

    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.is_pytorch_file",
        MagicMock(return_value=False),
    )
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.is_tosa_file",
        MagicMock(return_value=True),
    )

    operators = MagicMock(spec=Operators)
    operators.to_standardized_output.return_value = {}
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.supported_operators",
        MagicMock(return_value=operators),
    )

    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.attach_result_advice",
        MagicMock(),
    )

    collector = EthosUOperatorCompatibility(tosa_model, target)
    collector.set_context(sample_context)

    result = collector.collect_data()
    assert isinstance(result, VelaCompatibilityResult)


def test_operator_compatibility_pte_model_is_not_supported(
    sample_context: Context, tmp_path: Path
) -> None:
    """Test operator compatibility rejects ExecuTorch models."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")

    pte_model = tmp_path / "model.pte"
    pte_model.write_text("mock executorch model")

    collector = EthosUOperatorCompatibility(pte_model, target)
    collector.set_context(sample_context)

    with pytest.raises(ConfigurationError, match="ExecuTorch .pte"):
        collector.collect_data()


def test_performance_collector_pytorch_model(
    monkeypatch: pytest.MonkeyPatch, sample_context: Context, tmp_path: Path
) -> None:
    """Test performance collector with PyTorch model."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")

    pytorch_model = tmp_path / "model.pt2"
    pytorch_model.write_text("mock pytorch model")

    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.is_pytorch_file",
        MagicMock(return_value=True),
    )
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.is_tosa_file",
        MagicMock(return_value=False),
    )
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.is_tflite_model",
        MagicMock(return_value=False),
    )

    mock_performance_estimation(monkeypatch, target)

    collector = EthosUPerformance(pytorch_model, target)
    collector.set_context(sample_context)

    result = collector.collect_data()
    assert isinstance(result, VelaPerformanceResult)
    validate_standardized_output(result.standardized_output)


def test_performance_collector_pte_rejects_unsupported_default_target(
    sample_context: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test ExecuTorch performance rejects targets without a default runner."""
    target = EthosUConfiguration.load_profile("ethos-u65-256")
    pte_model = tmp_path / "model.pte"
    pte_model.write_text("mock executorch model")

    collector = EthosUPerformance(pte_model, target)
    collector.set_context(sample_context)

    with pytest.raises(ConfigurationError, match="not supported for target"):
        collector.collect_data()

    transform = MagicMock(side_effect=AssertionError("Conversion must not start"))
    monkeypatch.setattr("mlia.target.ethos_u.performance.transform_model", transform)
    for suffix in (".pte", ".pt2"):
        model = pte_model.with_suffix(suffix)
        model.touch()
        collector = EthosUPerformance(model, target, backends=["corstone-310"])
        collector.set_context(sample_context)
        with pytest.raises(ConfigurationError, match="not supported for target"):
            collector.collect_data()
    transform.assert_not_called()


def test_performance_collector_pytorch_with_corstone_backend(
    monkeypatch: pytest.MonkeyPatch, sample_context: Context, tmp_path: Path
) -> None:
    """Test PyTorch performance can be requested on Corstone directly."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")

    pytorch_model = tmp_path / "model.pt2"
    pytorch_model.write_text("mock pytorch model")

    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.is_pytorch_file",
        MagicMock(return_value=True),
    )
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.is_tosa_file",
        MagicMock(return_value=False),
    )
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.is_tflite_model",
        MagicMock(return_value=False),
    )

    metrics = PerformanceMetrics(
        target,
        NPUCycles(1, 2, 3, 4, 5, 6),
        MemoryUsage(1, 2, 3, 4),
        LayerwisePerfInfo(layerwise_info=[]),
    )
    metrics.corstone_metrics = CorstonePerf(
        CorstoneModelPerformanceMetrics(1, 2, 3, 4, 5, 6)
    )
    captured_backends: list[str] | None = None

    class MockEstimator:
        def __init__(
            self,
            context: Context,
            target_config: EthosUConfiguration,
            backends: list[str],
        ) -> None:
            nonlocal captured_backends
            captured_backends = backends

        def estimate(self, model: Path) -> PerformanceMetrics:
            return metrics

    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.EthosUPerformanceEstimator",
        MockEstimator,
    )
    mock_corstone_backend_configuration(monkeypatch)

    collector = EthosUPerformance(pytorch_model, target, backends=["corstone-300"])
    collector.set_context(sample_context)

    result = collector.collect_data()

    assert isinstance(result, CorstonePerformanceResult)
    validate_standardized_output(result.standardized_output)
    assert captured_backends == ["corstone-300"]


def test_performance_collector_tosa_model(
    monkeypatch: pytest.MonkeyPatch, sample_context: Context, tmp_path: Path
) -> None:
    """Test performance collector with TOSA model."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")

    tosa_model = tmp_path / "model.tosa"
    tosa_model.write_text("mock tosa model")

    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.is_pytorch_file",
        MagicMock(return_value=False),
    )
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.is_tosa_file",
        MagicMock(return_value=True),
    )
    monkeypatch.setattr(
        "mlia.target.ethos_u.data_collection.is_tflite_model",
        MagicMock(return_value=False),
    )

    mock_performance_estimation(monkeypatch, target)

    collector = EthosUPerformance(tosa_model, target)
    collector.set_context(sample_context)

    result = collector.collect_data()
    assert isinstance(result, VelaPerformanceResult)
    validate_standardized_output(result.standardized_output)


def test_performance_collector_tosa_model_rejects_corstone_backend(
    sample_context: Context, tmp_path: Path
) -> None:
    """Test TOSA performance rejects Corstone backends."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")

    tosa_model = tmp_path / "model.tosa"
    tosa_model.write_text("mock tosa model")

    collector = EthosUPerformance(tosa_model, target, backends=["corstone-300"])
    collector.set_context(sample_context)

    with pytest.raises(
        ConfigurationError,
        match="TOSA performance estimation is only supported with the Vela backend",
    ):
        collector.collect_data()


def test_performance_collector_invalid_model_format(
    sample_context: Context, tmp_path: Path
) -> None:
    """Test performance collector with invalid model format."""
    target = EthosUConfiguration.load_profile("ethos-u55-256")

    invalid_model = tmp_path / "model.txt"
    invalid_model.write_text("not a model")

    collector = EthosUPerformance(invalid_model, target)
    collector.set_context(sample_context)

    with pytest.raises(ConfigurationError, match="Input must be a TFLite"):
        collector.collect_data()
