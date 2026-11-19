# SPDX-FileCopyrightText: Copyright 2022-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Ethos-U performance result types and unavailable-performance errors."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from mlia.backend.vela.performance import LayerwisePerfInfo
from mlia.core.errors import ConfigurationError
from mlia.target.ethos_u.config import EthosUConfiguration


@dataclass
class NPUCycles:
    """NPU cycles metrics."""

    npu_active_cycles: int
    npu_idle_cycles: int
    npu_total_cycles: int
    npu_axi0_rd_data_beat_received: int
    npu_axi0_wr_data_beat_written: int
    npu_axi1_rd_data_beat_received: int
    npu_axi1_wr_data_beat_written: int | None = None


BYTES_PER_KILOBYTE = 1024


class MemorySizeType(Enum):
    """Memory size type enumeration."""

    BYTES = 0
    KILOBYTES = 1


@dataclass
class MemoryUsage:
    """Memory usage metrics."""

    sram_memory_area_size: int | float
    dram_memory_area_size: int | float
    on_chip_flash_memory_area_size: int | float
    off_chip_flash_memory_area_size: int | float
    memory_size_type: MemorySizeType = MemorySizeType.BYTES

    _default_columns = [
        "SRAM used",
        "DRAM used",
        "Unknown memory used",
        "On chip flash used",
        "Off chip flash used",
    ]


@dataclass
class PerformanceMetrics:
    """Performance metrics."""

    target_config: EthosUConfiguration
    npu_cycles: NPUCycles | None
    memory_usage: MemoryUsage | None
    layerwise_perf_info: LayerwisePerfInfo | None
    corstone_metrics: Any = None  # Backend PerformanceMetrics for standardized output
    corstone_error: NpuPerformanceUnavailableError | None = None

    def to_standardized_output(
        self,
        model_path: Path,
        backend_name: str | None = None,
        cli_arguments: list[str] | None = None,
        backend_config: dict[str, Any] | None = None,
    ) -> Any:  # Returns StandardizedOutput but avoid circular import
        """Convert to standardized output format.

        Args:
            model_path: Path to the model file
            backend_name: Name of the backend used (e.g., 'corstone-300')
            cli_arguments: Optional CLI arguments used for the run
            backend_config: Optional backend configuration parameters

        Returns:
            StandardizedOutput object or None if no corstone metrics available
        """
        if self.corstone_metrics is None:
            return None

        # Build target config dict from EthosUConfiguration
        target_config: dict[str, Any] = {
            "profile_name": self.target_config.profile_name,
            "target": self.target_config.target,
            "mac": self.target_config.mac,
        }

        # Use backend_name from stored metrics or parameter
        if backend_name is None:
            backend_name = "corstone-300"  # Default

        result_dict = self.corstone_metrics.to_standardized_output(
            model_path=model_path,
            backend_name=backend_name,
            target_config=target_config,
            cli_arguments=cli_arguments,
            backend_config=backend_config,
        )
        return result_dict


@dataclass
class CorstonePerformanceResult:
    """Canonical Corstone performance result."""

    standardized_output: dict[str, Any]


@dataclass
class VelaPerformanceResult:
    """Canonical Vela performance result."""

    standardized_output: dict[str, Any]


@dataclass
class CombinedPerformanceResult:
    """Canonical combined multi-backend performance result."""

    standardized_output: dict[str, Any]


class NpuPerformanceUnavailableError(ConfigurationError):
    """Raised when NPU estimation is unavailable because the compiled model has no NPU work."""

    def __init__(self, message: str, has_fp32: bool) -> None:
        """Store FP32 information for advice generation."""
        super().__init__(message)
        self.has_fp32 = has_fp32
