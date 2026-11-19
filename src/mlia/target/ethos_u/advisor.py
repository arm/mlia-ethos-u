# SPDX-FileCopyrightText: Copyright 2022-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Ethos-U MLIA module."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, ClassVar, cast

from mlia.core.advisor import DefaultInferenceAdvisor, InferenceAdvisor
from mlia.core.common import AdviceCategory
from mlia.core.context import Context, ExecutionContext
from mlia.core.data_analysis import DataAnalyzer, PatternAnalyzer
from mlia.core.data_collection import DataCollector
from mlia.core.errors import ConfigurationError
from mlia.target.ethos_u.config import EthosUConfiguration
from mlia.target.ethos_u.data_collection import (
    EthosUOperatorCompatibility,
    EthosUPerformance,
)
from mlia.target.ethos_u.utils.model_format import is_pte_file
from mlia.target.registry import profile
from mlia.utils.types import is_list_of

logger = logging.getLogger(__name__)


class EthosUInferenceAdvisor(DefaultInferenceAdvisor):
    """Ethos-U Inference Advisor."""

    # Allow target-specific subclasses to swap in a specialized collector.
    performance_collector_cls: ClassVar[type[EthosUPerformance]] = EthosUPerformance

    @classmethod
    def name(cls) -> str:
        """Return name of the advisor."""
        return "ethos_u_inference_advisor"

    def get_collectors(self, context: Context) -> list[DataCollector]:
        """Return list of the data collectors."""
        if context.category_enabled(AdviceCategory.OPTIMIZATION):
            raise ConfigurationError("Ethos-U no longer supports model optimization")
        model = self.get_model(context)
        if model.suffix.lower() not in {
            ".tflite",
            ".pt2",
            ".pte",
            ".tosa",
            ".tosamlir",
        }:
            raise ConfigurationError(
                "Input must be a TFLite, TOSA, ExecuTorch .pte or PyTorch .pt2 file."
            )
        target_config = self._get_target_config(context)
        if target_config.compiler_options is not None:
            target_config.compiler_options.output_dir = context.output_dir
        backends = self._get_backends(context)
        if is_pte_file(model) and context.category_enabled(
            AdviceCategory.COMPATIBILITY
        ):
            raise ConfigurationError(
                "ExecuTorch .pte files currently support performance advice only."
            )
        collectors: list[DataCollector] = []
        if context.category_enabled(AdviceCategory.COMPATIBILITY):
            collectors.append(EthosUOperatorCompatibility(model, target_config))
        if context.category_enabled(AdviceCategory.PERFORMANCE):
            collectors.append(
                self.performance_collector_cls(model, target_config, backends)
            )
        return collectors

    def get_analyzers(self, context: Context) -> list[DataAnalyzer]:
        """Return list of workflow data analyzers."""
        return []

    def get_pattern_analyzers(self, context: Context) -> list[PatternAnalyzer]:
        """Return list of workflow pattern analyzers."""
        return []

    def _get_target_config(self, context: Context) -> EthosUConfiguration:
        """Get target configuration."""
        target_profile = self.get_target_profile(context)
        target_config = cast(EthosUConfiguration, profile(target_profile))
        if target_config.compiler_options is not None:
            target_config.compiler_options.output_dir = context.output_dir
        return target_config

    def _get_backends(self, context: Context) -> list[str] | None:
        """Get list of backends."""
        return self.get_parameter(
            self.name(),
            "backends",
            expected_type=list,
            expected=False,
            context=context,
        )


def configure_and_get_ethosu_advisor(
    context: ExecutionContext,
    target_profile: str | Path,
    model: str | Path,
    **extra_args: Any,
) -> InferenceAdvisor:
    """Create and configure Ethos-U advisor."""
    if context.config_parameters is None:
        context.config_parameters = _get_config_parameters(
            model, target_profile, **extra_args
        )

    return EthosUInferenceAdvisor()


def _get_config_parameters(
    model: str | Path,
    target_profile: str | Path,
    **extra_args: Any,
) -> dict[str, Any]:
    """Get configuration parameters for the advisor."""
    advisor_parameters: dict[str, Any] = {
        "ethos_u_inference_advisor": {
            "model": model,
            "target_profile": target_profile,
        },
    }

    # Specifying backends is optional (default is used)
    backends = extra_args.get("backends")
    if backends is not None:
        if not is_list_of(backends, str):
            raise ValueError("Backends value has wrong format.")

        advisor_parameters["ethos_u_inference_advisor"]["backends"] = backends

    return advisor_parameters
