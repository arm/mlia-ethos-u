# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Canonical output builders for Ethos-U target-owned fallback results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlia
import mlia.core.output_schema as schema
from mlia.backend.corstone import is_corstone_backend
from mlia.core.errors import ConfigurationError
from mlia.target.ethos_u.advice_generation import EthosUAdviceProducer
from mlia.target.ethos_u.config import EthosUConfiguration
from mlia.target.ethos_u.performance import NpuPerformanceUnavailableError
from mlia.utils.filesystem import sha256


def build_corstone_performance_error_output(
    model_path: Path,
    target_config: EthosUConfiguration,
    backend_name: str,
    backend_configuration: dict[str, Any],
    error: NpuPerformanceUnavailableError,
    cli_arguments: list[str],
) -> dict[str, Any]:
    """Build a Corstone performance result when no operations map to the NPU."""
    advice_producer = EthosUAdviceProducer()
    advice_producer.produce_advice(error)
    return _standardized_output(
        model_path,
        target_config,
        backends=[
            schema.Backend(
                id=backend_name,
                name=backend_name.replace("-", " ").title(),
                version="unknown",
                configuration=backend_configuration,
            )
        ],
        results=[
            schema.Result(
                kind=schema.ResultKind.PERFORMANCE,
                status=schema.ResultStatus.INCOMPATIBLE,
                producer=backend_name,
                errors=[str(error)],
                advice=[advice.to_schema() for advice in advice_producer.advice],
            )
        ],
        cli_arguments=cli_arguments,
    )


def validate_performance_backends(
    backends: list[str] | None,
) -> list[str]:
    """Return unique backends after validating performance data ownership."""
    performance_backends = list(
        dict.fromkeys(["vela"] if backends is None else backends)
    )
    if not performance_backends:
        raise ConfigurationError("No performance backends were configured.")
    corstone_backends = [
        backend for backend in performance_backends if is_corstone_backend(backend)
    ]
    if len(corstone_backends) > 1:
        requested = ", ".join(corstone_backends)
        raise ConfigurationError(
            "Performance collection supports at most one Corstone backend; "
            f"requested: {requested}."
        )
    return performance_backends


def _standardized_output(
    model_path: Path,
    target_config: EthosUConfiguration,
    *,
    backends: list[schema.Backend],
    results: list[schema.Result],
    cli_arguments: list[str],
) -> dict[str, Any]:
    """Build the shared canonical output envelope."""
    return schema.StandardizedOutput(
        schema_version=schema.SCHEMA_VERSION,
        run_id=schema.StandardizedOutput.create_run_id(),
        timestamp=schema.StandardizedOutput.create_timestamp(),
        tool=schema.Tool(name="mlia", version=mlia.__version__),
        target=_target_metadata(target_config),
        model=model_metadata(model_path),
        context=schema.Context(cli_arguments=cli_arguments),
        backends=backends,
        results=results,
    ).to_dict()


def _target_metadata(target_config: EthosUConfiguration) -> schema.Target:
    """Return canonical Ethos-U target metadata."""
    configuration = {
        "target": target_config.target,
        "mac": target_config.mac,
    }
    return schema.Target(
        profile_name=target_config.profile_name,
        target_type="npu",
        components=[
            schema.Component(
                type=schema.ComponentType.NPU,
                family=target_config.target,
                variant=str(target_config.mac),
            )
        ],
        configuration=configuration,
    )


def model_metadata(model_path: Path) -> schema.Model:
    """Return the model file's format, content hash and size."""
    return schema.Model(
        name=model_path.name,
        format=model_path.suffix.lstrip(".").lower() or "unknown",
        hash=sha256(model_path),
        size_bytes=model_path.stat().st_size,
    )
