# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Interpret runtime evidence and construct Ethos-U results with target advice."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import mlia
import mlia.core.output_schema as schema
from mlia.backend.corstone import is_corstone_backend
from mlia.core.errors import ConfigurationError
from mlia.core.common import AdviceCategory
from mlia.core.context import Context
from mlia.backend.corstone.performance import GenericInferenceOutputParser
from mlia.backend.vela.results import deserialize_operators
from mlia.backend.vela.compiler import parse_summary_csv_file
from mlia.backend.vela.performance import (
    _performance_metrics as vela_performance_metrics,
    layer_metrics,
    parse_layerwise_perf_csv,
)
from mlia.target.ethos_u.execution import EthosUCollectedData, result_artifact
from mlia.target.ethos_u.result_advice import attach_result_advice
from mlia.target.ethos_u.advice_generation import EthosUAdviceProducer
from mlia.target.ethos_u.config import EthosUConfiguration
from mlia.target.ethos_u.performance import (
    VelaPerformanceResult,
    CorstonePerformanceResult,
    NpuPerformanceUnavailableError,
)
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


def _vela_backend_configuration(compiler_options: Any) -> dict[str, Any]:
    """Extract the effective Vela compiler configuration."""
    return {
        "system_config": compiler_options.system_config,
        "memory_mode": compiler_options.memory_mode,
        "accelerator_config": str(compiler_options.accelerator_config)
        if compiler_options.accelerator_config
        else None,
        "max_block_dependency": compiler_options.max_block_dependency,
        "tensor_allocator": compiler_options.tensor_allocator,
        "optimization_strategy": compiler_options.optimization_strategy,
    }


class EthosUOutputBuilder:
    """Turn collected worker evidence into complete, independently advised results."""

    def __init__(self, model: Path, cfg: EthosUConfiguration, context: Context) -> None:
        """Use the original model and target settings for report metadata and advice."""
        self.model = model
        self.cfg = cfg
        self.context = context

    def build(self, data: EthosUCollectedData, backends: list[str]) -> dict[str, Any]:
        """Parse requested results, attach their advice and combine them for reporting."""
        compatibility = self.context.category_enabled(AdviceCategory.COMPATIBILITY)
        performance = self.context.category_enabled(AdviceCategory.PERFORMANCE)
        target = {
            "target": self.cfg.target,
            "mac": self.cfg.mac,
            "profile_name": self.cfg.profile_name,
        }
        cli_args = [Path(sys.argv[0]).name] + sys.argv[1:] if sys.argv else []
        outputs = []
        if compatibility or (performance and "vela" in backends):
            if data.vela is None:
                raise ConfigurationError("Vela runtime omitted its result")
            if compatibility:
                outputs.append(self._compatibility_output(data.vela, target, cli_args))
            if performance and "vela" in backends:
                outputs.append(
                    self._vela_performance_output(data.vela, target, cli_args)
                )
        corstone = next((b for b in backends if b.startswith("corstone-")), None)
        if performance and corstone:
            outputs.append(
                self._corstone_output(
                    corstone, data.vela, data.corstone, target, cli_args
                )
            )
        if not outputs:
            raise ConfigurationError("No Ethos-U analysis was requested")
        combined = dict(outputs[0])
        combined["model"] = model_metadata(self.model).to_dict()
        combined["backends"] = list(
            {b["id"]: b for output in outputs for b in output["backends"]}.values()
        )
        combined["results"] = [
            result for output in outputs for result in output["results"]
        ]
        return combined

    def _compatibility_output(
        self, collected: dict[str, Any], target: dict[str, Any], cli_args: list[str]
    ) -> Any:
        """Turn operator diagnostics into compatibility results and advice."""
        facts = collected["payload"]
        operators = deserialize_operators(facts["compatibility"])
        output = operators.to_standardized_output(
            model_path=self.model,
            target_config=target,
            backend_config=_vela_backend_configuration(self.cfg.compiler_options),
            backend_version=facts["version"],
            cli_arguments=cli_args,
        )
        attach_result_advice(output, operators, self.context)
        return output

    def _vela_performance_output(
        self, collected: dict[str, Any], target: dict[str, Any], cli_args: list[str]
    ) -> Any:
        """Interpret Vela's per-layer and summary measurements."""
        facts = collected["payload"]
        metrics = vela_performance_metrics(
            parse_layerwise_perf_csv(
                result_artifact(collected, "layers"),
                layer_metrics,
                debug_db_path=result_artifact(collected, "debug"),
            ),
            parse_summary_csv_file(result_artifact(collected, "summary")),
        )
        output = metrics.to_standardized_output(
            model_path=self.model,
            target_config=target,
            backend_config=_vela_backend_configuration(self.cfg.compiler_options),
            backend_version=facts["version"],
            cli_arguments=cli_args,
            source_provenance=facts["source_provenance"],
        )
        attach_result_advice(output, VelaPerformanceResult(output), self.context)
        return output

    def _corstone_output(
        self,
        corstone: str,
        collected: dict[str, Any] | None,
        result: dict[str, Any] | None,
        target: dict[str, Any],
        cli_args: list[str],
    ) -> Any:
        """Interpret simulator measurements or explain why no NPU result is available."""
        cpu_only = collected["payload"].get("cpu_only_fp32") if collected else None
        config = {
            "fvp": corstone,
            "target": self.cfg.target,
            "mac": self.cfg.mac,
            "profile": "default",
        }
        if cpu_only is not None and self.model.suffix.lower() == ".tflite":
            error = NpuPerformanceUnavailableError(
                f"Cannot estimate NPU performance for '{self.cfg.target}' "
                f"using '{corstone}': no operations were mapped to Ethos-U.",
                cpu_only,
            )
            output = build_corstone_performance_error_output(
                self.model, self.cfg, corstone, config, error, cli_args
            )
        else:
            if result is None:
                raise ConfigurationError("Corstone runtime omitted its result")
            parser = GenericInferenceOutputParser()
            with result_artifact(result, "log").open() as log:
                for line in log:
                    parser(line.rstrip("\r\n"))
            if parser.errors:
                raise ConfigurationError(
                    "Corstone inference failed: " + "; ".join(parser.errors)
                )
            metrics = parser.get_metrics(self.context.output_dir, corstone)
            output = metrics.to_standardized_output(
                self.model,
                corstone,
                target_config=target,
                backend_config=config,
                cli_arguments=cli_args,
            )
            attach_result_advice(
                output, CorstonePerformanceResult(output), self.context
            )
        return output
