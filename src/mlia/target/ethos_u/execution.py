# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Validate Ethos-U toolchains and coordinate model conversion and runtime calls."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlia.core.common import AdviceCategory
from mlia.core.errors import ConfigurationError
from mlia.runtime.catalog import ExecutionProfile, selected_backends
from mlia.runtime.session import invoke
from mlia.runtime.transformer import select_runtime_transformer
from mlia.transformers.registry import TransformRequest, transform_model

if TYPE_CHECKING:
    from mlia.target.ethos_u.config import EthosUConfiguration


def validate_execution_profile(
    profile: ExecutionProfile,
    model: str | Path | None,
    categories: set[AdviceCategory],
    target_config: EthosUConfiguration | None = None,
    *,
    target: str | None = None,
) -> None:
    """Validate whole-toolchain operations and model handoffs before installation."""
    if model is None:
        raise ConfigurationError("Ethos-U requires a model")
    suffix = Path(model).suffix.lower()
    if suffix not in {".pt2", ".pte", ".tflite", ".tosa", ".tosamlir"}:
        raise ConfigurationError(f"No isolated Ethos-U path for {suffix}")
    if AdviceCategory.OPTIMIZATION in categories:
        raise ConfigurationError("Ethos-U no longer supports model optimization")
    backends = selected_backends(profile.data)
    corstones = [b for b in backends if b.startswith("corstone-")]
    if len(corstones) > 1:
        raise ConfigurationError("Select at most one Corstone backend per execution")
    performance = AdviceCategory.PERFORMANCE in categories
    compatibility = AdviceCategory.COMPATIBILITY in categories
    if suffix == ".pte" and (
        AdviceCategory.COMPATIBILITY in categories or "vela" in backends
    ):
        raise ConfigurationError(
            "ExecuTorch .pte files support Corstone performance only"
        )
    if suffix in {".tosa", ".tosamlir"} and corstones and performance:
        raise ConfigurationError("TOSA performance is supported by Vela only")
    if target and performance:
        from mlia.backend.corstone.performance import get_fvp_metadata

        for corstone in corstones:
            try:
                get_fvp_metadata(
                    corstone, "default", target, suffix in {".pt2", ".pte"}
                )
            except (KeyError, ValueError) as exc:
                raise ConfigurationError(
                    f"No inference runner is available for backend '{corstone}' "
                    f"and target '{target}'."
                ) from exc
    required = {
        f"ethos-u/{b}": "ethos-u/1" for b in backends if b == "vela" or performance
    }
    vela_needed = suffix != ".pte" and (
        compatibility or "vela" in backends or suffix == ".tflite"
    )
    if vela_needed:
        required["ethos-u/vela"] = "ethos-u/1"
    if suffix == ".pt2":
        if vela_needed:
            select_runtime_transformer(profile, Path(model), "tosa")
        if corstones and performance:
            select_runtime_transformer(
                profile, Path(model), "pte", _pte_conversion_options(target_config)
            )
    actual = {
        op: definition.data["operations"][op]["result_schema"]
        for op, definition in profile.stages.values()
    }
    for operation, contract in required.items():
        if actual.get(operation) != contract:
            raise ConfigurationError(
                f"Selected runtime options are incompatible: "
                f"{operation} requires {contract}"
            )


def _pte_conversion_options(config: EthosUConfiguration | None) -> dict[str, Any]:
    """Share target compiler settings between preflight and PTE conversion."""
    return {
        "executorch_target_config": {
            "target": config.target,
            "mac": config.mac,
            "system_config": config.compiler_options.system_config,
            "memory_mode": config.compiler_options.memory_mode,
        }
        if config
        else {}
    }


def result_artifact(result: dict[str, Any], key: str) -> Path:
    """Read a worker output path only when declared in its artifact list."""
    value = result["payload"][key]
    if value not in {a["path"] for a in result["artifacts"]}:
        raise ConfigurationError(f"Undeclared Ethos-U output: {key}")
    return Path(value)


@dataclass
class EthosUCollectedData:
    """Raw Vela and Corstone responses for frontend interpretation."""

    vela: dict[str, Any] | None = None
    corstone: dict[str, Any] | None = None


class EthosURuntimeCollection:
    """Run the selected tools once for compatibility and performance analysis."""

    def __init__(
        self,
        model: Path,
        cfg: EthosUConfiguration,
        backends: list[str],
        categories: set[AdviceCategory],
    ) -> None:
        """Bind model, target options and requested analyses to this execution."""
        self.model = model
        self.cfg = cfg
        self.backends = backends
        self.categories = categories

    def collect(self, output_dir: Path) -> EthosUCollectedData:
        """Convert and compile only as needed, returning unprocessed worker results."""
        compatibility = AdviceCategory.COMPATIBILITY in self.categories
        performance = AdviceCategory.PERFORMANCE in self.categories
        corstone = next((b for b in self.backends if b.startswith("corstone-")), None)
        compile_model = performance and (
            "vela" in self.backends
            or (corstone is not None and self.model.suffix.lower() == ".tflite")
        )
        data = EthosUCollectedData()
        if compatibility or compile_model:
            data.vela = self._collect_vela(output_dir, compatibility, compile_model)
        if performance and corstone:
            cpu_only = data.vela["payload"].get("cpu_only_fp32") if data.vela else None
            if self.model.suffix.lower() != ".tflite" or cpu_only is None:
                data.corstone = self._collect_corstone(output_dir, corstone, data.vela)
        return data

    def _collect_vela(
        self, output_dir: Path, compatibility: bool, compile_model: bool
    ) -> dict[str, Any]:
        """Convert to TOSA if needed, then request Vela diagnostics or compilation."""
        model = self.model
        options = asdict(self.cfg.compiler_options)
        options.pop("output_dir")
        if options.get("config_file"):
            options["config_file"] = str(Path(options["config_file"]).resolve())
        if model.suffix.lower() == ".pt2":
            model = transform_model(
                TransformRequest(
                    model=model,
                    output_dir=output_dir,
                    target_format="tosa",
                    transform_options={},
                )
            )
            if model.suffix.lower() not in {".tosa", ".tosamlir"}:
                raise ConfigurationError(
                    "Selected converter must produce TOSA for Vela"
                )
        collected = invoke(
            "ethos-u/vela",
            {
                "model": str(model.resolve()),
                "compiler_options": options,
                "compatibility": compatibility,
                "compile": compile_model,
            },
        )
        return collected

    def _collect_corstone(
        self,
        output_dir: Path,
        corstone: str,
        collected: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Prepare a simulator input and invoke the selected Corstone operation."""
        prepared = self.model
        if prepared.suffix.lower() == ".pt2":
            prepared = transform_model(
                TransformRequest(
                    model=prepared,
                    output_dir=output_dir,
                    target_format="pte",
                    transform_options=_pte_conversion_options(self.cfg),
                )
            )
            if prepared.suffix.lower() != ".pte":
                raise ConfigurationError(
                    "Selected converter must produce PTE for Corstone"
                )
        elif prepared.suffix.lower() == ".tflite":
            if collected is None:
                raise ConfigurationError("Vela runtime omitted compilation results")
            prepared = result_artifact(collected, "compiled")
        return invoke(
            f"ethos-u/{corstone}",
            {
                "model": str(prepared.resolve()),
                "target": self.cfg.target,
                "mac": self.cfg.mac,
                "profile_name": self.cfg.profile_name,
            },
        )
