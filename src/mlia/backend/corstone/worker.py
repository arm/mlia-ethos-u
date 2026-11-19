# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Run Corstone inference and return its log for frontend performance analysis."""

import shutil
from importlib import resources
from pathlib import Path
from typing import Any


def run(request: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the selected simulator on a prepared TFLite or ExecuTorch model."""
    payload = request["payload"]
    output = Path(request["output_dir"])
    original = Path(payload["model"])
    model = output / original.with_suffix(original.suffix.lower()).name
    shutil.copyfile(payload["model"], model)
    backend = request["operation"].removeprefix("ethos-u/")
    if not backend.startswith("corstone-"):
        raise ValueError(f"Unsupported operation: {request['operation']}")
    from mlia.utils.proc import process_command_output

    from mlia.backend.corstone.performance import (
        CorstoneRunConfig,
        build_corstone_command,
    )

    cfg = CorstoneRunConfig(
        output,
        _simulator_dir(backend),
        backend,
        payload["target"],
        payload["mac"],
        model,
        model.suffix == ".pte",
    )
    log = output / "fvp.log"
    with log.open("w") as stream:
        process_command_output(
            build_corstone_command(cfg), [lambda line: stream.write(line + "\n")]
        )
    return {"log": str(log)}, [{"path": str(log), "kind": "fvp-log"}]


def validate_runtime(request: dict[str, Any]) -> None:
    """Check that the installed runtime includes its simulator executable."""
    backend = request["operation"].removeprefix("ethos-u/")
    if not any(
        path.name.startswith("FVP_") for path in _simulator_dir(backend).iterdir()
    ):
        raise ValueError("Corstone runtime contains no simulator executable")


def _simulator_dir(backend: str) -> Path:
    """Locate the FVP directory within the installed runtime package resources."""
    return Path(str(resources.files("mlia_runtime_assets").joinpath("tools", backend)))
