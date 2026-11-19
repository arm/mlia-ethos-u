# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Compile models and collect Vela diagnostics inside its isolated environment."""

import shutil
from pathlib import Path
from typing import Any


def run(request: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Collect operator diagnostics and compiler outputs for frontend analysis."""
    if request["operation"] != "ethos-u/vela":
        raise ValueError(f"Unsupported operation: {request['operation']}")
    payload = request["payload"]
    output = Path(request["output_dir"])
    original = Path(payload["model"])
    model = output / original.with_suffix(original.suffix.lower()).name
    shutil.copyfile(payload["model"], model)
    from ethosu.vela import __version__

    from mlia.backend.vela.compat import supported_operators
    from mlia.backend.vela.compiler import VelaCompiler, VelaCompilerOptions
    from mlia.backend.vela.results import serialize_operators

    options = VelaCompilerOptions(
        **{**payload["compiler_options"], "output_dir": output}
    )
    facts: dict[str, Any] = {"version": __version__, "source_provenance": False}
    if model.suffix == ".tflite":
        from ethosu.vela.tflite.Model import Model

        facts["source_provenance"] = (
            Model.GetRootAs(model.read_bytes()).SubgraphsLength() == 1
        )
    if payload.get("compatibility"):
        facts["compatibility"] = serialize_operators(
            supported_operators(model, options)
        )
    if payload.get("compile"):
        cached = bool(
            list(output.glob("*_summary_*.csv"))
            and list(output.glob("*_debug.xml"))
            and list(output.glob("*per-layer.csv"))
        )
        _, compiled = VelaCompiler(options).compile_model(model, cached)
        if not compiled.is_file():
            raise ValueError("Vela did not produce a compiled model")
        facts["compiled"] = str(compiled)
        if compiled.suffix == ".tflite":
            from ethosu.vela.tflite.Model import Model
            from ethosu.vela.tflite.TensorType import TensorType

            parsed = Model.GetRootAs(compiled.read_bytes())
            has_npu, has_fp32 = False, False
            for si in range(parsed.SubgraphsLength()):
                graph = parsed.Subgraphs(si)
                for oi in range(graph.OperatorsLength()):
                    op = graph.Operators(oi)
                    has_npu |= (
                        parsed.OperatorCodes(op.OpcodeIndex()).CustomCode()
                        == b"ethos-u"
                    )
                    indexes = [op.Inputs(i) for i in range(op.InputsLength())] + [
                        op.Outputs(i) for i in range(op.OutputsLength())
                    ]
                    has_fp32 |= any(
                        i >= 0 and graph.Tensors(i).Type() == TensorType.FLOAT32
                        for i in indexes
                    )
            facts["cpu_only_fp32"] = None if has_npu else has_fp32
        for kind, pattern in (
            ("summary", "*_summary_*.csv"),
            ("layers", "*_per-layer.csv"),
            ("debug", "*_debug.xml"),
        ):
            matches = list(output.glob(pattern))
            if len(matches) == 1:
                facts[kind] = str(matches[0])
    return facts, [
        {"path": str(p), "kind": "tool-output"}
        for p in output.rglob("*")
        if p.is_file() and p != model and p.name not in {"request.json", "worker.log"}
    ]


def validate_runtime(request: dict[str, Any]) -> None:
    """Check that Vela dependencies are available before marking the runtime ready."""
    from mlia.backend.vela.compiler import _get_vela_deps

    _get_vela_deps()
