# SPDX-FileCopyrightText: Copyright 2022-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Collected runtime evidence retains compatibility results and performance advice."""

from pathlib import Path

import pytest

from mlia.backend.vela.compat import Operators
from mlia.backend.vela.results import serialize_operators
from mlia.core.common import AdviceCategory
from mlia.core.context import ExecutionContext
from mlia.core.output_validation import validate_standardized_output
from mlia.target.ethos_u.config import EthosUConfiguration
from mlia.target.ethos_u.data_collection import EthosURuntimeCollector


@pytest.mark.parametrize("has_fp32", [False, True])
def test_cpu_only_model_keeps_compatibility_and_corstone_advice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_fp32: bool
) -> None:
    """Compile once and report unmapped models without invoking the simulator."""
    model = tmp_path / "model.tflite"
    model.write_bytes(b"model")
    calls = []

    def invoke(operation, payload):
        calls.append(operation)
        assert operation == "ethos-u/vela"
        assert payload["compatibility"] and payload["compile"]
        return {
            "payload": {
                "version": "test",
                "compatibility": serialize_operators(Operators([])),
                "cpu_only_fp32": has_fp32,
            }
        }

    monkeypatch.setattr("mlia.target.ethos_u.execution.invoke", invoke)
    collector = EthosURuntimeCollector(
        model, EthosUConfiguration.load_profile("ethos-u55-256"), ["corstone-300"]
    )
    collector.set_context(
        ExecutionContext(
            output_dir=tmp_path,
            advice_category={AdviceCategory.COMPATIBILITY, AdviceCategory.PERFORMANCE},
        )
    )
    output = collector.collect_data().standardized_output
    validate_standardized_output(output)
    assert (
        next(b for b in output["backends"] if b["id"] == "corstone-300")[
            "configuration"
        ]["profile"]
        == "default"
    )
    assert calls == ["ethos-u/vela"]
    compatibility, performance = output["results"]
    assert compatibility["kind"] == "compatibility"
    assert performance["producer"] == "corstone-300"
    assert performance["status"] == "incompatible"
    assert "metrics" not in performance
    assert "no operations were mapped" in performance["errors"][0]
    assert ("FP32" in performance["advice"][0]["message"]) is has_fp32
