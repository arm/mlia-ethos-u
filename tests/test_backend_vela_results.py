# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility diagnostics survive the JSON runtime boundary."""

import json
from pathlib import Path

import pytest

from mlia.backend.vela.compat import NpuSupported, Operator, OperatorIdentity, Operators
from mlia.backend.vela.results import deserialize_operators, serialize_operators
from mlia.backend.vela.supported_ops import parse_report


@pytest.mark.parametrize("model_format", ["tflite", "tosa"])
def test_compatibility_evidence_round_trip(model_format):
    """Preserve incomplete analysis, warnings and nested catalog constraints."""
    report = (
        Path(__file__).parent / "test_resources/vela/SUPPORTED_OPS.md"
    ).read_text()
    catalog = parse_report(report)
    original = Operators(
        [
            Operator(
                "conv",
                "CONV_2D",
                NpuSupported(False, [("constraint", "reason")]),
                OperatorIdentity.tflite(0, 1),
            )
        ],
        incomplete_reason="Compiler stopped early",
        compiler_warnings=["SRAM exceeded"],
        support_profile=catalog.profiles["ethos-u55", model_format],
        support_catalog_version=catalog.vela_version,
    )
    restored = deserialize_operators(
        json.loads(json.dumps(serialize_operators(original)))
    )
    assert restored == original
    assert restored.incomplete_reason == original.incomplete_reason
    assert restored.compiler_warnings == original.compiler_warnings
    assert restored.support_profile == original.support_profile
    assert restored.support_catalog_version == original.support_catalog_version
