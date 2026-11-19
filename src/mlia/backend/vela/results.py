# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""JSON representation of collected Vela compatibility evidence."""

from dataclasses import asdict
from typing import Any

from mlia.backend.vela._supported_ops_types import (
    Constraint,
    OperatorSupport,
    SupportProfile,
)
from mlia.backend.vela.compat import NpuSupported, Operator, OperatorIdentity, Operators


def serialize_operators(operators: Operators) -> dict[str, Any]:
    """Retain diagnostics and immutable support-profile metadata for frontend advice."""
    profile = operators.support_profile
    return {
        "operators": [asdict(operator) for operator in operators.ops],
        "incomplete_reason": operators.incomplete_reason,
        "compiler_warnings": operators.compiler_warnings,
        "support_catalog_version": operators.support_catalog_version,
        "support_profile": None
        if profile is None
        else {
            "policy": profile.policy,
            "fallback": profile.fallback,
            "baseline": profile.baseline,
            "extensions": profile.extensions,
            "generic_constraints": [
                asdict(item) for item in profile.generic_constraints
            ],
            "operators": {
                name: asdict(item) for name, item in profile.operators.items()
            },
            "unsupported_operators": sorted(profile.unsupported_operators),
        },
    }


def _constraint(data: dict[str, Any]) -> Constraint:
    return Constraint(
        data["text"], tuple(_constraint(child) for child in data["children"])
    )


def deserialize_operators(data: dict[str, Any]) -> Operators:
    """Restore target-owned evidence without loading Vela in the frontend."""
    value = data["support_profile"]
    profile = (
        None
        if value is None
        else SupportProfile(
            policy=value["policy"],
            fallback=value["fallback"],
            baseline=tuple(tuple(pair) for pair in value["baseline"]),
            extensions=tuple(value["extensions"]),
            generic_constraints=tuple(
                _constraint(item) for item in value["generic_constraints"]
            ),
            operators={
                name: OperatorSupport(
                    tuple(_constraint(item) for item in operator["constraints"])
                )
                for name, operator in value["operators"].items()
            },
            unsupported_operators=frozenset(value["unsupported_operators"]),
        )
    )
    return Operators(
        [
            Operator(
                item["name"],
                item["op_type"],
                NpuSupported(
                    item["run_on_npu"]["supported"],
                    [tuple(reason) for reason in item["run_on_npu"]["reasons"]],
                ),
                OperatorIdentity(**item["identity"]),
            )
            for item in data["operators"]
        ],
        incomplete_reason=data["incomplete_reason"],
        compiler_warnings=data["compiler_warnings"],
        support_profile=profile,
        support_catalog_version=data["support_catalog_version"],
    )
