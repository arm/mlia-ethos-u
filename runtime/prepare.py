# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Package Corstone inference runners without downloading vendor binaries."""

from pathlib import Path


def prepare(
    root: Path, *, architecture: str | None = None, package: str | None = None
) -> None:
    """No vendor preparation is needed until a Corstone operation is executed."""


def package_files(root: Path, package: str, architecture: str | None) -> dict[str, str]:
    """Include the inference runners used by the Corstone worker."""
    if package == "vela":
        return {}
    includes = {}
    applications = root / "src/mlia/resources/backends/applications"
    for application in applications.glob("inference_runner-sse-*"):
        includes[str(application)] = (
            "mlia/resources/backends/applications/" + application.name
        )
    return includes
