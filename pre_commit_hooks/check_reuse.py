# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Run REUSE with an explicit allowance for the packaged external FVP EULA."""

import json
import subprocess
import tomllib
from pathlib import Path
from typing import Any


def compliant(report: dict[str, Any], root: Path) -> bool:
    """Allow only the unused EULA that the runtime explicitly packages for consent."""
    issues = dict(report["non_compliant"])
    config = tomllib.loads((root / "runtime/corstone/pyproject.toml").read_text())
    source = "../../LICENSES/LicenseRef-Arm-Corstone-EULA.txt"
    target = config["tool"]["mlia"]["runtime"]["license"]
    includes = config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    if (
        includes.get(source) == target
        and (root / "runtime/corstone" / source).is_file()
    ):
        issues["unused_licenses"] = [
            name
            for name in issues["unused_licenses"]
            if name != "LicenseRef-Arm-Corstone-EULA"
        ]
    return not any(issues.values())


def main() -> int:
    """Preserve REUSE diagnostics and fail on every other compliance issue."""
    result = subprocess.run(
        ["reuse", "lint", "--json"], capture_output=True, text=True, check=False
    )
    if result.returncode == 0:
        return 0
    if result.returncode == 1 and compliant(json.loads(result.stdout), Path.cwd()):
        print("REUSE passed with the packaged external Corstone EULA allowance.")
        return 0
    print(result.stdout)
    print(result.stderr)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
