# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Check first-use Vela and Corstone execution from an installed frontend wheel."""

import argparse
import json
import os
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path


def inventory() -> dict[str, str]:
    """Read package versions without importing backend dependencies."""
    return {
        dist.metadata["Name"].lower().replace("_", "-"): dist.version
        for dist in distributions()
    }


def main() -> None:
    """Provision both runtimes through the CLI and verify frontend isolation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runtime_home = Path(os.environ["MLIA_RUNTIME_HOME"])
    assert not runtime_home.exists() or not any(runtime_home.iterdir()), (
        "Use an empty runtime directory to exercise first-use installation"
    )
    before = inventory()
    assert not {"tensorflow", "tf-keras", "torch", "executorch", "ethos-u-vela"} & (
        before.keys()
    ), "Use a clean frontend environment"
    args.output.mkdir(parents=True, exist_ok=True)
    command = [
        str(Path(sys.executable).with_name("mlia")),
        "check",
        "-t",
        "ethos-u55-256",
        str(args.model),
        "--backend",
        "vela",
        "--backend",
        "corstone-300",
        "--compatibility",
        "--performance",
        "--json",
        "--noninteractive",
        "--i-agree-to-the-contained-eula",
        "--output-dir",
        str(args.output),
    ]
    with (
        (args.output / "stdout.json").open("w") as stdout,
        (args.output / "stderr.log").open("w") as stderr,
    ):
        subprocess.run(command, check=True, stdout=stdout, stderr=stderr)
    result = json.loads((args.output / "stdout.json").read_text())
    assert result["results"] and all(r["status"] == "ok" for r in result["results"])
    performance = [r for r in result["results"] if r["kind"] == "performance"]
    assert {r["producer"] for r in performance} == {"vela", "corstone-300"}
    assert all(r["metrics"] for r in performance)
    assert any(r["kind"] == "compatibility" for r in result["results"])
    plan = json.loads((args.output / "mlia-output/execution-plan.json").read_text())
    assert {call["operation"] for call in plan["calls"]} == {
        "ethos-u/vela",
        "ethos-u/corstone-300",
    }
    assert inventory() == before, "Runtime execution changed frontend dependencies"
    (args.output / "frontend-isolation.json").write_text(json.dumps(before, indent=2))
    print("First-use Vela and Corstone execution and frontend isolation passed")


if __name__ == "__main__":
    main()
