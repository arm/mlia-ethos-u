# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Exercise installed runtime packages with real models in a clean frontend."""

import json
import os
import subprocess
import sys
from importlib.metadata import distribution, distributions
from pathlib import Path

from mlia.backend.corstone.vendor import CORSTONE_FVPS


def inventory() -> dict[str, str]:
    """Read package versions without importing backend dependencies."""
    return {
        dist.metadata["Name"].lower().replace("_", "-"): dist.version
        for dist in distributions()
    }


def test_runtime(model: Path, tmp_path: Path) -> None:
    """Run the installed worker and verify frontend dependency isolation."""
    runtime_home = Path(os.environ["MLIA_RUNTIME_HOME"])
    before = inventory()
    packaged = [str(path) for path in distribution("mlia-ethos-u").files or []]
    assert "mlia/backend/corstone/provision.py" not in packaged
    assert not any("/applications/inference_runner-sse-" in path for path in packaged)
    workers = [
        path
        for path in packaged
        if path.endswith(".whl") and "mlia_runtime_corstone-" in path
    ]
    assert len(workers) == 1 and workers[0].endswith("-none-any.whl"), (
        "Package one architecture-independent Corstone worker"
    )
    assert not {"tensorflow", "tf-keras", "torch", "executorch", "ethos-u-vela"} & (
        before.keys()
    ), "Use a clean frontend environment"
    command = [
        str(Path(sys.executable).with_name("mlia")),
        "check",
        "-t",
        "ethos-u55-256",
        str(model),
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
        str(tmp_path),
    ]
    with (
        (tmp_path / "stdout.json").open("w") as stdout,
        (tmp_path / "stderr.log").open("w") as stderr,
    ):
        subprocess.run(command, check=True, stdout=stdout, stderr=stderr)
    result = json.loads((tmp_path / "stdout.json").read_text())
    assert result["results"] and all(r["status"] == "ok" for r in result["results"])
    performance = [r for r in result["results"] if r["kind"] == "performance"]
    assert {r["producer"] for r in performance} == {"vela", "corstone-300"}
    assert all(r["metrics"] for r in performance)
    assert any(r["kind"] == "compatibility" for r in result["results"])
    plan = json.loads((tmp_path / "mlia-output/execution-plan.json").read_text())
    assert {call["operation"] for call in plan["calls"]} == {
        "ethos-u/vela",
        "ethos-u/corstone-300",
    }
    assert inventory() == before, "Runtime execution changed frontend dependencies"
    caches = list(runtime_home.glob("**/share/mlia/corstone"))
    assert len(caches) == 1, "Expected one Corstone simulator cache"
    installed = {path.name for path in caches[0].iterdir() if path.is_dir()}
    expected = {item.sha256_hash for item in CORSTONE_FVPS["corstone-300"].values()}
    assert len(installed) == 1 and installed <= expected, (
        "First use must download only Corstone-300 for the host architecture"
    )
    (tmp_path / "frontend-isolation.json").write_text(json.dumps(before, indent=2))
