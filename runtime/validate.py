# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Run real-model API checks against installed frontend wheels and isolated tools.

Run with the clean frontend's Python. The Ethos-U PT2 cases also require the
mlia-converters-pytorch frontend wheel. Runtime dependencies install automatically.
"""

import argparse
import json
import sys
from importlib.metadata import distributions
from pathlib import Path

from mlia.api import run_advisor
from mlia.runtime.session import current_session

CASES = [
    ("compatibility", "ethos-u55-256", "baseline_int8.tflite", ["vela"]),
    ("performance", "ethos-u55-256", "baseline_int8.tflite", ["vela", "corstone-300"]),
    ("performance", "ethos-u65-256", "baseline_int8.tflite", ["corstone-310"]),
    ("performance", "ethos-u85-256", "baseline_int8.tflite", ["corstone-320"]),
    ("performance", "ethos-u55-256", "efficient1.pt2", ["vela"]),
    ("performance", "ethos-u55-256", "efficient1.pt2", ["corstone-300"]),
]


def main() -> None:
    """Validate complete toolchain runs and frontend dependency isolation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path.home() / "models")
    parser.add_argument("--output", type=Path, default=Path("runtime-validation"))
    parser.add_argument("--accept-eula", action="store_true")
    args = parser.parse_args()
    before = {d.metadata["Name"]: d.version for d in distributions()}
    heavy = {"torch", "executorch", "ethos-u-vela", "torch-regor"}
    if heavy.intersection(name.lower() for name in before):
        raise RuntimeError(
            "Use a clean frontend environment without runtime dependencies"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    completed = []
    for index, (category, target, filename, backends) in enumerate(CASES):
        model = args.models / filename
        if not model.is_file():
            raise FileNotFoundError(model)
        result = run_advisor(
            category,
            target,
            model,
            backends=backends,
            accept_eula=args.accept_eula,
            write_output_files=True,
            output_dir=args.output / str(index),
            validation="strict",
        )
        assert result["results"] and all(r["status"] == "ok" for r in result["results"])
        assert before == {d.metadata["Name"]: d.version for d in distributions()}
        assert not {"torch", "executorch", "ethosu.vela", "torch_regor"}.intersection(
            sys.modules
        )
        assert current_session() is None
        completed.append(
            {
                "model": filename,
                "category": category,
                "backends": backends,
                "status": "passed",
            }
        )
        (args.output / "validation.json").write_text(json.dumps(completed, indent=2))
        print(category, target, filename, "passed", flush=True)


if __name__ == "__main__":
    main()
