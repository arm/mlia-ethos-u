# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Hatchling metadata and wheel build hooks."""

import hashlib
import json
import runpy
import shutil
import tomllib
from email.parser import Parser
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from hatchling.builders.wheel import WheelBuilder

from hatch_build import MetadataHook
from mlia.core.errors import ConfigurationError
from mlia.runtime.catalog import RuntimeDefinition
from mlia.runtime.session import provision_runtimes


def test_corstone_packaging_needs_no_vendor_downloads(tmp_path: Path) -> None:
    """A clean build ships the consent text and runners, without any FVPs."""
    root = Path(__file__).resolve().parents[1]
    hooks = runpy.run_path(str(root / "runtime/prepare.py"))
    hooks["prepare"](tmp_path, package="corstone", architecture="x86_64")
    assert not list(tmp_path.iterdir())
    files = hooks["package_files"](root, "corstone", "x86_64")
    assert all("runtime/inputs" not in source for source in files)
    assert all("/tools/" not in destination for destination in files.values())
    assert hooks["package_files"](root, "vela", None) == {}

    # Retain the licence boundary even though the simulator is no longer bundled.
    config = tomllib.loads((root / "runtime/corstone/pyproject.toml").read_text())
    runtime = config["tool"]["mlia"]["runtime"]
    includes = config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert (
        includes["../../LICENSES/LicenseRef-Arm-Corstone-EULA.txt"]
        == runtime["license"]
    )
    assert "architectures" not in runtime
    check_reuse = runpy.run_path(str(root / "pre_commit_hooks/check_reuse.py"))[
        "compliant"
    ]
    issues = {"unused_licenses": ["LicenseRef-Arm-Corstone-EULA"]}
    assert check_reuse({"non_compliant": issues}, root)
    assert not check_reuse(
        {"non_compliant": {**issues, "missing_licensing_info": ["source.py"]}}, root
    )
    assert not check_reuse({"non_compliant": {"unused_licenses": ["Other"]}}, root)
    assert hooks["package_files"](root, "corstone", None) == files
    assert any("/applications/inference_runner-sse-" in path for path in files.values())
    wheel = tmp_path / "worker-1.0-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        for source, target in includes.items():
            if target == runtime["license"]:
                archive.write(root / "runtime/corstone" / source, target)
    manifest = tmp_path / "corstone.runtime.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "id": "arm/corstone/public@1.0",
                "python": "3.12",
                "platform": "linux",
                "package": "worker==1.0",
                "operations": runtime["operations"],
                "wheels": [
                    {
                        "source": wheel.name,
                        "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                    }
                ],
                "license": {"wheel": wheel.name, "path": runtime["license"]},
            }
        )
    )
    definition = RuntimeDefinition.load(manifest)
    manager = Mock()
    manager.ready.return_value = False
    prompt = Mock(return_value="no")
    with pytest.raises(ConfigurationError, match="declined"):
        provision_runtimes(
            [definition], manager=manager, accept_eula=None, prompt=prompt
        )
    manager.install.assert_not_called()
    assert definition.license_text() in prompt.call_args.args[0]
    prompt.return_value = "yes"
    provision_runtimes([definition], manager=manager, accept_eula=None, prompt=prompt)
    manager.install.assert_called_once_with(definition, accept_eula=True, force=False)
    manager.ready.return_value = True
    prompt.reset_mock()
    provision_runtimes([definition], manager=manager, accept_eula=None, prompt=prompt)
    prompt.assert_not_called()


def test_wheel_build_uses_python_312_tag(tmp_path: Path) -> None:
    """The configured hook must tag both the filename and wheel metadata."""
    # Build wheel in a tmp dir and check
    # python tag
    root = Path(__file__).resolve().parents[1]
    project_config = tomllib.loads(
        (root / "pyproject.toml").read_text(encoding="utf-8")
    )
    config = {
        "project": {"name": "wheel-fixture", "version": "1.0"},
        "tool": {"hatch": {"build": project_config["tool"]["hatch"]["build"]}},
    }
    shutil.copy2(root / "hatch_build.py", tmp_path / "hatch_build.py")
    (tmp_path / "runtime").mkdir()
    shutil.copyfile(
        root / "runtime/hatch_runtime.py", tmp_path / "runtime/hatch_runtime.py"
    )
    vendor_path = Path("src/mlia/backend/corstone/vendor.py")
    (tmp_path / vendor_path).parent.mkdir(parents=True)
    shutil.copyfile(root / vendor_path, tmp_path / vendor_path)
    bundle = tmp_path / "src/mlia/resources/runtimes/test/1.0"
    bundle.mkdir(parents=True)
    runtime_wheel = bundle / "worker-1.0-py3-none-any.whl"
    with ZipFile(runtime_wheel, "w") as wheel:
        wheel.writestr(
            "worker-1.0.dist-info/METADATA",
            "Metadata-Version: 2.4\nName: worker\nVersion: 1.0\n",
        )
    (bundle / "test.runtime.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "id": "test/public@1.0",
                "python": "3.12",
                "platform": "linux",
                "package": "worker==1.0",
                "operations": {
                    "run": {"entrypoint": "worker:run", "result_schema": "test/1"}
                },
                "wheels": [
                    {
                        "source": "worker-1.0-py3-none-any.whl",
                        "sha256": hashlib.sha256(
                            runtime_wheel.read_bytes()
                        ).hexdigest(),
                    }
                ],
            }
        )
    )
    package = tmp_path / "src" / "mlia-ethos-u"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    runner = (
        tmp_path
        / "src/mlia/resources/backends/applications"
        / "inference_runner-sse-300-fixture/mlek_inference_runner.axf"
    )
    runner.parent.mkdir(parents=True)
    runner.write_bytes(b"runner belongs only in the worker wheel")
    provision = tmp_path / "src/mlia/backend/corstone/provision.py"
    provision.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "src/mlia/backend/corstone/provision.py", provision)

    builder = WheelBuilder(str(tmp_path), config=config)
    [wheel_path] = builder.build(directory=str(tmp_path / "dist"))

    assert Path(wheel_path).name == "wheel_fixture-1.0-py312-none-any.whl"
    with ZipFile(wheel_path) as wheel:
        assert "mlia/backend/corstone/provision.py" not in wheel.namelist()
        assert not any(
            "/applications/inference_runner-sse-" in name for name in wheel.namelist()
        )
        metadata = Parser().parsestr(
            wheel.read("wheel_fixture-1.0.dist-info/WHEEL").decode("utf-8")
        )
        assert metadata.get_all("Tag") == ["py312-none-any"]


def test_metadata_hook_update_uses_commit_hash(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """README metadata links should target the current commit."""
    (tmp_path / "README.md").write_text(
        "[Docs](docs.md)\n![Image](image.png)\n[Section](#section)\n"
        "[Details](docs.md#details)",
        encoding="utf-8",
    )
    (tmp_path / "docs.md").touch()
    (tmp_path / "image.png").touch()
    monkeypatch.setattr(
        "hatch_build.subprocess.run",
        Mock(
            side_effect=[
                Mock(stdout=f"{tmp_path}\n"),
                Mock(stdout="0123456789abcdef\n"),
            ]
        ),
    )
    hook = MetadataHook(str(tmp_path), {})
    metadata = {"version": "0.1.0"}

    hook.update(metadata)

    assert metadata["readme"] == {
        "content-type": "text/markdown",
        "text": "[Docs](https://github.com/arm/mlia-ethos-u/blob/"
        "0123456789abcdef/docs.md)\n"
        "![Image](https://raw.githubusercontent.com/arm/mlia-ethos-u/"
        "0123456789abcdef/image.png)\n"
        "[Section](https://github.com/arm/mlia-ethos-u/blob/"
        "0123456789abcdef/README.md#section)\n"
        "[Details](https://github.com/arm/mlia-ethos-u/blob/"
        "0123456789abcdef/docs.md#details)",
    }


@pytest.mark.parametrize(
    ("version", "revision"),
    [
        ("0.12.2", "v0.12.2"),
        ("0.12.3.dev9+40a5004", "40a5004"),
    ],
)
def test_metadata_hook_update_falls_back_to_version_or_hash(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    version: str,
    revision: str,
) -> None:
    """README links should use the version or its hash without Git metadata."""
    (tmp_path / "README.md").write_text("[Docs](docs.md)", encoding="utf-8")
    (tmp_path / "docs.md").touch()
    monkeypatch.setattr("hatch_build.subprocess.run", Mock(side_effect=OSError))
    hook = MetadataHook(str(tmp_path), {})
    metadata = {"version": version}

    hook.update(metadata)

    assert metadata["readme"] == {
        "content-type": "text/markdown",
        "text": f"[Docs](https://github.com/arm/mlia-ethos-u/blob/{revision}/docs.md)",
    }
