# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Prepare Corstone worker files without running or installing the simulators."""

import runpy
import hashlib
import re
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path


def prepare(
    root: Path, *, architecture: str | None = None, package: str | None = None
) -> None:
    """Use the existing backend's URLs and hashes, retaining complete licence texts."""
    if package == "vela":
        return
    vendor = runpy.run_path(str(root / "src/mlia/backend/corstone/vendor.py"))
    inputs = root / "runtime/inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for name, variants in vendor["CORSTONE_FVPS"].items():
        for arch, artifact in variants.items():
            selected_arch = "x86_64" if arch == "x86" else arch
            if architecture is None or architecture == selected_arch:
                _prepare_fvp(
                    inputs,
                    name,
                    selected_arch,
                    vendor["ARM_ECOSYSTEM_FVP_URL"] + artifact.archive,
                    artifact.sha256_hash,
                )


def _prepare_fvp(
    inputs: Path, name: str, architecture: str, url: str, expected_sha: str
) -> None:
    """Unpack one host variant from its verified vendor installer."""
    bundle = name if architecture == "x86_64" else f"{name}-aarch64"
    path = inputs / (bundle + ".tgz")
    if (
        not path.is_file()
        or hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha
    ):
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            path.open("wb") as output,
        ):
            shutil.copyfileobj(response, output)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError(f"Corstone archive checksum mismatch: {name}")
    with tarfile.open(path) as archive:
        installer = next(
            m for m in archive.getmembers() if m.name.endswith(".sh") and m.isfile()
        )
        stream = archive.extractfile(installer)
        assert stream is not None
        header = stream.read(65536)
        offset = re.search(rb"PAYLOAD_START_BYTE=(\d+)", header)
        if offset is None:
            raise ValueError(f"Unknown installer payload format: {name}")
        stream.seek(int(offset[1]) - 1)
        extracted = inputs / (bundle + "-source")
        shutil.rmtree(extracted, ignore_errors=True)
        with tempfile.TemporaryFile() as staged:
            shutil.copyfileobj(stream, staged)
            staged.seek(0)
            with tarfile.open(fileobj=staged) as payload:
                payload.extractall(extracted, filter="data")


def package_files(root: Path, package: str, architecture: str | None) -> dict[str, str]:
    """Bundle all simulators, their notices and applications behind one shared EULA."""
    if package == "vela":
        return {}
    suffix = "-aarch64" if architecture == "aarch64" else ""
    vendor = runpy.run_path(str(root / "src/mlia/backend/corstone/vendor.py"))
    includes = {}
    agreement = None
    licenses = "mlia_runtime_assets/resources/licenses/Corstone"
    for name in vendor["CORSTONE_FVPS"]:
        source = root / "runtime/inputs" / f"{name}{suffix}-source"
        models = list((source / "models").glob("Linux*"))
        if len(models) != 1:
            raise ValueError(f"Expected one simulator directory in {source}")
        destination = f"mlia_runtime_assets/tools/{name}"
        includes[str(models[0])] = destination
        if (source / "python").is_dir():
            includes[str(source / "python")] = destination + "/python"
        terms = source / "license_terms"
        license_file = terms / "license_agreement.txt"
        if agreement is None:
            agreement = license_file.read_bytes()
            includes[str(license_file)] = licenses + "/license_agreement.txt"
        elif license_file.read_bytes() != agreement:
            raise ValueError(
                f"{name} has different terms; review the shared Corstone EULA"
            )
        includes[str(terms / "third_party_licenses")] = (
            f"{licenses}/{name}/third_party_licenses"
        )
    applications = root / "src/mlia/resources/backends/applications"
    for application in applications.glob("inference_runner-sse-*"):
        includes[str(application)] = (
            "mlia/resources/backends/applications/" + application.name
        )
    return includes
