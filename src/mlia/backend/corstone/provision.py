# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Acquire the selected FVP inside an already consented Corstone runtime."""

import hashlib
import logging
import platform
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from importlib import resources
from pathlib import Path

from mlia.backend.corstone.vendor import (
    ARM_ECOSYSTEM_FVP_URL,
    CORSTONE_FVPS,
    CorstoneFVP,
)

logger = logging.getLogger(__name__)


def vendor_artifact(backend: str) -> CorstoneFVP:
    """Select the pinned simulator for the worker's host architecture."""
    architecture = platform.machine()
    architecture = "x86" if architecture == "x86_64" else architecture
    try:
        return CORSTONE_FVPS[backend][architecture]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported Corstone operation or architecture: {backend}/{architecture}"
        ) from exc


def ensure_simulator(backend: str) -> Path:
    """Download once, verify, and atomically cache only the requested simulator."""
    # The runtime manager gates installation on EULA acceptance. Validation does
    # not call this function: it checks every operation, including unused ones.
    import fcntl

    artifact = vendor_artifact(backend)
    cache = Path(sys.prefix) / "share/mlia/corstone"
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / artifact.sha256_hash
    model_dir = Path(artifact.fvp_expected_files[0]).parent
    with (cache / f"{artifact.sha256_hash}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not all(
            (destination / name).is_file() for name in artifact.fvp_expected_files
        ):
            logger.info("Downloading %s FVP %s...", backend, artifact.get_fvp_version())
            with tempfile.TemporaryDirectory(dir=cache) as temporary:
                staging = Path(temporary)
                archive = staging / "vendor.tgz"
                with (
                    urllib.request.urlopen(
                        ARM_ECOSYSTEM_FVP_URL + artifact.archive, timeout=120
                    ) as response,
                    archive.open("wb") as output,
                ):
                    shutil.copyfileobj(response, output)
                with archive.open("rb") as stream:
                    checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                if checksum != artifact.sha256_hash:
                    raise ValueError(f"Corstone archive checksum mismatch: {backend}")
                extracted = staging / "extracted"
                _extract_payload(archive, extracted)
                terms = extracted / "license_terms/license_agreement.txt"
                accepted_terms = (
                    resources.files("mlia_runtime_assets")
                    .joinpath("resources/licenses/Corstone/license_agreement.txt")
                    .read_text(encoding="utf-8")
                )
                if terms.read_text(encoding="utf-8").strip() != accepted_terms.strip():
                    raise ValueError(
                        f"{backend} has different terms; update the runtime EULA before installing"
                    )
                if not all(
                    (extracted / name).is_file() for name in artifact.fvp_expected_files
                ):
                    raise ValueError(
                        f"Corstone archive contains no expected simulator: {backend}"
                    )
                # Corstone-320 resolves its embedded Python relative to the model.
                if (extracted / "python").is_dir():
                    (extracted / "python").rename(extracted / model_dir / "python")
                shutil.rmtree(destination, ignore_errors=True)
                extracted.rename(destination)
    return destination / model_dir


def _extract_payload(archive: Path, destination: Path) -> None:
    """Unpack the verified vendor payload, retaining licences and support files."""
    with tarfile.open(archive) as package:
        installer = next(
            m for m in package.getmembers() if m.name.endswith(".sh") and m.isfile()
        )
        stream = package.extractfile(installer)
        assert stream is not None
        with stream:
            offset = re.search(rb"PAYLOAD_START_BYTE=(\d+)", stream.read(65536))
            if offset is None:
                raise ValueError("Unknown Corstone installer payload format")
            stream.seek(int(offset[1]) - 1)
            with tempfile.TemporaryFile() as staged:
                shutil.copyfileobj(stream, staged)
                staged.seek(0)
                with tarfile.open(fileobj=staged) as payload:
                    payload.extractall(destination, filter="data")
