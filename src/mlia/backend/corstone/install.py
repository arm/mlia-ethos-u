# SPDX-FileCopyrightText: Copyright 2022-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Module for Corstone based FVPs."""

from __future__ import annotations

import logging
import subprocess
from inspect import signature
from pathlib import Path

from mlia.backend.corstone.vendor import ARM_ECOSYSTEM_FVP_URL, CORSTONE_FVPS
from mlia.backend.config import System
from mlia.backend.install import (
    BackendInstallation,
    CompoundPathChecker,
    Installation,
    PackagePathChecker,
    StaticPathChecker,
)
from mlia.backend.boundaries.process import run_installer_with_notice
from mlia.utils.download import DownloadConfig

logger = logging.getLogger(__name__)


def _backend_installation_supports_requires_eula() -> bool:
    """Return whether the installed MLIA core supports requires_eula."""
    return "requires_eula" in signature(BackendInstallation.__init__).parameters


class CorstoneInstaller:
    """Helper class that wraps Corstone installation logic."""

    def __init__(self, name: str):
        """Define name of the Corstone installer."""
        self.name = name

    def __call__(self, eula_agreement: bool, dist_dir: Path) -> Path:
        """Install Corstone and return path to the models."""
        install_dir = self.name

        if self.name == "corstone-300":
            fvp = "./FVP_Corstone_SSE-300.sh"
        elif self.name == "corstone-310":
            fvp = "./FVP_Corstone_SSE-310.sh"
        elif self.name == "corstone-320":
            fvp = "./FVP_Corstone_SSE-320.sh"
        else:
            raise RuntimeError(
                f"Couldn't find fvp file during '{self.name}' installation"
            )

        try:
            fvp_install_cmd = [
                fvp,
                "-q",
                "-d",
                install_dir,
            ]

            if eula_agreement:
                fvp_install_cmd += [
                    "--nointeractive",
                    "--i-agree-to-the-contained-eula",
                ]

            run_installer_with_notice(logger, self.name, dist_dir, fvp_install_cmd)
        except subprocess.CalledProcessError as err:
            raise RuntimeError(
                f"Error occurred during '{self.name}' installation"
            ) from err

        return dist_dir / install_dir


def get_corstone_installation(corstone_name: str) -> Installation | None:
    """Get Corstone installation."""
    if System.CURRENT == System.LINUX_AARCH64:
        arch = "aarch64"
    elif System.CURRENT == System.LINUX_AMD64:
        arch = "x86"
    else:
        return None

    corstone_fvp = CORSTONE_FVPS[corstone_name][arch]
    archive = corstone_fvp.archive
    sha256_hash = corstone_fvp.sha256_hash
    url = ARM_ECOSYSTEM_FVP_URL + archive
    expected_files_fvp = corstone_fvp.fvp_expected_files
    expected_files_vht = corstone_fvp.get_vht_expected_files()
    backend_subfolder = expected_files_fvp[0].split("FVP")[0]
    supporting_subfolders = ["python"] if corstone_name == "corstone-320" else None

    kwargs = {
        "name": corstone_name,
        "description": corstone_name.capitalize() + " FVP",
        "fvp_dir_name": corstone_name.replace("-", "_"),
        "download_config": DownloadConfig(
            url=url,
            sha256_hash=sha256_hash,
        ),
        "supported_platforms": ["Linux"],
        "path_checker": CompoundPathChecker(
            PackagePathChecker(
                expected_files=expected_files_fvp,
                backend_subfolder=backend_subfolder,
                supporting_subfolders=supporting_subfolders,
                settings={"profile": "default"},
            ),
            StaticPathChecker(
                static_backend_path=Path("/opt/VHT"),
                expected_files=expected_files_vht,
                copy_source=False,
                settings={"profile": "AVH"},
            ),
        ),
        "backend_installer": CorstoneInstaller(name=corstone_name),
        "dependencies": ["vela"],
    }
    supports_requires_eula = _backend_installation_supports_requires_eula()
    if supports_requires_eula:
        kwargs["requires_eula"] = True

    corstone_install = BackendInstallation(**kwargs)
    if not supports_requires_eula:
        corstone_install.requires_eula = True

    return corstone_install
