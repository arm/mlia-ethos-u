# SPDX-FileCopyrightText: Copyright 2022-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Canonical Corstone vendor releases, shared by package builds and discovery."""

import re

ARM_ECOSYSTEM_FVP_URL = (
    "https://developer.arm.com/-/cdn-downloads/permalink/FVPs-Corstone-IoT/"
)


class CorstoneFVP:
    """Corstone FVP."""

    def __init__(
        self, archive: str, sha256_hash: str, fvp_expected_files: list
    ) -> None:
        """Initialize Corstone FVP."""
        self.archive: str = archive
        self.sha256_hash: str = sha256_hash
        self.fvp_expected_files: list = fvp_expected_files

    def get_fvp_version(self) -> str:
        """Get fvp version from archive name."""
        version_pattern = r"\d+\.\d+_\d+"
        match_result = re.search(version_pattern, self.archive)
        if match_result:
            return match_result.group()

        raise RuntimeError("Couldn't find Corstone FVP version.")

    def get_vht_expected_files(self) -> list:
        """Get expected files in vht."""
        return ["VHT" + fvp.split("/")[-1][3:] for fvp in self.fvp_expected_files]


CORSTONE_FVPS: dict[str, dict[str, CorstoneFVP]] = {
    "corstone-300": {
        "x86": CorstoneFVP(
            archive="Corstone-300/FVP_Corstone_SSE-300_11.24_13_Linux64.tgz",
            sha256_hash="6ea4096ecf8a8c06d6e76e21cae494f0c7139374cb33f6bc3964d189b84539a9",
            fvp_expected_files=[
                "models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55",
                "models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U65",
            ],
        ),
        "aarch64": CorstoneFVP(
            archive="Corstone-300/FVP_Corstone_SSE-300_11.24_13_Linux64_armv8l.tgz",
            sha256_hash="9b43da6a688220c707cd1801baf9cf4f5fb37d6dc77587b9071347411a64fd56",
            fvp_expected_files=[
                "models/Linux64_armv8l_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55",
                "models/Linux64_armv8l_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U65",
            ],
        ),
    },
    "corstone-310": {
        "x86": CorstoneFVP(
            archive="Corstone-310/FVP_Corstone_SSE-310_11.24_13_Linux64.tgz",
            sha256_hash="616ecc0e82067fe0684790cf99638b3496f9ead11051a58d766e8258e766c556",
            fvp_expected_files=[
                "models/Linux64_GCC-9.3/FVP_Corstone_SSE-310",
                "models/Linux64_GCC-9.3/FVP_Corstone_SSE-310_Ethos-U65",
            ],
        ),
        "aarch64": CorstoneFVP(
            archive="Corstone-310/FVP_Corstone_SSE-310_11.24_13_Linux64_armv8l.tgz",
            sha256_hash="61be18564a7d70c8eb73736e433a65cc16ae4b59f9b028ae86d258e2c28af526",
            fvp_expected_files=[
                "models/Linux64_armv8l_GCC-9.3/FVP_Corstone_SSE-310",
                "models/Linux64_armv8l_GCC-9.3/FVP_Corstone_SSE-310_Ethos-U65",
            ],
        ),
    },
    "corstone-320": {
        "x86": CorstoneFVP(
            archive="Corstone-320/FVP_Corstone_SSE-320_11.27_25_Linux64.tgz",
            sha256_hash="6986af8805de54fa8dcbc54ea2cd63b305ebf5f1c07d3cba09641e2f8cc4e2f5",
            fvp_expected_files=["models/Linux64_GCC-9.3/FVP_Corstone_SSE-320"],
        ),
        "aarch64": CorstoneFVP(
            archive="Corstone-320/FVP_Corstone_SSE-320_11.27_25_Linux64_armv8l.tgz",
            sha256_hash="6766fd2ba138473c6b01c7e2f98125439ba68b638a08c6d11e3e1aeffb88878a",
            fvp_expected_files=["models/Linux64_armv8l_GCC-9.3/FVP_Corstone_SSE-320"],
        ),
    },
}
