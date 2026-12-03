<!---
SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
SPDX-License-Identifier: Apache-2.0
--->

# Ethos-U runtime

The package definition is [vela/pyproject.toml](vela/pyproject.toml).
`ethos-u/vela` accepts TFLite or TOSA models and returns compatibility diagnostics and compiler performance reports.

The `corstone` project provides `corstone-300`, `corstone-310` and `corstone-320`
`ethos-u/corstone-*` operations. They run compiled TFLite or supported ExecuTorch
programs and return simulator logs. Vendor URLs and checksums are maintained in
`src/mlia/backend/corstone/vendor.py`.

`uv build` embeds the worker wheel in the plugin. MLIA installs it and its
requirements in a separate environment on first use. Its version matches the
plugin wheel. Update the package requirements and canonical vendor inputs when
changing the toolchain.

One architecture-independent Corstone worker contains the inference runners.
They execute on the simulated Arm device and are shared by both host
architectures. The frontend wheel carries them only inside that worker wheel.

The plugin and worker wheels contain no FVP binaries. The Corstone EULA is
included so MLIA can display it and require acceptance before installing the
Corstone runtime. The first execution of a Corstone operation downloads only
that simulator for the host architecture from Arm, verifies its SHA-256 and
checks its terms against the accepted EULA. Simulators, Python support files and
third-party notices are cached under `share/mlia/corstone` in the isolated
runtime environment. Later executions reuse them without downloading again.
Removing or reinstalling the runtime also removes this cache.

Runtime installation and validation alone do not download FVPs. First execution
requires access to the public Arm download URL. When updating vendor releases,
also verify that `LICENSES/LicenseRef-Arm-Corstone-EULA.txt` matches their terms;
changed terms require updating the bundled EULA before the FVP can be used.

Worker implementations live with their backends: [Vela](../src/mlia/backend/vela/worker.py) and [Corstone](../src/mlia/backend/corstone/worker.py).
