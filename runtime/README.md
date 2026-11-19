<!---
SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
SPDX-License-Identifier: Apache-2.0
--->

# Ethos-U runtime

The package definition is [vela/pyproject.toml](vela/pyproject.toml).
`ethos-u/vela` accepts TFLite or TOSA models and returns compatibility diagnostics and compiler performance reports.

The `corstone-300`, `corstone-310` and `corstone-320` projects provide matching
`ethos-u/corstone-*` operations. They run compiled TFLite or supported ExecuTorch
programs and return simulator logs. Vendor URLs and checksums are maintained in
`src/mlia/backend/corstone/` and used by `prepare.py`.

`uv build` embeds the worker wheel in the plugin. MLIA installs it and its
requirements in a separate environment on first use. Its version matches the
plugin wheel. Update the package requirements and canonical vendor inputs when
changing the toolchain.

Worker implementations live with their backends: [Vela](../src/mlia/backend/vela/worker.py) and [Corstone](../src/mlia/backend/corstone/worker.py).
