# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Collect Ethos-U runtime evidence and submit complete target analysis results."""

from pathlib import Path

from mlia.core.common import AdviceCategory
from mlia.core.data_collection import ContextAwareDataCollector
from mlia.target.ethos_u.config import EthosUConfiguration
from mlia.target.ethos_u.execution import EthosURuntimeCollection
from mlia.target.ethos_u.performance import CombinedPerformanceResult
from mlia.target.ethos_u.standardized_output import EthosUOutputBuilder


class EthosURuntimeCollector(ContextAwareDataCollector):
    """Adapt one runtime collection and its frontend analysis to the MLIA workflow."""

    kind = AdviceCategory.PERFORMANCE | AdviceCategory.COMPATIBILITY
    progress_label = "Ethos-U analysis"

    def __init__(
        self, model: Path, cfg: EthosUConfiguration, backends: list[str]
    ) -> None:
        """Bind the input model and selected backends to this collector."""
        self.model = model
        self.cfg = cfg
        self.backends = backends

    @classmethod
    def name(cls) -> str:
        """Return the collector identity."""
        return "ethos_u_runtime"

    def collect_data(self) -> CombinedPerformanceResult:
        """Run the toolchain once and interpret its evidence in the frontend."""
        collection = EthosURuntimeCollection(
            self.model, self.cfg, self.backends, self.context.advice_category
        )
        data = collection.collect(self.context.output_dir)
        output = EthosUOutputBuilder(self.model, self.cfg, self.context).build(
            data, self.backends
        )
        return CombinedPerformanceResult(output)
