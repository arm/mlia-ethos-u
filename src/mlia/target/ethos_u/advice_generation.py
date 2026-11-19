# SPDX-FileCopyrightText: Copyright 2022-2023, 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Ethos-U advice generation."""

from __future__ import annotations

from functools import singledispatchmethod

from mlia.core.advice_generation import (
    Advice,
    ContextAwareAdviceProducer,
    FactBasedAdviceProducer,
    advice_category,
)
from mlia.core.common import AdviceCategory, DataItem
from mlia.core.output_schema import AdviceCategory as SchemaAdviceCategory
from mlia.core.output_schema import AdviceSeverity
from mlia.target.ethos_u.data_analysis import (
    AllOperatorsSupportedOnNPU,
    HasCPUOnlyOperators,
    HasUnsupportedOnNPUOperators,
    VelaCatalogAdvice,
    VelaOperatorAdvice,
)
from mlia.target.ethos_u.performance import NpuPerformanceUnavailableError
from mlia.target.ethos_u.pattern_analysis import (
    HighImpactLayersPattern,
    IneffectiveActivationPattern,
    LowMacUtilLayersPattern,
    MemoryBoundLayersPattern,
)


class EthosUAdviceProducer(FactBasedAdviceProducer):
    """Ethos-U advice producer."""

    def __init__(self, target_name: str | None = None) -> None:
        """Init advice producer."""
        super().__init__()
        self.target_name = target_name

    @singledispatchmethod
    def produce_advice(self, data_item: DataItem) -> None:
        """Produce advice."""

    @produce_advice.register
    @advice_category(AdviceCategory.COMPATIBILITY)
    def handle_cpu_only_ops(self, data_item: HasCPUOnlyOperators) -> None:
        """Advice for CPU only operators."""
        cpu_only_ops = ",".join(sorted(set(data_item.cpu_only_ops)))
        cpu_only_ops_num = len(data_item.cpu_only_ops)

        message = (
            f"You have at least {cpu_only_ops_num} "
            f"operator{'s' if cpu_only_ops_num > 1 else ''} "
            f"that {'is' if cpu_only_ops_num > 1 else 'are'} CPU "
            f"only: {cpu_only_ops}. "
            "Using operators that are supported by the NPU will "
            "improve performance."
        )
        self.add_advice(
            message=message,
            category=SchemaAdviceCategory.COMPATIBILITY,
            severity=AdviceSeverity.WARNING,
            affected_entity_ids=data_item.affected_entity_ids,
        )

    @produce_advice.register
    @advice_category(AdviceCategory.COMPATIBILITY)
    def handle_vela_operator_advice(self, data_item: VelaOperatorAdvice) -> None:
        """Produce entity-linked advice from one observed Vela diagnostic."""
        self.add_advice(
            message=data_item.message,
            category=SchemaAdviceCategory.COMPATIBILITY,
            severity=AdviceSeverity.WARNING,
            affected_entity_ids=[data_item.entity_id],
        )

    @produce_advice.register
    @advice_category(AdviceCategory.COMPATIBILITY)
    def handle_vela_catalog_advice(self, data_item: VelaCatalogAdvice) -> None:
        """Show catalog reference text separately from observed rejection reasons."""
        self.add_advice(
            message=data_item.message,
            category=SchemaAdviceCategory.COMPATIBILITY,
            severity=AdviceSeverity.INFO,
            affected_entity_ids=data_item.affected_entity_ids,
        )

    @produce_advice.register
    @advice_category(AdviceCategory.COMPATIBILITY)
    def handle_unsupported_operators(
        self, data_item: HasUnsupportedOnNPUOperators
    ) -> None:
        """Advice for the unsupported operators."""
        if data_item.npu_unsupported_ratio == 1:
            target_name = self.target_name or "the selected Ethos-U target"
            message = (
                f"This model cannot be accelerated on {target_name} in its current "
                "form: none of the analyzed operators can run on the NPU. "
                f"Either choose a different model designed for {target_name} and "
                "check it or, if your deployment hardware offers another suitable "
                "target, check the model against that target's profile before "
                "choosing it."
            )
        else:
            message = (
                f"You have {data_item.npu_unsupported_ratio * 100:.0f}% of operators "
                "that cannot be placed on the NPU. "
                "For better performance, please review the reasons reported "
                "in the table, and adjust the model accordingly "
                "where possible."
            )
        self.add_advice(
            message=message,
            category=SchemaAdviceCategory.COMPATIBILITY,
            severity=AdviceSeverity.WARNING,
        )

    @produce_advice.register
    @advice_category(AdviceCategory.COMPATIBILITY)
    def handle_all_operators_supported(
        self, _data_item: AllOperatorsSupportedOnNPU
    ) -> None:
        """Advice if all operators supported."""
        message = (
            "You don't have any unsupported operators, your model will "
            "run completely on NPU."
        )
        if self.context.advice_category != (
            AdviceCategory.COMPATIBILITY,
            AdviceCategory.PERFORMANCE,
        ):
            additional_advice = self.context.action_resolver.check_performance()
            if additional_advice:
                message += " " + " ".join(additional_advice)

        self.add_advice(
            message=message,
            category=SchemaAdviceCategory.COMPATIBILITY,
            severity=AdviceSeverity.INFO,
        )

    @produce_advice.register
    def handle_npu_performance_unavailable(
        self, data_item: NpuPerformanceUnavailableError
    ) -> None:
        """Advice when a compiled model has no operations mapped to Ethos-U."""
        message = (
            "Run with '--compatibility' on the source model to investigate "
            "unsupported operators and configurations."
        )
        if data_item.has_fp32:
            message += (
                " The compiled model also references FP32 tensors. "
                "FP32 computation must be quantized to a supported integer format "
                "to run on Ethos-U."
            )
        self.add_advice(
            message=message,
            category=SchemaAdviceCategory.COMPATIBILITY,
            severity=AdviceSeverity.WARNING,
        )

    @produce_advice.register
    @advice_category(AdviceCategory.COMPATIBILITY, AdviceCategory.PERFORMANCE)
    def handle_ineffective_activation_pattern(
        self, data_item: IneffectiveActivationPattern
    ) -> None:
        """Advice for ineffective activation function patterns."""
        layer_word = "layer" if data_item.layer_count == 1 else "layers"
        activation_list = ", ".join(data_item.activation_types)

        message = (
            f"Detected {data_item.layer_count} {layer_word} using "
            f"suboptimal activation functions ({activation_list}). "
            f"{data_item.recommendation}"
        )

        affected_entity_ids = list(data_item.affected_layer_locations)

        self.add_advice(
            message=message,
            category=SchemaAdviceCategory.PERFORMANCE,
            severity=AdviceSeverity.WARNING,
            affected_entity_ids=affected_entity_ids,
        )

    @produce_advice.register
    @advice_category(AdviceCategory.PERFORMANCE)
    def handle_high_impact_layers(self, data_item: HighImpactLayersPattern) -> None:
        """Advice for high impact layer patterns."""
        layer_word = "layer" if data_item.layer_count == 1 else "layers"
        layer_phrase = "this layer" if data_item.layer_count == 1 else "these layers"

        # rank layers by operator network share
        ranked_lines = []
        for i, fact in enumerate(data_item.facts, start=1):
            ranked_lines.append(
                f"{i}) {fact.operator_name}"
                f" - {fact.metric_value} {fact.metric_unit} ({fact.location})"
            )

        message = (
            f"The following {data_item.layer_count} {layer_word} make up the majority"
            f" of operator cycles. "
            f"Improving {layer_phrase} will have the biggest impact on performance."
            f"\n{data_item.recommendation}\n" + "\n".join(ranked_lines)
        )

        self.add_advice(
            message=message,
            category=SchemaAdviceCategory.PERFORMANCE,
            severity=AdviceSeverity.WARNING,
        )

    @produce_advice.register
    @advice_category(AdviceCategory.PERFORMANCE)
    def handle_low_mac_util(self, data_item: LowMacUtilLayersPattern) -> None:
        """Advice for low mac util patterns."""
        layer_phrase = "layer has" if data_item.layer_count == 1 else "layers have"

        lines = []
        for i, fact in enumerate(data_item.facts, start=1):
            lines.append(
                f"{i}) {fact.operator_name}"
                f" - {fact.metric_value:.2f}% "
                f" - {fact.severity} ({fact.location})"
            )

        count = len(data_item.facts)

        message = (
            f"Among the layers with the highest impact, "
            f"{count} {layer_phrase} been identified with low MAC utilization. "
            f"Low MAC utilization may be expected for operations with small channel "
            f"counts or small spatial dimensions. "
            f"{data_item.recommendation}\n" + "\n".join(lines)
        )

        self.add_advice(
            message=message,
            category=SchemaAdviceCategory.PERFORMANCE,
            severity=AdviceSeverity.WARNING,
        )

    @produce_advice.register
    @advice_category(AdviceCategory.PERFORMANCE)
    def handle_memory_bound(self, data_item: MemoryBoundLayersPattern) -> None:
        """Advice for memory bound patterns."""
        layer_phrase = "layer has" if data_item.layer_count == 1 else "layers have"

        lines = []

        for i, fact in enumerate(data_item.facts, start=1):
            lines.append(
                f"{i}) {fact.operator_name}"
                f" - {fact.metric_value:.0f} {fact.metric_unit} "
                f" - {fact.metric}/npu cycles = {fact.mem_to_npu_ratio:.2f}"
                f" ({fact.location})"
            )

        count = len(data_item.facts)

        message = (
            f"Among the layers with the highest impact, {count} {layer_phrase} "
            f"been identified as possibly memory bound. Layers are identified"
            f" by high memory-{fact.metric_unit}-to-npu-cycle ratio and low mac util."
            f"{data_item.recommendation}\n" + "\n".join(lines)
        )

        self.add_advice(
            message=message,
            category=SchemaAdviceCategory.PERFORMANCE,
            severity=AdviceSeverity.WARNING,
        )


class EthosUStaticAdviceProducer(ContextAwareAdviceProducer):
    """Advice producer that not depends on input data."""

    def produce_advice(self, data_item: DataItem) -> None:
        """Do not process passed data items."""

    def get_advice(self) -> Advice | list[Advice]:
        """Return predefined advice based on category."""
        advice_per_category = {
            AdviceCategory.PERFORMANCE: [
                Advice(
                    id="static_perf_1",
                    category=SchemaAdviceCategory.PERFORMANCE,
                    severity=AdviceSeverity.INFO,
                    message=(
                        "You can improve the inference time by using only operators "
                        "that are supported by the NPU."
                        + (
                            " "
                            + " ".join(
                                self.context.action_resolver.check_operator_compatibility()  # noqa: E501
                            )
                            if self.context.action_resolver.check_operator_compatibility()  # noqa: E501
                            else ""
                        )
                    ),
                ),
            ],
        }
        if len(self.context.advice_category) == 1:
            return advice_per_category.get(list(self.context.advice_category)[0], [])
        return []
