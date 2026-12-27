"""Metric registrations.

Every F1 registration names its averaging, because the torchmetrics default
for multiclass F1 is micro averaging, which equals accuracy (see #4).
"""

from typing import List

from cinnamon.configuration import Configuration, Param
from cinnamon.registry import Namespace, register_class

NAMESPACE = Namespace("mamkit")

BINARY_F1 = NAMESPACE.key("metric", "f1", "binary")
MACRO_F1_2_CLASSES = NAMESPACE.key("metric", "f1", "macro", "2-classes")
MACRO_F1_6_CLASSES = NAMESPACE.key("metric", "f1", "macro", "6-classes")
SUPPORT_ATTACK_F1 = NAMESPACE.key("metric", "f1", "support-attack")


@register_class(key=BINARY_F1, component="torchmetrics.classification.BinaryF1Score")
class BinaryF1Config(Configuration):
    """F1 of the positive class."""


@register_class(key=MACRO_F1_2_CLASSES, component="torchmetrics.F1Score")
class MacroF1Config(Configuration):
    """Mean of the F1 scores of every class."""

    task: str = Param("multiclass", description="binary or multiclass")
    num_classes: int = Param(2, ge=2)
    average: str = Param("macro", description="micro, macro, or weighted")


@register_class(key=MACRO_F1_6_CLASSES, component="torchmetrics.F1Score")
class SixClassMacroF1Config(MacroF1Config):
    num_classes: int = Param(6)


@register_class(
    key=SUPPORT_ATTACK_F1,
    component="mamkit.utility.metrics.ClassSubsetMulticlassF1Score",
)
class SupportAttackF1Config(Configuration):
    """Mean of the F1 scores of the M-Arg support and attack classes."""

    num_classes: int = Param(3, ge=2)
    class_subset: List[int] = Param([1, 2], description="Classes to average")
