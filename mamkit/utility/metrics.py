"""Metrics that torchmetrics does not provide."""

from typing import List

from torch import Tensor
from torchmetrics.classification import MulticlassF1Score


class ClassSubsetMulticlassF1Score(MulticlassF1Score):
    """The F1 score of each class in ``class_subset``, averaged."""

    def __init__(self, class_subset: List[int], **kwargs):
        super().__init__(average="none", **kwargs)
        self.class_subset = class_subset

    def compute(self) -> Tensor:
        return super().compute()[self.class_subset].mean()
