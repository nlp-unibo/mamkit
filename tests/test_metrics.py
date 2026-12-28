"""The M-Arg metric averages the F1 of the support and attack classes only."""

import pytest
import torch as th
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassF1Score

from mamkit.utility.metrics import ClassSubsetMulticlassF1Score


def test_class_subset_f1_averages_the_classes_of_the_subset():
    metric = ClassSubsetMulticlassF1Score(num_classes=3, class_subset=[1, 2])
    # Two updates, so that the state spans batches.
    metric.update(th.tensor([0, 0, 1, 1]), th.tensor([0, 1, 1, 0]))
    metric.update(th.tensor([2, 0, 2]), th.tensor([2, 0, 2]))
    # Class 1 has one hit, one false alarm, and one miss. Class 2 is perfect.
    assert metric.compute().item() == pytest.approx((0.5 + 1.0) / 2)


def test_class_subset_f1_ignores_the_majority_class():
    metric = ClassSubsetMulticlassF1Score(num_classes=3, class_subset=[1, 2])
    metric.update(th.zeros(10, dtype=th.long), th.tensor([0] * 8 + [1, 2]))
    assert metric.compute().item() == 0.0


def test_class_subset_f1_works_in_a_cloned_collection():
    # The Lightning module clones its metrics for validation and test.
    metric = ClassSubsetMulticlassF1Score(num_classes=3, class_subset=[1, 2])
    clone = MetricCollection({"f1": metric}).clone(prefix="test_")
    clone.update(th.tensor([1, 2]), th.tensor([1, 2]))
    assert clone.compute()["test_f1"].item() == 1.0


@pytest.mark.parametrize("subset", [[0], [1, 2], [2, 0], [0, 1, 2]])
def test_class_subset_f1_agrees_with_the_public_scores(subset):
    generator = th.Generator().manual_seed(0)
    logits = th.randn(200, 3, generator=generator)
    labels = th.randint(0, 3, (200,), generator=generator)
    metric = ClassSubsetMulticlassF1Score(num_classes=3, class_subset=subset)
    per_class = MulticlassF1Score(num_classes=3, average=None)(logits, labels)
    assert metric(logits, labels).item() == pytest.approx(per_class[subset].mean())


def test_class_subset_f1_starts_again_after_a_reset():
    metric = ClassSubsetMulticlassF1Score(num_classes=3, class_subset=[1, 2])
    metric.update(th.tensor([0, 0]), th.tensor([1, 2]))
    metric.reset()
    metric.update(th.tensor([1, 2]), th.tensor([1, 2]))
    assert metric.compute().item() == 1.0
