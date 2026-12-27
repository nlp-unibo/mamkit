"""The toy experiment, which checks a setup in seconds."""

from typing import Any, Dict, List, Literal, Optional

from cinnamon.configuration import Param
from cinnamon.registry import Namespace, RegistrationKey, register_class

from mamkit.configurations.features import VOCABULARY_TEXT
from mamkit.configurations.loaders import LoaderConfig
from mamkit.configurations.metrics import MACRO_F1_2_CLASSES
from mamkit.configurations.models import ClassifierConfig, TextBiLSTMConfig
from mamkit.configurations.splits import COLUMN_SPLIT
from mamkit.configurations.tasks import TaskConfig

NAMESPACE = Namespace("mamkit")

TOY_LOADER = NAMESPACE.key("loader", "toy")
TOY_TEXT_BILSTM = NAMESPACE.key("encoder", "text-bilstm", "toy")
TOY_CLASSIFIER = NAMESPACE.key("model", "classifier", "toy")
TOY_TASK = NAMESPACE.key("task", "toy")


@register_class(key=TOY_LOADER, component="mamkit.components.loaders.Toy")
class ToyConfig(LoaderConfig):
    """The synthetic text corpus that checks a setup."""

    task_name: Literal["toy"] = Param("toy")
    size: int = Param(200, ge=5, description="Number of texts")
    seed: int = Param(0, description="Seed of the generated texts")


@register_class(key=TOY_TEXT_BILSTM, component="mamkit.components.encoders.TextBiLSTM")
class ToyTextBiLSTMConfig(TextBiLSTMConfig):
    embedding_dim: int = Param(16)
    lstm_weights: List[int] = Param([8])


@register_class(key=TOY_CLASSIFIER, component="mamkit.components.models.Classifier")
class ToyClassifierConfig(ClassifierConfig):
    encoder: RegistrationKey = Param(TOY_TEXT_BILSTM)
    head: List[int] = Param([2])


@register_class(
    key=TOY_TASK, component="mamkit.components.tasks.Task", run_method="run"
)
class ToyTaskConfig(TaskConfig):
    """A text BiLSTM on the toy corpus."""

    loader: RegistrationKey = Param(TOY_LOADER)
    split: RegistrationKey = Param(COLUMN_SPLIT)
    text: Optional[RegistrationKey] = Param(VOCABULARY_TEXT)
    model: RegistrationKey = Param(TOY_CLASSIFIER)
    metrics: Dict[str, RegistrationKey] = Param({"f1": MACRO_F1_2_CLASSES})
    seeds: List[int] = Param([42])
    optimizer_args: Dict[str, Any] = Param({"lr": 0.02})
    trainer_args: Dict[str, Any] = Param(
        {"accelerator": "cpu", "max_epochs": 10, "logger": False}
    )
