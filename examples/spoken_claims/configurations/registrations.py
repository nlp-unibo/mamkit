"""One corpus and three tasks, which differ in the modalities they read."""

from typing import Any, Dict, List, Literal, Optional

from cinnamon.configuration import Param
from cinnamon.registry import Namespace, RegistrationKey, register_class

from mamkit.configurations.experiments.toy import TOY_TEXT_BILSTM
from mamkit.configurations.features import VOCABULARY_TEXT, MFCCAudioConfig
from mamkit.configurations.loaders import InputMode, LoaderConfig
from mamkit.configurations.metrics import MACRO_F1_2_CLASSES
from mamkit.configurations.models import (
    AudioBiLSTMConfig,
    ClassifierConfig,
    ConcatConfig,
)
from mamkit.configurations.splits import COLUMN_SPLIT
from mamkit.configurations.tasks import TaskConfig

NAMESPACE = Namespace("spoken-claims")

TEXT_LOADER = NAMESPACE.key("loader", "text-only")
AUDIO_LOADER = NAMESPACE.key("loader", "audio-only")
BOTH_LOADER = NAMESPACE.key("loader", "text-audio")
MFCC = NAMESPACE.key("featurizer", "mfcc")
AUDIO_BILSTM = NAMESPACE.key("encoder", "audio-bilstm")
BOTH_BILSTM = NAMESPACE.key("encoder", "text-audio-bilstm")
TEXT_MODEL = NAMESPACE.key("model", "text-only")
AUDIO_MODEL = NAMESPACE.key("model", "audio-only")
BOTH_MODEL = NAMESPACE.key("model", "text-audio")
TEXT_TASK = NAMESPACE.key("task", "text-only")
AUDIO_TASK = NAMESPACE.key("task", "audio-only")
BOTH_TASK = NAMESPACE.key("task", "text-audio")


@register_class(
    key=TEXT_LOADER, component="spoken_claims.components.loaders.SpokenClaims"
)
class TextLoaderConfig(LoaderConfig):
    task_name: Literal["asd"] = Param("asd")
    size: int = Param(400, ge=10, description="Number of utterances")
    seed: int = Param(0, description="Seed of the generated corpus")


@register_class(
    key=AUDIO_LOADER, component="spoken_claims.components.loaders.SpokenClaims"
)
class AudioLoaderConfig(TextLoaderConfig):
    input_mode: InputMode = Param("audio-only")


@register_class(
    key=BOTH_LOADER, component="spoken_claims.components.loaders.SpokenClaims"
)
class BothLoaderConfig(TextLoaderConfig):
    input_mode: InputMode = Param("text-audio")


@register_class(key=MFCC, component="mamkit.components.features.MFCCAudio")
class SmallMFCCConfig(MFCCAudioConfig):
    mfccs: int = Param(13)


@register_class(key=AUDIO_BILSTM, component="mamkit.components.encoders.AudioBiLSTM")
class SmallAudioBiLSTMConfig(AudioBiLSTMConfig):
    # 22 spectral features and 13 coefficients, without the energy.
    embedding_dim: int = Param(34)
    lstm_weights: List[int] = Param([16])


@register_class(key=BOTH_BILSTM, component="mamkit.components.encoders.Concat")
class BothBiLSTMConfig(ConcatConfig):
    encoders: List[RegistrationKey] = Param([TOY_TEXT_BILSTM, AUDIO_BILSTM])


@register_class(key=TEXT_MODEL, component="mamkit.components.models.Classifier")
class TextModelConfig(ClassifierConfig):
    encoder: RegistrationKey = Param(TOY_TEXT_BILSTM)
    head: List[int] = Param([2])


@register_class(key=AUDIO_MODEL, component="mamkit.components.models.Classifier")
class AudioModelConfig(TextModelConfig):
    encoder: RegistrationKey = Param(AUDIO_BILSTM)


@register_class(key=BOTH_MODEL, component="mamkit.components.models.Classifier")
class BothModelConfig(TextModelConfig):
    encoder: RegistrationKey = Param(BOTH_BILSTM)


@register_class(
    key=TEXT_TASK, component="mamkit.components.tasks.Task", run_method="run"
)
class TextTaskConfig(TaskConfig):
    loader: RegistrationKey = Param(TEXT_LOADER)
    split: RegistrationKey = Param(COLUMN_SPLIT)
    text: Optional[RegistrationKey] = Param(VOCABULARY_TEXT)
    model: RegistrationKey = Param(TEXT_MODEL)
    metrics: Dict[str, RegistrationKey] = Param({"f1": MACRO_F1_2_CLASSES})
    seeds: List[int] = Param([0, 1, 2])
    optimizer_args: Dict[str, Any] = Param({"lr": 0.01})
    trainer_args: Dict[str, Any] = Param(
        {
            "accelerator": "cpu",
            "max_epochs": 10,
            "logger": False,
            "enable_progress_bar": False,
            "enable_model_summary": False,
        }
    )


@register_class(
    key=AUDIO_TASK, component="mamkit.components.tasks.Task", run_method="run"
)
class AudioTaskConfig(TextTaskConfig):
    loader: RegistrationKey = Param(AUDIO_LOADER)
    text: Optional[RegistrationKey] = Param(None)
    audio: Optional[RegistrationKey] = Param(MFCC)
    model: RegistrationKey = Param(AUDIO_MODEL)


@register_class(
    key=BOTH_TASK, component="mamkit.components.tasks.Task", run_method="run"
)
class BothTaskConfig(TextTaskConfig):
    loader: RegistrationKey = Param(BOTH_LOADER)
    audio: Optional[RegistrationKey] = Param(MFCC)
    model: RegistrationKey = Param(BOTH_MODEL)
