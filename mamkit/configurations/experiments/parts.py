"""The featurizers and encoders that experiments share, and their registration.

A featurizer has a key of its own. An encoder is registered by the function that
describes it, once per distinct setting, under tags that spell out its values.
"""

from typing import Dict, List, NamedTuple, Optional

from cinnamon.configuration import Configuration, Param
from cinnamon.registry import Namespace, RegistrationKey, Registry, register_class

from mamkit.configurations.features import (
    EncodedAudioConfig,
    EncodedTextConfig,
    MFCCAudioConfig,
    TokenizedTextConfig,
    VocabularyTextConfig,
)
from mamkit.configurations.models import (
    AudioBiLSTMConfig,
    AudioTransformerConfig,
    ClassifierConfig,
    ConcatConfig,
    CSAConfig,
    EnsembleConfig,
    MulTAConfig,
    TextBiLSTMConfig,
    TextPoolConfig,
    TextTransformerConfig,
)
from mamkit.configurations.tasks import TaskConfig

NAMESPACE = Namespace("mamkit")

GLOVE_100 = NAMESPACE.key("featurizer", "text", "glove-100")
GLOVE_200 = NAMESPACE.key("featurizer", "text", "glove-200")
BERT_TOKENS = NAMESPACE.key("featurizer", "text", "tokens", "bert")
ROBERTA_TOKENS = NAMESPACE.key("featurizer", "text", "tokens", "roberta")
BERT_EMBEDDINGS = NAMESPACE.key("featurizer", "text", "embeddings", "bert")
MFCC = NAMESPACE.key("featurizer", "audio", "mfcc")
MFCC_POOL_5 = NAMESPACE.key("featurizer", "audio", "mfcc", "pool-5")
MFCC_POOL_10 = NAMESPACE.key("featurizer", "audio", "mfcc", "pool-10")
MFCC_POOL_5_5_5 = NAMESPACE.key("featurizer", "audio", "mfcc", "pool-5-5-5")
FRAMES = NAMESPACE.key("featurizer", "audio", "frames")
FRAMES_FIFTH = NAMESPACE.key("featurizer", "audio", "frames", "fifth")
FRAMES_MEAN = NAMESPACE.key("featurizer", "audio", "frames", "mean")
WAVLM_FRAMES_FIFTH = NAMESPACE.key("featurizer", "audio", "frames", "fifth", "wavlm")


@register_class(key=GLOVE_100, component="mamkit.components.features.VocabularyText")
class Glove100Config(VocabularyTextConfig):
    embedding_model: Optional[str] = Param("glove.6B.100d")


@register_class(key=GLOVE_200, component="mamkit.components.features.VocabularyText")
class Glove200Config(VocabularyTextConfig):
    embedding_model: Optional[str] = Param("glove.6B.200d")


@register_class(key=BERT_TOKENS, component="mamkit.components.features.TokenizedText")
class BertTokensConfig(TokenizedTextConfig):
    model_card: str = Param("bert-base-uncased")


@register_class(
    key=ROBERTA_TOKENS, component="mamkit.components.features.TokenizedText"
)
class RobertaTokensConfig(TokenizedTextConfig):
    model_card: str = Param("roberta-base")


@register_class(key=BERT_EMBEDDINGS, component="mamkit.components.features.EncodedText")
class BertEmbeddingsConfig(EncodedTextConfig):
    model_card: str = Param("bert-base-uncased")


@register_class(key=MFCC, component="mamkit.components.features.MFCCAudio")
class MFCC25Config(MFCCAudioConfig):
    """Frames of width 46: 22 spectral features and 24 coefficients."""

    mfccs: int = Param(25)
    cache_path: Optional[str] = Param("mfccs.pkl")


@register_class(key=MFCC_POOL_5, component="mamkit.components.features.MFCCAudio")
class MFCCPool5Config(MFCC25Config):
    pooling_sizes: Optional[List[int]] = Param([5])


@register_class(key=MFCC_POOL_10, component="mamkit.components.features.MFCCAudio")
class MFCCPool10Config(MFCC25Config):
    pooling_sizes: Optional[List[int]] = Param([10])


@register_class(key=MFCC_POOL_5_5_5, component="mamkit.components.features.MFCCAudio")
class MFCCPool555Config(MFCC25Config):
    pooling_sizes: Optional[List[int]] = Param([5, 5, 5])


@register_class(key=FRAMES, component="mamkit.components.features.EncodedAudio")
class FramesConfig(EncodedAudioConfig):
    """Every frame. A task that reads it gets a HuBERT and a WavLM variant."""

    model_card: str = Param(
        "facebook/wav2vec2-base-960h",
        variants=[
            "facebook/hubert-base-ls960",
            "patrickvonplaten/wavlm-libri-clean-100h-base-plus",
        ],
    )


@register_class(key=FRAMES_FIFTH, component="mamkit.components.features.EncodedAudio")
class FramesFifthConfig(FramesConfig):
    """One frame in five, with the same variants."""

    downsampling_factor: Optional[float] = Param(0.2)


@register_class(key=FRAMES_MEAN, component="mamkit.components.features.EncodedAudio")
class FramesMeanConfig(EncodedAudioConfig):
    model_card: str = Param("facebook/wav2vec2-base-960h")
    aggregate: bool = Param(True)


@register_class(
    key=WAVLM_FRAMES_FIFTH, component="mamkit.components.features.EncodedAudio"
)
class WavLMFramesFifthConfig(EncodedAudioConfig):
    """The same as a variant above, whose derived key a task cannot name."""

    model_card: str = Param("patrickvonplaten/wavlm-libri-clean-100h-base-plus")
    downsampling_factor: Optional[float] = Param(0.2)


def encoder(name: str, config: Configuration) -> RegistrationKey:
    """The key of the encoder ``name`` with these values, registered on first use."""
    tags = [name]
    for field, value in config.values.items():
        if isinstance(value, list) and isinstance(value[0], RegistrationKey):
            tags += [f"{i}.{tag}" for i, key in enumerate(value) for tag in key.tags]
        elif isinstance(value, list):
            tags.append(f"{field}:{'-'.join(map(str, value))}")
        else:
            tags.append(f"{field}:{value}")
    key = NAMESPACE.key("encoder", *tags)
    if not Registry.in_registry(key):
        Registry.register_configuration(
            config=config, key=key, component=f"mamkit.components.encoders.{name}"
        )
    return key


def text_bilstm(width: int, layers: List[int], dropout: float) -> RegistrationKey:
    return encoder(
        "TextBiLSTM",
        TextBiLSTMConfig(
            embedding_dim=width, lstm_weights=layers, dropout_rate=dropout
        ),
    )


def audio_bilstm(width: int, layers: List[int], dropout: float) -> RegistrationKey:
    return encoder(
        "AudioBiLSTM",
        AudioBiLSTMConfig(
            embedding_dim=width, lstm_weights=layers, dropout_rate=dropout
        ),
    )


def text_transformer(card: str, dropout: float) -> RegistrationKey:
    return encoder(
        "TextTransformer", TextTransformerConfig(model_card=card, dropout_rate=dropout)
    )


def text_pool(width: int, dropout: float) -> RegistrationKey:
    return encoder(
        "TextPool", TextPoolConfig(embedding_dim=width, dropout_rate=dropout)
    )


def audio_transformer(
    width: int, n_heads: int, ffn_dim: int, dropout: float
) -> RegistrationKey:
    return encoder(
        "AudioTransformer",
        AudioTransformerConfig(
            embedding_dim=width, n_heads=n_heads, ffn_dim=ffn_dim, dropout_rate=dropout
        ),
    )


def csa(width: int, dropout: float) -> RegistrationKey:
    return encoder(
        "CSA",
        CSAConfig(
            embedding_dim=width,
            ffn_dim=2048,
            n_heads=4,
            text_dropout_rate=dropout,
            audio_dropout_rate=dropout,
        ),
    )


def multa(width: int, n_blocks: int, dropout: float) -> RegistrationKey:
    return encoder(
        "MulTA",
        MulTAConfig(
            embedding_dim=width,
            ffn_dim=2048,
            n_blocks=n_blocks,
            text_dropout_rate=dropout,
            audio_dropout_rate=dropout,
        ),
    )


def concat(*encoders: RegistrationKey) -> RegistrationKey:
    return encoder("Concat", ConcatConfig(encoders=list(encoders)))


class Corpus(NamedTuple):
    """One task of one corpus, as an experiment runs it."""

    name: str
    task: str
    split: RegistrationKey
    metrics: Dict[str, RegistrationKey]
    classes: int = 2
    class_weights: Optional[str] = "balanced"
    pair: bool = False


class Experiment:
    """One experiment of a paper, which registers its models and its task.

    The task has the tags ``corpus.name``, ``corpus.task``, and ``tags``, which
    also name its results folder. ``tags`` start with the input mode, the model
    family, and the paper.
    """

    def __init__(self, corpus: Corpus, *tags: str):
        self.corpus = corpus
        self.input_mode = tags[0]
        self.tags = (corpus.name, corpus.task, *tags)

    def classifier(
        self, encoder: RegistrationKey, layers: List[int], *tags: str
    ) -> RegistrationKey:
        """``encoder`` with hidden ``layers`` and one output per class."""
        key = NAMESPACE.key("model", *self.tags, *tags)
        config = ClassifierConfig(
            encoder=encoder,
            head=[*layers, self.corpus.classes],
            pair=self.corpus.pair,
        )
        Registry.register_configuration(
            config=config, key=key, component="mamkit.components.models.Classifier"
        )
        return key

    def ensemble(
        self, text: RegistrationKey, audio: RegistrationKey, layers: List[int]
    ) -> RegistrationKey:
        """A classifier per modality, whose class distributions are averaged."""
        key = NAMESPACE.key("model", *self.tags)
        config = EnsembleConfig(
            text=self.classifier(text, layers, "text-model"),
            audio=self.classifier(audio, layers, "audio-model"),
        )
        Registry.register_configuration(
            config=config, key=key, component="mamkit.components.models.Ensemble"
        )
        return key

    def run(self, encoder: RegistrationKey, layers: List[int], **fields):
        """Registers a classifier and the task that trains it."""
        self.task(self.classifier(encoder, layers), **fields)

    def task(
        self,
        model: RegistrationKey,
        *,
        text: Optional[RegistrationKey] = None,
        audio: Optional[RegistrationKey] = None,
        lr: float,
        weight_decay: float,
        batch_size: int,
        epochs: int,
        seeds: List[int],
        **fields,
    ):
        """Registers the task. ``fields`` are any other fields of ``TaskConfig``."""
        values: Dict = {"class_weights": self.corpus.class_weights, **fields}
        config = TaskConfig(
            loader=NAMESPACE.key(
                "loader", self.corpus.name, self.corpus.task, self.input_mode
            ),
            split=self.corpus.split,
            text=text,
            audio=audio,
            model=model,
            metrics=self.corpus.metrics,
            seeds=seeds,
            optimizer_args={"lr": lr, "weight_decay": weight_decay},
            batch_size=batch_size,
            trainer_args={
                "accelerator": "auto",
                "devices": 1,
                "accumulate_grad_batches": 3,
                "max_epochs": epochs,
            },
            save_path="/".join(("results", *self.tags)),
            **values,
        )
        Registry.register_configuration(
            config=config,
            key=NAMESPACE.key("task", *self.tags),
            component="mamkit.components.tasks.Task",
            run_method="run",
        )
