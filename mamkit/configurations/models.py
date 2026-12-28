"""Configurations of the encoders and the models."""

from typing import List

from cinnamon.configuration import Configuration, Param, condition
from cinnamon.registry import RegistrationKey


class TextBiLSTMConfig(Configuration):
    """A BiLSTM stack over token embeddings."""

    embedding_dim: int = Param(ge=1)
    lstm_weights: List[int] = Param(description="Hidden size of each layer")
    dropout_rate: float = Param(0.0, ge=0.0, le=1.0)


class TextTransformerConfig(Configuration):
    model_card: str = Param(description="Hugging Face card of the text model")
    dropout_rate: float = Param(0.0, ge=0.0, le=1.0)
    is_transformer_trainable: bool = Param(False)


class TextPoolConfig(Configuration):
    embedding_dim: int = Param(ge=1)
    dropout_rate: float = Param(0.0, ge=0.0, le=1.0)


class AudioBiLSTMConfig(TextBiLSTMConfig):
    """A BiLSTM stack over audio frames, with the same fields."""


class AttentionConfig(Configuration):
    """Fields of the encoders with attention layers."""

    embedding_dim: int = Param(ge=1)
    ffn_dim: int = Param(ge=1)
    n_heads: int = Param(ge=1, description="Attention heads of each layer")
    positional_dropout_rate: float = Param(0.1, ge=0.0, le=1.0)

    @condition
    def heads_divide_embedding_dim(self) -> bool:
        """Every attention head reads the same share of the embedding."""
        return self.embedding_dim % self.n_heads == 0


class AudioTransformerConfig(AttentionConfig):
    n_layers: int = Param(1, ge=1)
    dropout_rate: float = Param(0.0, ge=0.0, le=1.0)
    encoder_dropout_rate: float = Param(0.1, ge=0.0, le=1.0)


class CSAConfig(AttentionConfig):
    n_layers: int = Param(1, ge=1)
    encoder_dropout_rate: float = Param(0.1, ge=0.0, le=1.0)
    text_dropout_rate: float = Param(0.1, ge=0.0, le=1.0)
    audio_dropout_rate: float = Param(0.1, ge=0.0, le=1.0)


class MulTAConfig(AttentionConfig):
    n_blocks: int = Param(ge=1)
    n_heads: int = Param(4)
    text_dropout_rate: float = Param(0.1, ge=0.0, le=1.0)
    audio_dropout_rate: float = Param(0.1, ge=0.0, le=1.0)
    ffn_dropout_rate: float = Param(0.1, ge=0.0, le=1.0)


class ConcatConfig(Configuration):
    encoders: List[RegistrationKey] = Param(description="Encoders of one sample")


class EnsembleConfig(Configuration):
    text: RegistrationKey = Param(description="Text classifier")
    audio: RegistrationKey = Param(description="Audio classifier")
    lower_bound: float = Param(0.3, ge=0.0, le=1.0)
    upper_bound: float = Param(0.7, ge=0.0, le=1.0)

    @condition
    def bounds_are_ordered(self) -> bool:
        """The text coefficient ranges from the lower to the upper bound."""
        return self.lower_bound <= self.upper_bound


class ClassifierConfig(Configuration):
    """An encoder followed by linear layers separated by ReLU."""

    encoder: RegistrationKey = Param(description="Encoder of one side")
    head: List[int] = Param(
        description="Width of each linear layer; the last is the class count"
    )
    pair: bool = Param(False, description="Encode sides a and b and concatenate")
