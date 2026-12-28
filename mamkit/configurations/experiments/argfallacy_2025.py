"""The fallacy detection baselines of the MM-ArgFallacy 2025 shared task.

Mancini et al., ArgMining 2025: Overview of MM-ArgFallacy2025 on Multimodal
Argumentative Fallacy Detection and Classification in Political Debates. The
tasks train on the released debates and test on the two debates of 2024. The
shared task has no validation set, so each task scores its last weights.
"""

from cinnamon.registry import register

from mamkit.configurations.experiments.parts import (
    GLOVE_200,
    MFCC_POOL_5,
    ROBERTA_TOKENS,
    WAVLM_FRAMES_FIFTH,
    Corpus,
    Experiment,
    audio_bilstm,
    audio_transformer,
    concat,
    text_bilstm,
    text_transformer,
)
from mamkit.configurations.metrics import BINARY_F1, MACRO_F1_2_CLASSES
from mamkit.configurations.splits import MMUSED_FALLACY_MM_ARGFALLACY_2025_SPLIT


def experiment(encoder, layers, *tags, **fields):
    mode, family, *card = tags
    corpus = Corpus(
        "mmused-fallacy",
        "afd",
        split=MMUSED_FALLACY_MM_ARGFALLACY_2025_SPLIT,
        metrics={"f1": MACRO_F1_2_CLASSES, "binary_f1": BINARY_F1},
    )
    run = Experiment(corpus, mode, family, "argfallacy2025", *card)
    run.run(encoder, layers, seeds=[42, 2024, 666], **fields)


@register
def bilstm_baseline():
    train = {"lr": 2e-4, "epochs": 20}
    text = text_bilstm(200, [128, 32], dropout=0.0)
    fields = {"text": GLOVE_200, "weight_decay": 1e-4, "batch_size": 8, **train}
    experiment(text, [128], "text-only", "bilstm", **fields)

    fields = {"audio": MFCC_POOL_5, "weight_decay": 1e-3, "batch_size": 4, **train}
    audio = audio_bilstm(46, [64, 32], dropout=0.1)
    experiment(audio, [128], "audio-only", "bilstm-mfcc", **fields)

    both = concat(text, audio_bilstm(46, [64, 32], dropout=0.0))
    experiment(both, [128], "text-audio", "bilstm-mfcc", text=GLOVE_200, **fields)


@register
def transformer_baseline():
    train = {"lr": 1e-3, "batch_size": 8}
    text = text_transformer("roberta-base", dropout=0.2)
    fields = {"text": ROBERTA_TOKENS, "weight_decay": 1e-5, "epochs": 50, **train}
    experiment(text, [256], "text-only", "transformer", "roberta", **fields)

    audio = audio_transformer(768, 8, 100, dropout=0.2)
    fields = {"audio": WAVLM_FRAMES_FIFTH, "epochs": 20, **train}
    tags = ("audio-only", "transformer-encoder")
    experiment(audio, [256], *tags, weight_decay=1e-5, **fields)

    both = concat(text, audio_bilstm(768, [64, 32], dropout=0.2))
    fields = {"text": ROBERTA_TOKENS, "weight_decay": 5e-4, **fields}
    experiment(both, [128], "text-audio", "mmtransformer", "roberta", **fields)
