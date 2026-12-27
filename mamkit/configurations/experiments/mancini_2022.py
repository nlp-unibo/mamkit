"""The experiments of Mancini et al., ArgMining 2022.

Multimodal Argument Mining: A Case Study in Political Debates.
"""

from cinnamon.registry import register

from mamkit.configurations.experiments.parts import (
    FRAMES_MEAN,
    GLOVE_100,
    GLOVE_200,
    MFCC_POOL_5,
    MFCC_POOL_5_5_5,
    MFCC_POOL_10,
    Corpus,
    Experiment,
    audio_bilstm,
    text_bilstm,
)
from mamkit.configurations.metrics import BINARY_F1, MACRO_F1_2_CLASSES
from mamkit.configurations.splits import COLUMN_SPLIT, UKDEBATES_MANCINI_2022_SPLIT


def bilstm(corpus, family, encoder, layers, batch_size=8, epochs=20, **fields):
    mode = "text-only" if family == "bilstm" else "audio-only"
    run = Experiment(corpus, mode, family, "mancini-et-al-2022")
    run.run(
        encoder,
        layers,
        batch_size=batch_size,
        epochs=epochs,
        seeds=[15371, 15372, 15373],
        **fields,
    )


@register
def ukdebates_asd():
    corpus = Corpus(
        "ukdebates",
        "asd",
        split=UKDEBATES_MANCINI_2022_SPLIT,
        metrics={"f1": BINARY_F1},
    )
    train = {"lr": 1e-4, "weight_decay": 5e-4, "batch_size": 16, "epochs": 100}
    encoder = text_bilstm(200, [128, 32], dropout=0.5)
    bilstm(corpus, "bilstm", encoder, [128], text=GLOVE_200, **train)

    train = {"lr": 1e-3, "weight_decay": 5e-3, "epochs": 50}
    encoder = audio_bilstm(46, [64, 32], dropout=0.2)
    bilstm(corpus, "bilstm-mfcc", encoder, [256], audio=MFCC_POOL_5_5_5, **train)

    train = {"lr": 2e-4, "weight_decay": 1e-3, "epochs": 50}
    encoder = audio_bilstm(768, [64, 32], dropout=0.5)
    bilstm(
        corpus,
        "bilstm-transformer",
        encoder,
        [32, 32],
        audio=FRAMES_MEAN,
        **train,
    )


@register
def mmused_asd():
    corpus = Corpus(
        "mmused",
        "asd",
        split=COLUMN_SPLIT,
        metrics={"f1": MACRO_F1_2_CLASSES},
    )
    train = {"lr": 2e-4, "weight_decay": 1e-4, "batch_size": 4}
    encoder = text_bilstm(100, [64, 64], dropout=0.0)
    bilstm(corpus, "bilstm", encoder, [256], text=GLOVE_100, **train)

    train = {"lr": 1e-4, "weight_decay": 5e-3, "class_weights": None}
    encoder = audio_bilstm(46, [64, 32], dropout=0.3)
    bilstm(corpus, "bilstm-mfcc", encoder, [64], audio=MFCC_POOL_5, **train)

    encoder = audio_bilstm(768, [32, 32], dropout=0.0)
    bilstm(
        corpus,
        "bilstm-transformer",
        encoder,
        [128],
        audio=FRAMES_MEAN,
        lr=2e-4,
        weight_decay=1e-4,
    )


@register
def mmused_acc():
    corpus = Corpus(
        "mmused",
        "acc",
        split=COLUMN_SPLIT,
        metrics={"f1": MACRO_F1_2_CLASSES},
        class_weights=None,
    )
    train = {"lr": 1e-3, "weight_decay": 5e-4, "batch_size": 4}
    encoder = text_bilstm(100, [64, 32], dropout=0.3)
    bilstm(corpus, "bilstm", encoder, [64], text=GLOVE_100, **train)

    train = {"lr": 2e-4, "weight_decay": 1e-4}
    encoder = audio_bilstm(46, [128, 32], dropout=0.1)
    bilstm(corpus, "bilstm-mfcc", encoder, [64], audio=MFCC_POOL_10, **train)

    encoder = audio_bilstm(768, [128], dropout=0.0)
    bilstm(
        corpus,
        "bilstm-transformer",
        encoder,
        [256],
        audio=FRAMES_MEAN,
        lr=1e-4,
        weight_decay=5e-4,
    )
