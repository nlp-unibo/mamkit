"""The experiments of the MAMKit paper, Mancini et al., ArgMining 2024.

MAMKit: A Comprehensive Multimodal Argument Mining Toolkit. Every corpus runs the
same model families. Its ``Setting`` holds what changes from one to another.
"""

from typing import Dict, List, NamedTuple, Tuple

from cinnamon.registry import RegistrationKey, register

from mamkit.configurations.experiments.parts import (
    BERT_EMBEDDINGS,
    BERT_TOKENS,
    FRAMES,
    FRAMES_FIFTH,
    GLOVE_200,
    MFCC,
    MFCC_POOL_5,
    ROBERTA_TOKENS,
    Corpus,
    Experiment,
    audio_bilstm,
    audio_transformer,
    concat,
    csa,
    multa,
    text_bilstm,
    text_pool,
    text_transformer,
)
from mamkit.configurations.metrics import (
    BINARY_F1,
    MACRO_F1_2_CLASSES,
    MACRO_F1_6_CLASSES,
    SUPPORT_ATTACK_F1,
)
from mamkit.configurations.splits import (
    COLUMN_SPLIT,
    MARG_RECORDING_FOLDS_SPLIT,
    MMUSED_FALLACY_DIALOGUE_FOLDS_SPLIT,
    UKDEBATES_MANCINI_2022_SPLIT,
)


class Setting(NamedTuple):
    """How one corpus runs the experiments.

    ``changes`` maps the leading tags of some experiments, such as ``text-only``
    and ``bilstm``, to the task fields that differ there.
    """

    corpus: Corpus
    mfcc: RegistrationKey
    frames: RegistrationKey
    batch_size: int
    epochs: int
    seeds: List[int]
    changes: Dict[Tuple[str, ...], Dict]
    dropout: bool = True
    multa_blocks: int = 4


@register
def ukdebates_asd():
    corpus = Corpus(
        "ukdebates",
        "asd",
        split=UKDEBATES_MANCINI_2022_SPLIT,
        metrics={"f1": BINARY_F1},
    )
    setting = Setting(
        corpus,
        mfcc=MFCC,
        frames=FRAMES,
        batch_size=16,
        epochs=50,
        seeds=[42, 2024, 666],
        dropout=False,
        changes={
            ("text-only", "bilstm"): {"lr": 1e-4, "weight_decay": 5e-4, "epochs": 100},
            ("text-only", "transformer", "roberta"): {
                "seeds": [42, 2024, 666, 11, 1492]
            },
            ("text-audio", "bilstm-mfcc"): {"lr": 1e-4, "weight_decay": 5e-4},
            ("text-audio", "bilstm-transformer"): {"epochs": 100},
            ("text-audio", "ensemble"): {"batch_size": 4},
            ("text-audio", "multa"): {"batch_size": 4},
        },
    )
    register_families(setting)


@register
def marg_arc():
    corpus = Corpus(
        "marg",
        "arc",
        split=MARG_RECORDING_FOLDS_SPLIT,
        metrics={"f1": SUPPORT_ATTACK_F1},
        classes=3,
        pair=True,
    )
    setting = Setting(
        corpus,
        mfcc=MFCC,
        frames=FRAMES,
        batch_size=8,
        epochs=20,
        seeds=[42, 2024, 666],
        changes={
            ("audio-only", "transformer-encoder"): {"batch_size": 4},
            ("text-audio", "multa"): {"batch_size": 4},
        },
    )
    register_families(setting)


@register
def mmused_asd():
    corpus = Corpus(
        "mmused",
        "asd",
        split=COLUMN_SPLIT,
        metrics={"f1": MACRO_F1_2_CLASSES},
    )
    setting = Setting(
        corpus,
        mfcc=MFCC_POOL_5,
        frames=FRAMES_FIFTH,
        batch_size=4,
        epochs=20,
        seeds=[42, 2024, 666],
        changes={},
    )
    register_families(setting)


@register
def mmused_acc():
    corpus = Corpus(
        "mmused",
        "acc",
        split=COLUMN_SPLIT,
        metrics={"f1": MACRO_F1_2_CLASSES},
        class_weights=None,
    )
    setting = Setting(
        corpus,
        mfcc=MFCC_POOL_5,
        frames=FRAMES_FIFTH,
        batch_size=4,
        epochs=20,
        seeds=[42, 2024, 666],
        multa_blocks=2,
        changes={},
    )
    register_families(setting)


@register
def fallacy_afc():
    corpus = Corpus(
        "mmused-fallacy",
        "afc",
        split=MMUSED_FALLACY_DIALOGUE_FOLDS_SPLIT,
        metrics={"f1": MACRO_F1_6_CLASSES},
        classes=6,
    )
    setting = Setting(
        corpus,
        mfcc=MFCC_POOL_5,
        frames=FRAMES_FIFTH,
        batch_size=8,
        epochs=20,
        seeds=[42, 2024, 666],
        changes={
            ("text-only", "transformer"): {"epochs": 50},
            ("audio-only", "bilstm-mfcc"): {"batch_size": 4},
            ("audio-only", "bilstm-transformer"): {"batch_size": 4},
            ("text-audio", "bilstm-mfcc"): {"batch_size": 4},
            ("text-audio", "multa"): {"batch_size": 4},
        },
    )
    register_families(setting)


def register_families(setting: Setting):
    text_only(setting)
    audio_only(setting)
    text_audio(setting)


def start(setting: Setting, mode: str, family: str, *card: str):
    """The experiment, and its task registration with the values of ``setting``."""
    run = Experiment(setting.corpus, mode, family, "mancini-et-al-2024", *card)
    changes = {
        **setting.changes.get((mode, family), {}),
        **setting.changes.get((mode, family, *card), {}),
    }

    def task(model: RegistrationKey, **fields):
        shared = {
            "batch_size": setting.batch_size,
            "epochs": setting.epochs,
            "seeds": setting.seeds,
        }
        run.task(model, **{**shared, **fields, **changes})

    return run, task


def text_only(setting: Setting):
    run, task = start(setting, "text-only", "bilstm")
    encoder = text_bilstm(200, [128, 32], dropout=0.0)
    model = run.classifier(encoder, [128])
    task(model, text=GLOVE_200, lr=2e-4, weight_decay=1e-4)

    cards = [
        ("bert", "bert-base-uncased", BERT_TOKENS),
        ("roberta", "roberta-base", ROBERTA_TOKENS),
    ]
    for tag, card, tokens in cards:
        run, task = start(setting, "text-only", "transformer", tag)
        encoder = text_transformer(card, dropout=0.2 * setting.dropout)
        model = run.classifier(encoder, [256])
        task(model, text=tokens, lr=1e-3, weight_decay=1e-5)


def audio_only(setting: Setting):
    run, task = start(setting, "audio-only", "bilstm-mfcc")
    encoder = audio_bilstm(46, [64, 32], dropout=0.1 * setting.dropout)
    model = run.classifier(encoder, [128])
    task(model, audio=setting.mfcc, lr=2e-4, weight_decay=1e-3)

    # The one family that keeps its dropout on every corpus.
    run, task = start(setting, "audio-only", "bilstm-transformer")
    encoder = audio_bilstm(768, [64, 32], dropout=0.1)
    model = run.classifier(encoder, [128])
    task(model, audio=setting.frames, lr=2e-4, weight_decay=1e-3)

    run, task = start(setting, "audio-only", "transformer-encoder")
    encoder = audio_transformer(768, 8, 100, dropout=0.2 * setting.dropout)
    model = run.classifier(encoder, [256])
    task(model, audio=setting.frames, lr=1e-3, weight_decay=1e-5)


def text_audio(setting: Setting):
    run, task = start(setting, "text-audio", "bilstm-mfcc")
    encoder = concat(
        text_bilstm(200, [128, 32], dropout=0.0),
        audio_bilstm(46, [64, 32], dropout=0.0),
    )
    model = run.classifier(encoder, [128])
    task(model, text=GLOVE_200, audio=setting.mfcc, lr=2e-4, weight_decay=1e-3)

    run, task = start(setting, "text-audio", "bilstm-transformer")
    dropout = 0.1 * setting.dropout
    encoder = concat(
        text_bilstm(200, [128, 32], dropout), audio_bilstm(768, [64, 32], dropout)
    )
    model = run.classifier(encoder, [128])
    task(model, text=GLOVE_200, audio=setting.frames, lr=1e-4, weight_decay=5e-4)

    cards = [
        ("bert", "bert-base-uncased", BERT_TOKENS),
        ("roberta", "roberta-base", ROBERTA_TOKENS),
    ]
    for tag, card, tokens in cards:
        run, task = start(setting, "text-audio", "mmtransformer", tag)
        dropout = 0.2 * setting.dropout
        encoder = concat(
            text_transformer(card, dropout), audio_bilstm(768, [64, 32], dropout)
        )
        model = run.classifier(encoder, [128])
        task(model, text=tokens, audio=setting.frames, lr=1e-3, weight_decay=5e-4)

    dropout = 0.1 * setting.dropout
    embeddings = {"text": BERT_EMBEDDINGS, "audio": setting.frames}
    optimizer = {"lr": 1e-4, "weight_decay": 1e-3}

    run, task = start(setting, "text-audio", "csa")
    task(run.classifier(csa(768, dropout), [256]), **embeddings, **optimizer)

    run, task = start(setting, "text-audio", "multa")
    encoder = multa(768, setting.multa_blocks, dropout)
    task(run.classifier(encoder, [256]), **embeddings, **optimizer)

    run, task = start(setting, "text-audio", "ensemble")
    model = run.ensemble(
        text_pool(768, dropout), audio_transformer(768, 4, 2048, dropout), [256]
    )
    # An ensemble returns log probabilities.
    task(model, **embeddings, **optimizer, loss="torch.nn.NLLLoss")
