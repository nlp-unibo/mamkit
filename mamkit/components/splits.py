"""Split strategies: each turns the rows of a loader into train, validation,
and test datasets.

A strategy is called with a loader from ``mamkit.components.loaders`` and
returns a list of ``Split``, one per fold. A missing validation or test set is
``None``. Every strategy builds its splits with ``disjoint_split``, so no
sentence of a test set also occurs in the training or validation set.
"""

import json
import logging
import unicodedata
from itertools import chain, compress
from pathlib import Path
from typing import Iterable, List, NamedTuple, Optional

import numpy as np
import pandas as pd

from mamkit.components.datasets import MAMDataset, sides
from mamkit.utility.data import download


class Split(NamedTuple):
    train: MAMDataset
    val: Optional[MAMDataset]
    test: Optional[MAMDataset]


def words(text: Optional[str]) -> str:
    """``text`` without case and punctuation, or an empty string without a text."""
    if not isinstance(text, str):
        return ""
    # Letters, marks, and numbers. A mark is a part of its letter, such as a
    # vowel sign in Devanagari.
    kept = (c if unicodedata.category(c)[0] in "LMN" else " " for c in text.casefold())
    return " ".join("".join(kept).split())


def disjoint_split(
    loader,
    train: pd.DataFrame,
    val: Optional[pd.DataFrame] = None,
    test: Optional[pd.DataFrame] = None,
) -> Split:
    """The datasets of three row subsets, without sentences they share.

    A validation row is left out when the test set holds the same words, and a
    training row when the validation or the test set does. The test set keeps
    every row, so its scores stay comparable. Case and punctuation do not count.
    A pair is left out when either of its sentences recurs. The context of a
    sample and a text without any word, such as a missing one, are not compared.
    """
    columns = [
        side["text"] for side in sides(loader.columns()["inputs"]) if "text" in side
    ]
    held_out, sets = set(), []
    for name, rows in (("test", test), ("validation", val), ("training", train)):
        if rows is None:
            sets.append(None)
            continue
        if rows.empty:
            raise ValueError(f"The {name} set has no rows")
        texts = [set(map(words, row)) - {""} for row in rows[columns].to_numpy()]
        kept = [held_out.isdisjoint(row) for row in texts]
        if not any(kept):
            raise ValueError(f"Every {name} row recurs in the sets held out from it")
        if not all(kept):
            logging.info(f"Left out {kept.count(False)} recurring {name} rows")
        held_out.update(*compress(texts, kept))
        sets.append(loader.dataset(rows[kept]))
    return Split(*reversed(sets))


def dialogue_split(
    loader, data: pd.DataFrame, test: Iterable[str], val: Iterable[str] = ()
) -> Split:
    """The split of ``data`` that tests and validates on whole dialogues."""
    in_test, in_val = (data.dialogue_id.isin(list(names)) for names in (test, val))
    return disjoint_split(
        loader,
        data[~in_test & ~in_val],
        data[in_val] if len(val) else None,
        data[in_test],
    )


class AllTrain:
    """One split that trains on every row, without validation or test sets."""

    def __call__(self, loader) -> List[Split]:
        return [disjoint_split(loader, loader.data)]


class ColumnSplit:
    """One split read from a column that names the set of each row.

    ``val`` or ``test`` is ``None`` for a corpus without that set.
    """

    def __init__(
        self,
        column: str = "split",
        train: str = "TRAIN",
        val: Optional[str] = "VALIDATION",
        test: Optional[str] = "TEST",
    ):
        self.column = column
        self.names = (train, val, test)

    def __call__(self, loader) -> List[Split]:
        data = loader.data
        missing = {*self.names} - {None, *data[self.column]}
        if missing:
            raise ValueError(f"Column {self.column!r} never holds {sorted(missing)}")
        return [
            disjoint_split(
                loader,
                *(
                    None if name is None else data[data[self.column] == name]
                    for name in self.names
                ),
            )
        ]


class FoldFiles:
    """Folds read from a JSON file of row positions, downloaded from ``url``.

    The file maps fold names ending in ``_<number>`` to ``train``,
    ``validation``, and ``test`` lists. Folds follow their number. The file is
    stored in the loader folder under the name it has in ``url``. Each fold must
    cover every row of the loader, because positions computed for other rows
    would select the wrong samples.
    """

    def __init__(self, url: str):
        self.url = url

    def __call__(self, loader) -> List[Split]:
        path = Path(loader.data_path).joinpath(self.url.rsplit("/", 1)[-1])
        if not path.is_file():
            download(url=self.url, file_path=path)
        folds = json.loads(path.read_text())
        data = loader.data
        for name, fold in folds.items():
            positions = sorted(chain(*fold.values()))
            if positions != list(range(len(data))):
                raise ValueError(
                    f"{name} of {path.name} covers {len(positions)} rows, "
                    f"but the loader has {len(data)}"
                )
        return [
            disjoint_split(
                loader,
                *(data.iloc[fold[name]] for name in ("train", "validation", "test")),
            )
            for _, fold in sorted(
                folds.items(), key=lambda item: int(item[0].split("_")[-1])
            )
        ]


class LeaveOneDialogueOut:
    """One fold per dialogue, which is the test set of that fold.

    Each fold draws ``validation_dialogues`` of the remaining dialogues as its
    validation set. ``excluded_dialogues`` are in no fold, so that they can test
    the models that the folds select. Without ``seed``, the draw uses the global
    numpy generator, which the caller seeds.
    """

    def __init__(
        self,
        excluded_dialogues: List[str],
        validation_dialogues: int = 4,
        seed: Optional[int] = None,
    ):
        self.excluded_dialogues = excluded_dialogues
        self.validation_dialogues = validation_dialogues
        self.seed = seed

    def __call__(self, loader) -> List[Split]:
        data = loader.data
        data = data[~data.dialogue_id.isin(self.excluded_dialogues)]
        generator = np.random if self.seed is None else np.random.RandomState(self.seed)
        splits = []
        for dialogue in sorted(set(data.dialogue_id)):
            val = generator.choice(
                sorted(set(data.dialogue_id) - {dialogue}),
                size=self.validation_dialogues,
                replace=False,
            )
            splits.append(dialogue_split(loader, data, [dialogue], val))
        return splits


class DialogueFolds:
    """Cross-validation over fixed groups of dialogues.

    Each group of ``folds`` is the test set of one fold. The next group is its
    validation set, and the first group follows the last. Every dialogue of the
    loader must belong to a group or to ``excluded_dialogues``.
    """

    def __init__(self, folds: List[List[str]], excluded_dialogues: Iterable[str] = ()):
        self.folds = folds
        self.excluded_dialogues = list(excluded_dialogues)

    def __call__(self, loader) -> List[Split]:
        data = loader.data
        data = data[~data.dialogue_id.isin(self.excluded_dialogues)]
        missing = set(data.dialogue_id) - set(chain(*self.folds))
        if missing:
            raise ValueError(f"No fold holds the dialogues {sorted(missing)}")
        return [
            dialogue_split(loader, data, test, val)
            for test, val in zip(self.folds, self.folds[1:] + self.folds[:1])
        ]


class DialogueHoldout:
    """One split that tests on ``test_dialogues`` and trains on the others."""

    def __init__(self, test_dialogues: List[str]):
        self.test_dialogues = test_dialogues

    def __call__(self, loader) -> List[Split]:
        return [dialogue_split(loader, loader.data, self.test_dialogues)]
