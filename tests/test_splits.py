"""Split strategies on small corpora, offline."""

import json
from itertools import chain

import numpy as np
import pandas as pd
import pytest
from cinnamon.registry import Registry
from conftest import serve
from corpora import MMUSED_ROWS, marg, mmused, ukdebates, write_marg

from mamkit.components.splits import (
    ColumnSplit,
    DialogueFolds,
    DialogueHoldout,
    FoldFiles,
    LeaveOneDialogueOut,
    disjoint_split,
    words,
)
from mamkit.configurations.splits import (
    ALL_TRAIN_SPLIT,
    COLUMN_SPLIT,
    MARG_RECORDING_FOLDS_SPLIT,
    MMUSED_FALLACY_DIALOGUE_FOLDS_SPLIT,
    MMUSED_FALLACY_LEAVE_ONE_DIALOGUE_OUT_SPLIT,
    MMUSED_FALLACY_MM_ARGFALLACY_2025_SPLIT,
    UKDEBATES_MANCINI_2022_SPLIT,
    RecordingFoldsConfig,
)

pytestmark = pytest.mark.usefixtures("offline")


def sizes(split):
    return [None if part is None else len(part) for part in split]


def test_all_train_split(registry, ukdebates_root):
    loader = ukdebates(ukdebates_root)
    [split] = Registry.from_key(ALL_TRAIN_SPLIT)(loader)
    assert sizes(split) == [4, None, None]


def test_mmused_split_reads_the_split_column(registry, mmused_root):
    [split] = Registry.from_key(COLUMN_SPLIT)(mmused(mmused_root))
    assert sizes(split) == [2, 1, 1]
    assert split.test.inputs["text"] == ["good plan"]


FOLDS = {
    "fold_10": {"train": [2, 3], "validation": [1], "test": [0]},
    "fold_2": {"train": [0, 1], "validation": [2], "test": [3]},
}


def test_a_corpus_without_a_validation_set_names_none(mmused_root):
    rows = MMUSED_ROWS.assign(split=["TRAIN", "TRAIN", "TRAIN", "TEST"])
    rows.to_pickle(mmused_root / "MMUSED" / "dataset.pkl")
    loader = mmused(mmused_root)
    # An absent set failed later, with a KeyError about the text column.
    with pytest.raises(ValueError, match=r"never holds \['VALIDATION'\]"):
        ColumnSplit()(loader)
    assert sizes(ColumnSplit(val=None)(loader)[0]) == [3, None, 1]


def test_a_held_out_dialogue_must_exist():
    with pytest.raises(ValueError, match="The test set has no rows"):
        DialogueHoldout(["47_2024"])(Dialogues(["a", "b"]))


def test_fold_files_follow_fold_numbers(registry, ukdebates_root, monkeypatch):
    def fake_download(url, file_path):
        assert url.endswith("/aaai2016_all_folds.json")
        file_path.write_text(json.dumps(FOLDS))

    serve(monkeypatch, fake_download)
    strategy = Registry.from_key(UKDEBATES_MANCINI_2022_SPLIT)
    splits = strategy(ukdebates(ukdebates_root))
    assert [split.test.inputs["text"] for split in splits] == [
        ["good evening\n"],
        ["we will act\n"],
    ]
    # The file is kept under its own name and read again without a download.
    assert (ukdebates_root / "UKDebates" / "aaai2016_all_folds.json").is_file()
    serve(monkeypatch, None)
    assert len(strategy(ukdebates(ukdebates_root))) == 2


class Dialogues:
    """A loader stand-in with one sentence per dialogue."""

    def __init__(self, dialogues, texts=None):
        texts = dialogues if texts is None else texts
        self.data = pd.DataFrame({"dialogue_id": dialogues, "text": texts})

    def columns(self):
        return {"inputs": {"text": "text"}, "context": None, "label": "text"}

    def dataset(self, df):
        return sorted(set(df.dialogue_id))


DIALOGUES = [f"{index}_2020" for index in range(8)] + ["47_2024", "48_2024"]


def test_recurring_sentences_stay_only_in_the_later_set():
    texts = ["Yes.", "taxes rise", "we vote", "taxes rise!", "HELLO", "yes", "hello"]
    loader = Dialogues(range(7), texts)
    loader.dataset = lambda rows: list(rows.text)
    data = loader.data
    split = disjoint_split(loader, data[:3], data[3:5], data[5:])
    # Case and punctuation do not count, and the test set keeps every row.
    assert split == (["we vote"], ["taxes rise!"], ["yes", "hello"])


@pytest.mark.parametrize("missing", ["", " ", None, float("nan"), "..."])
def test_missing_transcripts_do_not_count_as_one_recurring_sentence(missing):
    loader = Dialogues(["a", "b", "c"], [missing] * 3)
    split = DialogueFolds([["a"], ["b"], ["c"]])(loader)[0]
    assert split == (["c"], ["b"], ["a"])


def test_vowel_signs_distinguish_two_sentences():
    # They are marks, not letters, so a comparison of letters alone drops them.
    assert words("की") != words("का")
    assert words("Yes, it's 5%.") == "yes it s 5"


def test_a_pair_is_left_out_when_either_sentence_recurs(tmp_path):
    rows = pd.DataFrame(
        {
            "pair_id": ["n000001b07p0001", "n010001b07p0001", "n010001b07p0102"],
            "relation": "neither",
            "relation:confidence": 1.0,
            "sentence_1": ["a", "b", "c"],
            "sentence_2": ["d", "D.", "e"],
        }
    )
    write_marg(tmp_path / "MArg", rows)
    loader = marg(tmp_path, "text-only")
    split = disjoint_split(loader, loader.data[1:], test=loader.data[:1])
    assert split.train.inputs["a"]["text"] == ["c"]
    assert split.val is None


def test_a_set_without_any_sentence_of_its_own_is_rejected():
    loader = Dialogues(["a", "b", "c"], ["yes", "no", "Yes!"])
    with pytest.raises(ValueError, match="Every training row"):
        DialogueFolds([["a"], ["b"], ["c"]])(loader)


def test_marg_folds_never_divide_a_recording(registry):
    strategy = Registry.from_key(MARG_RECORDING_FOLDS_SPLIT)
    recordings = [f"{index:02d}" for index in range(17) if index != 11]
    folds = strategy(Dialogues(recordings))
    assert sorted(sum((fold.test for fold in folds), [])) == recordings
    for train, val, test in folds:
        assert sorted(train + val + test) == recordings
    with pytest.raises(ValueError, match=r"No fold holds the dialogues \['11'\]"):
        strategy(Dialogues(["11"]))


def test_fallacy_folds_hold_every_debate_but_the_shared_task(registry):
    strategy = Registry.from_key(MMUSED_FALLACY_DIALOGUE_FOLDS_SPLIT)
    debates = sorted(chain(*strategy.folds))
    folds = strategy(Dialogues([*debates, "47_2024", "48_2024"]))
    assert len(debates) == 35
    assert sorted(chain(*(fold.test for fold in folds))) == debates
    assert all(sorted(chain(*fold)) == debates for fold in folds)


def test_recording_folds_must_be_disjoint():
    folds = RecordingFoldsConfig(folds=[["00"], ["01"], ["00", "02"]])
    assert not folds.validate_conditions(strict=False).passed


def test_leave_one_dialogue_out_folds(registry):
    strategy = Registry.from_key(MMUSED_FALLACY_LEAVE_ONE_DIALOGUE_OUT_SPLIT)
    np.random.seed(0)
    splits = strategy(Dialogues(DIALOGUES))
    assert [test for _, _, test in splits] == [[d] for d in DIALOGUES[:8]]
    for train, val, test in splits:
        assert len(val) == 4
        assert not set(train) & set(val)
        # The shared-task test set stays unseen, so it can test the chosen model.
        assert set(train) | set(val) | set(test) == set(DIALOGUES[:8])
    np.random.seed(0)
    assert strategy(Dialogues(DIALOGUES)) == splits


def test_leave_one_dialogue_out_seed_fixes_the_draw():
    strategy = LeaveOneDialogueOut(["47_2024", "48_2024"], seed=3)
    np.random.seed(0)
    first = strategy(Dialogues(DIALOGUES))
    np.random.seed(1)
    assert strategy(Dialogues(DIALOGUES)) == first


def test_mm_argfallacy_2025_split_is_registered(registry):
    # #3: this split raised a KeyError when requested by name.
    strategy = Registry.from_key(MMUSED_FALLACY_MM_ARGFALLACY_2025_SPLIT)
    [split] = strategy(Dialogues(DIALOGUES))
    assert split.train == DIALOGUES[:8]
    assert split.val is None
    assert split.test == ["47_2024", "48_2024"]


def test_fold_files_reject_folds_of_other_rows(ukdebates_root):
    folds = {"fold_0": {"train": [0, 1], "validation": [2], "test": [4]}}
    path = ukdebates_root / "UKDebates" / "folds.json"
    path.write_text(json.dumps(folds))
    with pytest.raises(ValueError, match="fold_0 of folds.json"):
        FoldFiles("https://example.org/folds.json")(ukdebates(ukdebates_root))
