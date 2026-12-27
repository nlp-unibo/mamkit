"""Split strategy registrations, at least one per corpus."""

from itertools import chain
from typing import List, Optional

from cinnamon.configuration import Configuration, Param, condition
from cinnamon.registry import Namespace, register_class

NAMESPACE = Namespace("mamkit")

ALL_TRAIN_SPLIT = NAMESPACE.key("split", "all-train")
COLUMN_SPLIT = NAMESPACE.key("split", "column")
UKDEBATES_MANCINI_2022_SPLIT = NAMESPACE.key("split", "ukdebates", "mancini-et-al-2022")
MARG_RECORDING_FOLDS_SPLIT = NAMESPACE.key("split", "marg", "recording-folds")
MMUSED_FALLACY_LEAVE_ONE_DIALOGUE_OUT_SPLIT = NAMESPACE.key(
    "split", "mmused-fallacy", "leave-one-dialogue-out"
)
MMUSED_FALLACY_DIALOGUE_FOLDS_SPLIT = NAMESPACE.key(
    "split", "mmused-fallacy", "dialogue-folds"
)
MMUSED_FALLACY_MM_ARGFALLACY_2025_SPLIT = NAMESPACE.key(
    "split", "mmused-fallacy", "mm-argfallacy-2025"
)


@register_class(key=ALL_TRAIN_SPLIT, component="mamkit.components.splits.AllTrain")
class AllTrainConfig(Configuration):
    """Trains on every row, without validation or test sets."""


@register_class(key=COLUMN_SPLIT, component="mamkit.components.splits.ColumnSplit")
class ColumnSplitConfig(Configuration):
    """The sets a column names, such as the ones MM-USED ships."""

    column: str = Param("split", description="Column naming the set of each row")
    train: str = Param("TRAIN")
    val: Optional[str] = Param("VALIDATION", description="None without such a set")
    test: Optional[str] = Param("TEST", description="None without such a set")


@register_class(
    key=UKDEBATES_MANCINI_2022_SPLIT, component="mamkit.components.splits.FoldFiles"
)
class FoldFilesConfig(Configuration):
    """The UKDebates folds of Mancini et al. (2022), published as a JSON file."""

    url: str = Param(
        "https://raw.githubusercontent.com/nlp-unibo/multimodal-am/main/"
        "deasy-speech/prebuilt_folds/aaai2016_all_folds.json",
        description="URL of the JSON file of fold row positions",
    )


class DialogueFoldsConfig(Configuration):
    folds: List[List[str]] = Param(
        min_length=3,
        description="Dialogues of each test set; the next group validates",
    )
    excluded_dialogues: List[str] = Param(
        [], description="Dialogues left out of every fold"
    )

    @condition
    def folds_are_disjoint(self) -> bool:
        """No dialogue belongs to two folds."""
        dialogues = list(chain(*self.folds))
        return len(dialogues) == len(set(dialogues))


@register_class(
    key=MARG_RECORDING_FOLDS_SPLIT, component="mamkit.components.splits.DialogueFolds"
)
class RecordingFoldsConfig(DialogueFoldsConfig):
    """Five M-Arg folds that never divide a recording.

    The pairs of a recording share sentences, and its clips overlap. The groups
    balance the support pairs, and give each test set at least two attack pairs.
    """

    folds: List[List[str]] = Param(
        [
            ["00", "13"],
            ["01", "07", "09", "10", "14"],
            ["02", "06", "08"],
            ["03", "05", "15"],
            ["04", "12", "16"],
        ]
    )


@register_class(
    key=MMUSED_FALLACY_DIALOGUE_FOLDS_SPLIT,
    component="mamkit.components.splits.DialogueFolds",
)
class FallacyFoldsConfig(DialogueFoldsConfig):
    """Five MM-USED-fallacy folds for AFC that never divide a debate.

    The groups balance the six fallacies, so each test set holds all of them.
    The debates of 2024 belong to no group.
    """

    folds: List[List[str]] = Param(
        [
            ["1_1960", "4_1960", "12_1984", "20_1992", "23_1996"]
            + ["28_2000", "35_2008", "41_2016", "43_2016"],
            ["2_1960", "13_1988", "21_1992", "31_2004", "36_2008", "44_2020"],
            ["6_1976", "7_1976", "18_1992", "22_1996", "26_2000", "46_2020"],
            ["3_1960", "5_1976", "9_1980", "10_1984", "25_2000", "32_2004", "45_2020"],
            ["8_1980", "27_2000", "29_2004", "30_2004", "33_2008", "39_2012"]
            + ["42_2016"],
        ]
    )
    excluded_dialogues: List[str] = Param(["47_2024", "48_2024"])


@register_class(
    key=MMUSED_FALLACY_LEAVE_ONE_DIALOGUE_OUT_SPLIT,
    component="mamkit.components.splits.LeaveOneDialogueOut",
)
class LeaveOneDialogueOutConfig(Configuration):
    """One fold per MM-USED-fallacy dialogue, as in Mancini et al. (2024)."""

    excluded_dialogues: List[str] = Param(
        ["47_2024", "48_2024"], description="Dialogues left out of every fold"
    )
    validation_dialogues: int = Param(
        4, ge=1, description="Dialogues drawn as the validation set of each fold"
    )
    seed: Optional[int] = Param(
        None, description="Seed of the validation draw; None uses the global seed"
    )


@register_class(
    key=MMUSED_FALLACY_MM_ARGFALLACY_2025_SPLIT,
    component="mamkit.components.splits.DialogueHoldout",
)
class DialogueHoldoutConfig(Configuration):
    """The train and test sets of the MM-ArgFallacy 2025 shared task."""

    test_dialogues: List[str] = Param(
        ["47_2024", "48_2024"], description="Dialogues of the test set"
    )
