"""Small corpora in the layout of the published ones, and their loaders."""

from pathlib import Path

import pandas as pd

from mamkit.components import loaders

SPEAKERS = {
    "Miliband": (["1 we will act\n", "2 thank you\n"], ["C\n", "N\n"]),
    "Clegg": (["1 fair taxes now\n"], ["C\n"]),
    "Cameron": (["1 good evening\n"], ["N\n"]),
}


def write_ukdebates(root: Path):
    folder = root / "dataset"
    folder.mkdir(parents=True)
    for speaker, (texts, labels) in SPEAKERS.items():
        (folder / f"{speaker}.txt").write_text("".join(texts))
        (folder / f"{speaker}Labels.txt").write_text("".join(labels))


def ukdebates(root, mode="text-only"):
    return loaders.UKDebates(task_name="asd", input_mode=mode, base_data_path=root)


MMUSED_ROWS = pd.DataFrame(
    {
        "dialogue_id": ["d1", "d1", "d2", "d2"],
        "speech": ["we act", "taxes rise", "hello", "good plan"],
        "component": ["Claim", "Premise", "O", "Claim"],
        "split": ["TRAIN", "TRAIN", "VALIDATION", "TEST"],
        "speech_indexes": [[0], [1, 2], [0], [1]],
        "speech_start_time": [[0.0], [0.1, 0.2], [0.0], [0.1]],
        "speech_end_time": [[0.1], [0.2, 0.3], [0.1], [0.2]],
    }
)
LINKS = "id;link;startMin;startSec;endMin;endSec\nd1;u1;0;0;0;0\nd2;u2;0;0;0;0\n"


def mmused(root, task="asd", mode="text-only"):
    return loaders.MMUSED(task_name=task, input_mode=mode, base_data_path=root)


MARG_ROWS = pd.DataFrame(
    {
        "pair_id": ["n000001b07p0002", "n000001b07p0001", "n010099b07p9801"],
        "relation": ["support", "attack", "neither"],
        "relation:confidence": [1.0, 0.85, 0.5],
        "sentence_1": ["Yes.", "Yes.", "c"],
        "sentence_2": ["Yes.", "b", "z"],
    }
)


def write_marg(folder: Path, rows=MARG_ROWS):
    """The M-Arg source files that the loader reads, with two debates."""
    (folder / "annotated dataset").mkdir(parents=True)
    rows.to_csv(folder / "annotated dataset" / "aggregated_dataset.csv", index=False)
    for name in ("timestamps", "split audio"):
        (folder / "data" / name).mkdir(parents=True)
    for debate in ("a_part1", "a_part2"):
        pd.DataFrame(
            [["f0", 0.5, 1.5, "Yes."], ["f1", 1.5, 2.0, "b"], ["f2", 2.5, 2.75, "Yes."]]
        ).to_csv(
            folder / "data" / "timestamps" / f"{debate}_timestamp.csv",
            header=False,
            index=False,
        )
        (folder / "data" / "split audio" / f"{debate}.mp3").touch()


def marg(root, mode="text-audio", confidence=0.85, **kwargs):
    return loaders.MArg(
        task_name="arc",
        input_mode=mode,
        base_data_path=root,
        confidence=confidence,
        **kwargs,
    )
