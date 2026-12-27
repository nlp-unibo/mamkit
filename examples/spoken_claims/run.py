"""Compares the three input modes: ``python -m spoken_claims.run``."""

from pathlib import Path

from cinnamon.registry import Registry

import mamkit
from spoken_claims.configurations.registrations import AUDIO_TASK, BOTH_TASK, TEXT_TASK


def compare(folder: Path, **overrides) -> dict:
    """The test F1 of each input mode, with results and clips under ``folder``."""
    Registry.build(
        directory=Path(__file__).parent,
        external_directories=[Path(mamkit.__file__).parent],
    )
    scores = {}
    for key in (TEXT_TASK, AUDIO_TASK, BOTH_TASK):
        [mode] = key.tags
        task = Registry.from_key(key, save_path=folder / mode, **overrides)
        scores[mode] = task.run()["test"]["f1"]
    return scores


if __name__ == "__main__":
    for mode, f1 in compare(Path("results")).items():
        print(f"{mode:<10}  {f1['mean']:.3f} ± {f1['std']:.3f}")
