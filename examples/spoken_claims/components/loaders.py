"""A corpus of short utterances, generated on first use."""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile

from mamkit.components.loaders import Loader
from mamkit.utility.data import build_once


class SpokenClaims(Loader):
    """Utterances that are a claim (1) or not (0), with a synthetic voice.

    Half of the utterances carry their label in a word, ``must`` or ``maybe``,
    and half in the intonation, which falls for a claim and rises otherwise. The
    other modality of each utterance is neutral, so neither one is sufficient.
    """

    folder_name = "SpokenClaims"
    tasks = ("asd",)
    sample_rate = 16000

    def __init__(self, size: int = 400, seed: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.size = size
        self.seed = seed
        self.clips_path = self.data_path.joinpath(f"clips_size-{size}_seed-{seed}")
        if self.needs_audio:
            build_once(self.clips_path, self.build_clips)

    def columns(self):
        return {
            "inputs": {"text": "text", "audio": "clip"},
            "context": None,
            "label": "label",
        }

    def rows(self) -> pd.DataFrame:
        generator = np.random.default_rng(self.seed)
        rows = []
        for index in range(self.size):
            label = int(generator.integers(2))
            in_words = bool(generator.integers(2))
            cue = ("maybe", "must") if in_words else ("will", "will")
            verb = generator.choice(["cut", "raise", "fix"])
            noun = generator.choice(["taxes", "rents", "wages", "fares", "tariffs"])
            year = generator.integers(2030, 2070)
            rows.append(
                {
                    "text": f"we {cue[label]} {verb} {noun} in {year}",
                    "clip": self.clips_path.joinpath(f"{index}.wav"),
                    # Pitch at the start and at the end of the utterance, in Hz.
                    "pitch": (300, 300)
                    if in_words
                    else ((200, 400), (400, 200))[label],
                    "label": label,
                }
            )
        data = pd.DataFrame(rows)
        train, validation = int(0.6 * self.size), int(0.2 * self.size)
        test = self.size - train - validation
        data["split"] = (
            ["TRAIN"] * train + ["VALIDATION"] * validation + ["TEST"] * test
        )
        return data

    def build_clips(self, target: Path):
        """Writes half a second of a gliding tone per utterance."""
        generator = np.random.default_rng(self.seed)
        for row in self.data.itertuples():
            pitch = np.linspace(*row.pitch, self.sample_rate // 2)
            signal = 0.3 * np.sin(2 * np.pi * np.cumsum(pitch) / self.sample_rate)
            signal += generator.normal(0, 0.01, signal.shape)
            soundfile.write(target / row.clip.name, signal, self.sample_rate)
