"""Shared fixtures.

Golden files under ``tests/golden`` hold outputs recorded from the code as it
stood before the Cinnamon refactoring. That code has been removed, so the files
are fixed references. A rewritten module must reproduce them from the same
weights and inputs.
"""

from pathlib import Path

import numpy as np
import pytest
import soundfile
import torch as th
from cinnamon.registry import Registry
from corpora import LINKS, MMUSED_ROWS, write_marg, write_ukdebates
from pydub import AudioSegment

import mamkit
from mamkit.components import loaders, splits
from mamkit.utility import data

GOLDEN = Path(__file__).parent / "golden"

#: Small pretrained models with random weights, published for testing.
BERT = "hf-internal-testing/tiny-random-BertModel"
ROBERTA = "hf-internal-testing/tiny-random-RobertaModel"
WAV2VEC = "hf-internal-testing/tiny-random-Wav2Vec2Model"
HUBERT = "hf-internal-testing/tiny-random-HubertModel"


def tensors(value):
    """Turns arrays nested in lists, tuples, and dicts into tensors."""
    if isinstance(value, np.ndarray):
        return th.as_tensor(value)
    if isinstance(value, dict):
        return {key: tensors(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [tensors(item) for item in value]
    return value


def stored(name: str):
    return th.load(GOLDEN / f"{name}.pt")


@pytest.fixture(scope="session")
def audio_files(tmp_path_factory) -> dict:
    """Two short noise clips at 16 kHz and one at 22.05 kHz."""
    directory = tmp_path_factory.mktemp("audio")
    generator = np.random.default_rng(0)
    files = {}
    for name, rate, seconds in [
        ("short", 16_000, 0.5),
        ("long", 16_000, 0.8),
        ("resampled", 22_050, 0.5),
    ]:
        path = directory / f"{name}.wav"
        signal = generator.uniform(-0.5, 0.5, int(rate * seconds)).astype(np.float32)
        soundfile.write(path, signal, rate)
        files[name] = path
    return files


@pytest.fixture(scope="module")
def registry():
    valid, invalid = Registry.build(directory=Path(mamkit.__file__).parent)
    assert not invalid
    return valid


@pytest.fixture
def offline(monkeypatch):
    """Fails any download of a corpus that a test does not replace."""
    serve(monkeypatch, None)


def serve(monkeypatch, download, recordings=None):
    """Replaces the downloads of the loaders and of the splits.

    ``None`` stands for a download that fails the test.
    """

    def unexpected(*args, **kwargs):
        raise AssertionError("downloaded")

    for module in (loaders, splits, data):
        monkeypatch.setattr(module, "download", download or unexpected)
    monkeypatch.setattr(loaders, "youtube_download", recordings or unexpected)


@pytest.fixture
def ukdebates_root(tmp_path):
    write_ukdebates(tmp_path / "UKDebates")
    return tmp_path


@pytest.fixture
def mmused_root(tmp_path):
    folder = tmp_path / "MMUSED"
    folder.mkdir()
    MMUSED_ROWS.to_pickle(folder / "dataset.pkl")
    (folder / "download_links.csv").write_text(LINKS)
    return tmp_path


@pytest.fixture
def marg_root(tmp_path, monkeypatch):
    write_marg(tmp_path / "MArg")
    monkeypatch.setattr(
        loaders.AudioSegment, "from_mp3", lambda path: AudioSegment.silent(4000)
    )
    return tmp_path
