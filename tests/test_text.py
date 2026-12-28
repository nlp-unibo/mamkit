"""Tokenizer, vocabulary, and GloVe reader that replace torchtext."""

import json
import zipfile

import pytest
from conftest import GOLDEN

from mamkit.components.features import VocabularyText
from mamkit.utility import text
from mamkit.utility.text import (
    Vocabulary,
    basic_english,
    build_vocabulary,
    glove_vectors,
)

# Recorded with torchtext 0.18 before its removal.
REFERENCE = json.loads((GOLDEN / "basic_english.json").read_text())


def test_basic_english_matches_torchtext():
    assert [basic_english(text) for text in REFERENCE["corpus"]] == REFERENCE["tokens"]


@pytest.mark.parametrize("min_freq", [1, 2])
def test_build_vocabulary_matches_torchtext(min_freq):
    vocabulary = build_vocabulary(
        REFERENCE["vocabulary_corpus"], basic_english, min_freq=min_freq
    )
    assert vocabulary.get_itos() == REFERENCE[f"vocabulary_min_freq_{min_freq}"]


def test_vocabulary_maps_unknown_tokens_to_unk():
    vocabulary = Vocabulary(["<pad>", "<unk>", "cat"])
    assert vocabulary(["cat", "dog"]) == [2, 1]
    assert len(vocabulary) == 3


LINES = "the 1 2\ncat 3 4\nthe 5 6\n"


@pytest.fixture
def cache(tmp_path):
    with zipfile.ZipFile(tmp_path / "glove.6B.zip", "w") as files:
        files.writestr("glove.6B.50d.txt", LINES)
        files.writestr("glove.6B.100d.txt", "unused 0\n")
    return tmp_path


def test_glove_vectors_extracts_one_file_and_zeroes_unknown_tokens(cache):
    # A word listed twice keeps its last vector, as in torchtext.
    vectors = glove_vectors("glove.6B.50d", ["cat", "dog", "the"], cache=cache)
    assert vectors.tolist() == [[3.0, 4.0], [0.0, 0.0], [5.0, 6.0]]
    assert (cache / "glove.6B.50d.txt").exists()
    assert not (cache / "glove.6B.100d.txt").exists()


def test_glove_vectors_rejects_other_models(cache):
    with pytest.raises(ValueError, match="glove.6B"):
        glove_vectors("fasttext.en.300d", ["cat"], cache=cache)


def test_vocabulary_text_builds_glove_embedding_matrix(cache):
    (cache / "vectors").mkdir()
    (cache / "vectors" / "glove.6B.50d.txt").write_text(LINES)
    featurizer = VocabularyText(
        embedding_model="glove.6B.50d", embedding_path=str(cache / "vectors")
    )
    featurizer.fit(["the cat", "a cat"])
    assert featurizer.vocabulary.get_itos() == ["<pad>", "<unk>", "cat", "a", "the"]
    matrix = featurizer.model_inputs()["embedding_matrix"]
    assert matrix.tolist()[2:] == [[3.0, 4.0], [0.0, 0.0], [5.0, 6.0]]


def test_glove_vectors_never_leave_a_truncated_file(cache, monkeypatch):
    def interrupted(source, target):
        target.write(source.read(4))
        raise KeyboardInterrupt

    monkeypatch.setattr(text.shutil, "copyfileobj", interrupted)
    with pytest.raises(KeyboardInterrupt):
        glove_vectors("glove.6B.50d", ["cat"], cache=cache)
    assert not (cache / "glove.6B.50d.txt").exists()

    monkeypatch.undo()
    vectors = glove_vectors("glove.6B.50d", ["cat"], cache=cache)
    assert vectors.tolist() == [[3.0, 4.0]]


def test_glove_vectors_download_their_archive_once(monkeypatch, tmp_path):
    requested = []

    def fake_download(url, path):
        requested.append(url)
        with zipfile.ZipFile(path, "w") as files:
            files.writestr("glove.6B.50d.txt", LINES)

    monkeypatch.setattr("mamkit.utility.text.download", fake_download)
    url = "https://example.org/glove.6B.zip"
    for _ in range(2):
        glove_vectors("glove.6B.50d", ["cat"], tmp_path / "vectors", url=url)
    assert requested == [url]
