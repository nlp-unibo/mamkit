"""Tokenization, vocabularies, and GloVe vectors for the BiLSTM text models."""

import logging
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, List, Union

import torch as th

from mamkit.utility.data import complete_file, download


def basic_english(line: str) -> List[str]:
    """Lowercases a line, separates punctuation, and splits it on whitespace."""
    line = line.lower()
    # The rules of the basic_english tokenizer in torchtext 0.18, in their order.
    for pattern, replacement in (
        (r"\'", " '  "),
        (r"\"", ""),
        (r"\.", " . "),
        (r"<br \/>", " "),
        (r",", " , "),
        (r"\(", " ( "),
        (r"\)", " ) "),
        (r"\!", " ! "),
        (r"\?", " ? "),
        (r"\;", " "),
        (r"\:", " "),
        (r"\s+", " "),
    ):
        line = re.sub(pattern, replacement, line)
    return line.split()


class Vocabulary:
    """A token index in which every unknown token maps to ``<unk>``."""

    def __init__(self, tokens: Iterable[str]):
        self.itos = list(tokens)
        self.stoi = {token: index for index, token in enumerate(self.itos)}
        self.unknown = self.stoi["<unk>"]

    def __getitem__(self, token: str) -> int:
        return self.stoi.get(token, self.unknown)

    def __call__(self, tokens: Iterable[str]) -> List[int]:
        return [self[token] for token in tokens]

    def __len__(self) -> int:
        return len(self.itos)

    def get_itos(self) -> List[str]:
        return self.itos


def build_vocabulary(
    texts: Iterable[str],
    tokenizer: Callable[[str], List[str]],
    min_freq: int = 1,
) -> Vocabulary:
    """Builds a vocabulary with the special tokens first.

    The other tokens appear at least ``min_freq`` times. They are ordered by
    descending frequency, then lexicographically, as in torchtext 0.18.
    """
    counts = Counter(token for text in texts for token in tokenizer(text))
    tokens = sorted(
        (token for token, count in counts.items() if count >= min_freq),
        key=lambda token: (-counts[token], token),
    )
    specials = ["<pad>", "<unk>"]
    return Vocabulary(specials + [token for token in tokens if token not in specials])


def glove_vectors(
    name: str,
    tokens: List[str],
    cache: Union[str, Path],
    url: str = "https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip",
) -> th.Tensor:
    """Returns one GloVe vector per token, and zeros for tokens without one.

    ``name`` has the form ``glove.6B.<dim>d``. The archive at ``url`` is
    downloaded into ``cache`` once, and only the requested vector file is
    extracted.
    """
    if re.fullmatch(r"glove\.6B\.(?:50|100|200|300)d", name) is None:
        raise ValueError(f"Unsupported embedding model {name!r}: use glove.6B.<dim>d")
    cache = Path(cache)
    path = cache / f"{name}.txt"
    if not path.exists():
        archive = cache / "glove.6B.zip"
        if not archive.exists():
            logging.info(f"Downloading {url}...")
            cache.mkdir(parents=True, exist_ok=True)
            download(url, archive)
        with (
            zipfile.ZipFile(archive) as files,
            files.open(path.name) as source,
            complete_file(path) as partial,
            partial.open("wb") as target,
        ):
            shutil.copyfileobj(source, target)

    wanted = {token: index for index, token in enumerate(tokens)}
    vectors = None
    with path.open("rb") as lines:
        for line in lines:
            word, _, values = line.rstrip().partition(b" ")
            values = values.split(b" ")
            if vectors is None:
                vectors = th.zeros(len(tokens), len(values))
            index = wanted.get(word.decode("utf-8", errors="replace"))
            if index is not None:
                vectors[index] = th.tensor([float(value) for value in values])
    return vectors
