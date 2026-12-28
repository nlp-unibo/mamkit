"""Loaders that download a corpus and turn its rows into a ``MAMDataset``.

A loader exposes ``data``, one table row per sample, and ``dataset``, which
turns any subset of those rows into a ``MAMDataset`` for its input mode. Split
strategies in ``mamkit.components.splits`` choose the subsets.
"""

import logging
import shutil
import tarfile
from functools import cached_property
from itertools import chain
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from pydub import AudioSegment
from tqdm import tqdm

from mamkit.components.datasets import MAMDataset, map_sides, sides
from mamkit.utility.data import (
    build_once,
    download,
    export_clip,
    extract_zip,
    trimmed_recording,
    youtube_download,
)


class Loader:
    """Shared fields and the conversion from table rows to a ``MAMDataset``.

    A subclass sets ``folder_name`` and ``tasks``. Its ``rows`` method builds the
    table, and its ``columns`` method names the table columns of each modality,
    of their context, and of the label.

    Some corpora annotate one utterance more than once. ``data`` keeps the first
    annotation of each utterance, or all of them without ``drop_duplicates``.
    """

    folder_name: str
    tasks: tuple

    def __init__(
        self,
        task_name: str,
        input_mode: str,
        base_data_path: Optional[str] = None,
        drop_duplicates: bool = True,
    ):
        if task_name not in self.tasks:
            raise ValueError(f"{type(self).__name__} supports tasks {self.tasks}")
        modalities = {
            "text-only": ("text",),
            "audio-only": ("audio",),
            "text-audio": ("text", "audio"),
        }
        if input_mode not in modalities:
            raise ValueError(f"Input mode must be one of {list(modalities)}")
        self.task_name = task_name
        self.input_mode = input_mode
        self.modalities = modalities[input_mode]
        self.drop_duplicates = drop_duplicates
        base = Path.cwd() if base_data_path is None else Path(base_data_path)
        self.data_path = base.joinpath(self.folder_name).resolve()

    @property
    def needs_audio(self) -> bool:
        return "audio" in self.modalities

    def columns(self) -> Dict:
        """``{"inputs": ..., "context": ..., "label": ...}`` column names.

        ``inputs`` and ``context`` map a modality to a column, or ``a`` and
        ``b`` to such dictionaries. ``context`` may be ``None``.
        """
        raise NotImplementedError

    def rows(self) -> pd.DataFrame:
        """One row per annotation, including the repeated ones."""
        raise NotImplementedError

    @cached_property
    def data(self) -> pd.DataFrame:
        """One row per sample.

        An utterance is identified by its clips, or by its text in a corpus
        without audio. Two utterances with the same words are not duplicates.
        """
        rows = self.rows()
        if not self.drop_duplicates:
            return rows
        names = [
            side.get("audio", side.get("text"))
            for side in sides(self.columns()["inputs"])
        ]
        return rows[~rows[names].astype(str).duplicated()].reset_index(drop=True)

    def dataset(self, df: pd.DataFrame) -> MAMDataset:
        """The rows ``df`` of ``data`` as a dataset for the input mode."""
        columns = self.columns()

        def pick(names: Dict) -> Dict:
            return {
                modality: list(df[column])
                for modality, column in names.items()
                if modality in self.modalities
            }

        context = columns["context"]
        return MAMDataset(
            inputs=map_sides(pick, columns["inputs"]),
            labels=list(df[columns["label"]]),
            context=map_sides(pick, context) if context is not None else None,
            rows=list(df.index),
        )


class DownloadedLoader(Loader):
    """A loader that downloads its corpus on first use.

    A subclass sets ``archive_url``, the address of a zip archive. The argument
    of the same name replaces it, for example with a mirror.
    """

    archive_url: str

    def __init__(self, *args, archive_url: Optional[str] = None, **kwargs):
        super().__init__(*args, **kwargs)
        if archive_url is not None:
            self.archive_url = archive_url
        build_once(self.data_path, self.download)

    def download(self, target: Path):
        """Writes the corpus into the folder ``target``."""
        extract_zip(self.archive_url, target)


def window_start(position: int, window: int) -> int:
    """The first of the ``window`` items before ``position``; 0 when ``window`` < 0."""
    return 0 if window < 0 else max(position - window, 0)


class UKDebates(DownloadedLoader):
    """UKDebates, from Lippi and Torroni, AAAI 2016.

    Argument Mining from Speech: Detecting Claims in Political Debates.
    """

    folder_name = "UKDebates"
    tasks = ("asd",)
    archive_url = (
        "https://zenodo.org/api/records/25722319/files/dataset_aaai2016.tgz/content"
    )
    speakers = ("Miliband", "Clegg", "Cameron")

    def download(self, target: Path):
        logging.info(f"Downloading {self.folder_name} data...")
        archive = target.joinpath(f"{self.folder_name}.tar.gz")
        download(url=self.archive_url, file_path=archive)
        with tarfile.open(archive) as files:
            # The data filter rejects absolute paths and links out of the folder.
            if hasattr(tarfile, "data_filter"):
                files.extractall(target, filter="data")
            else:  # pragma: no cover, Python 3.10 before 3.10.12
                files.extractall(target)
        archive.unlink()

    def columns(self):
        return {
            "inputs": {"text": "texts", "audio": "audio"},
            "context": None,
            "label": "labels",
        }

    def rows(self) -> pd.DataFrame:
        rows = []
        folder = self.data_path.joinpath("dataset")
        for speaker in self.speakers:
            texts = (
                folder.joinpath(f"{speaker}.txt").read_text("utf-8").splitlines(True)
            )
            labels = folder.joinpath(f"{speaker}Labels.txt").read_text("utf-8")
            labels = labels.splitlines()
            for index, (text, label) in enumerate(zip(texts, labels)):
                rows.append(
                    {
                        "texts": " ".join(text.split(" ")[1:]),
                        "audio": folder.joinpath("audio", speaker, f"{index + 1}.wav"),
                        "labels": 1 if label.strip() == "C" else 0,
                    }
                )
        return pd.DataFrame(rows)


class USDebates(DownloadedLoader):
    """The construction that MM-USED and MM-USED-fallacy share.

    The archive holds a table of sentences and the links of the debate videos.
    An input mode that reads audio also downloads the recordings and cuts one
    clip per sentence. ``parts`` lists the column prefixes that hold sentences.
    """

    parts: tuple

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audio_path = self.data_path.joinpath("audio_recordings")
        self.clips_path = self.data_path.joinpath("clips")
        self.dataset_path = self.data_path.joinpath("dataset.pkl")

        if self.needs_audio:
            build_once(self.clips_path, self.build_clips)

    def build_clips(self, target: Path):
        """Downloads the debate recordings and cuts one clip per sentence."""
        links = pd.read_csv(self.data_path.joinpath("download_links.csv"), sep=";")
        youtube_download(
            save_path=self.audio_path,
            debate_ids=links.id.values,
            debate_urls=links.link.values,
        )
        df = pd.read_pickle(self.dataset_path)
        for dialogue_id in tqdm(sorted(set(df.dialogue_id)), desc="Building clips"):
            recording = trimmed_recording(dialogue_id, self.audio_path, links)
            for _, row in df[df.dialogue_id == dialogue_id].iterrows():
                for part in self.parts:
                    for index, start, end in zip(
                        row[f"{part}_indexes"],
                        row[f"{part}_start_time"],
                        row[f"{part}_end_time"],
                    ):
                        path = target.joinpath(dialogue_id, f"{index}.wav")
                        export_clip(recording, path, start, end)
        shutil.rmtree(self.audio_path)

    def clip_paths(self, df: pd.DataFrame, part: str) -> list:
        """The clips of the sentences that each row of ``df`` holds in ``part``."""
        return [
            [self.clips_path.joinpath(dialogue, f"{index}.wav") for index in indexes]
            for dialogue, indexes in zip(df.dialogue_id, df[f"{part}_indexes"])
        ]


class MMUSED(USDebates):
    """MM-USED, from Mancini et al., ArgMining 2022.

    Multimodal Argument Mining: A Case Study in Political Debates.
    """

    folder_name = "MMUSED"
    tasks = ("asd", "acc")
    parts = ("speech",)
    # Zenodo answers 403 for record archives, so the loaders fetch the file.
    archive_url = "https://zenodo.org/api/records/14938592/files/MMUSED.zip/content"

    def columns(self):
        return {
            "inputs": {"text": "speech", "audio": "speech_paths"},
            "context": None,
            "label": "component",
        }

    def rows(self) -> pd.DataFrame:
        df = pd.read_pickle(self.dataset_path)
        df["speech_paths"] = self.clip_paths(df, "speech")

        if self.task_name == "acc":
            df = df[df.component.isin(["Premise", "Claim"])].copy()
            df["component"] = (df.component == "Claim").astype(int)
        else:
            df["component"] = df.component.isin(["Premise", "Claim"]).astype(int)
        return df


class MMUSEDFallacy(USDebates):
    """MM-USED-fallacy, from Mancini et al., EACL 2024.

    Multimodal Fallacy Classification in Political Debates. The ``afc`` task
    classifies fallacious snippets, and the ``afd`` task detects fallacious
    sentences. With ``with_context``, each input carries up to
    ``context_window`` previous sentences of its dialogue as context.

    The two dialogues of the MM-ArgFallacy 2025 test set also list snippets
    without a fallacy. ``afc`` leaves them out, and ``afd`` labels them 0.
    """

    folder_name = "MMUSED-fallacy"
    tasks = ("afc", "afd")
    parts = ("dialogue", "snippet")
    archive_url = (
        "https://zenodo.org/api/records/17143462/files/MMUSED-fallacy.zip/content"
    )
    #: The fallacy categories, in the order of their class indices.
    fallacies = (
        "AppealtoEmotion",
        "AppealtoAuthority",
        "AdHominem",
        "FalseCause",
        "Slipperyslope",
        "Slogans",
    )

    def __init__(
        self, *args, with_context: bool = False, context_window: int = 3, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.with_context = with_context
        self.context_window = context_window

    def columns(self):
        if self.task_name == "afc":
            inputs = {"text": "snippet", "audio": "snippet_paths"}
            context = {"text": "dialogue", "audio": "dialogue_paths"}
            label = "fallacy"
        else:
            inputs = {"text": "sentence", "audio": "sentence_path"}
            context = {"text": "context", "audio": "context_paths"}
            label = "label"
        return {
            "inputs": inputs,
            "context": context if self.with_context else None,
            "label": label,
        }

    def rows(self) -> pd.DataFrame:
        df = pd.read_pickle(self.dataset_path)
        return self.afc_data(df) if self.task_name == "afc" else self.afd_data(df)

    def afc_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """One row per fallacy, with the dialogue sentences before it as context."""
        df = df[df.fallacy.notna()].copy()
        df["dialogue_paths"] = self.clip_paths(df, "dialogue")
        df["snippet_paths"] = self.clip_paths(df, "snippet")
        rows = []
        for _, row in df.iterrows():
            start = min(row["snippet_indexes"])
            kept = [
                position
                for position, index in enumerate(row["dialogue_indexes"])
                if index < start
            ]
            kept = kept[window_start(len(kept), self.context_window) :]
            sentences = [row["dialogue_sentences"][position] for position in kept]
            rows.append(
                {
                    "dialogue_indexes": [row["dialogue_indexes"][p] for p in kept],
                    "dialogue_sentences": sentences,
                    "dialogue": " ".join(sentences),
                    "dialogue_id": row["dialogue_id"],
                    "dialogue_paths": [row["dialogue_paths"][p] for p in kept],
                    "snippet_indexes": row["snippet_indexes"],
                    "snippet_sentences": row["snippet_sentences"],
                    "snippet": row["snippet"],
                    "snippet_paths": row["snippet_paths"],
                    "fallacy": self.fallacies.index(row["fallacy"]),
                }
            )
        return pd.DataFrame(rows)

    def afd_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """One row per dialogue sentence, labelled 1 when a fallacy holds it."""
        rows = []
        for dialogue_id, dialogue in df.groupby("dialogue_id"):
            sentences = {
                index: sentence
                for part in self.parts
                for index, sentence in zip(
                    chain(*dialogue[f"{part}_indexes"]),
                    chain(*dialogue[f"{part}_sentences"]),
                )
            }
            fallacious = set(chain(*dialogue[dialogue.fallacy.notna()].snippet_indexes))
            indexes = sorted(sentences)
            for position, index in enumerate(indexes):
                past = indexes[window_start(position, self.context_window) : position]
                folder = self.clips_path.joinpath(dialogue_id)
                rows.append(
                    {
                        "context_paths": [folder.joinpath(f"{i}.wav") for i in past],
                        "context": " ".join(sentences[i] for i in past),
                        "sentence": sentences[index],
                        "sentence_path": folder.joinpath(f"{index}.wav"),
                        "label": int(index in fallacious),
                        "dialogue_id": dialogue_id,
                        "filename": dialogue.filename.values[0],
                    }
                )
        return pd.DataFrame(rows)


def pair_clips(pair_id: str) -> Tuple[str, str]:
    """The clip names of the two sentences that an M-Arg ``pair_id`` names.

    ``n160434b07p3539`` holds the debate 16, the sentence 0434 in the middle of
    the annotated context, and the last two digits of both sentences, which lie
    within a few sentences of the middle one. The clips are ``a160435`` and
    ``a160439``.
    """
    middle = int(pair_id[3:7])

    def clip(digits: str) -> str:
        # The closest sentence to the middle one that ends with these digits.
        offset = (int(digits) - middle + 50) % 100 - 50
        return f"a{pair_id[1:3]}{middle + offset:04d}"

    return clip(pair_id[-4:-2]), clip(pair_id[-2:])


class MArg(DownloadedLoader):
    """M-Arg, from Mestre et al., ArgMining 2021.

    M-Arg: Multimodal Argument Mining Dataset for Political Debates with Audio
    and Transcripts. Pairs of sentences are kept when their annotation
    confidence reaches ``confidence``.

    Each clip spans its sentence and up to ``clip_buffer`` seconds before and
    after it, at the rate of the recording. The clips of each buffer are cut
    once, in a folder of their own, for an input mode that reads audio.
    """

    folder_name = "MArg"
    tasks = ("arc",)
    archive_url = (
        "https://zenodo.org/api/records/5653504/files/"
        "rafamestre/m-arg_multimodal-argumentation-dataset-v1.0.0.zip/content"
    )
    #: The relations, in the order of their class indices.
    relations = ("neither", "support", "attack")

    def __init__(
        self,
        *args,
        confidence: float,
        clip_buffer: float = 2.0,
        **kwargs,
    ):
        if confidence not in (0.85, 1.0):
            raise ValueError("MArg confidence must be 0.85 or 1.0")
        super().__init__(*args, **kwargs)
        self.confidence = confidence
        self.clip_buffer = clip_buffer
        self.clips_path = self.data_path.joinpath(f"audio_clips_buffer-{clip_buffer:g}")

        if self.needs_audio:
            build_once(self.clips_path, self.build_clips)

    def download(self, target: Path):
        super().download(target)
        # The archive holds one folder, named after its commit.
        [source] = target.glob("*m-arg_multimodal-argumentation-dataset*")
        shutil.copytree(source, target, dirs_exist_ok=True)
        shutil.rmtree(source)

    def build_clips(self, target: Path):
        """Cuts one clip per sentence that the timestamp files list.

        A clip name such as ``a160434`` holds the position of the timestamp file
        in alphabetical order and the position of the sentence in that file.
        """
        folder = self.data_path.joinpath("data")
        files = sorted(folder.joinpath("timestamps").glob("*_timestamp.csv"))
        for debate, path in enumerate(tqdm(files, desc="Building clips")):
            name = path.name.replace("_timestamp.csv", ".mp3")
            recording = AudioSegment.from_mp3(folder.joinpath("split audio", name))
            df = pd.read_csv(path, header=None, names=["id", "start", "end", "text"])
            for index, row in enumerate(df.itertuples()):
                # A sentence that starts within the buffer keeps its own start.
                early = row.start < self.clip_buffer
                export_clip(
                    recording,
                    target.joinpath(f"a{debate:02d}{index:04d}.wav"),
                    row.start if early else row.start - self.clip_buffer,
                    row.end + self.clip_buffer,
                )

    def columns(self):
        return {
            "inputs": {
                "a": {"text": "sentence_1", "audio": "sentence_1_audio_path"},
                "b": {"text": "sentence_2", "audio": "sentence_2_audio_path"},
            },
            "context": None,
            "label": "relation",
        }

    def rows(self) -> pd.DataFrame:
        """The annotated pairs with at least ``confidence``, with their clips.

        ``dialogue_id`` holds the two digits that name the recording of a pair.
        """
        df = pd.read_csv(
            self.data_path.joinpath("annotated dataset", "aggregated_dataset.csv")
        )
        df = df[df["relation:confidence"] >= self.confidence].reset_index(drop=True)
        clips = [pair_clips(pair_id) for pair_id in df.pair_id]
        for side, names in zip(("sentence_1", "sentence_2"), zip(*clips)):
            df[f"{side}_audio_path"] = [
                self.clips_path.joinpath(f"{name}.wav") for name in names
            ]
        df["dialogue_id"] = df.pair_id.str[1:3]
        df["relation"] = df.relation.map(self.relations.index)
        return df


class Toy(Loader):
    """A synthetic text corpus that checks a setup without any download.

    Each text holds random filler words and one cue word, ``good`` for label 1
    and ``bad`` for label 0. The ``split`` column assigns 60% of the rows to
    training and 20% each to validation and test.
    """

    folder_name = "Toy"
    tasks = ("toy",)
    filler = ("the", "a", "debate", "policy", "tax", "vote", "plan", "now")

    def __init__(self, *args, size: int = 200, seed: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        if self.input_mode != "text-only":
            raise ValueError("The toy corpus has text only")
        self.size = size
        self.seed = seed

    def columns(self):
        return {"inputs": {"text": "text"}, "context": None, "label": "label"}

    def rows(self) -> pd.DataFrame:
        generator = np.random.default_rng(self.seed)
        labels = generator.integers(0, 2, self.size)
        texts = []
        for label in labels:
            words = list(generator.choice(self.filler, size=5))
            words.insert(generator.integers(0, 6), "good" if label else "bad")
            texts.append(" ".join(words))
        train, val = int(0.6 * self.size), int(0.8 * self.size)
        splits = ["TRAIN"] * train + ["VALIDATION"] * (val - train)
        splits += ["TEST"] * (self.size - val)
        return pd.DataFrame({"text": texts, "label": labels.tolist(), "split": splits})
