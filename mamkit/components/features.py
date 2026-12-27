"""Featurizers turn the inputs of one modality into model inputs.

A featurizer replaces a processor and its collator. ``fit`` reads the training
inputs, ``transform`` precomputes features, ``collate`` pads a batch, and
``model_inputs`` returns what the model needs from the fitted featurizer. The
featurizers with a pretrained model or MFCCs compute each distinct input once
and reuse it in later transforms, so the splits and seeds of a task share it.
``fit``, ``transform``, and ``collate`` apply featurizers to a
``MAMDataset``, one featurizer per modality, with the same featurizer for
side ``a`` and side ``b``.
"""

import logging
import pickle
from itertools import compress
from pathlib import Path
from typing import Dict, Hashable, Iterable, List, Optional, Union

import librosa
import numpy as np
import soundfile
import torch as th
from torch.nn.utils.rnn import pad_sequence
from torchaudio.functional import resample
from tqdm import tqdm
from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer

from mamkit.components.datasets import MAMDataset, map_sides, sides
from mamkit.utility.data import complete_file
from mamkit.utility.text import basic_english, build_vocabulary, glove_vectors


def resolve_device(device: Optional[str]) -> th.device:
    """The torch device named ``device``, or the GPU if there is one for ``None``."""
    if device is None:
        device = "cuda" if th.cuda.is_available() else "cpu"
    return th.device(device)


def pad(tensors: List[th.Tensor]) -> Dict[str, th.Tensor]:
    """Pads tensors along their first axis with zeros and masks the padding."""
    lengths = th.tensor([len(tensor) for tensor in tensors])
    padded = pad_sequence(tensors, batch_first=True)
    mask = th.arange(padded.shape[1])[None, :] < lengths[:, None]
    return {"inputs": padded, "input_mask": mask.to(th.float32)}


def check_text(text: str):
    """Raises ``ValueError`` when ``text`` is missing or blank."""
    if text is None or not text.strip():
        raise ValueError(f"Every sample needs a non-empty transcript, not {text!r}")


def existing_clips(audio: Union[Path, List[Path]]) -> List[Path]:
    """The clips of one input, or ``ValueError`` when one or all are missing."""
    paths = [audio] if isinstance(audio, Path) else audio
    if not paths:
        raise ValueError(f"No audio clip for this sample: {audio!r}")
    missing = [path for path in paths if not Path(path).exists()]
    if missing:
        raise ValueError(f"Missing audio clips: {missing}")
    return paths


def pool_frames(features: np.ndarray, size: int) -> np.ndarray:
    """Averages each group of ``size`` consecutive rows of ``features``.

    Zeros complete the last group when its rows are fewer than ``size``.
    """
    padded = np.pad(features, ((0, -len(features) % size), (0, 0)))
    return padded.reshape(-1, size, features.shape[1]).mean(axis=1)


class Featurizer:
    """A featurizer that fits nothing and passes its inputs through."""

    def fit(self, inputs: List, context: Optional[List] = None):
        pass

    def transform(self, inputs: List) -> List:
        return inputs

    def collate(self, inputs: List) -> Dict[str, th.Tensor]:
        """Pads feature matrices of shape [T, d]; a vector counts as one frame."""
        tensors = [th.as_tensor(np.asarray(x), dtype=th.float32) for x in inputs]
        return pad([tensor.reshape(-1, tensor.shape[-1]) for tensor in tensors])

    def model_inputs(self) -> Dict:
        return {}

    def clear(self):
        pass


def input_key(value) -> Hashable:
    """A key for one input: the text itself, or the path of each clip in order."""
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (list, tuple)):
        return tuple(input_key(item) for item in value)
    return value


class CachedFeaturizer(Featurizer):
    """Computes each distinct input once and reuses it in later transforms.

    A subclass implements ``encode``, which computes the features of one input
    that is not cached yet. ``load`` runs before the first of them.
    """

    def __init__(self):
        self.cache = {}

    def key(self, value) -> Hashable:
        return input_key(value)

    def load(self):
        pass

    def encode(self, value) -> np.ndarray:
        raise NotImplementedError

    def transform(self, inputs: List) -> List:
        keys = [self.key(value) for value in inputs]
        missing = {}
        for key, value in zip(keys, inputs):
            if key not in self.cache:
                missing.setdefault(key, value)
        if missing:
            self.load()
            for key, value in tqdm(missing.items(), desc=type(self).__name__):
                self.cache[key] = self.encode(value)
        return [self.cache[key] for key in keys]


class VocabularyText(Featurizer):
    """Token indices from a vocabulary fitted on the training texts.

    The vocabulary also counts the context texts. With ``embedding_model``,
    such as ``glove.6B.200d``, the model receives the matching GloVe vectors,
    which are downloaded into ``embedding_path`` once.
    """

    def __init__(
        self,
        embedding_model: Optional[str] = None,
        min_frequency: int = 1,
        embedding_path: str = ".vector_cache",
    ):
        self.embedding_path = embedding_path
        self.embedding_model = embedding_model
        self.min_frequency = min_frequency
        self.vocabulary = None
        self.embedding_matrix = None

    def fit(self, inputs, context=None):
        logging.info("Building vocabulary...")
        texts = list(inputs) + (list(context) if context is not None else [])
        self.vocabulary = build_vocabulary(texts, basic_english, self.min_frequency)
        if self.embedding_model is not None:
            self.embedding_matrix = glove_vectors(
                self.embedding_model, self.vocabulary.get_itos(), self.embedding_path
            )

    def collate(self, inputs):
        for text in inputs:
            check_text(text)
        # A text of punctuation alone has no token and becomes one padding token.
        ids = [self.vocabulary(basic_english(text)) or [0] for text in inputs]
        return pad([th.tensor(item) for item in ids])

    def model_inputs(self):
        return {
            "vocab_size": len(self.vocabulary),
            "embedding_matrix": self.embedding_matrix,
        }


class TokenizedText(Featurizer):
    """Token ids and attention masks from a pretrained tokenizer."""

    def __init__(self, model_card: str, tokenizer_args: Optional[Dict] = None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_card)
        self.tokenizer_args = tokenizer_args or {}

    def collate(self, inputs):
        for text in inputs:
            check_text(text)
        tokens = self.tokenizer(
            list(inputs), padding=True, return_tensors="pt", **self.tokenizer_args
        )
        return {"inputs": tokens["input_ids"], "input_mask": tokens["attention_mask"]}


class PretrainedFeaturizer(CachedFeaturizer):
    """Computes features with a pretrained model, which it loads on first use.

    ``preprocessor_class`` names the transformers class that prepares its input.
    ``clear`` releases the model and keeps the computed features.
    """

    preprocessor_class: type

    def __init__(
        self,
        model_card: str,
        model_args: Optional[Dict] = None,
        device: Optional[str] = None,
    ):
        super().__init__()
        self.device = resolve_device(device)
        self.model_card = model_card
        self.model_args = model_args or {}
        self.preprocessor = None
        self.model = None

    def load(self):
        if self.model is None:
            self.preprocessor = self.preprocessor_class.from_pretrained(self.model_card)
            self.model = AutoModel.from_pretrained(self.model_card).to(self.device)

    def clear(self):
        self.preprocessor = None
        self.model = None
        th.cuda.empty_cache()


class EncodedText(PretrainedFeaturizer):
    """Token embeddings from a pretrained model, computed once per text."""

    preprocessor_class = AutoTokenizer

    def __init__(
        self,
        model_card: str,
        tokenizer_args: Optional[Dict] = None,
        model_args: Optional[Dict] = None,
        device: Optional[str] = None,
    ):
        super().__init__(model_card, model_args, device)
        self.tokenizer_args = tokenizer_args or {}

    @th.inference_mode()
    def encode(self, value):
        check_text(value)
        tokens = self.preprocessor(
            [value], padding=True, return_tensors="pt", **self.tokenizer_args
        ).to(self.device)
        embeddings = self.model(**tokens, **self.model_args).last_hidden_state
        return (embeddings * tokens.attention_mask[:, :, None])[0].cpu().numpy()


class MFCCAudio(CachedFeaturizer):
    """MFCCs and spectral features of each clip, computed once per clip.

    With ``cache_path``, computed features are also stored in that file and
    reused by later runs. Each entry is keyed by the clip, by the MFCC
    settings, and by ``layout``, so featurizers with different settings can
    share one file.

    Each clip is read at ``sampling_rate``, and the clips of one input are
    joined in order. The features have one row per frame. Their columns are the
    spectral centroid, bandwidth, and rolloff, the seven spectral contrast
    bands, the twelve chroma bins, and the ``mfccs`` coefficients.
    ``remove_energy`` drops the first coefficient, which tracks the energy of
    the frame. Each of ``pooling_sizes`` in turn averages that many consecutive
    frames. ``normalize`` standardizes each column over the frames of the input.
    """

    #: The version of the feature columns. A change of columns raises it, so
    #: that cache files written before the change are not read.
    layout = 2

    def __init__(
        self,
        mfccs: int,
        sampling_rate: int = 16000,
        pooling_sizes: Optional[Iterable[int]] = None,
        remove_energy: bool = True,
        normalize: bool = True,
        cache_path: Optional[Path] = None,
    ):
        super().__init__()
        self.mfccs = mfccs
        self.sampling_rate = sampling_rate
        self.pooling_sizes = pooling_sizes
        self.remove_energy = remove_energy
        self.normalize = normalize
        self.cache_path = None if cache_path is None else Path(cache_path)
        if self.cache_path is not None and self.cache_path.exists():
            with self.cache_path.open("rb") as file:
                self.cache = pickle.load(file)

    def key(self, value) -> Hashable:
        pooling = None if self.pooling_sizes is None else tuple(self.pooling_sizes)
        settings = (
            self.layout,
            self.mfccs,
            self.sampling_rate,
            pooling,
            self.remove_energy,
            self.normalize,
        )
        return settings, input_key(value)

    def encode(self, value):
        rate = self.sampling_rate
        clips = [librosa.load(path, sr=rate)[0] for path in existing_clips(value)]
        signal = {"y": np.concatenate(clips), "sr": rate}
        coefficients = librosa.feature.mfcc(**signal, n_mfcc=self.mfccs)
        features = np.concatenate(
            (
                librosa.feature.spectral_centroid(**signal),
                librosa.feature.spectral_bandwidth(**signal),
                librosa.feature.spectral_rolloff(**signal),
                librosa.feature.spectral_contrast(**signal),
                librosa.feature.chroma_stft(**signal),
                coefficients[1:] if self.remove_energy else coefficients,
            )
        ).T
        for size in self.pooling_sizes or ():
            features = pool_frames(features, size)
        if self.normalize and len(features) > 1:
            std = features.std(axis=0)
            # A constant feature, such as any feature of a silent clip, becomes 0.
            std[std == 0] = 1
            features = (features - features.mean(axis=0)) / std
        return features

    def transform(self, inputs):
        size = len(self.cache)
        features = super().transform(inputs)
        if self.cache_path is not None and len(self.cache) != size:
            with complete_file(self.cache_path) as partial, partial.open("wb") as file:
                pickle.dump(self.cache, file)
        return features


class EncodedAudio(PretrainedFeaturizer):
    """Frame embeddings from a pretrained audio model, computed once per clip.

    The inputs come from the model's feature extractor, which gives the same
    values as its processor for the wav2vec 2.0 and WavLM cards and also works
    for HuBERT, which has no processor. ``aggregate`` averages the frames of
    each clip.
    """

    preprocessor_class = AutoFeatureExtractor

    def __init__(
        self,
        model_card: str,
        sampling_rate: int,
        downsampling_factor: Optional[float] = None,
        aggregate: bool = False,
        processor_args: Optional[Dict] = None,
        model_args: Optional[Dict] = None,
        device: Optional[str] = None,
    ):
        super().__init__(model_card, model_args, device)
        self.sampling_rate = sampling_rate
        self.downsampling_factor = downsampling_factor
        self.aggregate = aggregate
        self.processor_args = processor_args or {}

    @th.inference_mode()
    def encode(self, value):
        clips = [
            soundfile.read(path, dtype="float32", always_2d=True)
            for path in existing_clips(value)
        ]
        audio = th.from_numpy(np.concatenate([signal for signal, _ in clips]).T)
        # The clips of one input come from one recording, so they share a rate.
        audio = resample(audio, clips[0][1], self.sampling_rate)
        inputs = self.preprocessor(
            audio.mean(dim=0, keepdim=True),
            sampling_rate=self.sampling_rate,
            padding=True,
            return_tensors="pt",
            **self.processor_args,
        ).input_values[0]
        frames = self.model(inputs.to(self.device), **self.model_args)
        frames = frames.last_hidden_state[:1]
        if self.downsampling_factor is not None:
            # A clip too short for the factor keeps one frame.
            size = max(1, int(frames.shape[1] * self.downsampling_factor))
            frames = th.nn.functional.interpolate(
                frames.transpose(1, 2), size=size, mode="linear"
            ).transpose(1, 2)
        frames = frames[0].cpu().numpy()
        return frames.mean(axis=0, keepdims=True) if self.aggregate else frames


def fit(dataset: MAMDataset, featurizers: Dict[str, Featurizer]):
    """Fits each featurizer on its modality, over both sides of a pair."""
    for modality, featurizer in featurizers.items():
        inputs = [x for side in sides(dataset.inputs) for x in side[modality]]
        context = None
        if dataset.context is not None:
            context = [
                x for side in sides(dataset.context) for x in side.get(modality, [])
            ]
        featurizer.fit(inputs, context or None)


def transform_context(featurizer: Featurizer, contexts: List) -> List:
    """The features of each context, or ``None`` for an empty one."""
    filled = [bool(x.strip() if isinstance(x, str) else x) for x in contexts]
    features = iter(featurizer.transform(list(compress(contexts, filled))))
    return [next(features) if is_filled else None for is_filled in filled]


def collate_context(
    featurizer: Featurizer, contexts: List, inputs: List
) -> Dict[str, th.Tensor]:
    """Pads the contexts of a batch. An empty context has zeros and no valid position.

    The input of the sample stands in for an empty context, so that the tensors
    have their usual shape and type even when every context is empty.
    """
    empty = th.tensor([context is None for context in contexts])
    fields = featurizer.collate(
        [x if context is None else context for context, x in zip(contexts, inputs)]
    )
    return {
        name: value.masked_fill(empty.view(-1, *[1] * (value.dim() - 1)), 0)
        for name, value in fields.items()
    }


def transform(dataset: MAMDataset, featurizers: Dict[str, Featurizer]) -> MAMDataset:
    """A dataset whose inputs and context hold the features of each featurizer."""

    def side(inputs: Dict) -> Dict:
        return {
            modality: featurizers[modality].transform(values)
            if modality in featurizers
            else values
            for modality, values in inputs.items()
        }

    def context_side(contexts: Dict) -> Dict:
        return {
            modality: transform_context(featurizers[modality], values)
            for modality, values in contexts.items()
            if modality in featurizers
        }

    inputs = map_sides(side, dataset.inputs)
    context = dataset.context
    if context is not None:
        context = map_sides(context_side, context)
    return MAMDataset(inputs, dataset.labels, context, dataset.rows)


def collate(batch: List, featurizers: Dict[str, Featurizer]):
    """Collates ``(sample, label)`` pairs into a batch for the models.

    The context of a sample, if any, is collated under ``"context"`` with the
    layout of a sample, so an encoder can read it as one.
    """
    samples, labels = zip(*batch)

    def side(values: List[Dict]) -> Dict:
        fields, context = {}, {}
        for modality, featurizer in featurizers.items():
            inputs = [value[modality] for value in values]
            fields[modality] = featurizer.collate(inputs)
            if modality in values[0].get("context", {}):
                contexts = [value["context"][modality] for value in values]
                context[modality] = collate_context(featurizer, contexts, inputs)
        return {**fields, "context": context} if context else fields

    if "a" in samples[0]:
        inputs = {name: side([sample[name] for sample in samples]) for name in "ab"}
    else:
        inputs = side(samples)
    return inputs, th.tensor(labels)
