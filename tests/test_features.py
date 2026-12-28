"""Featurizers reproduce the processor and collator golden files."""

import numpy as np
import pytest
import torch as th
from conftest import BERT, HUBERT, WAV2VEC, stored, tensors

from mamkit.components import encoders, features
from mamkit.components.datasets import MAMDataset
from mamkit.components.models import Classifier


def same(actual, name, key=None):
    expected = stored(name)
    if key is not None:
        expected = expected[key]
    th.testing.assert_close(tensors(actual), expected, rtol=1e-4, atol=1e-5)


@pytest.fixture
def mfcc(tmp_path):
    return features.MFCCAudio(mfccs=13, cache_path=tmp_path / "mfccs.pkl")


def raw_mfcc(paths, remove_energy):
    return features.MFCCAudio(
        mfccs=13, remove_energy=remove_energy, normalize=False
    ).transform([paths])[0]


@pytest.mark.parametrize("remove_energy", [False, True])
def test_mfcc_audio_columns_end_with_the_coefficients(audio_files, remove_energy):
    import librosa

    path = audio_files["short"]
    signal = librosa.load(path, sr=16000)[0]
    columns = raw_mfcc(path, remove_energy)
    coefficients = librosa.feature.mfcc(y=signal, sr=16000, n_mfcc=13).T
    if remove_energy:
        coefficients = coefficients[:, 1:]
    # Centroid, bandwidth, rolloff, 7 contrast bands, and 12 chroma bins come first.
    assert columns.shape[1] == 22 + coefficients.shape[1]
    np.testing.assert_allclose(columns[:, 22:], coefficients, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("name", ["short", "resampled"])
def test_mfcc_audio_reads_clips_once_at_the_target_rate(audio_files, name):
    import librosa

    path = audio_files[name]
    signal = librosa.load(path, sr=16000)[0]
    centroid = librosa.feature.spectral_centroid(y=signal, sr=16000)[0]
    np.testing.assert_allclose(raw_mfcc(path, False)[:, 0], centroid, rtol=1e-5)


def test_mfcc_audio_joins_clips_in_order(audio_files):
    import librosa

    paths = [audio_files["short"], audio_files["long"]]
    signal = np.concatenate([librosa.load(path, sr=16000)[0] for path in paths])
    centroid = librosa.feature.spectral_centroid(y=signal, sr=16000)[0]
    np.testing.assert_allclose(raw_mfcc(paths, False)[:, 0], centroid, rtol=1e-5)


def test_mfcc_audio_cache_is_reused_by_a_new_featurizer(mfcc, audio_files, tmp_path):
    [expected] = mfcc.transform([audio_files["short"]])
    reloaded = features.MFCCAudio(mfccs=13, cache_path=tmp_path / "mfccs.pkl")
    # The keys are paths, not hashes, so that a later process finds them.
    [key] = reloaded.cache
    assert key[1] == audio_files["short"].as_posix()
    np.testing.assert_array_equal(reloaded.cache[key], expected)


def test_mfcc_audio_cache_keeps_settings_apart(mfcc, audio_files, tmp_path):
    [plain] = mfcc.transform([audio_files["long"]])
    pooled = features.MFCCAudio(
        mfccs=13, pooling_sizes=[2], cache_path=tmp_path / "mfccs.pkl"
    )
    [features_pooled] = pooled.transform([audio_files["long"]])
    assert features_pooled.shape[0] < plain.shape[0]
    assert len(pooled.cache) == 2


def test_mfcc_audio_writes_its_cache_only_when_it_grows(
    mfcc, audio_files, tmp_path, monkeypatch
):
    dumps = []
    dump = features.pickle.dump
    monkeypatch.setattr(
        features.pickle, "dump", lambda *args: dumps.append(1) or dump(*args)
    )
    mfcc.transform([audio_files["short"]])
    mfcc.transform([audio_files["short"]])
    assert len(dumps) == 1
    assert not (tmp_path / "mfccs.pkl.part").exists()


def test_pool_frames_averages_consecutive_rows():
    rows = np.array([[1, 10], [3, 30], [5, 50], [7, 70]], dtype=np.float32)
    assert features.pool_frames(rows, 2).tolist() == [[2, 20], [6, 60]]
    assert features.pool_frames(rows, 1).tolist() == rows.tolist()
    # Zeros complete the last group: (7 + 0 + 0) / 3.
    np.testing.assert_allclose(
        features.pool_frames(rows, 3), [[3, 30], [7 / 3, 70 / 3]], rtol=1e-6
    )
    np.testing.assert_allclose(features.pool_frames(rows, 8), [[2, 20]])


def test_mfcc_audio_applies_its_pooling_sizes_in_turn(audio_files):
    def frames(sizes):
        return features.MFCCAudio(
            mfccs=13, pooling_sizes=sizes, normalize=False
        ).transform([audio_files["long"]])[0]

    every = frames(None)
    twice = features.pool_frames(features.pool_frames(every, 5), 2)
    np.testing.assert_array_equal(frames([5, 2]), twice)
    assert len(twice) == -(-len(every) // 10)


class Counting(features.CachedFeaturizer):
    """Records every input it encodes."""

    def __init__(self):
        super().__init__()
        self.encoded = []

    def encode(self, value):
        self.encoded.append(value)
        return len(value)


def test_cached_featurizer_encodes_each_distinct_input_once(audio_files):
    featurizer = Counting()
    clip = audio_files["short"]
    assert featurizer.transform(["ab", "abc", "ab"]) == [2, 3, 2]
    assert featurizer.transform(["abc", [clip, clip], [clip, clip]]) == [3, 2, 2]
    assert featurizer.encoded == ["ab", "abc", [clip, clip]]


@pytest.mark.parametrize("text", [None, "", "  "])
def test_text_featurizers_reject_empty_transcripts(text):
    vocabulary = features.VocabularyText()
    vocabulary.fit(TEXTS)
    with pytest.raises(ValueError, match="transcript"):
        vocabulary.collate(["a cat", text])
    with pytest.raises(ValueError, match="transcript"):
        features.TokenizedText(model_card=BERT).collate(["a cat", text])
    with pytest.raises(ValueError, match="transcript"):
        features.EncodedText(model_card=BERT).transform([text])


def test_audio_featurizers_reject_missing_clips(mfcc, tmp_path):
    with pytest.raises(ValueError, match="Missing audio"):
        mfcc.transform([tmp_path / "missing.wav"])
    with pytest.raises(ValueError, match="No audio clip"):
        mfcc.transform([[]])
    with pytest.raises(ValueError, match="Missing audio"):
        encoded_audio().transform([tmp_path / "missing.wav"])


def test_encoded_text_matches_golden():
    featurizer = features.EncodedText(model_card=BERT)
    # The golden file also holds the old placeholder for an empty text.
    expected = stored("processing/text_transformer")["features"][:1]
    th.testing.assert_close(
        tensors(featurizer.transform(["the cat sat"])), expected, rtol=1e-4, atol=1e-5
    )
    featurizer.clear()
    assert featurizer.model is None


def encoded_audio(**kwargs):
    return features.EncodedAudio(model_card=WAV2VEC, sampling_rate=16_000, **kwargs)


def test_encoded_audio_matches_golden(audio_files):
    inputs = [audio_files["short"], [audio_files["short"], audio_files["long"]]]
    same(encoded_audio().transform(inputs), "processing/audio_transformer", "features")


def test_encoded_audio_downsamples(audio_files):
    featurizer = encoded_audio(downsampling_factor=0.5)
    same(
        featurizer.transform([audio_files["long"]]),
        "processing/audio_transformer_downsampled",
    )


def test_encoded_audio_resamples_to_its_rate(audio_files):
    # Half a second at 22.05 kHz gives as many frames as at 16 kHz.
    short, resampled = encoded_audio().transform(
        [audio_files["short"], audio_files["resampled"]]
    )
    assert len(short) == len(resampled)


def test_encoded_audio_averages_the_frames_of_a_clip(audio_files):
    [frames] = encoded_audio().transform([audio_files["short"]])
    [mean] = encoded_audio(aggregate=True).transform([audio_files["short"]])
    assert mean.shape == (1, frames.shape[1])
    np.testing.assert_allclose(mean[0], frames.mean(axis=0), rtol=1e-6)


def test_encoded_audio_reads_hubert_through_its_feature_extractor(audio_files):
    featurizer = features.EncodedAudio(model_card=HUBERT, sampling_rate=16_000)
    same(
        featurizer.transform([audio_files["short"]]),
        "processing/audio_transformer_extractor",
    )


def test_tokenized_text_matches_golden():
    output = features.TokenizedText(model_card=BERT).collate(["the cat sat"])
    # The golden file also holds the old padding row for a missing text.
    expected = stored("collators/text_transformer")
    assert th.equal(output["inputs"], expected["inputs"][:1])
    assert th.equal(output["input_mask"], expected["input_mask"][:1])


TEXTS = ["The cat sat", "a cat", "the dog"]


def test_vocabulary_text_counts_context_and_pads_batches():
    new = features.VocabularyText()
    new.fit(TEXTS[:2], TEXTS[2:])
    # Recorded from the removed VocabBuilder: frequency first, ties sorted.
    itos = ["<pad>", "<unk>", "cat", "the", "a", "dog", "sat"]
    assert new.vocabulary.get_itos() == itos

    output = new.collate(TEXTS[:2])
    assert output["inputs"].tolist() == [[3, 2, 6], [4, 2, 0]]
    assert output["input_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert new.model_inputs() == {"vocab_size": 7, "embedding_matrix": None}


def test_audio_collate_masks_padding_and_keeps_vectors_as_one_frame():
    output = features.Featurizer().collate([np.ones((2, 3)), np.ones(3)])
    assert output["inputs"].shape == (2, 2, 3)
    assert output["inputs"][1, 1].tolist() == [0.0, 0.0, 0.0]
    assert output["input_mask"].tolist() == [[1.0, 1.0], [1.0, 0.0]]


class Upper(features.Featurizer):
    """Records what it fits and upper-cases what it transforms."""

    def fit(self, inputs, context=None):
        self.fitted = (list(inputs), context)

    def transform(self, inputs):
        return [text.upper() for text in inputs]

    def collate(self, inputs):
        # The code of the first letter of each text.
        return {"inputs": th.tensor([[ord(text[0])] for text in inputs])}


def codes(letters: str) -> dict:
    return {"text": {"inputs": [[ord(letter)] for letter in letters]}}


def lists(tree):
    if isinstance(tree, dict):
        return {key: lists(value) for key, value in tree.items()}
    return tree.tolist()


def pair_dataset():
    return MAMDataset(
        inputs={"a": {"text": ["a", "b"]}, "b": {"text": ["c", "d"]}},
        labels=[0, 1],
        context={"a": {"text": ["x", "y"]}, "b": {"text": ["z", "w"]}},
    )


def test_fit_reads_both_sides_of_a_pair_and_their_context():
    upper = Upper()
    features.fit(pair_dataset(), {"text": upper})
    assert upper.fitted == (["a", "b", "c", "d"], ["x", "y", "z", "w"])


def test_transform_and_collate_keep_the_pair_layout():
    featurizers = {"text": Upper()}
    dataset = features.transform(pair_dataset(), featurizers)
    assert dataset.inputs == {"a": {"text": ["A", "B"]}, "b": {"text": ["C", "D"]}}
    batch, labels = features.collate([dataset[0], dataset[1]], featurizers)
    assert lists(batch) == {
        "a": {**codes("AB"), "context": codes("XY")},
        "b": {**codes("CD"), "context": codes("ZW")},
    }
    assert labels.tolist() == [0, 1]


def test_a_context_is_featurized_like_an_input():
    featurizers = {"text": features.VocabularyText()}
    texts = ["the cat sat", "the dog", "a cat"]
    contexts = ["a dog sat", "", "  "]
    dataset = MAMDataset({"text": texts}, [0, 1, 0], context={"text": contexts})
    features.fit(dataset, featurizers)
    dataset = features.transform(dataset, featurizers)
    assert dataset.context == {"text": ["a dog sat", None, None]}

    batch, _ = features.collate([dataset[0], dataset[1]], featurizers)
    context = batch["context"]["text"]
    expected = featurizers["text"].collate(["a dog sat"])
    assert th.equal(context["inputs"][:1], expected["inputs"])
    # An empty context is zeros without any valid position.
    assert context["input_mask"].tolist() == [[1, 1, 1], [0, 0, 0]]
    assert context["inputs"][1].tolist() == [0, 0, 0]
    # A batch of empty contexts keeps the shape and the type of the others.
    batch, _ = features.collate([dataset[1], dataset[2]], featurizers)
    context = batch["context"]["text"]
    assert context["inputs"].dtype == expected["inputs"].dtype
    assert context["inputs"].tolist() == context["input_mask"].tolist() == [[0, 0]] * 2


def test_an_audio_context_joins_its_clips_and_can_be_empty(audio_files):
    featurizers = {"audio": features.MFCCAudio(mfccs=13)}
    clips = [audio_files["short"], audio_files["long"]]
    dataset = MAMDataset({"audio": clips}, [0, 1], context={"audio": [[], clips]})
    dataset = features.transform(dataset, featurizers)
    batch, _ = features.collate([dataset[0], dataset[1]], featurizers)
    context = batch["context"]["audio"]
    [joined] = featurizers["audio"].transform([clips])
    assert context["input_mask"].sum(dim=1).tolist() == [0, len(joined)]
    assert context["inputs"].shape[2] == batch["audio"]["inputs"].shape[2]
    np.testing.assert_allclose(context["inputs"][1], joined, rtol=1e-5)


def test_samples_without_a_context_have_no_context():
    featurizers = {"text": Upper()}
    dataset = MAMDataset({"text": ["a"]}, [0])
    assert lists(features.collate([dataset[0]], featurizers)[0]) == codes("a")


def test_padded_tokens_do_not_change_text_bilstm_logits():
    # A text gets the same logits alone and in a batch with a longer text.
    featurizers = {"text": features.VocabularyText()}
    dataset = MAMDataset({"text": ["the cat", "the cat sat on a mat"]}, [0, 1])
    features.fit(dataset, featurizers)
    th.manual_seed(0)
    encoder = encoders.TextBiLSTM(embedding_dim=4, lstm_weights=[3])
    encoder.load_vocabulary(**featurizers["text"].model_inputs())
    model = Classifier(encoder, head=[2]).eval()
    alone, _ = features.collate([dataset[0]], featurizers)
    both, _ = features.collate([dataset[0], dataset[1]], featurizers)
    with th.no_grad():
        th.testing.assert_close(model(both)[:1], model(alone))


def test_mfcc_audio_keeps_constant_features_finite(tmp_path):
    import soundfile

    path = tmp_path / "silent.wav"
    soundfile.write(path, np.zeros(16000, dtype="float32"), 16000)
    [silent] = features.MFCCAudio(mfccs=13).transform([path])
    assert np.isfinite(silent).all()


def test_encoded_audio_keeps_one_frame_of_a_short_clip(audio_files):
    [frames] = encoded_audio(downsampling_factor=1e-4).transform([audio_files["short"]])
    assert frames.shape[0] == 1


def test_mfcc_audio_ignores_features_of_an_older_layout(audio_files):
    featurizer = features.MFCCAudio(mfccs=13)
    [expected] = featurizer.transform([audio_files["short"]])
    # The key that the clip had before the layout joined it.
    old_key = ((13, 16000, None, True, True), audio_files["short"].as_posix())
    featurizer.cache = {old_key: np.zeros(1)}
    [recomputed] = featurizer.transform([audio_files["short"]])
    np.testing.assert_array_equal(recomputed, expected)


def test_encoded_featurizers_take_their_device_as_an_argument(monkeypatch):
    monkeypatch.setattr(features.th.cuda, "is_available", lambda: True)
    assert features.EncodedText(model_card=BERT).device.type == "cuda"
    assert encoded_audio(device="cpu").device.type == "cpu"
    monkeypatch.setattr(features.th.cuda, "is_available", lambda: False)
    assert encoded_audio().device.type == "cpu"
