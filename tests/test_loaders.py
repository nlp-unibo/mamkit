"""Loaders on small corpora, offline."""

import io
import tarfile
import zipfile

import numpy as np
import pandas as pd
import pytest
import soundfile
from conftest import serve
from corpora import (
    LINKS,
    MARG_ROWS,
    MMUSED_ROWS,
    marg,
    mmused,
    ukdebates,
    write_marg,
    write_ukdebates,
)
from pydub import AudioSegment

from mamkit.components import loaders
from mamkit.utility import data

pytestmark = pytest.mark.usefixtures("offline")


def test_ukdebates_reads_speakers_in_order(ukdebates_root):
    data = ukdebates(ukdebates_root).data
    assert list(data.texts) == [
        "we will act\n",
        "thank you\n",
        "fair taxes now\n",
        "good evening\n",
    ]
    assert list(data.labels) == [1, 0, 1, 0]
    assert data.audio[2].parts[-2:] == ("Clegg", "1.wav")


def test_loaders_keep_the_modalities_of_their_input_mode(ukdebates_root):
    rows = ukdebates(ukdebates_root).data
    assert list(ukdebates(ukdebates_root).dataset(rows).inputs) == ["text"]
    audio = ukdebates(ukdebates_root, "audio-only").dataset(rows)
    assert list(audio.inputs) == ["audio"]
    both = ukdebates(ukdebates_root, "text-audio").dataset(rows)
    assert list(both.inputs) == ["text", "audio"]
    assert both.labels == [1, 0, 1, 0]
    assert both.context is None


def test_loaders_reject_unknown_tasks_and_input_modes(ukdebates_root):
    with pytest.raises(ValueError, match="tasks"):
        loaders.UKDebates(task_name="acc", input_mode="text-only")
    with pytest.raises(ValueError, match="Input mode"):
        ukdebates(ukdebates_root, mode="video")


def test_ukdebates_downloads_and_extracts_its_archive(monkeypatch, tmp_path):
    source = tmp_path / "source"
    write_ukdebates(source)

    def fake_download(url, file_path):
        assert url == loaders.UKDebates.archive_url
        with tarfile.open(file_path, "w:gz") as archive:
            archive.add(source / "dataset", arcname="dataset")

    serve(monkeypatch, fake_download)
    data = ukdebates(tmp_path / "root").data
    assert len(data) == 4
    assert [p.name for p in (tmp_path / "root").iterdir()] == ["UKDebates"]


def test_mmused_labels_argumentative_sentences_for_asd(mmused_root, monkeypatch):
    data = mmused(mmused_root).data
    assert list(data.component) == [1, 1, 0, 1]
    assert data.speech_paths[1][1].parts[-2:] == ("d1", "2.wav")


def test_mmused_labels_claims_and_premises_for_acc(mmused_root):
    data = mmused(mmused_root, task="acc").data
    assert list(data.speech) == ["we act", "taxes rise", "good plan"]
    assert list(data.component) == [1, 0, 1]


def fake_youtube_download(save_path, debate_ids, debate_urls):
    # One second of audio per debate, at 16 kHz.
    for debate in debate_ids:
        (save_path / debate).mkdir(parents=True, exist_ok=True)
        soundfile.write(save_path / debate / "full_audio.wav", np.zeros(16_000), 16_000)


def test_mmused_ignores_the_clips_of_earlier_versions(mmused_root, monkeypatch):
    # They hold folded high frequencies, and an interrupted build left some.
    folder = mmused_root / "MMUSED"
    for name in ("audio_clips", "audio_clips.part"):
        (folder / name / "d1").mkdir(parents=True)
        (folder / name / "d1" / "0.wav").write_bytes(b"old")
    serve(monkeypatch, None, fake_youtube_download)
    data = mmused(mmused_root, mode="audio-only").data
    clips = [path for paths in data["speech_paths"] for path in paths]
    assert clips
    assert all(path.read_bytes() != b"old" for path in clips)


def test_mmused_cuts_clips_only_when_audio_is_needed(mmused_root, monkeypatch):
    # Text-only mode downloads no audio, which #2 reported for MM-USED-fallacy.
    mmused(mmused_root)
    assert not (mmused_root / "MMUSED" / "clips").exists()

    serve(monkeypatch, None, fake_youtube_download)
    mmused(mmused_root, mode="audio-only")
    clips = mmused_root / "MMUSED" / "clips"
    assert sorted(p.name for p in (clips / "d1").iterdir()) == [
        "0.wav",
        "1.wav",
        "2.wav",
    ]
    assert soundfile.info(clips / "d1" / "2.wav").duration == pytest.approx(0.1)
    assert not (mmused_root / "MMUSED" / "audio_recordings").exists()


def zip_archive(files: dict) -> bytes:
    """A zip archive of ``files``, as a Zenodo file link serves it."""
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        for name, value in files.items():
            archive.writestr(name, value)
    return content.getvalue()


def test_mmused_downloads_its_zenodo_record(monkeypatch, tmp_path):
    pickled = io.BytesIO()
    MMUSED_ROWS.to_pickle(pickled)
    content = zip_archive(
        {"dataset.pkl": pickled.getvalue(), "download_links.csv": LINKS}
    )
    serve(monkeypatch, lambda url, file_path: file_path.write_bytes(content))
    assert len(mmused(tmp_path).data) == 4
    assert sorted(p.name for p in (tmp_path / "MMUSED").iterdir()) == [
        "dataset.pkl",
        "download_links.csv",
    ]


FALLACY_ROWS = pd.DataFrame(
    {
        "dialogue_id": ["d1", "d1"],
        "filename": ["f1", "f1"],
        "fallacy": ["AdHominem", "Slogans"],
        "dialogue_indexes": [[0, 1, 2, 3], [0, 1, 2, 3, 4, 5]],
        "dialogue_sentences": [
            ["s0", "s1", "s2", "s3"],
            ["s0", "s1", "s2", "s3", "s4", "s5"],
        ],
        "dialogue_start_time": [[0.0, 0.1, 0.2, 0.3], [0.0] * 6],
        "dialogue_end_time": [[0.1, 0.2, 0.3, 0.4], [0.1] * 6],
        "snippet_indexes": [[2, 3], [5]],
        "snippet_sentences": [["s2", "s3"], ["s5"]],
        "snippet_start_time": [[0.2, 0.3], [0.5]],
        "snippet_end_time": [[0.3, 0.4], [0.6]],
        "snippet": ["s2 s3", "s5"],
    }
)


@pytest.fixture
def fallacy_root(tmp_path):
    folder = tmp_path / "MMUSED-fallacy"
    folder.mkdir()
    FALLACY_ROWS.to_pickle(folder / "dataset.pkl")
    (folder / "download_links.csv").write_text(LINKS.replace("d2;u2;0;0;0;0\n", ""))
    return tmp_path


def fallacy(root, task="afc", mode="text-only", **kwargs):
    return loaders.MMUSEDFallacy(
        task_name=task, input_mode=mode, base_data_path=root, **kwargs
    )


def test_mmused_fallacy_afc_keeps_previous_sentences_as_context(fallacy_root):
    data = fallacy(fallacy_root, context_window=2).data
    assert list(data.fallacy) == [2, 5]
    assert list(data.dialogue) == ["s0 s1", "s3 s4"]
    assert [p.name for p in data.dialogue_paths[1]] == ["3.wav", "4.wav"]


def test_mmused_fallacy_afd_labels_every_snippet_sentence(fallacy_root):
    # The old loader paired snippet sentences with one fallacy per snippet,
    # so it dropped the sentences after the first of each dialogue's snippets.
    data = fallacy(fallacy_root, task="afd", context_window=1).data
    assert list(data.sentence) == ["s0", "s1", "s2", "s3", "s4", "s5"]
    assert list(data.label) == [0, 0, 1, 1, 0, 1]
    assert list(data.context) == ["", "s0", "s1", "s2", "s3", "s4"]


def test_mmused_fallacy_context_reaches_the_dataset(fallacy_root):
    (fallacy_root / "MMUSED-fallacy" / "clips").mkdir()
    loader = fallacy(fallacy_root, mode="text-audio", with_context=True)
    dataset = loader.dataset(loader.data)
    assert dataset.context["text"] == ["s0 s1", "s2 s3 s4"]
    assert [p.name for p in dataset.context["audio"][0]] == ["0.wav", "1.wav"]
    assert fallacy(fallacy_root).dataset(loader.data).context is None


def test_mmused_fallacy_cuts_dialogue_and_snippet_clips(fallacy_root, monkeypatch):
    fallacy(fallacy_root, task="afd")
    serve(monkeypatch, None, fake_youtube_download)
    fallacy(fallacy_root, mode="audio-only")
    clips = fallacy_root / "MMUSED-fallacy" / "clips" / "d1"
    assert sorted(p.name for p in clips.iterdir()) == [f"{i}.wav" for i in range(6)]


def test_marg_builds_pairs(marg_root):
    loader = marg(marg_root)
    dataset = loader.dataset(loader.data)
    assert dataset.labels == [1, 2]
    assert dataset.inputs["a"]["text"] == ["Yes.", "Yes."]
    assert dataset.inputs["b"]["text"] == ["Yes.", "b"]
    assert marg(marg_root, confidence=1.0).data.relation.tolist() == [1]


def test_marg_pairs_read_the_clips_that_their_id_names(marg_root):
    # "Yes." is said twice, and the first occurrence is not always the right one.
    data = marg(marg_root).data
    assert [p.name for p in data.sentence_1_audio_path] == ["a000000.wav"] * 2
    assert [p.name for p in data.sentence_2_audio_path] == [
        "a000002.wav",
        "a000001.wav",
    ]
    assert all(path.exists() for path in data.sentence_2_audio_path)


@pytest.mark.parametrize(
    "pair_id, clips",
    [
        ("n160434b07p3539", ("a160435", "a160439")),
        # The last two digits wrap around a hundred.
        ("n010398b07p9702", ("a010397", "a010402")),
        ("n010401b07p9801", ("a010398", "a010401")),
        ("n020003b07p0010", ("a020000", "a020010")),
    ],
)
def test_marg_pair_ids_name_two_clips(pair_id, clips):
    assert loaders.pair_clips(pair_id) == clips


def test_marg_cuts_clips_only_when_audio_is_needed(marg_root):
    loader = marg(marg_root, mode="text-only")
    assert not loader.clips_path.exists()
    assert len(loader.dataset(loader.data)) == 2


def test_marg_clips_keep_a_buffer_around_the_sentence(marg_root):
    path = marg(marg_root).data.sentence_1_audio_path[0]
    # The sentence starts within the buffer, so its clip starts with it.
    assert len(AudioSegment.from_wav(path)) == 3000

    loader = marg(marg_root, clip_buffer=0.25)
    clip = AudioSegment.from_wav(loader.data.sentence_1_audio_path[0])
    assert (len(clip), clip.channels) == (1500, 1)
    assert loader.clips_path.name == "audio_clips_buffer-0.25"


def test_marg_reuses_the_clips_of_another_confidence(marg_root, monkeypatch):
    marg(marg_root)
    monkeypatch.setattr(
        loaders.AudioSegment, "from_mp3", lambda path: pytest.fail("cut twice")
    )
    marg(marg_root, confidence=1.0)


def test_marg_accepts_only_published_confidences(marg_root):
    with pytest.raises(ValueError, match="confidence"):
        loaders.MArg(
            task_name="arc",
            input_mode="text-only",
            base_data_path=marg_root,
            confidence=0.5,
        )


def test_marg_dialogues_are_recordings(marg_root):
    assert list(marg(marg_root, "text-only").data.dialogue_id) == ["00", "00"]


@pytest.mark.parametrize(
    "window, context", [(-1, ["s0 s1", "s0 s1 s2 s3 s4"]), (0, ["", ""])]
)
def test_mmused_fallacy_afc_context_window_keeps_all_or_none(
    fallacy_root, window, context
):
    data = fallacy(fallacy_root, context_window=window).data
    assert list(data.dialogue) == context


# Interrupted builds (#32). Each test fails one build step of a loader, checks
# that the loader folder does not exist, and checks that a second run completes
# with the data of an uninterrupted run.


def fail_once(monkeypatch, owner, name):
    """Makes ``owner.name`` do its work and then raise, on its first call only.

    The work is done before the error, so the failed build leaves the files a
    real interruption would leave, and the retry has to cope with them.
    """
    original = getattr(owner, name)
    calls = []

    def flaky(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(name)
        if len(calls) == 1:
            raise OSError(f"{name} interrupted")
        return result

    monkeypatch.setattr(owner, name, flaky)
    return calls


def ukdebates_download(source):
    def fake_download(url, file_path):
        with tarfile.open(file_path, "w:gz") as archive:
            archive.add(source / "dataset", arcname="dataset")

    return fake_download


@pytest.mark.parametrize(
    "owner, name",
    [(loaders, "download"), (tarfile.TarFile, "extractall")],
    ids=["download", "extraction"],
)
def test_ukdebates_recovers_from_an_interrupted_build(
    monkeypatch, tmp_path, owner, name
):
    write_ukdebates(tmp_path / "source")
    serve(monkeypatch, ukdebates_download(tmp_path / "source"))
    expected = ukdebates(tmp_path / "clean").data

    calls = fail_once(monkeypatch, owner, name)
    with pytest.raises(OSError, match="interrupted"):
        ukdebates(tmp_path / "root")
    # Only the partial folder remains, with the archive inside it.
    assert [p.name for p in (tmp_path / "root").iterdir()] == ["UKDebates.part"]

    data = ukdebates(tmp_path / "root").data
    assert len(calls) > 1  # the retry ran the failed step again
    pd.testing.assert_frame_equal(
        data.drop(columns="audio"), expected.drop(columns="audio")
    )
    assert not (tmp_path / "root" / "UKDebates.part").exists()


def mmused_record(rows, links):
    pickled = io.BytesIO()
    rows.to_pickle(pickled)
    content = zip_archive(
        {"dataset.pkl": pickled.getvalue(), "download_links.csv": links}
    )
    return lambda url, file_path: file_path.write_bytes(content)


ZENODO_CORPORA = {
    "MMUSED": (
        lambda root, mode: mmused(root, mode=mode),
        lambda: mmused_record(MMUSED_ROWS, LINKS),
    ),
    "MMUSED-fallacy": (
        lambda root, mode: fallacy(root, mode=mode),
        lambda: mmused_record(FALLACY_ROWS, LINKS.replace("d2;u2;0;0;0;0\n", "")),
    ),
}


@pytest.mark.parametrize("corpus", sorted(ZENODO_CORPORA))
@pytest.mark.parametrize(
    "owner, name",
    [
        (data, "download"),
        (zipfile.ZipFile, "extractall"),
        (loaders, "youtube_download"),
        (loaders, "export_clip"),
    ],
    ids=["download", "extraction", "recordings", "clips"],
)
def test_zenodo_corpora_recover_from_an_interrupted_build(
    monkeypatch, tmp_path, corpus, owner, name
):
    build, record = ZENODO_CORPORA[corpus]
    serve(monkeypatch, record(), fake_youtube_download)
    expected = build(tmp_path / "clean", "audio-only").data

    calls = fail_once(monkeypatch, owner, name)
    with pytest.raises(OSError, match="interrupted"):
        build(tmp_path / "root", "audio-only")
    folder = tmp_path / "root" / corpus
    clips = folder / "clips"
    if name in ("youtube_download", "export_clip"):
        # The corpus is complete, and only its clip folder is missing.
        assert folder.exists() and not clips.exists()
    else:
        assert not folder.exists()
    partial = folder / "clips.part"
    kept = {
        path.relative_to(partial): path.stat().st_mtime_ns
        for path in partial.glob("*/*.wav")
    }
    if name == "export_clip":
        assert kept, "the failed clip build cut no clip"

    data = build(tmp_path / "root", "audio-only").data
    assert len(calls) > 1  # the retry ran the failed step again
    assert len(data) == len(expected)
    assert sorted(p.relative_to(clips).as_posix() for p in clips.rglob("*.wav")) == (
        sorted(
            p.relative_to(tmp_path / "clean" / corpus / "clips").as_posix()
            for p in (tmp_path / "clean" / corpus / "clips").rglob("*.wav")
        )
    )
    # A retried clip build keeps the clips that the failed build already cut.
    for relative, written in kept.items():
        assert clips.joinpath(relative).stat().st_mtime_ns == written
    assert not list(tmp_path.joinpath("root").rglob("*.part"))


def marg_record():
    source = "rafamestre-m-arg_multimodal-argumentation-dataset-851736f"
    rows = MARG_ROWS.to_csv(index=False)
    content = zip_archive({f"{source}/annotated dataset/aggregated_dataset.csv": rows})
    return lambda url, file_path: file_path.write_bytes(content)


@pytest.mark.parametrize(
    "owner, name",
    [
        (data, "download"),
        (zipfile.ZipFile, "extractall"),
        (loaders.shutil, "copytree"),
    ],
    ids=["download", "extraction", "copy"],
)
def test_marg_recovers_from_an_interrupted_download(monkeypatch, tmp_path, owner, name):
    serve(monkeypatch, marg_record())
    expected = marg(tmp_path / "clean", mode="text-only").data

    calls = fail_once(monkeypatch, owner, name)
    with pytest.raises(OSError, match="interrupted"):
        marg(tmp_path / "root", mode="text-only")
    assert not (tmp_path / "root" / "MArg").exists()

    data = marg(tmp_path / "root", mode="text-only").data
    assert len(calls) > 1  # the retry ran the failed step again
    assert data.pair_id.tolist() == expected.pair_id.tolist()
    assert not (tmp_path / "root" / "MArg.part").exists()


def test_marg_recovers_from_an_interrupted_clip_build(marg_root, monkeypatch):
    calls = fail_once(monkeypatch, loaders, "export_clip")
    with pytest.raises(OSError, match="interrupted"):
        marg(marg_root)
    assert not list((marg_root / "MArg").glob("audio_clips*[!t]"))
    loader = marg(marg_root)
    assert len(calls) > 1
    assert len(list(loader.clips_path.iterdir())) == 6


# The MM-ArgFallacy 2025 dialogues list snippets without a fallacy, whose
# category is NaN in the released table.


@pytest.fixture
def unlabelled_root(fallacy_root):
    rows = FALLACY_ROWS.copy()
    rows["fallacy"] = ["AdHominem", np.nan]
    rows.to_pickle(fallacy_root / "MMUSED-fallacy" / "dataset.pkl")
    return fallacy_root


def test_mmused_fallacy_afc_leaves_out_snippets_without_a_fallacy(unlabelled_root):
    data = fallacy(unlabelled_root).data
    assert list(data.snippet) == ["s2 s3"]
    assert list(data.fallacy) == [2]


def test_mmused_fallacy_afd_labels_snippets_without_a_fallacy_zero(unlabelled_root):
    data = fallacy(unlabelled_root, task="afd").data
    assert list(data.sentence) == ["s0", "s1", "s2", "s3", "s4", "s5"]
    assert list(data.label) == [0, 0, 1, 1, 0, 0]


def test_mmused_fallacy_afd_keeps_one_row_per_sentence(fallacy_root):
    # One sentence belongs to a snippet with a fallacy and to one without.
    rows = pd.concat([FALLACY_ROWS, FALLACY_ROWS.iloc[:1]], ignore_index=True)
    rows.loc[2, "fallacy"] = np.nan
    rows.to_pickle(fallacy_root / "MMUSED-fallacy" / "dataset.pkl")
    data = fallacy(fallacy_root, task="afd").data
    assert list(data.label) == [0, 0, 1, 1, 0, 1]


def test_drop_duplicates_keeps_the_first_annotation_of_an_utterance(mmused_root):
    rows = pd.concat([MMUSED_ROWS, MMUSED_ROWS.iloc[:1]], ignore_index=True)
    # The same words in another debate are another utterance.
    rows.loc[3, "speech"] = "we act"
    rows.loc[4, "component"] = "O"
    rows.to_pickle(mmused_root / "MMUSED" / "dataset.pkl")

    def loader(**kwargs):
        return loaders.MMUSED("asd", "text-only", mmused_root, **kwargs)

    assert len(loader(drop_duplicates=False).data) == 5
    assert list(loader().data.component) == [1, 1, 0, 1]


def test_drop_duplicates_compares_both_sides_of_a_pair(tmp_path):
    rows = pd.concat([MARG_ROWS, MARG_ROWS.iloc[:1]], ignore_index=True)
    write_marg(tmp_path / "MArg", rows)
    assert list(marg(tmp_path, mode="text-only").data.relation) == [1, 2]


def test_datasets_name_the_rows_of_their_samples(mmused_root):
    loader = mmused(mmused_root)
    assert loader.dataset(loader.data[2:]).rows == [2, 3]


def test_drop_duplicates_compares_texts_without_audio():
    texts = loaders.Toy("toy", "text-only", size=5000).data.text
    assert len(texts) < 5000
    assert texts.is_unique


def test_archive_url_replaces_the_published_source(monkeypatch, tmp_path):
    requested = []
    write_ukdebates(tmp_path / "source")
    build = ukdebates_download(tmp_path / "source")

    def fake_download(url, file_path):
        requested.append(url)
        build(url, file_path)

    serve(monkeypatch, fake_download)
    mirror = "https://example.org/mirror.tgz"
    loaders.UKDebates("asd", "text-only", tmp_path / "root", archive_url=mirror)
    assert requested == [mirror]
    assert loaders.UKDebates.archive_url != mirror
