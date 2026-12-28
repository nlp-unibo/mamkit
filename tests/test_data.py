"""Downloads and builds write complete files or nothing."""

from pathlib import Path

import httpx
import pytest
from pydub import AudioSegment

from mamkit.utility import data


def serve(monkeypatch, chunks):
    """Makes every ``httpx.Client`` answer with ``chunks``, raising on errors."""

    def stream():
        for chunk in chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def handler(request):
        # Zenodo often needs more than the default 5 seconds to answer.
        assert request.extensions["timeout"]["read"] >= 60
        return httpx.Response(200, content=stream())

    client = httpx.Client
    monkeypatch.setattr(
        data.httpx,
        "Client",
        lambda **options: client(transport=httpx.MockTransport(handler), **options),
    )


def test_download_writes_the_whole_file(monkeypatch, tmp_path):
    serve(monkeypatch, [b"ab", b"cd"])
    data.download("https://example.org/file", tmp_path / "file")
    assert (tmp_path / "file").read_bytes() == b"abcd"
    assert [p.name for p in tmp_path.iterdir()] == ["file"]


def test_interrupted_download_leaves_no_file(monkeypatch, tmp_path):
    serve(monkeypatch, [b"ab", OSError("connection reset")])
    with pytest.raises(OSError, match="connection reset"):
        data.download("https://example.org/file", tmp_path / "file")
    assert not (tmp_path / "file").exists()


def test_youtube_download_skips_debates_already_downloaded(monkeypatch, tmp_path):
    downloaded = []

    class Downloader:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def download(self, urls):
            # yt_dlp writes the converted audio beside the output template.
            Path(self.options["outtmpl"]).with_suffix(".wav").write_bytes(b"audio")
            downloaded.extend(urls)
            # The recording is converted to mono at 16 kHz as it is downloaded.
            assert self.options["postprocessor_args"] == {
                "extractaudio": ["-ar", "16000", "-ac", "1"]
            }
            # YouTube needs a JavaScript runtime and blocks frequent requests.
            assert Path(self.options["js_runtimes"]["deno"]["path"]).is_file()
            assert self.options["sleep_interval"] >= 5

    monkeypatch.setattr(data.yt_dlp, "YoutubeDL", Downloader)
    (tmp_path / "d1").mkdir()
    (tmp_path / "d1" / "full_audio.wav").write_bytes(b"")
    data.youtube_download(tmp_path, ["d1", "d2"], ["u1", "u2"])
    assert downloaded == ["u2"]
    assert [p.name for p in (tmp_path / "d2").iterdir()] == ["full_audio.wav"]


def test_youtube_download_retries_an_interrupted_conversion(monkeypatch, tmp_path):
    class Interrupted:
        def __init__(self, options):
            self.partial = Path(options["outtmpl"]).with_suffix(".wav")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def download(self, urls):
            self.partial.write_bytes(b"trunc")
            raise OSError("interrupted")

    monkeypatch.setattr(data.yt_dlp, "YoutubeDL", Interrupted)
    with pytest.raises(OSError, match="interrupted"):
        data.youtube_download(tmp_path, ["d1"], ["u1"])
    assert not (tmp_path / "d1" / "full_audio.wav").exists()


def test_build_once_retries_a_failed_build(tmp_path):
    path = tmp_path / "corpus"

    def failing(target):
        (target / "half.txt").write_text("")
        raise OSError("network down")

    with pytest.raises(OSError):
        data.build_once(path, failing)
    assert not path.exists()

    def complete(target):
        # The files of the failed attempt are still there to resume from.
        assert (target / "half.txt").exists()
        (target / "done.txt").write_text("")

    data.build_once(path, complete)
    assert sorted(p.name for p in path.iterdir()) == ["done.txt", "half.txt"]
    data.build_once(path, failing)


def test_export_clip_never_leaves_a_truncated_clip(tmp_path, monkeypatch):
    # A build resumes from the clips it finds, so a truncated one would stay.
    path = tmp_path / "clip.wav"

    def interrupted(self, partial, format):
        Path(partial).write_bytes(b"RIFF")
        raise OSError("interrupted")

    monkeypatch.setattr(AudioSegment, "export", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        data.export_clip(AudioSegment.silent(1000), path, 0, 1)
    assert not path.exists()
