"""Downloads of corpus files and debate recordings, and the clips cut from them."""

import logging
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Iterator

import httpx
import pandas as pd
import yt_dlp
from deno import find_deno_bin
from pydub import AudioSegment
from tqdm import tqdm


@contextmanager
def complete_file(path: Path) -> Iterator[Path]:
    """Gives a ``.part`` sibling of ``path`` to write, then renames it to ``path``.

    An interrupted write therefore never leaves a truncated ``path``.
    """
    partial = path.with_name(path.name + ".part")
    yield partial
    partial.replace(path)


def download(url: str, file_path: Path):
    """Downloads ``url`` to ``file_path``, with a progress bar."""
    # Zenodo often needs more than the default 5 seconds to answer.
    with httpx.Client(timeout=60) as client, client.stream("GET", url) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with (
            complete_file(Path(file_path)) as partial,
            partial.open("wb") as file,
            tqdm(
                desc=f"Downloading: {url}",
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
            ) as progress,
        ):
            for chunk in response.iter_bytes():
                file.write(chunk)
                progress.update(len(chunk))


def youtube_download(save_path: Path, debate_ids: Iterable, debate_urls: Iterable):
    """Downloads the audio of each debate video to ``<save_path>/<id>/full_audio.wav``.

    The file is mono at 16 kHz, the rate that the audio featurizers read.
    A debate whose file already exists is skipped, so a retried download
    resumes after the last complete debate. The file is renamed when complete,
    so an interrupted conversion is not mistaken for a complete debate.

    YouTube requires a JavaScript runtime, which the ``deno`` package installs.
    It also blocks a client that sends too many requests, so each download waits
    5 to 10 seconds, as the documentation of yt-dlp recommends.
    """
    for debate_id, url in tqdm(dict(zip(debate_ids, debate_urls)).items()):
        folder = Path(save_path).joinpath(debate_id)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder.joinpath("full_audio.wav")
        partial = folder.joinpath("partial_audio")
        if path.exists():
            logging.info(f"Skipping {url}, since {path} already exists")
            continue
        options = {
            "format": "bestaudio/best",
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "wav",
                    "preferredquality": "192",
                }
            ],
            "postprocessor_args": {"extractaudio": ["-ar", "16000", "-ac", "1"]},
            "outtmpl": partial.as_posix(),
            # An environment that is not activated is not on the system path.
            "js_runtimes": {"deno": {"path": find_deno_bin()}},
            "sleep_interval": 5,
            "max_sleep_interval": 10,
        }
        with yt_dlp.YoutubeDL(options) as downloader:
            downloader.download([url])
        partial.with_suffix(".wav").replace(path)


def build_once(path: Path, build: Callable[[Path], None]):
    """Runs ``build`` on a ``.part`` sibling of ``path``, then renames it to ``path``.

    ``path`` exists only after a complete build, so the next run retries a build
    that failed. The sibling keeps what the failed build wrote, so that steps
    which skip existing files can resume.
    """
    if path.exists():
        return
    partial = path.with_name(path.name + ".part")
    partial.mkdir(parents=True, exist_ok=True)
    build(partial)
    partial.rename(path)


def extract_zip(url: str, data_path: Path):
    """Downloads a zip archive into ``data_path`` and extracts it there."""
    logging.info(f"Downloading {url}...")
    data_path.mkdir(parents=True, exist_ok=True)
    archive = data_path.joinpath("data.zip")
    download(url=url, file_path=archive)
    with zipfile.ZipFile(archive) as files:
        files.extractall(data_path)
    archive.unlink()


def trimmed_recording(dialogue_id: str, audio_path: Path, links: pd.DataFrame):
    """The full debate recording without the trimmed start and end."""
    recording = AudioSegment.from_file(
        audio_path.joinpath(dialogue_id, "full_audio.wav")
    )
    row = links[links.id == dialogue_id]
    start = row["startMin"].values[0] * 60 + row["startSec"].values[0]
    end = row["endMin"].values[0] * 60 + row["endSec"].values[0]
    # A zero end trim keeps the end, since recording[start:-0] is empty.
    return recording[start * 1000 : -end * 1000 if end > 0 else None]


def export_clip(recording, path: Path, start: float, end: float):
    """Writes the seconds ``start`` to ``end`` of ``recording`` as a mono clip.

    A clip that exists is kept, so that a retried build resumes.
    """
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    clip = recording[start * 1000 : end * 1000].set_channels(1)
    with complete_file(path) as partial:
        clip.export(partial, format="wav").close()
