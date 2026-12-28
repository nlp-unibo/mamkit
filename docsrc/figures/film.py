"""Draw the showcase video of MAMKit: ``python docsrc/figures/film.py mamkit.mp4``.

``film.html`` holds the slides. The scores come from the corpus tutorial, the
number of experiments from the registry, and the sound from the clips of the
tutorial corpus, so the video shows what the package does. The video is not part
of the repository. The script needs ``playwright`` with Chromium, and ``ffmpeg``.
"""

import argparse
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile
from cinnamon.registry import Registry
from playwright.sync_api import sync_playwright

import mamkit
from mamkit.configurations.experiments.toy import TOY_TASK


def facts() -> dict:
    """The numbers that the slides show."""
    docs = Path(__file__).resolve().parents[1]
    tutorial = docs / "source" / "tutorials" / "custom-corpus.rst"
    scores = re.findall(
        r"^ +(text-only|audio-only|text-audio) +([\d.]+) ± ([\d.]+)$",
        tutorial.read_text("utf-8"),
        re.MULTILINE,
    )
    assert len(scores) == 3, scores
    Registry.build(directory=Path(mamkit.__file__).parent)
    tasks = Registry.retrieve_keys(names="task", namespaces="mamkit")
    return {"scores": scores, "experiments": len(set(tasks) - {TOY_TASK})}


def draw(worker: int, workers: int, fps: int, data: dict, folder: Path):
    """Saves every ``workers``-th second of the film as one image per frame."""
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.goto(Path(__file__).resolve().with_name("film.html").as_uri(), wait_until="networkidle")
        page.evaluate("load", data)
        previous, image = None, None
        for frame in range(round(page.evaluate("TOTAL") * fps)):
            if frame // fps % workers != worker:
                continue
            state = page.evaluate("render", frame / fps)
            # A slide at rest gives the same picture in every frame.
            if state != previous:
                image, previous = page.screenshot(), state
            folder.joinpath(f"{frame:05d}.png").write_bytes(image)
        timing = page.evaluate("({sounds: SOUNDS, total: TOTAL})")
        browser.close()
    return timing


def record(timing: dict, folder: Path) -> Path:
    """Places a falling and a rising clip of the tutorial corpus in the film."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
    from spoken_claims.components.loaders import SpokenClaims

    corpus = SpokenClaims(
        task_name="asd", input_mode="text-audio", base_data_path=str(folder)
    )
    rate = corpus.sample_rate
    track = np.zeros(int(timing["total"] * rate))
    for pitch, times in zip([(400, 200), (200, 400)], timing["sounds"]):
        path = next(row.clip for row in corpus.data.itertuples() if row.pitch == pitch)
        clip, _ = soundfile.read(path)
        # A short fade at both ends avoids a click.
        edge = np.minimum(1, np.arange(len(clip)) / (0.02 * rate))
        for time in times:
            start = int(time * rate)
            track[start : start + len(clip)] += clip * edge * edge[::-1]
    path = folder / "sound.wav"
    soundfile.write(path, track, rate)
    return path


def main(video: Path, fps: int = 30, workers: int = 4):
    data = facts()
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        with ThreadPoolExecutor(workers) as pool:
            drawn = [
                pool.submit(draw, worker, workers, fps, data, folder)
                for worker in range(workers)
            ]
            timings = [part.result() for part in drawn]
        sound = record(timings[0], folder)
        command = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps)]
        command += ["-i", str(folder / "%05d.png"), "-i", str(sound)]
        command += ["-vf", "scale=out_range=tv:out_color_matrix=bt709,format=yuv420p"]
        command += ["-c:v", "libx264", "-crf", "16", "-preset", "fast"]
        command += ["-colorspace", "bt709", "-color_trc", "bt709"]
        command += ["-color_primaries", "bt709", "-c:a", "aac", "-ar", "48000"]
        command += ["-movflags", "+faststart", str(video)]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    main(parser.parse_args().video)
