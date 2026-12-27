"""Configurations of the loaders, one per corpus, and their registration."""

from typing import Literal, Optional, get_args

from cinnamon.configuration import Configuration, Param
from cinnamon.registry import Namespace, Registry, register

NAMESPACE = Namespace("mamkit")

#: The modalities a loader reads, as registered and as tagged in its key.
InputMode = Literal["text-only", "audio-only", "text-audio"]


class LoaderConfig(Configuration):
    """Fields every loader shares."""

    task_name: str = Param(description="Task of the corpus, such as asd or afc")
    input_mode: InputMode = Param(
        "text-only", description="Modalities that the loader reads"
    )
    base_data_path: Optional[str] = Param(
        None, description="Folder that holds the corpus folder; None is the cwd"
    )
    drop_duplicates: bool = Param(
        True, description="Keep only the first annotation of each utterance"
    )


class DownloadedConfig(LoaderConfig):
    """Fields of the loaders that download a corpus."""

    archive_url: Optional[str] = Param(
        None,
        description="Trusted source of the archive; None is the published one",
    )


class UKDebatesConfig(DownloadedConfig):
    task_name: Literal["asd"] = Param("asd")


class MMUSEDConfig(DownloadedConfig):
    task_name: Literal["asd", "acc"] = Param(description="asd or acc")


class MMUSEDFallacyConfig(DownloadedConfig):
    task_name: Literal["afc", "afd"] = Param(description="afc or afd")
    with_context: bool = Param(
        False,
        description="Give the previous sentences of the dialogue to the model, "
        "as the context of each sample",
    )
    context_window: int = Param(3, description="Previous sentences; -1 keeps all")


class MArgConfig(DownloadedConfig):
    task_name: Literal["arc"] = Param("arc")
    confidence: float = Param(
        0.85, description="Minimum annotation confidence, 0.85 or 1.0"
    )
    clip_buffer: float = Param(
        2.0, ge=0.0, description="Seconds kept before and after each sentence"
    )


@register
def register_loaders():
    """One loader per corpus, task, and input mode, which are also its tags."""
    for config, component, corpus, tasks in (
        (UKDebatesConfig, "UKDebates", "ukdebates", ["asd"]),
        (MArgConfig, "MArg", "marg", ["arc"]),
        (MMUSEDConfig, "MMUSED", "mmused", ["asd", "acc"]),
        (MMUSEDFallacyConfig, "MMUSEDFallacy", "mmused-fallacy", ["afc", "afd"]),
    ):
        for task in tasks:
            for input_mode in get_args(InputMode):
                Registry.register_configuration(
                    config=config(task_name=task, input_mode=input_mode),
                    key=NAMESPACE.key("loader", corpus, task, input_mode),
                    component=f"mamkit.components.loaders.{component}",
                )
