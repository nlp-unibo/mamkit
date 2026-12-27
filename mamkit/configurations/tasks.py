"""The configuration of a task."""

from typing import Any, Dict, List, Literal, Optional, Union

from cinnamon.configuration import Configuration, Param, condition
from cinnamon.registry import RegistrationKey


class TaskConfig(Configuration):
    """Fields every task shares."""

    loader: RegistrationKey = Param(description="The corpus")
    split: RegistrationKey = Param(description="The split strategy")
    text: Optional[RegistrationKey] = Param(None, description="Text featurizer")
    audio: Optional[RegistrationKey] = Param(None, description="Audio featurizer")
    model: RegistrationKey = Param(description="The model, built once per run")
    metrics: Dict[str, RegistrationKey] = Param(description="Metrics by name")
    seeds: List[int] = Param(description="One run per seed and split")
    loss: str = Param("torch.nn.CrossEntropyLoss", description="Import path")
    class_weights: Union[None, Literal["balanced"], List[float]] = Param(
        None,
        description="Weight of each class in the loss; balanced computes them "
        "from each training set",
    )
    optimizer: str = Param("torch.optim.Adam", description="Import path")
    optimizer_args: Dict[str, Any] = Param({})
    batch_size: int = Param(8, ge=1)
    patience: int = Param(5, ge=1, description="Early stopping patience in epochs")
    trainer_args: Dict[str, Any] = Param({})
    save_path: Optional[str] = Param(
        None,
        description="Folder of the run; a run resumes the one that the folder holds",
    )

    @condition
    def featurizers_match_input_mode(self) -> bool:
        """Each modality that the loader reads has a featurizer, and no other."""
        modalities = self.loader.input_mode.split("-")
        return ("text" in modalities) == (self.text is not None) and (
            "audio" in modalities
        ) == (self.audio is not None)
