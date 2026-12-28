"""The task that trains and scores one experiment over seeds and splits."""

import copy
import json
import logging
from functools import partial
from pathlib import Path
from typing import Dict, Iterator, List, Literal, Optional, Union

import lightning as L
import numpy as np
import pandas as pd
import torch as th
from cinnamon.registry import RegistrationKey, Registry
from cinnamon.utility.dependencies import iter_dependency_keys
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

from mamkit import __version__
from mamkit.components import features
from mamkit.components.lightning import MAMKitLightningModel
from mamkit.utility.data import complete_file


def plain(value):
    """A JSON form of a value that JSON does not have.

    A class or a function gives its import path, and an object its ``repr``. An
    object whose ``repr`` is a memory address, which changes between two runs,
    gives the import path of its class.
    """
    if isinstance(value, RegistrationKey):
        return value.to_dict()
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    text = repr(value)
    if hasattr(value, "__qualname__"):
        text = f"{value.__module__}.{value.__qualname__}"
    elif " at 0x" in text:
        text = f"{type(value).__module__}.{type(value).__qualname__}"
    return text


def balanced_weights(labels: List[int], classes: int) -> List[float]:
    """The weight ``n / (classes * count)`` of each class over ``n`` labels.

    A class that ``labels`` never hold has weight 1. It never weighs the training
    loss, and a weight of 0 gives NaN on a validation batch of that class alone.
    """
    counts = np.bincount(labels, minlength=classes)
    weights = len(labels) / (classes * np.maximum(counts, 1))
    return np.where(counts > 0, weights, 1.0).tolist()


def predictions_table(runs: List[Dict]) -> pd.DataFrame:
    """One line per seed, split, set, and sample."""
    names = ["row", "label", "prediction"]
    tables = [
        pd.DataFrame({name: run[part][name] for name in names}).assign(
            seed=run["seed"], split=run["split"], set=part
        )
        for run in runs
        for part in ("validation", "test")
        if part in run
    ]
    columns = ["seed", "split", "set", *names]
    return pd.concat(tables)[columns] if tables else pd.DataFrame(columns=columns)


def differences(old, new, path: str = "") -> Iterator[str]:
    """The path of every value that differs between two nested dictionaries."""
    if isinstance(old, dict) and isinstance(new, dict):
        for name in sorted({*old, *new}):
            inner = f"{path}.{name}" if path else name
            yield from differences(old.get(name), new.get(name), inner)
    elif old != new:
        yield path


class Task:
    """Trains a model on every split of a loader, once per seed.

    ``run`` builds the featurizers once, so the features that a pretrained
    model or MFCCs compute are shared by every seed and split. For each seed
    and split, it refits the featurizers on the training set, builds a fresh
    model, and trains it on one device with early stopping on the validation
    loss. It scores the best checkpoint on the validation and test sets. A
    split without a validation set trains for the configured epochs and scores
    the last weights. ``text`` and ``audio`` name the featurizer of each
    modality that the model reads.

    ``class_weights`` weigh the loss per class. ``"balanced"`` computes them from
    the training labels of each split.

    The results hold every score per seed and split, the mean and standard
    deviation over the splits of each seed, and the mean and standard
    deviation of those per-seed means. The pooled score of a seed is computed
    once over the predictions of all its splits.

    With ``save_path``, the results are written to ``results.json`` there, and
    the predictions to ``predictions.csv``. The predictions of each seed and
    split are written to ``runs.json`` as soon as they are known. A later
    ``run`` with the same configuration reads them back and trains only what is
    missing. The scores are always computed from the predictions, so other
    ``metrics`` need no training. The checkpoint and the logs of each seed and
    split are in ``seed-<seed>_split-<split>``.
    """

    def __init__(
        self,
        loader: RegistrationKey,
        split: RegistrationKey,
        model: RegistrationKey,
        metrics: Dict[str, RegistrationKey],
        seeds: List[int],
        text: Optional[RegistrationKey] = None,
        audio: Optional[RegistrationKey] = None,
        loss: str = "torch.nn.CrossEntropyLoss",
        class_weights: Union[None, Literal["balanced"], List[float]] = None,
        optimizer: str = "torch.optim.Adam",
        optimizer_args: Optional[Dict] = None,
        batch_size: int = 8,
        patience: int = 5,
        trainer_args: Optional[Dict] = None,
        save_path: Optional[str] = None,
    ):
        self.loader = loader
        self.split = split
        self.text = text
        self.audio = audio
        self.model = model
        self.metrics = metrics
        self.seeds = seeds
        self.loss = loss
        self.class_weights = class_weights
        self.optimizer = optimizer
        self.optimizer_args = optimizer_args or {}
        self.batch_size = batch_size
        self.patience = patience
        self.trainer_args = trainer_args or {}
        self.save_path = None if save_path is None else Path(save_path)

    def featurizers(self) -> Dict[str, features.Featurizer]:
        return {
            modality: Registry.from_key(key)
            for modality, key in (("text", self.text), ("audio", self.audio))
            if key is not None
        }

    def train(
        self,
        split,
        featurizers: Dict[str, features.Featurizer],
        seed: int,
        folder: Optional[Path],
    ) -> Dict[str, Dict]:
        """Trains one model on one split and returns its predictions.

        The validation set and the test set each give the loss, and the row, the
        label, and the predicted class of every sample that the trainer tests.
        """
        features.fit(split.train, featurizers)
        sets = {
            name: features.transform(dataset, featurizers)
            for name, dataset in zip(("train", "validation", "test"), split)
            if dataset is not None
        }
        model_inputs = {}
        for featurizer in featurizers.values():
            featurizer.clear()
            model_inputs.update(featurizer.model_inputs())

        # Loading a pretrained featurizer draws random numbers, and a resumed run
        # does not load it in the same split as an uninterrupted one.
        L.seed_everything(seed)
        model = Registry.from_key(self.model)
        if model_inputs:
            for module in model.modules():
                if hasattr(module, "load_vocabulary"):
                    module.load_vocabulary(**model_inputs)

        collate = partial(features.collate, featurizers=featurizers)
        class_weights = self.class_weights
        if class_weights == "balanced":
            # The training labels can lack a class, so the model gives their number.
            batch, _ = collate([sets["train"][0]])
            with th.no_grad():
                classes = copy.deepcopy(model).eval()(batch).shape[-1]
            class_weights = balanced_weights(split.train.labels, classes)

        module = MAMKitLightningModel(
            model,
            loss=self.loss,
            class_weights=class_weights,
            optimizer=self.optimizer,
            optimizer_args=self.optimizer_args,
            metrics=Registry.from_keys(self.metrics),
        )
        loaders = {
            name: DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=name == "train",
                collate_fn=collate,
            )
            for name, dataset in sets.items()
        }

        validates = "validation" in loaders
        callbacks, checkpoint = [], None
        if validates:
            callbacks.append(
                EarlyStopping(monitor="val_loss", mode="min", patience=self.patience)
            )
        if self.trainer_args.get("enable_checkpointing", True):
            callbacks.append(
                ModelCheckpoint(
                    dirpath=folder,
                    filename="best" if validates else "last",
                    monitor="val_loss" if validates else None,
                    # A split that starts again replaces its checkpoint.
                    enable_version_counter=folder is None,
                )
            )
            checkpoint = "best" if validates else None
        trainer = L.Trainer(
            **{"devices": 1, **self.trainer_args},
            callbacks=callbacks,
            default_root_dir=folder,
        )
        if trainer.num_devices * trainer.num_nodes > 1:
            raise ValueError(
                "A task trains on one device, because each device would predict "
                "only a part of the test set. Set devices to 1 in trainer_args"
            )
        trainer.fit(module, loaders["train"], loaders.get("validation"))

        outputs = {}
        for name in ("validation", "test"):
            if name in loaders:
                [logged] = trainer.test(
                    module, loaders[name], ckpt_path=checkpoint, verbose=False
                )
                # A trainer with limit_test_batches tests only the first samples.
                size = len(module.predictions)
                outputs[name] = {
                    "loss": logged["test_loss"],
                    "row": sets[name].rows[:size],
                    "label": sets[name].labels[:size],
                    "prediction": module.predictions,
                }
        return outputs

    def description(self) -> Dict:
        """Every value that the predictions depend on, except the seeds.

        ``configurations`` holds the fields of each configuration that the task
        reaches through its keys. The metrics are left out, because they read
        the predictions. So are the settings that change where a run computes,
        reads, or logs, but not what it trains.
        """
        surroundings = {"base_data_path", "cache_path", "device", "embedding_path"}
        trainer_surroundings = {
            "accelerator",
            "enable_model_summary",
            "enable_progress_bar",
            "log_every_n_steps",
            "logger",
        }
        # Cinnamon sets the last two on a component that it builds.
        ignored = {"metrics", "seeds", "save_path", "registration_key", "build_args"}
        fields = {k: v for k, v in vars(self).items() if k not in ignored}
        fields["trainer_args"] = {
            k: v for k, v in self.trainer_args.items() if k not in trainer_surroundings
        }
        pending = [self.loader, self.split, self.model]
        pending += [key for key in (self.text, self.audio) if key is not None]
        configurations = {}
        while pending:
            key = pending.pop()
            if str(key) not in configurations:
                config = Registry.retrieve_configuration(key)
                configurations[str(key)] = {
                    k: v for k, v in config.values.items() if k not in surroundings
                }
                for dependency in config.dependencies.values():
                    pending += iter_dependency_keys(dependency)
        description = {
            "version": __version__,
            "task": fields,
            "configurations": configurations,
        }
        # The comparison with a stored description needs plain JSON values.
        return json.loads(json.dumps(description, default=plain))

    @property
    def folder(self) -> Optional[Path]:
        """``save_path``, or a folder in it for a variant of a registered task.

        The variants of a task, such as its HuBERT and WavLM ones, share the
        ``save_path`` of their registration. A ``save_path`` that the caller
        gives is used as it is.
        """
        key = getattr(self, "registration_key", None)
        if self.save_path is None or key is None or "save_path" in self.build_args:
            return self.save_path
        variant = [tag.replace("/", "-") for tag in sorted(key.compound_tags)]
        return self.save_path.joinpath(*variant)

    def finished_runs(self, description: Dict) -> List[Dict]:
        """The runs that ``runs.json`` holds, if they are of this task."""
        path = self.folder.joinpath("runs.json")
        if not path.is_file():
            return []
        stored = json.loads(path.read_text())
        changed = list(differences(stored["description"], description))
        if changed:
            raise ValueError(
                f"{path} holds the runs of another configuration or version, "
                f"which differs in {', '.join(changed)}. "
                "Delete it to start again, or choose another save_path"
            )
        return stored["runs"]

    def save(self, name: str, content: str):
        """Writes a text file to ``folder``, complete or not at all."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with complete_file(self.folder.joinpath(name)) as partial_file:
            partial_file.write_text(content)

    def score(self, outputs: List[Dict]) -> Dict[str, float]:
        """The metrics over the predictions of ``outputs`` taken together."""
        predictions, labels = (
            th.tensor([value for output in outputs for value in output[name]])
            for name in ("prediction", "label")
        )
        return {
            name: metric(predictions, labels).item()
            for name, metric in Registry.from_keys(self.metrics).items()
        }

    def results(self, runs: List[Dict]) -> Dict:
        """The scores of every run, and their summary per set and metric."""
        results = {"runs": [{"seed": r["seed"], "split": r["split"]} for r in runs]}
        for name in ("validation", "test"):
            scored = []
            for run, scores in zip(runs, results["runs"]):
                if name in run:
                    outputs = run[name]
                    scores[name] = {"loss": outputs["loss"], **self.score([outputs])}
                    scored.append(scores[name])
            if not scored:
                continue
            pooled = [
                self.score([run[name] for run in runs if run["seed"] == seed])
                for seed in self.seeds
            ]
            results[name] = {}
            for metric in scored[0]:
                # One row per seed, one column per split.
                values = np.array([scores[metric] for scores in scored]).reshape(
                    len(self.seeds), -1
                )
                per_seed = values.mean(axis=-1)
                summary = {
                    "per_seed_mean": per_seed.tolist(),
                    "per_seed_std": values.std(axis=-1).tolist(),
                    "mean": float(per_seed.mean()),
                    "std": float(per_seed.std()),
                }
                if metric in self.metrics:
                    per_seed = [scores[metric] for scores in pooled]
                    summary["per_seed_pooled"] = per_seed
                    summary["pooled_mean"] = float(np.mean(per_seed))
                    summary["pooled_std"] = float(np.std(per_seed))
                results[name][metric] = summary
        return results

    def run(self) -> Dict:
        finished = {}
        if self.save_path is not None:
            description = self.description()
            finished = {
                (run["seed"], run["split"]): run
                for run in self.finished_runs(description)
            }
            if finished:
                logging.info(
                    f"Resuming {self.folder}, finished splits: {len(finished)}"
                )
        loader = Registry.from_key(self.loader)
        strategy = Registry.from_key(self.split)
        featurizers = self.featurizers()
        runs = []
        for seed in self.seeds:
            L.seed_everything(seed)
            for index, split in enumerate(strategy(loader)):
                run = finished.get((seed, index))
                if run is None:
                    logging.info(f"Seed {seed}, split {index}")
                    folder = None
                    if self.save_path is not None:
                        folder = self.folder.joinpath(f"seed-{seed}_split-{index}")
                    outputs = self.train(split, featurizers, seed, folder)
                    run = {"seed": seed, "split": index, **outputs}
                    finished[seed, index] = run
                    if self.save_path is not None:
                        stored = list(finished.values())
                        content = {"description": description, "runs": stored}
                        self.save("runs.json", json.dumps(content))
                runs.append(run)

        results = self.results(runs)
        if self.save_path is not None:
            self.save("results.json", json.dumps(results, indent=1))
            self.save("predictions.csv", predictions_table(runs).to_csv(index=False))
        return results
