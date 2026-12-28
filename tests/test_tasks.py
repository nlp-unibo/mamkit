"""The Lightning model and the Task component, end to end on the toy corpus."""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch as th
from cinnamon.registry import Registry
from lightning.pytorch.loggers import CSVLogger
from torchmetrics.classification import MulticlassF1Score

from mamkit.components import features
from mamkit.components.encoders import TextBiLSTM
from mamkit.components.lightning import MAMKitLightningModel, import_path
from mamkit.components.loaders import Toy
from mamkit.components.splits import ColumnSplit
from mamkit.components.tasks import Task, balanced_weights, plain
from mamkit.configurations.experiments.toy import (
    TOY_CLASSIFIER,
    TOY_LOADER,
    TOY_TASK,
    TOY_TEXT_BILSTM,
)
from mamkit.configurations.metrics import BINARY_F1
from mamkit.configurations.splits import ALL_TRAIN_SPLIT


def test_import_path_names_classes():
    assert import_path("torch.optim.Adam") is th.optim.Adam


def test_lightning_model_weighs_the_loss_by_class():
    model = MAMKitLightningModel(
        th.nn.Identity(), class_weights=[1.0, 3.0], optimizer_args={"lr": 0.1}
    )
    assert model.loss.weight.tolist() == [1.0, 3.0]
    model.model = th.nn.Linear(2, 2)
    [group] = model.configure_optimizers().param_groups
    assert group["lr"] == 0.1


def test_toy_task_trains_and_scores_every_split(registry, tmp_path):
    task = Registry.from_key(TOY_TASK)
    task.save_path = tmp_path
    results = task.run()

    [run] = results["runs"]
    assert (run["seed"], run["split"]) == (42, 0)
    assert set(run) == {"seed", "split", "validation", "test"}
    assert set(run["test"]) == {"loss", "f1"}
    # The cue word makes the toy corpus easy.
    assert results["test"]["f1"]["mean"] > 0.9
    assert results["test"]["f1"]["std"] == 0.0
    assert json.loads((tmp_path / "results.json").read_text()) == results


def test_balanced_weights_give_every_class_the_same_total():
    assert balanced_weights([0, 0, 0, 1], 2) == pytest.approx([4 / 6, 4 / 2])
    # No training sample shows the third class.
    weights = balanced_weights([0, 0, 0, 1], 3)
    assert weights == pytest.approx([4 / 9, 4 / 3, 1])
    # A validation batch can hold that class alone.
    loss = th.nn.CrossEntropyLoss(weight=th.tensor(weights))
    assert loss(th.zeros(1, 3), th.tensor([2])).isfinite()


@pytest.fixture
def two_seeds(registry, tmp_path):
    """Builds the toy task for two seeds and one epoch, saved in one folder."""

    def build(**overrides):
        task = Registry.from_key(TOY_TASK, save_path=str(tmp_path), seeds=[1, 2])
        task.trainer_args = {**task.trainer_args, "max_epochs": 1}
        vars(task).update(overrides)
        return task

    return build


def test_an_interrupted_run_resumes_with_the_same_scores(
    two_seeds, tmp_path, monkeypatch
):
    # Two splits per seed, so that the second one follows a finished one.
    split = ColumnSplit.__call__
    monkeypatch.setattr(ColumnSplit, "__call__", lambda *args: split(*args) * 2)
    expected = two_seeds(save_path=tmp_path / "uninterrupted").run()
    train, trained = Task.train, []

    def crash_on_the_second_run(self, *args):
        if trained:
            raise KeyboardInterrupt
        trained.append(1)
        return train(self, *args)

    monkeypatch.setattr(Task, "train", crash_on_the_second_run)
    with pytest.raises(KeyboardInterrupt):
        two_seeds().run()
    assert not (tmp_path / "results.json").exists()

    # Only the missing runs train, and they draw the numbers they would have drawn.
    trained.clear()
    monkeypatch.setattr(
        Task, "train", lambda self, *args: trained.append(1) or train(self, *args)
    )
    assert two_seeds().run() == expected
    assert len(trained) == 3
    # A finished task trains nothing, and another seed trains only itself.
    assert two_seeds().run() == expected
    assert len(two_seeds(seeds=[1, 2, 3]).run()["runs"]) == 6
    assert len(trained) == 5


def test_a_resumed_run_says_what_it_found(two_seeds, tmp_path, caplog):
    caplog.set_level("INFO")
    two_seeds(seeds=[1]).run()
    assert "Resuming" not in caplog.text
    two_seeds().run()
    assert f"Resuming {tmp_path}, finished splits: 1" in caplog.text


def test_class_weights_follow_the_training_set(two_seeds, monkeypatch):
    seen = []
    init = MAMKitLightningModel.__init__

    def record(self, *args, **kwargs):
        seen.append(kwargs["class_weights"])
        init(self, *args, **kwargs)

    monkeypatch.setattr(MAMKitLightningModel, "__init__", record)
    task = two_seeds(seeds=[1], class_weights="balanced")
    task.run()
    [split] = Registry.from_key(task.split)(Registry.from_key(task.loader))
    assert seen == [balanced_weights(split.train.labels, 2)]
    assert seen[0][0] != seen[0][1]


def test_class_weights_cover_a_class_that_the_corpus_lacks(two_seeds, monkeypatch):
    classifier = Registry.retrieve_configuration(TOY_CLASSIFIER)
    monkeypatch.setattr(classifier, "head", [3])
    task = two_seeds(seeds=[1], class_weights="balanced")
    assert "f1" in task.run()["test"]


def test_a_featurizer_that_draws_numbers_does_not_change_the_scores(
    two_seeds, tmp_path, monkeypatch
):
    # A pretrained model draws numbers when it loads, which happens in the first
    # split of a run, so in another split of a resumed run.
    expected = two_seeds(save_path=tmp_path / "quiet").run()
    transform = features.transform
    monkeypatch.setattr(
        features, "transform", lambda *args: th.rand(7) is None or transform(*args)
    )
    assert two_seeds(save_path=tmp_path / "loud").run() == expected


def test_a_limited_test_set_scores_the_samples_it_predicts(two_seeds, tmp_path):
    task = two_seeds(seeds=[1])
    task.trainer_args["limit_test_batches"] = 2
    task.run()
    table = pd.read_csv(tmp_path / "predictions.csv")
    data = Registry.from_key(task.loader).data
    assert set(table.groupby("set").size()) == {2 * task.batch_size}
    assert list(data.label[table.row]) == list(table.label)


def test_several_devices_are_rejected_before_training(two_seeds, tmp_path):
    task = two_seeds()
    task.trainer_args["devices"] = 2
    with pytest.raises(ValueError, match="one device"):
        task.run()
    assert not (tmp_path / "runs.json").exists()


def test_values_without_a_json_form_are_told_apart():
    distinct = [th.nn.ReLU, th.nn.Tanh, Path("a"), Path("b"), th.float16, th.float32]
    distinct += [import_path, balanced_weights]
    assert len({plain(value) for value in distinct}) == len(distinct)
    assert plain({"b", "a"}) == ["a", "b"]
    # An address differs in the next run, so the class stands for the object.
    assert plain(object()) == plain(object()) == "builtins.object"


def test_predictions_name_the_rows_of_the_corpus(two_seeds, tmp_path):
    task = two_seeds()
    task.run()
    table = pd.read_csv(tmp_path / "predictions.csv")
    assert list(table.columns) == [
        "seed",
        "split",
        "set",
        "row",
        "label",
        "prediction",
    ]
    data = Registry.from_key(task.loader).data
    assert list(data.label[table.row]) == list(table.label)
    assert set(data.split[table[table.set == "test"].row]) == {"TEST"}


def test_other_metrics_read_the_saved_predictions(two_seeds, tmp_path, monkeypatch):
    f1 = two_seeds().run()["test"]["f1"]
    monkeypatch.setattr(Task, "train", lambda *args: pytest.fail("trained again"))
    test = two_seeds(metrics={"claims": BINARY_F1}).run()["test"]
    assert set(test) == {"loss", "claims"}
    table = pd.read_csv(tmp_path / "predictions.csv")
    table = table[(table.seed == 1) & (table.set == "test")]
    predictions, labels = th.tensor(table[["prediction", "label"]].to_numpy()).T
    macro = MulticlassF1Score(num_classes=2, average="macro")
    assert macro(predictions, labels).item() == f1["per_seed_mean"][0]


def test_the_pooled_score_reads_every_split_of_a_seed(two_seeds):
    def outputs(labels, predictions):
        size = len(labels)
        return {
            "loss": 0.0,
            "row": [0] * size,
            "label": labels,
            "prediction": predictions,
        }

    runs = [
        {"seed": 1, "split": 0, "test": outputs([0], [0])},
        {"seed": 1, "split": 1, "test": outputs([0, 1, 1], [1, 1, 1])},
        {"seed": 2, "split": 0, "test": outputs([0], [0])},
        {"seed": 2, "split": 1, "test": outputs([1], [1])},
    ]
    f1 = two_seeds().results(runs)["test"]["f1"]
    # Fold 0 scores 1. Fold 1 scores 0 and 0.8. Together, 2/3 and 0.8.
    assert f1["per_seed_mean"] == pytest.approx([(1 + 0.4) / 2, 1])
    assert f1["per_seed_pooled"] == pytest.approx([(2 / 3 + 0.8) / 2, 1])
    assert f1["pooled_mean"] == pytest.approx(((2 / 3 + 0.8) / 2 + 1) / 2)


def test_every_split_has_its_own_checkpoint(two_seeds, tmp_path):
    for _ in range(2):
        two_seeds().run()
        found = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*.ckpt"))
        assert found == [Path(f"seed-{seed}_split-0/best.ckpt") for seed in (1, 2)]
        # A split that starts again replaces its checkpoint.
        (tmp_path / "runs.json").unlink()


def test_a_task_can_run_without_checkpoints(two_seeds, tmp_path):
    task = two_seeds(seeds=[1])
    task.trainer_args["enable_checkpointing"] = False
    assert "f1" in task.run()["test"]
    assert not list(tmp_path.rglob("*.ckpt"))


def test_a_resumed_run_can_change_its_surroundings(two_seeds, monkeypatch):
    expected = two_seeds().run()
    monkeypatch.setattr(Task, "train", lambda *args: pytest.fail("trained again"))
    task = two_seeds()
    task.trainer_args |= {"enable_progress_bar": False, "accelerator": "auto"}
    loader = Registry.retrieve_configuration(TOY_LOADER)
    monkeypatch.setattr(loader, "base_data_path", "elsewhere")
    assert task.run() == expected


def test_saved_runs_of_another_configuration_are_not_reused(
    two_seeds, tmp_path, monkeypatch
):
    two_seeds(seeds=[1]).run()
    with pytest.raises(ValueError, match=r"another config.*in task.batch_size\."):
        two_seeds(batch_size=4).run()
    # A value of a part that the task names by key counts as well.
    encoder = Registry.retrieve_configuration(TOY_TEXT_BILSTM)
    monkeypatch.setattr(encoder, "dropout_rate", 0.9)
    with pytest.raises(ValueError, match="text-bilstm.*dropout_rate"):
        two_seeds().run()


def test_registered_tasks_never_share_a_results_folder(registry):
    tasks = [key for key in registry if key.name == "task" and key != TOY_TASK]
    folders = {key: Registry.from_key(key).folder for key in tasks}
    assert len(set(folders.values())) == len(tasks)
    [hubert, *_] = [key for key in tasks if "hubert" in str(key)]
    assert folders[hubert].name == "audio.model_card=facebook-hubert-base-ls960"
    assert Registry.from_key(hubert, save_path="mine").folder == Path("mine")


def test_an_object_among_the_trainer_arguments_is_described_by_its_class(two_seeds):
    task = two_seeds(trainer_args={"plugins": CSVLogger("logs")})
    name = task.description()["task"]["trainer_args"]["plugins"]
    assert name == "lightning.pytorch.loggers.csv_logs.CSVLogger"


class ReadsContext(th.nn.Module):
    """A custom model over the input and its context, with one shared encoder."""

    def __init__(self):
        super().__init__()
        self.encoder = TextBiLSTM(embedding_dim=8, lstm_weights=[4])
        self.head = th.nn.Linear(16, 2)
        self.empty = 0

    def forward(self, batch):
        context = batch["context"]
        self.empty += int((context["text"]["input_mask"].sum(dim=1) == 0).sum())
        vectors = [self.encoder(sample) for sample in (batch, context)]
        return self.head(th.cat(vectors, dim=-1))


def test_a_custom_model_learns_from_the_context(two_seeds, monkeypatch):
    # The label is only in the context, so a model without it cannot learn it.
    rows = Toy.rows

    def move_the_cue(self):
        data = rows(self)
        cues = data.label.map({0: "bad", 1: "good"})
        # One sample in ten of the class 0 has no context at all.
        cues[(data.label == 0) & (data.index % 10 == 0)] = ""
        return data.assign(text=[f"vote {i}" for i in data.index], context=cues)

    columns = {"inputs": {"text": "text"}, "context": {"text": "context"}}
    monkeypatch.setattr(Toy, "rows", move_the_cue)
    monkeypatch.setattr(Toy, "columns", lambda self: {**columns, "label": "label"})
    models = []
    build = Registry.from_key
    task = two_seeds(seeds=[1], save_path=None)
    task.trainer_args["max_epochs"] = 15

    def from_key(key, **overrides):
        if key == task.model:
            models.append(ReadsContext())
            return models[-1]
        return build(key, **overrides)

    monkeypatch.setattr(Registry, "from_key", from_key)
    assert task.run()["test"]["f1"]["mean"] > 0.9
    assert models[0].empty > 0


def test_task_without_validation_trains_for_the_configured_epochs(registry, tmp_path):
    # AllTrain yields no validation or test set, so nothing is scored.
    task = Registry.from_key(TOY_TASK)
    task.split = ALL_TRAIN_SPLIT
    task.save_path = tmp_path
    task.seeds = [1, 2]
    task.trainer_args = {**task.trainer_args, "max_epochs": 1}
    results = task.run()
    assert results == {"runs": [{"seed": 1, "split": 0}, {"seed": 2, "split": 0}]}


def test_task_builds_its_featurizers_once_per_run(registry, tmp_path, monkeypatch):
    built = []
    featurizers = Task.featurizers
    monkeypatch.setattr(
        Task, "featurizers", lambda self: built.append(1) or featurizers(self)
    )
    task = Registry.from_key(TOY_TASK)
    task.save_path = tmp_path
    task.seeds = [1, 2]
    task.trainer_args = {**task.trainer_args, "max_epochs": 1}
    task.run()
    assert built == [1]
