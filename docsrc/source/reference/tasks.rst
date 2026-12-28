Tasks
=====

A task is one experiment from start to finish: a corpus, a split strategy, a featurizer per modality, a model, its metrics, and a list of seeds.
``Task`` is registered with ``run_method="run"``, so ``cmn-run`` drives it from the command line.

.. code-block:: python

   from pathlib import Path

   import mamkit
   from cinnamon.registry import Registry
   from mamkit.configurations.experiments.toy import TOY_TASK

   Registry.build(directory=Path(mamkit.__file__).parent)
   results = Registry.from_key(TOY_TASK, seeds=[42, 1337]).run()

What a run does
---------------

``run`` builds the loader, the split strategy, and the featurizers once.
The featurizers therefore compute pretrained and MFCC features once, for every seed and split.
Then, for each seed, in order:

1. Seed Python, NumPy, and PyTorch through Lightning, and compute the splits.
2. For each split, fit the featurizers on the training set and transform every set.
3. Seed the generators again, build a fresh model from its key, and pass the fitted vocabulary to every module that defines ``load_vocabulary``.
4. Train with early stopping on the validation loss, with ``patience`` epochs, and keep the checkpoint with the lowest validation loss.
5. Score that checkpoint on the validation set and on the test set.

A split without a validation set trains for ``max_epochs`` and scores the last weights.
A split without a test set is not scored on it.

``trainer_args`` go to the Lightning ``Trainer`` unchanged.
A task trains on one device, which is the default of ``devices``, and it rejects a larger number.
With ``limit_test_batches``, it scores only the samples that the trainer tests.
The registered experiments set ``accelerator`` to ``auto``, ``devices`` to 1, ``accumulate_grad_batches`` to 3, and ``max_epochs`` to the value of their source.

What a run writes
-----------------

``run`` returns the results, and with ``save_path`` it also writes them to ``results.json`` there:

.. code-block:: text

   {
     "runs": [{"seed": 42, "split": 0, "validation": {...}, "test": {...}}, ...],
     "test": {
       "f1": {"per_seed_mean": [...], "per_seed_std": [...], "mean": ..., "std": ...,
              "per_seed_pooled": [...], "pooled_mean": ..., "pooled_std": ...}
     },
     "validation": {...}
   }

``runs`` holds every score of every seed and split.
For each set and metric, ``per_seed_mean`` and ``per_seed_std`` summarize the splits of each seed, and ``mean`` and ``std`` summarize the per-seed means.
``per_seed_pooled`` is computed once over the predictions of all the splits of a seed, and ``pooled_mean`` and ``pooled_std`` summarize it.
The mean over the splits and the pooled score differ when a small test set lacks a class, as in leave-one-dialogue-out folds.

``predictions.csv`` holds one line per seed, split, set, and sample.
Its columns are ``seed``, ``split``, ``set``, ``row``, ``label``, and ``prediction``.
``row`` is the position of the sample in the ``data`` of the loader, which gives its text and its dialogue.

The folder ``seed-<seed>_split-<split>`` holds the logs of that run and its checkpoint, ``best.ckpt``.
The checkpoint is ``last.ckpt`` for a split without a validation set.
With ``enable_checkpointing`` set to ``False`` in ``trainer_args``, a run writes no checkpoint and scores the last weights.

Class weights
-------------

``class_weights`` weigh the loss per class.
``"balanced"`` computes them from the training labels of each split, after duplicates and recurring sentences are left out.
The weight of a class is the number of training samples divided by the number of classes and by the count of that class.
A class without any training sample has weight 1.
The number of classes is the output width of the model.
The registered experiments use ``"balanced"``, except those whose paper weighs no class.

Resuming a run
--------------

``save_path`` names the folder of a run, and the same folder resumes it:

.. code-block:: python

   # The first call stops early. The second one trains only what is missing.
   Registry.from_key(TOY_TASK, seeds=[42, 1337], save_path="runs/toy").run()
   Registry.from_key(TOY_TASK, seeds=[42, 1337], save_path="runs/toy").run()

There is no other option to set.
The predictions of each seed and split are written to ``runs.json`` in that folder as soon as they are known.
A task whose folder holds this file reads the predictions back, logs how many splits are finished, and trains the others.
A folder without it starts a new run.
A task without a ``save_path`` writes nothing, so it cannot resume.

The registered experiments set a ``save_path`` under ``results``, relative to the working directory.
A task started from ``cmn-run`` therefore resumes when the command runs again from the same directory.
The variants of an experiment, such as those that read HuBERT or WavLM, write to a folder of their own inside it.

Each split starts from its seed, so resuming does not change the scores.
A split that was interrupted during its training starts again from its first epoch.
More ``seeds`` extend a finished run in the same way.

``runs.json`` also stores the version of MAMKit and every configuration that the task reaches through its keys.
If any value differs, ``run`` raises an error that names it, instead of mixing the scores of two experiments.
Some values can change between two runs, because they do not define the experiment:

1. The ``metrics``, since every score is computed from the saved predictions. Another metric therefore needs no training.
2. The folders and the device: ``base_data_path``, ``cache_path``, ``embedding_path``, and ``device``.
3. The trainer arguments ``accelerator``, ``logger``, ``log_every_n_steps``, ``enable_progress_bar``, and ``enable_model_summary``.

Choose another ``save_path``, or delete ``runs.json`` to start again.
A value that is neither JSON, a class, nor a function is compared by its ``repr``, or by its class when the ``repr`` is a memory address.
A change in the code of a component is not detected, so delete ``runs.json`` after such a change.

API
---

.. automodule:: mamkit.components.tasks
   :members:

.. automodule:: mamkit.components.lightning
   :members:
