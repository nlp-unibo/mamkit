Configurations
==============

Each module of ``mamkit.configurations`` declares the keys that it registers, so a script imports a key from the module of its kind.
For example, ``COLUMN_SPLIT`` lives in ``mamkit.configurations.splits`` and ``MACRO_F1_2_CLASSES`` in ``mamkit.configurations.metrics``.
The modules ``models`` and ``tasks`` hold configuration classes only.
``loaders`` also registers one loader per corpus, task, and input mode, which are the tags of its key.

The published experiments are registered in ``mamkit.configurations.experiments``, one module per paper:

1. ``parts`` holds the featurizers and the encoders that experiments share.
2. ``mancini_2022``, ``mamkit_2024``, and ``argfallacy_2025`` register the models and the tasks of each paper. They state the split, the metrics, and the class weights of each corpus.
3. ``toy`` registers the task that checks a setup, ``TOY_TASK``.

The task of an experiment has no constant of its own.
Its tags name the corpus, the task, the input mode, the model family, and the paper.
A script selects it with ``Registry.retrieve_keys``, or builds its key from these tags.

Every registration
------------------

The cards below are built from the registry once per documentation build, so every key shown exists and every default is the one a run gets.
Each card shows the registration name, its tags, the component it builds, and every parameter with its type and default.
The search box filters by any of those.
For example, ``ukdebates bilstm`` narrows to the UKDebates BiLSTM registrations, and ``loader`` narrows to the corpora.

.. registry-cards::

Reading a card
--------------

A key is a name and a set of tags in a namespace, and ``Registry.from_key`` resolves the key to a component.
A parameter whose default reads as ``name[tag, tag]`` is itself a registration key, which is how one configuration names another.
A card marked **runnable** carries a ``run_method``, so ``cmn-run`` offers it from the command line.

A key that a variant derives carries one tag per varied field, such as ``audio.model_card=facebook/hubert-base-ls960``.
Each derived key has a card of its own.
Writing registrations of your own, in a package beside MAMKit, is :doc:`../tutorials/custom-model`.

API
---

.. automodule:: mamkit.configurations.loaders
   :members:

.. automodule:: mamkit.configurations.splits
   :members:

.. automodule:: mamkit.configurations.features
   :members:

.. automodule:: mamkit.configurations.models
   :members:

.. automodule:: mamkit.configurations.metrics
   :members:

.. automodule:: mamkit.configurations.tasks
   :members:

.. automodule:: mamkit.configurations.experiments.parts
   :members:

.. automodule:: mamkit.configurations.experiments.mancini_2022

.. automodule:: mamkit.configurations.experiments.mamkit_2024

.. automodule:: mamkit.configurations.experiments.argfallacy_2025

.. automodule:: mamkit.configurations.experiments.toy
   :members:
