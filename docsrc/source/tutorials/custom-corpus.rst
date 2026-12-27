A corpus of your own
====================

This tutorial adds a spoken corpus to MAMKit.
It then checks whether the audio of a sentence tells a model something that the transcript does not.
It downloads nothing and runs in under a minute on a CPU.
The complete package is in ``examples/spoken_claims``.

The corpus
----------

Every utterance is a claim or not, and is written to an audio clip with a synthetic voice.
Half of the utterances carry their label in a word.
For example, *we must cut taxes in 2031* is a claim, and *we maybe cut taxes in 2031* is not.
The other half use the same words in both cases, as in *we will cut taxes in 2031*.
Only their intonation differs, which falls for a claim and rises otherwise.
A model of one modality therefore has to guess on half of the corpus.

.. code-block:: text

   spoken_claims/
   ├── __init__.py
   ├── run.py                 # compares the input modes
   ├── components/
   │   ├── __init__.py
   │   └── loaders.py         # the corpus
   └── configurations/
       ├── __init__.py
       └── registrations.py   # the keys and what each one builds

1. Write the loader
-------------------

A loader extends ``Loader`` and provides three things:

1. ``folder_name`` and ``tasks`` name the corpus folder and the tasks that the corpus annotates.
2. ``rows`` builds a table with one row per annotation. The base class removes the duplicates and offers the result as ``data``.
3. ``columns`` says which column holds the text, the audio clip, and the label.

.. literalinclude:: ../../../examples/spoken_claims/components/loaders.py
   :language: python

``build_once``, from ``mamkit.utility.data``, writes the clips into a temporary folder and renames it when complete, so an interrupted build is retried.
The ``needs_audio`` check skips this work for a text-only task.
A real corpus replaces ``rows`` with its own table and ``build_clips`` with its own clips.
A corpus that is published as a zip archive extends ``DownloadedLoader`` instead and sets ``archive_url``.

2. Register the corpus and the tasks
------------------------------------

The three tasks share one configuration and differ in the modalities they read.
The text encoder, the vocabulary, the split strategy, and the metric are the ones of MAMKit, imported by key.

.. literalinclude:: ../../../examples/spoken_claims/configurations/registrations.py
   :language: python
   :start-at: NAMESPACE =

``AudioTaskConfig`` and ``BothTaskConfig`` state only what changes.
The split strategy reads the ``split`` column and leaves out the training utterances whose words recur in the validation or test set.
MAMKit checks that a task has one featurizer for each modality that its loader reads.
A task that breaks this rule is rejected when the registry is built, before any training starts.

3. Compare the input modes
--------------------------

.. literalinclude:: ../../../examples/spoken_claims/run.py
   :language: python

Run the script from the ``examples`` folder of a clone:

.. code-block:: console

   $ python -m spoken_claims.run
   text-only   0.784 ± 0.021
   audio-only  0.686 ± 0.017
   text-audio  1.000 ± 0.000

Each line is the macro F1 on the test set, as the mean and the standard deviation over three seeds.
Each modality alone solves the utterances that carry its cue and guesses the others.
The model that reads both solves the corpus, so here the audio adds information that the transcript lacks.
The corpus is built to show this difference, and the numbers say nothing about real debates.
The scores can change slightly with the versions of the libraries.

Where to go next
----------------

- Replace ``SpokenClaims`` with a loader for your own recordings, and keep the registrations.
- Replace ``MFCC`` with an ``EncodedAudio`` configuration to read a pretrained audio model, as :doc:`../reference/features` describes.
- Write an encoder of your own with :doc:`custom-model`.
