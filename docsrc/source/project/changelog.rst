Changelog
=========

This page lists the changes that affect results or existing code.
It also records the splits that MAMKit no longer provides, and the reason for each removal.

0.3.1 (2026-12-28)
------------------

- The debate recordings of MM-USED and MM-USED-fallacy download again. YouTube requires a JavaScript runtime, so MAMKit installs ``deno`` and the default extra of ``yt-dlp``. Without them, some recordings failed with the error 403, and one failure stops the download.
- Each recording waits 5 to 10 seconds before its download, because YouTube blocks a client that sends too many requests.
- A corpus archive has 60 seconds to answer instead of 5. Zenodo is often slower than 5 seconds, which stopped the download of MM-USED and MM-USED-fallacy.
- UKDebates downloads again, from `Zenodo <https://doi.org/10.5281/zenodo.25722319>`_. Its previous address answers 404. The archive has the same layout, and the folds of Mancini et al. (2022) cover its 386 sentences.
- The documentation of the corpora reports the clips that do not hold their whole sentence.

0.3.0 (2026-12-28)
------------------

Removed splits
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Split
     - Reason
     - Replacement
   * - M-Arg, folds of Mancini et al. (2022) for confidence 0.85, ``MARG_085_MANCINI_2022_SPLIT``
     - The folds divide the pairs at random. Between 73% and 78% of the test pairs of each fold share a sentence with a training pair.
     - ``MARG_RECORDING_FOLDS_SPLIT``
   * - MM-USED-fallacy, leave one dialogue out as in Mancini et al. (2024), ``MMUSED_FALLACY_MANCINI_2024_SPLIT``
     - Every fold trains or validates on the two debates of 2024, which are the test set of the MM-ArgFallacy 2025 shared task.
     - ``MMUSED_FALLACY_LEAVE_ONE_DIALOGUE_OUT_SPLIT``

The removed M-Arg folds are still published in the `multimodal-am repository <https://github.com/nlp-unibo/multimodal-am/tree/main/deasy-speech/prebuilt_folds>`_.
MAMKit 0.2.0 is the last version that reads them.

Data
~~~~

- Every split leaves out the training and validation samples whose sentence recurs in a later set. The test sets of the remaining published splits keep the same utterances.
- ``ColumnSplit`` accepts ``None`` as the name of the validation or test set, for a corpus without one. It names a set that the column never holds in an error.
- ``drop_duplicates`` is a new parameter of every loader, and is on by default. An utterance that is annotated more than once keeps its first annotation.
- M-Arg pairs read the clips that their identifier names. The clips were chosen by the first sentence with the same text, which was the wrong one for 433 of the 2,443 pairs with confidence 0.85.
- MM-USED-fallacy AFC runs again. It failed on the 1,931 rows without a fallacy.
- MM-USED-fallacy AFD labels those rows 0. They were labelled as fallacies, so 2,160 of the 2,175 test sentences of the shared task were positive instead of 229.
- The loaders have no ``sample_rate`` parameter. MM-USED and MM-USED-fallacy recordings are converted to mono at 16 kHz when they are downloaded. Earlier versions converted each clip without a low-pass filter, which folds the sound above 8 kHz into the speech. The new clips are in the folder ``clips``, so the first audio task downloads the recordings and cuts them again. The folders ``audio_clips`` and ``audio_clips.part`` are no longer read and can be deleted.
- ``MMUSED_FALLACY_DIALOGUE_FOLDS_SPLIT`` is a new split with five folds, whose test sets hold all six fallacies.
- With ``with_context``, MM-USED-fallacy gives the previous sentences to the model, under ``"context"`` in each batch. Earlier versions used them only for the vocabulary.

Results on M-Arg, AFC, and AFD are therefore not comparable with those of earlier versions.
Results on MM-USED also change, because its training sets, its clips, and the class weights of ASD differ.

Tasks
~~~~~

- The AFC experiments use ``MMUSED_FALLACY_DIALOGUE_FOLDS_SPLIT``. They tested on one dialogue at a time, and 30 of the 35 test sets lacked at least one fallacy, which lowered the macro F1. The leave-one-dialogue-out split is still registered.
- The AFD experiments of the MM-ArgFallacy 2025 shared task train and test on its split, ``MMUSED_FALLACY_MM_ARGFALLACY_2025_SPLIT``. They were registered with the leave-one-dialogue-out folds. The split has no validation set, so these tasks train for all their epochs.
- The same experiments also report the F1 of the fallacious class, as ``binary_f1``.
- The AFC and AFD experiments run three seeds, as the other experiments do. They ran one.
- The UKDebates experiment of MM-BERT has HuBERT and WavLM variants, as on the other corpora.
- A task with a ``save_path`` stores the predictions of each seed and split as soon as they are known, and resumes from them. Other metrics are computed from the saved predictions, without training.
- The results also hold a pooled score per seed, over the predictions of all its splits. ``predictions.csv`` holds every prediction.
- ``class_weights`` accepts ``"balanced"``, which computes the weights from each training set. The registered experiments use it, except those whose paper weighs no class: MM-USED ACC, and the MM-USED ASD ``bilstm-mfcc`` of Mancini et al. (2022). The earlier numbers came from earlier versions of the corpora and also counted the test samples.
- The checkpoint and the logs of each seed and split are in a folder of their own.
- The HuBERT and WavLM variants of an experiment write to folders of their own. They overwrote the results of the wav2vec 2.0 experiment.
- A task trains on one device by default and rejects more, because each device would predict only a part of the test set.
- The encoders accept a sample without any valid position, which is how a batch holds an empty context.
- Each split starts from its seed. Earlier versions seeded once per seed, so a split depended on the ones before it.

Code
~~~~

- MAMKit requires Cinnamon 4.0.1 or later.
- ``mamkit.configurations.keys`` is removed. Each key is declared in the module that registers it.
- The published experiments are registered by one module per paper in ``mamkit.configurations.experiments``. Their loaders, models, and tasks have no key constant, and are selected by their tags.
- ``mamkit.configurations.datasets`` is renamed to ``mamkit.configurations.loaders``. The toy registrations are in ``mamkit.configurations.experiments.toy``.
- ``ClassifierConfig`` requires an ``encoder`` and a ``head``. It used the encoder of the toy task when a registration named none.
- ``mamkit.utility.processing`` is removed. The featurizers in ``mamkit.components.features`` hold its code.
- MAMKit no longer depends on ``scikit-image``.
- The loaders that download a corpus extend ``DownloadedLoader``. Their fields after ``drop_duplicates`` are keyword arguments.
- CSA uses the layer normalization of PyTorch, so ``gamma`` and ``beta`` are named ``weight`` and ``bias`` in its state dictionary.
- The key tag ``anonymous`` is replaced by the source of each experiment, and the folder of the results follows it. The AFD experiments carry ``argfallacy2025``, for the overview of the MM-ArgFallacy 2025 shared task. All others carry ``mancini-et-al-2024``, for the MAMKit paper.
- A loader defines ``rows`` instead of ``data``. The base class builds ``data`` from it, without the duplicates.
