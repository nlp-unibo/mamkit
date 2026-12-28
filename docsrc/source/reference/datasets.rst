Datasets
========

A loader downloads a corpus into a folder of the working directory, or of ``base_data_path``, on first use.
It reads the table of one task and one input mode, and converts row subsets into a ``MAMDataset``.
A split strategy decides which rows form the training, validation, and test sets.

Corpora
-------

.. list-table::
   :header-rows: 1
   :widths: 18 20 12 50

   * - Corpus
     - Loader
     - Tasks
     - Description
   * - UKDebates
     - ``UKDebates``
     - ASD
     - Transcriptions and audio of the three candidates for the 2015 UK Prime Ministerial elections, in a two-hour debate aired by Sky News: David Cameron, Nick Clegg, and Ed Miliband. It contains 386 sentences and their audio samples.
   * - M-Arg
     - ``MArg``
     - ARC
     - Transcriptions and audio of four candidates and a debate moderator in the 2020 US presidential debates, over 18 topics. Crowd workers labelled 4,104 sentence pairs as support, attack, or neither. The subset with agreement confidence of at least 85%, 2,443 pairs, is the one commonly used for evaluation.
   * - MM-USED
     - ``MMUSED``
     - ASD, ACC
     - Transcripts and audio of US presidential debates aired from 1960 to 2012. It contains 23,505 labelled sentences [#alignment]_ from 38 debates.
   * - MM-USED-fallacy
     - ``MMUSEDFallacy``
     - AFC, AFD
     - Snippets of 37 US presidential debates aired from 1960 to 2024. It contains 1,457 snippets [#alignment]_ labelled with six fallacy categories. The two debates of 2024 form the test set of the MM-ArgFallacy 2025 shared task.

.. [#alignment] The alignment of these corpora was refined after their publication, so their sample counts differ from the original papers.

Each loader takes a ``task_name``, which must be one of its tasks.
It also takes an ``input_mode``, which is ``text-only``, ``audio-only``, or ``text-audio``.
``MArg`` takes the annotation ``confidence`` of its pairs, 0.85 or 1.0.
It cuts each clip with ``clip_buffer`` seconds before and after the sentence, 2 by default, at the rate of the recording.
The clips of each buffer are built in a folder of their own.
The identifier of a pair names its two sentences, so a sentence that is said more than once gets the clip of the right occurrence.
``MMUSED`` and ``MMUSEDFallacy`` convert each debate recording to mono at 16 kHz when they download it, and cut their clips from it.
The clips are in the folder ``clips``.

The recordings come from YouTube, one after another, and take about 25 seconds each.
YouTube can still refuse a recording, for example after many requests from the same network.
Run the task again later in that case, and the download continues after the last complete recording.

The audio featurizers resample any other rate when they read a clip.
``Toy`` is a synthetic text corpus that checks a setup without any download.

Every loader that downloads a corpus extends ``DownloadedLoader``.
Its ``archive_url`` replaces the published address.
The archives of MM-USED and MM-USED-fallacy hold a pickle file, which can run code when it is read, so the address must be one you trust.
A corpus folder that already exists is used without any download.

Known audio limits
------------------

The published timestamps of two corpora do not always match their sentences.
MAMKit cuts the clips as published, so an audio model can read a clip without the whole sentence.
The figures below come from a comparison of clips with automatic transcripts.
Of the 386 clips of UKDebates, one held less than half of its sentence: ``Cameron/58.wav``, which holds other speech.

Some sentences of MM-USED and MM-USED-fallacy have a time span that is too short for their words.
In 493 of the 23,549 sentences of MM-USED, and in 318 of the 19,293 of MM-USED-fallacy, the span implies more than 8 words per second.
Of 275 such clips of MM-USED, 217 held less than half of the words of their sentence.
Among 1,866 clips sampled from every debate of both corpora, 34 did.

In M-Arg, 129 of the 1,975 clips with six words or more held less than half of their sentence.
Of these, 45 come from the recording ``02``, the second presidential debate.
Many of its clips between the sentences 463 and 640 hold speech from 4 to 27 seconds before their sentence.
In the other recordings, crosstalk and errors of the transcripts are also part of the count.

Sizes and duplicates
--------------------

A duplicate is an utterance, or a pair of utterances, that an earlier row already annotates.
Two utterances with the same words, such as two answers "Yes.", are not duplicates.
A loader keeps the first annotation of each utterance, even when a later one has another label.
``drop_duplicates=False`` keeps all of them.

.. list-table::
   :header-rows: 1
   :widths: 28 14 34 24

   * - Corpus and task
     - Published rows
     - Duplicates
     - Samples
   * - UKDebates ASD
     - 386
     - None
     - 386
   * - MM-USED ASD
     - 23,505
     - 11, of which 2 utterances have conflicting labels
     - 23,494
   * - MM-USED ACC
     - 18,521
     - 2, of which 1 utterance has conflicting labels
     - 18,519
   * - MM-USED-fallacy AFC
     - 1,457
     - 16, all with conflicting labels
     - 1,441
   * - MM-USED-fallacy AFD
     - 19,293
     - None
     - 19,293
   * - M-Arg ARC, confidence 0.85
     - 2,443
     - 28, of which 5 pairs have conflicting labels
     - 2,415
   * - M-Arg ARC, confidence 1.0
     - 2,395
     - 10, of which 1 pair has conflicting labels
     - 2,385

Split strategies
----------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Strategy
     - Splits
   * - ``FoldFiles``
     - The folds of a JSON file of row positions, downloaded once. It rejects folds that do not cover the rows of the loader. UKDebates uses the folds of Mancini et al. (2022).
   * - ``DialogueFolds``
     - Cross-validation over fixed groups of dialogues. Each group is the test set of one fold, and the next group is its validation set. M-Arg uses it with five groups of recordings.
       AFC uses it with five groups of the 35 debates before 2024, and each test set holds all six fallacies. The debates of 2024 are in no fold, because they test the shared task.
   * - ``ColumnSplit``
     - One split read from a column that names the set of each row. MM-USED uses it. ``val=None`` or ``test=None`` suits a corpus without that set.
   * - ``LeaveOneDialogueOut``
     - One fold per dialogue, which is the test set of that fold, with validation dialogues drawn from the others. Mancini et al. (2024) use it for AFC. ``MMUSED_FALLACY_LEAVE_ONE_DIALOGUE_OUT_SPLIT`` registers it without the debates of 2024, and no registered task reads it.
   * - ``DialogueHoldout``
     - One split that tests on a fixed list of dialogues, the split of the MM-ArgFallacy 2025 shared task.
   * - ``AllTrain``
     - One split that trains on every row, without validation or test sets.

Leakage
~~~~~~~

Data leaks when the training or the validation set holds information about a test sample.
Two rules prevent it.

First, no debate recording is divided between two sets, except in UKDebates, which is one debate.
This matters most for M-Arg, where the pairs of a recording share sentences.
Its clips also hold two seconds of the sentences around them.

Second, no two sets share a sentence, even when it is said in two debates.
A training sample is left out when its words occur in the validation or test set.
A validation sample is left out when its words occur in the test set.
Case and punctuation do not count, and a pair is left out when either of its sentences recurs.
A transcript that is missing or holds no word is not compared.
The test set keeps every sample.
``disjoint_split`` applies this rule for every strategy.

The table counts the samples of each set after both steps, with the number of samples that the second rule leaves out in parentheses.

.. list-table::
   :header-rows: 1
   :widths: 34 26 22 18

   * - Corpus and task
     - Training
     - Validation
     - Test
   * - UKDebates ASD, per fold
     - 246 to 247 (0)
     - 62 (0)
     - 77 to 78
   * - MM-USED ASD
     - 10,877 (81)
     - 5,756 (44)
     - 6,736
   * - MM-USED ACC
     - 8,534 (30)
     - 4,502 (20)
     - 5,433
   * - MM-USED-fallacy AFC, dialogue folds, per fold
     - 702 to 744
     - 232 to 257
     - 232 to 257
   * - MM-USED-fallacy AFC, shared task
     - 1,212 (0)
     - None
     - 229
   * - MM-USED-fallacy AFD, shared task
     - 17,068 (50)
     - None
     - 2,175
   * - M-Arg ARC, confidence 0.85, per fold
     - 1,217 to 1,340 (138 to 206)
     - 411 to 481 (18 to 86)
     - 464 to 515

The five M-Arg groups balance the support pairs.
Only 29 of the pairs with confidence 0.85 are attacks, and 27 of them come from four recordings.
Each test set therefore holds between 2 and 8 attack pairs, so the attack score of a single fold is unstable.
The UKDebates folds leave out no sample, because no two sentences have the same words.

A strategy of your own can call ``disjoint_split`` on three row subsets.
The function raises an error when no training sample is left, for example in a corpus of repeated template sentences.
:doc:`../project/changelog` lists the splits that earlier versions provided, and the reason for their removal.

Samples
-------

A ``MAMDataset`` holds one list of inputs per modality, and one label per sample.
A pair dataset holds such a dictionary for side ``a`` and side ``b``.
An optional ``context`` has the same layout as the inputs.
Each sample then holds its own context under ``"context"``, and so does each side of a pair.

API
---

.. automodule:: mamkit.components.loaders
   :members:

.. automodule:: mamkit.components.splits
   :members:

.. automodule:: mamkit.components.datasets
   :members:
