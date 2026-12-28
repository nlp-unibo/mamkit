# Codebase schema

This file records call relations and module dependencies of the `mamkit` package.

## Text utilities

`mamkit.utility.text` depends only on the standard library and torch.

1. `basic_english` lowercases a text, separates punctuation, and splits the text on whitespace.
2. `build_vocabulary` calls a tokenizer on every text and returns a `Vocabulary`.
3. `Vocabulary` maps tokens to indices and maps unknown tokens to `<unk>`.
4. `glove_vectors` calls `download` for the GloVe archive, extracts one vector file into a cache, and returns one vector per token.

## Downloads and metrics

`mamkit.utility.data.download` fetches a URL with httpx into a `.part` file and renames it when complete.
`youtube_download` fetches the audio of each debate video with yt_dlp, which runs the `deno` executable that `find_deno_bin` returns, and skips the debates already downloaded.
`complete_file` gives a `.part` file to write and renames it. `download`, `export_clip`, `glove_vectors`, `Task.save`, and `MFCCAudio.transform` call it.
`build_once` builds a folder under a `.part` name and renames it.
`extract_zip` calls `download` and extracts the archive.
`trimmed_recording` and `export_clip` read and write audio through pydub.
`mamkit.utility.metrics.ClassSubsetMulticlassF1Score` calls `MulticlassF1Score.compute` of torchmetrics and averages the scores of a subset of classes.

## Encoders and models

`mamkit.components.encoders` depends on torch, transformers, `mamkit.modules.rnn`, and `mamkit.modules.transformer`.

1. Every encoder reads one sample, which maps `text` and `audio` to their fields, and returns one vector of width `output_dim`.
2. `TextBiLSTM` and `AudioBiLSTM` call `LSTMStack`. When the sample holds an `input_mask`, they pass its lengths, and `LSTMStack` packs the padded sequences.
3. `TextTransformer` calls a pretrained model from transformers. `TextPool` averages precomputed token embeddings.
4. `AudioTransformer` calls `torch.nn.TransformerEncoder` and `PositionalEncoding`.
5. `CSA` calls `CustomEncoder` and `PositionalEncoding`. `MulTA` calls `MulTACrossAttentionBlock` and `PositionalEncoding`. `PositionalEncoding` calls `sinusoids` for its buffer, and again for a sequence longer than the buffer.
6. `Concat` calls each of its encoders on the same sample.
7. `TextTransformer`, `TextPool`, `AudioTransformer`, `CSA`, and `MulTA` call `masked_mean`.
8. `AudioTransformer`, `CSA`, and `MulTA` call `attended`, so that the empty mask of an empty context gives no NaN. `lengths` serves the same purpose for `LSTMStack`.

`mamkit.components.models` depends on torch, `mamkit.components.encoders`, and `cinnamon.registry`.

1. `Classifier` calls its encoder once, or once per side for a pair batch, and then its head.
2. `Ensemble` calls a text classifier and an audio classifier and mixes their class distributions.

## Datasets and featurizers

`mamkit.components.datasets` depends only on torch. `MAMDataset` holds one list per modality, or one such dictionary per side `a` and `b`, with a label per sample. `sides` and `map_sides` hide this difference from the other modules.

`mamkit.components.features` depends on `mamkit.components.datasets`, `mamkit.utility.text`, librosa, soundfile, torchaudio, and transformers.

1. `VocabularyText` calls `build_vocabulary` and `basic_english`, and `glove_vectors` when it has an embedding model.
2. `TokenizedText` calls a pretrained tokenizer. `VocabularyText.collate` and `TokenizedText.collate` call `check_text`.
3. `EncodedText`, `MFCCAudio`, and `EncodedAudio` extend `CachedFeaturizer`. Its `transform` calls `load` once and `encode` for each input whose `input_key` is not cached.
4. `EncodedText` and `EncodedAudio` extend `PretrainedFeaturizer`, which loads and releases the pretrained model. `EncodedText.encode` calls `check_text`, which raises on an empty transcript. `MFCCAudio.encode` and `EncodedAudio.encode` call `existing_clips`, which raises on a missing clip. `MFCCAudio.encode` reads audio through librosa and calls `pool_frames`. `EncodedAudio.encode` reads audio through soundfile and resamples it with torchaudio.
5. Every `collate` method calls `pad`, except the one of `TokenizedText`.
6. The functions `fit`, `transform`, and `collate` call one featurizer per modality on each side of a `MAMDataset`. `transform` calls `transform_context` and `collate` calls `collate_context` on the context of each side, if there is one.
7. `VocabularyText.model_inputs` returns the arguments `vocab_size` and `embedding_matrix` of `TextBiLSTM`.

## Loaders and split strategies

`mamkit.components.loaders` depends on `mamkit.components.datasets`, `mamkit.utility.data`, pandas, and pydub.

1. `DownloadedLoader` downloads its corpus in `__init__` through `build_once`, which builds a `.part` folder and renames it when the build completes. `USDebates`, the base of `MMUSED` and `MMUSEDFallacy`, and `MArg` build their clip folder the same way, only when their input mode reads audio. `DownloadedLoader.download` calls `extract_zip`, and `UKDebates` replaces it for a tar archive.
2. `USDebates.build_clips` calls `youtube_download`, `trimmed_recording`, and `export_clip`. `MArg.build_clips` calls `export_clip` once per row of the timestamp files.
3. `Loader.data` calls the `rows` method of the subclass and removes the rows whose clips an earlier row holds. `MArg.rows` calls `pair_clips`, which reads the two clip names of a pair from its identifier. `MMUSEDFallacy` calls `window_start` to cut the context of both tasks.
4. `Loader.dataset` reads the column names from `columns` and returns a `MAMDataset` with the modalities of the input mode.

`mamkit.components.splits` depends on `mamkit.components.datasets` and `mamkit.utility.data`. Each strategy reads `loader.data`, calls `disjoint_split` on row subsets, and returns a list of `Split`. `LeaveOneDialogueOut`, `DialogueFolds`, and `DialogueHoldout` call it through `dialogue_split`. `disjoint_split` leaves out the samples whose sentences recur in a later set, then calls `loader.dataset`. `FoldFiles` calls `download` when its file is missing from the loader folder, and rejects folds that do not cover every row.

`mamkit.configurations.splits` registers at least one split per corpus. `Registry.build` on the `mamkit` package folder loads them.

## Task and Lightning model

`mamkit.components.tasks` depends on `mamkit.components.features`, `mamkit.components.lightning`, Lightning, and `cinnamon.registry`.

1. `Task.run` builds the loader and the split strategy with `Registry.from_key`, seeds Lightning, and calls `Task.train` once per seed and split. With a `save_path`, it first calls `Task.finished_runs`, which reads `runs.json` and compares its description with `Task.description` through `differences`, and it skips the runs found there. It calls `Task.save` after each new run. `Task.folder` names the folder of these files. `Task.results` calls `Task.score` on the predictions of each run, and on those of each seed together.
2. `Task.run` builds one featurizer per modality with `Registry.from_key` and passes them to every `Task.train` call. `Task.train` calls `features.fit`, `features.transform`, and `features.collate`.
3. `Task.train` builds the model with `Registry.from_key`. Then it passes the featurizer `model_inputs` to `load_vocabulary`, which `TextBiLSTM` defines.
4. `Task.train` wraps the model in `MAMKitLightningModel`, calls `Trainer.fit` and `Trainer.test`, and returns `MAMKitLightningModel.predictions`. It calls `balanced_weights` on the training labels, with the output width of the model as the number of classes.

`MAMKitLightningModel` calls `import_path` to resolve its loss and optimizer. `Classifier`, `Ensemble`, and `Concat` call `Registry.from_keys` on their child components. A configuration can therefore name a child by its key.

`mamkit.configurations.experiments.toy` registers `TOY_TASK`, which reads the `Toy` loader through `COLUMN_SPLIT`.

## Experiment registrations

`mamkit.configurations.experiments` holds one module per paper: `mancini_2022`, `mamkit_2024`, and `argfallacy_2025`. Each builds a `Corpus` per corpus and task, with its split, metrics, and class weights, and passes it to `Experiment`. `mamkit.configurations.loaders` registers the loaders.

`mamkit.configurations.experiments.parts` declares the featurizer keys. Its encoder functions, such as `text_bilstm`, call `encoder`, which registers each distinct encoder once and returns its key. `Experiment` registers the models and the task of one experiment under the tags of its corpus and paper.

1. A task registration names its loader, split strategy, text and audio featurizers, model, and metrics by key.
2. An `EncodedAudio` registration lists the alternative audio cards as variants of `model_card`. The registry then derives one task key per card, tagged `audio.model_card=<card>`.
3. A text card has its own registrations, because the tokenizer and the encoder must name the same card.

`tests/test_registrations.py` reads every task and its children back from the registry and compares them with `tests/golden/configs.json`. `tests/corpora.py` holds the small corpora of `tests/test_loaders.py` and `tests/test_splits.py`.

## Tutorial package

`examples/spoken_claims` registers a loader, encoders, models, and three tasks over the MAMKit components. `run.compare` builds the registry with MAMKit as an external directory and runs each task. `tests/test_examples.py` calls `run.compare`, and `docsrc/source/tutorials/custom-corpus.rst` includes its files.
