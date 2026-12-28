<div align="center">

<img src="figures/mamkit-logo-image.png" width="400"/>

# MAMKit

[![Tests](https://github.com/nlp-unibo/mamkit/actions/workflows/ci.yml/badge.svg)](https://github.com/nlp-unibo/mamkit/actions/workflows/ci.yml)
[![Documentation](https://github.com/nlp-unibo/mamkit/actions/workflows/docs.yml/badge.svg)](https://nlp-unibo.github.io/mamkit/)
[![PyPI](https://img.shields.io/pypi/v/mamkit)](https://pypi.org/project/mamkit/)

</div>

A comprehensive toolkit for multimodal argument mining.

Multimodal argument mining (MAM) studies arguments in speech.
A model reads the transcript of a sentence, its audio, or both, and classifies the sentence or the relation between two sentences.

The corpora that MAMKit ships are political debates with aligned transcripts and recordings.
MAMKit runs the models of the MAMKit paper on four corpora under one configuration system, one training loop, and one set of metrics.
Every experiment of the paper is a registered task, so running an experiment takes one key, and comparing two models is a change of key.
The registered experiments correct the data, the splits, and the metrics of the published ones, so their scores differ from the paper.

MAMKit is built on [Cinnamon](https://nlp.unibo.it/cinnamon/).
Corpora, split strategies, featurizers, models, and metrics are components with registered configurations.
A task names each of them by key.

[Documentation](https://nlp-unibo.github.io/mamkit/) ·
[Tutorials](https://nlp-unibo.github.io/mamkit/tutorials/index.html) ·
[Contributing](CONTRIBUTING.md)

## Installation

MAMKit requires Python 3.10 or later.

```bash
pip install mamkit
```

Audio tasks also need [FFmpeg](https://www.ffmpeg.org/) on the system path, for example through `sudo apt install ffmpeg` or `brew install ffmpeg`.

The `cmn-run` command, which runs registered tasks interactively, needs the `cli` extra of Cinnamon:

```bash
pip install "cinnamon-core[cli]"
```

## Quickstart

A task is one experiment from start to finish: a corpus, a split strategy, a featurizer per modality, a model, its metrics, and a list of seeds.
The script below runs the toy task, which trains a text BiLSTM on a synthetic corpus in seconds on a CPU.

```python
from pathlib import Path

import mamkit
from cinnamon.registry import Registry
from mamkit.configurations.experiments.toy import TOY_TASK

Registry.build(directory=Path(mamkit.__file__).parent)

task = Registry.from_key(TOY_TASK, save_path="results", seeds=[0, 1])
results = task.run()
print(results["test"]["f1"])
```

```
{'per_seed_mean': [1.0, 1.0], 'per_seed_std': [0.0, 0.0], 'mean': 1.0, 'std': 0.0,
 'per_seed_pooled': [1.0, 1.0], 'pooled_mean': 1.0, 'pooled_std': 0.0}
```

For each seed and split, the task refits its featurizers, builds a fresh model, trains with early stopping on the validation loss, and scores the best checkpoint.
Features from a pretrained model or MFCCs are computed once per input and shared by every seed and split.
`per_seed_mean` and `per_seed_std` summarize the splits of each seed, and `mean` and `std` summarize the per-seed means.
The pooled scores read the predictions of all the splits of a seed together.
The same results land in `results/results.json`, beside the predictions of every sample and the checkpoint of each run.
`results/runs.json` stores each split as soon as it is finished, so running an interrupted task again trains only the missing splits.
The toy corpus marks each label with a cue word, so a perfect score only shows that the run holds together.

An experiment of the paper is a key with the name `task` in the `mamkit` namespace.
Its tags name the corpus, the task, the input mode, the model family, and the source of the configuration:

```python
from cinnamon.registry import RegistrationKey

key = RegistrationKey(
    name="task",
    tags={"ukdebates", "asd", "text-only", "bilstm", "mancini-et-al-2022"},
    namespace="mamkit",
)
results = Registry.from_key(key).run()
```

On first use, the task downloads UKDebates and the GloVe vectors into the working directory.
It writes its results under `results/ukdebates/asd/text-only/bilstm/mancini-et-al-2022`.
`cmn-run -dir mamkit`, from a clone of the repository, offers every registered task from the command line.

To study a corpus of your own, follow the [corpus tutorial](https://nlp-unibo.github.io/mamkit/tutorials/custom-corpus.html), which compares text, audio, and their fusion on a small spoken corpus.

## Tasks

| Tag | Task | Corpora |
|---|---|---|
| `asd` | Argumentative sentence detection | UKDebates, MM-USED |
| `acc` | Argumentative component classification, claim or premise | MM-USED |
| `arc` | Argumentative relation classification, support, attack, or neither | M-Arg |
| `afc` | Argumentative fallacy classification, over six fallacy categories | MM-USED-fallacy |
| `afd` | Argumentative fallacy detection | MM-USED-fallacy |

Each task runs in one of three input modes, `text-only`, `audio-only`, or `text-audio`, and the mode is a tag of its key.

## Models

| Model | Text encoding | Audio encoding | Fusion | Tags |
|---|---|---|---|---|
| **BiLSTM** | GloVe and BiLSTM | MFCCs, or a pretrained audio model, and BiLSTM | Concatenation | `bilstm`, `bilstm-mfcc`, `bilstm-transformer` |
| **Transformer** | BERT or RoBERTa | Pretrained audio model and BiLSTM | Concatenation | `transformer`, `mmtransformer` |
| **Audio Transformer** | None | Pretrained audio model and Transformer encoder | None | `transformer-encoder` |
| **CSA** | BERT token embeddings | Pretrained audio model | Self-attention over the concatenated sequences | `csa` |
| **Ensemble** | BERT token embeddings | Pretrained audio model and Transformer encoder | Learned average of the two class distributions | `ensemble` |
| **MulTA** | BERT token embeddings | Pretrained audio model | Cross-modal attention in both directions | `multa` |

The pretrained audio model is wav2vec 2.0 by default.
The HuBERT and WavLM variants of a task carry a tag such as `audio.model_card=facebook/hubert-base-ls960`.
The [models page](https://nlp-unibo.github.io/mamkit/models/index.html) describes each family.

## Corpora

| Corpus | Source | Tasks | Size | Splits |
|---|---|---|---|---|
| **UKDebates** | [Lippi and Torroni, 2016](https://doi.org/10.1145/2850417) | ASD | 386 sentences from the 2015 UK Prime Ministerial debate | Folds of Mancini et al. (2022) |
| **M-Arg** | [Mestre et al., ArgMining 2021](https://doi.org/10.18653/v1/2021.argmining-1.8) | ARC | 4,104 sentence pairs from the 2020 US presidential debates, of which 2,443 have an agreement confidence of at least 85% | Five folds that never divide a recording |
| **MM-USED** | [Mancini et al., ArgMining 2022](https://aclanthology.org/2022.argmining-1.15) | ASD, ACC | 23,505 sentences for ASD and 18,521 for ACC, from 38 US presidential debates aired from 1960 to 2012 | Fixed training, validation, and test sets |
| **MM-USED-fallacy** | [Mancini et al., EACL 2024](https://aclanthology.org/2024.eacl-short.16) | AFC, AFD | 1,457 fallacious snippets for AFC and 19,293 sentences for AFD, from 37 debates aired from 1960 to 2024 | Five folds of whole debates for AFC, and the MM-ArgFallacy 2025 test set for AFD |

The alignment of MM-USED and MM-USED-fallacy was refined after their publication, so their sample counts differ from the original papers.
Each corpus is downloaded on first use.
Audio clips are downloaded and cut only for a task that reads audio.
The published address of the UKDebates archive currently answers 404 ([#37](https://github.com/nlp-unibo/mamkit/issues/37)), so UKDebates needs a local copy or the `archive_url` of a mirror.
A few utterances are annotated more than once, and a loader keeps the first annotation.
No sentence of a test set occurs in the training or validation set.
With `with_context`, the MM-USED-fallacy loader also gives a model the sentences before each sample, as the [custom model tutorial](https://nlp-unibo.github.io/mamkit/tutorials/custom-model.html) shows.
The [datasets page](https://nlp-unibo.github.io/mamkit/reference/datasets.html) explains the splits and counts the samples and the duplicates of each corpus.
The [changelog](https://nlp-unibo.github.io/mamkit/project/changelog.html) lists the splits that earlier versions provided.

## Metrics

| Corpus | Score |
|---|---|
| **UKDebates** | F1 of the claim class |
| **M-Arg** | F1 of the support and attack classes, averaged |
| **MM-USED** | Macro F1 |
| **MM-USED-fallacy** | Macro F1, and for AFD also the F1 of the fallacious class |

The [leaderboard](https://nlp-unibo.github.io/mamkit/reference/leaderboard.html) reports the results of the MAMKit paper.
They come from earlier data, splits, and metrics, so they are not comparable with the scores of a new run.
The experiments will be run again ([#33](https://github.com/nlp-unibo/mamkit/issues/33)).

## Contact

Questions about a component or a result are best raised as an [issue](https://github.com/nlp-unibo/mamkit/issues).
For anything else, write to [Eleonora Mancini](mailto:e.mancini@unibo.it) or [Federico Ruggeri](mailto:federico.ruggeri6@unibo.it).

## Citation

If you use MAMKit in your research, please cite the following paper:

```bibtex
@inproceedings{mancini-etal-2024-mamkit,
    title = "{MAMK}it: A Comprehensive Multimodal Argument Mining Toolkit",
    author = "Mancini, Eleonora  and
      Ruggeri, Federico  and
      Colamonaco, Stefano  and
      Zecca, Andrea  and
      Marro, Samuele  and
      Torroni, Paolo",
    editor = "Ajjour, Yamen  and
      Bar-Haim, Roy  and
      El Baff, Roxanne  and
      Liu, Zhexiong  and
      Skitalinskaya, Gabriella",
    booktitle = "Proceedings of the 11th Workshop on Argument Mining (ArgMining 2024)",
    month = aug,
    year = "2024",
    address = "Bangkok, Thailand",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.argmining-1.7",
    doi = "10.18653/v1/2024.argmining-1.7",
    pages = "69--82",
}
```

## Acknowledgement

This work was partially supported by project FAIR: Future Artificial Intelligence Research (European Commission NextGeneration EU programme, PNRR-M4C2-Investimento 1.3, PE00000013-"FAIR" - Spoke 8).
