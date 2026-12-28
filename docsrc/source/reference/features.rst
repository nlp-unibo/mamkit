Features
========

A featurizer turns the inputs of one modality into model inputs.
A task holds at most one featurizer per modality, and applies the same featurizer to side ``a`` and side ``b`` of a pair.

1. ``fit`` reads the training inputs and their context. Only ``VocabularyText`` fits anything.
2. ``transform`` precomputes features. The featurizers with a pretrained model or MFCCs compute each distinct input once and reuse it in later transforms.
3. ``collate`` pads a batch and returns ``inputs`` and ``input_mask``.
4. ``model_inputs`` returns what the model needs from the fitted featurizer, such as the vocabulary size.

.. list-table::
   :header-rows: 1
   :widths: 22 12 66

   * - Featurizer
     - Modality
     - Model inputs
   * - ``VocabularyText``
     - Text
     - Token indices from a vocabulary fitted on the training texts, optionally with GloVe vectors
   * - ``TokenizedText``
     - Text
     - Token ids and attention masks from a pretrained tokenizer
   * - ``EncodedText``
     - Text
     - Token embeddings from a pretrained text model
   * - ``MFCCAudio``
     - Audio
     - MFCCs and spectral features of each clip
   * - ``EncodedAudio``
     - Audio
     - Frame embeddings from a pretrained audio model, optionally downsampled or averaged over frames

Every sample needs a non-empty transcript and existing audio clips.
A text featurizer raises ``ValueError`` on an empty transcript, and an audio featurizer raises it on a missing clip.

The context of a sample goes through the same featurizers as its input.
Only a context can be empty, such as the one of the first sentence of a dialogue.
Its ``inputs`` are zeros and its ``input_mask`` has no valid position.
Several sentences can exceed the maximum length of a pretrained text model, which ``tokenizer_args={"truncation": True}`` enforces.

``MFCCAudio`` reads each clip at ``sampling_rate``.
Each frame holds 22 spectral features and then the ``mfccs`` coefficients.
The spectral features are the centroid, the bandwidth, the rolloff, seven contrast bands, and twelve chroma bins.
``remove_energy`` drops the first coefficient, which tracks the energy of the frame.

Each of the ``pooling_sizes`` averages that many consecutive frames.
Zeros complete the last group when it is shorter, so the last pooled frame is closer to zero than the others.
The registered experiments use 25 coefficients without the first, so each frame holds 46 features.

``MFCCAudio`` can also store its features in the file that ``cache_path`` names, so that later runs load them.
Each entry is keyed by the clip, by the MFCC settings, and by the version of the feature columns.
Featurizers with different settings can therefore share one file.
The registered experiments share ``mfccs.pkl`` in the working directory.

``EncodedText`` and ``EncodedAudio`` load their pretrained model in ``transform`` and release it in ``clear``, so the model does not stay in memory during training.
Their ``device`` parameter names the torch device of that model, and picks a GPU by default if there is one.
``VocabularyText`` keeps the GloVe vectors in ``embedding_path``.

API
---

.. automodule:: mamkit.components.features
   :members:
