Metrics
=======

Each task reports one F1 score, under the name ``f1``.
AFD reports a second one, under the name ``binary_f1``.
The metrics score the class with the highest logit, on the validation set and on the test set.

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Corpus
     - Tasks
     - Score
   * - UKDebates
     - ASD
     - F1 of the claim class, from ``torchmetrics.classification.BinaryF1Score``
   * - M-Arg
     - ARC
     - F1 of the support and attack classes, averaged, from ``ClassSubsetMulticlassF1Score``
   * - MM-USED
     - ASD, ACC
     - Macro F1 over the two classes, from ``torchmetrics.F1Score``
   * - MM-USED-fallacy
     - AFC
     - Macro F1 over the six fallacy classes, from ``torchmetrics.F1Score``
   * - MM-USED-fallacy
     - AFD
     - Macro F1 over the two classes as ``f1``, and F1 of the fallacious class as ``binary_f1``

The M-Arg score leaves out the ``neither`` class.
A set without any support or attack pair gives 0 for that class, and every registered test set holds both.

No experiment reports micro F1, because it equals accuracy when each sample has one label.
The demos of version 0.1 reported it for MM-USED and MM-USED-fallacy (`#4 <https://github.com/nlp-unibo/mamkit/issues/4>`_).

Macro F1 averages the classes that occur in the labels or in the predictions of a set.
A wrong prediction of an absent class counts as a class with an F1 of 0, so a test set that lacks a class lowers the score.
Each of the five AFC test sets therefore holds all six fallacies.
With one test set per dialogue, 30 of the 35 test sets would lack at least one of them.
Use the pooled score for such a split, since it reads the predictions of all the test sets together.

Fallacious sentences are rare: 229 of the 2,175 test sentences of the shared task.
A model that never predicts a fallacy therefore reaches a macro F1 of 0.47 there, and its ``binary_f1`` is 0.

API
---

.. automodule:: mamkit.utility.metrics
   :members:
