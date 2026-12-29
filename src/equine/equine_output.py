# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
from dataclasses import dataclass

from torch import Tensor


@dataclass
class EquineOutput:
    """
    Output object containing prediction probabilities, OOD scores, embeddings (which can
    be used for visualization) and, from an ``EquineGP``, variances.

    Attributes
    ----------
    classes : Tensor
        Tensor of predicted class probabilities.
    ood_scores : Tensor
        Tensor of out-of-distribution (OOD) scores. An ``EquineProtonet``'s score of 0.95
        says that the example's OOD statistic (see its ``ood_distance``; by default the
        distance to the predicted class minus the distance to the mean of the support) is
        larger than for about 95% of that class's calibration examples, by a smoothed
        estimate. The share of new familiar examples above 0.95 varies with the data and
        the calibration split.
    embeddings : Tensor
        Tensor of embeddings produced by the model.
    variances : Tensor | None
        An ``EquineGP``'s predictive variance of each example's logits, before
        ``temperature``: at least 0, and usually larger for examples unlike the
        training data. Its scale depends on the model and the training data; the
        example below turns it into a score from 0 to 1. It is float32 when the model
        is cast to float16 or bfloat16. None for an ``EquineProtonet``.

    Examples
    --------
    ``X_held_out`` holds familiar examples that ``train_model`` did not see. Each
    score is the share of them whose variance is at most that of the example in
    ``X``. When ``X_held_out`` holds a few hundred examples, about 5% of other
    familiar examples score above 0.95; more do when many examples have equal
    variances, as with a few yes/no features.

    >>> known = model.predict(X_held_out).variances.sort().values
    >>> rank = torch.searchsorted(known, model.predict(X).variances, right=True)
    >>> scores = rank / len(known)
    """

    classes: Tensor
    ood_scores: Tensor
    embeddings: Tensor
    variances: Tensor | None = None
