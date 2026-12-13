# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""Small models trained on ``separable_dataset``, in float32 unless a dtype is given.

Each builder seeds torch with ``seed`` (0 by default), then takes the data, then builds
the embedding (from a factory) and the model, casts both to ``dtype`` when given, then
trains.
"""

import torch
from conftest import BasicEmbeddingModel
from golden_data import CLASSES, FEATURES, separable_dataset

import equine as eq


def _embedding(make_embedding) -> torch.nn.Module:
    if make_embedding is None:
        return BasicEmbeddingModel(FEATURES, CLASSES)
    return make_embedding()


def quick_protonet(
    make_embedding=None, *, labels=None, dtype=None, data=None, seed=0, **kwargs
):
    """``(model, x, y)``: an ``EquineProtonet`` over ``make_embedding()`` (by default
    a ``BasicEmbeddingModel``) built with ``kwargs`` and trained for 5 episodes on
    ``data`` (``x`` and int64 class indices; by default ``separable_dataset()``),
    with class ``k`` labelled ``labels[k]`` when given. Torch is seeded with ``seed``
    first; the model and ``x`` are cast to ``dtype`` when given. ``y`` holds the
    float labels it trained on."""
    torch.manual_seed(seed)
    x, y = separable_dataset()[1:] if data is None else data
    y = (y if labels is None else torch.tensor(labels)[y]).float()
    model = eq.EquineProtonet(
        _embedding(make_embedding), **{"emb_out_dim": CLASSES, **kwargs}
    )
    if dtype is not None:
        model, x = model.to(dtype), x.to(dtype)
    model.train_model(
        torch.utils.data.TensorDataset(x, y),
        num_episodes=5,
        calib_frac=0.2,
        support_size=10,
        way=3,
        episode_size=30,
    )
    return model, x, y


def quick_gp(
    make_embedding=None,
    *,
    num_epochs=1,
    vis_support=False,
    support_size=25,
    dtype=None,
    data=None,
    seed=0,
    **kwargs,
):
    """``(model, x, y)``: an ``EquineGP`` with 16 random features over
    ``make_embedding()`` (by default a ``BasicEmbeddingModel``) built with ``kwargs``
    and trained with SGD (lr 0.05) in batches of 32 for ``num_epochs`` on ``data``
    (``x`` and int64 class indices; by default ``separable_dataset()``). Torch is
    seeded with ``seed`` first; the model and ``x`` are cast to ``dtype`` when given.
    ``y`` holds the int64 class indices."""
    torch.manual_seed(seed)
    x, y = separable_dataset()[1:] if data is None else data
    settings = {"emb_out_dim": CLASSES, "num_classes": CLASSES}
    settings |= {"num_random_features": 16, **kwargs}
    model = eq.EquineGP(_embedding(make_embedding), **settings)
    if dtype is not None:
        model, x = model.to(dtype), x.to(dtype)
    model.train_model(
        torch.utils.data.TensorDataset(x, y.float()),
        torch.nn.CrossEntropyLoss(),
        torch.optim.SGD(model.parameters(), lr=0.05),
        num_epochs=num_epochs,
        batch_size=32,
        vis_support=vis_support,
        support_size=support_size,
    )
    return model, x, y
