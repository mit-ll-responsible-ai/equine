# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""Inference-path tests for both model classes.

``predict`` must run the embedding model once per call and return ordinary tensors that
carry no autograd graph and that a caller can feed into autograd (it runs under
``torch.no_grad()``, not ``torch.inference_mode()``). ``update_support`` must embed each
support class once and, for the Protonet, the calibration set once. The Protonet's OOD-
calibration pass, in ``train_model`` and ``update_support``, records no autograd graph.
CPU only, seeded, short training like ``tests/test_devices.py``.
"""

import re
from collections import OrderedDict

import pytest
import torch
from builders import quick_gp, quick_protonet
from conftest import CountingEmbedding, assert_model_unchanged, model_state
from golden_data import CLASSES, FEATURES, overlapping_dataset, separable_dataset

import equine as eq


def _counting():
    return CountingEmbedding(FEATURES, CLASSES)


def _protonet():
    data = overlapping_dataset(240, seed=0)
    model, x, y = quick_protonet(_counting, use_temperature=True, data=data)
    return model, model.embedding_model, x, y.long()


def _gp():
    model, x, y = quick_gp(_counting, num_epochs=2)
    return model, model.embedding_model, x, y


_BUILDERS = pytest.mark.parametrize("build", [_protonet, _gp], ids=["protonet", "gp"])


@_BUILDERS
def test_predict_embeds_once(build):
    model, emb, x, _ = build()
    emb.calls = 0
    model.predict(x[:5])
    assert emb.calls == 1


@_BUILDERS
def test_predict_outputs_are_plain_tensors_usable_in_autograd(build):
    """``predict`` returns ordinary tensors that carry no autograd graph and can
    enter autograd.

    Every output is used as ``predict`` returns it.
    """
    model, _, x, _ = build()
    out = model.predict(x[:5])
    for t in filter(torch.is_tensor, vars(out).values()):
        assert t.grad_fn is None and not t.requires_grad
        assert not t.is_inference()
        w = torch.ones((), requires_grad=True)
        (t * w).sum().backward()  # inference tensors cannot be saved for backward


def test_gp_update_support_embeds_once_per_class():
    model, emb, x, y = _gp()
    emb.calls = 0
    model.update_support(x, y.long(), support_size=10)
    assert emb.calls == CLASSES


def _record_grad_mode(module):
    """Record ``(rows, torch.is_grad_enabled())`` for every forward of ``module``."""
    seen = []
    module.register_forward_hook(
        lambda m, inputs, output: seen.append(
            (inputs[0].shape[0], torch.is_grad_enabled())
        )
    )
    return seen


def test_protonet_train_model_calibration_pass_records_no_graph():
    """The episodes still train with autograd; the calibration pass does not."""
    torch.manual_seed(0)
    dataset, _, _ = separable_dataset()
    emb = CountingEmbedding(FEATURES, CLASSES)
    seen = _record_grad_mode(emb)
    model = eq.EquineProtonet(emb, CLASSES)
    out = model.train_model(
        dataset,
        num_episodes=5,
        calib_frac=0.2,
        support_size=10,
        way=3,
        episode_size=30,
    )
    n_calib = out["calib_x"].shape[0]
    assert [grad for rows, grad in seen if rows == n_calib] == [False]
    assert any(grad for _, grad in seen)


def test_protonet_update_support_calibration_pass_records_no_graph():
    """One pass per support class, then one over the calibration set, which
    records no graph."""
    model, emb, x, y = _protonet()
    seen = _record_grad_mode(emb)
    model.update_support(x, y.float(), calib_frac=0.5)
    assert len(seen) == 1 + CLASSES
    rows, grad = seen[-1]
    assert not grad
    assert rows == x.shape[0] - sum(r for r, _ in seen[:-1])


@pytest.mark.parametrize("method", ["forward", "predict"])
def test_gp_untrained_forward_and_predict_are_refused(method):
    """Neither entry point embeds anything, touches the Laplace buffers or changes
    the mode before training; after the train_model call the message asks for, the
    same call returns one row per example."""
    torch.manual_seed(0)
    dataset, x, _ = separable_dataset()
    emb = CountingEmbedding(FEATURES, CLASSES)
    model = eq.EquineGP(emb, CLASSES, CLASSES, num_random_features=16)
    before = model_state(model)
    rng = torch.get_rng_state()
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"EquineGP.{method} needs a trained model, and this model has not been "
            "trained; call train_model first."
        ),
    ):
        getattr(model, method)(x[:5])
    assert emb.calls == 0
    assert model.training and model.model.training  # nn.Module's default, kept
    assert_model_unchanged(model, before)
    assert torch.equal(torch.get_rng_state(), rng), "the refusal drew random numbers"

    model.train_model(
        dataset,
        torch.nn.CrossEntropyLoss(),
        torch.optim.SGD(model.parameters(), lr=0.05),
        num_epochs=1,
        batch_size=32,
    )
    output = getattr(model, method)(x[:5])
    rows = output if method == "forward" else output.classes
    assert rows.shape == (5, CLASSES)


def test_gp_compute_prototypes_reembeds_the_support_and_stores_nothing():
    """Public compute_prototypes embeds the current support again (one pass per
    class) and returns the mean embedding of each class. It stores nothing on the
    model: support_embeddings and prototypes keep what update_support computed,
    and still agree."""
    model, emb, x, y = _gp()
    model.update_support(x, y.long(), support_size=10)
    support_embeddings = OrderedDict(
        (label, embeddings.clone())
        for label, embeddings in model.support_embeddings.items()
    )
    prototypes = model.prototypes.clone()
    emb.calls = 0
    torch.testing.assert_close(model.compute_prototypes(), prototypes)
    assert emb.calls == CLASSES

    model.support = OrderedDict(
        (label, support + 1.0) for label, support in model.support.items()
    )
    result = model.compute_prototypes()
    assert emb.calls == 2 * CLASSES
    expected = torch.stack(
        [model.compute_embeddings(s).mean(dim=0) for s in model.support.values()]
    )
    torch.testing.assert_close(result, expected)
    assert not torch.allclose(result, prototypes)
    assert list(model.support_embeddings) == list(support_embeddings)
    for label, embeddings in support_embeddings.items():
        torch.testing.assert_close(
            model.support_embeddings[label], embeddings, atol=0, rtol=0
        )
    torch.testing.assert_close(model.prototypes, prototypes, atol=0, rtol=0)
    torch.testing.assert_close(
        model.prototypes,
        torch.stack([e.mean(dim=0) for e in model.support_embeddings.values()]),
    )
