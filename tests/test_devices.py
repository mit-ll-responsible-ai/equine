# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""Device-parametrized behaviour tests for both model classes.

Tests training, prediction, ``update_support``, saving and loading, moving a
model with ``to()``, input dtypes and the metric helpers, and checks that every
tensor a model stores is on its device. Every test runs on CPU and on whichever
accelerator this machine has (see ``conftest.available_devices()``). On CI,
Ubuntu has no accelerator and macOS has only a virtual GPU, which is not
counted, so only the CPU case is collected. The tests under
``torch.set_default_device("mps")`` run only where ``HAS_MPS`` is True.
"""

import contextlib
import copy
import itertools
import os
import re
import shutil
import subprocess
import sys
from collections import OrderedDict

import pytest
import torch
import torchmetrics
from builders import quick_gp, quick_protonet
from conftest import (
    HAS_MPS,
    HAS_TORCHSCRIPT,
    MPS_STATUS,
    BasicEmbeddingModel,
    assert_model_unchanged,
    assert_on_device,
    assert_predictions_close,
    assert_valid_prediction,
    available_devices,
    model_state,
    skip_without_torchscript,
)
from golden_data import (
    CLASSES,
    FEATURES,
    ROWS,
    fixture_query_batch,
    golden_dtype,
    overlapping_dataset,
    separable_dataset,
)
from hypothesis import given, settings, strategies as st
from torch.overrides import TorchFunctionMode
from torch.utils._device import _device_constructors
from torch.utils.data import TensorDataset

import equine as eq
import equine.utils
from equine import _model_file, equine_gp
from equine.equine import MIN_TEMPERATURE
from equine.equine_gp import _inverse_via_cholesky
from equine.upgrade import upgrade_model_file

pytestmark = pytest.mark.device


def devices() -> list:
    """Parametrization over ``available_devices()``; every case but the CPU one carries the ``accelerator`` marker."""
    return [
        pytest.param(device, marks=[] if device == "cpu" else [pytest.mark.accelerator])
        for device in available_devices()
    ]


def _protonet(device: str, **options):
    """Short float32 training on ``device``."""
    model, x, y = quick_protonet(device=device, **options)
    return model, x, y.long()


def _calibrated_protonet(device: str):
    """``_protonet`` with ``use_temperature``, on ``overlapping_dataset``."""
    data = overlapping_dataset(240, seed=0)
    return _protonet(device, use_temperature=True, data=data)


def _gp(device: str, **train_kwargs):
    """Short float32 training on ``device``."""
    return quick_gp(device=device, num_epochs=2, **train_kwargs)


_BUILDERS = pytest.mark.parametrize("build", [_protonet, _gp], ids=["protonet", "gp"])

_WITH_SUPPORT = pytest.mark.parametrize(
    "build",
    [
        _calibrated_protonet,
        lambda device: _gp(device, vis_support=True, support_size=10),
    ],
    ids=["protonet", "gp"],
)


# --- both classes -------------------------------------------------------------


@_BUILDERS
@pytest.mark.parametrize("device", devices())
def test_save_load_round_trip(build, device, tmp_path):
    model, x, _ = build(device)
    assert_on_device(model, device)
    before = model.predict(x[:5])
    assert_valid_prediction(before, 5, CLASSES)
    path = str(tmp_path / "m.eq")
    model.save(path)
    # load_equine_model without device= loads onto the saved device.
    for loaded in (eq.load_equine_model(path), type(model).load(path, device)):
        # Every stored tensor is on the device, seen_data included.
        assert_on_device(loaded, device)
        assert_predictions_close(before, loaded.predict(x[:5]))


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("pred_cov_type", list(eq.CovType), ids=str)
def test_a_protonet_moved_and_changed_after_its_fit_loads_as_it_predicts(
    device, pred_cov_type, tmp_path
):
    """A Protonet fitted on the CPU, moved to ``device`` and given another embedding
    weight loads there predicting the same bits, and on the CPU the same up to
    rounding."""
    model, x, _ = _protonet("cpu", pred_cov_type=pred_cov_type)
    model.to(device)
    with torch.no_grad():
        next(model.embedding_model.parameters()).view(-1)[0] += 0.1
    expected = model.predict(x[:5])
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loaded in (eq.load_equine_model(path), eq.EquineProtonet.load(path, device)):
        actual = loaded.predict(x[:5])
        assert torch.equal(actual.classes, expected.classes)
        assert torch.equal(actual.ood_scores, expected.ood_scores)
    on_cpu = eq.EquineProtonet.load(path, "cpu").predict(x[:5])
    assert_predictions_close(expected, on_cpu)


@pytest.mark.parametrize("device", devices())
def test_load_checkpoint_moves_a_tensor_in_an_ordered_dicts_metadata(device, tmp_path):
    """``load_checkpoint(map_location=device)`` moves a tensor that a
    ``train_summary`` OrderedDict keeps in its ``_metadata``."""
    model, _, _ = _protonet("cpu")
    entry = OrderedDict(step=1)
    entry._metadata = {"scale": torch.ones(2)}
    model.train_summary["history"] = entry
    path = str(tmp_path / "m.eq")
    model.save(path)
    checkpoint = equine.utils.load_checkpoint(path, map_location=device)
    scale = checkpoint["train_summary"]["history"]._metadata["scale"]
    assert scale.device.type == device


# --- EquineGP -----------------------------------------------------------------


@pytest.mark.parametrize("device", devices())
def test_gp_seen_count_mirrors_the_seen_data_buffer(device, tmp_path):
    """The asserts in the Laplace forward read a Python int, not the device buffer.

    ``seen_data`` is a buffer (saved in the state_dict and the file) and ``_seen_count``
    follows it through training, a reset and a load.
    """
    model, x, _ = _gp(device)
    dataset, _, _ = separable_dataset()
    assert isinstance(model.model._seen_count, int)
    assert model.model._seen_count == int(model.model.seen_data) == len(dataset)

    path = str(tmp_path / "gp.eq")
    model.save(path)
    for loaded in (eq.EquineGP.load(path, device), eq.load_equine_model(path)):
        assert loaded.model._seen_count == int(loaded.model.seen_data) == len(dataset)
        assert_valid_prediction(loaded.predict(x[:5]), 5, CLASSES)

    model.model.reset_precision_matrix()
    assert model.model._seen_count == int(model.model.seen_data) == 0


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    "cast", ["type-bfloat16", "type-float16", "type-float64", "bfloat16", "half"]
)
def test_gp_seen_data_stays_an_exact_int64_through_casts(device, cast, tmp_path):
    """A GP that has seen 2**24 + 1 rows keeps ``seen_data`` an int64 equal to
    ``_seen_count`` through ``type``, ``bfloat16`` and ``half``; it then predicts and
    saves, and both loaders load that count."""
    if device == "mps" and cast == "type-float64":
        pytest.skip("MPS has no float64")
    model, x, _ = _gp(device)
    model.predict(x[:5])
    laplace, count = model.model, 2**24 + 1
    laplace.num_data = laplace._seen_count = count
    laplace.seen_data.fill_(count)
    if cast.startswith("type-"):
        model.type(getattr(torch, cast.removeprefix("type-")))
    else:
        getattr(model, cast)()
    assert laplace.seen_data.dtype == torch.int64
    assert laplace._seen_count == int(laplace.seen_data) == count
    model.predict(x[:5])
    path = str(tmp_path / "gp.eq")
    model.save(path)
    for loaded in (eq.EquineGP.load(path, device), eq.load_equine_model(path)):
        assert loaded.model.seen_data.dtype == torch.int64
        assert loaded.model._seen_count == int(loaded.model.seen_data) == count


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int16, torch.int32])
def test_gp_loads_seen_data_of_another_integer_dtype_as_int64(dtype, tmp_path):
    """A ``seen_data`` stored in another integer dtype loads into the model's int64
    buffer with its value."""
    model, _, _ = _gp("cpu")
    path = str(tmp_path / "gp.eq")
    model.save(path)
    checkpoint = _model_file.read(path)
    stored = checkpoint["laplace_model_save"]["seen_data"].to(dtype)
    checkpoint["laplace_model_save"]["seen_data"] = stored
    _model_file.write(path, checkpoint)

    loaded = eq.EquineGP.load(path)

    assert loaded.model.seen_data.dtype == torch.int64
    assert loaded.model._seen_count == int(loaded.model.seen_data) == int(stored)


@pytest.mark.parametrize("device", devices())
def test_gp_seen_count_follows_load_state_dict(device):
    """Weights copied through the public ``nn.Module.load_state_dict`` bring the counter along.

    ``seen_data`` arrives with the state_dict, and the Python mirror the forward asserts
    read follows it.
    """
    trained, x, _ = _gp(device)
    dataset, _, _ = separable_dataset()
    fresh = eq.EquineGP(
        BasicEmbeddingModel(FEATURES, CLASSES),
        CLASSES,
        CLASSES,
        num_random_features=16,
        device=device,
    )
    fresh.model.set_training_params(len(dataset), 32)
    fresh.load_state_dict(trained.state_dict())
    assert int(fresh.model.seen_data) == len(dataset)
    assert fresh.model._seen_count == len(dataset)
    fresh.eval()
    assert_predictions_close(trained.predict(x[:5]), fresh.predict(x[:5]))


@pytest.mark.parametrize("device", devices())
def test_gp_load_state_dict_of_another_trained_gp_predicts_as_that_gp(device):
    """A trained GP that predicted, given through ``load_state_dict`` the state of a
    GP trained on other weights, predicts what that GP predicts; given the state of
    a GP trained on fewer rows than its ``num_data``, predict names the repair."""
    target, x, _ = _gp(device)
    target.predict(x)
    source, _, _ = quick_gp(device=device, num_epochs=2, seed=1)
    target.load_state_dict(source.state_dict())
    assert_predictions_close(source.predict(x), target.predict(x))
    few, _, _ = quick_gp(device=device, data=(x[:40], separable_dataset()[2][:40]))
    target.load_state_dict(few.state_dict())
    with pytest.raises(RuntimeError, match=r"seen_data \(40\) .* EquineGP\.load\.$"):
        target.predict(x)


@_WITH_SUPPORT
@pytest.mark.parametrize("device", devices())
def test_to_moves_every_stored_tensor(build, device):
    """``model.to(target)`` alone moves every stored tensor and updates ``device``.

    From the CPU to ``device`` and back: the support, its embeddings, the
    prototypes and the covariances move with the parameters, and the
    predictions do not change.
    """
    for source, target in (("cpu", device), (device, "cpu")):
        model, x, _ = build(source)
        before = model.predict(x[:5])
        model.to(target)
        assert_on_device(model, target)
        named = [model.device]
        if isinstance(model, eq.EquineProtonet):
            named.append(model.model.device)
        assert {torch.device(d).type for d in named} == {torch.device(target).type}
        after = model.predict(x[:5])
        assert after.classes.device.type == torch.device(target).type
        assert_predictions_close(before, after)
        # cdist checks that the embeddings and the prototypes share a device.
        torch.cdist(after.embeddings, model.get_prototypes())


class _MovesAPlainTensor(torch.nn.Module):
    """An embedding whose own ``to`` records its arguments and moves a plain tensor
    attribute, which ``Module.to`` does not move."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(FEATURES, CLASSES)
        self.shift = torch.zeros(CLASSES)
        self.moved_to: list[tuple] = []

    def to(self, *args, **kwargs):
        self.moved_to.append(args)
        self.shift = self.shift.to(*args, **kwargs)
        return super().to(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.shift


@pytest.mark.parametrize("device", devices())
def test_constructors_call_the_embeddings_own_to_with_the_device(device):
    """Each model's constructor calls its embedding's own ``to`` once, with
    ``device``."""
    for build in (
        lambda embedding: eq.EquineProtonet(embedding, CLASSES, device=device),
        lambda embedding: eq.EquineGP(embedding, CLASSES, CLASSES, device=device),
    ):
        embedding = _MovesAPlainTensor()
        build(embedding)
        assert embedding.moved_to == [(device,)]
        assert embedding.shift.device.type == device


@_WITH_SUPPORT
def test_to_meta_moves_every_stored_tensor(build):
    """The same move onto ``meta`` (no data)."""
    model, _, _ = build("cpu")
    model.to("meta")
    assert_on_device(model, "meta")
    assert model.device == "meta"
    if isinstance(model, eq.EquineProtonet):
        assert model.model.device == "meta"


@_BUILDERS
@pytest.mark.parametrize("device", devices())
def test_loaders_read_the_file_onto_the_cpu(build, device, tmp_path, monkeypatch):
    """With ``device=``, every loader reads the file onto the CPU and the model moves to ``device``."""
    model, x, _ = build("cpu")
    before = model.predict(x[:5])
    path = str(tmp_path / "m.eq")
    model.save(path)
    read_onto: list[str] = []
    load_checkpoint = equine.utils.load_checkpoint

    def spy(path, map_location=None):
        read_onto.append(torch.device(map_location or "cpu").type)
        return load_checkpoint(path, map_location)

    monkeypatch.setattr(equine.utils, "load_checkpoint", spy)
    for loader in (type(model).load, eq.load_equine_model):
        loaded = loader(path, device)
        assert loaded.device == device
        assert_on_device(loaded, device)
        assert_predictions_close(before, loaded.predict(x[:5]))
    assert read_onto == ["cpu", "cpu"]


@pytest.mark.parametrize("device", devices())
def test_metric_helpers_compute_where_the_predictions_are(device):
    """The public metric helpers take predictions on any device, with labels on the
    CPU (float64 ones included) or on that device."""
    model, x, y = _gp(device)
    out = model.predict(x)
    on_cpu = eq.EquineOutput(
        classes=out.classes.cpu(),
        ood_scores=out.ood_scores.cpu(),
        embeddings=out.embeddings.cpu(),
    )
    expected = eq.generate_model_metrics(on_cpu, y)
    for labels in (y, y.to(device), y.double()):
        metrics = eq.generate_model_metrics(out, labels)
        assert metrics["confusionMatrix"] == expected["confusionMatrix"]
        for key in ("accuracy", "balancedAccuracy", "microF1Score"):
            assert metrics[key].device.type == torch.device(device).type
            assert float(metrics[key]) == pytest.approx(float(expected[key]))
        for key in ("brierScore", "brierSkillScore", "expectedCalibrationError"):
            assert metrics[key] == pytest.approx(expected[key], abs=1e-6)
        for helper, key in (
            (eq.brier_score, "brierScore"),
            (eq.brier_skill_score, "brierSkillScore"),
            (eq.expected_calibration_error, "expectedCalibrationError"),
        ):
            assert helper(out.classes, labels) == pytest.approx(expected[key], abs=1e-6)


@pytest.mark.parametrize("device", devices())
def test_gp_inverse_helper_stays_on_the_device(device):
    """The GP's covariance inversion runs where its input is and returns there."""
    a = torch.tensor([[4.0, 1.0], [1.0, 3.0]], device=device)
    inverse = _inverse_via_cholesky(a)
    assert inverse.device == a.device
    torch.testing.assert_close((a @ inverse).cpu(), torch.eye(2))
    with pytest.raises(
        torch.linalg.LinAlgError, match="Precision matrix inversion failed!"
    ):
        _inverse_via_cholesky(-a)
    with pytest.raises(torch.linalg.LinAlgError, match="holds NaN or infinite"):
        _inverse_via_cholesky(torch.full_like(a, float("nan")))
    infinite = a.clone()
    infinite[1, 1] = float("inf")
    with pytest.raises(torch.linalg.LinAlgError, match="holds NaN or infinite"):
        _inverse_via_cholesky(infinite)


@pytest.mark.parametrize("device", devices())
def test_gp_train_loss_accepts_a_float64_loss_on_the_cpu(device):
    """A loss_fn that returns a one-element float64 CPU tensor trains a GP on
    ``device`` and its train_loss is the mean of the batch losses."""
    torch.manual_seed(0)
    dataset, _, _ = separable_dataset()
    model = eq.EquineGP(
        BasicEmbeddingModel(FEATURES, CLASSES),
        CLASSES,
        CLASSES,
        num_random_features=16,
        device=device,
    )
    values: list[float] = []

    def loss_fn(yhats, labels):
        loss = torch.nn.functional.cross_entropy(
            yhats.cpu().double(), labels.cpu()
        ).reshape(1)
        values.append(float(loss.detach().double()))
        return loss

    result = model.train_model(
        dataset,
        loss_fn,
        torch.optim.SGD(model.parameters(), lr=0.05),
        num_epochs=1,
        batch_size=32,
    )
    assert result["train_loss"] == pytest.approx([sum(values) / len(values)], rel=1e-12)


_LOSS_PLACES = {
    "cpu-float32": ("cpu", torch.float32),
    "cpu-float64": ("cpu", torch.float64),
    "mps-float32": ("mps", torch.float32),
}


def _two_loss_orders() -> list:
    """``(device, first, later)`` for a model on the CPU or MPS and each ordered
    pair of ``_LOSS_PLACES``; a case that uses MPS carries the ``accelerator``
    marker and is skipped without MPS."""
    needs_mps = [
        pytest.mark.accelerator,
        pytest.mark.skipif(not HAS_MPS, reason=MPS_STATUS),
    ]
    return [
        pytest.param(
            device,
            first,
            later,
            marks=needs_mps if "mps" in (device, first[:3], later[:3]) else [],
            id=f"model-{device}-{first}-then-{later}",
        )
        for device in ("cpu", "mps")
        for first in _LOSS_PLACES
        for later in _LOSS_PLACES
    ]


@pytest.mark.parametrize("device,first,later", _two_loss_orders())
def test_gp_train_loss_takes_each_order_of_two_loss_places(device, first, later):
    """A loss_fn whose first loss of each epoch has the device and dtype ``first``
    names, and whose other losses have those ``later`` names, trains a GP on
    ``device``: train_loss holds each epoch's mean of the losses (to float32
    rounding when every loss is float32), and the model predicts."""
    torch.manual_seed(0)
    dataset, x, _ = separable_dataset()
    model = eq.EquineGP(
        BasicEmbeddingModel(FEATURES, CLASSES),
        CLASSES,
        CLASSES,
        num_random_features=16,
        device=device,
    )
    batches = -(-ROWS // 32)
    values: list[float] = []

    def loss_fn(yhats, labels):
        place, dtype = _LOSS_PLACES[later if len(values) % batches else first]
        loss = torch.nn.functional.cross_entropy(yhats, labels).to(place).to(dtype)
        values.append(float(loss.detach()))
        return loss

    result = model.train_model(
        dataset,
        loss_fn,
        torch.optim.SGD(model.parameters(), lr=0.05),
        num_epochs=2,
        batch_size=32,
    )
    assert len(values) == 2 * batches
    expected = [sum(values[e * batches : (e + 1) * batches]) / batches for e in (0, 1)]
    float64 = torch.float64 in (_LOSS_PLACES[first][1], _LOSS_PLACES[later][1])
    rel = 1e-12 if float64 else 1e-6
    assert result["train_loss"] == pytest.approx(expected, rel=rel)
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)


@pytest.mark.parametrize("device", devices())
def test_gp_precision_is_built_on_the_device_from_the_final_weights(device):
    """After train_model the float32 precision matrix is on the model's device and
    equals the float64 sum over the training set of the final eval-mode features."""
    model, x, _ = _gp(device)
    precision = model.model.precision
    assert precision.device.type == torch.device(device).type
    assert precision.dtype == torch.float32
    with torch.no_grad():
        k = torch.cat([model.compute_embeddings(c).cpu().double() for c in x.split(32)])
    expected = torch.eye(16, dtype=torch.float64) + k.t() @ k
    torch.testing.assert_close(precision.cpu().double(), expected, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("device", devices())
def test_gp_trained_under_autocast_keeps_a_positive_definite_precision(device):
    """Training a float32 GP under bfloat16 autocast leaves a precision matrix that
    predict inverts."""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    x = torch.cat([torch.randn(200, 4, generator=gen) + 3.0 * i for i in range(3)])
    y = torch.arange(3).repeat_interleave(200).float()
    embedding = torch.nn.Sequential(
        torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, 8)
    )
    model = eq.EquineGP(embedding, 8, 3, device=device)
    with torch.autocast(device, dtype=torch.bfloat16):
        model.train_model(
            torch.utils.data.TensorDataset(x, y),
            torch.nn.CrossEntropyLoss(),
            torch.optim.SGD(model.parameters(), lr=1e-2),
            num_epochs=3,
            batch_size=32,
        )
    precision = model.model.precision.cpu().double()
    assert torch.linalg.eigvalsh(precision).min() >= 0.99
    assert bool(torch.isfinite(model.predict(x[:20]).ood_scores).all())


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("kind", ["protonet", "gp"])
def test_training_under_autocast_computes_with_the_current_weights(kind, device):
    """predict, train_model and predict in one bfloat16 autocast block: every output of
    a linear layer equals the one its current weights give, and in each training pass
    the first layer's carries a graph."""
    model, x, y = {"protonet": _protonet, "gp": _gp}[kind](device)
    layers = [m for m in model.modules() if type(m) is torch.nn.Linear]
    stale, detached, training_passes = [], [], 0

    def check(layer, args, out):
        nonlocal training_passes
        current = [p.detach().to(torch.bfloat16) for p in (layer.weight, layer.bias)]
        with torch.no_grad():
            expected = torch.nn.functional.linear(args[0].to(torch.bfloat16), *current)
        stale.append(not torch.equal(out, expected))
        if layer is layers[0] and layer.training:
            training_passes += 1
            detached.append(not out.requires_grad)

    for layer in layers:
        layer.register_forward_hook(check)
    data = torch.utils.data.TensorDataset(x, y)
    if kind == "protonet":
        fit = dict(num_episodes=4, support_size=10, episode_size=30)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        fit = dict(loss_fn=torch.nn.CrossEntropyLoss(), opt=opt, num_epochs=2)
        accuracy = torchmetrics.classification.MulticlassAccuracy(CLASSES)
        fit |= dict(batch_size=32, validation_dataset=data, val_metrics=[accuracy])
    with torch.autocast(device, dtype=torch.bfloat16):
        model.predict(x)
        model.train_model(data, **fit)
        model.predict(x)
    assert training_passes >= 4
    assert not any(stale), f"{sum(stale)} of {len(stale)} outputs used old weights"
    assert not any(detached)


@pytest.mark.parametrize("device", devices())
def test_gp_predicts_under_bfloat16_autocast(device):
    """A float32 GP with 1,024 random features predicts finite probabilities under
    bfloat16 autocast, within 0.05 of its float32 predict."""
    model, x, _ = quick_gp(num_random_features=1024, device=device)
    x = x.to(device)
    expected = model.predict(x).classes
    with torch.autocast(device, dtype=torch.bfloat16):
        out = model.predict(x).classes
    torch.testing.assert_close(out.float(), expected, rtol=0, atol=0.05)


@pytest.mark.parametrize("device", devices())
def test_gp_predictive_variance_under_float16_autocast(device, monkeypatch):
    """A float32 GP whose covariance is scaled to a mean predictive variance of 3000
    and whose mean logits reach 1000: under float16 autocast, ``mean_field_logits``
    receives the variance of the features computed in float32 outside autocast
    (within 1e-6), and the logits are float16 and within 0.05 of the float32
    forward's, which reach about 4. On ``meta``, where autocast is not available,
    the forward returns float32 meta logits of the same shape."""
    model, x, _ = quick_gp(device=device)
    laplace, x = model.model, x[:8].to(device)
    with torch.no_grad():
        k = laplace._forward_with_features(x)[1]
        variance = ((k @ laplace.covariance) * k).sum(-1) * laplace.ridge_penalty
        laplace.covariance.mul_(3000 / variance.mean())
        scale = 1000 / laplace.beta(k).abs().max()
        laplace.beta.weight.mul_(scale)
        laplace.beta.bias.mul_(scale)
        expected = laplace(x)
    original, received = eq.equine_gp._Laplace.mean_field_logits, []

    def recording(self, logits, pred_var, mean_field_factor):
        received.append(pred_var)
        return original(self, logits, pred_var, mean_field_factor)

    monkeypatch.setattr(eq.equine_gp._Laplace, "mean_field_logits", recording)
    with torch.no_grad():
        with torch.autocast(device, dtype=torch.float16):
            logits, k, _ = laplace._forward_with_features(x)
        variance = ((k @ laplace.covariance) * k).sum(-1) * laplace.ridge_penalty
    torch.testing.assert_close(received[0], variance, rtol=1e-6, atol=0)
    torch.testing.assert_close(logits, expected.half(), rtol=0, atol=0.05)
    out = laplace.to("meta")(x.to("meta"))
    meta = ("meta", torch.float32, expected.shape)
    assert (out.device.type, out.dtype, out.shape) == meta


def _equal_rows_gp(device, x, batch_size, features, **train_kwargs):
    """A float32 GP over ``Linear(4, 4)`` with ``features`` random features, and a
    function training it for one epoch on ``x`` (labels alternating 0, 1) with Adam."""
    torch.manual_seed(0)
    data = TensorDataset(x, torch.arange(len(x)) % 2)
    model = eq.EquineGP(
        torch.nn.Linear(4, 4), 4, 2, num_random_features=features, device=device
    )

    def train():
        kwargs = {"num_epochs": 1, **train_kwargs}
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = torch.nn.CrossEntropyLoss()
        return model.train_model(data, loss, optimizer, batch_size=batch_size, **kwargs)

    return model, data, train


def _repair(model, device):
    """Apply the repair a refused GP's message names: ``model.cpu().double()`` on
    MPS, ``model.double()`` elsewhere."""
    if device == "mps":
        model.cpu().double()
    else:
        model.double()
    return "model.cpu().double()" if device == "mps" else "model.double()"


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    "x, batch_size, features",
    [
        (torch.zeros(16384, 4), 16384, 256),
        (3.0 * (torch.arange(10_000) % 2)[:, None].float().repeat(1, 4), 4096, 1024),
    ],
    ids=["16384-equal-rows", "two-inputs"],
)
def test_gp_trained_on_equal_rows_keeps_a_positive_definite_precision(
    device, x, batch_size, features
):
    """A float32 GP trained on many equal rows (16,384 in one batch; or 10,000 rows
    of two inputs in batches of 4,096) keeps a precision matrix whose smallest
    eigenvalue is at least 0.99, and predicts OOD scores within 1e-4 of a float64
    copy on the CPU whose precision matrix is rebuilt on the same rows."""
    model, data, train = _equal_rows_gp(device, x, batch_size, features)
    train()
    assert torch.linalg.eigvalsh(model.model.precision.cpu().double()).min() >= 0.99
    queries = torch.cat([x[:8], 40 * torch.rand(8, 4) - 20])
    reference = copy.deepcopy(model).cpu().double()
    reference._rebuild_precision(TensorDataset(x.double(), data.tensors[1]), batch_size)
    expected = reference.predict(queries.double()).ood_scores
    scores = model.predict(queries).ood_scores.cpu().double()
    assert (scores - expected).abs().max() <= 1e-4


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("validated", [False, True], ids=["one-epoch", "validated"])
def test_gp_whose_precision_has_no_cholesky_factor_is_refused(device, validated):
    """16,384 equal rows with ``rff.feature_scale`` 0.02 sum to a float32 precision
    matrix without a Cholesky factor. train_model refuses it after the rebuild, or
    with a ``validation_dataset`` before the first epoch's validation pass, and leaves
    the model untrained; the repair the refusal names, applied to the model, trains
    and predicts."""
    extra = {}
    if validated:
        accuracy = torchmetrics.classification.MulticlassAccuracy(num_classes=2)
        zeros = TensorDataset(torch.zeros(64, 4), torch.arange(64) % 2)
        extra = {
            "num_epochs": 2,
            "validation_dataset": zeros,
            "val_metrics": [accuracy],
        }
    model, data, train = _equal_rows_gp(
        device, torch.zeros(16384, 4), 16384, 256, **extra
    )
    model.model.rff.feature_scale.fill_(0.02)
    with pytest.raises(ValueError, match="then train_model again") as refused:
        train()
    assert model.model.num_data == 0
    with pytest.raises(ValueError, match="needs a trained model"):
        model.predict(data.tensors[0][:4])
    repair = _repair(model, device)
    text = f"call {repair}, then train_model again with a new optimizer."
    assert text in str(refused.value)
    train()
    assert bool(torch.isfinite(model.predict(data.tensors[0][:4]).ood_scores).all())


@pytest.mark.parametrize("device", devices())
def test_gp_variances_on_many_similar_rows_match_float64(device):
    """After a training pass over 40,960 rows around two points, the predictive
    variances of a float32 ``_Laplace`` on ``device`` lie within 1.5e-3 of the largest
    one of those computed in float64 from the features it returned."""
    torch.manual_seed(0)
    laplace = eq.equine_gp._Laplace(torch.nn.Identity(), 8, 8, 512, CLASSES, 2.0, 25)
    laplace.set_training_params(num_data=40960, batch_size=4096)
    laplace.to(device).train()
    centers, precision = 3 * torch.randn(2, 8), torch.eye(512, dtype=torch.float64)
    with torch.no_grad():
        for _ in range(10):
            x = centers.repeat(2048, 1) + 0.1 * torch.randn(4096, 8)
            k = laplace._forward_with_features(x.to(device))[1].cpu().double()
            precision += k.t() @ k
        laplace.eval()
        queries = torch.cat([x[:100], 5 * torch.randn(100, 8)]).to(device)
        _, k, variances = laplace._forward_with_features(queries)
    k = k.cpu().double()
    expected = (k * torch.linalg.solve(precision, k.t()).t()).sum(-1)
    assert (variances.cpu().double() - expected).abs().max() <= 1.5e-3 * expected.max()


@pytest.mark.parametrize("device", devices())
@given(
    seed=st.integers(0, 2**32 - 1),
    size=st.integers(2, 200),
    rows=st.floats(0, 8.5).map(lambda power: 10**power),
)
@settings(deadline=None, max_examples=40)
def test_a_covariance_predict_uses_can_be_saved(device, seed, size, rows):
    """A float32 precision matrix ``I + rows * F``, with ``F`` of a random rank and
    norm 1, either has no Cholesky factor in float64, as ``train_model`` refuses, or
    gives on ``device`` a covariance that ``_require_covariance`` accepts there and on
    the CPU."""
    gen = torch.Generator().manual_seed(seed)
    f = torch.randn(size, 1 + seed % size, generator=gen, dtype=torch.float64)
    f = f / torch.linalg.matrix_norm(f, 2)
    precision = torch.eye(size, dtype=torch.float64) + rows * f @ f.t()
    precision = precision.float().to(device)
    if int(torch.linalg.cholesky_ex(equine_gp._jittered(precision)).info) == 0:
        covariance = equine_gp._covariance_from(precision)
        assert (covariance.dtype, covariance.device) == (
            torch.float32,
            precision.device,
        )
        equine_gp._require_covariance(covariance, saving=True)
        equine_gp._require_covariance(covariance.cpu())


@pytest.mark.parametrize("device", devices())
def test_a_covariance_is_refused_only_beyond_rounding(device):
    """Of 200 float32 matrices with a smallest eigenvalue of 0 to -2 times eps times
    their norm, those above -1 times it are accepted and the others are refused."""
    gen = torch.Generator().manual_seed(0)
    eps = torch.finfo(torch.float32).eps
    for share in torch.linspace(0, 2, 200, dtype=torch.float64):
        q = torch.linalg.qr(torch.randn(4, 4, generator=gen, dtype=torch.float64))[0]
        values = torch.tensor([-share * eps * 3**0.5, 1, 1, 1], dtype=torch.float64)
        a = ((q * values) @ q.T).float()
        a = (a + a.T) / 2
        wide = a.double()
        accepted = torch.linalg.eigvalsh(wide)[0] > -eps * torch.linalg.norm(wide)
        with contextlib.nullcontext() if accepted else pytest.raises(ValueError):
            equine_gp._require_covariance(a.to(device))


def test_gp_refuses_a_non_finite_precision_before_a_validation_pass():
    """With ``rff.feature_scale`` 0 the features and the precision matrix of the
    first epoch's training pass are infinite, while the weights stay finite (the
    optimizer steps another tensor); train_model refuses before that epoch's
    validation pass, naming the non-finite matrix, and leaves the model untrained."""
    torch.manual_seed(0)
    x, y = torch.randn(64, 4), torch.arange(64) % 2
    model = eq.EquineGP(torch.nn.Linear(4, 4), 4, 2, num_random_features=16)
    model.model.rff.feature_scale.fill_(0.0)
    with pytest.raises(ValueError, match="precision matrix of the epoch holds NaN"):
        model.train_model(
            TensorDataset(x, y),
            torch.nn.CrossEntropyLoss(),
            torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1),
            num_epochs=2,
            batch_size=32,
            validation_dataset=TensorDataset(x, y),
            val_metrics=[torchmetrics.classification.MulticlassAccuracy(num_classes=2)],
        )
    assert model.model.num_data == 0


@pytest.mark.accelerator
@pytest.mark.skipif(not HAS_MPS, reason=MPS_STATUS)
def test_a_training_pass_moved_to_mps_and_back_keeps_every_batch():
    """Training-mode forwards of a ``_Laplace`` on the CPU, then on MPS, then on the
    CPU again add all three batches to the precision matrix."""
    torch.manual_seed(0)
    laplace = eq.equine_gp._Laplace(torch.nn.Identity(), 16, 16, 64, CLASSES, 2.0, 25)
    laplace.set_training_params(num_data=96, batch_size=32)
    laplace.train()
    expected = torch.eye(64, dtype=torch.float64)
    with torch.no_grad():
        for device in ("cpu", "mps", "cpu"):
            laplace.to(device)
            k = laplace._forward_with_features(torch.randn(32, 16, device=device))[1]
            expected += k.cpu().double().t() @ k.cpu().double()
    torch.testing.assert_close(laplace.precision.double(), expected, rtol=0, atol=1e-4)


@pytest.mark.accelerator
@pytest.mark.skipif(not HAS_MPS, reason=MPS_STATUS)
def test_a_float32_gp_trains_on_mps_under_a_float64_default_dtype():
    """Under a float64 default dtype, a float32 GP on MPS trains with a float32
    precision matrix, and has the precision matrix and predictions that the same
    training gives under a float32 default."""
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    x, y = x.float().to("mps"), y.long().to("mps")
    model = eq.EquineGP(
        BasicEmbeddingModel(FEATURES, CLASSES),
        CLASSES,
        CLASSES,
        num_random_features=16,
    ).to(device="mps", dtype=torch.float32)
    models = {torch.float32: model, torch.float64: copy.deepcopy(model)}
    for default, trained in models.items():
        torch.manual_seed(0)
        with golden_dtype(default):
            trained.train_model(
                TensorDataset(x, y),
                torch.nn.CrossEntropyLoss(),
                torch.optim.SGD(trained.parameters(), lr=0.05),
                num_epochs=2,
                batch_size=32,
            )
        assert trained.model.precision.dtype == torch.float32
        assert_on_device(trained, "mps")
    expected, actual = models.values()
    torch.testing.assert_close(actual.model.precision, expected.model.precision)
    assert_predictions_close(actual.predict(x[:5]), expected.predict(x[:5]))


@pytest.mark.parametrize("device", devices())
def test_gp_linear_algebra_runs_on_the_models_device(device, monkeypatch):
    """Training and predicting run the GP's inversion and entropy on the model's device,
    with no copy elsewhere: no tensor leaves the model's device through ``to`` or
    ``cpu``. For a model on MPS, the inversion runs on the CPU."""
    seen: set[tuple[str, str]] = set()
    moves: set[tuple[str, str]] = set()

    def recording(real, name):
        def op(x, *args, **kwargs):
            seen.add((name, x.device.type))
            return real(x, *args, **kwargs)

        return op

    def moving(real):
        def move(self, *args, **kwargs):
            out = real(self, *args, **kwargs)
            moves.add((self.device.type, out.device.type))
            return out

        return move

    for module, name in (
        (torch.linalg, "cholesky_ex"),
        (torch, "cholesky_solve"),
        (torch.special, "entr"),
    ):
        monkeypatch.setattr(module, name, recording(getattr(module, name), name))
    for name in ("to", "cpu"):
        monkeypatch.setattr(torch.Tensor, name, moving(getattr(torch.Tensor, name)))
    model, x, _ = _gp(device)
    model.predict(x[:5])
    device_type = torch.device(device).type
    inverted_on = "cpu" if device_type == "mps" else device_type
    assert {move for move in moves if move[0] == device_type} <= {
        (device_type, device_type),
        (device_type, inverted_on),
    }
    assert seen == {
        ("cholesky_ex", inverted_on),
        ("cholesky_solve", inverted_on),
        ("entr", device_type),
    }


_DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
_VALIDATION_CASES = [
    pytest.param(dtype, value, id=f"{value}-{name}")
    for value in (float("nan"), float("inf"), float("-inf"), 1e5)
    for name, dtype in _DTYPES.items()
]
_VALIDATION_CASES.append(pytest.param(torch.float16, None, id="head-overflow-float16"))


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("dtype,value", _VALIDATION_CASES)
def test_gp_train_model_refuses_non_finite_validation_logits(device, dtype, value):
    """A validation row holding ``value`` in the first of two batches; or, where
    ``value`` is None, clean validation rows after the second optimizer step sets the
    head's weights to float16's largest value, each with the sign of its feature of
    the first row, whose logits then overflow. Where the
    logits are NaN or infinite, train_model raises naming validation_dataset before
    that pass's metric computes and leaves the model untrained, and the repair the
    message names returns finite metrics: train_model again without that row, with
    the inputs divided by 100 (for a finite ``value``), or on a new model without that
    step. Where ``dtype`` holds ``value``, train_model returns."""
    if device == "mps" and dtype == torch.float64:
        pytest.skip("MPS has no float64")
    torch.manual_seed(0)
    dataset, x, y = separable_dataset()

    def build():
        return eq.EquineGP(
            BasicEmbeddingModel(FEATURES, CLASSES),
            CLASSES,
            CLASSES,
            num_random_features=16,
            device=device,
        ).to(dtype)

    model = build()
    x_val, y_val = x[:64].clone(), y[:64]
    if value is not None:
        x_val[7, 1] = value
    metric = torchmetrics.classification.MulticlassAccuracy(CLASSES)
    computed: list[int] = []
    compute = metric.compute

    def counting_compute():
        computed.append(1)
        return compute()

    metric.compute = counting_compute

    def train(rows, labels, overflow=False):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        steps = itertools.count(1)

        def fill_head(*_):
            if next(steps) == 2:
                gp, row = model.model, rows[:1].to(device, dtype)
                features = gp.rff(gp.normalize(gp.jl(model.embedding_model(row))))
                largest = torch.finfo(dtype).max * features.sign()
                gp.beta.weight.data.copy_(largest)

        if overflow:
            optimizer.register_step_post_hook(fill_head)
        return model.train_model(
            dataset,
            torch.nn.CrossEntropyLoss(),
            optimizer,
            num_epochs=2,
            batch_size=len(dataset) if value is None else 32,
            validation_dataset=TensorDataset(rows, labels),
            val_metrics=[metric],
        )

    if value is not None and bool(torch.isfinite(torch.tensor(value).to(dtype))):
        result = train(x_val, y_val)
    else:
        with pytest.raises(ValueError) as refused:
            train(x_val, y_val, overflow=value is None)
        assert str(refused.value) == (
            "The logits of validation_dataset hold NaN or infinite values: its "
            "inputs hold NaN or infinite values or are too large for the model's "
            "dtype, the embedding model maps them to NaN or infinite values, or "
            "training made the model's weights so large that the logits overflow "
            "that dtype. Call train_model again with a validation_dataset without "
            "NaN or infinite values, scaled to a smaller range; use an embedding "
            "model that maps its inputs to finite values; or train a new model with "
            "a lower learning rate."
        )
        assert len(computed) == (1 if value is None else 0)
        with pytest.raises(ValueError, match="needs a trained model"):
            model.predict(x[:5])
        computed.clear()
        if value is None:
            model = build()
            result = train(x_val, y_val)
        elif value != value or abs(value) == float("inf"):
            keep = torch.arange(64) != 7
            result = train(x_val[keep], y_val[keep])
        else:
            result = train(x_val / 100, y_val)
    assert len(result["val_metrics"][0]) == len(computed) == 2
    assert all(bool(torch.isfinite(v).all()) for v in result["val_metrics"][0])
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)


_PRECISION_CASES = {
    "lr-1e4-float16": (torch.float16, 1e4, 0.0),
    "lr-1e25-bfloat16": (torch.bfloat16, 1e25, 0.0),
    "lr-1e25-float32": (torch.float32, 1e25, 0.0),
    "lr-1e200-float64": (torch.float64, 1e200, 0.0),
    "batchnorm-6e4-float16": (torch.float16, 0.01, 6e4),
}


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("validate", [False, True], ids=["no-val", "val"])
@pytest.mark.parametrize("case", list(_PRECISION_CASES))
def test_gp_train_model_refuses_a_non_finite_precision_matrix(
    device, validate, case, tmp_path
):
    """One epoch of SGD on every parameter, in one batch of all rows: at a large
    learning rate (lr cases), or at learning rate 0.01 through a float16 BatchNorm
    embedding on inputs offset by 6e4, whose eval-mode features overflow float16
    (batchnorm case). The precision matrix rebuilt after the epoch holds NaN, and
    train_model raises before the validation pass, leaving the model untrained:
    predict, calibrate_temperature and save refuse it, its precision matrix is the
    ridge penalty times the identity and its num_data is 0. Each repair the message
    names, followed on a new model with the same data and seed, trains a model with a
    finite precision matrix that predicts: float32 for the float16 cases, the inputs
    divided by 100 for the batchnorm case and learning rate 0.05 for the lr cases."""
    dtype, lr, offset = _PRECISION_CASES[case]
    if device == "mps" and dtype == torch.float64:
        pytest.skip("MPS has no float64")
    _, x, y = separable_dataset()
    x = x + offset

    def build(dtype):
        torch.manual_seed(0)
        embedding = BasicEmbeddingModel(FEATURES, CLASSES)
        if offset:
            embedding = torch.nn.Sequential(torch.nn.BatchNorm1d(FEATURES), embedding)
        return eq.EquineGP(
            embedding, CLASSES, CLASSES, num_random_features=16, device=device
        ).to(dtype)

    def train(model, lr, inputs):
        validation = {}
        if validate:
            metric = torchmetrics.classification.MulticlassAccuracy(CLASSES)
            validation = {
                "validation_dataset": TensorDataset(inputs[:64], y[:64]),
                "val_metrics": [metric],
            }
        return model.train_model(
            TensorDataset(inputs, y),
            torch.nn.CrossEntropyLoss(),
            torch.optim.SGD(model.parameters(), lr=lr),
            num_epochs=1,
            batch_size=len(inputs),
            **validation,
        )

    model = build(dtype)
    with pytest.raises(ValueError) as refused:
        train(model, lr, x)
    assert str(refused.value) == (
        "The precision matrix rebuilt after the last epoch holds NaN or infinite "
        "values: in eval mode the embedding model maps the inputs of dataset to NaN "
        "or infinite values, or to values too large for the model's dtype, or "
        "training made the model's weights so large that the embeddings overflow "
        "that dtype. Train a new model on the inputs of dataset scaled to a smaller "
        "range or with a lower learning rate; for a float16 model, train a new model "
        "in float32."
    )
    with pytest.raises(ValueError, match="EquineGP.predict needs a trained model"):
        model.predict(x[:5])
    with pytest.raises(ValueError, match="calibrate_temperature needs a trained model"):
        model.calibrate_temperature(x, y)
    with pytest.raises(RuntimeError, match="has not been trained"):
        model.save(str(tmp_path / "model.eq"))
    assert os.listdir(tmp_path) == []
    precision = model.model.precision
    ridge = model.model.ridge_penalty * torch.eye(
        16, dtype=precision.dtype, device=precision.device
    )
    assert torch.equal(precision, ridge)
    assert model.model.num_data == 0

    repairs = [(torch.float32, lr, x)] if dtype == torch.float16 else []
    repairs.append((dtype, lr, x / 100) if offset else (dtype, 0.05, x))
    for repair_dtype, repair_lr, inputs in repairs:
        model = build(repair_dtype)
        result = train(model, repair_lr, inputs)
        assert bool(torch.isfinite(model.model.precision).all())
        if validate:
            assert bool(torch.isfinite(result["val_metrics"][0][0]).all())
        assert_valid_prediction(model.predict(inputs[:5]), 5, CLASSES)


# --- input dtype --------------------------------------------------------------


_FLOAT64_ON_MPS = {
    "predict": ("X", lambda m, x, y, t: m.predict(t(x))),
    "forward": ("X", lambda m, x, y, t: m(t(x))),
    "update_support": (
        "support_x",
        lambda m, x, y, t: m.update_support(t(x), y, calib_x=x, calib_y=y),
    ),
    "update_support-calib": (
        "calib_x",
        lambda m, x, y, t: m.update_support(x, y, calib_x=t(x), calib_y=y),
    ),
    "calibrate_temperature": (
        "calib_x",
        lambda m, x, y, t: m.calibrate_temperature(t(x), y),
    ),
    "train_model": (
        "dataset",
        lambda m, x, y, t: m.train_model(
            torch.utils.data.TensorDataset(t(x), y), 2, support_size=10, way=3
        ),
    ),
}


@pytest.mark.accelerator
@pytest.mark.skipif(not HAS_MPS, reason=MPS_STATUS)
def test_a_gp_fitted_in_float64_and_cast_to_float32_loads_on_mps(tmp_path) -> None:
    """A GP fitted in float64 on the CPU, then cast to float32, saves its input
    example in float32, and loads and predicts on MPS."""
    model, x, _ = quick_gp(dtype=torch.float64)
    path = str(tmp_path / "m.eq")
    model.float().save(path)
    assert _model_file.read(path)["input_example"].dtype == torch.float32
    out = eq.EquineGP.load(path, device="mps").predict(x.float().to("mps"))
    assert_valid_prediction(out, len(x), CLASSES)


@pytest.mark.accelerator
@pytest.mark.skipif(not HAS_MPS, reason=MPS_STATUS)
def test_a_gp_used_in_float64_and_then_moved_to_mps_round_trips(tmp_path) -> None:
    """A GP that predicted in float64 on the CPU before its cast to float32 and move to
    MPS saves a file that both loaders load onto MPS and that predicts as it does."""
    model, x, _ = quick_gp(dtype=torch.float64, vis_support=True)
    model.predict(x)
    expected = model.float().to("mps").predict(x)
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loaded in (eq.EquineGP.load(path), eq.load_equine_model(path)):
        output = loaded.predict(x)
        assert torch.equal(output.classes, expected.classes)
        assert torch.equal(output.ood_scores, expected.ood_scores)


@pytest.mark.accelerator
@pytest.mark.skipif(not HAS_MPS, reason=MPS_STATUS)
@pytest.mark.parametrize("entry", list(_FLOAT64_ON_MPS))
def test_float64_input_on_mps_without_parameters_is_refused_naming_it(entry):
    """On MPS, an EquineProtonet whose embedding has no parameters refuses a float64
    argument with a ValueError naming it; the same call in float32 runs."""
    name, run = _FLOAT64_ON_MPS[entry]
    x, y = overlapping_dataset(240, seed=0)
    model = eq.EquineProtonet(torch.nn.Flatten(), FEATURES, device="mps")
    model.update_support(x, y.float(), calib_frac=0.2)
    with pytest.raises(
        ValueError, match=rf"^{name} is float64, .* pass {name} as float32\.$"
    ):
        run(model, x, y.float(), torch.Tensor.double)
    run(model, x, y.float(), torch.Tensor.float)


@_BUILDERS
@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)
def test_update_support_on_the_device(build, device, dtype):
    """Support goes through the model boundary: moved to the device and cast to the embedding dtype."""
    model, x, y = build(device)
    if isinstance(model, eq.EquineProtonet):
        model.update_support(x.to(dtype), y.float(), calib_frac=0.5)
        support = model.model.support
    else:
        model.update_support(x.to(dtype), y.long(), support_size=10)
        support = model.support
        assert set(support) == set(range(CLASSES))
        assert model.prototypes.shape[0] == CLASSES
    assert {t.dtype for t in support.values()} == {torch.float32}
    assert_on_device(model, device)
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)


@pytest.mark.parametrize("device", devices())
def test_gp_train_model_accepts_float64_dataset(device):
    """GP training, validation and calibration cast their inputs like predict does."""
    torch.manual_seed(0)
    x, y = overlapping_dataset(240, seed=0)
    dataset = torch.utils.data.TensorDataset(x.double(), y)
    model = eq.EquineGP(
        BasicEmbeddingModel(FEATURES, CLASSES),
        CLASSES,
        CLASSES,
        num_random_features=16,
        device=device,
    )
    model.train_model(
        dataset,
        torch.nn.CrossEntropyLoss(),
        torch.optim.SGD(model.parameters(), lr=0.05),
        num_epochs=10,
        batch_size=32,
        validation_dataset=dataset,
        # Created on the CPU: train_model moves it to the model's device.
        val_metrics=[torchmetrics.classification.MulticlassAccuracy(CLASSES)],
    )
    model.calibrate_temperature(x.double(), y)
    assert model.temperature.item() != 1.0
    assert_on_device(model, device)
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.uint16, torch.uint32, torch.uint64, torch.int64]
)
def test_gp_calibrate_temperature_accepts_integer_labels_on_the_device(device, dtype):
    model, x, y = _gp(device, data=overlapping_dataset(240, seed=0), seed=1)
    model.calibrate_temperature(x.to(device), y.to(device=device, dtype=dtype))
    assert model.temperature.item() != 1.0
    assert not model.temperature.requires_grad


@pytest.mark.parametrize("device", devices())
def test_protonet_train_model_accepts_float64_dataset(device):
    """Episodes, support and the calibration split all cross the model boundary;
    ``calib_x``/``calib_y`` come back on the CPU in the dataset's dtypes."""
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    dataset = torch.utils.data.TensorDataset(x.double(), y)
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, device=device
    )
    result = model.train_model(
        dataset,
        num_episodes=5,
        calib_frac=0.2,
        support_size=10,
        way=3,
        episode_size=30,
    )
    assert_on_device(model, device)
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)
    assert set(result) == {"train_summary", "calib_x", "calib_y", "train_loss"}
    assert result["calib_x"].device.type == result["calib_y"].device.type == "cpu"
    assert result["calib_x"].dtype == torch.float64
    assert result["calib_y"].dtype == y.dtype
    assert result["calib_x"].shape == (len(result["calib_y"]), FEATURES)


@pytest.mark.parametrize("device", devices())
def test_protonet_train_loss_accepts_a_float64_loss_on_the_cpu(device):
    """A loss_fn that returns a one-element float64 CPU tensor trains a Protonet
    on ``device`` and its train_loss holds each episode's loss."""
    torch.manual_seed(0)
    dataset, _, _ = separable_dataset()
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, device=device
    )
    values: list[float] = []

    def loss_fn(logits, labels):
        loss = torch.nn.functional.cross_entropy(
            logits.cpu().double(), labels.cpu()
        ).reshape(1)
        values.append(float(loss.detach()))
        return loss

    result = model.train_model(
        dataset,
        num_episodes=3,
        support_size=10,
        way=3,
        episode_size=30,
        loss_fn=loss_fn,
    )
    assert len(values) == 3
    assert result["train_loss"] == values


@pytest.mark.parametrize("device", devices())
def test_protonet_train_loss_holds_each_episode_loss_on_the_device(device):
    """With the default loss, computed on ``device``, train_loss holds each
    episode's loss."""
    torch.manual_seed(0)
    dataset, _, _ = separable_dataset()
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, device=device
    )
    losses: list[torch.Tensor] = []

    def loss_fn(logits, labels):
        loss = torch.nn.functional.cross_entropy(logits, labels)
        losses.append(loss)
        return loss

    result = model.train_model(
        dataset,
        num_episodes=4,
        support_size=10,
        way=3,
        episode_size=30,
        loss_fn=loss_fn,
    )
    assert [loss.device.type for loss in losses] == [torch.device(device).type] * 4
    assert result["train_loss"] == [float(loss.detach().cpu()) for loss in losses]


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    "places",
    [["model", "cpu", "model", "cpu"], ["model", "model", "cpu64", "cpu64"]],
    ids=["model-cpu-model-cpu", "model-model-cpu64-cpu64"],
)
def test_protonet_train_loss_follows_a_loss_that_changes_device(device, places):
    """A loss returned on the model's device, moved to the CPU, or moved to the
    CPU as float64, as ``places`` says per episode, gives each episode's value."""
    torch.manual_seed(0)
    dataset, _, _ = separable_dataset()
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, device=device
    )
    losses: list[torch.Tensor] = []

    def loss_fn(logits, labels):
        loss = torch.nn.functional.cross_entropy(logits, labels)
        place = places[len(losses)]
        if place != "model":
            loss = loss.cpu()
        if place == "cpu64":
            loss = loss.double()
        losses.append(loss)
        return loss

    result = model.train_model(
        dataset,
        num_episodes=4,
        support_size=10,
        way=3,
        episode_size=30,
        loss_fn=loss_fn,
    )
    assert result["train_loss"] == [float(loss.detach().cpu()) for loss in losses]


@pytest.mark.parametrize("device", devices())
def test_protonet_train_loss_takes_a_float64_cpu_loss_then_losses_on_the_device(
    device,
):
    """Float64 CPU losses in the first and last episodes and float32 losses on
    ``device`` in between: the model trains and train_loss holds each value."""
    torch.manual_seed(0)
    dataset, x, _ = separable_dataset()
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, device=device
    )
    values: list[float] = []

    def loss_fn(logits, labels):
        loss = torch.nn.functional.cross_entropy(logits, labels)
        if len(values) in (0, 3):
            loss = loss.cpu().double()
        values.append(float(loss.detach()))
        return loss

    result = model.train_model(
        dataset,
        num_episodes=4,
        support_size=10,
        way=3,
        episode_size=30,
        loss_fn=loss_fn,
    )
    assert len(values) == 4
    assert result["train_loss"] == values
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)


@pytest.mark.parametrize("device", devices())
def test_protonet_identity_embedding(device):
    """A Protonet over raw features: emb_out_dim is the input width.

    Without a parameter anywhere (the head is an Identity too), the support is set
    directly; inputs are moved but have no dtype to be cast to.
    """
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(torch.nn.Identity(), FEATURES, device=device)
    assert model.model.emb_out_dim == x.shape[1]
    model.eval()
    model.update_support(x, y.float(), calib_frac=0.5)
    assert_on_device(model, device)
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)


@pytest.mark.parametrize("device", devices())
def test_gp_identity_embedding_casts_to_the_head_dtype(device):
    """With a parameter-less embedding the Laplace head's parameters set the input
    dtype; float64 input works."""
    torch.manual_seed(0)
    dataset, x, _ = separable_dataset()
    model = eq.EquineGP(
        torch.nn.Identity(), FEATURES, CLASSES, num_random_features=16, device=device
    )
    assert model.num_deep_features == x.shape[1]
    model.train_model(
        dataset,
        torch.nn.CrossEntropyLoss(),
        torch.optim.SGD(model.parameters(), lr=0.05),
        num_epochs=2,
        batch_size=32,
    )
    assert_on_device(model, device)
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)
    assert_valid_prediction(model.predict(x[:5].double()), 5, CLASSES)


class _TokenEmbedding(torch.nn.Module):
    """Embedding model whose input is integer token ids, mean-pooled then projected.

    ``inputs`` records the dtype and device type of every input it receives.
    """

    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(num_embeddings=50, embedding_dim=8)
        self.linear = torch.nn.Linear(8, CLASSES)
        self.inputs: set[tuple[torch.dtype, str]] = set()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.inputs.add((x.dtype, x.device.type))
        return self.linear(self.embed(x).mean(dim=1))


@pytest.mark.parametrize("device", devices())
def test_integer_inputs_are_moved_but_not_cast(device):
    """The dtype cast applies to floating inputs only: nn.Embedding indices stay integer."""
    torch.manual_seed(0)
    y = torch.arange(90) % CLASSES
    # class-specific ids, all below the 50 rows of the embedding table
    x = torch.randint(0, 47, (90, 4)) // CLASSES * CLASSES + y[:, None]
    embedding = _TokenEmbedding()
    model = eq.EquineProtonet(embedding, CLASSES, device=device)
    model.train_model(
        torch.utils.data.TensorDataset(x, y),
        num_episodes=5,
        calib_frac=0.2,
        support_size=10,
        way=3,
        episode_size=30,
    )
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)
    assert embedding.inputs == {(torch.int64, torch.device(device).type)}


# --- device attribute ---------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(
            lambda: eq.EquineProtonet(
                BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, device="cpu"
            ),
            id="protonet",
        ),
        pytest.param(
            lambda: eq.EquineGP(
                BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, CLASSES, device="cpu"
            ),
            id="gp",
        ),
    ],
)
def test_device_attribute_is_a_string(make):
    assert isinstance(make().device, str)


@_BUILDERS
@pytest.mark.parametrize(
    "move",
    [
        pytest.param(lambda model: model.cpu(), id="cpu"),
        pytest.param(lambda model: model.float(), id="float"),
        pytest.param(lambda model: model.to("cpu"), id="to"),
    ],
)
def test_moving_a_cpu_model_that_records_cuda(build, move):
    """``cpu()``, ``float()`` and ``to("cpu")`` work on a CPU model whose ``device`` is ``"cuda"``, and set it to ``"cpu"``.

    A model pickled on a CUDA host and unpickled onto the CPU is in that state; the test
    sets ``device`` directly.
    """
    model, x, _ = build("cpu")
    before = model.predict(x[:5])
    holders = [model, model.model] if isinstance(model, eq.EquineProtonet) else [model]
    for holder in holders:
        holder.device = "cuda"
    move(model)
    assert [holder.device for holder in holders] == ["cpu"] * len(holders)
    assert_on_device(model, "cpu")
    assert_predictions_close(before, model.predict(x[:5]))


@pytest.mark.parametrize("device", devices())
def test_full_covariance_protonet_trains_on_the_device(device):
    """Full-covariance training differentiates the class distances on the device;
    32 embedding dimensions from 10 support examples per class."""
    torch.manual_seed(0)
    dataset, x, _ = separable_dataset()
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, 32),
        32,
        cov_type=eq.CovType.FULL,
        device=device,
    )
    model.train_model(
        dataset,
        num_episodes=5,
        calib_frac=0.2,
        support_size=10,
        way=3,
        episode_size=30,
    )
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    "build",
    [quick_protonet, lambda **kwargs: quick_gp(num_epochs=10, seed=1, **kwargs)],
    ids=["protonet", "gp"],
)
@pytest.mark.parametrize("dtype", [None, torch.bfloat16], ids=["float32", "bfloat16"])
def test_calibration_keeps_the_temperature_in_its_range(device, build, dtype) -> None:
    """With the model's distances or logits divided by 100 the best temperature is a
    hundredth of the one without. With them divided by 10,000 it is below
    ``MIN_TEMPERATURE``, and with them multiplied by a million it is above the largest
    float16 value: a float16 temperature is set to that limit."""
    model, x, y = build(
        device=device, dtype=dtype, data=overlapping_dataset(240, seed=0)
    )
    model.calibrate_temperature(x, y)
    fitted, scale = model.temperature.clone(), 1.0
    model.model.register_forward_hook(
        lambda module, args, out: (
            tuple(part / scale for part in out)
            if isinstance(out, tuple)
            else out / scale
        )
    )
    scale = 100.0
    model.calibrate_temperature(x, y)
    torch.testing.assert_close(model.temperature, fitted / 100, rtol=0.05, atol=0)
    assert model.temperature.item() >= MIN_TEMPERATURE
    model.temperature = fitted.half()
    for scale, limit in ((1e4, MIN_TEMPERATURE), (1e-6, 65504.0)):
        model.calibrate_temperature(x, y)
        assert torch.equal(model.temperature, torch.full_like(fitted.half(), limit))


@pytest.mark.parametrize("device", devices())
def test_protonet_calibrate_temperature_accepts_float64_labels(device):
    """float64 labels on the CPU give the temperature that int64 ones on ``device``
    give."""
    model, x, y = _calibrated_protonet(device)
    fitted = []
    for labels in (y.to(device), y.double()):
        model.temperature.fill_(1.0)
        model.calibrate_temperature(x, labels)
        fitted.append(model.temperature.item())
    assert fitted[0] == fitted[1] != 1.0


# --- under a non-CPU default device -------------------------------------------

_NEEDS_MPS = pytest.mark.skipif(not HAS_MPS, reason=MPS_STATUS)
_FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


@contextlib.contextmanager
def _default_device(device):
    """``torch.set_default_device(device)`` for the block; no default device after it."""
    torch.set_default_device(device)
    try:
        yield
    finally:
        torch.set_default_device(None)


def _train(kind, device, dtype, x, y):
    """A model of ``kind`` on ``device`` in ``dtype``, seeded with 0 and trained on
    ``x`` and ``y``: a Protonet with ``use_temperature=True``, a GP with a validation
    set, a metric and a support."""
    torch.manual_seed(0)
    embedding = BasicEmbeddingModel(FEATURES, CLASSES)
    dataset = TensorDataset(x, y)
    if kind == "protonet":
        model = eq.EquineProtonet(
            embedding, CLASSES, device=device, use_temperature=True
        ).to(dtype)
        model.train_model(
            dataset, num_episodes=5, support_size=10, way=3, episode_size=30
        )
        return model
    model = eq.EquineGP(
        embedding, CLASSES, CLASSES, num_random_features=16, device=device
    ).to(dtype)
    model.train_model(
        dataset,
        torch.nn.CrossEntropyLoss(),
        torch.optim.SGD(model.parameters(), lr=0.05),
        num_epochs=2,
        batch_size=32,
        validation_dataset=dataset,
        val_metrics=[torchmetrics.classification.MulticlassAccuracy(CLASSES)],
        vis_support=True,
        support_size=10,
    )
    return model


def _update_support(model, x, y):
    if isinstance(model, eq.EquineProtonet):
        model.update_support(x, y, calib_frac=0.2)
    else:
        model.update_support(x, y, support_size=10)


def _data(device, dtype):
    """240 overlapping examples in ``dtype`` and float labels, on ``device``."""
    x, y = overlapping_dataset(240, seed=0)
    return x.to(device, dtype), y.float().to(device)


_SETTINGS = [("cpu", torch.float32), ("mps", torch.float32), ("cpu", torch.float64)]
_SETTING_IDS = ["cpu", "mps", "cpu-float64"]
_METHODS = [
    "train_model",
    "calibrate",
    "update_support",
    "predict",
    "save",
    "load_equine_model",
    "load",
    "upgrade",
]


@pytest.mark.parametrize(
    "kind,device,dtype,method",
    [
        pytest.param(kind, device, dtype, method, id=f"{kind}-{setting}-{method}")
        for kind in ("protonet", "gp")
        for (device, dtype), setting in zip(_SETTINGS, _SETTING_IDS)
        for method in _METHODS
        if not (method == "upgrade" and dtype == torch.float64)
    ],
)
@pytest.mark.accelerator
@_NEEDS_MPS
def test_each_method_runs_under_the_mps_default_device(
    kind, device, dtype, method, tmp_path
):
    """Under ``torch.set_default_device("mps")``, each method of a model on ``device``
    trained under the CPU default runs (``train_model`` builds and trains one there;
    ``upgrade`` upgrades the 0.1.8 fixture); every stored tensor is on ``device``, and
    a model saved, loaded or upgraded there predicts what one under the CPU default
    does."""
    x, y = _data(device, dtype)
    path = str(tmp_path / "m.eq")
    if method == "upgrade":
        skip_without_torchscript()
        fixture = os.path.join(_FIXTURES, f"{kind}_0_1_8.eq")
        expected = str(tmp_path / "expected.eq")
        for target in (path, expected):
            shutil.copy(fixture, target)
        with pytest.warns(FutureWarning, match="deprecated"):
            upgrade_model_file(expected, eq.MLP(6, [16], 3))
        with pytest.warns(FutureWarning, match="deprecated"), _default_device("mps"):
            upgrade_model_file(path, eq.MLP(6, [16], 3))
        queries = fixture_query_batch().to(device)
        upgraded = eq.load_equine_model(path, device)
        assert_on_device(upgraded, device)
        assert_predictions_close(
            eq.load_equine_model(expected, device).predict(queries),
            upgraded.predict(queries),
        )
        return
    if method == "train_model":
        with _default_device("mps"):
            model = _train(kind, device, dtype, x, y)
        assert_on_device(model, device)
        assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)
        return
    model = _train(kind, device, dtype, x, y)
    before = model.predict(x[:5])
    if method.startswith("load"):
        model.save(path)
    with _default_device("mps"):
        if method == "calibrate":
            model.calibrate_temperature(x, y)
        elif method == "update_support":
            _update_support(model, x, y)
        elif method == "predict":
            out = model.predict(x[:5])
        elif method == "save":
            model.save(path)
        elif method == "load_equine_model":
            loaded = [eq.load_equine_model(path), eq.load_equine_model(path, device)]
        else:
            loaded = [type(model).load(path), type(model).load(path, device)]
    assert_on_device(model, device)
    if method == "predict":
        assert_predictions_close(before, out)
    elif method == "save":
        loaded = [eq.load_equine_model(path)]
    if method.startswith(("save", "load")):
        for other in loaded:
            assert_on_device(other, device)
            assert_predictions_close(before, other.predict(x[:5]))


@pytest.mark.accelerator
@_NEEDS_MPS
@pytest.mark.parametrize("device,dtype", _SETTINGS, ids=_SETTING_IDS)
@pytest.mark.parametrize("kind", ["protonet", "gp"])
def test_every_method_runs_in_turn_under_the_mps_default_device(
    kind, device, dtype, tmp_path
):
    """Under ``torch.set_default_device("mps")``, a model on ``device`` is built,
    trained, calibrated, given a new support, used to predict, saved and loaded by
    both loaders; every stored tensor is on ``device`` and the loaded models predict
    what the saved one does."""
    x, y = _data(device, dtype)
    path = str(tmp_path / "m.eq")
    with _default_device("mps"):
        model = _train(kind, device, dtype, x, y)
        model.calibrate_temperature(x, y)
        _update_support(model, x, y)
        before = model.predict(x[:5])
        model.save(path)
        loaded = [
            eq.load_equine_model(path),
            eq.load_equine_model(path, device),
            type(model).load(path, device),
        ]
        after = [other.predict(x[:5]) for other in loaded]
    assert_on_device(model, device)
    assert_valid_prediction(before, 5, CLASSES)
    for other, out in zip(loaded, after):
        assert_on_device(other, device)
        assert_predictions_close(before, out)


@pytest.mark.accelerator
@_NEEDS_MPS
def test_a_gp_trains_in_a_cpu_device_context_under_the_mps_default_device():
    """Inside ``with torch.device("cpu")`` under ``torch.set_default_device("mps")``,
    a GP on the CPU trains with a validation set and a metric."""
    x, y = _data("cpu", torch.float32)
    with _default_device("mps"), torch.device("cpu"):
        model = _train("gp", "cpu", torch.float32, x, y)
    assert_on_device(model, "cpu")
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)


@pytest.mark.accelerator
@_NEEDS_MPS
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_a_gp_trains_on_a_subset_under_the_mps_default_device(device):
    """Under ``torch.set_default_device("mps")``, a GP on ``device`` trains on a
    ``Subset`` of a ``TensorDataset``, which it reads through ``DataLoader``, with it
    as the validation set."""
    x, y = _data(device, torch.float32)
    dataset = torch.utils.data.Subset(TensorDataset(x, y), range(len(x)))
    with _default_device("mps"):
        torch.manual_seed(0)
        model = eq.EquineGP(
            BasicEmbeddingModel(FEATURES, CLASSES),
            CLASSES,
            CLASSES,
            num_random_features=16,
            device=device,
        )
        model.train_model(
            dataset,
            torch.nn.CrossEntropyLoss(),
            torch.optim.SGD(model.parameters(), lr=0.05),
            num_epochs=2,
            batch_size=32,
            validation_dataset=dataset,
            val_metrics=[torchmetrics.classification.MulticlassAccuracy(CLASSES)],
        )
    assert_on_device(model, device)
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)


def _model_bits(model):
    """The model's state_dict on the CPU."""
    return {key: value.cpu() for key, value in model.state_dict().items()}


@pytest.mark.accelerator
@_NEEDS_MPS
def test_a_cpu_model_draws_under_the_mps_default_what_it_draws_under_the_cpu_default():
    """From one seed and one embedding, an EquineGP on the CPU built under
    ``torch.set_default_device("mps")`` holds the same weights and buffers as one
    built under the CPU default; an EquineProtonet on the CPU trained, calibrated and
    given a new support there holds the same weights and buffers and predicts the
    same bits."""
    x, y = _data("cpu", torch.float32)
    embedding = BasicEmbeddingModel(FEATURES, CLASSES)
    gps, protonets, outputs = [], [], []
    for default in (None, "mps"):
        with _default_device(default):
            torch.manual_seed(0)
            gps.append(
                eq.EquineGP(
                    copy.deepcopy(embedding), CLASSES, CLASSES, num_random_features=16
                )
            )
            torch.manual_seed(0)
            protonet = eq.EquineProtonet(
                copy.deepcopy(embedding), CLASSES, use_temperature=True
            )
            protonet.train_model(
                TensorDataset(x, y),
                num_episodes=5,
                support_size=10,
                way=3,
                episode_size=30,
            )
            _update_support(protonet, x, y)
            protonets.append(protonet)
            outputs.append(protonet.predict(x))
    for models in (gps, protonets):
        first, second = (_model_bits(model) for model in models)
        assert first.keys() == second.keys()
        for key in first:
            assert torch.equal(first[key], second[key]), key
    for name in ("classes", "ood_scores"):
        assert torch.equal(getattr(outputs[0], name), getattr(outputs[1], name)), name


class _ImplicitDevices(TorchFunctionMode):
    """Records each line of ``src/equine`` that calls a tensor factory whose device
    torch takes from the default device (``torch.utils._device._device_constructors``)
    without passing ``device``."""

    def __init__(self):
        super().__init__()
        self.lines = set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in _device_constructors() and kwargs.get("device") is None:
            code = sys._getframe(1).f_code
            if os.path.dirname(code.co_filename) == os.path.dirname(eq.__file__):
                name = os.path.basename(code.co_filename)
                self.lines.add(f"{name}:{sys._getframe(1).f_lineno} {func.__name__}")
        return func(*args, **kwargs)


def test_every_tensor_factory_equine_calls_names_its_device(tmp_path):
    """Both models built, trained, calibrated, given a new support, predicting on eight
    copies of the data (which tabulates the outlier scores), saved and loaded by both
    loaders, both 0.1.8 fixtures upgraded (on a torch with TorchScript), and the
    episode, support and randint draws call no tensor factory from ``src/equine``
    without ``device=``."""
    path = str(tmp_path / "m.eq")
    with _ImplicitDevices() as calls:
        for build in (
            _calibrated_protonet,
            lambda device: _gp(
                device,
                vis_support=True,
                support_size=10,
                data=overlapping_dataset(240, seed=0),
            ),
        ):
            model, x, y = build("cpu")
            model.calibrate_temperature(x, y.float())
            _update_support(model, x, y.float())
            model.predict(x.repeat(8, 1))
            model.save(path)
            eq.load_equine_model(path).predict(x[:5])
            type(model).load(path, "cpu").predict(x[:5])
        if HAS_TORCHSCRIPT:
            for kind in ("protonet", "gp"):
                shutil.copy(os.path.join(_FIXTURES, f"{kind}_0_1_8.eq"), path)
                with pytest.warns(FutureWarning, match="deprecated"):
                    upgrade_model_file(path, eq.MLP(6, [16], 3))
        eq.generate_episode(x, y.float(), 3, 3, 30)
        eq.generate_support(x, y.float(), 3, [0, 1, 2])
        equine.utils._draw(5000, 1)
    assert not calls.lines, "\n".join(sorted(calls.lines))


# --- tensors on two devices ---------------------------------------------------

_ON_MPS = [pytest.mark.accelerator, _NEEDS_MPS]
_META_AND_MPS = [pytest.param("meta"), pytest.param("mps", marks=_ON_MPS)]


def _untrained_protonet(embedding=None) -> eq.EquineProtonet:
    embedding = (
        BasicEmbeddingModel(FEATURES, CLASSES) if embedding is None else embedding
    )
    return eq.EquineProtonet(embedding, CLASSES)


def _untrained_gp(embedding=None) -> eq.EquineGP:
    embedding = (
        BasicEmbeddingModel(FEATURES, CLASSES) if embedding is None else embedding
    )
    return eq.EquineGP(embedding, CLASSES, CLASSES, num_random_features=16)


def _gp_train_model_with_support(x, y):
    model = _untrained_gp()
    model.train_model(
        TensorDataset(x, y),
        torch.nn.CrossEntropyLoss(),
        torch.optim.SGD(model.parameters(), lr=0.05),
        1,
        batch_size=32,
        vis_support=True,
        support_size=5,
    )


# Each site: the call, and the names of its examples and labels.
_LABEL_SITES = {
    "generate_support": (
        lambda x, y: eq.generate_support(x, y, 2, [0, 1, 2]),
        "train_x",
        "train_y",
    ),
    "generate_episode": (
        lambda x, y: eq.generate_episode(x, y, 2, 3, 9),
        "train_x",
        "train_y",
    ),
    "stratified_train_test_split": (
        lambda x, y: equine.utils.stratified_train_test_split(x, y, 0.25),
        "X",
        "Y",
    ),
    "protonet-train_model": (
        lambda x, y: _untrained_protonet().train_model(
            TensorDataset(x, y), num_episodes=2, support_size=5, way=3, episode_size=30
        ),
        "dataset inputs",
        "dataset labels",
    ),
    "protonet-update_support": (
        lambda x, y: _untrained_protonet().update_support(x, y, calib_frac=0.5),
        "support_x",
        "support_y",
    ),
    "protonet-update_support-calib_x": (
        lambda x, y: _untrained_protonet().update_support(x, y, calib_x=x, calib_y=y),
        "support_x",
        "support_y",
    ),
    "gp-update_support": (
        lambda x, y: _untrained_gp().update_support(x, y, support_size=5),
        "support_x",
        "support_y",
    ),
    "gp-train_model-vis_support": (
        _gp_train_model_with_support,
        "dataset inputs",
        "dataset labels",
    ),
}
_UTILITIES = ("generate_support", "generate_episode", "stratified_train_test_split")


@pytest.mark.parametrize("device", _META_AND_MPS)
@pytest.mark.parametrize("site", list(_LABEL_SITES))
def test_labels_on_the_cpu_index_examples_on_another_device(site, device):
    """Labels on the CPU pass every site's device check with examples on ``device``.
    On MPS every site runs. On meta the utilities run and the model methods stop at
    torch's first copy of a meta example."""
    _, x, y = separable_dataset()
    call = _LABEL_SITES[site][0]
    if device == "meta" and site not in _UTILITIES:
        with pytest.raises(NotImplementedError, match="Cannot copy out of meta tensor"):
            call(x.to(device), y.float())
    else:
        call(x.to(device), y.float())


@pytest.mark.parametrize("site", list(_LABEL_SITES))
@pytest.mark.accelerator
@_NEEDS_MPS
def test_labels_on_another_device_are_refused_naming_where_to_put_them(site):
    """Each site refuses labels on MPS with examples on the CPU, and labels on meta
    with examples on MPS, naming both, their devices and where to put the labels;
    the labels on the CPU then run."""
    _, x, y = separable_dataset()
    call, x_name, y_name = _LABEL_SITES[site]
    for x_on, y_on, put in (
        ("cpu", "mps:0", "cpu"),
        ("mps:0", "meta", "the CPU or mps:0"),
    ):
        message = (
            f"{y_name} ({y_on}) and {x_name} ({x_on}) are on different devices; put "
            f"{y_name} on {put}."
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            call(x.to(x_on), y.float().to(y_on))
    call(x, y.float())


@pytest.mark.parametrize("device", _META_AND_MPS)
def test_gp_train_model_with_vis_support_refuses_labels_on_another_device_first(
    device,
):
    """With ``vis_support``, labels on ``device`` and inputs on the CPU are refused
    before the first epoch, and the model is unchanged; labels on the CPU then train
    it, with the inputs on MPS for the MPS case."""
    _, x, y = separable_dataset()
    model = _untrained_gp()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    def train(inputs, labels):
        model.train_model(
            TensorDataset(inputs, labels),
            torch.nn.CrossEntropyLoss(),
            optimizer,
            1,
            batch_size=32,
            vis_support=True,
            support_size=5,
        )

    shown = str(torch.empty(0, device=device).device)
    message = (
        f"dataset labels ({shown}) and dataset inputs (cpu) are on different devices; "
        "put dataset labels on cpu."
    )
    before = model_state(model)
    with pytest.raises(ValueError, match=re.escape(message)):
        train(x, y.to(device))
    assert_model_unchanged(model, before)
    train(x.to("mps") if device == "mps" else x, y)
    assert [len(rows) for rows in model.get_support().values()] == [5] * CLASSES


@pytest.mark.accelerator
@_NEEDS_MPS
@pytest.mark.parametrize(
    "build, entry, name",
    [
        (_protonet, "fit", "prototypes"),
        (_protonet, "fit", "covariance"),
        (_protonet, "fit", "global_mean"),
        (_protonet, "support_embeddings", 1),
        (lambda d: _gp(d, vis_support=True), "support_embeddings", 1),
    ],
    ids=["prototypes", "covariance", "global_mean", "embeddings", "gp-embeddings"],
)
def test_a_float64_fit_is_refused_on_mps_naming_the_cpu(tmp_path, build, entry, name):
    """A file whose ``fit`` or ``support_embeddings`` holds a float64 tensor other than
    a FULL covariance is refused on MPS, requested or recorded in the file, and loads on
    the CPU."""
    model, x, _ = build("mps")
    path = str(tmp_path / "m.eq")
    model.save(path)
    checkpoint = _model_file.read(path)
    checkpoint[entry][name] = checkpoint[entry][name].double()
    _model_file.write(path, checkpoint)
    for device in (None, "mps"):
        with pytest.raises(ValueError, match="float64 tensor, which mps does not.*cpu"):
            type(model).load(path, device)
    assert_valid_prediction(type(model).load(path, "cpu").predict(x), len(x), 3)


@pytest.mark.accelerator
@_NEEDS_MPS
def test_shuffled_indexes_on_the_cpu_or_the_labels_device():
    """``generate_support`` takes ``shuffled_indexes`` on the CPU or on ``train_y``'s
    device, and refuses an entry on MPS with ``train_y`` on the CPU."""
    _, x, y = separable_dataset()
    rows = {k: torch.argwhere(y == k).reshape(-1) for k in range(CLASSES)}
    on_mps = {k: v.to("mps") for k, v in rows.items()}
    for indexes in (rows, on_mps):
        support = eq.generate_support(x.to("mps"), y.to("mps"), 2, [0, 1, 2], indexes)
        assert [v.device.type for v in support.values()] == ["mps"] * CLASSES
    message = (
        "shuffled_indexes[0] (mps:0) and train_y (cpu) are on different devices; put "
        "shuffled_indexes[0] on cpu."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        eq.generate_support(x, y, 2, [0, 1, 2], on_mps)


def _two_device_call(case: str, device: str):
    """Run ``case`` with the tensor its name ends with on ``device`` and the others on
    the CPU."""
    if case.startswith("nosq"):
        x, cov = torch.randn(3, 4), torch.eye(3).unsqueeze(0)
        if case == "nosq-x":
            return eq.mahalanobis_distance_nosq(x.to(device), cov)
        return eq.mahalanobis_distance_nosq(x, cov.to(device))
    full = {"pred_cov_type": eq.CovType.FULL}
    model, x, _ = quick_protonet(**(full if case == "predict-full-cov" else {}))
    model.model.covariance = model.model.covariance.float().to(device)
    return model.predict(x[:5])


_TWO_DEVICE_CHILD = """
import sys
from test_devices import _two_device_call
try:
    _two_device_call(*sys.argv[1:])
except ValueError as err:
    print(err)
    sys.exit(3)
"""


@pytest.mark.parametrize(
    "case, device",
    [("nosq-x", "meta"), ("nosq-cov", "meta")]
    + [
        pytest.param(case, "mps", marks=_ON_MPS)
        for case in ("nosq-x", "nosq-cov", "predict-diagonal-cov", "predict-full-cov")
    ],
)
def test_vectors_and_a_covariance_on_two_devices(case, device):
    """``mahalanobis_distance_nosq`` refuses vectors and a covariance on two devices
    before reading either, naming both and the repair; ``predict`` uses a DIAGONAL or
    FULL covariance on another device. On meta the call runs here; on MPS in a child
    process, whose exit status shows a crash (-11 for SIGSEGV)."""
    cov_on, x_on = str(torch.empty(0, device=device).device), "cpu"
    if case == "nosq-x":
        cov_on, x_on = x_on, cov_on
    message = (
        f"cov ({cov_on}) and x ({x_on}) are on different devices; put cov on {x_on}."
    )
    if device == "meta":
        with pytest.raises(ValueError, match=re.escape(message)):
            _two_device_call(case, device)
        return
    child = subprocess.run(
        [sys.executable, "-c", _TWO_DEVICE_CHILD, case, device],
        cwd=os.path.dirname(__file__),
        capture_output=True,
        text=True,
    )
    refused = case.startswith("nosq")
    assert child.returncode == (3 if refused else 0), (
        f"exit {child.returncode}: {child.stderr[-800:]}"
    )
    assert child.stdout.strip() == (message if refused else "")


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("min_kde_samples", [None, 5], ids=["per-class", "pooled"])
@pytest.mark.parametrize("fit", ["calib_frac", "calib_x", "train_model"])
def test_protonet_fits_labels_on_another_device_than_the_model(
    device, min_kde_samples, fit
):
    """A model on the CPU fits examples and labels on ``device``, and a model on
    ``device`` fits float64 labels on the CPU, in ``update_support`` with
    ``calib_frac`` or ``calib_x`` and in ``train_model``."""
    x, y = overlapping_dataset(240, seed=0)
    for model_device, data_device, labels in (
        ("cpu", device, y.float()),
        (device, "cpu", y.double()),
    ):
        model = eq.EquineProtonet(
            BasicEmbeddingModel(FEATURES, CLASSES),
            CLASSES,
            use_temperature=True,
            device=model_device,
            min_kde_samples=min_kde_samples,
        )
        x_in, y_in = x.to(data_device), labels.to(data_device)
        if fit == "train_model":
            model.train_model(
                TensorDataset(x_in, y_in),
                num_episodes=2,
                support_size=10,
                way=3,
                episode_size=30,
            )
        else:
            options = {"calib_frac": 0.5}
            if fit == "calib_x":
                options = {"calib_x": x_in[::4], "calib_y": y_in[::4]}
            model.update_support(x_in, y_in, **options)
        assert_on_device(model, model_device)
        assert_valid_prediction(model.predict(x_in[:5]), 5, CLASSES)


class _SplitAcrossDevices(torch.nn.Module):
    """Two linear layers; ``forward`` moves its input to each layer's device and the
    output to the input's device."""

    def __init__(self) -> None:
        super().__init__()
        self.a = torch.nn.Linear(FEATURES, 8)
        self.b = torch.nn.Linear(8, CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.a(x.to(self.a.weight.device)))
        return self.b(h.to(self.b.weight.device)).to(x.device)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("kind", ["protonet", "gp"])
def test_train_model_checks_the_parameters_of_an_embedding_on_two_devices(kind, device):
    """An embedding whose second layer is moved to ``device`` after the model is built
    trains, and the model predicts."""
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    build = _untrained_protonet if kind == "protonet" else _untrained_gp
    model = build(_SplitAcrossDevices())
    model.embedding_model.b.to(device)
    if kind == "protonet":
        model.train_model(
            TensorDataset(x, y.float()), num_episodes=5, support_size=10, way=3
        )
    else:
        model.train_model(
            TensorDataset(x, y),
            torch.nn.CrossEntropyLoss(),
            torch.optim.SGD(model.parameters(), lr=0.05),
            num_epochs=2,
            batch_size=32,
        )
    assert {p.device.type for p in model.embedding_model.b.parameters()} == {
        torch.device(device).type
    }
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)
