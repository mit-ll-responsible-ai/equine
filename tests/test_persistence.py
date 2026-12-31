# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""
The model layer: EquineProtonet and EquineGP save and load (``save``, ``load``,
``load_equine_model``). Embedding models persist as a recipe + state_dict; a
file that stores its embedding as TorchScript is refused. The file-reading
layer underneath (``load_checkpoint``) is tested in test_safe_loading.py.
"""

import enum
import io
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import tracemalloc
import warnings
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import hypothesis
import numpy as np
import pytest
import torch
from beartype.roar import BeartypeCallHintParamViolation
from conftest import (
    HAS_MPS,
    MPS_STATUS,
    NEEDS_UINT16_SAVE,
    BasicEmbeddingModel,
    archive_buffer,
    archive_tensor,
    assert_on_device,
    assert_predictions_close,
    available_devices,
    gc_paused,
    stored_tensors,
)
from golden_data import (
    golden_dtype,
    overlapping_dataset,
    separable_dataset,
    trained_protonet,
)
from hypothesis import settings, strategies as st
from safetensors import safe_open
from safetensors.torch import save_file

import equine as eq
import equine.equine_gp
import equine.equine_protonet
import equine.utils
from equine import _model_file


class UnregisteredNet(torch.nn.Module):
    """An embedding with no recipe (also what torch.jit.script yields)."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(6, 3)

    def forward(self, x):
        return self.lin(x)


def _dataset(seed: int = 0):
    torch.manual_seed(seed)
    X = torch.rand(120, 6)
    Y = torch.tensor([0] * 40 + [1] * 40 + [2] * 40)
    return torch.utils.data.TensorDataset(X, Y), X


def train_protonet(embedding, **kwargs):
    dataset, X = _dataset()
    model = eq.EquineProtonet(embedding, 3, **kwargs)
    model.train_model(
        dataset, num_episodes=5, calib_frac=0.2, support_size=10, way=3, episode_size=30
    )
    return model, X


def train_gp(embedding, **kwargs):
    dataset, X = _dataset()
    model = eq.EquineGP(embedding, 3, 3, num_random_features=16, **kwargs)
    model.train_model(
        dataset,
        torch.nn.CrossEntropyLoss(),
        torch.optim.SGD(model.parameters(), lr=0.001),
        num_epochs=1,
        batch_size=32,
        vis_support=True,
    )
    return model, X


TRAINERS = [
    pytest.param(train_protonet, eq.EquineProtonet, id="protonet"),
    pytest.param(train_gp, eq.EquineGP, id="gp"),
]
_P = (train_protonet, eq.EquineProtonet)
_G = (train_gp, eq.EquineGP)


@pytest.fixture
def recipe_builds(monkeypatch) -> list[set[str]]:
    """Record the device types of every module the loader builds from a recipe."""
    built_on: list[set[str]] = []
    real_build = equine.utils.build_from_recipe

    def spy(recipe):
        module = real_build(recipe)
        built_on.append({p.device.type for p in module.parameters()})
        return module

    monkeypatch.setattr(equine.utils, "build_from_recipe", spy)
    return built_on


def _rewrite(path: str, **changes) -> dict:
    """Load a saved file, apply ``changes`` (a value of ``...`` deletes the key), save it back."""
    ckpt = _model_file.read(path)
    for key, value in changes.items():
        if value is ...:
            del ckpt[key]
        else:
            ckpt[key] = value
    _model_file.write(path, ckpt)
    return ckpt


def assert_same(a, b, X):
    oa, ob = a.predict(X[:8]), b.predict(X[:8])
    assert torch.equal(oa.classes, ob.classes)
    assert torch.equal(oa.ood_scores, ob.ood_scores)


# --- data-only files -----------------------------------------------------------


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_registered_embedding_saves_data_only_and_round_trips(
    tmp_path, train, cls
) -> None:
    model, X = train(BasicEmbeddingModel(6, 3))
    model.label_names = ["a", "b", "c"]
    path = str(tmp_path / "m.eq")
    model.save(path)

    ckpt = _model_file.read(path)  # must not raise
    assert ckpt["equine_format_version"] == equine.utils.EQUINE_FORMAT_VERSION
    assert "contains_executable" not in ckpt and "embed_jit_save" not in ckpt
    assert ckpt["embedding_recipe"] == {
        "builder": "equine.tests.basic",
        "kwargs": {"tensor_dim": 6, "num_classes": 3},
    }
    assert set(ckpt["embedding_state_dict"]) == set(model.embedding_model.state_dict())

    for reloaded in (cls.load(path), eq.load_equine_model(path)):
        assert isinstance(reloaded, cls)
        assert isinstance(reloaded.embedding_model, BasicEmbeddingModel)
        assert reloaded.label_names == ["a", "b", "c"]
        support = reloaded.get_support()
        assert all(isinstance(k, int) for k in support.keys())
        assert_same(model, reloaded, X)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_spectral_residual_mlp_saves_data_only_and_round_trips(
    tmp_path, train, cls
) -> None:
    model, X = train(eq.SpectralResidualMLP(6, 8, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)  # must not raise
    assert ckpt["embedding_recipe"]["builder"] == "equine.spectral_residual_mlp"
    for reloaded in (cls.load(path), eq.load_equine_model(path)):
        assert isinstance(reloaded.embedding_model, eq.SpectralResidualMLP)
        assert_same(model, reloaded, X)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_numpy_string_names_are_saved_as_plain_strings(tmp_path, train, cls) -> None:
    """LabelEncoder.inverse_transform yields numpy strings, which a model file
    does not store; save() must write plain str."""
    model, X = train(BasicEmbeddingModel(6, 3))
    model.label_names = [np.str_(name) for name in ("a", "b", "c")]
    model.feature_names = [np.str_(f"f{i}") for i in range(6)]
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)  # must not raise
    assert ckpt["label_names"] == ["a", "b", "c"]
    for loader in (cls.load, eq.load_equine_model):
        reloaded = loader(path)
        assert reloaded.label_names == ["a", "b", "c"]
        assert reloaded.feature_names == [f"f{i}" for i in range(6)]
        names = reloaded.label_names + reloaded.feature_names
        assert all(type(name) is str for name in names)
        assert_same(model, reloaded, X)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_caller_supplied_architecture_overrides_recipe(tmp_path, train, cls) -> None:
    model, X = train(eq.MLP(6, [16], 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (cls.load, eq.load_equine_model):
        fresh = eq.MLP(6, [16], 3)
        reloaded = loader(path, embedding_model=fresh)
        assert reloaded.embedding_model is fresh
        assert_same(model, reloaded, X)

        # An override whose architecture differs from the recipe is used as given;
        # stored weights that do not fit it are refused.
        different = eq.MLP(6, [8, 8], 3)
        with pytest.raises(ValueError, match="does not match the weights") as err:
            loader(path, embedding_model=different)
        assert "MLP" in str(err.value)
        assert len(str(err.value)) < 1000


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_pathlib_path_saves_and_loads(tmp_path, train, cls) -> None:
    model, X = train(BasicEmbeddingModel(6, 3))
    model.save(tmp_path / "m.eq")
    for loader in (cls.load, eq.load_equine_model):
        assert_same(model, loader(tmp_path / "m.eq"), X)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_supplied_architecture_that_cannot_embed_the_support_is_named(
    tmp_path, train, cls
) -> None:
    """An embedding_model whose weights fit the file but that raises on the file's
    support is refused naming embedding_model (and, for an EquineProtonet, the
    support's first class) and the repair, which loads."""

    class Broken(eq.MLP):
        def forward(self, x):
            raise RuntimeError("cannot embed")

    model, X = train(eq.MLP(6, [16], 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError) as err:
            loader(path, embedding_model=Broken(6, [16], 3))
        where = "class 0 of " if cls is eq.EquineProtonet else ""
        assert str(err.value) == (
            f"The embedding_model could not embed {where}the model file's support "
            "(RuntimeError: cannot embed); pass an embedding_model that embeds it, or "
            "none to rebuild the file's own."
        )
        assert_same(model, loader(path), X)


_THREE_DIMENSIONS = (
    r"model file's support \(ValueError: The embedding model outputs shape \(1, 1, 3\) "
    r"for the 1 example\(s\) of .*, not one row per example; .* pass an embedding_model "
)


@pytest.mark.parametrize(
    "train, change, message",
    [
        pytest.param(
            train_protonet,
            lambda out: out[:, :2],
            r"settings\['emb_out_dim'\] is not the 2 features its embedding model",
            id="protonet",
        ),
        pytest.param(
            train_gp,
            lambda out: out[:, :2],
            r"^The embedding_model could not embed the model file's support \(",
            id="gp",
        ),
        pytest.param(
            train_protonet,
            lambda out: out.unsqueeze(1),
            r"^The embedding_model could not embed class 0 of the " + _THREE_DIMENSIONS,
            id="protonet-3-d",
        ),
        pytest.param(
            train_gp,
            lambda out: out.unsqueeze(1),
            r"^The embedding_model could not embed the " + _THREE_DIMENSIONS,
            id="gp-3-d",
        ),
    ],
)
def test_a_supplied_architecture_of_another_width_is_refused(
    tmp_path, train, change, message
) -> None:
    """An embedding_model whose weights fit the file but that outputs fewer features
    than the saved model's, or an extra dimension, is refused."""

    class Changed(eq.MLP):
        def forward(self, x):
            return change(super().forward(x))

    model, _ = train(eq.MLP(6, [16], 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (type(model).load, eq.load_equine_model):
        with pytest.raises(ValueError, match=message):
            loader(path, embedding_model=Changed(6, [16], 3))


@pytest.mark.parametrize("device", ["cpu", "cpu:0"])
@pytest.mark.parametrize("train, cls", TRAINERS)
def test_load_onto_an_explicit_device_round_trips(tmp_path, train, cls, device) -> None:
    model, X = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (cls.load, eq.load_equine_model):
        reloaded = loader(path, device=device)
        assert isinstance(reloaded, cls)
        assert reloaded.device == device
        assert {p.device.type for p in reloaded.embedding_model.parameters()} == {"cpu"}
        assert_same(model, reloaded, X)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_requested_meta_device_is_refused(tmp_path, train, cls) -> None:
    """Every loader refuses an explicit device='meta' the same way, before the file is
    read.
    """
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(
            ValueError, match="The requested device is 'meta', which holds no data"
        ):
            loader(path, device="meta")


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.skipif(torch.cuda.is_available(), reason="cuda is available here")
def test_requested_unavailable_device_is_refused(tmp_path, train, cls) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(
            ValueError, match="The requested device .* is not available on this machine"
        ):
            loader(path, device="cuda")


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_requested_device_index_is_checked_against_the_device_count(
    tmp_path, monkeypatch, train, cls
) -> None:
    """A device ordinal at or above the device count is refused before the file is read.

    CUDA is faked (available, one device); the refusal comes before any CUDA call.
    """
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="names device index 7"):
            loader(path, device="cuda:7")
    with pytest.raises(ValueError, match="names device index 7"):
        equine.utils.load_checkpoint(path, map_location="cuda:7")


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() >= 8,
    reason="needs a machine with CUDA and fewer than 8 GPUs",
)
def test_requested_cuda_index_out_of_range_is_refused(tmp_path, train, cls) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="names device index 7"):
            loader(path, device="cuda:7")


@pytest.mark.accelerator
@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.skipif(not HAS_MPS, reason=MPS_STATUS)
def test_requested_mps_index_is_validated(tmp_path, train, cls) -> None:
    """MPS exposes one device: ``mps:0`` loads, ``mps:1`` is refused before the file is read."""
    model, X = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="names device index 1"):
            loader(path, device="mps:1")
        reloaded = loader(path, device="mps:0")
        assert reloaded.device == "mps:0"
        assert_predictions_close(model.predict(X[:8]), reloaded.predict(X[:8]))


def test_a_float64_protonet_loads_under_a_float32_default_with_the_same_bits(
    tmp_path,
) -> None:
    """A Protonet built, trained and saved under the float64 default loads under the
    float32 default with the saving model's covariances and predictions, bit for
    bit."""
    model = trained_protonet()
    path = str(tmp_path / "m.eq")
    with golden_dtype():
        x = separable_dataset()[1]
        model.save(path)
        expected = model.predict(x)
    loaded = eq.EquineProtonet.load(path)
    for name in ("covariance", "global_covariance"):
        assert torch.equal(getattr(loaded.model, name), getattr(model.model, name))
    output = loaded.predict(x)
    assert torch.equal(output.classes, expected.classes)
    assert torch.equal(output.ood_scores, expected.ood_scores)


@pytest.mark.accelerator
@pytest.mark.skipif(not HAS_MPS, reason=MPS_STATUS)
def test_float64_file_is_refused_clearly_on_mps(tmp_path) -> None:
    """On MPS, a file holding float64 tensors raises a ValueError naming the dtype."""
    model = trained_protonet()  # built and trained in float64 on the CPU
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (eq.EquineProtonet.load, eq.load_equine_model):
        with pytest.raises(
            ValueError, match="float64 tensor, which mps does not support"
        ):
            loader(path, device="mps")


@pytest.mark.accelerator
@pytest.mark.skipif(not HAS_MPS, reason=MPS_STATUS)
@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize("in_file", [False, True], ids=["argument", "file-settings"])
def test_a_float64_non_persistent_buffer_is_refused_clearly_on_mps(
    tmp_path, train, cls, in_file
) -> None:
    """On MPS, given as ``device=`` or by the file's settings, a file recording a
    float64 non-persistent embedding buffer raises a ValueError naming the buffer,
    its dtype, the device and ``device='cpu'``; with ``device='cpu'`` it loads with
    the float64 buffer and predicts as the saved model."""
    model, X = train(_CastBuffer())
    model.embedding_model.buffer = model.embedding_model.buffer.double()
    path = str(tmp_path / "m.eq")
    model.save(path)
    if in_file:
        checkpoint = _model_file.read(path)
        checkpoint["settings"]["device"] = "mps"
        _model_file.write(path, checkpoint)
    message = (
        r"^Model file holds the non-persistent embedding buffer 'buffer' as float64, "
        r"which mps does not support; load it with device='cpu'$"
    )
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match=message):
            loader(path, **({} if in_file else {"device": "mps"}))
        reloaded = loader(path, device="cpu")
        assert reloaded.embedding_model.buffer.dtype == torch.float64
        assert_same(model, reloaded, X)


_ACCELERATOR = next((d for d in available_devices() if d != "cpu"), None)


@pytest.mark.accelerator
@pytest.mark.skipif(
    _ACCELERATOR is None, reason=f"needs a CUDA or MPS device; {MPS_STATUS}"
)
def test_gp_saved_on_the_accelerator_loads_onto_cpu(tmp_path) -> None:
    model, X = train_gp(BasicEmbeddingModel(6, 3), device=_ACCELERATOR)
    path = str(tmp_path / "m.eq")
    model.save(path)
    expected = model.predict(X[:8])
    for loaded in (
        eq.EquineGP.load(path, device="cpu"),
        eq.load_equine_model(path, device="cpu"),
    ):
        assert loaded.device == "cpu"
        assert_on_device(loaded, "cpu")
        assert_predictions_close(expected, loaded.predict(X[:8]))


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_save_and_load_flags_are_keyword_only(tmp_path, train, cls) -> None:
    """The arguments after the path and device are keyword-only."""
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    with pytest.raises(TypeError):
        model.save(path, True)  # type: ignore[misc]
    model.save(path)
    # device is the one positional argument after the path on every loader;
    # a third positional hits the keyword-only flags.
    with pytest.raises(TypeError):
        cls.load(path, None, True)  # type: ignore[misc]
    with pytest.raises(TypeError):
        eq.load_equine_model(path, None, True)  # type: ignore[misc]
    # A positional True lands in the device slot: the device check before the
    # file is read refuses it on load_equine_model.
    with pytest.raises(ValueError, match="not a torch device name"):
        eq.load_equine_model(path, True)  # type: ignore[misc]


@pytest.mark.contracts
@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_positional_device_flag_is_refused_by_beartype(tmp_path, train, cls) -> None:
    """A positional ``True`` lands in the device slot of the class loaders, and
    beartype refuses it."""
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    with pytest.raises(BeartypeCallHintParamViolation):
        cls.load(path, True)  # type: ignore[misc]


# --- precision ---------------------------------------------------------------------


def _train_in_float64(cls, vis_support: bool = True):
    """A model built, trained and queried in float64."""
    dataset, X = _dataset()
    X = X.double()
    dataset = torch.utils.data.TensorDataset(X, dataset.tensors[1])
    if cls is eq.EquineProtonet:
        model = eq.EquineProtonet(BasicEmbeddingModel(6, 3).double(), 3)
        model.train_model(
            dataset,
            num_episodes=5,
            calib_frac=0.2,
            support_size=10,
            way=3,
            episode_size=30,
        )
    else:
        model = eq.EquineGP(
            BasicEmbeddingModel(6, 3), 3, 3, num_random_features=16
        ).double()
        model.train_model(
            dataset,
            torch.nn.CrossEntropyLoss(),
            torch.optim.SGD(model.parameters(), lr=0.001),
            num_epochs=1,
            batch_size=32,
            vis_support=vis_support,
        )
    return model, X


def _dtypes(module: torch.nn.Module) -> dict[str, torch.dtype]:
    return {name: tensor.dtype for name, tensor in module.state_dict().items()}


def _trained(cls, dtype, **kwargs):
    """A ``cls`` model built with ``kwargs``, cast to ``dtype`` as a whole and trained
    on ``overlapping_dataset`` in ``dtype``, and the inputs in ``dtype``."""
    torch.manual_seed(0)
    X, Y = overlapping_dataset(120, seed=0)
    X = X.to(dtype)
    dataset = torch.utils.data.TensorDataset(X, Y)
    if cls is eq.EquineProtonet:
        model = eq.EquineProtonet(BasicEmbeddingModel(6, 3), 3, **kwargs).to(dtype)
        model.train_model(
            dataset,
            num_episodes=5,
            calib_frac=0.2,
            support_size=10,
            way=3,
            episode_size=30,
        )
    else:
        model = eq.EquineGP(
            BasicEmbeddingModel(6, 3), 3, 3, num_random_features=16, **kwargs
        ).to(dtype)
        model.train_model(
            dataset,
            torch.nn.CrossEntropyLoss(),
            torch.optim.SGD(model.parameters(), lr=0.001),
            num_epochs=1,
            batch_size=32,
            vis_support=True,
        )
    return model, X


@pytest.mark.parametrize(
    "cls, kwargs",
    [(eq.EquineProtonet, {"use_temperature": True}), (eq.EquineGP, {})],
    ids=["protonet", "gp"],
)
def test_the_temperature_round_trips_in_its_dtype(tmp_path, cls, kwargs) -> None:
    """A float64 model's temperature loads as the same float64 tensor, and the loaded
    model reports the init_temperature it was built with."""
    model, X = _trained(cls, torch.float64, init_temperature=2.0, **kwargs)
    model.temperature.fill_(0.7543165962257562)
    expected = model.predict(X[:8])
    path = str(tmp_path / "m.eq")
    model.save(path)
    for reloaded in (cls.load(path), eq.load_equine_model(path)):
        assert reloaded.temperature.dtype == torch.float64
        assert torch.equal(reloaded.temperature, model.temperature)
        assert reloaded.init_temperature == 2.0
        output = reloaded.predict(X[:8])
        assert torch.equal(output.classes, expected.classes)
        assert torch.equal(output.ood_scores, expected.ood_scores)


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_a_half_temperature_in_a_file_loads_as_float32(tmp_path, train, cls, dtype):
    """A file whose temperature is float16 or bfloat16 loads its value as a float32
    temperature."""
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    stored = torch.full((1,), 1e-3, dtype=dtype)
    _rewrite(path, temperature=stored)
    for loaded in (cls.load(path), eq.load_equine_model(path)):
        assert loaded.temperature.dtype == torch.float32
        assert torch.equal(loaded.temperature, stored.float())


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_file_temperature_that_save_does_not_write_is_refused(
    tmp_path, train, cls
) -> None:
    """A temperature that is missing, not a floating-point tensor of shape (1,), not
    finite, or not above 0, and an init_temperature that is not a finite number above
    0, are refused, naming the repair; a file whose init_temperature and temperature
    are 5e-4, below the constructor's floor, loads, saves and loads again."""
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    tensor = "a tensor of dtype float32"
    for value, held in [
        ("0.5", "'0.5'"),
        (0.5, "a float"),
        (torch.ones(1, dtype=torch.int64), r"a tensor of dtype int64 and shape \(1,\)"),
        (torch.ones(1, 1), rf"{tensor} and shape \(1, 1\)"),
        (torch.tensor(1.0), rf"{tensor} and shape \(\)"),
        (torch.full((1,), float("nan")), f"{tensor} holding nan"),
        (torch.full((1,), float("inf")), f"{tensor} holding inf"),
        (torch.zeros(1), f"{tensor} holding 0.0"),
        (torch.full((1,), -1.0), f"{tensor} holding -1.0"),
        (..., "missing"),
    ]:
        _rewrite(path, temperature=value)
        for loader in (cls.load, eq.load_equine_model):
            with pytest.raises(
                ValueError,
                match=rf"Model file's temperature must be .* but it is {held}.*Save the "
                "model again",
            ):
                loader(path)
    model.save(path)
    stored = _model_file.read(path)["settings"]
    for value, refusal in [
        (
            float("nan"),
            "init_temperature must be a finite number above 0, but it is nan",
        ),
        (-1.0, "init_temperature must be a finite number above 0, but it is -1.0"),
        (0.0, "init_temperature must be a finite number above 0, but it is 0.0"),
        (True, r"settings\['init_temperature'\] must be a number; got a bool"),
        ("1.0", r"settings\['init_temperature'\] must be a number; got '1.0'"),
    ]:
        _rewrite(path, settings={**stored, "init_temperature": value})
        for loader in (cls.load, eq.load_equine_model):
            with pytest.raises(ValueError, match=f"^Model file's {refusal}"):
                loader(path)
    model.save(path)
    settings = {**_model_file.read(path)["settings"], "init_temperature": 5e-4}
    _rewrite(path, settings=settings, temperature=torch.full((1,), 5e-4))
    for _ in range(2):
        loaded = eq.load_equine_model(path)
        assert loaded.init_temperature == 5e-4
        assert torch.equal(loaded.temperature, torch.full((1,), 5e-4))
        loaded.save(path)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_file_descriptor_given_as_the_path_is_refused_unread(
    tmp_path, train, cls
) -> None:
    """save, the class's load, load_equine_model and load_checkpoint refuse a file
    descriptor given as the path, naming the argument (beartype refuses it first for
    save and load while contracts are on), and leave the descriptor open, unread and
    the file unchanged; the path as a str loads."""
    model, X = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    content = open(path, "rb").read()
    typed = BeartypeCallHintParamViolation if __debug__ else ValueError
    fd = os.open(path, os.O_RDWR)
    try:
        for call, name, error in [
            (lambda: model.save(fd), "path", typed),
            (lambda: cls.load(fd), "path", typed),
            (lambda: eq.load_equine_model(fd), "model_path", ValueError),
            (lambda: eq.utils.load_checkpoint(fd), "path", ValueError),
        ]:
            repair = f"^{name} must be the path of the model file, a str or os.PathLike"
            with pytest.raises(error, match=repair if error is ValueError else name):
                call()
            assert os.lseek(fd, 0, os.SEEK_CUR) == 0
        assert open(path, "rb").read() == content
    finally:
        os.close(fd)
    assert_same(model, eq.load_equine_model(path), X)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_save_refuses_a_temperature_load_refuses(tmp_path, train, cls) -> None:
    """A model whose temperature is 0, -1 or NaN, or whose init_temperature is set
    to -1, is refused by save, naming the repair, and nothing is written; given the
    temperature the repair names, it saves."""
    path = tmp_path / "m.eq"
    for temperature in (0.0, -1.0, float("nan")):
        refused, _ = train(BasicEmbeddingModel(6, 3))
        refused.temperature.fill_(temperature)
        with pytest.raises(
            ValueError,
            match=r"Cannot save: the model's temperature must be .* holding "
            rf"{refused.temperature.item()}; assign a temperature of at least 0\.001, "
            r"such as model\.temperature = torch\.ones\(1, device=model\.device\), "
            r"then save\.$",
        ):
            refused.save(str(path))
        assert list(tmp_path.iterdir()) == []
    model, _ = train(BasicEmbeddingModel(6, 3))
    model.init_temperature = -1.0
    with pytest.raises(
        ValueError,
        match=r"^Cannot save: the model's init_temperature must be a finite number "
        r"above 0, but it is -1.0; build the model with an init_temperature of at "
        r"least 0.001, then save\.$",
    ):
        model.save(str(path))
    assert list(tmp_path.iterdir()) == []
    refused.temperature = torch.ones(1, device=refused.device)
    refused.save(str(path))
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "predict_first", [False, True], ids=["saved-after-training", "saved-after-predict"]
)
def test_the_first_predict_after_load_does_not_invert_the_precision(
    tmp_path, monkeypatch, dtype, predict_first
) -> None:
    """An EquineGP's file holds its covariance in float32; neither loading the model
    nor its first predict inverts the precision matrix, and the loaded model's
    temperature, Laplace tensors, covariance and predictions equal the saving model's
    after a predict, bit for bit. save leaves the model's covariance and
    recompute_covariance as they were."""
    model, X = _trained(eq.EquineGP, dtype)
    if predict_first:
        model.predict(X[:8])
    assert model.model.recompute_covariance is not predict_first
    covariance = model.model.covariance.clone()
    path = str(tmp_path / "m.eq")
    model.save(path)
    assert model.model.recompute_covariance is not predict_first
    assert torch.equal(model.model.covariance, covariance)
    stored = _model_file.read(path)["laplace_model_save"]["covariance"]
    assert stored.dtype == torch.float32
    inversions = []
    inverse = equine.equine_gp._inverse_via_cholesky
    monkeypatch.setattr(
        equine.equine_gp,
        "_inverse_via_cholesky",
        lambda a: inversions.append(a) or inverse(a),
    )
    loaded = [loader(path) for loader in (eq.EquineGP.load, eq.load_equine_model)]
    outputs = [reloaded.predict(X[:8]) for reloaded in loaded]
    assert inversions == []
    monkeypatch.undo()
    expected = model.predict(X[:8])
    assert expected.classes.dtype == dtype
    for reloaded, output in zip(loaded, outputs):
        assert torch.equal(reloaded.temperature, model.temperature)
        assert _dtypes(reloaded.model) == _dtypes(model.model)
        assert torch.equal(reloaded.model.covariance, model.model.covariance)
        assert torch.equal(output.classes, expected.classes)
        assert torch.equal(output.ood_scores, expected.ood_scores)


@pytest.mark.parametrize(
    "start, casts",
    [
        (torch.float32, [torch.bfloat16]),
        (torch.float64, [torch.float32]),
        (torch.float32, [torch.bfloat16, torch.float32]),
    ],
)
def test_a_gp_cast_after_a_predict_round_trips(tmp_path, start, casts) -> None:
    """An EquineGP cast to a narrower dtype after a predict saves the covariance its
    buffer was cast from (after a cast back up, the buffer itself), and the loaded
    model's covariance and predictions equal the cast model's, bit for bit."""
    model, X = _trained(eq.EquineGP, start)
    model.predict(X[:8])
    for dtype in casts:
        model.to(dtype)
    expected = model.predict(X[:8].to(casts[-1]))
    path = str(tmp_path / "m.eq")
    model.save(path)
    assert _model_file.read(path)["laplace_model_save"]["covariance"].dtype == start
    for reloaded in (eq.EquineGP.load(path), eq.load_equine_model(path)):
        assert torch.equal(reloaded.model.covariance, model.model.covariance)
        output = reloaded.predict(X[:8].to(casts[-1]))
        assert torch.equal(output.classes, expected.classes)
        assert torch.equal(output.ood_scores, expected.ood_scores)


_NOT_INVERTED = "the precision matrix cannot be inverted"
_NOT_STORED = "the covariance to store is not a finite, symmetric, positive-definite"


@pytest.mark.parametrize(
    "broken, clause",
    [
        pytest.param("nan", _NOT_INVERTED, id="nan"),
        pytest.param(
            "not-positive-definite", _NOT_INVERTED, id="not-positive-definite"
        ),
        pytest.param("inverse", _NOT_STORED, id="inverse"),
        pytest.param("covariance", _NOT_STORED, id="covariance"),
    ],
)
def test_save_refuses_an_unusable_covariance(
    tmp_path, monkeypatch, broken, clause
) -> None:
    """A precision matrix that cannot be inverted, with the covariance to be
    recomputed, or a covariance to store that is not a finite, symmetric,
    positive-definite matrix (computed from the precision, or the model's after a
    predict), makes save raise LinAlgError naming it and the repair, and nothing is
    written; after the repair, training the model again, save writes a file whose
    loaded model predicts as the saved one."""
    model, X = train_gp(BasicEmbeddingModel(6, 3))
    if broken == "inverse":
        monkeypatch.setattr(
            equine.equine_gp, "_covariance_from", lambda p: -torch.eye(len(p))
        )
    elif broken == "covariance":
        model.predict(X[:8])
        model.model.covariance.fill_(float("nan"))
    else:
        model.model.precision.fill_(float("nan") if broken == "nan" else -1.0)
    path = tmp_path / "m.eq"
    with pytest.raises(
        torch.linalg.LinAlgError,
        match=f"{clause}.*; train the model again with train_model, then save",
    ):
        model.save(str(path))
    assert list(tmp_path.iterdir()) == []
    monkeypatch.undo()
    dataset, _ = _dataset()
    model.train_model(
        dataset,
        torch.nn.CrossEntropyLoss(),
        torch.optim.SGD(model.parameters(), lr=0.001),
        num_epochs=1,
        batch_size=32,
        vis_support=True,
    )
    model.save(str(path))
    assert_same(model, eq.EquineGP.load(str(path)), X)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a_half_gp_keeps_a_float32_covariance_through_save_and_load(
    tmp_path, dtype
) -> None:
    """A bfloat16 or float16 EquineGP whose covariance, rounded to its dtype, would
    have a negative eigenvalue (its precision has four eigenvalues of 1e6 and twelve
    of 1) holds it in float32, where it has a Cholesky factor, saves it and loads
    with it."""
    model, X = _trained(eq.EquineGP, dtype)
    torch.manual_seed(0)
    basis, _ = torch.linalg.qr(torch.randn(16, 4))
    model.model.precision = torch.eye(16) + 1e6 * basis @ basis.T
    model.model.recompute_covariance = True
    model.predict(X[:8])
    covariance = model.model.covariance
    assert covariance.dtype == torch.float32
    assert int(torch.linalg.cholesky_ex(covariance).info) == 0
    assert int(torch.linalg.cholesky_ex(covariance.to(dtype).float()).info) != 0
    path = str(tmp_path / "m.eq")
    model.save(path)
    for reloaded in (eq.EquineGP.load(path), eq.load_equine_model(path)):
        assert torch.equal(reloaded.model.covariance, covariance)


def test_a_file_covariance_that_save_does_not_write_is_refused(tmp_path) -> None:
    """A Laplace covariance that holds NaN, is not symmetric, is negative definite or
    has one eigenvalue of -1e-5 is refused, naming the repair."""
    model, _ = train_gp(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    covariance = _model_file.read(path)["laplace_model_save"]["covariance"]
    asymmetric = covariance.clone()
    asymmetric[0, 1] += 1e-3
    smallest = torch.linalg.eigvalsh(covariance)[0]
    indefinite = covariance - (smallest + 1e-5) * torch.eye(len(covariance))
    nan = torch.full_like(covariance, float("nan"))
    for bad in (nan, asymmetric, -covariance, indefinite):
        checkpoint = _model_file.read(path)
        checkpoint["laplace_model_save"]["covariance"] = bad
        bad_path = str(tmp_path / "bad.eq")
        _model_file.write(bad_path, checkpoint)
        for loader in (eq.EquineGP.load, eq.load_equine_model):
            with pytest.raises(
                ValueError, match=r"'covariance'\] is not a finite, symmetric, .* again"
            ):
                loader(bad_path)


@pytest.mark.parametrize(
    "cls, vis_support",
    [(eq.EquineProtonet, True), (eq.EquineGP, True), (eq.EquineGP, False)],
    ids=["protonet", "gp", "gp-no-support"],
)
def test_supplied_embedding_takes_the_files_precision(
    tmp_path, cls, vis_support
) -> None:
    """A module in the default dtype passed as embedding_model= ends up at the
    stored precision, like one rebuilt from the recipe."""
    model, X = _train_in_float64(cls, vis_support)
    expected = model.predict(X[:8])
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (cls.load, eq.load_equine_model):
        fresh = BasicEmbeddingModel(6, 3)
        reloaded = loader(path, embedding_model=fresh)
        assert reloaded.embedding_model is fresh
        assert _dtypes(reloaded.model) == _dtypes(model.model)
        output = reloaded.predict(X[:8])
        assert torch.equal(output.classes, expected.classes)
        assert torch.equal(output.ood_scores, expected.ood_scores)


@pytest.mark.accelerator
@pytest.mark.skipif(
    _ACCELERATOR is None, reason=f"needs a CUDA or MPS device; {MPS_STATUS}"
)
@pytest.mark.parametrize(
    "cls", [eq.EquineProtonet, eq.EquineGP], ids=["protonet", "gp"]
)
def test_supplied_embedding_from_an_accelerator_loads_a_float64_file(
    tmp_path, cls
) -> None:
    """The stored dtypes are adopted on the CPU, so a module passed from a device
    without float64 still loads a float64 file saved on the CPU."""
    model, X = _train_in_float64(cls, True)
    expected = model.predict(X[:8])
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (cls.load, eq.load_equine_model):
        fresh = BasicEmbeddingModel(6, 3).to(_ACCELERATOR)
        reloaded = loader(path, embedding_model=fresh)
        devices = {
            t.device.type for t in reloaded.embedding_model.state_dict().values()
        }
        assert devices == {"cpu"}
        output = reloaded.predict(X[:8])
        assert torch.equal(output.classes, expected.classes)
        assert torch.equal(output.ood_scores, expected.ood_scores)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_embedding_with_mixed_precision_round_trips(tmp_path, train, cls) -> None:
    @eq.embedding_architecture("equine.tests.mixed_precision")
    class MixedPrecision(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.first = torch.nn.Linear(d, 8)
            self.second = torch.nn.Linear(8, 3)

        def forward(self, x):
            hidden = self.first(x.to(self.first.weight.dtype))
            return self.second(hidden.to(self.second.weight.dtype))

    embedding = MixedPrecision()
    embedding.first.double()
    model, X = train(embedding)
    path = str(tmp_path / "m.eq")
    model.save(path)
    reloaded = cls.load(path)
    assert reloaded.embedding_model.first.weight.dtype == torch.float64
    assert reloaded.embedding_model.second.weight.dtype == torch.float32
    assert_same(model, reloaded, X)


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize(
    "device",
    [
        pytest.param(device, marks=[] if device == "cpu" else [pytest.mark.accelerator])
        for device in available_devices()
    ],
)
def test_embedding_with_complex_tensors_round_trips(
    tmp_path, train, cls, device
) -> None:
    """Complex weights, a transposed complex buffer (complex128 on the CPU) and
    complex extra state load back bit for bit, and the model predicts the same."""

    @eq.embedding_architecture("equine.tests.complex_tensors")
    class ComplexTensors(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(d, 3, dtype=torch.complex64)
            phase = torch.polar(torch.ones(3, 3), torch.arange(9.0).reshape(3, 3))
            self.register_buffer("phase", phase.t())
            self.restored: Any = None

        def forward(self, x):
            hidden = self.lin(x.to(torch.complex64))
            return (hidden @ self.phase.to(torch.complex64)).abs()

        def get_extra_state(self):
            return {"history": [self.phase.conj(), self.phase[:0]]}

        def set_extra_state(self, state) -> None:
            self.restored = state

    embedding = ComplexTensors()
    if device == "cpu":
        embedding.phase = embedding.phase.to(torch.complex128)
    model, X = train(embedding, device=device)
    expected = model.predict(X[:8])
    path = str(tmp_path / "m.eq")
    model.save(path)
    old = model.embedding_model
    for reloaded in (cls.load(path, device), eq.load_equine_model(path, device)):
        new = reloaded.embedding_model
        for a, b in [
            (old.lin.weight, new.lin.weight),
            (old.lin.bias, new.lin.bias),
            (old.phase, new.phase),
            (old.phase.conj(), new.restored["history"][0]),
            (old.phase[:0], new.restored["history"][1]),
        ]:
            assert a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
        actual = reloaded.predict(X[:8])
        assert torch.equal(actual.classes, expected.classes)
        assert torch.equal(actual.ood_scores, expected.ood_scores)


@pytest.mark.parametrize(
    "train, cls, key, name",
    [
        (*_P, "embedding_state_dict", "linear_relu_stack.0.weight"),
        (*_G, "embedding_state_dict", "linear_relu_stack.0.weight"),
        (*_G, "laplace_model_save", "precision"),
        (*_G, "laplace_model_save", "seen_data"),
    ],
    ids=["protonet-embedding", "gp-embedding", "gp-head", "gp-count"],
)
def test_weights_of_another_dtype_kind_are_refused(
    tmp_path, train, cls, key, name
) -> None:
    """Floating-point weights must not load into an integer tensor, or the reverse."""
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    stored = ckpt[key][name]
    ckpt[key][name] = stored.long() if stored.is_floating_point() else stored.double()
    _model_file.write(path, ckpt)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="in the file but") as err:
            loader(path)
        assert repr(name) in str(err.value)
        assert len(str(err.value)) < 1000
        if key == "embedding_state_dict":
            with pytest.raises(ValueError, match="in the file but") as err:
                loader(path, embedding_model=BasicEmbeddingModel(6, 3))
            assert "supplied embedding_model" in str(err.value)
            assert repr(name) in str(err.value)


# --- TorchScript -----------------------------------------------------------------


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_unregistered_embedding_is_refused(tmp_path, train, cls) -> None:
    model, _ = train(UnregisteredNet())
    with pytest.raises(ValueError) as err:
        model.save(str(tmp_path / "m.eq"))
    message = str(err.value)
    assert "UnregisteredNet" in message
    assert "embedding_architecture" in message
    assert "TorchScript" not in message and "allow_executable" not in message


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize("edit", ["archive", "flag", "archive-beside-recipe"])
def test_file_with_torchscript_is_refused_without_running_it(
    tmp_path, monkeypatch, capsys, train, cls, edit
) -> None:
    from equine.upgrade import main, upgrade_model_file

    model, X = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    archive = archive_tensor(BasicEmbeddingModel(6, 3))
    if edit == "archive":
        _rewrite(
            path,
            embedding_recipe=...,
            embedding_state_dict=...,
            embed_jit_save=archive,
        )
    elif edit == "flag":
        _rewrite(path, contains_executable=True)
    else:
        _rewrite(path, embed_jit_save=archive)
    calls = []
    monkeypatch.setattr(torch.jit, "load", lambda *args, **kwargs: calls.append(args))
    message = (
        f"'{path}' is a format-4 model file holding a TorchScript embedding "
        "(embed_jit_save, or contains_executable set to true), which save() never "
        "writes and EQUINE does not load; the file was not written by save() or was "
        "changed after. Save the model again with save() from the code that built "
        "it, or upgrade the original EQUINE 0.1.x file again with "
        "`python -m equine.upgrade`."
    )
    embedding = BasicEmbeddingModel(6, 3)
    for read in (
        equine.utils.load_checkpoint,
        cls.load,
        eq.load_equine_model,
        lambda p: cls.load(p, embedding_model=embedding),
        lambda p: eq.load_equine_model(p, embedding_model=embedding),
        lambda p: upgrade_model_file(p, embedding),
    ):
        with pytest.raises(ValueError) as err:
            read(path)
        assert str(err.value) == message
    capsys.readouterr()
    assert main([path]) == 1
    assert capsys.readouterr().err == f"error: {message}\n"
    assert calls == []
    model.save(path)
    assert_same(model, cls.load(path), X)


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize("defect", ["no-support", "bad-weights", "no-model-type"])
def test_torchscript_is_reported_before_other_problems(
    tmp_path, train, cls, defect
) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    if defect == "no-support":
        _rewrite(path, contains_executable=True, support=...)
    elif defect == "bad-weights":
        _rewrite(path, contains_executable=True, embedding_state_dict={"w": 1})
    else:
        _rewrite(path, contains_executable=True, train_summary={"modelType": 3})
    for load in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="holding a TorchScript embedding"):
            load(path)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_flag_set_to_false_is_accepted(tmp_path, train, cls) -> None:
    model, X = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, contains_executable=False)
    assert_same(model, cls.load(path), X)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_removed_keywords_raise_type_error(tmp_path, train, cls) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    with pytest.raises(TypeError):
        model.save(path, allow_executable=True)  # type: ignore[call-arg]
    model.save(path)
    with pytest.raises(TypeError):
        cls.load(path, trust_executable=True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        eq.load_equine_model(path, trust_executable=True)  # type: ignore[call-arg]


# --- recipe / weights consistency ----------------------------------------------------


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_recipe_that_disagrees_with_weights_is_refused_before_allocation(
    tmp_path, train, cls, recipe_builds
) -> None:
    """A tampered recipe describing a huge network must fail on the meta device,
    before any real tensor is allocated."""
    model, _ = train(eq.MLP(6, [16], 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    ckpt["embedding_recipe"]["kwargs"]["hidden_sizes"] = [10**6]  # ~10M params if built
    _model_file.write(path, ckpt)

    recipe_builds.clear()  # save() checks its recipe on the meta device too
    with pytest.raises(ValueError, match="does not match the weights"):
        cls.load(path)
    assert recipe_builds == [{"meta"}], (
        f"recipe built off the meta device: {recipe_builds}"
    )


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_recipe_without_weights_is_refused(tmp_path, train, cls) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, embedding_state_dict=...)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="does not match the weights"):
            loader(path)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_malformed_state_dict_is_refused(tmp_path, train, cls) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    key = next(iter(model.embedding_model.state_dict()))
    for bad in ([1, 2], torch.zeros(3), {key: 1}, {0: torch.zeros(1)}):
        _rewrite(path, embedding_state_dict=bad)
        for load in (
            cls.load,
            eq.load_equine_model,
            lambda p: cls.load(p, embedding_model=BasicEmbeddingModel(6, 3)),
        ):
            with pytest.raises(ValueError, match="embedding_state_dict is malformed"):
                load(path)


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize("override", [False, True], ids=["recipe", "override"])
def test_mismatch_errors_stay_bounded(tmp_path, train, cls, override) -> None:
    """A file-supplied parameter name of any length yields a short error."""
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    state_dict = dict(model.embedding_model.state_dict())
    state_dict["A" * 1_000_000] = torch.zeros(1)
    _rewrite(path, embedding_state_dict=state_dict)
    kwargs: dict[str, Any] = (
        {"embedding_model": BasicEmbeddingModel(6, 3)} if override else {}
    )
    with pytest.raises(ValueError, match="does not match the weights") as err:
        cls.load(path, **kwargs)
    assert "1 parameter(s) differ" in str(err.value)
    assert len(str(err.value)) < 1000


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_override_with_no_weights_in_file_is_refused(tmp_path, train, cls) -> None:
    """An override must not silently hand back its own untrained weights."""
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, embedding_recipe=..., embedding_state_dict=...)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="contains no embedding weights"):
            loader(path, embedding_model=BasicEmbeddingModel(6, 3))


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_file_without_a_recipe_is_refused(tmp_path, train, cls) -> None:
    """Without an override there is nothing to rebuild the embedding from."""
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, embedding_recipe=..., embedding_state_dict=...)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="no embedding model \\(no recipe\\)"):
            loader(path)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_weights_that_fail_to_load_raise_value_error(tmp_path, train, cls) -> None:
    """Failures inside load_state_dict (here: bad extra state) surface as ValueError."""

    @eq.embedding_architecture("equine.tests.extra_state")
    class WithExtraState(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(d, 3)
            self.version = 1

        def get_extra_state(self):
            return {"version": self.version}

        def set_extra_state(self, state) -> None:
            self.version = int(state["version"])

        def forward(self, x):
            return self.lin(x)

    model, X = train(WithExtraState())
    path = str(tmp_path / "m.eq")
    model.save(path)
    assert_same(model, cls.load(path), X)  # extra state round-trips

    state_dict = dict(model.embedding_model.state_dict())
    state_dict["_extra_state"] = "not a dict"
    _rewrite(path, embedding_state_dict=state_dict)
    with pytest.raises(ValueError, match="Could not load the embedding weights"):
        cls.load(path)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_tied_weights_round_trip(tmp_path, train, cls) -> None:
    """Tied parameters load as one parameter."""

    @eq.embedding_architecture("equine.tests.tied")
    class Tied(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.a = torch.nn.Linear(d, d)
            self.b = torch.nn.Linear(d, d)
            self.b.weight = self.a.weight

        def forward(self, x):
            return self.b(torch.relu(self.a(x)))[:, :3]

    model, X = train(Tied())
    path = str(tmp_path / "m.eq")
    model.save(path)
    reloaded = cls.load(path)
    assert reloaded.embedding_model.a.weight is reloaded.embedding_model.b.weight
    assert_same(model, reloaded, X)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_constructor_that_mutates_its_arguments_round_trips(
    tmp_path, train, cls
) -> None:
    """save() rebuilds the recipe to check it; a constructor that edits a list
    argument in place must not corrupt the recipe that is then written."""

    @eq.embedding_architecture("equine.tests.mutates_arguments")
    class MutatesArguments(torch.nn.Module):
        def __init__(self, in_features: int, hidden: list) -> None:
            super().__init__()
            hidden.insert(0, in_features)  # in place: the caller's list changes
            self.layers = torch.nn.Sequential(
                *(torch.nn.Linear(a, b) for a, b in zip(hidden, hidden[1:]))
            )

        def forward(self, x):
            return self.layers(x)

    model, X = train(MutatesArguments(6, [8, 3]))
    path = str(tmp_path / "m.eq")
    model.save(path)
    stored = _model_file.read(path)["embedding_recipe"]
    assert stored == {
        "builder": "equine.tests.mutates_arguments",
        "kwargs": {"in_features": 6, "hidden": [8, 3]},
    }
    for loader in (cls.load, eq.load_equine_model):
        assert_same(model, loader(path), X)


# --- storage tricks ------------------------------------------------------------------


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_non_zip_file_is_refused_before_any_build(
    tmp_path, train, cls, recipe_builds
) -> None:
    """A file in torch's pre-1.6 (non-zip) format is refused before any build."""
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    torch.save(_model_file.read(path), path, _use_new_zipfile_serialization=False)
    recipe_builds.clear()  # save() checks its recipe on the meta device too
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="python -m equine.upgrade"):
            loader(path)
    assert recipe_builds == []


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_loaded_model_does_not_depend_on_its_file(tmp_path, train, cls) -> None:
    model, X = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    reloaded = cls.load(path)
    # No loaded tensor is backed by the mapped file: every storage is resizable.
    stored = [*reloaded.get_support().values(), *reloaded.state_dict().values()]
    assert all(tensor.untyped_storage().resizable() for tensor in stored)
    os.truncate(path, 0)
    assert_same(model, reloaded, X)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_recipe_that_allocates_off_meta_is_not_built_for_real(
    tmp_path, train, cls, recipe_builds
) -> None:
    """save() refuses such a module; a crafted file naming it is refused at load
    after the meta build, before the real one."""
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    defective = _embedding_with_defect("explicit_device")
    _rewrite(
        path,
        embedding_recipe=eq.embedding_recipe(defective),
        embedding_state_dict=defective.state_dict(),
    )
    recipe_builds.clear()
    with pytest.raises(ValueError, match="off the meta device"):
        cls.load(path)
    assert recipe_builds == [{"meta"}], recipe_builds


def _with_options(options: Any) -> torch.nn.Module:
    """A registered embedding with a plain constructor argument it ignores."""

    @eq.embedding_architecture("equine.tests.with_options")
    class WithOptions(torch.nn.Module):
        def __init__(self, d: int = 6, options: Any = None) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(d, 3)

        def forward(self, x):
            return self.lin(x)

    return WithOptions(options=options)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_recipe_that_shares_containers_is_refused_at_save_quickly(
    tmp_path, train, cls
) -> None:
    """Each level holds the level below twice: a recipe whose 2**25 paths the file
    would hold one by one is refused at save, and no file is created."""
    options: Any = [1]
    for _ in range(24):
        options = [options, options]
    model, _ = train(_with_options(options))
    path = str(tmp_path / "m.eq")
    flat = list(range(2**18))
    with gc_paused():
        start = time.process_time()
        _model_file.encode(
            {"equine_format_version": _model_file.EQUINE_FORMAT_VERSION, "x": flat}
        )
        flat_time = time.process_time() - start
        start = time.process_time()
        with pytest.raises(
            ValueError,
            match=r"^Cannot save: the model's settings, recipe, feature and label names "
            r"and train summary need "
            rf"more than {_model_file.MAX_JSON_BYTES} bytes of JSON; store less",
        ):
            model.save(path)
        elapsed = time.process_time() - start
    assert elapsed < flat_time
    assert not os.path.exists(path)


# --- support storage ------------------------------------------------------------------


def test_protonet_saves_only_the_support_rows(tmp_path) -> None:
    """The saved file holds only the support rows, not the training rows they were
    drawn from."""
    torch.manual_seed(0)
    X = torch.rand(3000, 6)
    Y = torch.tensor([0] * 1000 + [1] * 1000 + [2] * 1000)
    model = eq.EquineProtonet(BasicEmbeddingModel(6, 3), 3)
    model.train_model(
        torch.utils.data.TensorDataset(X, Y),
        num_episodes=2,
        calib_frac=0.2,
        support_size=10,
        way=3,
        episode_size=30,
    )
    path = str(tmp_path / "m.eq")
    model.save(path)

    ckpt = _model_file.read(path)
    stored = list(ckpt["support"].values())
    stored += [kde["dataset"] for kde in ckpt["outlier_kde"].values()]
    for tensor in stored:
        assert (
            tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
        )
    assert all(tuple(t.shape) == (10, 6) for t in ckpt["support"].values())
    assert os.path.getsize(path) < X.numel() * X.element_size() / 2


def test_gp_saves_only_the_support_rows(tmp_path) -> None:
    """A support set by hand from slices of the training rows is saved as copies of
    the slices: the file holds only the support rows."""
    torch.manual_seed(0)
    X = torch.rand(3000, 6)
    Y = torch.tensor([0] * 1000 + [1] * 1000 + [2] * 1000)
    model = eq.EquineGP(BasicEmbeddingModel(6, 3), 3, 3, num_random_features=16)
    model.train_model(
        torch.utils.data.TensorDataset(X, Y),
        torch.nn.CrossEntropyLoss(),
        torch.optim.SGD(model.parameters(), lr=0.001),
        num_epochs=1,
        batch_size=500,
    )
    model.support = OrderedDict(
        (label, X[1000 * label : 1000 * label + 10]) for label in range(3)
    )
    in_memory = list(model.support.values())
    assert any(
        t.untyped_storage().nbytes() > t.numel() * t.element_size() for t in in_memory
    ), "support is no longer a view; this test would pass vacuously"
    path = str(tmp_path / "m.eq")
    model.save(path)

    ckpt = _model_file.read(path)
    for tensor in ckpt["support"].values():
        assert (
            tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
        )
    assert all(tuple(t.shape) == (10, 6) for t in ckpt["support"].values())
    assert os.path.getsize(path) < X.numel() * X.element_size() / 2


def test_support_slices_of_one_tensor_round_trip(tmp_path) -> None:
    """Support set by hand from slices of one tensor is saved label by label."""
    model, X = train_protonet(BasicEmbeddingModel(6, 3))
    base = X[:30].clone()
    model.model.update_support(
        OrderedDict((label, base[10 * label : 10 * (label + 1)]) for label in range(3))
    )
    path = str(tmp_path / "m.eq")
    model.save(path)
    assert_same(model, eq.EquineProtonet.load(path), X)


# --- changes after the fit ------------------------------------------------------------


@eq.embedding_architecture("equine.tests.gained_and_scaled")
class _Scaled(torch.nn.Linear):
    """A linear layer whose output is scaled by a buffer and by its extra state."""

    def __init__(self) -> None:
        super().__init__(6, 3)
        self.register_buffer("gain", torch.ones(3))
        self.scale = 1.0

    def forward(self, x):
        return super().forward(x) * self.gain * self.scale

    def get_extra_state(self) -> dict[str, float]:
        return {"scale": self.scale}

    def set_extra_state(self, state: dict[str, float]) -> None:
        self.scale = state["scale"]


def _edit_weight(model: eq.EquineProtonet) -> None:
    model.embedding_model.weight.data[0, 0] += 0.5


def _add_to_support(value: float) -> Callable[[eq.EquineProtonet], None]:
    return lambda model: next(iter(model.get_support().values()))[0].add_(value)


def _refit_in_training_mode(model: eq.EquineProtonet) -> None:
    model.model.train()
    model.model.update_support(model.model.support)
    model.model.eval()


_CHANGES = {
    "weight": _edit_weight,
    "buffer": lambda model: model.embedding_model.gain.add_(0.5),
    "extra-state": lambda model: setattr(model.embedding_model, "scale", 1.5),
    "support": _add_to_support(1.0),
    "nan-support": _add_to_support(float("nan")),
    "refit-in-training-mode": _refit_in_training_mode,
    "half": lambda model: model.half(),
    "bfloat16": lambda model: model.bfloat16(),
    "float": lambda model: model.float(),
    "double": lambda model: model.double(),
    "inner-half": lambda model: model.model.half(),
    "embedding-half": lambda model: model.embedding_model.half(),
    "head-double": lambda model: model.model.model_head.double(),
}


@hypothesis.given(
    changes=st.lists(st.sampled_from(list(_CHANGES)), max_size=4),
    pred_cov_type=st.sampled_from(list(eq.CovType)),
    supplied=st.booleans(),
)
@hypothesis.example(["refit-in-training-mode"], eq.CovType.FULL, False)
@settings(deadline=None, max_examples=60)
def test_a_loaded_protonet_predicts_the_bits_of_the_saved_one(
    changes, pred_cov_type, supplied
) -> None:
    """Whatever was changed or cast after the fit, the loaded Protonet predicts the
    bits, in the dtype, that the saved one predicts, or refuses with its message, and
    so does a model loaded from the loaded one's file."""

    def predicted(model: eq.EquineProtonet) -> list[Any]:
        try:
            out = model.predict(x)
        except ValueError as err:
            return [str(err)]
        return [out.classes, out.ood_scores, out.embeddings]

    torch.manual_seed(0)
    dataset, x = _dataset()
    model = eq.EquineProtonet(_Scaled(), 3, pred_cov_type=pred_cov_type)
    model.update_support(*dataset[:], calib_frac=0.2)
    for change in changes:
        _CHANGES[change](model)
    expected = predicted(model)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "m.eq")
        for _ in range(2):
            model.save(path)
            given = {"embedding_model": _Scaled()} if supplied else {}
            model = eq.EquineProtonet.load(path, **given)
            for a, b in zip(predicted(model), expected, strict=True):
                if isinstance(b, str):
                    assert a == b
                else:
                    assert a.dtype == b.dtype and torch.equal(a, b)


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(lambda fit: [], id="list"),
        pytest.param(lambda fit: {**fit, "more": fit["prototypes"]}, id="more"),
        pytest.param(lambda fit: {"prototypes": fit["prototypes"]}, id="fewer"),
        pytest.param(lambda fit: {**fit, "covariance": 1.0}, id="number"),
        pytest.param(
            lambda fit: {**fit, "prototypes": fit["prototypes"][:2]}, id="classes"
        ),
        pytest.param(
            lambda fit: {**fit, "global_mean": fit["global_mean"].long()}, id="integers"
        ),
        pytest.param(
            lambda fit: {**fit, "covariance": fit["covariance"][:, :2]}, id="width"
        ),
        pytest.param(
            lambda fit: {**fit, "covariance": fit["covariance"].diag_embed()}, id="full"
        ),
        pytest.param(
            lambda fit: {**fit, "global_mean": fit["global_mean"][:2]}, id="mean"
        ),
        pytest.param(
            lambda fit: {**fit, "global_covariance": fit["global_covariance"][:, :2]},
            id="global-covariance",
        ),
    ],
)
def test_a_file_whose_fit_does_not_match_its_support_is_refused(tmp_path, edit) -> None:
    path = str(tmp_path / "m.eq")
    train_protonet(BasicEmbeddingModel(6, 3))[0].save(path)
    _rewrite(path, fit=edit(_model_file.read(path)["fit"]))
    with pytest.raises(ValueError, match="^Model file's fit is not the prototypes, "):
        eq.EquineProtonet.load(path)


@pytest.mark.parametrize("change", ["fewer", "fewer-embedded", "more", "another-order"])
def test_a_support_of_other_classes_than_its_fit_is_not_saved(tmp_path, change) -> None:
    """A support whose classes were removed, added or reordered after the fit, with its
    outlier-score KDEs or also its embeddings, is refused at save; after update_support
    it saves."""
    model, _ = train_protonet(BasicEmbeddingModel(6, 3))
    support, kdes = model.get_support(), model.outlier_score_kde
    if change == "more":
        support[7], kdes[7] = support[0], kdes[0]
    else:
        rows, kde = support.pop(0), kdes.pop(0)
        if change == "another-order":
            support[0], kdes[0] = rows, kde
        elif change == "fewer-embedded":
            model.support_embeddings.pop(0)
    path = tmp_path / "m.eq"
    with pytest.raises(ValueError, match="the classes of its last fit, in their order"):
        model.save(path)
    assert not path.exists()
    model.update_support(*_dataset()[0][:], calib_frac=0.2)
    model.save(path)


def _load_counting_rows(load, path) -> tuple[Any, list[int]]:
    """The model ``load`` returns for ``path`` and the number of examples in each
    forward of its embedding model during the load."""
    module, rows = BasicEmbeddingModel(6, 3), []
    hook = module.register_forward_pre_hook(lambda _, args: rows.append(len(args[0])))
    model = load(path, embedding_model=module)
    hook.remove()
    return model, rows


@pytest.mark.parametrize(
    "train, without, embedded",
    [
        (train_protonet, ["fit"], [1]),
        (train_protonet, ["support_embeddings"], [1, 1, 1, 10, 10, 10]),
        (train_protonet, ["fit", "support_embeddings"], [1, 1, 1, 10, 10, 10]),
        (train_gp, ["support_embeddings"], [25, 25, 25]),
    ],
    ids=["protonet-fit", "protonet-embeddings", "protonet-both", "gp-embeddings"],
)
def test_a_file_without_a_fit_or_support_embeddings_loads(
    tmp_path, train, without, embedded
) -> None:
    """A file without ``fit``, ``support_embeddings`` or both, as ``equine.upgrade``
    writes, computes the first from the second and the second from its support."""
    model, X = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, **dict.fromkeys(without, ...))
    loaded, rows = _load_counting_rows(type(model).load, path)
    assert rows == embedded
    assert_predictions_close(loaded.predict(X), model.predict(X))
    torch.testing.assert_close(loaded.support_embeddings, model.support_embeddings)
    torch.testing.assert_close(loaded.prototypes, model.prototypes)


@pytest.mark.parametrize(
    "train, options",
    [
        pytest.param(train_gp, {}, id="gp"),
        *(
            pytest.param(train_protonet, {"pred_cov_type": t}, id=f"protonet-{t.value}")
            for t in eq.CovType
        ),
    ],
)
def test_a_load_embeds_one_example_and_keeps_every_saved_tensor(
    tmp_path, train, options
) -> None:
    """A model whose embedding weights changed after its fit loads with the tensors it
    was saved with (support embeddings, prototypes and covariances included), embedding
    one example, and saves an equal file."""
    model, X = train(BasicEmbeddingModel(6, 3), **options)
    with torch.no_grad():
        next(model.embedding_model.parameters()).add_(0.5)
    path, again = str(tmp_path / "m.eq"), str(tmp_path / "again.eq")
    model.save(path)
    for load in (type(model).load, eq.load_equine_model):
        loaded, rows = _load_counting_rows(load, path)
        assert rows == [1]
        assert_same(model, loaded, X)
        tensors = stored_tensors(loaded)
        for name, tensor in stored_tensors(model).items():
            assert _same(tensors[name], tensor), name
        loaded.save(again)
        (first, metadata), (second, other) = (
            _model_file.encode(_model_file.read(file)) for file in (path, again)
        )
        assert metadata == other
        assert all(_same(first[name], second[name]) for name in first)


@pytest.mark.parametrize(
    "train, cls, change",
    [
        (*_P, "fewer-rows"),
        (*_P, "nan"),
        (*_G, "fewer-rows"),
        (*_G, "nan"),
        (*_G, "fewer-classes"),
    ],
)
def test_support_embeddings_that_do_not_fit_the_support_are_not_saved(
    tmp_path, train, cls, change
) -> None:
    """A model whose support was cut in the dictionary get_support() returns (a class
    of it removed, for an EquineGP), or whose support_embeddings hold NaN, saves a file
    without them; loading it embeds the support."""
    model, X = train(BasicEmbeddingModel(6, 3))
    if change == "nan":
        _first_nan(model.support_embeddings[0])
    elif change == "fewer-classes":
        del model.get_support()[2]
    else:
        model.get_support()[0] = model.get_support()[0][:5]
    path = str(tmp_path / "m.eq")
    model.save(path)
    assert "support_embeddings" not in _model_file.read(path)
    loaded = cls.load(path)
    assert_same(model, loaded, X)
    assert list(loaded.support_embeddings) == list(model.get_support())
    for label, rows in model.get_support().items():
        embedded = loaded.support_embeddings[label]
        assert len(embedded) == len(rows) and bool(embedded.isfinite().all())


def test_a_layer_that_merges_weights_in_eval_mode_saves_in_training_mode(
    tmp_path,
) -> None:
    """An embedding whose ``train()`` changes its weights, as loralib's merging
    layers do, saves in training mode after an update_support, and loads."""

    @eq.embedding_architecture("equine.tests.merging")
    class Merging(torch.nn.Linear):
        def __init__(self, d: int = 6) -> None:
            super().__init__(d, 3)
            self.delta = torch.nn.Parameter(torch.full((3, d), 0.1))

        def train(self, mode: bool = True) -> "Merging":
            if mode != self.training:
                with torch.no_grad():
                    self.weight += -self.delta if mode else self.delta
            return super().train(mode)

        def forward(self, x):
            out = super().forward(x)
            return out + x @ self.delta.t() if self.training else out

    model, X = train_protonet(Merging())
    model.train()
    dataset, _ = _dataset()
    model.update_support(*dataset[:], calib_frac=0.2)
    path = str(tmp_path / "m.eq")
    model.save(path)
    assert_predictions_close(model.predict(X), eq.EquineProtonet.load(path).predict(X))


@eq.embedding_architecture("equine.tests.merging_lora")
class _MergingLoRA(torch.nn.Linear):
    """The train() and forward() of loralib's ``Linear(merge_weights=True)``."""

    def __init__(self) -> None:
        super().__init__(6, 3)
        self.weight.requires_grad_(False)
        self.lora_a = torch.nn.Parameter(0.3 * torch.randn(2, 6))
        self.lora_b = torch.nn.Parameter(0.3 * torch.randn(3, 2))
        self.merged = False

    def train(self, mode: bool = True) -> "_MergingLoRA":
        super().train(mode)
        if self.merged == mode:
            self.weight.data += (-1 if mode else 1) * self.lora_b @ self.lora_a
            self.merged = not mode
        return self

    def forward(self, x):
        out = super().forward(x)
        return out if self.merged else out + x @ (self.lora_b @ self.lora_a).T


@pytest.mark.parametrize("mode", ["eval", "train"])
@pytest.mark.parametrize("supplied", [False, True], ids=["recipe", "supplied"])
@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_layer_that_merges_weights_in_eval_mode_loads_as_saved(
    tmp_path, train, cls, supplied, mode
) -> None:
    """A trained model over a merging LoRA layer, saved in eval or in training mode,
    predicts after a load, into a new or a supplied module, what it predicted."""
    model, x = train(_MergingLoRA())
    expected = model.predict(x)
    getattr(model, mode)()
    model.save(tmp_path / "m.eq")
    given = {"embedding_model": _MergingLoRA()} if supplied else {}
    assert_predictions_close(cls.load(tmp_path / "m.eq", **given).predict(x), expected)


@pytest.mark.parametrize("merged", [False, True], ids=["unmerged", "merged"])
def test_a_refused_load_leaves_a_supplied_merging_layer_computing_the_same(
    tmp_path, merged
) -> None:
    """A supplied merging LoRA layer, in training or eval mode, computes the same after
    a refused load as before it."""
    train_protonet(_MergingLoRA())[0].save(tmp_path / "m.eq")
    layer, x = _MergingLoRA().train(not merged), torch.randn(5, 6)
    expected = layer(x)
    with pytest.raises(ValueError):
        eq.EquineGP.load(tmp_path / "m.eq", embedding_model=layer)
    assert layer.merged == merged
    assert torch.equal(layer(x), expected)


@pytest.mark.parametrize("supplied", [False, True], ids=["recipe", "supplied"])
@pytest.mark.parametrize("frozen", ["none", "first-layer", "embedding", "all-but-head"])
@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_loaded_model_trains_the_parameters_the_saved_one_trains(
    tmp_path, train, cls, frozen, supplied
) -> None:
    """Every parameter of a loaded model has the ``requires_grad`` it had in the saved
    one; a refused load gives a supplied module its own back."""
    model, _ = train(eq.MLP(6, [8], 3))
    if frozen == "first-layer":
        model.embedding_model.net[0].requires_grad_(False)
    elif frozen != "none":
        model.embedding_model.requires_grad_(False)
    if frozen == "all-but-head":
        head = model.model.model_head if cls is eq.EquineProtonet else model.model.beta
        head.requires_grad_(True)
    model.save(tmp_path / "m.eq")
    module = eq.MLP(6, [8], 3)
    module.net[2].requires_grad_(False)
    given = {"embedding_model": module} if supplied else {}
    if supplied:
        other = eq.EquineGP if cls is eq.EquineProtonet else eq.EquineProtonet
        with pytest.raises(ValueError):
            other.load(tmp_path / "m.eq", **given)
        flags = [p.requires_grad for p in module.parameters()]
        assert flags == [True, True, False, False]
    loaded = cls.load(tmp_path / "m.eq", **given)
    flags = [
        {n: p.requires_grad for n, p in m.named_parameters()} for m in (model, loaded)
    ]
    assert flags[0] == flags[1]


@pytest.mark.parametrize("frozen", ["net.0.weight", ["net.0.weight"], [1], {}], ids=str)
@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_file_whose_frozen_does_not_name_parameters_is_refused(
    tmp_path, train, cls, frozen
) -> None:
    """A ``frozen`` that is not a list of names of the model's parameters is refused
    naming it, and a supplied module keeps its ``requires_grad``."""
    path = str(tmp_path / "m.eq")
    train(eq.MLP(6, [8], 3))[0].save(path)
    _rewrite(path, frozen=frozen)
    module = eq.MLP(6, [8], 3)
    module.net[0].requires_grad_(False)
    for given in ({}, {"embedding_model": module}):
        with pytest.raises(ValueError, match="^Model file's frozen is not a list of"):
            cls.load(path, **given)
    flags = [p.requires_grad for p in module.parameters()]
    assert flags == [False, False, True, True]


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_the_embedding_model_is_not_replaced(tmp_path, train, cls) -> None:
    """Assigning another embedding model raises an AttributeError naming the repair and
    changes nothing; assigning the model's own does not raise."""
    model, x = train(eq.MLP(6, [8], 3))
    expected = model.predict(x)
    with pytest.raises(
        AttributeError, match=f"^{cls.__name__}.*build a new {cls.__name__}"
    ):
        model.embedding_model = eq.MLP(6, [8], 3)
    model.embedding_model = model.embedding_model.to("cpu")
    model.save(tmp_path / "m.eq")
    for same in (model, cls.load(tmp_path / "m.eq")):
        assert_predictions_close(same.predict(x), expected)


@pytest.mark.parametrize("trainable", ["old", "new"])
@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_model_saves_the_module_it_predicts_with(
    tmp_path, train, cls, trainable
) -> None:
    """A model whose inner module was given another embedding model saves that one,
    with its ``requires_grad``."""
    model, x = train(eq.MLP(6, [8], 3))
    new = eq.MLP(6, [8], 3).eval().requires_grad_(trainable == "new")
    model.embedding_model.requires_grad_(trainable == "old")
    if cls is eq.EquineGP:
        model.model.feature_extractor = new
    else:
        model.model.embedding_model = new
        model.update_support(*_dataset()[0][:], calib_frac=0.2)
    model.save(tmp_path / "m.eq")
    loaded = cls.load(tmp_path / "m.eq")
    assert_predictions_close(loaded.predict(x), model.predict(x))
    flags = {p.requires_grad for p in loaded.embedding_model.parameters()}
    assert flags == {trainable == "new"}


@eq.embedding_architecture("equine.tests.caches_in_eval")
class _CachesInEval(torch.nn.Linear):
    """A linear layer that keeps twice its weight as a buffer in eval mode only."""

    def __init__(self) -> None:
        super().__init__(6, 3)

    def train(self, mode: bool = True) -> "_CachesInEval":
        super().train(mode)
        if mode:
            self._buffers.pop("doubled", None)
        else:
            self.register_buffer("doubled", 2 * self.weight.detach())
        return self

    def forward(self, x):
        weight = 2 * self.weight if self.training else self.doubled
        return torch.nn.functional.linear(x, weight, self.bias)


@pytest.mark.parametrize("mode", ["eval", "train"])
@pytest.mark.parametrize("supplied", [False, True], ids=["recipe", "supplied"])
@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_layer_with_a_buffer_in_eval_mode_only_saves_and_loads(
    tmp_path, train, cls, supplied, mode
) -> None:
    model, x = train(_CachesInEval())
    expected = model.predict(x)
    getattr(model, mode)()
    model.save(tmp_path / "m.eq")
    given = {"embedding_model": _CachesInEval()} if supplied else {}
    assert_predictions_close(cls.load(tmp_path / "m.eq", **given).predict(x), expected)


def test_an_embedding_buffer_that_is_a_conjugate_view_fits_and_saves(tmp_path) -> None:
    """A complex128 buffer with the conjugate bit set fits, saves and loads."""

    @eq.embedding_architecture("equine.tests.conjugate_view")
    class ConjugateView(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(d, 3)
            angles = torch.arange(3.0, dtype=torch.float64)
            phase = torch.polar(torch.ones(3, dtype=torch.float64), angles)
            self.register_buffer("phase", phase.conj())

        def forward(self, x):
            return self.lin(x) * self.phase.real.float()

    model, _ = train_protonet(ConjugateView())
    path = str(tmp_path / "m.eq")
    model.save(path)
    eq.EquineProtonet.load(path).save(path)


class _ExtraState(eq.SpectralResidualMLP):
    """A SpectralResidualMLP that keeps extra state, which its model files lack."""

    def get_extra_state(self) -> dict[str, int]:
        return {"calls": 0}

    def set_extra_state(self, state: Any) -> None:
        pass


class _Unembedding(eq.SpectralResidualMLP):
    """A SpectralResidualMLP that raises on any input."""

    def forward(self, x):
        raise RuntimeError("cannot embed")


@pytest.mark.parametrize(
    "device",
    [
        d if d == "cpu" else pytest.param(d, marks=pytest.mark.accelerator)
        for d in available_devices()
    ],
)
@pytest.mark.parametrize(
    "failure, build",
    [
        pytest.param(name, build, id=name)
        for name, build in [
            ("gp-load-of-a-protonet-file", eq.SpectralResidualMLP),
            ("missing-extra-state", _ExtraState),
            ("gp-support-unembedded", _Unembedding),
        ]
    ],
)
def test_a_refused_load_leaves_the_supplied_embedding_model_as_it_was(
    tmp_path, device, failure, build
) -> None:
    """A supplied embedding_model whose load raises keeps each parameter and buffer
    object under its name, with its device, dtype, values and ``.grad``, and each
    submodule's mode."""
    train = train_gp if failure == "gp-support-unembedded" else train_protonet
    model, _ = train(eq.SpectralResidualMLP(6, 16, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    dtype = torch.float64 if device == "cpu" else torch.float16
    module = build(6, 16, 3).to(device, dtype).train()
    module.inp.eval()
    module.inp(torch.ones(2, 6, device=device, dtype=dtype)).sum().backward()
    kept = [
        (name, t, t.detach().clone(), t.grad if t.grad is None else t.grad.clone())
        for name, t in [*module.named_parameters(), *module.named_buffers()]
    ]
    modes = [m.training for m in module.modules()]
    loaders = [type(model).load, eq.load_equine_model]
    if failure == "gp-load-of-a-protonet-file":
        loaders = [eq.EquineGP.load]
    for load in loaders:
        with pytest.raises(ValueError):
            load(path, embedding_model=module)
        now = dict([*module.named_parameters(), *module.named_buffers()])
        for name, tensor, value, grad in kept:
            assert now[name] is tensor
            assert (tensor.device, tensor.dtype) == (value.device, value.dtype)
            assert torch.equal(tensor, value)
            assert (tensor.grad is None) == (grad is None)
            if grad is not None:
                assert (tensor.grad.device, tensor.grad.dtype) == (grad.device, dtype)
                assert torch.equal(tensor.grad, grad)
        assert [m.training for m in module.modules()] == modes


def test_a_restore_reads_and_sets_the_grad_of_leaf_tensors_only() -> None:
    """``_restored_on_failure`` warns of nothing for a module holding a non-leaf
    buffer, and a body that casts the module, drops a leaf parameter's ``.grad`` and
    raises gives that ``.grad`` back and leaves the ``.grad`` a non-leaf buffer
    retains."""
    module = torch.nn.Linear(2, 2)
    module.register_buffer("x", torch.ones(2, requires_grad=True) * 2)
    module.register_buffer("retained", torch.ones(2, requires_grad=True) * 3)
    module.retained.retain_grad()
    module.retained.sum().backward()
    grad = module.weight.grad = torch.ones(2, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with equine.utils._restored_on_failure(module):
            pass
        with pytest.raises(RuntimeError, match="load failed"):
            with equine.utils._restored_on_failure(module):
                module.double()
                module.weight.grad = None
                raise RuntimeError("load failed")
    assert module.weight.grad is grad
    assert grad.dtype == torch.float32 and torch.equal(grad, torch.ones(2, 2))
    assert torch.equal(module.retained.grad, torch.ones(2))


# --- save-time self-check ------------------------------------------------------------


def _embedding_with_defect(defect: str) -> torch.nn.Module:
    """A registered embedding that the loader could not rebuild from its recipe."""

    @eq.embedding_architecture(f"equine.tests.defect_{defect}")
    class Defective(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(d, 3)
            if defect == "reads_values":
                self.scale = float(self.lin.weight.abs().max().item())  # fails on meta
            if defect == "explicit_device":
                self.register_buffer("table", torch.zeros(4, device="cpu"))

        def forward(self, x):
            return self.lin(x)

    module = Defective()
    if defect == "modified_after_construction":
        module.adapter = torch.nn.Linear(2, 2)
    return module


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize(
    "defect", ["modified_after_construction", "reads_values", "explicit_device"]
)
def test_save_refuses_an_embedding_its_recipe_cannot_rebuild(
    tmp_path, train, cls, defect
) -> None:
    model, _ = train(_embedding_with_defect(defect))
    with pytest.raises(ValueError, match="cannot be rebuilt from its recipe") as err:
        model.save(str(tmp_path / "m.eq"))
    assert "embedding_architecture" in str(err.value)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_save_refuses_a_buffer_whose_dtype_kind_changed(tmp_path, train, cls) -> None:
    @eq.embedding_architecture("equine.tests.counted")
    class Counted(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(d, 3)
            self.register_buffer("calls", torch.zeros((), dtype=torch.long))

        def forward(self, x):
            return self.lin(x)

    embedding = Counted()
    embedding.calls = embedding.calls.float()
    model, _ = train(embedding)
    path = tmp_path / "m.eq"
    with pytest.raises(ValueError, match="Cannot save.*in the file but") as err:
        model.save(str(path))
    assert "'calls' is floating-point in the file but integer" in str(err.value)
    assert not path.exists()


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize(
    "built, stored, loads",
    [
        pytest.param(
            torch.int64,
            torch.tensor(7, dtype=torch.uint16),
            True,
            marks=NEEDS_UINT16_SAVE,
        ),
        (torch.int8, torch.tensor(300), False),
    ],
    ids=["uint16-in-int64", "int64-past-int8"],
)
def test_an_integer_buffer_of_another_dtype_is_checked_by_value(
    tmp_path, monkeypatch, train, cls, built, stored, loads
) -> None:
    """An embedding buffer holding another integer dtype than its recipe builds makes
    save raise ValueError and write nothing. A file that stores it loads when the
    recipe's dtype holds its values, and is refused naming the buffer otherwise."""

    @eq.embedding_architecture(f"equine.tests.counted_{built}")
    class Counted(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(d, 3)
            self.register_buffer("calls", torch.zeros((), dtype=built))

        def forward(self, x):
            return self.lin(x)

    model, _ = train(Counted())
    path = str(tmp_path / "m.eq")
    model.save(path)
    before = open(path, "rb").read()
    model.embedding_model.calls = stored
    with pytest.raises(ValueError, match=r"'calls'\]? (holds|is a)"):
        model.save(path)
    assert open(path, "rb").read() == before
    checkpoint = _model_file.read(path)
    checkpoint["embedding_state_dict"]["calls"] = stored
    monkeypatch.setattr(_model_file, "_DTYPES", _model_file._DTYPES | {stored.dtype})
    _model_file.write(path, checkpoint)
    if loads:
        assert int(cls.load(path).embedding_model.calls) == int(stored)
    else:
        with pytest.raises(ValueError, match="'calls' holds torch.int64 values"):
            cls.load(path)


def _mlp_with(change) -> torch.nn.Module:
    mlp = eq.MLP(6, [8], 3)
    change(mlp)
    return mlp


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize(
    "change",
    [
        lambda mlp: mlp.net.__setitem__(1, torch.nn.Tanh()),
        lambda mlp: mlp.net.__setitem__(1, torch.nn.LeakyReLU(0.3)),
        lambda mlp: setattr(mlp.net[1], "inplace", True),
    ],
    ids=["swapped-activation", "swapped-with-hyperparameter", "reconfigured"],
)
def test_save_refuses_submodules_changed_after_construction(
    tmp_path, train, cls, change
) -> None:
    """Submodules with the parameter names and shapes the recipe rebuilds, but not what
    it rebuilds, are refused at save time."""
    model, _ = train(_mlp_with(change))
    path = tmp_path / "m.eq"
    with pytest.raises(ValueError, match="constructor argument") as err:
        model.save(str(path))
    message = str(err.value)
    assert "cannot be rebuilt from its recipe" in message
    assert "'net.1'" in message
    assert not path.exists()


def test_submodule_check_is_independent_of_the_device() -> None:
    """The check compares a meta-device rebuild with the live module. Layer descriptions
    do not mention the device."""
    makers = [
        lambda: torch.nn.Linear(4, 3),
        lambda: torch.nn.Conv2d(2, 3, 3, stride=2, padding=1),
        lambda: torch.nn.BatchNorm1d(3),
        lambda: torch.nn.LayerNorm(3),
        lambda: torch.nn.Embedding(10, 3, padding_idx=0),
        lambda: torch.nn.LSTM(4, 3, num_layers=2),
        lambda: torch.nn.MultiheadAttention(4, 2),
        lambda: torch.nn.Dropout(0.2),
        lambda: torch.nn.PReLU(3),
    ]
    layers = [make() for make in makers]
    with torch.device("meta"):
        on_meta = [make() for make in makers]
    for live, skeleton in zip(layers, on_meta):
        assert equine.utils._submodule_difference(skeleton, live) is None, live


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_user_layer_whose_description_shows_values_round_trips(
    tmp_path, train, cls
) -> None:
    """A user-defined layer whose extra_repr shows tensor values round-trips; only
    torch's own layers have their extra_repr compared."""

    class Scale(torch.nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(d))

        def extra_repr(self) -> str:
            return f"w={self.w.data}"

        def forward(self, x):
            return x * self.w

    @eq.embedding_architecture("equine.tests.scaled")
    class Scaled(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.scale = Scale(d)
            self.lin = torch.nn.Linear(d, 3)

        def forward(self, x):
            return self.lin(self.scale(x))

    model, X = train(Scaled())
    path = str(tmp_path / "m.eq")
    model.save(path)
    assert_same(model, cls.load(path), X)


def _reparametrized(parametrization) -> torch.nn.Module:
    """A registered embedding with a reparametrized layer, whose class torch
    creates anew for every instance."""

    @eq.embedding_architecture(f"equine.tests.{parametrization.__name__}")
    class Reparametrized(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.lin = parametrization(torch.nn.Linear(d, 3))

        def forward(self, x):
            return self.lin(x)

    return Reparametrized()


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize(
    "parametrization",
    [
        torch.nn.utils.parametrizations.weight_norm,
        torch.nn.utils.parametrizations.spectral_norm,
    ],
    ids=["weight_norm", "spectral_norm"],
)
def test_reparametrized_layers_round_trip(
    tmp_path, train, cls, parametrization
) -> None:
    model, X = train(_reparametrized(parametrization))
    path = str(tmp_path / "m.eq")
    model.save(path)
    reloaded = cls.load(path)
    assert type(reloaded.embedding_model.lin) is not type(model.embedding_model.lin)
    assert_same(model, reloaded, X)


_NOTEBOOK_CELL = """
class Block(torch.nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(d, 3)

    def forward(self, x):
        return self.lin(x)


@eq.embedding_architecture("equine.tests.notebook_cell")
class FromCell(torch.nn.Module):
    def __init__(self, d: int = 6) -> None:
        super().__init__()
        self.block = Block(d)

    def forward(self, x):
        return self.block(x)
"""


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_model_built_before_its_cell_was_run_again_round_trips(
    tmp_path, train, cls
) -> None:
    """Running a notebook cell again defines new class objects with the same
    names, and the registry rebuilds from those."""
    namespace: dict[str, Any] = {"__name__": "notebook", "torch": torch, "eq": eq}
    exec(_NOTEBOOK_CELL, namespace)
    model, X = train(namespace["FromCell"]())
    first = namespace["FromCell"]
    with pytest.warns(UserWarning, match="re-registered"):
        exec(_NOTEBOOK_CELL, namespace)
    assert namespace["FromCell"] is not first

    path = str(tmp_path / "m.eq")
    model.save(path)
    reloaded = cls.load(path)
    assert type(reloaded.embedding_model) is namespace["FromCell"]
    assert_same(model, reloaded, X)


def test_classes_that_share_a_name_are_told_apart_in_the_message() -> None:
    def layer_from(module_name: str) -> torch.nn.Module:
        namespace: dict[str, Any] = {"__name__": module_name, "torch": torch}
        exec(
            "class Layer(torch.nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n",
            namespace,
        )
        return namespace["Layer"]()

    difference = equine.utils._submodule_difference(
        layer_from("first"), layer_from("second")
    )
    assert difference is not None
    assert "second.Layer() in the model, first.Layer() from the recipe" in difference

    namespace: dict[str, Any] = {"__name__": "cell", "torch": torch}
    exec(
        "class First:\n"
        "    class Layer(torch.nn.Module):\n"
        "        def __init__(self):\n"
        "            super().__init__()\n"
        "class Second:\n"
        "    class Layer(torch.nn.Module):\n"
        "        def __init__(self):\n"
        "            super().__init__()\n",
        namespace,
    )
    difference = equine.utils._submodule_difference(
        namespace["First"].Layer(), namespace["Second"].Layer()
    )
    assert difference is not None
    assert "Second.Layer() in the model, First.Layer() from the recipe" in difference


def test_a_changed_option_of_the_same_class_is_shown_in_the_message() -> None:
    changed = torch.nn.BatchNorm2d(64)
    changed.track_running_stats = False
    difference = equine.utils._submodule_difference(torch.nn.BatchNorm2d(64), changed)
    assert difference is not None
    assert "BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, " in difference
    assert "track_running_stats=False) in the model" in difference
    assert "track_running_stats=True) from the recipe" in difference


def _with_extra_state(extra: Any) -> torch.nn.Module:
    """A registered embedding whose get_extra_state returns ``extra``."""

    @eq.embedding_architecture("equine.tests.extra_state_value")
    class ExtraStateValue(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(d, 3)
            self.restored: Any = None

        def get_extra_state(self):
            return extra

        def set_extra_state(self, state) -> None:
            self.restored = state

        def forward(self, x):
            return self.lin(x)

    return ExtraStateValue()


def _tensor_with_an_attribute() -> torch.Tensor:
    tensor = torch.ones(2)
    tensor.note = "calibrated"
    return tensor


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize(
    "state, got",
    [
        ({"tags": {"a"}}, "got set"),
        ({"mean": np.float64(0.5)}, "got float64"),
        ({"calib": _tensor_with_an_attribute()}, "a tensor with Python attributes"),
        (
            {"q": torch.quantize_per_tensor(torch.ones(2), 0.1, 0, torch.quint8)},
            "a quantized tensor",
        ),
    ],
    ids=["set", "numpy-scalar", "tensor-attribute", "quantized"],
)
def test_save_refuses_extra_state_the_loader_would_refuse(
    tmp_path, train, cls, state, got
) -> None:
    model, _ = train(_with_extra_state(state))
    path = tmp_path / "m.eq"
    with pytest.raises(ValueError, match="Extra state") as err:
        model.save(str(path))
    message = str(err.value)
    assert "ExtraStateValue" in message
    assert f"_extra_state[{next(iter(state))!r}]" in message  # names the field
    assert got in message
    assert not path.exists()


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_save_refuses_a_training_summary_the_loader_would_refuse(
    tmp_path, train, cls
) -> None:
    model, _ = train(eq.MLP(6, [8], 3))
    model.train_summary["device"] = torch.device("cpu")
    path = tmp_path / "m.eq"
    with pytest.raises(ValueError, match="Training summary entry") as err:
        model.save(str(path))
    assert "train_summary['device']" in str(err.value)
    assert "got device" in str(err.value)
    assert not path.exists()


@pytest.mark.parametrize(
    "value, reason, limit",
    [
        pytest.param(
            np.arange(4), "got ndarray (convert with x.tolist()).", None, id="array"
        ),
        pytest.param(
            torch.ones(2, dtype=torch.uint16),
            "is a uint16 tensor, which a model file does not store; convert it to a "
            "supported dtype (bfloat16, bool, complex128, complex32, complex64, "
            "float16, float32, float64, int16, int32, int64, int8, uint8).",
            500,
            id="uint16-tensor",
        ),
    ],
)
def test_save_refusing_a_deeply_nested_summary_entry_names_its_key(
    tmp_path, value, reason, limit
) -> None:
    """A train_summary entry under 20 or 40 dicts keyed by 60 characters, which save
    refuses (the plain-value check the array, the encoder the uint16 tensor), is named
    by its own key, and the message ends with the reason in full. The message is as
    long at both depths, and the encoder's is at most 500 characters."""
    model, _ = train_protonet(eq.MLP(6, [8], 3))
    path = tmp_path / "m.eq"
    lengths = set()
    for depth in (20, 40):
        entry: Any = {"example_indices": value}
        for level in range(depth):
            entry = {f"{level:02d}" + "k" * 58: entry}
        model.train_summary["report"] = entry
        with pytest.raises(ValueError) as err:
            model.save(str(path))
        message = str(err.value)
        assert message.startswith("Cannot save: ")
        assert "['example_indices']" in message, message
        assert message.endswith(reason), message
        lengths.add(len(message))
    assert len(lengths) == 1, lengths
    assert limit is None or lengths.pop() <= limit
    assert not path.exists()


def test_save_refusing_a_summary_of_long_nested_keys_peaks_below_64_mib(
    tmp_path,
) -> None:
    """Saving a train_summary that holds 99 nested dicts, each keyed by 100,000
    characters, is refused for its JSON size and writes nothing; the memory Python
    allocates during the save peaks below 64 MiB."""
    model, _ = train_protonet(eq.MLP(6, [8], 3))
    chain: Any = 0
    for level in range(99):
        chain = {f"{level:03d}" + "k" * 99_997: chain}
    model.train_summary["chain"] = chain
    path = tmp_path / "m.eq"
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        baseline = tracemalloc.get_traced_memory()[0]
        with pytest.raises(ValueError, match="bytes of JSON; store less in them"):
            model.save(str(path))
        peak = tracemalloc.get_traced_memory()[1] - baseline
    finally:
        if not was_tracing:
            tracemalloc.stop()
    assert peak < 64 * 2**20, f"{peak / 2**20:.1f} MiB"
    assert not path.exists()


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_the_checkpoint_to_save_holds_the_support_itself(train, cls) -> None:
    """The checkpoint that save encodes holds the model's support tensors, their
    embeddings, and a Protonet's outlier-score KDE data, themselves rather than
    copies."""
    model, _ = train(eq.MLP(6, [8], 3))
    checkpoint = model._to_checkpoint()
    for name in ("support", "support_embeddings"):
        stored = getattr(model, name)
        assert len(stored) == 3 and checkpoint[name].keys() == stored.keys()
        for label, rows in stored.items():
            assert checkpoint[name][label].data_ptr() == rows.data_ptr()
    if cls is eq.EquineProtonet:
        for label, kde in model.outlier_score_kde.items():
            dataset = checkpoint["outlier_kde"][label]["dataset"]
            assert np.shares_memory(dataset.numpy(), kde.dataset)


class _TensorSubclass(torch.Tensor):
    pass


class _Marker(enum.Enum):
    START = (object(),)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor):
        return type(a) is type(b) and torch.equal(a, b)
    return a == b


# Each row: the refused value, the hint, and the stored value its repair gives.
_OTHER_CONTEXT_REPAIRS = [
    pytest.param(
        lambda: torch.nn.Linear(2, 2),
        "a module; store plain values that describe it instead",
        lambda x: {"in_features": x.in_features, "out_features": x.out_features},
        id="module",
    ),
    pytest.param(
        lambda: eq.CovType.FULL,
        "an enum member; store x.value",
        lambda x: x.value,
        id="enum",
    ),
    pytest.param(lambda: torch.float64, "store str(x)", str, id="dtype"),
    pytest.param(
        object,
        "store plain values that describe it instead",
        lambda x: type(x).__name__,
        id="other",
    ),
    pytest.param(
        lambda: torch.relu,
        "a class or function; store a plain value such as its name instead",
        lambda x: x.__name__,
        id="function",
    ),
    pytest.param(
        lambda: _Marker.START,
        "an enum member; store x.name",
        lambda x: x.name,
        id="enum-with-a-non-plain-value",
    ),
]


@pytest.mark.parametrize(
    "make, hint, repair",
    [
        *_OTHER_CONTEXT_REPAIRS,
        pytest.param(
            lambda: torch.ones(2).as_subclass(_TensorSubclass),
            "a tensor subclass; store x.as_subclass(torch.Tensor)",
            lambda x: x.as_subclass(torch.Tensor),
            id="tensor-subclass",
        ),
    ],
)
def test_save_refusing_a_training_summary_entry_names_a_working_repair(
    tmp_path, make, hint, repair
) -> None:
    model, _ = train_protonet(eq.MLP(6, [8], 3))
    value = make()
    model.train_summary["entry"] = value
    path = str(tmp_path / "m.eq")
    with pytest.raises(ValueError, match="Training summary entry") as err:
        model.save(path)
    assert f"({hint})." in str(err.value)
    assert "__init__" not in str(err.value)
    model.train_summary["entry"] = repair(value)
    model.save(path)
    loaded = eq.EquineProtonet.load(path).train_summary["entry"]
    assert _same(loaded, repair(value))


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize("make, hint, repair", _OTHER_CONTEXT_REPAIRS)
def test_save_refusing_extra_state_names_a_working_repair(
    tmp_path, train, cls, make, hint, repair
) -> None:
    value = make()
    model, _ = train(_with_extra_state({"setting": value}))
    path = str(tmp_path / "m.eq")
    with pytest.raises(ValueError, match="Extra state") as err:
        model.save(path)
    assert f"({hint})." in str(err.value)
    assert "__init__" not in str(err.value)
    repaired, _ = train(_with_extra_state({"setting": repair(value)}))
    repaired.save(path)
    assert cls.load(path).embedding_model.restored == {"setting": repair(value)}


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_training_summary_with_scalar_dict_keys_round_trips(
    tmp_path, train, cls
) -> None:
    model, _ = train(eq.MLP(6, [8], 3))
    summary = {0.5: 0.91, True: 1, None: 0}
    model.train_summary["byThreshold"] = summary
    path = str(tmp_path / "m.eq")
    model.save(path)
    assert cls.load(path).train_summary["byThreshold"] == summary


def _extra_state_reading_values() -> torch.nn.Module:
    """A registered embedding whose get_extra_state reads a tensor's value, which
    a meta tensor does not have."""

    @eq.embedding_architecture("equine.tests.extra_state_reads_values")
    class ExtraStateReadsValues(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(d, 3)

        def get_extra_state(self):
            return {"scale": float(self.lin.weight.abs().max().item())}

        def set_extra_state(self, state) -> None:
            pass

        def forward(self, x):
            return self.lin(x)

    return ExtraStateReadsValues()


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_extra_state_that_cannot_run_on_meta_is_refused(tmp_path, train, cls) -> None:
    module = _extra_state_reading_values()
    model, _ = train(module)
    path = tmp_path / "m.eq"
    with pytest.raises(ValueError, match="could not run on the meta device") as err:
        model.save(str(path))
    assert "cannot be rebuilt from its recipe" in str(err.value)
    assert not path.exists()

    # A crafted file naming such a recipe is refused with a ValueError as well.
    genuine, _ = train(BasicEmbeddingModel(6, 3))
    genuine.save(str(path))
    _rewrite(
        str(path),
        embedding_recipe=eq.embedding_recipe(module),
        embedding_state_dict=module.state_dict(),
    )
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="could not run on the meta device") as err:
            loader(str(path))
        assert len(str(err.value)) < 1000


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_extra_state_with_tensors_round_trips(tmp_path, train, cls) -> None:
    state = {
        "stats": torch.arange(3.0),
        "order": OrderedDict(a=[1, "x"]),
        "shape": torch.Size([2, 3]),
    }
    model, X = train(_with_extra_state(state))
    path = str(tmp_path / "m.eq")
    model.save(path)
    reloaded = cls.load(path)
    restored = reloaded.embedding_model.restored
    assert torch.equal(restored["stats"], state["stats"])
    assert restored["order"] == state["order"]
    assert type(restored["shape"]) is torch.Size
    assert restored["shape"] == state["shape"]
    assert_same(model, reloaded, X)


def _vocabulary_architecture() -> type[torch.nn.Module]:
    """A registered embedding whose extra state is a tensor, built empty and
    floating-point, that is later filled with integers."""

    @eq.embedding_architecture("equine.tests.vocabulary")
    class Vocabulary(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(d, 3)
            self.vocab = torch.zeros(0)

        def get_extra_state(self):
            return self.vocab

        def set_extra_state(self, state) -> None:
            self.vocab = state

        def forward(self, x):
            return self.lin(x)

    return Vocabulary


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_extra_state_tensor_of_another_dtype_kind_round_trips(
    tmp_path, train, cls
) -> None:
    """Extra state is handed to set_extra_state as stored, whatever its dtype."""
    Vocabulary = _vocabulary_architecture()
    embedding = Vocabulary()
    embedding.vocab = torch.tensor([3, 1, 2])
    model, X = train(embedding)
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (cls.load, eq.load_equine_model):
        for supplied in (None, Vocabulary()):
            reloaded = loader(path, embedding_model=supplied)
            vocab = reloaded.embedding_model.vocab
            assert vocab.dtype == torch.int64
            assert torch.equal(vocab, torch.tensor([3, 1, 2]))
            assert_same(model, reloaded, X)


# --- head weights against settings -----------------------------------------------------


def _refuse_construction(self, *args, **kwargs) -> None:
    raise AssertionError("the model was constructed before its settings were checked")


@pytest.mark.parametrize("e, n, c", [(3, 16, 3), (8, 4, 2), (5, 5, 2), (3, 6, 2)])
def test_expected_laplace_state_matches_the_model(e, n, c) -> None:
    """The settings-derived expectation matches what EquineGP builds exactly."""
    model = eq.EquineGP(torch.nn.Identity(), e, c, num_random_features=n)
    built = {
        k: tuple(v.shape)
        for k, v in model.model.state_dict().items()
        if "feature_extractor" not in k
    }
    expected = equine.equine_gp._expected_laplace_state(
        {"emb_out_dim": e, "num_classes": c, "num_random_features": n}
    )
    assert {k: tuple(v.shape) for k, v in expected.items()} == built
    assert all(v.is_meta for v in expected.values())


def test_expected_laplace_state_defaults_like_the_constructor() -> None:
    """Settings without num_random_features use the constructor default (1024)."""
    expected = equine.equine_gp._expected_laplace_state(
        {"emb_out_dim": 3, "num_classes": 2}
    )
    assert tuple(expected["precision"].shape) == (1024, 1024)


@pytest.mark.parametrize(
    "change",
    [
        {"num_random_features": 20_000},  # precision + covariance ~3.2 GB if built
        {"emb_out_dim": 20_000},  # random_matrix ~1.6 GB
        {"num_classes": 10**6},
    ],
    ids=["num_random_features", "emb_out_dim", "num_classes"],
)
def test_gp_settings_larger_than_the_stored_head_are_refused_before_construction(
    tmp_path, monkeypatch, change
) -> None:
    model, _ = train_gp(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    ckpt["settings"].update(change)
    _model_file.write(path, ckpt)
    assert os.path.getsize(path) < 100_000
    monkeypatch.setattr(eq.EquineGP, "__init__", _refuse_construction)
    for loader in (eq.EquineGP.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="laplace_model_save does not match"):
            loader(path)


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda sd: sd.pop("precision"), "1 parameter"),
        (lambda sd: sd.update(extra=torch.zeros(1)), "1 parameter"),
        (lambda sd: sd.update(precision=torch.zeros(4, 4)), "1 parameter"),
    ],
    ids=["missing", "unexpected", "wrong-shape"],
)
def test_gp_head_weights_must_match_the_settings_exactly(
    tmp_path, monkeypatch, edit, message
) -> None:
    model, _ = train_gp(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    edit(ckpt["laplace_model_save"])
    _model_file.write(path, ckpt)
    monkeypatch.setattr(eq.EquineGP, "__init__", _refuse_construction)
    with pytest.raises(ValueError, match="laplace_model_save does not match") as err:
        eq.EquineGP.load(path)
    assert message in str(err.value)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"settings": {"num_random_features": 0}}, "positive integer"),
        ({"settings": {"emb_out_dim": "3"}}, "positive integer"),
        ({"settings": {"num_classes": True}}, "positive integer"),
        ({"settings": {"num_random_features": 2**40}}, "too large to represent"),
        ({"settings": {"num_random_features": 2**70}}, "too large to represent"),
        ({"laplace_model_save": [1, 2]}, "laplace_model_save is malformed"),
    ],
    ids=["zero", "string", "bool", "overflow", "huge", "malformed-head"],
)
def test_gp_malformed_settings_are_refused_before_construction(
    tmp_path, monkeypatch, changes, message
) -> None:
    model, _ = train_gp(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    for key, value in changes.items():
        if isinstance(value, dict):
            ckpt[key].update(value)
        else:
            ckpt[key] = value
    _model_file.write(path, ckpt)
    monkeypatch.setattr(eq.EquineGP, "__init__", _refuse_construction)
    with pytest.raises(ValueError, match=message):
        eq.EquineGP.load(path)


@pytest.mark.parametrize(
    "head",
    [
        {"weight": torch.eye(3)},
        {"weight": torch.eye(4), "bias": torch.zeros(4)},
        {"weight": torch.eye(3, dtype=torch.int64), "bias": torch.zeros(3)},
        {"weight": torch.eye(3), "bias": torch.zeros(3), "scale": torch.ones(1)},
        {"weight": torch.eye(3), "bias": torch.zeros(3), "_extra_state": torch.ones(1)},
    ],
    ids=["missing-bias", "wrong-shape", "integer-weight", "extra-key", "extra-state"],
)
def test_protonet_head_weights_must_match_the_model_head(tmp_path, head) -> None:
    """Head weights that the model head does not take are refused with the repair;
    saving the model again writes a file that loads."""
    model, X = train_protonet(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, model_head_save=head)
    for loader in (eq.EquineProtonet.load, eq.load_equine_model):
        with pytest.raises(
            ValueError,
            match=r"model_head_save does not match the model head its settings build "
            r"\(.+\); the file was not written by save\(\) or was changed after\. "
            "Save the model again",
        ):
            loader(path)
    model.save(path)
    assert_same(model, eq.EquineProtonet.load(path), X)


@pytest.mark.parametrize("emb_out_dim", [10**9, 4, 2, 1, 0])
def test_protonet_emb_out_dim_is_bounded_by_the_embedding_output(
    tmp_path, monkeypatch, emb_out_dim
) -> None:
    """The model head holds emb_out_dim x emb_out_dim weights; the embedding here
    outputs 3 features, and any other emb_out_dim is refused before the model is
    built."""
    model, X = train_protonet(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    ckpt["settings"]["emb_out_dim"] = emb_out_dim
    _model_file.write(path, ckpt)

    with monkeypatch.context() as patch:
        patch.setattr(eq.EquineProtonet, "__init__", _refuse_construction)
        for loader in (eq.EquineProtonet.load, eq.load_equine_model):
            with pytest.raises(
                ValueError,
                match=r"settings\['emb_out_dim'\] (is not the 3 features its "
                r"embedding model outputs|must be)",
            ):
                loader(path)

    ckpt["settings"]["emb_out_dim"] = 3
    _model_file.write(path, ckpt)
    assert_same(model, eq.EquineProtonet.load(path), X)


@pytest.mark.parametrize("emb_out_dim", [True, "3", 3.0, None], ids=repr)
def test_protonet_emb_out_dim_must_be_an_integer(
    tmp_path, monkeypatch, emb_out_dim
) -> None:
    """A file whose settings['emb_out_dim'] is not an int (a bool included) is refused
    before the model is built."""
    model, _ = train_protonet(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    ckpt["settings"]["emb_out_dim"] = emb_out_dim
    _model_file.write(path, ckpt)
    monkeypatch.setattr(eq.EquineProtonet, "__init__", _refuse_construction)
    for loader in (eq.EquineProtonet.load, eq.load_equine_model):
        with pytest.raises(ValueError, match=r"settings\['emb_out_dim'\] must be"):
            loader(path)


# --- settings keys ------------------------------------------------------------------


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_unknown_settings_keys_are_refused(tmp_path, train, cls) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    ckpt["settings"].update({"k" * 10_000: 1, "bogus": 2, "other": 3, "more": 4})
    _model_file.write(path, ckpt)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="does not accept") as err:
            loader(path)
        message = str(err.value)
        assert "4 key(s)" in message
        assert cls.__name__ in message
        assert len(message) < 600  # the 10,000-character key is truncated


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize(
    "settings", [None, [1, 2], {1: 2}], ids=["none", "list", "int-key"]
)
def test_malformed_settings_are_refused(tmp_path, train, cls, settings) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, settings=settings)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="settings are malformed"):
            loader(path)


@pytest.mark.parametrize("use_temperature", [True, False])
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_gp_use_temperature_from_0_1_5_is_dropped_by_the_upgrade(
    tmp_path, use_temperature
) -> None:
    """An EquineGP file that carries use_temperature, which EquineGP does not accept, is
    refused by the loader; the upgrade drops the key, and predictions match the original
    model's."""
    from equine.upgrade import upgrade_model_file

    model, X = train_gp(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    without_key = eq.EquineGP.load(path)
    ckpt = _model_file.read(path)
    ckpt["settings"]["use_temperature"] = use_temperature
    del ckpt["equine_format_version"]
    del ckpt["embedding_recipe"], ckpt["embedding_state_dict"]
    ckpt["embed_jit_save"] = archive_buffer(model.embedding_model)
    old = str(tmp_path / "old.eq")
    torch.save(ckpt, old)

    for loader in (eq.EquineGP.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="python -m equine.upgrade"):
            loader(old)

    upgrade_model_file(old, BasicEmbeddingModel(6, 3))
    upgraded = _model_file.read(old)
    assert "use_temperature" not in upgraded["settings"]
    assert "embed_jit_save" not in upgraded and "embedding_recipe" in upgraded
    assert_same(without_key, eq.load_equine_model(old), X)


_HUGE = "x" * 100_000
_FILE_COV_REG_TYPE = (
    r"settings\['cov_reg_type'\] .*; the file was not written by save\(\) or "
    r"was changed after\. Save the model again"
)
_FILE_EPSILON = (
    r"settings\['epsilon'\] must be 0, or a number that float32 holds as a finite "
    r"value above 0, such as 1e-5; got .*; the file was not written by save\(\) "
    r"or was changed after\. Save the model again"
)


@pytest.mark.parametrize(
    "train, cls, settings, message",
    [
        pytest.param(*_P, {"cov_type": _HUGE}, "cov_type", id="protonet-cov_type"),
        pytest.param(*_P, {"cov_type": 3}, "cov_type", id="protonet-cov_type-int"),
        pytest.param(*_P, {"device": _HUGE}, "device", id="protonet-device"),
        pytest.param(*_G, {"device": _HUGE}, "device", id="gp-device"),
        pytest.param(*_G, {"device": 0}, "device", id="gp-device-int"),
        pytest.param(
            *_P,
            {"init_temperature": _HUGE},
            "init_temperature",
            id="protonet-temperature-str",
        ),
        pytest.param(
            *_G,
            {"init_temperature": True},
            "init_temperature",
            id="gp-temperature-bool",
        ),
        pytest.param(
            *_P,
            {"init_temperature": 10**400},
            "init_temperature",
            id="protonet-temperature-huge-int",
        ),
        pytest.param(
            *_G,
            {"init_temperature": 10**400},
            "init_temperature",
            id="gp-temperature-huge-int",
        ),
        pytest.param(
            *_P, {"relative_mahal": 1}, "relative_mahal", id="relative_mahal-int"
        ),
        pytest.param(
            *_P, {"use_temperature": "yes"}, "use_temperature", id="use_temperature-str"
        ),
        pytest.param(
            *_G, {"feature_names": [1, 2]}, "feature_names", id="feature_names-ints"
        ),
        pytest.param(*_P, {"label_names": _HUGE}, "label_names", id="label_names-str"),
        pytest.param(*_P, {"device": "meta"}, "device", id="protonet-meta"),
        pytest.param(
            *_P,
            {"ood_distance": "rmd"},
            r"settings\['ood_distance'\]",
            id="ood_distance-unknown",
        ),
        pytest.param(
            *_P,
            {"ood_distance": 2},
            r"settings\['ood_distance'\]",
            id="ood_distance-int",
        ),
        pytest.param(
            *_P,
            {"cov_reg_type": "typo"},
            _FILE_COV_REG_TYPE,
            id="cov_reg_type-unknown",
        ),
        pytest.param(
            *_P,
            {"cov_reg_type": 5},
            _FILE_COV_REG_TYPE,
            id="cov_reg_type-int",
        ),
        pytest.param(
            *_P,
            {"cov_reg_type": "shared", "pred_cov_type": "unit"},
            _FILE_COV_REG_TYPE,
            id="cov_reg_type-shared-unit-both",
        ),
        pytest.param(*_G, {"device": "meta"}, "device", id="gp-meta"),
        pytest.param(*_P, {"epsilon": "1e-5"}, _FILE_EPSILON, id="epsilon-str"),
        pytest.param(*_P, {"epsilon": float("nan")}, _FILE_EPSILON, id="epsilon-nan"),
        pytest.param(*_P, {"epsilon": -1.0}, _FILE_EPSILON, id="epsilon-negative"),
        pytest.param(*_P, {"epsilon": 1e-46}, _FILE_EPSILON, id="epsilon-0-in-float32"),
        pytest.param(*_P, {"epsilon": 1e39}, _FILE_EPSILON, id="epsilon-1e39"),
        pytest.param(*_P, {"epsilon": 1e308}, _FILE_EPSILON, id="epsilon-1e308"),
    ],
)
def test_file_supplied_setting_values_are_type_checked(
    tmp_path, monkeypatch, train, cls, settings, message
) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    ckpt["settings"].update(settings)
    _model_file.write(path, ckpt)
    monkeypatch.setattr(cls, "__init__", _refuse_construction)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match=message) as err:
            loader(path)
        assert len(str(err.value)) < 1000


@pytest.mark.parametrize(
    "train_summary, message",
    [
        ({"modelType": _HUGE}, "Unknown model type"),
        ([1, 2], "malformed train_summary"),
        ({"modelType": 5}, "malformed train_summary"),
        ({}, "malformed train_summary"),
        (..., "malformed train_summary"),
    ],
    ids=["unknown-type", "list", "non-str-type", "no-type", "missing"],
)
def test_load_equine_model_bounds_train_summary_errors(
    tmp_path, train_summary, message
) -> None:
    model, _ = train_protonet(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, train_summary=train_summary)
    with pytest.raises(ValueError, match=message) as err:
        eq.load_equine_model(path)
    assert len(str(err.value)) < 1000


def _first_nan(tensor: torch.Tensor) -> None:
    tensor.view(-1)[0] = float("nan")


_RESAVE = (
    r"; the file was not written by save\(\) or was changed after\. Save the model"
)
_EXAMPLE = r"input_example is not a tensor of shape \(0, \.\.\.\) .*" + _RESAVE


@pytest.mark.parametrize(
    "train, cls, change, message",
    [
        pytest.param(
            *_P,
            lambda ckpt: ckpt["train_summary"].pop("modelType"),
            r"malformed train_summary \(.*\)" + _RESAVE,
            id="train-summary-without-model-type",
        ),
        pytest.param(
            *_G,
            lambda ckpt: ckpt.update(train_summary=[1, 2]),
            r"malformed train_summary \(.*\)" + _RESAVE,
            id="train-summary-not-a-dict",
        ),
        pytest.param(
            *_G,
            lambda ckpt: _first_nan(ckpt["laplace_model_save"]["beta.weight"]),
            r"laplace_model_save\['beta.weight'\] holds NaN .*; train a new model",
            id="nan-laplace-weight",
        ),
        pytest.param(
            *_P,
            lambda ckpt: ckpt.update(
                model_head_save={
                    "weight": torch.full((3, 3), torch.nan),
                    "bias": torch.zeros(3),
                }
            ),
            r"model_head_save\['weight'\] holds NaN .*; train a new model",
            id="nan-head-weight",
        ),
        pytest.param(
            *_G,
            lambda ckpt: _first_nan(ckpt["laplace_model_save"]["rff.W"]),
            r"laplace_model_save\['rff.W'\] holds NaN .*; train a new model",
            id="nan-laplace-buffer",
        ),
        pytest.param(
            *_P,
            lambda ckpt: ckpt["support"].pop(0),
            r"outlier_kde has labels \[0, 1, 2\] and its support \[1, 2\]" + _RESAVE,
            id="kde-label-not-in-support",
        ),
        pytest.param(
            *_P,
            lambda ckpt: ckpt["outlier_kde"].pop(0),
            r"outlier_kde has labels \[1, 2\] and its support \[0, 1, 2\]" + _RESAVE,
            id="support-label-without-kde",
        ),
        pytest.param(
            *_G,
            lambda ckpt: ckpt.update(num_data=4 * ckpt["num_data"]),
            r"\['seen_data'\] \(120\) is not above its num_data \(480\) .*" + _RESAVE,
            id="num-data-above-seen-data",
        ),
        pytest.param(
            *_G,
            lambda ckpt: ckpt["laplace_model_save"].update(seen_data=torch.tensor(1.0)),
            r"laplace_model_save does not match .*'seen_data' is floating.*" + _RESAVE,
            id="stored-dtype",
        ),
        *(
            pytest.param(
                *_G,
                lambda c, v=v: c.update(input_example=v),
                _EXAMPLE,
                id=k,
            )
            for k, v in {
                "input_example-rows": torch.zeros(1, 6),
                "input_example-0-d": torch.tensor(0.0),
                "input_example-complex": torch.zeros(0, 6, dtype=torch.complex64),
            }.items()
        ),
        pytest.param(
            *_G,
            lambda c: c.update(input_example=torch.zeros(0, 6, dtype=torch.uint16)),
            r"header is malformed \(a torch.uint16 tensor, which save\(\) never "
            r"writes\)" + _RESAVE,
            id="input_example-uint16",
            marks=NEEDS_UINT16_SAVE,
        ),
        *(
            pytest.param(
                *train_and_cls,
                lambda c, v=v: c.update(embedding_buffer_dtypes=v),
                r"embedding_buffer_dtypes is malformed \(expected a dict from buffer "
                r"names to bfloat16, float16, float32, float64\)" + _RESAVE,
                id=f"embedding-buffer-dtypes-{k}",
            )
            for k, v, train_and_cls in (
                ("a-list", [], _P),
                ("int-name", {1: "float32"}, _G),
                ("list-dtype", {"lin.weight": []}, _P),
                ("int64", {"lin.weight": "int64"}, _G),
            )
        ),
        *(
            pytest.param(
                *train_and_cls,
                lambda c, edit=edit: c.update(
                    support_embeddings=edit(c["support_embeddings"])
                ),
                r"support_embeddings are not one finite floating-point row of "
                rf"{width} features for each example of its support, under the support's "
                r"labels in their order" + _RESAVE,
                id=f"{kind}-support-embeddings-{k}",
            )
            for k, edit in {
                "a-list": lambda e: list(e.values()),
                "none": lambda e: None,
                "fewer-labels": lambda e: {0: e[0], 1: e[1]},
                "other-labels": lambda e: {0: e[0], 1: e[1], 7: e[2]},
                "another-order": lambda e: dict(reversed(e.items())),
                "a-number": lambda e: {**e, 1: 1.0},
                "fewer-rows": lambda e: {**e, 1: e[1][1:]},
                "narrower": lambda e: {k: rows[:, 1:] for k, rows in e.items()},
                "one-row": lambda e: {**e, 1: e[1][0]},
                "integers": lambda e: {**e, 1: e[1].long()},
                "nan": lambda e: _first_nan(e[1]) or e,
                "infinite": lambda e: {**e, 1: torch.full_like(e[1], -torch.inf)},
            }.items()
            for kind, train_and_cls, width in (("protonet", _P, 3), ("gp", _G, 16))
        ),
    ],
)
def test_a_changed_file_is_refused_naming_a_repair_that_loads(
    tmp_path, monkeypatch, train, cls, change, message
) -> None:
    """A file changed after save() is refused by both loaders, naming the entry and
    the repair; the model trained again and saved to that path loads and predicts
    as it does."""
    model, X = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    change(ckpt)
    with monkeypatch.context() as patch:
        patch.setattr(_model_file, "_DTYPES", _model_file._DTYPES | {torch.uint16})
        _model_file.write(path, ckpt)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match=message):
            loader(path)
    model, X = train(BasicEmbeddingModel(6, 3))
    model.save(path)
    for loader in (cls.load, eq.load_equine_model):
        assert_same(model, loader(path), X)


def test_a_gp_file_holding_a_float8_weight_is_refused_as_malformed(tmp_path) -> None:
    """A GP file whose Laplace ``beta.weight`` is rewritten as float8 with the
    safetensors library is refused by both loaders, naming the dtype."""
    model, _ = train_gp(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    with safe_open(path, "pt") as file:
        metadata = file.metadata()
        tensors = {name: file.get_tensor(name) for name in file.keys()}
    laplace = json.loads(metadata["equine"])["laplace_model_save"]
    name = laplace["beta.weight"]["__tensor__"]
    tensors[name] = tensors[name].to(torch.float8_e5m2)
    save_file(tensors, path, metadata=metadata)
    for loader in (eq.EquineGP.load, eq.load_equine_model):
        with pytest.raises(
            ValueError,
            match=r"header is malformed \(a torch.float8_e5m2 tensor, which save\(\) "
            r"never writes\)" + _RESAVE,
        ):
            loader(path)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_save_reports_a_file_it_would_not_read_back_as_a_bug(
    tmp_path, monkeypatch, train, cls
) -> None:
    """When the encoder writes JSON that the reader refuses, save raises a ValueError
    naming the reader's reason and an EQUINE bug, and writes nothing."""
    model, _ = train(BasicEmbeddingModel(6, 3))
    encode = _model_file.encode

    def unreadable(checkpoint):
        tensors, metadata = encode(checkpoint)
        return tensors, {**metadata, "equine": '{"x": {"__size__": [-1]}}'}

    monkeypatch.setattr(_model_file, "encode", unreadable)
    with pytest.raises(
        ValueError,
        match=r"^Cannot save: the model file would not read back as written \(a "
        r"__size__ tag that is not a list of sizes\); nothing was written\. This is a "
        r"bug in EQUINE: please report it",
    ):
        model.save(str(tmp_path / "m.eq"))
    assert os.listdir(tmp_path) == []


@eq.embedding_architecture("equine.tests.matmul_buffer")
class _MatmulBuffer(torch.nn.Module):
    """A linear layer whose output is multiplied by a non-persistent buffer."""

    def __init__(self, d: int = 6) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(d, 3)
        self.register_buffer("buffer", torch.eye(3), persistent=False)

    def forward(self, x):
        return self.lin(x) @ self.buffer


@eq.embedding_architecture("equine.tests.scaling_buffer")
class _ScalingBuffer(_MatmulBuffer):
    """A linear layer whose output is scaled elementwise by a non-persistent buffer."""

    def __init__(self, d: int = 6) -> None:
        super().__init__(d)
        self.buffer = torch.full((1,), 2.0)

    def forward(self, x):
        return self.lin(x) * self.buffer


@eq.embedding_architecture("equine.tests.float64_buffer")
class _Float64Buffer(_MatmulBuffer):
    """``_MatmulBuffer`` whose constructor makes the buffer float64."""

    def __init__(self, d: int = 6) -> None:
        super().__init__(d)
        self.buffer = self.buffer.double()

    def forward(self, x):
        return (self.lin(x).double() @ self.buffer).float()


@eq.embedding_architecture("equine.tests.cast_buffer")
class _CastBuffer(_MatmulBuffer):
    """``_MatmulBuffer`` whose forward casts the buffer to the weights' dtype."""

    def forward(self, x):
        return self.lin(x) @ self.buffer.to(self.lin.weight.dtype)


@eq.embedding_architecture("equine.tests.float8_buffer")
class _Float8Buffer(_CastBuffer):
    """``_CastBuffer`` whose constructor makes the buffer float8, a dtype a model
    file does not store."""

    def __init__(self, d: int = 6) -> None:
        super().__init__(d)
        self.buffer = self.buffer.to(torch.float8_e4m3fn)


@eq.embedding_architecture("equine.tests.linear_only")
class _LinearOnly(torch.nn.Module):
    """The ``lin`` layer of ``_MatmulBuffer``, without the buffer."""

    def __init__(self, d: int = 6) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(d, 3)

    def forward(self, x):
        return self.lin(x)


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize(
    "build, saved, loaded",
    [
        (_MatmulBuffer, torch.float64, torch.float32),
        (_ScalingBuffer, torch.float64, torch.float32),
        (_Float64Buffer, torch.float32, torch.float32),
        (_MatmulBuffer, torch.float32, torch.float64),
        (_Float8Buffer, torch.float32, torch.float32),
    ],
    ids=[
        "matmul-f64",
        "elementwise-f64",
        "f64-by-constructor",
        "matmul-f32-load-f64",
        "float8-by-constructor",
    ],
)
def test_a_non_persistent_buffer_loads_in_the_dtype_it_was_saved_in(
    tmp_path, train, cls, build, saved, loaded
) -> None:
    """A floating non-persistent buffer of the embedding of a model built and trained
    under the default dtype ``saved`` loads, through both loaders under the default
    dtype ``loaded``, in the dtype it had at save, also when the constructor gives it
    float64 or float8; the loaded model predicts as the saved one."""
    with golden_dtype(saved):
        model, X = train(build())
    path = str(tmp_path / "m.eq")
    model.save(path)
    with golden_dtype(loaded):
        for loader in (cls.load, eq.load_equine_model):
            reloaded = loader(path)
            buffer = reloaded.embedding_model.buffer
            assert buffer.dtype == model.embedding_model.buffer.dtype
            assert_same(model, reloaded, X)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_supplied_embedding_model_takes_the_recorded_buffer_dtypes(
    tmp_path, train, cls
) -> None:
    """A float64 model's file loads, through both loaders, into an
    ``embedding_model=`` built under the float32 default: its non-persistent buffer
    takes the recorded float64, and the model predicts as the saved one."""
    with golden_dtype(torch.float64):
        model, X = train(_MatmulBuffer())
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (cls.load, eq.load_equine_model):
        reloaded = loader(path, embedding_model=_MatmulBuffer())
        assert reloaded.embedding_model.buffer.dtype == torch.float64
        assert_same(model, reloaded, X)


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize(
    "device",
    [
        pytest.param(device, marks=[] if device == "cpu" else [pytest.mark.accelerator])
        for device in available_devices()
    ],
)
def test_a_supplied_embedding_model_without_a_recorded_buffer_loads(
    tmp_path, train, cls, device
) -> None:
    """A file recording a float64 non-persistent embedding buffer loads, through
    both loaders and on each device, into an ``embedding_model=`` without that
    buffer, and predicts as the saved model."""
    model, X = train(_CastBuffer())
    model.embedding_model.buffer = model.embedding_model.buffer.double()
    path = str(tmp_path / "m.eq")
    model.save(path)
    expected = model.predict(X[:8])
    for loader in (cls.load, eq.load_equine_model):
        reloaded = loader(path, device, embedding_model=_LinearOnly())
        assert dict(reloaded.embedding_model.named_buffers()) == {}
        assert_predictions_close(expected, reloaded.predict(X[:8]))


@eq.embedding_architecture("equine.tests.mixed_buffers")
class _MixedBuffers(_MatmulBuffer):
    """``_MatmulBuffer`` with a persistent buffer and an integer non-persistent one."""

    def __init__(self, d: int = 6) -> None:
        super().__init__(d)
        self.register_buffer("kept", torch.ones(3))
        self.register_buffer(
            "count", torch.zeros((), dtype=torch.long), persistent=False
        )


def _dtypes(module: torch.nn.Module) -> dict[str, torch.dtype]:
    tensors = [*module.named_parameters(), *module.named_buffers()]
    return {name: tensor.dtype for name, tensor in tensors}


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_embedding_buffer_dtypes_holds_floating_non_persistent_buffers_only(
    tmp_path, train, cls
) -> None:
    """``save`` writes ``embedding_buffer_dtypes`` for the floating non-persistent
    buffers of the embedding only, and none for an embedding without them. Names in
    it of a parameter, of a persistent or integer buffer, or of no tensor of the
    embedding leave the loaded model as the file without them does."""
    path = str(tmp_path / "m.eq")
    train(BasicEmbeddingModel(6, 3))[0].save(path)
    assert "embedding_buffer_dtypes" not in _model_file.read(path)
    model, X = train(_MixedBuffers())
    model.save(path)
    assert _model_file.read(path)["embedding_buffer_dtypes"] == {"buffer": "float32"}
    names = ("lin.weight", "kept", "count", "absent")
    _rewrite(path, embedding_buffer_dtypes=dict.fromkeys(names, "float16"))
    for loader in (cls.load, eq.load_equine_model):
        reloaded = loader(path)
        assert _dtypes(reloaded.embedding_model) == _dtypes(model.embedding_model)
        assert_same(model, reloaded, X)


def test_a_file_whose_counters_have_4300_digits_is_refused_in_a_short_message(
    tmp_path,
) -> None:
    """A GP file whose num_data and train_batch_size have 4,300 digits, Python's
    default limit for converting an int to text, with seen_data not above their
    difference, is refused by both loaders in under 1,000 characters showing the
    first 80 digits of each; the model saved again loads."""
    model, X = train_gp(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, num_data=9 * 10**4299, train_batch_size=10**4299)
    shown = r"num_data \(90{79}\.\.\.\(truncated\)\) minus its train_batch_size "
    for loader in (eq.EquineGP.load, eq.load_equine_model):
        with pytest.raises(
            ValueError, match=shown + r"\(10{79}\.\.\.\(truncated\)\)" + _RESAVE
        ) as err:
            loader(path)
        assert len(str(err.value)) < 1000
    model.save(path)
    for loader in (eq.EquineGP.load, eq.load_equine_model):
        assert_same(model, loader(path), X)


def _support_of_width_7(ckpt: dict) -> None:
    ckpt["support"] = {label: torch.zeros(10, 7) for label in ckpt["support"]}


_SAVE_AGAIN = _RESAVE + r" again from the code that built it\.$"


@eq.embedding_architecture("equine.tests.mean_of_features")
class MeanOfFeatures(torch.nn.Module):
    """A linear map of each example's mean feature, which reads examples of any
    width."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(1, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.mean(-1, keepdim=True))


def _narrow_second_class(model) -> None:
    """Cut the examples of the support's second class to one feature fewer in the
    dictionary get_support() returns."""
    support = model.get_support()
    label = list(support)[1]
    support[label] = support[label][:, :-1]


def _unreadable_class(name: str) -> str:
    return (
        r"the embedding model raised on the first example of class 1 of the support "
        r"\(RuntimeError: .*\); save once it embeds the support, refitting a support "
        rf"it cannot read with {name}\.update_support\.$"
    )


def _shapes(name: str) -> str:
    return (
        r"class 1 of the support holds examples of another shape than class 0's; "
        rf"refit it with {name}\.update_support\.$"
    )


def _refit_gp(model) -> None:
    model.update_support(*_dataset()[0].tensors, support_size=10)


def _refit_protonet(model) -> None:
    model.update_support(*_dataset()[0].tensors, calib_frac=0.2)


@pytest.mark.parametrize(
    "train, loaders, change, message",
    [
        pytest.param(
            train_gp,
            (eq.EquineGP.load, eq.load_equine_model),
            lambda ckpt: ckpt["laplace_model_save"].update(
                {"beta.weight": torch.zeros(3, 5)}
            ),
            r"laplace_model_save does not match the model its settings .*"
            + _SAVE_AGAIN,
            id="laplace-shape",
        ),
        pytest.param(
            train_gp,
            (eq.EquineGP.load, eq.load_equine_model),
            lambda ckpt: ckpt.update(train_batch_size=ckpt["num_data"] + 1),
            r"train_batch_size is larger than its num_data" + _SAVE_AGAIN,
            id="batch-size",
        ),
        pytest.param(
            train_gp,
            (eq.EquineGP.load, eq.load_equine_model),
            _support_of_width_7,
            r"rebuilt from the model file's support .*" + _SAVE_AGAIN,
            id="gp-support",
        ),
        pytest.param(
            train_protonet,
            (eq.EquineProtonet.load, eq.load_equine_model),
            _support_of_width_7,
            r"rebuilt from class 0 of the model file's support .*" + _SAVE_AGAIN,
            id="protonet-support",
        ),
        pytest.param(
            train_protonet,
            (eq.EquineProtonet.load, eq.load_equine_model),
            lambda ckpt: (
                ckpt.pop("support_embeddings"),
                ckpt["support"].update({1: ckpt["support"][1].long()}),
            ),
            r"rebuilt from class 1 of the model file's support \(RuntimeError: .*"
            + _SAVE_AGAIN,
            id="protonet-second-class",
        ),
        pytest.param(
            train_protonet,
            (eq.EquineProtonet.load, eq.load_equine_model),
            lambda ckpt: ckpt["settings"].update(bogus=1),
            r"does not accept, e\.g\. 'bogus'; load the file with the EQUINE version "
            r"that wrote it, or save the model again from the code that built it\.$",
            id="unknown-key",
        ),
        pytest.param(
            train_protonet,
            (eq.load_equine_model,),
            lambda ckpt: ckpt["train_summary"].update(modelType="Other"),
            r"Unknown model type 'Other'; load the file with the load\(\) of the "
            r"class that saved it\.$",
            id="model-type",
        ),
        pytest.param(
            train_protonet,
            (eq.EquineProtonet.load, eq.load_equine_model),
            lambda ckpt: ckpt.update(
                support={0: ckpt["support"][0]}, outlier_kde={0: ckpt["outlier_kde"][0]}
            ),
            r"holds one class; .* Save a model whose support holds 2 classes or "
            r"more\.$",
            id="one-class",
        ),
    ],
)
def test_a_refused_file_names_a_repair(
    tmp_path, train, loaders, change, message
) -> None:
    """Each refusal of a changed file ends with a repair: save the model again from
    the code that built it (which
    ``test_a_changed_file_is_refused_naming_a_repair_that_loads`` follows), or one
    specific to the entry."""
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    change(ckpt)
    _model_file.write(path, ckpt)
    for loader in loaders:
        with pytest.raises(ValueError, match=message):
            loader(path)


@pytest.mark.parametrize(
    "train, loaders, message",
    [
        pytest.param(
            train_protonet,
            (eq.EquineProtonet.load, eq.load_equine_model),
            r"^The model could not be rebuilt from the model file's support "
            r"\(RuntimeError: to\(\) refused\)" + _SAVE_AGAIN,
            id="protonet",
        ),
        pytest.param(
            train_gp,
            (eq.EquineGP.load, eq.load_equine_model),
            r"^Could not build EquineGP from the model file's settings "
            r"\(RuntimeError: to\(\) refused\)\.$",
            id="gp",
        ),
    ],
)
def test_an_embedding_whose_to_raises_at_load_is_refused_by_both_loaders(
    tmp_path, train, loaders, message
) -> None:
    """A registered embedding whose own ``to`` raises after the model is saved is
    refused by both loaders with a ValueError naming the support (Protonet) or the
    settings (GP)."""
    refuse = []

    @eq.embedding_architecture("equine.tests.refusing_to")
    class RefusingTo(torch.nn.Module):
        def __init__(self, in_features: int, out_features: int) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(in_features, out_features)

        def to(self, *args, **kwargs):
            if refuse:
                raise RuntimeError("to() refused")
            return super().to(*args, **kwargs)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x)

    model, _ = train(RefusingTo(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    refuse.append(True)
    for loader in loaders:
        with pytest.raises(ValueError, match=message):
            loader(path)


@pytest.mark.parametrize(
    "train, change, message, repair",
    [
        pytest.param(
            train_gp,
            lambda model: setattr(model, "train_summary", {}),
            r"train_summary must be a dictionary with a string 'modelType'.* set it "
            r"to a dictionary whose 'modelType' is the model's class name",
            lambda model: setattr(model, "train_summary", {"modelType": "EquineGP"}),
            id="train-summary-without-model-type",
        ),
        pytest.param(
            train_protonet,
            lambda model: model.model.update_support(
                OrderedDict(list(model.model.support.items())[:2])
            ),
            r"outlier_score_kde has labels \[0, 1, 2\] and the support \[0, 1\]; "
            r"refit the outlier scores with EquineProtonet.update_support",
            lambda model: model.update_support(*_dataset()[0].tensors, calib_frac=0.2),
            id="kde-label-not-in-support",
        ),
        pytest.param(
            train_protonet,
            lambda model: model.outlier_score_kde.pop(0),
            r"outlier_score_kde has labels \[1, 2\] and the support \[0, 1, 2\]; "
            r"refit the outlier scores with EquineProtonet.update_support",
            lambda model: model.update_support(*_dataset()[0].tensors, calib_frac=0.2),
            id="support-label-without-kde",
        ),
        pytest.param(
            train_gp,
            _narrow_second_class,
            _unreadable_class("EquineGP"),
            _refit_gp,
            id="gp-second-class-unreadable",
        ),
        pytest.param(
            train_protonet,
            _narrow_second_class,
            _unreadable_class("EquineProtonet"),
            _refit_protonet,
            id="protonet-second-class-unreadable",
        ),
        pytest.param(
            lambda _: train_gp(MeanOfFeatures(3)),
            _narrow_second_class,
            _shapes("EquineGP"),
            _refit_gp,
            id="gp-second-class-narrower",
        ),
        pytest.param(
            lambda _: train_protonet(MeanOfFeatures(3)),
            _narrow_second_class,
            _shapes("EquineProtonet"),
            _refit_protonet,
            id="protonet-second-class-narrower",
        ),
        *(
            pytest.param(
                train,
                lambda model, name=name, stale=stale: setattr(model, name, stale),
                rf"model\.{name} \({stale}\) is not the model's {size}; assign {size}, "
                r"then save\.$",
                lambda model, name=name, size=size: setattr(model, name, size),
                id=f"{name}-assigned-{stale!r}",
            )
            for train, name, stale, size in (
                (train_gp, "num_deep_features", 4, 3),
                (train_gp, "num_random_features", 8, 16),
                (train_protonet, "emb_out_dim", 0, 3),
                (train_protonet, "emb_out_dim", 3.0, 3),
                (train_gp, "num_outputs", 2, 3),
            )
        ),
        *(
            pytest.param(
                train_gp,
                lambda model, name=name, value=value: setattr(model.model, name, value),
                rf"model\.model\.{name} \({re.escape(repr(value))}\) is not stored in a "
                rf"model file, and a loaded model has {built}; assign {built}, then save\.$",
                lambda model, name=name, built=built: setattr(model.model, name, built),
                id=f"head-{name}-{value}",
            )
            for name, value, built in (
                ("mean_field_factor", 0.5, 25),
                ("ridge_penalty", 0.5, 1),
                ("ridge_penalty", torch.ones(2), 1),
            )
        ),
        *(
            pytest.param(
                train,
                lambda model: model.embedding_model.register_forward_hook(
                    lambda module, args, out: out.unsqueeze(1)
                ),
                r"the embedding model raised on the first example of class 0 of the "
                r"support \(ValueError: The embedding model outputs shape \(1, 1, 3\) .*",
                lambda model: model.embedding_model._forward_hooks.clear(),
                id=f"{kind}-3-d-embeddings",
            )
            for kind, train in (("protonet", train_protonet), ("gp", train_gp))
        ),
        *(
            pytest.param(
                train,
                lambda model, name=name, names=names: setattr(model, name, names),
                rf"model\.{name} is the string '{names}', not a list of strings; "
                r"assign a list of strings, then save\.$",
                lambda model, name=name, names=names: setattr(model, name, list(names)),
                id=f"{kind}-string-{name}",
            )
            for kind, train in (("protonet", train_protonet), ("gp", train_gp))
            for name, names in (("feature_names", "abcdef"), ("label_names", "abc"))
        ),
        *(
            pytest.param(
                train,
                lambda model: model.train_summary.update(modelType="Equine"),
                rf"the model's train_summary\['modelType'\] is 'Equine', not its class "
                rf"'{cls.__name__}'; set it to '{cls.__name__}', then save\.$",
                lambda model: model.train_summary.update(
                    modelType=type(model).__name__
                ),
                id=f"{cls.__name__}-model-type-of-another-class",
            )
            for train, cls in (_P, _G)
        ),
        pytest.param(
            train_protonet,
            lambda model: setattr(model.model, "cov_type", "diag"),
            r"model\.model\.cov_type must be one of .*; got 'diag'\. CovType\(value\) "
            r"converts one of 'unit', 'diag', 'full'\.$",
            lambda model: setattr(model.model, "cov_type", eq.CovType("diag")),
            id="protonet-cov-type-not-a-cov-type",
        ),
    ],
)
def test_save_refuses_what_load_refuses_naming_the_repair(
    tmp_path, train, change, message, repair
) -> None:
    """A model whose train_summary has no modelType or names another class, whose
    outlier-score KDEs and support hold different labels, whose support's second
    class has examples its embedding model raises on, whose embedding model outputs an
    extra dimension, whose support's classes hold
    examples of different shapes (over an embedding model that reads both), whose
    num_deep_features, num_random_features or emb_out_dim differs from the size its
    modules have, whose feature_names or label_names is a string, whose
    model.model.cov_type is not a CovType, or whose model.model has another
    mean_field_factor or ridge_penalty than a loaded one, refuses to save and writes
    nothing; after the repair the message names it saves a file that loads and
    predicts as it does."""
    model, X = train(BasicEmbeddingModel(6, 3))
    change(model)
    path = str(tmp_path / "m.eq")
    with pytest.raises(ValueError, match="Cannot save: .*" + message):
        model.save(path)
    assert not os.path.exists(path)
    repair(model)
    model.save(path)
    for loader in (type(model).load, eq.load_equine_model):
        assert_same(model, loader(path), X)


def _epsilon_assigned_and_refitted(model) -> None:
    model.epsilon = equine.equine_protonet.DEFAULT_EPSILON
    _refit_protonet(model)


@pytest.mark.parametrize(
    "setting, value, refit, message, repair",
    [
        pytest.param(
            "epsilon",
            -1e-8,
            True,
            r"Cannot save: model\.epsilon must be 0, or a number that float32 holds as "
            r"a finite value above 0, such as 1e-5; got -1e-08; assign 0 or such a "
            r"number, refit with EquineProtonet\.update_support or train_model, then "
            r"save\.$",
            _epsilon_assigned_and_refitted,
            id="epsilon",
        ),
        pytest.param(
            "epsilon",
            "1e-5",
            False,
            r"EquineProtonet\.save: model\.model\.epsilon changed after the "
            r"covariances and outlier scores were fitted; refit them with "
            r"update_support or train_model, or assign the value each had then\.$",
            lambda model: setattr(model, "epsilon", 1e-5),
            id="epsilon-str",
        ),
        pytest.param(
            "min_kde_samples",
            0,
            True,
            r"Cannot save: model\.min_kde_samples must be a positive integer \(an int "
            r">= 1, not a bool\); got int 0\. Assign None or such an int, then save\.$",
            lambda model: setattr(model, "min_kde_samples", None),
            id="min_kde_samples",
        ),
        pytest.param(
            "min_kde_samples",
            2.5,
            True,
            r"Cannot save: model\.min_kde_samples must be a positive integer \(an int "
            r">= 1, not a bool\); got float\. Assign None or such an int, then save\.$",
            lambda model: setattr(model, "min_kde_samples", 2),
            id="min_kde_samples-float",
        ),
    ],
)
def test_a_pickled_setting_its_setter_refuses_is_refused_at_save(
    tmp_path, setting, value, refit, message, repair
) -> None:
    """A Protonet given epsilon -1e-8 or "1e-5", or min_kde_samples 0 or 2.5, in
    its instance dict, as a pickle made without the setters holds them, and
    refitted (but not with "1e-5"), then unpickled, refuses to save with the same
    ValueError with and without contracts, naming the setting and the repair, and
    writes nothing; after the repair it saves a file that loads and predicts as it
    does."""
    model, X = train_protonet(BasicEmbeddingModel(6, 3))
    vars(model.model if setting == "epsilon" else model)[setting] = value
    if refit:
        _refit_protonet(model)
    model = pickle.loads(pickle.dumps(model))
    path = str(tmp_path / "m.eq")
    with pytest.raises(ValueError, match="^" + message):
        model.save(path)
    assert not os.path.exists(path)
    repair(model)
    model.save(path)
    for loader in (eq.EquineProtonet.load, eq.load_equine_model):
        assert_same(model, loader(path), X)


@pytest.mark.parametrize(
    "value",
    [np.float32(1e-5), torch.tensor(1e-5), torch.tensor([1e-5])],
    ids=["numpy-float32", "tensor", "one-element-tensor"],
)
@pytest.mark.parametrize("pickled", [False, True], ids=["assigned", "pickled"])
def test_the_float32_form_of_the_fitted_epsilon_is_refused_as_changed_until_reassigned(
    tmp_path, value, pickled
) -> None:
    """A Protonet fitted with epsilon 1e-5, then given its float32 form as a numpy
    float32 or a tensor, assigned or held in its instance dict as a pickle made
    without the setter holds it, refuses to predict and save naming
    model.model.epsilon as changed; after ``model.model.epsilon = 1e-5`` it
    predicts and saves a file that loads and predicts as it does."""
    model, X = train_protonet(BasicEmbeddingModel(6, 3))
    if pickled:
        vars(model.model)["epsilon"] = value
        model = pickle.loads(pickle.dumps(model))
    else:
        model.model.epsilon = value
    path = str(tmp_path / "m.eq")
    changed = r"model\.model\.epsilon changed after the covariances and outlier scores"
    with pytest.raises(ValueError, match=r"^EquineProtonet\.predict: " + changed):
        model.predict(X[:8])
    with pytest.raises(ValueError, match=r"^EquineProtonet\.save: " + changed):
        model.save(path)
    assert not os.path.exists(path)
    model.model.epsilon = 1e-5
    model.save(path)
    for loader in (eq.EquineProtonet.load, eq.load_equine_model):
        assert_same(model, loader(path), X)


@pytest.mark.parametrize(
    "value",
    [0, np.float32(1e-5), torch.tensor(1e-5), torch.tensor([1e-5])],
    ids=["int", "numpy-float32", "tensor", "one-element-tensor"],
)
def test_a_pickled_epsilon_the_fit_used_is_restored_as_a_float(tmp_path, value) -> None:
    """A Protonet fitted with epsilon held in its instance dict as an int, a numpy
    float32 or a tensor, as a pickle made without the setter holds it, unpickles
    with that epsilon as a float, then predicts and saves a file that loads and
    predicts as it does."""
    model, X = train_protonet(BasicEmbeddingModel(6, 3))
    vars(model.model)["epsilon"] = value
    _refit_protonet(model)
    model = pickle.loads(pickle.dumps(model))
    assert type(model.model.epsilon) is float
    model.predict(X[:8])
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (eq.EquineProtonet.load, eq.load_equine_model):
        assert_same(model, loader(path), X)


@pytest.mark.parametrize("value", [1e39, 1e308])
def test_a_pickled_epsilon_float32_holds_as_infinity_is_refused_at_save(
    tmp_path, value
) -> None:
    """A Protonet whose instance dict and record of the fit hold epsilon 1e39 or
    1e308, which float32 holds as infinity, as a pickle made without the setter can
    hold them, refuses to save naming the value and the repair, and writes
    nothing."""
    model, _ = train_protonet(BasicEmbeddingModel(6, 3))
    vars(model.model)["epsilon"] = value
    model._fitted_settings = model._fit_settings()
    model = pickle.loads(pickle.dumps(model))
    path = str(tmp_path / "m.eq")
    with pytest.raises(
        ValueError,
        match=r"^Cannot save: model\.epsilon must be 0, or a number that float32 holds "
        rf"as a finite value above 0, such as 1e-5; got {re.escape(repr(value))}; "
        r"assign 0 or such a number, refit with EquineProtonet\.update_support or "
        r"train_model, then save\.$",
    ):
        model.save(path)
    assert not os.path.exists(path)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_loaded_model_records_the_loading_class_as_its_model_type(
    tmp_path, train, cls
) -> None:
    """A file saved by the class and loaded by a subclass, or saved by the subclass
    and loaded by the class, gives a model whose train_summary['modelType'] is the
    loading class's name; the loaded model saves."""

    class Subclass(cls):
        pass

    model, _ = train(BasicEmbeddingModel(6, 3))
    path, again = str(tmp_path / "m.eq"), str(tmp_path / "again.eq")
    model.save(path)
    loaded = Subclass.load(path)
    assert loaded.train_summary["modelType"] == "Subclass"
    loaded.save(again)
    loaded = cls.load(again)
    assert loaded.train_summary["modelType"] == cls.__name__
    loaded.save(path)


def test_a_gp_whose_precision_holds_infinity_loads(tmp_path) -> None:
    """A GP whose precision matrix holds an infinite value after a predict (as a
    float32 GP trained on 320,000 rows with 16 random features does once cast to
    float16) saves, loads and predicts as it does."""
    model, X = train_gp(BasicEmbeddingModel(6, 3))
    model.predict(X[:8])
    model.model.precision[0, 0] = float("inf")
    path = str(tmp_path / "m.eq")
    model.save(path)
    for loader in (eq.EquineGP.load, eq.load_equine_model):
        assert_same(model, loader(path), X)


def test_a_refused_recipe_names_a_repair_that_loads_the_file(tmp_path) -> None:
    """A file whose recipe builds a module that does not hold its embedding weights
    is refused, naming the repair; loaded with embedding_model= a module that holds
    them, it predicts as the saved model."""
    model, X = train_protonet(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    ckpt["embedding_recipe"]["kwargs"]["num_classes"] = 5
    _model_file.write(path, ckpt)
    for loader in (eq.EquineProtonet.load, eq.load_equine_model):
        with pytest.raises(
            ValueError,
            match=r"Refusing to build the embedding recipe .* Load the file with "
            r"embedding_model= a module whose parameters and buffers match",
        ):
            loader(path)
        assert_same(model, loader(path, embedding_model=BasicEmbeddingModel(6, 3)), X)


@pytest.mark.parametrize(
    "train, cls, missing",
    [
        (*_P, ["settings", "outlier_kde", "model_head_save"]),
        (*_G, ["support", "laplace_model_save", "num_data", "train_batch_size"]),
    ],
    ids=["protonet", "gp"],
)
def test_missing_checkpoint_entries_are_listed(tmp_path, train, cls, missing) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, **dict.fromkeys(missing, ...))
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="missing") as err:
            loader(path)
        assert all(repr(key) in str(err.value) for key in missing)


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize(
    "support",
    [
        [torch.zeros(10, 6)],
        {"0": torch.zeros(10, 6)},
        {0: [1.0, 2.0]},
        {True: torch.zeros(10, 6)},
        {1.5: torch.zeros(10, 6)},
        {float("inf"): torch.zeros(10, 6)},
        {0: torch.zeros(10, 6), 1: torch.zeros(10, 6), 2: torch.zeros(10, 7)},
        {0: torch.zeros(10, 6), 1: torch.zeros(10), 2: torch.zeros(10, 6)},
        {0: torch.tensor(1.0)},
    ],
    ids=[
        "list",
        "str-key",
        "not-a-tensor",
        "bool-key",
        "fraction",
        "inf",
        "later-label-wider",
        "later-label-flat",
        "no-rows",
    ],
)
def test_malformed_support_is_refused(tmp_path, train, cls, support) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, support=support)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="support is malformed"):
            loader(path)


def test_protonet_empty_support_is_refused(tmp_path) -> None:
    model, _ = train_protonet(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, support={})
    for loader in (eq.EquineProtonet.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="support is empty"):
            loader(path)


def test_protonet_support_step_failures_are_value_errors(tmp_path, monkeypatch) -> None:
    """Anything that fails while the support is processed, once the file's embedding
    or the embedding_model passed has embedded it, is reported as a bounded
    ValueError for the file."""
    model, _ = train_protonet(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)

    def explode(self) -> None:
        raise RuntimeError("x" * 100_000)

    monkeypatch.setattr(equine.equine_protonet.Protonet, "compute_prototypes", explode)
    for loader in (eq.EquineProtonet.load, eq.load_equine_model):
        for embedding in (None, BasicEmbeddingModel(6, 3)):
            with pytest.raises(
                ValueError, match="^The model could not be rebuilt"
            ) as err:
                loader(path, embedding_model=embedding)
            assert len(str(err.value)) < 1000


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_weight_load_error_without_a_message_is_named_by_its_type(
    tmp_path, monkeypatch, train, cls
) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)

    def silent(self, *args, **kwargs):
        raise RuntimeError()

    monkeypatch.setattr(BasicEmbeddingModel, "load_state_dict", silent)
    with pytest.raises(ValueError, match="stored in the file: RuntimeError"):
        cls.load(path)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_an_error_without_a_message_is_named_by_its_type(
    tmp_path, monkeypatch, train, cls
) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)

    def silent(self, x):
        raise RuntimeError()

    monkeypatch.setattr(BasicEmbeddingModel, "forward", silent)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match=r"\(RuntimeError\)") as err:
            loader(path)
        assert "RuntimeError: " not in str(err.value)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"num_data": 0, "train_batch_size": 0}, "num_data must be a positive"),
        ({"num_data": "120"}, "num_data must be a positive"),
        ({"num_data": 1.5}, "num_data must be a positive"),
        ({"train_batch_size": True}, "train_batch_size must be a positive"),
        ({"train_batch_size": -32}, "train_batch_size must be a positive"),
        ({"num_data": 10, "train_batch_size": 32}, "larger than its num_data"),
    ],
    ids=["untrained", "num-data-str", "num-data-float", "bool", "negative", "batch"],
)
def test_gp_malformed_training_sizes_are_refused_before_construction(
    tmp_path, monkeypatch, changes, message
) -> None:
    model, _ = train_gp(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, **changes)
    monkeypatch.setattr(eq.EquineGP, "__init__", _refuse_construction)
    for loader in (eq.EquineGP.load, eq.load_equine_model):
        with pytest.raises(ValueError, match=message) as err:
            loader(path)
        assert len(str(err.value)) < 1000


def _kde_state(n: int = 20) -> dict:
    torch.manual_seed(0)
    return {"dataset": torch.rand(1, n, dtype=torch.float64), "bw_factor": 0.5}


@pytest.mark.parametrize(
    "outlier_kde",
    [
        [1, 2],
        {"0": _kde_state()},
        {True: _kde_state()},
        {0.5: _kde_state()},
        {0: torch.zeros(3)},
        {0: {"bw_factor": 0.5}},
        {0: {**_kde_state(), "extra": 1}},
        {0: {"dataset": [0.1, 0.2, 0.3], "bw_factor": 0.5}},
        {0: {"dataset": torch.rand(1, 2, 3), "bw_factor": 0.5}},
        {0: {"dataset": torch.rand(2, 10), "bw_factor": 0.5}},
        {0: {"dataset": torch.rand(1, 10), "bw_factor": True}},
        {0: {"dataset": torch.rand(1, 10), "bw_factor": "0.5"}},
        {0: {"dataset": torch.rand(1, 10), "bw_factor": -1.0}},
        {0: {"dataset": torch.rand(1, 1), "bw_factor": 0.5}},
        {0: {"dataset": torch.rand(1, 10), "bw_factor": _HUGE}},
        {0: {"dataset": torch.rand(1, 10), "bw_factor": 10**400}},
        {0: {"dataset": torch.rand(1, 10), "bw_factor": float("inf")}},
    ],
    ids=[
        "list",
        "str-label",
        "bool-label",
        "fraction-label",
        "not-a-dict",
        "no-dataset",
        "extra-key",
        "dataset-not-a-tensor",
        "dataset-3d",
        "dataset-2-rows",
        "bw-bool",
        "bw-str",
        "bw-negative",
        "kde-fails",
        "bw-huge-str",
        "bw-huge-int",
        "bw-inf",
    ],
)
def test_malformed_outlier_kde_is_refused(tmp_path, outlier_kde) -> None:
    model, _ = train_protonet(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, outlier_kde=outlier_kde)
    for loader in (eq.EquineProtonet.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="outlier_kde") as err:
            loader(path)
        assert len(str(err.value)) < 1000


def test_outlier_kde_accepts_a_1d_dataset(tmp_path) -> None:
    model, _ = train_protonet(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    for state in ckpt["outlier_kde"].values():
        state["dataset"] = state["dataset"].reshape(-1).clone()
    _model_file.write(path, ckpt)
    eq.EquineProtonet.load(path)


@pytest.mark.parametrize("train, cls", TRAINERS)
@pytest.mark.parametrize("key", ["feature_names", "label_names"])
def test_top_level_names_are_type_checked(tmp_path, train, cls, key) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(path, **{key: {"a": 1}})
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match=key):
            loader(path)


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
@pytest.mark.parametrize("train, cls", TRAINERS)
def test_a_device_this_machine_lacks_is_refused(tmp_path, train, cls) -> None:
    model, X = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)
    _rewrite(
        path,
        settings={**_model_file.read(path)["settings"], "device": "cuda"},
    )
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match="not available on this machine"):
            loader(path)
    for loader in (cls.load, eq.load_equine_model):
        reloaded = loader(
            path, device="cpu"
        )  # the caller's device= replaces the file's
        assert reloaded.device == "cpu"
        assert_same(model, reloaded, X)


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_constructor_failures_are_bounded_value_errors(
    tmp_path, monkeypatch, train, cls
) -> None:
    model, _ = train(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "m.eq")
    model.save(path)

    def explode(self, *args, **kwargs) -> None:
        raise RuntimeError("x" * 100_000)

    monkeypatch.setattr(cls, "__init__", explode)
    for loader in (cls.load, eq.load_equine_model):
        with pytest.raises(ValueError, match=cls.__name__) as err:
            loader(path)
        assert len(str(err.value)) < 1000


# --- unknown recipe -----------------------------------------------------------------


@pytest.mark.parametrize("train, cls", TRAINERS)
def test_unknown_recipe_is_actionable_in_a_fresh_interpreter(
    tmp_path, train, cls
) -> None:
    @eq.embedding_architecture("equine.tests.only_here")
    class OnlyHere(torch.nn.Module):
        def __init__(self, d: int = 6) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(d, 3)

        def forward(self, x):
            return self.lin(x)

    model, _ = train(OnlyHere())
    path = str(tmp_path / "m.eq")
    model.save(path)
    code = (
        "import sys, equine as eq\n"
        "try:\n"
        f"    eq.load_equine_model({path!r})\n"
        "except ValueError as e:\n"
        "    print(e); sys.exit(3)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 3, proc.stderr
    assert "'equine.tests.only_here'" in proc.stdout
    assert "not registered" in proc.stdout
    assert "embedding_model=" in proc.stdout


def test_protonet_file_without_ood_distance_loads_as_rmd_sqrt(tmp_path) -> None:
    model, X = train_protonet(BasicEmbeddingModel(6, 3), ood_distance="rmd_sqrt")
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    del ckpt["settings"]["ood_distance"]
    _model_file.write(path, ckpt)
    for loader in (eq.EquineProtonet.load, eq.load_equine_model):
        loaded = loader(path)
        assert loaded.ood_distance == "rmd_sqrt"
        assert_same(model, loaded, X)


def test_pickle_without_ood_distance_unpickles_as_rmd_sqrt() -> None:
    """A pickled model whose state has no ``ood_distance`` unpickles with
    ``"rmd_sqrt"`` and predicts as the model it was pickled from."""
    model, X = train_protonet(BasicEmbeddingModel(6, 3), ood_distance="rmd_sqrt")
    del model.__dict__["ood_distance"]
    restored = pickle.loads(pickle.dumps(model))
    assert restored.ood_distance == "rmd_sqrt"
    model.ood_distance = "rmd_sqrt"
    assert_same(model, restored, X)


def _pickled(model):
    return pickle.loads(pickle.dumps(model))


def _torch_saved(model):
    buffer = io.BytesIO()
    torch.save(model, buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=False)


@pytest.mark.parametrize("min_kde_samples", [None, 9], ids=["per-class", "pooled"])
@pytest.mark.parametrize("copied", [_pickled, _torch_saved])
def test_a_protonet_loaded_from_a_file_pickles(
    tmp_path, copied, min_kde_samples
) -> None:
    """A copy of a loaded model made through ``pickle`` or ``torch.save``, and the
    file that copy saves, predict as the loaded model, with a KDE per class or one
    pooled over the 8 calibration examples of each class."""
    model, X = train_protonet(
        BasicEmbeddingModel(6, 3), min_kde_samples=min_kde_samples
    )
    model.save(tmp_path / "m.eq")
    loaded = eq.load_equine_model(tmp_path / "m.eq")
    expected = loaded.predict(X)
    assert set(expected.classes.argmax(dim=1).tolist()) == {0, 1, 2}
    restored = copied(loaded)
    restored.save(tmp_path / "restored.eq")
    for other in (restored, eq.load_equine_model(tmp_path / "restored.eq")):
        out = other.predict(X)
        assert torch.equal(out.classes, expected.classes)
        assert torch.equal(out.ood_scores, expected.ood_scores)


def _shrunk_gp_checkpoint(model, name: str, size: int) -> dict:
    """``model``'s checkpoint with the setting ``name`` and the Laplace weights of that
    size cut to ``size``."""
    ckpt = model._to_checkpoint()
    ckpt["settings"][name] = size
    laplace = ckpt["laplace_model_save"]
    for key in {
        "num_classes": ("beta.weight", "beta.bias"),
        "emb_out_dim": ("random_matrix", "normalize.weight", "normalize.bias", "rff.W"),
    }[name]:
        laplace[key] = laplace[key][:size]
    laplace["random_matrix"] = laplace["random_matrix"][:, : len(laplace["rff.W"])]
    return ckpt


_TOO_SMALL = pytest.mark.parametrize(
    "name, size, message",
    [
        ("num_classes", 1, "num_classes must be at least 2, got 1"),
        (
            "emb_out_dim",
            2,
            r"emb_out_dim must be at least 3, got 2: .* has 3 or more outputs\.",
        ),
    ],
)


@_TOO_SMALL
def test_gp_file_with_a_size_too_small_is_refused(
    tmp_path, name, size, message
) -> None:
    model, _ = train_gp(BasicEmbeddingModel(6, 3))
    path = str(tmp_path / "small.eq")
    _model_file.write(path, _shrunk_gp_checkpoint(model, name, size))
    for loader in (eq.EquineGP.load, eq.load_equine_model):
        with pytest.raises(ValueError, match=message):
            loader(path)


@_TOO_SMALL
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refuses_a_gp_file_with_a_size_too_small(
    tmp_path, name, size, message
) -> None:
    from equine.upgrade import upgrade_model_file

    model, _ = train_gp(BasicEmbeddingModel(6, 3))
    ckpt = _shrunk_gp_checkpoint(model, name, size)
    del ckpt["equine_format_version"]
    del ckpt["embedding_recipe"], ckpt["embedding_state_dict"]
    ckpt["embed_jit_save"] = archive_buffer(model.embedding_model)
    old = tmp_path / "old.eq"
    torch.save(ckpt, str(old))
    before = old.read_bytes()
    with pytest.raises(ValueError, match=message):
        upgrade_model_file(str(old), BasicEmbeddingModel(6, 3))
    assert old.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["old.eq"]
