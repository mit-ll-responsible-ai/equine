# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""A move to the CPU with a cast to float64 or complex128 in one call, on both model
classes.

A model with tensors on MPS refuses it and names the two-step move; the tests follow
that move and compare with the same cast made on the CPU. The MPS tests run only
where MPS is available. On the CPU, the one-step casts work as in ``nn.Module``, and
a model whose parameters report MPS refuses each of them and is left as it was.
"""

import copy
import functools
import re

import pytest
import torch
from conftest import BasicEmbeddingModel, stored_tensors
from golden_data import CLASSES, FEATURES, separable_dataset

import equine as eq

_MODELS = pytest.mark.parametrize("name", ["gp", "protonet"])

_NEEDS_MPS = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs MPS"
)

_ONE_STEP = pytest.mark.parametrize(
    ("move", "dtype"),
    [
        pytest.param(lambda m: m.to("cpu", torch.float64), torch.float64, id="to"),
        pytest.param(
            lambda m: m.to(dtype=torch.float64, device="cpu"),
            torch.float64,
            id="to-keywords",
        ),
        pytest.param(
            lambda m: m.to(torch.zeros(1, dtype=torch.float64, device="cpu")),
            torch.float64,
            id="to-tensor",
        ),
        pytest.param(lambda m: m.type(torch.DoubleTensor), torch.float64, id="type"),
        pytest.param(
            lambda m: m.type("torch.DoubleTensor"), torch.float64, id="type-name"
        ),
        pytest.param(
            lambda m: m.to("cpu", torch.complex128), torch.complex128, id="complex128"
        ),
        pytest.param(
            lambda m: m.type("torch.ComplexDoubleTensor"),
            torch.complex128,
            id="type-complex128",
        ),
    ],
)

_REPAIRS = {
    torch.float64: ("model.cpu().double()", lambda model: model.cpu().double()),
    torch.complex128: (
        "model.cpu().to(torch.complex128)",
        lambda model: model.cpu().to(torch.complex128),
    ),
}


@functools.cache
def _trained(name: str) -> eq.Equine:
    torch.manual_seed(0)
    dataset, _, _ = separable_dataset()
    embedding = BasicEmbeddingModel(FEATURES, CLASSES)
    if name == "gp":
        gp = eq.EquineGP(embedding, CLASSES, CLASSES, num_random_features=16)
        gp.train_model(
            dataset,
            torch.nn.CrossEntropyLoss(),
            torch.optim.SGD(gp.parameters(), lr=0.05),
            num_epochs=1,
            batch_size=32,
            vis_support=True,
            support_size=10,
        )
        return gp
    protonet = eq.EquineProtonet(embedding, CLASSES)
    protonet.train_model(
        dataset,
        num_episodes=5,
        calib_frac=0.2,
        support_size=10,
        way=3,
        episode_size=30,
    )
    return protonet


def _model(name: str, dtype: torch.dtype = torch.float32) -> eq.Equine:
    """A copy of a small model trained on the CPU, cast to ``dtype``."""
    return copy.deepcopy(_trained(name)).to(dtype)


def _devices(model: eq.Equine) -> list[str]:
    """The ``device`` attributes of the model and of its inner module."""
    return [model.device, getattr(model.model, "device", "")]


def _assert_same(model: eq.Equine, expected: eq.Equine) -> None:
    """Fail unless every stored tensor of ``model`` has the device type, dtype and
    values of ``expected``'s, and the ``device`` attributes are equal."""
    tensors, wanted = stored_tensors(model), stored_tensors(expected)
    assert tensors.keys() == wanted.keys()
    for key, t in tensors.items():
        e = wanted[key]
        assert (t.device.type, t.dtype) == (e.device.type, e.dtype), key
        if t.device.type != "meta":
            assert torch.equal(t.cpu(), e.cpu()), key
    assert _devices(model) == _devices(expected)


@_NEEDS_MPS
@pytest.mark.accelerator
@_MODELS
@pytest.mark.parametrize("source", [torch.float32, torch.float16, torch.bfloat16])
@_ONE_STEP
def test_a_one_step_cast_off_mps_is_refused_and_the_named_repair_works(
    name, source, move, dtype
) -> None:
    model = _model(name, source)
    expected = copy.deepcopy(model).to(dtype)
    model.to("mps")
    before = copy.deepcopy(model)
    text, repair = _REPAIRS[dtype]
    with pytest.raises(ValueError, match=re.escape(text)):
        move(model)
    _assert_same(model, before)
    repair(model)
    _assert_same(model, expected)


@_NEEDS_MPS
@pytest.mark.accelerator
@_MODELS
@pytest.mark.parametrize(
    "move",
    [
        pytest.param(lambda m: m.cpu().double(), id="cpu-double"),
        pytest.param(lambda m: m.to("cpu"), id="cpu"),
        pytest.param(lambda m: m.to("cpu", torch.float32), id="cpu-float32"),
        pytest.param(lambda m: m.to("cpu", torch.float16), id="cpu-float16"),
        pytest.param(lambda m: m.to("cpu", torch.bfloat16), id="cpu-bfloat16"),
        pytest.param(lambda m: m.type(torch.FloatTensor), id="type-float32"),
        pytest.param(lambda m: m.to("mps", torch.float16), id="mps-float16"),
        pytest.param(lambda m: m.to("meta", torch.float64), id="meta-float64"),
    ],
)
def test_other_moves_off_mps_match_the_same_move_from_the_cpu(name, move) -> None:
    model = _model(name)
    expected = move(copy.deepcopy(model))
    move(model.to("mps"))
    _assert_same(model, expected)


@_NEEDS_MPS
@pytest.mark.accelerator
@_MODELS
@pytest.mark.parametrize(
    "move",
    [
        pytest.param(lambda m: m.to(torch.float64), id="to"),
        pytest.param(lambda m: m.type(torch.float64), id="type"),
        pytest.param(lambda m: m.double(), id="double"),
    ],
)
def test_a_float64_cast_on_mps_raises_torchs_type_error(name, move) -> None:
    model = _model(name).to("mps")
    with pytest.raises(TypeError, match="MPS"):
        move(model)


@_MODELS
@pytest.mark.parametrize(
    "default",
    [
        "cpu",
        "meta",
        pytest.param("mps", marks=[_NEEDS_MPS, pytest.mark.accelerator]),
    ],
)
@_ONE_STEP
def test_a_cpu_model_casts_in_one_call_as_nn_module_does(
    name, default, move, dtype, monkeypatch
) -> None:
    """Under the CPU, meta and MPS default devices."""
    model = _model(name)
    with torch.device(default):
        with monkeypatch.context() as patch:
            for method in ("to", "type"):
                patch.setattr(eq.Equine, method, getattr(torch.nn.Module, method))
            expected = move(copy.deepcopy(model))
        move(model)
    _assert_same(model, expected)


@_MODELS
@_ONE_STEP
def test_a_model_whose_parameters_report_mps_is_refused_and_left_as_it_was(
    name, move, dtype, monkeypatch
) -> None:
    model = _model(name)
    before = copy.deepcopy(model)
    with monkeypatch.context() as patch:
        patch.setattr(
            torch.nn.Parameter, "device", property(lambda t: torch.device("mps"))
        )
        with pytest.raises(ValueError, match=re.escape(_REPAIRS[dtype][0])):
            move(model)
    _assert_same(model, before)
