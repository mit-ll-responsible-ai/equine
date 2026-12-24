# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

import copy
import functools
import linecache
import math
import pickle
import re
import threading
import warnings
from collections import OrderedDict
from fractions import Fraction

import numpy as np
import pytest
import torch
from beartype.roar import BeartypeCallHintParamViolation
from builders import quick_protonet
from conftest import (
    LABEL_KINDS,
    BasicEmbeddingModel,
    assert_model_unchanged,
    assert_valid_prediction,
    available_devices,
    calib_frac_message,
    epochs_message,
    labels_of_kind,
    lr_message,
    model_state,
    random_dataset,
    stored_tensors,
    use_basic_embedding_model,
    use_save_load_model_tests,
)
from golden_data import CLASSES, FEATURES, golden_dtype, separable_dataset
from hypothesis import given, settings, strategies as st
from scipy.stats import gaussian_kde

import equine as eq
from equine import _model_file
from equine.equine_protonet import DEFAULT_EPSILON, Protonet


@given(
    data_shape=st.tuples(
        st.integers(min_value=1, max_value=1000),
        st.integers(min_value=1, max_value=1000),
    ),
    num_classes=st.integers(min_value=2, max_value=256),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(deadline=None)
def test_compute_embeddings(data_shape, num_classes, seed):
    torch.manual_seed(seed)
    queries = torch.rand(data_shape)
    embed_model = BasicEmbeddingModel(data_shape[1], num_classes)
    model = eq.EquineProtonet(embed_model, num_classes)
    embeddings = model.model.compute_embeddings(queries)
    assert embeddings.shape == (data_shape[0], num_classes)


_SHARED_SUPPORT_SIZES = (3, 30, 12)


def _float64_support(sizes: tuple[int, ...]) -> OrderedDict[int, torch.Tensor]:
    """A float64 support with ``sizes[k]`` rows of width 8 for class ``k``, each
    class with its own spread and mean."""
    gen = torch.Generator().manual_seed(0)
    return OrderedDict(
        (
            label,
            (1 + 2 * label) * torch.randn(n, 8, generator=gen, dtype=torch.float64)
            + label,
        )
        for label, n in enumerate(sizes)
    )


def _float64_shared_protonet(
    cov_type: eq.CovType, sizes: tuple[int, ...] = _SHARED_SUPPORT_SIZES
) -> Protonet:
    """A ``Protonet`` using ``"shared"`` in training mode, given
    ``_float64_support(sizes)`` (by default 3, 30 and 12 rows)."""
    proto = Protonet(torch.nn.Identity(), 8, cov_type, "shared", DEFAULT_EPSILON)
    proto.train()
    proto.update_support(_float64_support(sizes))
    return proto


def _class_covariances(
    proto: Protonet, cov_type: eq.CovType
) -> OrderedDict[int, torch.Tensor]:
    """The ``cov_type`` covariance of each class in ``proto``'s support."""
    return OrderedDict(
        (label, proto.compute_covariance_by_type(cov_type, embeddings))
        for label, embeddings in proto.support_embeddings.items()
    )


def _pooled_covariance(covariances: OrderedDict[int, torch.Tensor]) -> torch.Tensor:
    """The within-class scatter of the 3, 30 and 12 support rows,
    ``2 C_0 + 29 C_1 + 11 C_2``, divided by ``N - K = 45 - 3``."""
    scatter = sum(
        (n - 1) * covariance
        for n, covariance in zip(_SHARED_SUPPORT_SIZES, covariances.values())
    )
    return scatter / (sum(_SHARED_SUPPORT_SIZES) - len(_SHARED_SUPPORT_SIZES))


@pytest.mark.parametrize("cov_type", [eq.CovType.DIAGONAL, eq.CovType.FULL])
def test_shared_covariance_weights_each_class_by_its_degrees_of_freedom(
    cov_type,
) -> None:
    """The shared covariance of classes with 3, 30 and 12 support rows is
    ``(2 C_0 + 29 C_1 + 11 C_2) / 42``, in the support's dtype."""
    proto = _float64_shared_protonet(cov_type)
    covariances = _class_covariances(proto, cov_type)
    shared = proto.compute_shared_covariance(covariances, cov_type)
    assert shared.dtype == torch.float64
    torch.testing.assert_close(
        shared, _pooled_covariance(covariances), atol=1e-6, rtol=0
    )


def test_compute_shared_covariance_refuses_unit_covariance() -> None:
    """A UNIT ``cov_type`` is refused before the support is read; DIAGONAL, as
    the message asks, pools the diagonal class covariances of a support."""
    model = eq.EquineProtonet(BasicEmbeddingModel(2, 3), 3)
    class_cov_dict = OrderedDict({0: torch.ones(3), 1: torch.ones(3)})
    message = (
        "compute_shared_covariance pools DIAGONAL or FULL covariances; got "
        "CovType.UNIT. Pass CovType.DIAGONAL or CovType.FULL."
    )
    with pytest.raises(ValueError) as err:
        model.model.compute_shared_covariance(class_cov_dict, eq.CovType.UNIT)
    assert str(err.value) == message

    proto = _float64_shared_protonet(eq.CovType.DIAGONAL)
    covariances = _class_covariances(proto, eq.CovType.DIAGONAL)
    with pytest.raises(ValueError) as err:
        proto.compute_shared_covariance(covariances, eq.CovType.UNIT)
    assert str(err.value) == message
    shared = proto.compute_shared_covariance(covariances, eq.CovType.DIAGONAL)
    torch.testing.assert_close(
        shared, _pooled_covariance(covariances), atol=1e-6, rtol=0
    )


def test_compute_shared_covariance_refuses_a_label_without_support() -> None:
    """A covariance whose label is not in the support is refused; the
    covariances of the support classes, as the message asks, are pooled."""
    proto = _float64_shared_protonet(eq.CovType.DIAGONAL)
    covariances = _class_covariances(proto, eq.CovType.DIAGONAL)
    with pytest.raises(ValueError) as err:
        proto.compute_shared_covariance(
            OrderedDict({**covariances, 5: covariances[0]}), eq.CovType.DIAGONAL
        )
    assert str(err.value) == (
        "class_cov_dict has labels [5], which have no support embeddings; pass "
        "the covariances of the support classes [0, 1, 2]."
    )
    shared = proto.compute_shared_covariance(covariances, eq.CovType.DIAGONAL)
    torch.testing.assert_close(
        shared, _pooled_covariance(covariances), atol=1e-6, rtol=0
    )


def test_compute_shared_covariance_refuses_a_model_without_support() -> None:
    """A ``Protonet`` that never had ``update_support`` is refused; after
    ``update_support``, as the message asks, the same covariances are pooled."""
    support = _float64_support(_SHARED_SUPPORT_SIZES)
    proto = Protonet(
        torch.nn.Identity(), 8, eq.CovType.DIAGONAL, "shared", DEFAULT_EPSILON
    )
    proto.train()
    covariances = OrderedDict(
        (label, proto.compute_covariance_by_type(eq.CovType.DIAGONAL, rows))
        for label, rows in support.items()
    )
    with pytest.raises(ValueError) as err:
        proto.compute_shared_covariance(covariances, eq.CovType.DIAGONAL)
    assert str(err.value) == (
        "compute_shared_covariance pools the covariances of the support classes, "
        "and the model has no support; call update_support first."
    )
    proto.update_support(support)
    shared = proto.compute_shared_covariance(covariances, eq.CovType.DIAGONAL)
    torch.testing.assert_close(
        shared, _pooled_covariance(covariances), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("default", [torch.float32, torch.float64], ids=str)
def test_covariances_of_a_protonet_without_support_take_the_default_dtype(
    default,
) -> None:
    """On a ``Protonet`` that never had a support, the UNIT covariance is ones and
    the epsilon regularization adds epsilon (DIAGONAL, FULL) or nothing (UNIT), in
    the default dtype."""
    with golden_dtype(default):
        proto = Protonet(
            torch.nn.Identity(), 3, eq.CovType.UNIT, "epsilon", DEFAULT_EPSILON
        )
        ones, eye = torch.ones(3), torch.eye(3)
        regularized = {
            cov_type: proto.regularize_covariance(
                OrderedDict({0: covariance}), cov_type, "epsilon"
            )[0]
            for cov_type, covariance in (
                (eq.CovType.UNIT, ones),
                (eq.CovType.DIAGONAL, ones),
                (eq.CovType.FULL, eye),
            )
        }
        unit = proto.compute_covariance_by_type(eq.CovType.UNIT, torch.zeros(2, 3))
    expected = {
        eq.CovType.UNIT: ones,
        eq.CovType.DIAGONAL: ones + DEFAULT_EPSILON * ones,
        eq.CovType.FULL: eye + torch.diag(DEFAULT_EPSILON * ones),
    }
    for result, want in [(unit, ones), *zip(regularized.values(), expected.values())]:
        assert result.dtype == default
        assert torch.equal(result, want)


def _too_few_support_examples(total: int, classes: int) -> str:
    return (
        "compute_shared_covariance divides by the number of support examples minus "
        f"the number of classes, {total} - {classes} here; pooling needs more support "
        "examples than classes; pass the covariances of classes with at least 2 "
        "support examples."
    )


def test_compute_shared_covariance_refuses_an_empty_class_cov_dict() -> None:
    """An empty ``class_cov_dict`` (0 - 0 in the denominator) is refused; the
    covariances of the support classes, as the message asks, are pooled."""
    proto = _float64_shared_protonet(eq.CovType.DIAGONAL)
    with pytest.raises(ValueError) as err:
        proto.compute_shared_covariance(OrderedDict(), eq.CovType.DIAGONAL)
    assert str(err.value) == _too_few_support_examples(0, 0)
    covariances = _class_covariances(proto, eq.CovType.DIAGONAL)
    shared = proto.compute_shared_covariance(covariances, eq.CovType.DIAGONAL)
    torch.testing.assert_close(
        shared, _pooled_covariance(covariances), atol=1e-6, rtol=0
    )


def test_compute_shared_covariance_refuses_classes_of_one_support_example() -> None:
    """Two classes of one support example each (2 - 2 in the denominator) are
    refused; the covariance of the class with 5 support examples, as the message
    asks, pools to itself."""
    proto = _float64_shared_protonet(eq.CovType.UNIT, sizes=(1, 1, 5))
    zeros = torch.zeros(8, dtype=torch.float64)
    with pytest.raises(ValueError) as err:
        proto.compute_shared_covariance(
            OrderedDict({0: zeros, 1: zeros}), eq.CovType.DIAGONAL
        )
    assert str(err.value) == _too_few_support_examples(2, 2)
    covariance = proto.compute_covariance_by_type(
        eq.CovType.DIAGONAL, proto.support_embeddings[2]
    )
    shared = proto.compute_shared_covariance(
        OrderedDict({2: covariance}), eq.CovType.DIAGONAL
    )
    assert torch.isfinite(shared).all()
    torch.testing.assert_close(shared, covariance, atol=1e-6, rtol=0)


def test_update_support_sets_label_names() -> None:
    model, x, y = quick_protonet()
    assert model.get_label_names() is None
    model.update_support(x, y, calib_frac=0.5, label_names=["a", "b", "c"])
    assert model.get_label_names() == ["a", "b", "c"]


def test_update_support_rejects_wrong_label_names_length() -> None:
    model, x, y = quick_protonet()
    with pytest.raises(
        ValueError,
        match=r"The length of label_names \(2\) does not match the number of classes \(3\)",
    ):
        model.update_support(x, y, calib_frac=0.5, label_names=["only", "two"])


@pytest.mark.parametrize(
    "num_episodes, num_deep_features, kwargs",
    [
        pytest.param(10, 32, {}, id="unit"),
        pytest.param(
            10,
            32,
            {"cov_type": eq.CovType.DIAGONAL, "cov_reg_type": "shared"},
            id="shared_reg",
        ),
        pytest.param(
            5,
            4,
            {"cov_type": eq.CovType.FULL, "cov_reg_type": "epsilon"},
            id="full_cov",
        ),
        pytest.param(10, 32, {"use_temperature": True}, id="with_temperature"),
    ],
)
@given(random_dataset=random_dataset())
@settings(deadline=None)
def test_train_episodes(random_dataset, num_episodes, num_deep_features, kwargs):
    dataset, num_classes, train_kwargs = random_dataset
    X, Y = dataset.tensors
    embed_model = BasicEmbeddingModel(X.shape[1], num_deep_features)
    model = eq.EquineProtonet(embed_model, num_deep_features, **kwargs)
    before = model.temperature.item()
    assert before == 1.0, "init_temperature defaults to 1.0"
    train_dict = model.train_model(dataset, num_episodes=num_episodes, **train_kwargs)

    if model.use_temperature:
        assert "calib_x" in train_dict
        assert "calib_y" in train_dict
        after_train = model.temperature.item()
        assert after_train != before, "train_model(use_temperature=True) must calibrate"
        assert after_train > 0
        model.calibrate_temperature(
            train_dict["calib_x"], train_dict["calib_y"], 1, 0.01
        )
        after_calibration = model.temperature.item()
        assert after_calibration != after_train, "calibrate_temperature must move it"
        assert after_calibration > 0

    assert model.model.training is False, "Model leaves training mode"
    assert len(model.model.support) == num_classes
    # Test on multiple predictions
    assert_valid_prediction(model.predict(X), len(X), num_classes)
    # Test on single prediction
    assert len(model(X[0])) == 1, "Single prediction works"
    assert_valid_prediction(model.predict(X[0]), 1, num_classes)

    support = model.get_support()
    assert support is not None and len(support) == num_classes, (
        "Support set is correct size"
    )
    prototypes = model.get_prototypes()
    assert prototypes is not None and len(prototypes) == num_classes, (
        "Prototypes set is correct size"
    )
    model.update_support(X, Y, calib_frac=0.5)
    assert (
        model.model.support is not None and len(model.model.support) == num_classes
    ), "Support set is correct size"


# The calibrated temperature of ``_float64_protonet_with_temperature(2)``,
# pinned on the CPU with torch 2.14.1.
_BASE_CALIBRATED_TEMPERATURE = 0.8800012564399844


def _float64_protonet_with_temperature(
    num_calibration_epochs: int,
) -> eq.EquineProtonet:
    """A ``.double()`` Protonet trained on a float64 dataset under the float32 default dtype."""
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES),
        CLASSES,
        use_temperature=True,
        init_temperature=0.9,
    ).double()
    model.train_model(
        torch.utils.data.TensorDataset(x.double(), y.double()),
        num_episodes=5,
        calib_frac=0.2,
        support_size=10,
        way=3,
        episode_size=30,
        num_calibration_epochs=num_calibration_epochs,
    )
    return model


def test_temperature_restarts_rounded_through_the_default_dtype() -> None:
    """``train_model`` restarts the temperature at ``init_temperature``.

    The value is rounded to the default dtype (float32 here) and then widened to the
    buffer's: a float64 model starts calibrating from float32(0.9), not from 0.9.
    """
    assert torch.get_default_dtype() == torch.float32
    start = _float64_protonet_with_temperature(num_calibration_epochs=0).temperature
    assert start.dtype == torch.float64
    assert start.item() == float(torch.tensor(0.9, dtype=torch.float32))

    calibrated = _float64_protonet_with_temperature(num_calibration_epochs=2)
    torch.testing.assert_close(
        calibrated.temperature,
        torch.tensor([_BASE_CALIBRATED_TEMPERATURE], dtype=torch.float64),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("value", [math.nan, 1e-40, 5e-4, 1e300, 1, True], ids=str)
def test_train_model_refuses_an_init_temperature_the_constructor_refuses(value):
    """With use_temperature, train_model refuses an init_temperature that is NaN,
    below 1e-3, infinite in float32, an int or a bool before anything changes,
    naming it; after ``model.init_temperature = 1.0`` it trains."""
    model, x, y = quick_protonet(use_temperature=True)
    state, expected = model_state(model), model.predict(x)
    model.init_temperature = value
    data = torch.utils.data.TensorDataset(x, y)
    refusal = r"^model\.init_temperature must be a float from 0\.001 .* such as 1\.0"
    with pytest.raises(
        ValueError, match=rf"{refusal}, .*; got {re.escape(repr(value))}"
    ):
        model.train_model(data, 1, num_calibration_epochs=0)
    assert_model_unchanged(model, state)
    assert torch.equal(model.predict(x).classes, expected.classes)
    model.init_temperature = 1.0
    model.train_model(data, 1, num_calibration_epochs=0)
    assert model.temperature.item() == 1.0


def test_train_model_restarts_a_float16_temperature_in_float32() -> None:
    """train_model with use_temperature restarts a temperature assigned in float16
    from init_temperature 1e-3 in float32."""
    model, x, y = quick_protonet(use_temperature=True, init_temperature=1e-3)
    model.temperature = model.temperature.half()
    model.train_model(torch.utils.data.TensorDataset(x, y), 1, num_calibration_epochs=0)
    assert model.temperature.dtype == torch.float32
    assert model.temperature.item() == float(torch.tensor(1e-3))


def test_train_model_without_use_temperature_takes_any_init_temperature() -> None:
    """Without use_temperature, train_model trains a model whose init_temperature is
    5e-4 and leaves its temperature as it was."""
    model, x, y = quick_protonet()
    before = model.temperature.clone()
    model.init_temperature = 5e-4
    model.train_model(torch.utils.data.TensorDataset(x, y), 1)
    assert torch.equal(model.temperature, before)


@pytest.mark.parametrize(
    "use_temperature", [True, False], ids=["use_temperature", "no_temperature"]
)
@pytest.mark.parametrize("single", [False, True], ids=["batch", "single_example"])
def test_forward_equals_predict_classes(use_temperature, single) -> None:
    """In eval mode, ``model(X)`` equals ``predict(X).classes`` on a model whose
    temperature is 2.5: both divide the distances by it when ``use_temperature``
    is True, and neither does when it is False. ``model(X)`` records autograd."""
    model, x, _ = quick_protonet(use_temperature=use_temperature)
    model.eval()
    with torch.no_grad():
        model.temperature.fill_(2.5)
    rows = x[0] if single else x
    probabilities = model(rows)
    assert probabilities.requires_grad
    torch.testing.assert_close(
        probabilities, model.predict(rows).classes, atol=0, rtol=0
    )


@given(random_dataset=random_dataset())
@settings(deadline=None)
def test_predict_fail_before_training(random_dataset):
    dataset, num_classes, X, embedding_model, _ = use_basic_embedding_model(
        random_dataset
    )

    model = eq.EquineProtonet(embedding_model, num_classes)
    with pytest.raises(ValueError):
        model(X)
    with pytest.raises(ValueError):
        model.predict(X)


@given(random_dataset=random_dataset())
@settings(deadline=None)
def test_equine_protonet_save_load(random_dataset) -> None:
    dataset, num_classes, X, embedding_model, train_kwargs = use_basic_embedding_model(
        random_dataset
    )

    model = eq.EquineProtonet(embedding_model, num_classes, relative_mahal=False)
    model.train_model(dataset, num_episodes=2, **train_kwargs)

    use_save_load_model_tests(model, X)


@pytest.mark.parametrize(
    "scale, hidden, width, num_episodes, support_size",
    [
        # 64 embedding dimensions from 25 support examples per class: the class
        # covariances are rank-deficient.
        pytest.param(1, 64, 64, 5, 25, id="wider_than_the_support"),
        # Inputs in the hundreds: the float32 class covariance with the epsilon
        # ridge alone is not positive definite.
        pytest.param(1000, 32, 24, 10, 25, id="large_embeddings"),
        # A 2-unit bottleneck makes every 8-dimensional class covariance
        # rank-deficient, and float32 rounding leaves it indefinite.
        pytest.param(1000, 2, 8, 10, 50, id="rank_deficient_embedding"),
    ],
)
def test_full_covariance_training_keeps_the_weights_finite(
    scale, hidden, width, num_episodes, support_size
):
    torch.manual_seed(0)
    x = torch.rand(300, 8) * scale
    y = torch.arange(3).repeat_interleave(100)
    embedding = torch.nn.Sequential(
        torch.nn.Linear(8, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, width)
    )
    model = eq.EquineProtonet(
        embedding,
        emb_out_dim=width,
        cov_type=eq.CovType.FULL,
        cov_reg_type="epsilon",
    )
    model.train_model(
        torch.utils.data.TensorDataset(x, y),
        num_episodes=num_episodes,
        support_size=support_size,
    )
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert_valid_prediction(model.predict(x[:10]), 10, 3)


@pytest.mark.parametrize("num_episodes", [1, 3])
@pytest.mark.parametrize("cov_type", list(eq.CovType))
def test_float16_training_with_adams_default_epsilon_names_the_repair(
    cov_type, num_episodes
) -> None:
    """A float16 Protonet trained with Adam's default epsilon (0 in float16) raises
    a ValueError naming an epsilon that float16 holds; trained with that epsilon,
    it predicts valid values."""
    _, x, y = separable_dataset()
    data = torch.utils.data.TensorDataset(x.half(), y.float())

    def fit(**options):
        torch.manual_seed(0)
        embedding = BasicEmbeddingModel(FEATURES, CLASSES)
        model = eq.EquineProtonet(embedding, CLASSES, cov_type=cov_type).half()
        model.train_model(
            data, num_episodes, support_size=10, episode_size=30, **options
        )
        return model

    with pytest.raises(ValueError, match=r"NaN or infinite\..*Adam\(eps=1e-4\)\.$"):
        fit()
    adam = functools.partial(torch.optim.Adam, eps=1e-4)
    assert_valid_prediction(fit(opt_class=adam).predict(x.half()), len(x), CLASSES)


def _identity_linear() -> torch.nn.Linear:
    """A ``Linear(4, 4)`` with weight ``I`` and bias 0."""
    linear = torch.nn.Linear(4, 4)
    with torch.no_grad():
        linear.weight.copy_(torch.eye(4))
        linear.bias.zero_()
    return linear


def _spread_classes(
    std: float, rows: int, seed: int, spacing: float | None = None
) -> tuple[torch.Tensor, ...]:
    """``rows`` examples of each of 3 classes, 4 features of standard deviation
    ``std`` with the class means ``spacing`` apart on the first (``2 * std`` when
    None; centred on 0 when given), and float labels."""
    gen = torch.Generator().manual_seed(seed)
    y = torch.arange(3).repeat_interleave(rows)
    x = std * torch.randn(len(y), 4, generator=gen)
    x[:, 0] += 2 * std * y if spacing is None else spacing * (y - 1)
    return x, y.float()


_FULL = dict.fromkeys(["cov_type", "pred_cov_type", "ood_cov_type"], eq.CovType.FULL)


@pytest.mark.parametrize("device", available_devices())
@pytest.mark.parametrize(
    "dtype, options, num_episodes, spacing",
    [
        pytest.param(
            torch.float16, {"cov_reg_type": "shared"}, 0, None, id="float16-shared"
        ),
        pytest.param(torch.float16, _FULL, 5, None, id="float16-full"),
        pytest.param(torch.bfloat16, _FULL, 5, None, id="bfloat16-full"),
        pytest.param(torch.float16, {}, 0, 40000.0, id="float16-far-classes"),
    ],
)
def test_a_half_precision_protonet_with_wide_classes_predicts_as_in_float32(
    device, dtype, options, num_episodes, spacing
) -> None:
    """A float16 or bfloat16 Protonet fitted (no episodes, or 5 episodes of Adam
    with eps=1e-4) on classes of standard deviation 30 with 96 support examples
    each, (96 - 1) * 30**2 above float16's largest value 65504, stores a finite
    covariance and predicts finite OOD scores and probabilities that are not
    uniform, whose class agrees with the float32 model's on at least 95% of 60
    queries (100% measured on CPU and MPS). So does a float16 model whose class
    means lie 40000 apart, with prototypes and queries 80000 apart, above 65504."""
    x, y = _spread_classes(30.0, 400, seed=1, spacing=spacing)
    queries, _ = _spread_classes(30.0, 20, seed=2, spacing=spacing)
    adam = functools.partial(torch.optim.Adam, eps=1e-4)
    outputs = []
    for cast in (torch.float32, dtype):
        torch.manual_seed(0)
        model = eq.EquineProtonet(_identity_linear(), 4, device=device, **options)
        model = model.to(cast)
        model.train_model(
            torch.utils.data.TensorDataset(x.to(cast), y),
            num_episodes,
            support_size=96,
            episode_size=150,
            opt_class=adam,
        )
        outputs.append(model.predict(queries.to(cast)))
    reference, out = (o.classes.detach().cpu() for o in outputs)
    spread = (out.max(dim=1).values - out.min(dim=1).values).max()
    assert spread > 0.5, f"uniform probabilities: largest spread {spread:.3g}"
    assert torch.isfinite(model.model.covariance).all()
    assert torch.isfinite(outputs[1].ood_scores).all()
    agreement = (out.argmax(dim=1) == reference.argmax(dim=1)).float().mean()
    assert agreement >= 0.95


_REFIT_AFTER_CAST = re.escape(
    "call update_support after casting, which rebuilds the covariances from the "
    "cast model's embeddings"
)


def _cast_after_fitting(
    device: str, dtype: torch.dtype, std: float, **options
) -> tuple[eq.EquineProtonet, torch.Tensor, torch.Tensor]:
    """A Protonet on an identity ``Linear(4, 4)`` given 40 support and 10
    calibration examples per class of ``_spread_classes(std)`` in float32 by
    ``update_support``, then cast to ``dtype``; with its calibration examples."""
    x, y = _spread_classes(std, 40, seed=1)
    calib_x, calib_y = _spread_classes(std, 10, seed=3)
    model = eq.EquineProtonet(_identity_linear(), 4, device=device, **options)
    torch.manual_seed(0)
    model.update_support(x, y, calib_x=calib_x, calib_y=calib_y)
    return model.to(dtype), calib_x, calib_y


def _support_rows(model: eq.EquineProtonet) -> tuple[torch.Tensor, torch.Tensor]:
    """The examples of ``model.get_support()`` and their labels."""
    support = model.get_support()
    labels = [torch.full((len(x),), label) for label, x in support.items()]
    return torch.cat(list(support.values())), torch.cat(labels)


def _assert_refit_predicts_as_fitted_in(
    dtype, model, calib_x, calib_y, queries, scale=1.0, **options
) -> None:
    """``update_support`` with ``model``'s own support times ``scale`` makes ``model``
    predict ``queries`` times ``scale`` with finite probabilities and OOD scores equal
    to those of a model cast to ``dtype`` before it was given that support."""
    support_x, support_y = _support_rows(model)
    fresh = eq.EquineProtonet(_identity_linear(), 4, device=model.device, **options)
    outputs = []
    for refit in (model, fresh.to(dtype)):
        torch.manual_seed(0)
        refit.update_support(
            support_x * scale, support_y, calib_x=calib_x * scale, calib_y=calib_y
        )
        outputs.append(refit.predict((queries * scale).to(dtype)))
    out, reference = outputs
    assert torch.isfinite(out.classes).all() and torch.isfinite(out.ood_scores).all()
    assert torch.equal(out.classes, reference.classes)
    assert torch.equal(out.ood_scores, reference.ood_scores)


@pytest.mark.parametrize("device", available_devices())
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize(
    "options",
    [_FULL, {"ood_cov_type": eq.CovType.FULL}],
    ids=["full", "full-ood-only"],
)
def test_a_full_protonet_cast_after_fitting_names_the_refit(
    device, dtype, options
) -> None:
    """A Protonet with a FULL class or OOD covariance, given its support in float32
    and cast to float16 or bfloat16, refuses to predict with a ValueError naming its
    half-precision covariances and update_support after casting; given its own
    support again by update_support, it predicts as a model cast before it was given
    that support."""
    model, calib_x, calib_y = _cast_after_fitting(device, dtype, 1.0, **options)
    queries, _ = _spread_classes(1.0, 5, seed=2)
    cause = re.escape(f"The covariances are {dtype}, as after casting a fitted model")
    with pytest.raises(ValueError, match=f"^{cause}.*{_REFIT_AFTER_CAST}\\.$"):
        model.predict(queries.to(dtype))
    _assert_refit_predicts_as_fitted_in(
        dtype, model, calib_x, calib_y, queries, **options
    )


_FULL_OOD = {"ood_cov_type": eq.CovType.FULL}


@pytest.mark.parametrize("device", available_devices())
@pytest.mark.parametrize(
    "dtype, std, options",
    [
        pytest.param(torch.float16, 1.0, _FULL, id="float16-full"),
        pytest.param(torch.bfloat16, 1.0, _FULL, id="bfloat16-full"),
        pytest.param(torch.float16, 1.0, _FULL_OOD, id="float16-full-ood-only"),
        pytest.param(torch.bfloat16, 1.0, _FULL_OOD, id="bfloat16-full-ood-only"),
        pytest.param(torch.float16, 1000.0, _FULL, id="float16-full-overflow"),
    ],
)
def test_a_full_protonet_cast_to_half_and_back_names_the_refit(
    device, dtype, std, options
) -> None:
    """A Protonet with a FULL class or OOD covariance, given its support in float32
    and cast to float16 or bfloat16 and back to float32, holds float32 covariances
    rounded to the half dtype (overflowed to infinity in float16 at standard deviation
    1000). It refuses to predict with a ValueError naming the rounding and
    update_support after casting, and so does a deep copy moved to the CPU and cast to
    float64; an update_support that raises leaves it refusing. Given its own support
    again by update_support, it predicts as a float32 model given that support."""
    model, calib_x, calib_y = _cast_after_fitting(device, dtype, std, **options)
    model.float()
    queries, _ = _spread_classes(std, 5, seed=2)
    cause = re.escape(
        f"The covariances were rounded to {dtype} by a cast of the fitted model"
    )
    refused = f"^{cause}.*{_REFIT_AFTER_CAST}\\.$"
    with pytest.raises(ValueError, match=refused):
        model.predict(queries)
    with pytest.raises(ValueError, match=refused):
        copy.deepcopy(model).cpu().double().predict(queries.double())
    support_x, support_y = _support_rows(model)
    nan_calib_x = calib_x.clone()
    nan_calib_x[0, 0] = float("nan")
    with pytest.raises(ValueError, match="the embeddings of calib_x"):
        model.update_support(support_x, support_y, calib_x=nan_calib_x, calib_y=calib_y)
    with pytest.raises(ValueError, match=refused):
        model.predict(queries)
    _assert_refit_predicts_as_fitted_in(
        torch.float32, model, calib_x, calib_y, queries, **options
    )


@pytest.mark.parametrize("device", available_devices())
def test_train_model_rebuilds_the_covariances_a_cast_rounded(device) -> None:
    """A FULL Protonet given its support in float32 and cast to float16 and back to
    float32 refuses to predict until train_model with one episode rebuilds its
    covariances; it then predicts finite values."""
    model, _, _ = _cast_after_fitting(device, torch.float16, 1.0, **_FULL)
    model.float()
    x, y = _spread_classes(1.0, 40, seed=1)
    with pytest.raises(ValueError, match=re.escape("rounded to torch.float16")):
        model.predict(x[:5])
    torch.manual_seed(0)
    model.train_model(torch.utils.data.TensorDataset(x, y), 1)
    out = model.predict(x[:5])
    assert torch.isfinite(out.classes).all() and torch.isfinite(out.ood_scores).all()


@pytest.mark.parametrize("device", available_devices())
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_a_diagonal_protonet_cast_to_half_and_back_predicts(device, dtype) -> None:
    """A DIAGONAL Protonet given its support in float32 (classes of standard deviation
    1) and cast to float16 or bfloat16 and back to float32 predicts, its probabilities
    within 4e-3 of the float32 model's (at most 7.9e-4 measured on CPU and MPS)."""
    model, _, _ = _cast_after_fitting(device, torch.float32, 1.0)
    queries, _ = _spread_classes(1.0, 5, seed=2)
    reference = model.predict(queries)
    out = model.to(dtype).float().predict(queries)
    torch.testing.assert_close(out.classes, reference.classes, rtol=0, atol=4e-3)


def _float16_after_fitting(**options) -> tuple[eq.EquineProtonet, torch.Tensor]:
    """A Protonet with use_temperature on an identity ``Linear(4, 4)``, given its
    support in float32 (classes 20 apart, of standard deviation 0.5), cast to float16;
    with its float32 probabilities for a query whose float16 distances divided by
    1e-3 overflow float16."""
    x, y = _spread_classes(0.5, 40, seed=1, spacing=20.0)
    model = eq.EquineProtonet(_identity_linear(), 4, use_temperature=True, **options)
    model.update_support(x, y, calib_frac=0.5)
    expected = model.predict(torch.tensor([[20.0, 80.0, 0.0, 0.0]])).classes
    return model.half(), expected


@pytest.mark.parametrize("ood_distance", ["rmd_sq", "rmd_sqrt"])
def test_a_float16_protonet_divides_by_its_temperature_in_float32(ood_distance):
    """A Protonet with init_temperature 1e-3 given its support in float32 and cast to
    float16 keeps a float32 temperature: predict and forward give the float32
    model's probabilities in float16, and predict float16 OOD scores. Given a
    float16 temperature, predict refuses the overflow naming the repair; following
    it, the model predicts."""
    query = torch.tensor([[20.0, 80.0, 0.0, 0.0]]).half()
    model, expected = _float16_after_fitting(
        init_temperature=1e-3, ood_distance=ood_distance
    )
    out, forward = model.predict(query), model(query)
    assert torch.equal(out.classes, expected.half())
    assert torch.equal(forward, expected.half())
    assert out.classes.dtype == forward.dtype == out.ood_scores.dtype == torch.float16
    assert model.temperature.dtype == torch.float32
    model.temperature = model.temperature.half()
    with pytest.raises(ValueError, match=r"^Cannot predict: dividing by .*float16; "):
        model.predict(query)
    model.temperature = torch.ones(1, device=model.device)
    assert_valid_prediction(model.predict(query), 1, 3)


def test_a_float16_protonet_calibrates_a_float32_temperature() -> None:
    """A Protonet given its support in float32 and cast to float16 calibrates its
    float32 temperature to a finite value and predicts. Given a float16 temperature,
    in which Adam's eps is 0, calibration is refused and restored, naming the repair;
    following it, the model calibrates."""
    model, _ = _float16_after_fitting()
    x, y = _spread_classes(0.5, 40, seed=1, spacing=20.0)
    model.calibrate_temperature(x.half(), y, 2, 0.01)
    assert bool(torch.isfinite(model.temperature).all())
    assert_valid_prediction(model.predict(x.half()), len(x), 3)
    model.temperature = torch.ones(1, dtype=torch.float16)
    with pytest.raises(ValueError, match=r"model\.temperature\.float\(\)\.$"):
        model.calibrate_temperature(x.half(), y, 2, 0.01)
    assert torch.equal(model.temperature, torch.ones(1, dtype=torch.float16))
    model.temperature = model.temperature.float()
    model.calibrate_temperature(x.half(), y, 2, 0.01)
    assert bool(torch.isfinite(model.temperature).all())


@pytest.mark.parametrize("device", available_devices())
@pytest.mark.parametrize(
    "cause", ["overflow", "unit-overflow", "nan-query", "query-beyond-float16"]
)
def test_a_float16_protonet_cast_after_fitting_names_the_refit_when_its_distances_fail(
    device, cause
) -> None:
    """A DIAGONAL (or UNIT) Protonet given its support in float32 and cast to float16
    (its covariances finite in float16) raises the distances ValueError when its
    float16 squared distances overflow (classes of standard deviation 100, 200 apart), a
    query holds NaN, or a query of 1e5 embeds beyond float16's range; the message
    names the float16 covariances, update_support after casting, and inputs without
    NaN or infinite values whose embeddings float16 holds. Following it (with the
    examples scaled by 1/16 for the query of 1e5) the model predicts as one cast
    before it was given its support."""
    std = 100.0 if cause.endswith("overflow") else 1.0
    options = {"pred_cov_type": eq.CovType.UNIT} if cause == "unit-overflow" else {}
    model, calib_x, calib_y = _cast_after_fitting(device, torch.float16, std, **options)
    queries, _ = _spread_classes(std, 5, seed=2)
    refused = queries.clone()
    if cause == "nan-query":
        refused[0, 0] = float("nan")
    elif cause == "query-beyond-float16":
        refused[0, 0] = queries[0, 0] = 1e5
    message = (
        r"^The torch\.float16 distances .* for torch\.float16\. The covariances are "
        rf"torch\.float16, as after casting a fitted model: {_REFIT_AFTER_CAST}, and "
        r"pass X and the support without NaN or infinite values and with embeddings "
        r"within the range of torch\.float16\.$"
    )
    with pytest.raises(ValueError, match=message):
        model.predict(refused.half())
    scale = 1 / 16 if cause == "query-beyond-float16" else 1.0
    _assert_refit_predicts_as_fitted_in(
        torch.float16, model, calib_x, calib_y, queries, scale, **options
    )


@pytest.mark.parametrize("device", available_devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_a_query_too_far_from_the_prototypes_is_refused_naming_repairs_that_work(
    device, dtype
) -> None:
    """A DIAGONAL Protonet with finite covariances refuses a query whose squared
    distances overflow its dtype (1e20 from float32 prototypes, 1e160 from float64
    ones), naming a repair that works: a float32 model and the queries cast to
    float64 (a model on MPS moved to the CPU first) predict them; a float64 model
    predicts the queries without that row."""
    if device == "mps" and dtype == torch.float64:
        pytest.skip("MPS does not hold float64")
    x, y = _spread_classes(1.0, 20, seed=1)
    model, fit = _fit_on(x.to(dtype), y, device, dtype, eq.CovType.DIAGONAL)
    fit()
    query = x[:3].to(dtype)
    query[0, 0] = 1e20 if dtype == torch.float32 else 1e160
    repair = (
        r"or cast the model and X to float64 \(moving a model on MPS to the CPU "
        r"first\)\.$"
        if dtype == torch.float32
        else r"and X without rows this far from the prototypes\.$"
    )
    message = (
        r"the embeddings of X or of the support hold NaN or infinite values, or those "
        rf"of X lie too far from the prototypes for {re.escape(str(dtype))}\. Pass X "
        r"and the support without NaN or infinite values, " + repair
    )
    with pytest.raises(ValueError, match=message):
        model.predict(query)
    if dtype == torch.float32:
        out = model.cpu().double().predict(query.double())
    else:
        out = model.predict(query[1:])
    assert torch.isfinite(out.classes).all() and torch.isfinite(out.ood_scores).all()


_NOT_FINITE_COVARIANCE = (
    r"^The torch\.\w+ covariances hold NaN or infinite values: the support "
    r"embeddings hold NaN or infinite values or lie too far apart for torch\.\w+, "
    r"or a cast of the fitted model overflowed them\. Call update_support or "
    r"train_model, which rebuild the covariances from the model's embeddings in "
    r"torch\.\w+, with support examples without NaN or infinite values; if they lie "
    r"too far apart for torch\.\w+, first scale them to a smaller range( or cast the "
    r"model to float64 \(moving a model on MPS to the CPU first\))?\.$"
)


def _fit_on(x, y, device, dtype, cov_type, calib=None):
    """A Protonet on an identity ``Linear(4, 4)`` with ``cov_type`` for prediction
    and OOD, cast to ``dtype``, and a call that gives it ``x`` (or the examples
    passed) as its support, calibrated on ``calib`` (default: the support)."""
    options = {"pred_cov_type": cov_type, "ood_cov_type": cov_type}
    model = eq.EquineProtonet(_identity_linear(), 4, device=device, **options)
    model.to(dtype)

    def fit(support_x=x):
        calib_x, calib_y = (support_x, y) if calib is None else calib
        torch.manual_seed(0)
        model.update_support(support_x, y, calib_x=calib_x, calib_y=calib_y)

    return model, fit


def _float64_reference(x, y, device, cov_type):
    """The predictions of a float64 model given ``x`` (in float64) as its support."""
    reference, fit = _fit_on(x.double(), y, device, torch.float64, cov_type)
    fit()
    return reference.predict


def _float32_fit_too_far_apart(device, cov_type):
    x, y = _spread_classes(1e20, 20, seed=1)
    model, fit = _fit_on(x, y, device, torch.float32, cov_type)
    expected = _float64_reference(x, y, "cpu", cov_type)

    def repair():
        model.cpu().double()
        fit(x.double())

    return model, fit, repair, x[:5].double(), expected


def _float32_fit_too_far_apart_scaled(device, cov_type):
    x, y = _spread_classes(1e20, 20, seed=1)
    model, fit = _fit_on(x, y, device, torch.float32, cov_type)
    return model, fit, lambda: fit(x * 1e-19), x[:5] * 1e-19, None


def _float64_fit_too_far_apart_scaled(device, cov_type):
    x, y = _spread_classes(1.0, 20, seed=1)
    x = x.double() * 1e160
    model, fit = _fit_on(x, y, device, torch.float64, cov_type)
    return model, fit, lambda: fit(x * 1e-150), x[:5] * 1e-150, None


def _float64_fit_cast_to_float32(device, cov_type):
    x, y = _spread_classes(1.0, 20, seed=1)
    x = x.double() * 1e25
    model, fit = _fit_on(x, y, device, torch.float64, cov_type)
    fit()
    expected = copy.deepcopy(model).predict
    model.float()

    def repair():
        model.double()
        fit()

    return model, lambda: model.predict(x[:5].float()), repair, x[:5], expected


def _cast_with_variances_above_65504(device, cov_type, cast):
    x, y = _spread_classes(1000.0, 20, seed=1)
    model, fit = _fit_on(x, y, device, torch.float32, cov_type)
    fit()
    cast(model)
    support_x = _support_rows(model)[0]
    dtype = next(model.embedding_model.parameters()).dtype
    fresh, refit = _fit_on(support_x, y, device, dtype, cov_type)
    refit()
    return (
        model,
        lambda: model.predict(x[:5].to(dtype)),
        lambda: fit(support_x),
        x[:5].to(dtype),
        fresh.predict,
    )


def _float16_cast(device, cov_type):
    return _cast_with_variances_above_65504(device, cov_type, torch.nn.Module.half)


def _float16_cast_back_to_float32(device, cov_type):
    return _cast_with_variances_above_65504(
        device, cov_type, lambda model: model.half().float()
    )


def _nan_support_row(device, cov_type):
    x, y = _spread_classes(1.0, 20, seed=1)
    calib = _spread_classes(1.0, 5, seed=3)
    model, fit = _fit_on(x, y, device, torch.float32, cov_type, calib)
    refused = x.clone()
    refused[3, 0] = float("nan")
    return model, lambda: fit(refused), fit, x[:5], None


_COVARIANCE_SCENARIOS = {
    "float32-fit": _float32_fit_too_far_apart,
    "float32-fit-scaled": _float32_fit_too_far_apart_scaled,
    "float64-fit-scaled": _float64_fit_too_far_apart_scaled,
    "float64-cast": _float64_fit_cast_to_float32,
    "float16-cast": _float16_cast,
    "float16-cast-back-to-float32": _float16_cast_back_to_float32,
    "nan-support-row": _nan_support_row,
}
_FITS_IN_FLOAT64 = ("float64-fit-scaled", "float64-cast")


@pytest.mark.parametrize("device", available_devices())
@pytest.mark.parametrize("cov_type", [eq.CovType.DIAGONAL, eq.CovType.FULL], ids=str)
@pytest.mark.parametrize("case", list(_COVARIANCE_SCENARIOS))
def test_a_covariance_its_dtype_does_not_hold_is_refused_naming_the_repair(
    device, cov_type, case
) -> None:
    """A covariance holding NaN or infinite values is refused with a ValueError naming
    its causes and the repair: support examples of standard deviation 1e20 fitted in
    float32 (repaired by a float64 cast on the CPU, or by scaling them down), 1e160
    apart in float64 (repaired by scaling, the message offering no float64 cast), a
    float64 model fitted at 1e25 and cast to float32, a DIAGONAL float32 model fitted
    at standard deviation 1000 and cast to float16 or to float16 and back to float32,
    and a NaN support row. Following the repair, the model predicts finite
    values; where a reference model is given the same support (a float64 model, or
    one in the cast model's dtype given its support), its probabilities and OOD
    scores are within 1e-12 of the reference's."""
    if device == "mps" and case in _FITS_IN_FLOAT64:
        pytest.skip("the scenario fits in float64, which MPS does not hold")
    if case.startswith("float16-cast") and cov_type == eq.CovType.FULL:
        pytest.skip("a FULL covariance a float16 cast rounded is refused as rounded")
    model, refused, repair, queries, expected = _COVARIANCE_SCENARIOS[case](
        device, cov_type
    )
    with pytest.raises(ValueError, match=_NOT_FINITE_COVARIANCE) as err:
        refused()
    offered = "cast the model to float64" in str(err.value)
    assert offered == (case != "float64-fit-scaled")
    repair()
    out = model.predict(queries)
    assert torch.isfinite(out.classes).all() and torch.isfinite(out.ood_scores).all()
    if expected is not None:
        reference = expected(queries)
        torch.testing.assert_close(out.classes, reference.classes, rtol=0, atol=1e-12)
        torch.testing.assert_close(
            out.ood_scores, reference.ood_scores, rtol=0, atol=1e-12
        )


_NOT_POSITIVE_DEFINITE = (
    r"^A covariance matrix is not positive definite even with a diagonal jitter of "
    r"1\.2e-04 times its largest variance: it is singular or indefinite, as with an "
    r"epsilon of 0 or below and a class whose support embeddings are all equal, or "
    r"after a cast of the fitted model to a narrower dtype rounded it\. With an "
    r"epsilon of 0 or below, set model\.epsilon to a positive value \(such as 1e-5\), "
    r"then call update_support or train_model; after a cast, call update_support, "
    r"which rebuilds the covariances from the cast model's embeddings\.$"
)


@pytest.mark.parametrize("device", available_devices())
def test_a_full_covariance_no_jitter_factors_names_its_causes_and_repair(
    device,
) -> None:
    """A finite FULL covariance that no jitter lets factor raises LinAlgError naming
    its causes and the repair: a class of one repeated row (its covariance exactly 0
    on every backend) with ``"epsilon"`` and an epsilon of 0 is refused by
    update_support, and with epsilon 1e-5 the model predicts finite values."""
    x, y = _spread_classes(1.0, 20, seed=1)
    x[:20] = torch.tensor([1.0, 0.5, -0.25, 2.0])
    calib = _spread_classes(1.0, 5, seed=3)
    model, fit = _fit_on(x, y, device, torch.float32, eq.CovType.FULL, calib)
    model.cov_reg_type = "epsilon"
    model.epsilon = 0.0
    with pytest.raises(torch.linalg.LinAlgError, match=_NOT_POSITIVE_DEFINITE):
        fit()
    model.epsilon = DEFAULT_EPSILON
    fit()
    out = model.predict(x[:5])
    assert torch.isfinite(out.classes).all() and torch.isfinite(out.ood_scores).all()


@pytest.mark.parametrize("device", available_devices())
@pytest.mark.parametrize("cause", ["epsilon-0", "float16-cast-underflow"])
def test_a_diagonal_variance_of_zero_names_its_cause_and_repair(device, cause) -> None:
    """A DIAGONAL variance of 0 makes a distance NaN or infinite, and the distances
    ValueError names its cause and repair: a class of one repeated row with an epsilon
    of 0 (variances exactly 0 on every backend) is refused by update_support naming
    model.epsilon, and with epsilon 1e-5 the model predicts finite values; a model
    with epsilon 1e-9 fitted in float32 on classes of standard deviation 1e-5, whose
    variances a cast to float16 rounds to 0, is refused by predict naming
    update_support after casting, and following it the model predicts finite
    values."""
    if cause == "epsilon-0":
        x, y = _spread_classes(1.0, 20, seed=1)
        x[:20] = torch.tensor([1.0, 0.5, -0.25, 2.0])
        calib = _spread_classes(1.0, 5, seed=3)
        model, fit = _fit_on(x, y, device, torch.float32, eq.CovType.DIAGONAL, calib)
        model.epsilon = 0.0
        refused = fit
        message = (
            r"a variance of the covariances is 0 or below, as with an epsilon of 0 or "
            r"below and a class whose support embeddings are all equal along a "
            r"feature\. Set model\.epsilon to a positive value \(such as 1e-5\), then "
            r"call update_support or train_model\.$"
        )
    else:
        x, y = _spread_classes(1e-5, 40, seed=1)
        calib = _spread_classes(1e-5, 10, seed=3)
        model, fit = _fit_on(x, y, device, torch.float32, eq.CovType.DIAGONAL, calib)
        model.epsilon = 1e-9
        fit()
        model.half()
        x = x.half()

        def refused():
            model.predict(x[:5])

        message = (
            r"a variance of the torch\.float16 covariances is 0 or below, as after "
            r"casting a fitted model rounded a small variance to 0\. The covariances "
            rf"are torch\.float16: {_REFIT_AFTER_CAST}\.$"
        )
    with pytest.raises(ValueError, match=f"hold NaN or infinite values: {message}"):
        refused()
    if cause == "epsilon-0":
        model.epsilon = DEFAULT_EPSILON
        fit()
    else:
        fit(_support_rows(model)[0])
    out = model.predict(x[:5])
    assert torch.isfinite(out.classes).all() and torch.isfinite(out.ood_scores).all()


def test_a_nan_in_calib_x_is_named_as_calib_x() -> None:
    """update_support and calibrate_temperature refuse a calib_x row whose distances
    to the prototypes are NaN naming calib_x, and accept it without the NaN."""
    x, y = _spread_classes(1.0, 20, seed=1)
    calib_x, calib_y = _spread_classes(1.0, 5, seed=3)
    refused = calib_x.clone()
    refused[2, 0] = float("nan")
    model = eq.EquineProtonet(_identity_linear(), 4)
    named = r"the embeddings of calib_x or of the support .* Pass calib_x and the "
    with pytest.raises(ValueError, match=named):
        model.update_support(x, y, calib_x=refused, calib_y=calib_y)
    model.update_support(x, y, calib_x=calib_x, calib_y=calib_y)
    with pytest.raises(ValueError, match=named):
        model.calibrate_temperature(refused, calib_y)
    model.calibrate_temperature(calib_x, calib_y)


def test_a_nan_in_support_x_split_by_calib_frac_is_named_as_support_x() -> None:
    """update_support under a seed takes the calibration split that
    stratified_train_test_split draws for the labels under that seed. A NaN in a
    support_x row of that split is refused naming support_x; support_x without it
    is accepted."""
    x, y = _spread_classes(1.0, 20, seed=1)
    torch.manual_seed(0)
    rows = torch.arange(60.0)[:, None]
    calib_rows = eq.utils.stratified_train_test_split(rows, y, test_size=0.5)[1]
    refused = x.clone()
    refused[int(calib_rows[0, 0]), 0] = float("nan")
    model = eq.EquineProtonet(_identity_linear(), 4)
    with pytest.raises(
        ValueError, match=r"the embeddings of support_x or of the support .* Pass "
    ):
        torch.manual_seed(0)
        model.update_support(refused, y, calib_frac=0.5)
    model.update_support(x, y, calib_frac=0.5)


def _two_equal_features() -> tuple[torch.Tensor, torch.Tensor]:
    """20 examples of each of 3 classes whose first two of 4 features are equal, and
    their float labels."""
    gen = torch.Generator().manual_seed(1)
    y = torch.arange(3).repeat_interleave(20).float()
    a = torch.randn(60, 1, generator=gen) + 3 * y[:, None]
    return torch.cat([a, a, torch.randn(60, 2, generator=gen)], dim=1), y


_FAR_ALONG_EQUAL_FEATURES = torch.tensor([1e17, -1e17])


def test_a_calib_x_row_whose_ood_distance_overflows_is_named_as_calib_x() -> None:
    """A calib_x row 1e17 from the support along the direction in which two equal
    support features leave the FULL global covariance only its epsilon: its class
    distances are finite and its OOD distance overflows float32. update_support
    refuses it naming calib_x, and accepts the calibration set without it."""
    x, y = _two_equal_features()
    refused = x.clone()
    refused[0, :2] = _FAR_ALONG_EQUAL_FEATURES
    model = eq.EquineProtonet(torch.nn.Identity(), 4, ood_cov_type=eq.CovType.FULL)
    with pytest.raises(ValueError, match="the embeddings of calib_x or of the support"):
        model.update_support(x, y, calib_x=refused, calib_y=y)
    model.update_support(x, y, calib_x=x, calib_y=y)
    with torch.no_grad():
        _, dists = model.model(refused[:1])
    assert torch.isfinite(dists).all()


def test_a_dataset_calibration_row_whose_ood_distance_overflows_is_named_as_dataset() -> (
    None
):
    """train_model under a seed takes the calibration split that
    stratified_train_test_split draws for the labels under that seed. A row of that
    split 1e17 from the others along the direction of two equal features refuses
    naming dataset; the dataset without it trains."""
    x, y = _two_equal_features()
    torch.manual_seed(0)
    rows = torch.arange(60.0)[:, None]
    calib_rows = eq.utils.stratified_train_test_split(rows, y, test_size=0.2)[1]
    refused = x.clone()
    refused[int(calib_rows[0, 0]), :2] = _FAR_ALONG_EQUAL_FEATURES
    model = eq.EquineProtonet(torch.nn.Identity(), 4, ood_cov_type=eq.CovType.FULL)

    def train(rows):
        torch.manual_seed(0)
        model.train_model(
            torch.utils.data.TensorDataset(rows, y), 0, calib_frac=0.2, support_size=10
        )

    with pytest.raises(ValueError, match="the embeddings of dataset or of the support"):
        train(refused)
    train(x)
    assert_valid_prediction(model.predict(x[:5]), 5, 3)


def test_a_nan_in_the_training_dataset_is_named_as_dataset() -> None:
    """train_model on a dataset of NaN rows refuses naming dataset, and trains on
    the dataset without them."""
    x, y = _spread_classes(1.0, 40, seed=1)
    model = eq.EquineProtonet(_identity_linear(), 4)

    def train(rows):
        torch.manual_seed(0)
        model.train_model(
            torch.utils.data.TensorDataset(rows, y),
            num_episodes=1,
            support_size=10,
            episode_size=30,
        )

    with pytest.raises(
        ValueError, match=r"the embeddings of dataset or of the support .* Pass dataset"
    ):
        train(torch.full_like(x, float("nan")))
    train(x)
    assert_valid_prediction(model.predict(x[:5]), 5, 3)


def _protonet_warnings(caught) -> list[str]:
    """The messages of the warnings in ``caught`` raised in equine_protonet.py."""
    return [str(w.message) for w in caught if w.filename.endswith("equine_protonet.py")]


def test_shared_regularization_uses_a_unit_covariance_as_is() -> None:
    torch.manual_seed(0)
    proto = Protonet(torch.nn.Identity(), 3, eq.CovType.UNIT, "shared", 1e-5)
    support = OrderedDict({0: torch.randn(5, 3), 1: torch.randn(5, 3)})
    proto.train()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        proto.update_support(support)
    ours = _protonet_warnings(caught)
    assert not ours, f"equine_protonet warned: {ours}"
    assert torch.equal(proto.covariance, torch.ones(2, 3))


def test_shared_regularization_blends_full_covariances() -> None:
    torch.manual_seed(0)
    support = OrderedDict({0: torch.randn(5, 3), 1: 3 * torch.randn(7, 3)})
    covariances = {}
    for cov_reg_type in ("shared", "epsilon"):
        proto = Protonet(torch.nn.Identity(), 3, eq.CovType.FULL, cov_reg_type, 1e-5)
        proto.train()
        proto.update_support(support)
        covariances[cov_reg_type] = proto.covariance
    shared = covariances["shared"]
    assert shared.shape == (2, 3, 3)
    assert torch.isfinite(shared).all()
    torch.testing.assert_close(shared, shared.transpose(1, 2))
    assert not torch.allclose(shared, covariances["epsilon"])
    assert not torch.allclose(shared[0], shared[1])


@pytest.mark.parametrize(
    "cov_type, pred_cov_type",
    [
        pytest.param(eq.CovType.DIAGONAL, None, id="diag"),
        pytest.param(eq.CovType.FULL, None, id="full-train-diag-pred"),
        pytest.param(eq.CovType.FULL, eq.CovType.FULL, id="full"),
        pytest.param(eq.CovType.UNIT, None, id="unit-train-diag-pred"),
        pytest.param(eq.CovType.DIAGONAL, eq.CovType.UNIT, id="diag-train-unit-pred"),
    ],
)
def test_a_shared_model_reloads_with_its_classes_and_ood_scores(
    cov_type, pred_cov_type
) -> None:
    model, x, _ = quick_protonet(
        cov_type=cov_type, pred_cov_type=pred_cov_type, cov_reg_type="shared"
    )
    loaded = use_save_load_model_tests(model, x)
    assert loaded.cov_reg_type == "shared"
    assert loaded.model.cov_reg_type == "shared"


@pytest.mark.parametrize(
    "cov_type, pred_cov_type",
    [
        pytest.param(eq.CovType.UNIT, None, id="unit-train-diag-pred"),
        pytest.param(eq.CovType.UNIT, eq.CovType.FULL, id="unit-train-full-pred"),
        pytest.param(eq.CovType.DIAGONAL, eq.CovType.UNIT, id="diag-train-unit-pred"),
        pytest.param(eq.CovType.FULL, eq.CovType.UNIT, id="full-train-unit-pred"),
    ],
)
def test_shared_with_one_unit_covariance_type_trains_without_a_warning(
    cov_type, pred_cov_type
) -> None:
    """``"shared"`` with one UNIT covariance type is accepted; training and
    ``update_support`` use the UNIT covariance as is and do not warn."""
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES),
        CLASSES,
        cov_type=cov_type,
        pred_cov_type=pred_cov_type,
        cov_reg_type="shared",
    )
    dataset, x, y = separable_dataset()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.train_model(
            dataset, num_episodes=2, support_size=10, way=3, episode_size=30
        )
        model.update_support(x, y, calib_frac=0.2)
    ours = _protonet_warnings(caught)
    assert not ours, f"equine_protonet warned: {ours}"
    assert model.model.cov_reg_type == "shared"
    assert_valid_prediction(model.predict(x), len(x), CLASSES)


@pytest.mark.parametrize("cov_type", list(eq.CovType))
def test_without_a_cov_reg_type_only_full_covariances_are_blended(cov_type) -> None:
    """With ``cov_reg_type`` None, a FULL covariance is the ``"shared"`` one and
    another the ``"epsilon"`` one, in training and in eval mode."""
    torch.manual_seed(0)
    support = OrderedDict({0: torch.randn(5, 3), 1: 3 * torch.randn(7, 3)})
    expected = "shared" if cov_type is eq.CovType.FULL else "epsilon"
    for training in (True, False):
        types = {"cov_type": cov_type, "pred_cov_type": cov_type}
        types["pred_cov_type" if training else "cov_type"] = eq.CovType.UNIT
        covariances = []
        for cov_reg_type in (None, expected):
            proto = Protonet(
                torch.nn.Identity(), 3, cov_reg_type=cov_reg_type, epsilon=1e-5, **types
            )
            proto.train(training).update_support(support)
            covariances.append(proto.covariance)
        assert torch.equal(*covariances)


@pytest.mark.parametrize("cov_reg_type", [None, "epsilon"])
@pytest.mark.parametrize(
    "types",
    [
        {},
        {"cov_type": eq.CovType.FULL},
        {"cov_type": eq.CovType.FULL, "pred_cov_type": eq.CovType.FULL},
    ],
)
def test_a_model_reloads_with_its_cov_reg_type(types, cov_reg_type) -> None:
    """A model without a ``cov_reg_type``, and one with ``"epsilon"``, reload with it
    and with their predictions."""
    model, x, _ = quick_protonet(cov_reg_type=cov_reg_type, **types)
    assert model.cov_reg_type == cov_reg_type
    assert use_save_load_model_tests(model, x).cov_reg_type == cov_reg_type


def test_full_covariances_work_with_as_many_support_examples_as_features() -> None:
    """With 10 support examples per class in 10 dimensions, a FULL model's training
    losses stay small and it classifies most examples."""
    torch.manual_seed(0)
    y = torch.arange(1000) % 5
    x = torch.randn(1000, 10) + 4 * torch.nn.functional.one_hot(y, 10)
    full = eq.CovType.FULL
    model = eq.EquineProtonet(
        torch.nn.Linear(10, 10), 10, cov_type=full, pred_cov_type=full
    )
    losses = model.train_model(
        torch.utils.data.TensorDataset(x[:800], y[:800]),
        num_episodes=20,
        support_size=10,
        way=5,
        episode_size=100,
    )["train_loss"]
    assert max(losses) < 5
    classes = model.predict(x[800:]).classes.argmax(1)
    assert (classes == y[800:]).float().mean() > 0.75


def _assert_same_predictions(loaded, out, x) -> None:
    """Fail unless ``loaded`` predicts ``out``'s classes and OOD scores for ``x``."""
    again = loaded.predict(x)
    assert torch.equal(again.classes, out.classes)
    assert torch.equal(again.ood_scores, out.ood_scores)


def test_save_refuses_shared_set_on_a_model_whose_covariance_types_are_unit(
    tmp_path,
) -> None:
    """``"shared"`` set by attribute on a model whose ``cov_type`` and
    ``pred_cov_type`` are UNIT is refused by ``save``, which writes nothing; with
    ``"epsilon"``, as the message asks, the file reloads to the classes and OOD
    scores the model gave with ``"shared"``, which has no effect there."""
    model, x, y = quick_protonet(pred_cov_type=eq.CovType.UNIT)
    model.model.cov_reg_type = "shared"
    torch.manual_seed(0)
    model.update_support(x, y, calib_frac=0.2)
    shared = model.predict(x)
    path = tmp_path / "m.eq"
    with pytest.raises(ValueError) as err:
        model.save(str(path))
    assert str(err.value) == (
        "model.model.cov_reg_type is 'shared', which pools DIAGONAL or FULL "
        "covariances, and cov_type and pred_cov_type are CovType.UNIT; set "
        "model.model.cov_reg_type to 'epsilon', then save."
    )
    assert not path.exists()

    model.model.cov_reg_type = "epsilon"
    model.save(str(path))
    loaded = eq.load_equine_model(str(path))
    assert loaded.model.cov_reg_type == "epsilon"
    _assert_same_predictions(loaded, shared, x)


@pytest.mark.parametrize(
    "owner, name, value, options, refit",
    [
        ("", "relative_mahal", False, {}, "update_support"),
        ("", "ood_distance", "rmd_sq", {}, "update_support"),
        ("", "ood_distance", "rmd_sq", {"use_temperature": True}, "train_model"),
        ("", "cov_reg_type", "shared", {}, "update_support"),
        (
            "",
            "cov_reg_type",
            "epsilon",
            {"pred_cov_type": eq.CovType.FULL},
            "update_support",
        ),
        ("", "epsilon", 0.5, {}, "update_support"),
        ("model.model.", "epsilon", 0.5, {}, "update_support"),
    ],
)
def test_a_setting_assigned_after_the_fit_is_refused_until_refit(
    tmp_path, owner, name, value, options, refit
) -> None:
    """After a setting the covariances or outlier-score KDEs depend on is assigned
    on a loaded model, forward, predict, calibrate_temperature and save raise
    naming it and no other setting, and write nothing; with the fitted value back the
    model predicts as it did after the fit, and refitted with the new value it saves a
    file that holds the value and predicts as it does."""
    trained, x, y = quick_protonet(**options)
    trained.save(str(tmp_path / "fitted.eq"))
    model = eq.load_equine_model(str(tmp_path / "fitted.eq"))
    data = torch.utils.data.TensorDataset(x, y)
    refits = {
        "update_support": lambda: model.update_support(x, y, calib_frac=0.2),
        "train_model": lambda: model.train_model(
            data,
            num_episodes=2,
            calib_frac=0.2,
            support_size=10,
            way=3,
            episode_size=30,
        ),
    }
    before = model.predict(x)
    target = model.model if owner else model
    fitted = getattr(target, name)
    path = tmp_path / "m.eq"
    setattr(target, name, value)
    for call in (
        lambda: model(x),
        lambda: model.predict(x),
        lambda: model.calibrate_temperature(x, y),
        lambda: model.save(str(path)),
    ):
        with pytest.raises(ValueError, match=rf": (model\.model\.)?{name} changed"):
            call()
    assert not path.exists()
    setattr(target, name, fitted)
    _assert_same_predictions(model, before, x)
    setattr(target, name, value)
    refits[refit]()
    model.save(str(path))
    loaded = eq.load_equine_model(str(path))
    assert getattr(loaded.model if owner else loaded, name) == value
    _assert_same_predictions(loaded, model.predict(x), x)


@pytest.mark.parametrize(
    "name, value, options",
    [
        ("ood_distance", "rmd_sq", {"relative_mahal": False}),
        (
            "ood_distance",
            "rmd_sqrt",
            {
                "ood_distance": "rmd_sq",
                "use_temperature": True,
                "relative_mahal": False,
            },
        ),
        ("use_temperature", True, {}),
        (
            "use_temperature",
            True,
            {"ood_distance": "rmd_sqrt", "init_temperature": 2.0},
        ),
        (
            "use_temperature",
            False,
            {"ood_distance": "rmd_sqrt", "use_temperature": True},
        ),
        ("cov_type", eq.CovType.FULL, {}),
        ("cov_reg_type", "epsilon", {}),
        ("cov_reg_type", "shared", {"pred_cov_type": eq.CovType.FULL}),
    ],
)
def test_a_setting_the_fit_does_not_depend_on_is_accepted_after_it(
    tmp_path, name, value, options
) -> None:
    """``ood_distance`` without ``relative_mahal``, ``use_temperature``,
    ``cov_type`` (the training covariance) and the ``cov_reg_type`` that None used
    leave the fitted covariances and KDEs valid: assigned after the fit, the model
    predicts the OOD scores it predicted before and saves a file that holds the value
    and predicts as the model."""
    model, x, _ = quick_protonet(**options)
    before = model.predict(x)
    setattr(model, name, value)
    assert torch.equal(model.predict(x).ood_scores, before.ood_scores)
    path = str(tmp_path / "m.eq")
    model.save(path)
    loaded = eq.load_equine_model(path)
    assert getattr(loaded, name) == value
    _assert_same_predictions(loaded, model.predict(x), x)


@pytest.mark.parametrize(
    "pred_cov_type, value, shown, repair",
    [
        pytest.param(
            None, "typo", "'typo'", "set it to 'epsilon' or 'shared'", id="typo"
        ),
        pytest.param(None, 5, "a int", "set it to 'epsilon' or 'shared'", id="int"),
        pytest.param(
            eq.CovType.UNIT,
            "typo",
            "'typo'",
            "set model.model.cov_reg_type to 'epsilon'",
            id="typo-unit-both",
        ),
    ],
)
def test_save_refuses_an_unknown_cov_reg_type_set_by_attribute(
    tmp_path, pred_cov_type, value, shown, repair
) -> None:
    """An unknown ``model.model.cov_reg_type`` set after training is refused by
    ``save``, which writes nothing; on a model whose covariance types are both
    UNIT the message offers only ``"epsilon"``. The value the message asks for
    saves a file that reloads to the same classes and OOD scores."""
    model, x, _ = quick_protonet(pred_cov_type=pred_cov_type)
    out = model.predict(x)
    model.model.cov_reg_type = value
    path = tmp_path / "m.eq"
    with pytest.raises(ValueError) as err:
        model.save(str(path))
    assert str(err.value) == (
        "model.model.cov_reg_type must be one of ['epsilon', 'shared']; got "
        f"{shown}; {repair}, then save."
    )
    assert not path.exists()

    model.model.cov_reg_type = "epsilon"
    model.save(str(path))
    _assert_same_predictions(eq.load_equine_model(str(path)), out, x)


def _unknown_cov_reg_type(shown: str) -> str:
    return f"cov_reg_type must be one of ['epsilon', 'shared']; got {shown}."


_UNKNOWN_WITH_UNIT = (
    "cov_reg_type must be one of ['epsilon', 'shared']; got 'typo'; pass "
    "cov_reg_type='epsilon', or 'shared' with a cov_type or pred_cov_type of "
    "CovType.DIAGONAL or CovType.FULL."
)


_SHARED_WITH_UNIT = (
    "cov_reg_type is 'shared', which pools DIAGONAL or FULL covariances, and "
    "cov_type and pred_cov_type are CovType.UNIT; pass a cov_type or pred_cov_type "
    "of CovType.DIAGONAL or CovType.FULL, or cov_reg_type='epsilon'."
)


@pytest.mark.parametrize(
    ("changes", "error", "message", "repair"),
    [
        pytest.param(
            {"cov_reg_type": "typo"},
            ValueError,
            _unknown_cov_reg_type("'typo'"),
            {"cov_reg_type": "epsilon"},
            id="unknown",
        ),
        *[
            pytest.param(
                {"cov_reg_type": "typo", "pred_cov_type": eq.CovType.UNIT},
                ValueError,
                _UNKNOWN_WITH_UNIT,
                repair,
                id=f"unknown-unit-both-repair-{name}",
            )
            for name, repair in (
                ("epsilon", {"cov_reg_type": "epsilon"}),
                (
                    "shared-cov_type",
                    {"cov_reg_type": "shared", "cov_type": eq.CovType.DIAGONAL},
                ),
                (
                    "shared-pred_cov_type",
                    {"cov_reg_type": "shared", "pred_cov_type": eq.CovType.FULL},
                ),
            )
        ],
        pytest.param(
            {"cov_reg_type": "shared", "pred_cov_type": eq.CovType.UNIT},
            ValueError,
            _SHARED_WITH_UNIT,
            {"cov_type": eq.CovType.DIAGONAL},
            id="shared-unit-both-repair-cov_type",
        ),
        pytest.param(
            {"cov_reg_type": "shared", "pred_cov_type": eq.CovType.UNIT},
            ValueError,
            _SHARED_WITH_UNIT,
            {"pred_cov_type": eq.CovType.FULL},
            id="shared-unit-both-repair-pred_cov_type",
        ),
        pytest.param(
            {
                "cov_reg_type": "shared",
                "cov_type": eq.CovType.UNIT,
                "pred_cov_type": eq.CovType.UNIT,
            },
            ValueError,
            _SHARED_WITH_UNIT,
            {"cov_reg_type": "epsilon"},
            id="shared-unit-both-repair-epsilon",
        ),
        pytest.param(
            {"cov_reg_type": 5},
            BeartypeCallHintParamViolation,
            None,
            {"cov_reg_type": "epsilon"},
            marks=pytest.mark.contracts,
            id="int-contracts-on",
        ),
        pytest.param(
            {"cov_reg_type": 5},
            ValueError,
            _unknown_cov_reg_type("a int"),
            {"cov_reg_type": "epsilon"},
            marks=pytest.mark.skipif(
                __debug__, reason="beartype refuses the wrong type first"
            ),
            id="int-python-O",
        ),
    ],
)
def test_cov_reg_type_is_checked_at_construction(
    changes, error, message, repair
) -> None:
    """An unknown ``cov_reg_type``, or ``"shared"`` with a UNIT ``cov_type`` and
    ``pred_cov_type``, is refused; the settings the message asks for train."""
    with pytest.raises(error) as err:
        eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, **changes)
    if message is not None:
        assert str(err.value) == message

    repaired = {**changes, **repair}
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, **repaired
    )
    dataset, x, _ = separable_dataset()
    model.train_model(dataset, num_episodes=2, support_size=10, way=3, episode_size=30)
    assert model.cov_reg_type == repaired["cov_reg_type"]
    assert model.model.cov_reg_type == repaired["cov_reg_type"]
    assert_valid_prediction(model.predict(x), len(x), CLASSES)


@pytest.mark.parametrize("cov_type", list(eq.CovType))
@pytest.mark.parametrize(
    "cov_reg_type, shown",
    [
        pytest.param("typo", "'typo'", id="typo"),
        pytest.param(
            5,
            "a int",
            marks=pytest.mark.skipif(
                __debug__, reason="beartype refuses the wrong type first"
            ),
            id="int-python-O",
        ),
        pytest.param(
            None,
            "a NoneType",
            marks=pytest.mark.skipif(
                __debug__, reason="beartype refuses the wrong type first"
            ),
            id="none-python-O",
        ),
    ],
)
def test_protonet_refuses_an_unknown_cov_reg_type(
    cov_type, cov_reg_type, shown
) -> None:
    """``regularize_covariance`` refuses a ``cov_reg_type`` other than ``"epsilon"``
    and ``"shared"``; ``"epsilon"`` regularizes the same covariances."""
    torch.manual_seed(0)
    proto = Protonet(torch.nn.Identity(), 3, cov_type, "epsilon", 1e-5)
    proto.train()
    proto.update_support(
        OrderedDict({0: torch.randn(5, 3), 1: torch.randn(5, 3)}),
    )
    covariances = OrderedDict(enumerate(proto.covariance))
    with pytest.raises(ValueError) as err:
        proto.regularize_covariance(covariances, cov_type, cov_reg_type)
    assert str(err.value) == _unknown_cov_reg_type(shown)
    repaired = proto.regularize_covariance(covariances, cov_type, "epsilon")
    assert all(torch.isfinite(covariance).all() for covariance in repaired.values())


def _three_class_data(sizes: tuple[int, int, int]):
    x = torch.cat([torch.randn(n, FEATURES) + 5 * i for i, n in enumerate(sizes)])
    y = torch.cat([torch.full((n,), float(i)) for i, n in enumerate(sizes)])
    return x, y


def test_update_support_refuses_a_class_left_with_one_support_example() -> None:
    model, _, _ = quick_protonet()
    support = model.get_support()
    x, y = _three_class_data((10, 10, 2))
    with pytest.raises(ValueError, match="Class 2 has 1 support example"):
        model.update_support(x, y, calib_frac=0.5, label_names=["a", "b", "c"])
    assert model.get_support() is support
    assert model.get_label_names() is None


def test_update_support_refuses_a_class_left_with_one_calibration_example() -> None:
    model, _, _ = quick_protonet()
    support, kdes = model.get_support(), dict(model.outlier_score_kde)
    x, y = _three_class_data((10, 10, 6))
    with pytest.raises(ValueError, match="Class 2 has 1 calibration example"):
        model.update_support(x, y, calib_frac=0.2)
    assert model.get_support() is support
    assert model.outlier_score_kde == kdes


def test_train_model_refuses_a_class_with_one_calibration_example() -> None:
    torch.manual_seed(0)
    x, y = _three_class_data((30, 30, 7))
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, use_temperature=True
    )
    model.eval()
    with torch.no_grad():
        model.temperature.fill_(0.5)
    before = model_state(model)
    with pytest.raises(ValueError, match="Class 2 has 1 calibration example"):
        model.train_model(
            torch.utils.data.TensorDataset(x, y),
            num_episodes=5,
            calib_frac=0.2,
            support_size=4,
            way=3,
            episode_size=30,
        )
    assert_model_unchanged(model, before)


@pytest.mark.parametrize(
    "sizes, calib_frac, support_size, num_episodes, left, needed",
    [
        ((30, 30, 3), 0.9, 2, 5, 0, 3),
        ((30, 30, 4), 0.8, 2, 5, 1, 3),
        ((30, 30, 3), 0.9, 2, 0, 0, 2),
        ((20, 20, 19), 0.2, 16, 0, 15, 16),
    ],
)
def test_train_model_refuses_a_class_without_enough_training_examples(
    sizes, calib_frac, support_size, num_episodes, left, needed
) -> None:
    torch.manual_seed(0)
    x, y = _three_class_data(sizes)
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    before = model_state(model)
    with pytest.raises(
        ValueError, match=f"Class 2 has {left} training example.*at least {needed}"
    ):
        model.train_model(
            torch.utils.data.TensorDataset(x, y),
            num_episodes=num_episodes,
            calib_frac=calib_frac,
            support_size=support_size,
            way=2,
            episode_size=10,
        )
    assert_model_unchanged(model, before)


def test_update_support_leaves_the_model_as_it_was_when_a_later_step_fails(
    monkeypatch,
) -> None:
    model, _, _ = quick_protonet()
    support, kdes = model.get_support(), dict(model.outlier_score_kde)
    tensors = stored_tensors(model)

    def fail(ood_dists, calib_y, ood_magnitudes, calib_x):
        raise ValueError("fitting failed")

    monkeypatch.setattr(model, "_fit_outlier_scores", fail)
    x, y = _three_class_data((10, 10, 10))
    with pytest.raises(ValueError, match="fitting failed"):
        model.update_support(x, y, calib_frac=0.5, label_names=["a", "b", "c"])
    assert model.get_support() is support
    assert model.outlier_score_kde == kdes
    restored = stored_tensors(model)
    assert restored.keys() == tensors.keys()
    assert all(restored[name] is tensors[name] for name in tensors)
    assert model.get_label_names() is None


def test_a_failed_train_model_leaves_an_untrained_model_in_eval_mode() -> None:
    model, x, y = quick_protonet(cov_type=eq.CovType.DIAGONAL)

    def interrupt(*args):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        model.train_model(
            torch.utils.data.TensorDataset(x, y),
            num_episodes=2,
            calib_frac=0.2,
            support_size=10,
            loss_fn=interrupt,
        )
    assert not any(module.training for module in model.modules())
    assert len(model.support) == 0 and len(model.outlier_score_kde) == 0
    assert model.prototypes.numel() == 0
    copy.deepcopy(model)
    model.update_support(x, y, calib_frac=0.2)
    assert_valid_prediction(model.predict(x), len(x), CLASSES)


def _recording_loss(losses: list[torch.Tensor], convert=lambda loss: loss):
    """Cross-entropy passed through ``convert``, appending each episode's loss
    tensor to ``losses``."""

    def loss_fn(logits, labels):
        loss = convert(torch.nn.functional.cross_entropy(logits, labels))
        losses.append(loss)
        return loss

    return loss_fn


def _train_loss(loss_fn, num_episodes: int, model=None) -> list[float]:
    """``train_model(...)["train_loss"]`` of ``model`` (by default a new seeded
    Protonet) trained on ``separable_dataset()`` with ``loss_fn``."""
    torch.manual_seed(0)
    dataset, _, _ = separable_dataset()
    if model is None:
        model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    result = model.train_model(
        dataset,
        num_episodes=num_episodes,
        support_size=10,
        way=3,
        episode_size=30,
        loss_fn=loss_fn,
    )
    return result["train_loss"]


@pytest.mark.parametrize("num_episodes", [1, 5])
def test_train_model_returns_each_episode_loss(num_episodes) -> None:
    """``train_loss`` holds one float per episode: that episode's loss."""
    losses: list[torch.Tensor] = []
    train_loss = _train_loss(_recording_loss(losses), num_episodes)
    assert len(losses) == num_episodes
    assert all(type(value) is float for value in train_loss)
    assert train_loss == [float(loss.detach()) for loss in losses]


@pytest.mark.parametrize("num_episodes", [0, -1])
def test_train_model_without_episodes_returns_an_empty_train_loss(
    num_episodes,
) -> None:
    assert _train_loss(torch.nn.functional.cross_entropy, num_episodes) == []


@pytest.mark.parametrize("shape", [(), (1,), (1, 1)], ids=str)
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float64],
    ids=str,
)
def test_a_one_element_loss_of_any_float_dtype_gives_one_float_per_episode(
    shape, dtype
) -> None:
    losses: list[torch.Tensor] = []
    loss_fn = _recording_loss(losses, lambda loss: loss.to(dtype).reshape(shape))
    train_loss = _train_loss(loss_fn, 3)
    assert all(loss.dtype == dtype and loss.shape == shape for loss in losses)
    assert train_loss == [float(loss.detach().double()) for loss in losses]


def test_a_loss_whose_dtype_changes_between_episodes_gives_each_value() -> None:
    """Losses in float8_e4m3fn, bfloat16, float64 and float16, in turn."""
    dtypes = [torch.float8_e4m3fn, torch.bfloat16, torch.float64, torch.float16]
    losses: list[torch.Tensor] = []
    loss_fn = _recording_loss(losses, lambda loss: loss.to(dtypes[len(losses) % 4]))
    train_loss = _train_loss(loss_fn, 6)
    assert [loss.dtype for loss in losses] == dtypes + dtypes[:2]
    assert train_loss == [float(loss.detach().double()) for loss in losses]


def test_train_model_reads_no_episode_loss_on_the_host(monkeypatch) -> None:
    """No episode's loss, or a view of one, is read with ``item()``, ``float()``
    or ``tolist()`` during training, and nothing read that way requires grad."""
    read: list[torch.Tensor] = []
    for name in ("item", "__float__", "tolist"):
        original = getattr(torch.Tensor, name)

        def recording(self, *args, _original=original, **kwargs):
            read.append(self)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, recording)
    losses: list[torch.Tensor] = []
    _train_loss(_recording_loss(losses), 3)
    monkeypatch.undo()
    assert len(losses) == 3
    storages = {loss.untyped_storage().data_ptr() for loss in losses}
    assert read
    assert storages.isdisjoint(t.untyped_storage().data_ptr() for t in read)
    assert not any(t.requires_grad for t in read)


def test_train_loss_after_a_failed_run_holds_the_next_runs_episodes_only() -> None:
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    losses: list[torch.Tensor] = []
    record = _recording_loss(losses)

    def interrupt_the_third_episode(logits, labels):
        if len(losses) == 2:
            raise KeyboardInterrupt
        return record(logits, labels)

    with pytest.raises(KeyboardInterrupt):
        _train_loss(interrupt_the_third_episode, 5, model)
    losses.clear()
    train_loss = _train_loss(_recording_loss(losses), 2, model)
    assert train_loss == [float(loss.detach()) for loss in losses]
    assert len(train_loss) == 2


def test_outlier_scores_keep_the_kdes_when_a_kde_fit_fails(monkeypatch) -> None:
    model, _, _ = quick_protonet()
    kdes = dict(model.outlier_score_kde)
    fit = eq.equine_protonet.gaussian_kde
    calls = []

    def fail_on_the_second_class(dataset):
        calls.append(dataset)
        if len(calls) == 2:
            raise RuntimeError("fit failed")
        return fit(dataset)

    monkeypatch.setattr(eq.equine_protonet, "gaussian_kde", fail_on_the_second_class)
    ood_dists = torch.tensor([2.0, 3.0, 1.0, 4.0, 5.0, 6.0])
    calib_y = torch.tensor([0, 0, 1, 1, 2, 2])
    with pytest.raises(RuntimeError, match="fit failed"):
        model._fit_outlier_scores(
            ood_dists, calib_y, ood_dists.abs(), torch.arange(6)[:, None]
        )
    assert model.outlier_score_kde == kdes


def test_outlier_scores_refuse_a_non_finite_distance_and_keep_the_kdes() -> None:
    model, _, _ = quick_protonet()
    kdes = dict(model.outlier_score_kde)
    ood_dists = torch.tensor([2.0, 3.0, 1.0, 4.0, 5.0, float("inf")])
    calib_y = torch.tensor([0, 0, 1, 1, 2, 2])
    with pytest.raises(ValueError, match="class 2 has a NaN or infinite"):
        model._fit_outlier_scores(
            ood_dists, calib_y, ood_dists.abs(), torch.arange(6)[:, None]
        )
    assert model.outlier_score_kde == kdes


def test_train_model_without_episodes_needs_only_support_size_rows() -> None:
    torch.manual_seed(1)
    x, y = _three_class_data((20, 20, 20))
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    model.train_model(
        torch.utils.data.TensorDataset(x, y),
        num_episodes=0,
        calib_frac=0.2,
        support_size=16,
    )
    assert [len(rows) for rows in model.get_support().values()] == [16, 16, 16]


def test_train_model_accepts_one_query_example_per_class() -> None:
    torch.manual_seed(0)
    dataset, _, _ = separable_dataset()
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    model.train_model(
        dataset, num_episodes=2, support_size=10, way=CLASSES, episode_size=CLASSES
    )
    assert [len(rows) for rows in model.get_support().values()] == [10, 10, 10]


@pytest.mark.parametrize("way, episode_size", [(1, 100), (3, 0)])
def test_train_model_without_episodes_accepts_any_way_and_episode_size(
    way, episode_size
) -> None:
    torch.manual_seed(0)
    dataset, _, _ = separable_dataset()
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    model.train_model(
        dataset, num_episodes=0, support_size=10, way=way, episode_size=episode_size
    )
    assert [len(rows) for rows in model.get_support().values()] == [10, 10, 10]


class _FlatRows(torch.nn.Module):
    """A linear embedding of each example flattened to a row; a 1-D input is one
    feature per example."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(1, CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.reshape(len(x), -1))


def _one_feature_dataset(rows: bool) -> torch.utils.data.TensorDataset:
    """The first feature of ``separable_dataset``: 1-D, or one column per row."""
    _, x, y = separable_dataset()
    feature = x[:, 0] + 3 * y
    return torch.utils.data.TensorDataset(
        feature.unsqueeze(1) if rows else feature, y.float()
    )


def _one_class(dataset):
    x, y = dataset[:]
    keep = y == 0
    return torch.utils.data.TensorDataset(x[keep], y[keep])


def _labels_on_meta(dataset):
    x, y = dataset[:]
    return torch.utils.data.TensorDataset(x, y.to("meta"))


def _with_temperature() -> tuple[eq.EquineProtonet, torch.utils.data.TensorDataset]:
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, use_temperature=True
    )
    return model, separable_dataset()[0]


def _without_temperature() -> tuple[eq.EquineProtonet, torch.utils.data.TensorDataset]:
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    return model, separable_dataset()[0]


def _one_feature_model() -> tuple[eq.EquineProtonet, torch.utils.data.TensorDataset]:
    model = eq.EquineProtonet(_FlatRows(), CLASSES, use_temperature=True)
    return model, _one_feature_dataset(rows=False)


_ONE_FEATURE_MESSAGE = (
    "dataset inputs must have a row dimension and at least one feature dimension; "
    "got shape (120,)."
)


@pytest.mark.parametrize(
    ("build", "changes", "message", "repair"),
    [
        *[
            pytest.param(
                _with_temperature,
                {"calib_frac": value},
                calib_frac_message(value),
                {"calib_frac": 0.2},
                id=f"calib_frac={value}",
            )
            for value in (1.5, 1.0, 0.0, -0.25, math.nan)
        ],
        *[
            pytest.param(
                _with_temperature,
                {"num_calibration_epochs": value},
                epochs_message(shown),
                {"num_calibration_epochs": 1},
                id=f"num_calibration_epochs={value}",
            )
            for value, shown in ((-1, "int -1"), (True, "bool"))
        ],
        *[
            pytest.param(
                _with_temperature,
                {"calibration_lr": value},
                lr_message(value),
                {"calibration_lr": 0.01},
                id=f"calibration_lr={value}",
            )
            for value in (0.0, -0.01, math.nan, math.inf)
        ],
        pytest.param(
            _without_temperature,
            {"calibration_lr": -0.01},
            lr_message(-0.01),
            {"calibration_lr": 0.01},
            id="calibration_lr=-0.01-without-use_temperature",
        ),
        *[
            pytest.param(
                _one_feature_model,
                {"num_episodes": episodes},
                _ONE_FEATURE_MESSAGE,
                {"dataset": _one_feature_dataset(rows=True)},
                id=f"1-d-inputs-num_episodes={episodes}",
            )
            for episodes in (3, 0)
        ],
        pytest.param(
            _with_temperature,
            {"support_size": 1},
            "support_size must be at least 2",
            {"support_size": 5},
            id="support_size=1",
        ),
        *[
            pytest.param(
                _with_temperature,
                {"way": way, "episode_size": episode_size},
                message,
                {"way": 3, "episode_size": 30},
                id=f"way={way}-episode_size={episode_size}",
            )
            for way, episode_size, message in (
                (1, 1, "way must be between 2 and the number of classes"),
                (0, 30, "way must be between 2 and the number of classes"),
                (4, 30, "way must be between 2 and the number of classes"),
                (3, 2, "episode_size must be at least way"),
            )
        ],
        *[
            pytest.param(
                _with_temperature,
                {"dataset": _one_class(separable_dataset()[0]), "num_episodes": n},
                "dataset must hold at least 2 classes, got 1",
                {"dataset": separable_dataset()[0]},
                id=f"one-class-num_episodes={n}",
            )
            for n in (0, 1)
        ],
        pytest.param(
            _with_temperature,
            {"dataset": _labels_on_meta(separable_dataset()[0])},
            "dataset labels (meta) and dataset inputs (cpu) are on different devices; "
            "put dataset labels on cpu.",
            {"dataset": separable_dataset()[0]},
            id="dataset-labels-on-another-device",
        ),
    ],
)
def test_train_model_refuses_bad_input(build, changes, message, repair) -> None:
    """Each refusal names the argument, draws no random numbers and leaves the
    model as it was; the call its message asks for trains it."""
    torch.manual_seed(0)
    model, dataset = build()
    model.eval()
    with torch.no_grad():
        model.temperature.fill_(0.5)
    args = {
        "dataset": dataset,
        "num_episodes": 3,
        "calib_frac": 0.2,
        "support_size": 5,
        "way": 3,
        "episode_size": 30,
        "num_calibration_epochs": 1,
        "calibration_lr": 0.01,
        **changes,
    }
    before = model_state(model)
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match=re.escape(message)):
        model.train_model(**args)
    assert_model_unchanged(model, before)
    assert torch.equal(torch.get_rng_state(), rng), "the refusal drew random numbers"

    args.update(repair)
    model.train_model(**args)
    assert list(model.get_support()) == list(range(CLASSES))


_WRONG_NUMBER_TYPES = [
    ({"calib_frac": 0}, "int-calib_frac-0", calib_frac_message(0)),
    ({"calib_frac": 1}, "int-calib_frac-1", calib_frac_message(1)),
    ({"calibration_lr": 0}, "int-calibration_lr-0", lr_message(0)),
    ({"calibration_lr": 1}, "int-calibration_lr-1", lr_message(1)),
    ({"calibration_lr": True}, "bool-calibration_lr", lr_message(True)),
    (
        {"num_calibration_epochs": 1.0},
        "float-num_calibration_epochs",
        epochs_message("float"),
    ),
]


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        *[
            pytest.param(
                changes,
                BeartypeCallHintParamViolation,
                None,
                marks=pytest.mark.contracts,
                id=f"{name}-contracts-on",
            )
            for changes, name, _ in _WRONG_NUMBER_TYPES
        ],
        *[
            pytest.param(
                changes,
                ValueError,
                message,
                marks=pytest.mark.skipif(
                    __debug__, reason="beartype refuses the wrong type first"
                ),
                id=f"{name}-python-O",
            )
            for changes, name, message in _WRONG_NUMBER_TYPES
        ],
    ],
)
def test_train_model_refuses_a_wrong_number_type(changes, error, message) -> None:
    """An int ``calib_frac``, an int or bool ``calibration_lr``, or a float
    ``num_calibration_epochs``, is a type error while contracts are on and a
    ``ValueError`` under python -O; the model is left as it was, and the values the
    message asks for train it."""
    torch.manual_seed(0)
    model, dataset = _with_temperature()
    args = {
        "dataset": dataset,
        "num_episodes": 3,
        "calib_frac": 0.2,
        "support_size": 5,
        "way": 3,
        "episode_size": 30,
        "num_calibration_epochs": 1,
        "calibration_lr": 0.01,
    }
    before = model_state(model)
    rng = torch.get_rng_state()
    with pytest.raises(error, match=None if message is None else re.escape(message)):
        model.train_model(**{**args, **changes})
    assert_model_unchanged(model, before)
    assert torch.equal(torch.get_rng_state(), rng), "the refusal drew random numbers"

    model.train_model(**args)
    assert list(model.get_support()) == list(range(CLASSES))


@pytest.mark.parametrize(
    ("changes", "message", "repair"),
    [
        *[
            pytest.param(
                {"num_calibration_epochs": value},
                epochs_message(shown),
                {"num_calibration_epochs": 1},
                id=f"num_calibration_epochs={value}",
            )
            for value, shown in ((-1, "int -1"), (True, "bool"))
        ],
        *[
            pytest.param(
                {"calibration_lr": value},
                lr_message(value),
                {"calibration_lr": 0.01},
                id=f"calibration_lr={value}",
            )
            for value in (0.0, -0.01, math.nan, math.inf)
        ],
    ],
)
def test_calibrate_temperature_refuses_bad_input(changes, message, repair) -> None:
    """Each refusal names the argument and leaves the model as it was, the
    temperature and its ``requires_grad`` included; the call its message asks for
    calibrates the temperature."""
    model, x, y = quick_protonet()
    with torch.no_grad():
        model.temperature.fill_(0.5)
    args = {"num_calibration_epochs": 1, "calibration_lr": 0.01, **changes}
    before = model_state(model)
    with pytest.raises(ValueError, match=re.escape(message)):
        model.calibrate_temperature(x, y, **args)
    assert_model_unchanged(model, before)

    args.update(repair)
    model.calibrate_temperature(x, y, **args)
    assert model.temperature.item() != 0.5
    assert not model.temperature.requires_grad


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        *[
            pytest.param(
                changes,
                BeartypeCallHintParamViolation,
                None,
                marks=pytest.mark.contracts,
                id=f"{name}-contracts-on",
            )
            for changes, name, _ in _WRONG_NUMBER_TYPES[2:]
        ],
        *[
            pytest.param(
                changes,
                ValueError,
                message,
                marks=pytest.mark.skipif(
                    __debug__, reason="beartype refuses the wrong type first"
                ),
                id=f"{name}-python-O",
            )
            for changes, name, message in _WRONG_NUMBER_TYPES[2:]
        ],
    ],
)
def test_calibrate_temperature_refuses_a_wrong_number_type(
    changes, error, message
) -> None:
    """An int or bool ``calibration_lr`` or a float ``num_calibration_epochs`` is a
    type error while contracts are on and a ``ValueError`` under python -O; the model
    is left as it was, and the values the message asks for calibrate the
    temperature."""
    model, x, y = quick_protonet()
    with torch.no_grad():
        model.temperature.fill_(0.5)
    before = model_state(model)
    with pytest.raises(error, match=None if message is None else re.escape(message)):
        model.calibrate_temperature(x, y, **changes)
    assert_model_unchanged(model, before)

    model.calibrate_temperature(x, y, num_calibration_epochs=1, calibration_lr=0.01)
    assert model.temperature.item() != 0.5


_REFUSED_CLASS_1 = (
    r"^Every calibration example of class 1 has the same OOD distance up to "
    r"rounding \(\S+ to \S+\); fitting its outlier score needs distances that "
    r"differ by more\. Give class 1 calibration examples with different OOD "
    r"distances \(calib_x and calib_y, or a larger calib_frac\), or build the "
    r"model with min_kde_samples to share the pooled KDE\.$"
)


@pytest.mark.parametrize("value", [1.0, 0.0], ids=["one", "zero"])
def test_outlier_scores_refuse_equal_distances_and_keep_the_kdes(value) -> None:
    model, _, _ = quick_protonet()
    kdes = dict(model.outlier_score_kde)
    ood_dists = torch.tensor([2.0, 3.0, value, value, 4.0, 5.0])
    calib_y = torch.tensor([0, 0, 1, 1, 2, 2])
    with pytest.raises(ValueError, match=_REFUSED_CLASS_1):
        model._fit_outlier_scores(
            ood_dists, calib_y, ood_dists.abs(), torch.arange(6)[:, None]
        )
    assert model.outlier_score_kde == kdes


# The magnitude of the distances class 1's OOD distances are computed from, and
# its first OOD distance.
_ROUNDING_CASES = {
    "at -1": (1.0, -1.0),
    "near 0": (8.0, 0.0),
    "at -2**20": (2.0**20, -(2.0**20)),
}


def _class_1_at_the_tolerance(dtype, case, wider):
    """OOD distances, their magnitudes and labels for classes 0, 1 and 2, three
    examples each. Class 1's magnitudes are half, all and a quarter of
    ``magnitude``, and its distances span exactly 64 machine epsilons of
    ``dtype`` times ``magnitude``, or one representable value more when
    ``wider``; classes 0 and 2 are their own magnitudes."""
    magnitude, first = _ROUNDING_CASES[case]
    tolerance = 64 * torch.finfo(dtype).eps * magnitude
    last = torch.tensor(first + tolerance, dtype=dtype)
    assert float(last) - first == tolerance
    if wider:
        last = torch.nextafter(last, torch.tensor(math.inf, dtype=dtype))
    ood_dists = torch.cat(
        [
            torch.tensor([2.0, 3.0, 4.0, first, first], dtype=dtype),
            last.reshape(1),
            torch.tensor([5.0, 6.0, 7.0], dtype=dtype),
        ]
    )
    magnitudes = ood_dists.abs()
    magnitudes[3:6] = torch.tensor([magnitude / 2, magnitude, magnitude / 4])
    calib_y = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    return ood_dists, magnitudes, calib_y


@pytest.mark.parametrize("case", list(_ROUNDING_CASES))
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)
def test_outlier_scores_refuse_distances_equal_up_to_rounding(dtype, case) -> None:
    """A class whose OOD distances span exactly 64 machine epsilons of their
    magnitude is refused and the KDEs are kept; one representable value wider,
    its KDE is fitted on them."""
    model, _, _ = quick_protonet()
    kdes = dict(model.outlier_score_kde)
    ood_dists, magnitudes, calib_y = _class_1_at_the_tolerance(dtype, case, False)
    with pytest.raises(ValueError, match=_REFUSED_CLASS_1):
        model._fit_outlier_scores(
            ood_dists, calib_y, magnitudes, torch.arange(9)[:, None]
        )
    assert model.outlier_score_kde == kdes
    ood_dists, magnitudes, calib_y = _class_1_at_the_tolerance(dtype, case, True)
    model._fit_outlier_scores(ood_dists, calib_y, magnitudes, torch.arange(9)[:, None])
    assert model.outlier_score_kde[1].dataset[0].tolist() == ood_dists[3:6].tolist()


def _fit_class_0(options, calib_0, calib_1, model=None):
    """``model``, or a float64 Protonet over the identity of one feature built with
    ``options`` (``epsilon`` assigned after construction), after ``update_support``
    on the support rows -1 and 1 (class 0) and 9 and 11 (class 1) and the
    calibration rows ``calib_0`` (class 0) and ``calib_1`` (class 1)."""
    if model is None:
        options = dict(options)
        epsilon = options.pop("epsilon", DEFAULT_EPSILON)
        model = eq.EquineProtonet(torch.nn.Identity(), 1, **options).double()
        model.epsilon = epsilon
    model.update_support(
        torch.tensor([[-1.0], [1.0], [9.0], [11.0]], dtype=torch.float64),
        torch.tensor([0, 0, 1, 1]),
        calib_x=torch.tensor(calib_0 + calib_1, dtype=torch.float64)[:, None],
        calib_y=torch.tensor([0] * len(calib_0) + [1] * len(calib_1)),
    )
    return model


# Class 0's calibration rows whose OOD distances' variance overflows float64 (with
# "rmd_sq"); with _ABSOLUTE, rows whose variance underflows float64, rounds to a
# KDE covariance of 0, or gives a subnormal KDE covariance.
_OVERFLOW = [0.1, 1e78]
_UNDERFLOW = [k * 1e-162 for k in range(1, 7)]
_ZERO_COVARIANCE = [
    4.636086249933163e-162,
    6.61768624475411e-162,
    9.466285207509257e-163,
    4.1793495523655615e-162,
    9.741660529590654e-162,
    1.4231381297408181e-162,
]
_SUBNORMAL = [k * 1e-157 for k in range(1, 7)]
_ABSOLUTE = {"relative_mahal": False, "epsilon": 0.0}
_POOLED = {"min_kde_samples": 2}
_SQUARED = {"ood_distance": "rmd_sq"}
_SPREAD_TOO_FAR = (
    r"^The OOD distances of {} \([^)]+\) spread too far for float64 to hold their "
    r"variance; give calibration examples whose OOD distances spread less "
    r"\(calib_x and calib_y\) or, with ood_distance='rmd_sq', use "
    r"ood_distance='rmd_sqrt', which does not square the distances\.$"
)
_DIFFER_TOO_LITTLE = (
    r"^The OOD distances of {} \([^)]+\) differ too little for float64 to hold "
    r"the covariance of their KDE in full precision, as with a model\.epsilon at "
    r"or near 0; give calibration examples whose OOD distances differ by more "
    r"\(calib_x and calib_y\){}\.$"
)
_SHARE = ", or build the model with min_kde_samples to share the pooled KDE"


def _shared_by(refusal: str, classes: str) -> str:
    """``refusal`` followed by the sentence naming ``classes`` as the classes that
    share the pooled KDE."""
    return (
        refusal.removesuffix("$")
        + rf" Classes that share this pooled KDE: {classes}\.$"
    )


_APART = [k * 1e-3 for k in range(1, 7)]
_NARROW_REPAIRS = [({**_ABSOLUTE, **_POOLED}, None), (_ABSOLUTE, _APART)]
# Per case: the options, class 0's and class 1's calibration rows, the refusal,
# and the repairs it names: options and class 0's calibration rows (None: the
# same rows) with which the fit succeeds.
_UNSCORABLE = {
    "overflow": (
        _SQUARED,
        _OVERFLOW,
        [9.5, 10.7],
        _SPREAD_TOO_FAR.format("class 0"),
        [({"ood_distance": "rmd_sqrt"}, None), (_SQUARED, [0.1, 0.3])],
    ),
    "pooled-overflow": (
        {**_SQUARED, **_POOLED},
        _OVERFLOW,
        [9.5, 10.7],
        _shared_by(_SPREAD_TOO_FAR.format("the calibration examples"), "0"),
        [
            ({**_POOLED, "ood_distance": "rmd_sqrt"}, None),
            ({**_SQUARED, **_POOLED}, [0.1, 0.3]),
        ],
    ),
    "underflow": (
        _ABSOLUTE,
        _UNDERFLOW,
        [9.5, 10.7],
        _DIFFER_TOO_LITTLE.format("class 0", _SHARE),
        _NARROW_REPAIRS,
    ),
    "zero-covariance": (
        _ABSOLUTE,
        _ZERO_COVARIANCE,
        [9.5, 10.7],
        _DIFFER_TOO_LITTLE.format("class 0", _SHARE),
        _NARROW_REPAIRS,
    ),
    "subnormal-covariance": (
        _ABSOLUTE,
        _SUBNORMAL,
        [9.5, 10.7],
        _DIFFER_TOO_LITTLE.format("class 0", _SHARE),
        _NARROW_REPAIRS,
    ),
    "pooled-underflow": (
        {**_ABSOLUTE, **_POOLED},
        _UNDERFLOW,
        [],
        _shared_by(_DIFFER_TOO_LITTLE.format("the calibration examples", ""), "0, 1"),
        [({**_ABSOLUTE, **_POOLED}, _APART)],
    ),
}


@pytest.mark.parametrize("case", list(_UNSCORABLE))
def test_outlier_scores_refuse_a_kde_whose_covariance_is_not_a_normal_float64(case):
    """Calibration OOD distances whose KDE covariance float64 does not hold as a
    normal number are refused, without a warning, naming the repairs (and the
    classes that share a refused pooled KDE), and update_support's rollback keeps
    the earlier KDEs; with each repair the fit succeeds and scores its calibration
    rows in [0, 1]."""
    options, calib_0, calib_1, refusal, repairs = _UNSCORABLE[case]
    model = _fit_class_0(options, [0.1, 0.3], [9.5, 10.7])
    kdes = dict(model.outlier_score_kde)
    with warnings.catch_warnings(), pytest.raises(ValueError, match=refusal):
        warnings.simplefilter("error")
        _fit_class_0(options, calib_0, calib_1, model)
    assert model.outlier_score_kde == kdes
    for repair, rows in repairs:
        rows = calib_0 if rows is None else rows
        repaired = _fit_class_0(repair, rows, calib_1)
        scores = repaired.predict(torch.tensor(rows, dtype=torch.float64)[:, None])
        assert bool(((scores.ood_scores >= 0) & (scores.ood_scores <= 1)).all())


@pytest.mark.parametrize(
    "rows", [_UNDERFLOW, _SUBNORMAL], ids=["underflow", "subnormal-covariance"]
)
def test_a_pooled_class_whose_kde_covariance_is_not_normal_shares_the_pooled_kde(
    rows,
) -> None:
    """With min_kde_samples, a class whose KDE covariance would be below float64's
    smallest normal number scores with the pooled KDE, as a class with fewer
    calibration examples than min_kde_samples does, and update_support warns once,
    at its caller, naming the class and the refusal; the other class keeps its
    own."""
    with pytest.warns(UserWarning) as record:
        model = _fit_class_0({**_ABSOLUTE, **_POOLED}, rows, [9.5, 10.7])
    refusal = _DIFFER_TOO_LITTLE.format("class 0", "").removesuffix("$")
    assert len(record) == 1
    assert re.match(
        refusal + r" Class 0 shares the pooled KDE\.$", str(record[0].message)
    )
    assert record[0].filename == __file__
    assert "update_support(" in linecache.getline(__file__, record[0].lineno)
    pooled = _fit_class_0({**_ABSOLUTE, "min_kde_samples": 9}, rows, [9.5, 10.7])
    x = torch.tensor(rows, dtype=torch.float64)[:, None]
    assert [kde.n for kde in model.outlier_score_kde.values()] == [8, 2]
    assert torch.equal(model.predict(x).ood_scores, pooled.predict(x).ood_scores)


def test_a_kde_covariance_a_few_times_the_smallest_normal_float64_is_fitted() -> None:
    """A class whose KDE covariance is between 2 and 4 times
    ``np.finfo(np.float64).tiny`` gets its own KDE, which scores its calibration
    rows in [0, 1]."""
    rows = [k * 2.5e-154 for k in range(1, 7)]
    model = _fit_class_0(_ABSOLUTE, rows, [9.5, 10.7])
    tiny = np.finfo(np.float64).tiny
    assert 2 * tiny < model.outlier_score_kde[0].covariance[0, 0] < 4 * tiny
    scores = model.predict(torch.tensor(rows, dtype=torch.float64)[:, None])
    assert bool(((scores.ood_scores >= 0) & (scores.ood_scores <= 1)).all())


@pytest.mark.parametrize("shared", [False, True], ids=["unused", "shared"])
def test_the_pooled_kde_is_fitted_only_when_a_class_shares_it(shared) -> None:
    """With min_kde_samples 2, OOD distances 0 and 3e-154 in each class give each
    class a KDE covariance above float64's smallest normal number and all of them
    one below it. They fit when every class has its own KDE; when class 2 has one
    calibration example and shares the pooled KDE, they are refused and the KDEs
    are kept."""
    model, _, _ = quick_protonet(min_kde_samples=2)
    kdes = dict(model.outlier_score_kde)
    rows = 5 if shared else 6
    ood_dists = torch.tensor([0.0, 3e-154] * 3, dtype=torch.float64)[:rows]
    calib_y = torch.tensor([0, 0, 1, 1, 2, 2])[:rows]
    fit = functools.partial(
        model._fit_outlier_scores,
        ood_dists,
        calib_y,
        ood_dists.abs(),
        torch.arange(rows)[:, None],
    )
    if not shared:
        fit()
        assert [kde.n for kde in model.outlier_score_kde.values()] == [2, 2, 2]
        return
    refusal = _shared_by(_DIFFER_TOO_LITTLE.format("the calibration examples", ""), "2")
    with pytest.raises(ValueError, match=refusal):
        fit()
    assert model.outlier_score_kde == kdes


@pytest.mark.parametrize(
    ("calib_0", "min_kde_samples"),
    [([0.5, 0.5], 2), ([0.1, 0.3], 3)],
    ids=["equal-distances", "too-few-examples"],
)
def test_a_class_sharing_the_pooled_kde_by_its_setting_does_not_warn(
    calib_0, min_kde_samples
) -> None:
    """With min_kde_samples, a class whose OOD distances are equal or that has
    fewer calibration examples than min_kde_samples shares the pooled KDE without a
    warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _fit_class_0(
            {"min_kde_samples": min_kde_samples}, calib_0, [9.5, 10.7, 10.1]
        )
    assert [kde.n for kde in model.outlier_score_kde.values()] == [5, 3]


def test_train_model_warns_at_its_caller_for_a_refused_class_kde(monkeypatch) -> None:
    """With min_kde_samples, train_model warns at its caller when a class's own KDE
    is refused, naming the class and the refusal."""
    outlier_kde = eq.equine_protonet._outlier_kde

    def refuse_class_0(dists, label, **options):
        if label == 0:
            raise ValueError("Refused.")
        return outlier_kde(dists, label, **options)

    monkeypatch.setattr(eq.equine_protonet, "_outlier_kde", refuse_class_0)
    with pytest.warns(UserWarning) as record:
        quick_protonet(min_kde_samples=2)
    shared = [warning for warning in record if "pooled KDE" in str(warning.message)]
    assert [str(warning.message) for warning in shared] == [
        "Refused. Class 0 shares the pooled KDE."
    ]
    assert shared[0].filename == quick_protonet.__code__.co_filename


@pytest.mark.parametrize(
    "setting",
    [dict(ood_distance="rmd_sq"), dict(), dict(relative_mahal=False)],
    ids=["rmd_sq", "rmd_sqrt", "plain"],
)
def test_ood_magnitudes_are_the_distances_each_ood_distance_subtracts(setting) -> None:
    """``_ood_dist_and_magnitude`` returns, per example, the larger magnitude of the
    class distance and the distance to the support mean (squared for "rmd_sq");
    without relative_mahal, the class distance."""
    model, x, _ = quick_protonet(**setting)
    with torch.no_grad():
        preds, dists, embeddings = model.model._forward_with_embeddings(x)
        _, magnitudes = model._ood_dist_and_magnitude(embeddings, preds, dists)
        class_distance = dists.gather(1, preds.argmax(dim=1, keepdim=True)).flatten()
        null_distance = model.model.compute_distance(
            embeddings, model.model.global_mean, model.model.global_covariance
        ).flatten()
    if "relative_mahal" in setting:
        expected = class_distance
    elif "ood_distance" in setting:
        expected = torch.maximum(class_distance**2, null_distance**2)
    else:
        expected = torch.maximum(class_distance, null_distance)
    assert torch.equal(magnitudes, expected)


@pytest.mark.parametrize("method", ["update_support", "train_model"])
def test_the_calibration_pass_judges_rounding_by_the_ood_magnitudes(
    monkeypatch, method
) -> None:
    """``update_support`` and ``train_model`` pass ``_ood_dist_and_magnitude``'s
    magnitudes to the fit: OOD distances near 1e-3 that differ by at most 1e-6,
    computed from distances of magnitude 100, are refused."""
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)

    def near_one_thousandth(X_embeddings, predictions, distances, name="X"):
        steps = torch.linspace(0.0, 1.0, len(X_embeddings), dtype=distances.dtype)
        ood_dists = 1e-3 + 1e-6 * steps
        return ood_dists, torch.full_like(ood_dists, 100.0)

    monkeypatch.setattr(model, "_ood_dist_and_magnitude", near_one_thousandth)
    with pytest.raises(ValueError, match="has the same OOD distance up to rounding"):
        if method == "update_support":
            model.update_support(x, y, calib_frac=0.2)
        else:
            model.train_model(
                torch.utils.data.TensorDataset(x, y.float()),
                num_episodes=0,
                calib_frac=0.2,
                support_size=10,
            )


@pytest.mark.parametrize("cov_type", [eq.CovType.DIAGONAL, eq.CovType.FULL])
def test_covariance_needs_two_examples_per_class(cov_type) -> None:
    proto = Protonet(
        torch.nn.Identity(), 3, cov_type, cov_reg_type="epsilon", epsilon=1e-5
    )
    support = OrderedDict({0: torch.randn(1, 3), 1: torch.randn(5, 3)})
    with pytest.raises(ValueError, match="needs at least 2 examples per class; got 1"):
        proto.update_support(support)


def test_load_refuses_a_class_with_one_support_example(tmp_path) -> None:
    model, _, _ = quick_protonet()
    checkpoint = model._to_checkpoint()
    checkpoint["support"][0] = checkpoint["support"][0][:1]
    path = str(tmp_path / "one_example.eq")
    _model_file.write(path, checkpoint)
    with pytest.raises(ValueError, match="holds 1 example\\(s\\) of class 0"):
        eq.EquineProtonet.load(path)


def test_predict_and_forward_refuse_a_one_class_support() -> None:
    """A model whose support holds one class, as an unpickled EQUINE 0.1.8 model
    can, refuses ``predict`` and ``forward`` naming the repair; after
    ``update_support`` with examples of 3 classes it predicts."""
    model, x, y = quick_protonet()
    label = next(iter(model.model.support))
    model.model.update_support(OrderedDict({label: model.model.support[label]}))
    for call in (model.predict, model):
        with pytest.raises(ValueError, match="holds one class.*Call update_support"):
            call(x[:4])
    model.update_support(x, y, calib_frac=0.2)
    assert_valid_prediction(model.predict(x[:4]), 4, CLASSES)


_CUTS = {"rows": lambda rows: rows[:1], "width": lambda rows: rows[:, :-1]}
_FLAGS = {
    "relative_mahal": ("relative_mahal", 1),
    "use_temperature": ("use_temperature", 1),
    "relative_mahal_tensor": ("relative_mahal", torch.tensor([1.0, 0.0])),
    "use_temperature_tensor": ("use_temperature", torch.tensor([1.0, 0.0])),
}


def _interrupt(*_):
    raise RuntimeError("interrupted")


@pytest.mark.parametrize("fault", [*_CUTS, "hook", *_FLAGS])
def test_a_save_refusal_names_a_repair_after_which_the_model_saves(
    fault, tmp_path
) -> None:
    """save() refuses a model whose support has a class of fewer examples than
    pred_cov_type needs or examples the embedding model cannot read, as an unpickled
    EQUINE 0.1.8 model's can, whose embedding model raises in a forward hook, or
    whose relative_mahal or use_temperature is 1 or a two-element tensor, naming the
    repair and writing nothing; after it the model saves and loads."""
    model, x, y = quick_protonet()
    if fault in _CUTS:
        support, cut = model.model.support, _CUTS[fault]
        model.model.support = OrderedDict((k, cut(v)) for k, v in support.items())
        repair = "with EquineProtonet.update_support"
        follow = functools.partial(model.update_support, x, y, calib_frac=0.2)
    elif fault == "hook":
        follow = model.embedding_model.register_forward_hook(_interrupt).remove
        repair = "; save once it embeds the support, refitting a support it cannot "
        repair += "read with EquineProtonet.update_support"
    else:
        flag, value = _FLAGS[fault]
        setattr(model, flag, value)
        repair = f"; set model.{flag} to True or False, then save"
        follow = functools.partial(setattr, model, flag, True)
    path = tmp_path / "model.eq"
    with pytest.raises(ValueError, match=rf"^Cannot save: .*{re.escape(repair)}\.$"):
        model.save(path)
    assert not any(tmp_path.iterdir())
    follow()
    model.save(path)
    assert_valid_prediction(eq.EquineProtonet.load(path).predict(x), len(x), CLASSES)


@pytest.mark.parametrize("value", ["unit", None])
def test_save_names_a_pred_cov_type_that_is_not_a_cov_type_assigned_after_the_fit(
    value, tmp_path
) -> None:
    """save() of a model whose pred_cov_type is assigned a value that is not a CovType
    after the fit, and whose support holds one example per class, raises the
    ValueError naming pred_cov_type and writes nothing."""
    model, _, _ = quick_protonet()
    model.model.pred_cov_type = value
    support = model.model.support
    model.model.support = OrderedDict((k, v[:1]) for k, v in support.items())
    with pytest.raises(
        ValueError,
        match=r"^EquineProtonet\.save: model\.model\.pred_cov_type changed after the "
        r"covariances and outlier scores were fitted; ",
    ):
        model.save(tmp_path / "model.eq")
    assert not any(tmp_path.iterdir())


def test_save_leaves_the_random_state_modes_and_buffers_as_they_were(tmp_path) -> None:
    """save() of a model in training mode over an embedding with BatchNorm and
    dropout leaves torch's random state, every module's mode and every buffer as
    they were."""

    @eq.embedding_architecture("equine.tests.batch_norm_dropout")
    class Noisy(torch.nn.Module):
        def __init__(self, tensor_dim: int, num_classes: int) -> None:
            super().__init__()
            self.stack = torch.nn.Sequential(
                torch.nn.Linear(tensor_dim, 16),
                torch.nn.BatchNorm1d(16),
                torch.nn.Dropout(0.5),
                torch.nn.Linear(16, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.stack(x)

    model, _, _ = quick_protonet(lambda: Noisy(FEATURES, CLASSES))
    model.train()
    before, random_state = model_state(model), torch.get_rng_state()
    model.save(tmp_path / "model.eq")
    assert torch.equal(torch.get_rng_state(), random_state)
    assert_model_unchanged(model, before)


def test_save_refuses_an_untrained_model(tmp_path) -> None:
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    with pytest.raises(RuntimeError, match="no support examples to save"):
        model.save(str(tmp_path / "untrained.eq"))
    assert not (tmp_path / "untrained.eq").exists()


def test_equine_protonet_deepcopy_after_update_support() -> None:
    """A Protonet's public ``update_support`` keeps no autograd history."""
    model, x, y = quick_protonet()
    model.update_support(x, y, calib_frac=0.2)
    for name, t in stored_tensors(model).items():
        assert t.grad_fn is None, f"{name} still has a grad_fn"
    copy.deepcopy(model)


def _ood_scores_from_kde(model, rows, label):
    """The OOD scores of ``rows`` computed with the KDE fitted for ``label``."""
    with torch.no_grad():
        preds, dists, embeddings = model.model._forward_with_embeddings(rows)
        ood_dists = model._ood_dist_and_magnitude(embeddings, preds, dists)[0]
    kde = model.outlier_score_kde[label]
    tails = [kde.integrate_box_1d(d, float("inf")) for d in ood_dists.tolist()]
    scores = [1.0 - min(max(float(p), 0.0), 1.0) for p in tails]
    return torch.tensor(scores, dtype=ood_dists.dtype)


@pytest.mark.parametrize("labels", [(1, 2, 3), (0, 2, 5)])
def test_non_contiguous_labels_predict_like_labels_from_zero(labels) -> None:
    reference, x, _ = quick_protonet(labels=(0, 1, 2))
    model, _, _ = quick_protonet(labels=labels)
    assert list(model.get_support()) == list(labels)
    expected, out = reference.predict(x), model.predict(x)
    assert torch.equal(out.classes, expected.classes)
    assert torch.equal(out.ood_scores, expected.ood_scores)


def test_ood_score_uses_the_kde_of_the_predicted_label() -> None:
    model, x, y = quick_protonet(labels=(0, 2, 5))
    rows = x[y == 5]
    out = model.predict(rows)
    assert out.classes.argmax(dim=1).tolist() == [2] * len(rows)
    expected = _ood_scores_from_kde(model, rows, 5)
    torch.testing.assert_close(out.ood_scores, expected, atol=1e-6, rtol=0)


def test_calibrate_temperature_rejects_a_label_outside_the_support() -> None:
    model, x, _ = quick_protonet(labels=(0, 2, 5))
    with pytest.raises(ValueError, match=r"Labels \[1.0\] are not among"):
        model.calibrate_temperature(x[:3], torch.tensor([0.0, 1.0, 2.0]))


def test_calibrate_temperature_targets_the_column_of_a_float16_label_exactly() -> None:
    """A float16 ``calib_y`` of 2052 targets class 2052's column, as an int64 one
    does, not that of class 2051, which float16 rounds to 2052."""
    x = torch.tensor([[0.0], [1.0], [10.0], [11.0]])
    y = torch.tensor([2051, 2051, 2052, 2052])
    temperatures = []
    for dtype in (torch.int64, torch.float16):
        model = eq.EquineProtonet(
            torch.nn.Identity(), emb_out_dim=1, use_temperature=True
        )
        model.update_support(x, y, calib_x=x + 0.2, calib_y=y)
        model.calibrate_temperature(
            torch.tensor([[10.5], [10.4], [10.6]]),
            torch.full((3,), 2052, dtype=dtype),
            num_calibration_epochs=5,
            calibration_lr=0.1,
        )
        temperatures.append(model.temperature.item())
    assert temperatures[0] == temperatures[1]


@pytest.mark.parametrize("classes", [2, 20])
@pytest.mark.parametrize("min_kde_samples", [None, 2])
def test_float_labels_beyond_int64_fit_save_load_and_predict(
    tmp_path, min_kde_samples, classes
) -> None:
    """Classes 0 to ``classes - 2`` and 2**70 of a float32 ``support_y``: each
    outlier score is fitted on the class's own 3 calibration examples, and the saved
    model loads and predicts as the fitted one."""
    torch.manual_seed(0)
    model = eq.EquineProtonet(
        eq.MLP(1, [4], 2), emb_out_dim=2, min_kde_samples=min_kde_samples
    )
    labels = [*range(classes - 1), 2**70]
    x = torch.randn(6 * classes, 1)
    y = torch.tensor([float(label) for label in labels]).repeat(6)
    model.update_support(x, y, calib_frac=0.5)
    assert [kde.n for kde in model.outlier_score_kde.values()] == [3] * classes
    model.save(str(tmp_path / "big.eq"))
    loaded = eq.EquineProtonet.load(str(tmp_path / "big.eq"))
    assert list(loaded.get_support()) == labels
    expected, out = model.predict(x), loaded.predict(x)
    assert torch.equal(out.classes, expected.classes)
    assert torch.equal(out.ood_scores, expected.ood_scores)


def test_update_support_scores_ood_with_the_new_labels_kdes() -> None:
    model, x, y = quick_protonet(labels=(0, 1, 2))
    keep = y < 2
    model.update_support(x[keep], y[keep] + 7, calib_frac=0.2)
    rows = x[y == 1]
    out = model.predict(rows)
    assert out.classes.argmax(dim=1).tolist() == [1] * len(rows)
    expected = _ood_scores_from_kde(model, rows, 8)
    torch.testing.assert_close(out.ood_scores, expected, atol=1e-6, rtol=0)


def test_generate_model_summary_maps_labels_through_the_support() -> None:
    """Column ``j`` of a Protonet's predictions is its ``j``-th support label."""
    model, _, _ = quick_protonet(labels=(0, 2, 5))
    true_y = torch.tensor([0, 0, 2, 2, 5, 5])
    probs = torch.nn.functional.one_hot(torch.tensor([0, 0, 1, 1, 2, 1]), 3).float()
    out = eq.EquineOutput(classes=probs, ood_scores=torch.zeros(6), embeddings=probs)
    summary = eq.generate_model_summary(model, out, true_y)
    assert summary["accuracy"] == pytest.approx(2.5 / 3)
    assert summary["confusionMatrix"] == [[2, 0, 0], [0, 2, 0], [0, 1, 1]]
    assert summary["brierScore"] == pytest.approx(2 / 6)


def test_generate_model_summary_keeps_the_computed_metrics() -> None:
    """``train_summary`` keys named like a computed entry do not replace it; its
    other keys follow the computed ones."""
    model, _, _ = quick_protonet(labels=(0, 2, 5))
    model.train_summary |= {"accuracy": 0.99, "numTestExamples": [], "note": "kept"}
    true_y = torch.tensor([0, 0, 2, 2, 5, 5])
    probs = torch.nn.functional.one_hot(torch.tensor([0, 0, 1, 1, 2, 1]), 3).float()
    out = eq.EquineOutput(classes=probs, ood_scores=torch.zeros(6), embeddings=probs)
    summary = eq.generate_model_summary(model, out, true_y)
    computed = eq.generate_model_metrics(out, true_y, label_order=[0, 2, 5])
    assert list(summary)[: len(computed) + 1] == [*computed, "numTestExamples"]
    assert summary["accuracy"] == computed["accuracy"]
    assert summary["numTestExamples"] == eq.utils.get_num_examples_per_label(true_y)
    assert summary["note"] == "kept"


def test_generate_model_summary_refuses_classes_that_are_not_2d() -> None:
    model, _, _ = quick_protonet(labels=(0, 2, 5))
    classes = torch.full((2,), 0.5)
    out = eq.EquineOutput(
        classes=classes, ood_scores=torch.zeros(2), embeddings=classes
    )
    with pytest.raises(ValueError, match=r"^eq_preds\.classes must be of shape "):
        eq.generate_model_summary(model, out, torch.tensor([0, 2]))


def test_generate_model_summary_of_labels_from_zero_matches_the_plain_metrics() -> None:
    model, x, y = quick_protonet(labels=(0, 1, 2))
    gen = torch.Generator().manual_seed(5)
    out = model.predict(x + 2.0 * torch.randn(x.shape, generator=gen))
    expected = eq.generate_model_metrics(out, y.long())
    for labels in (y, y.long()):
        summary = eq.generate_model_summary(model, out, labels)
        for key, value in expected.items():
            assert summary[key] == value, key


def test_a_reordered_support_maps_columns_in_the_summary_and_temperature() -> None:
    reference, x, _ = quick_protonet(labels=(0, 1, 2), use_temperature=True)
    model, _, y = quick_protonet(labels=(0, 1, 2), use_temperature=True)
    support = model.get_support()
    with torch.no_grad():
        model.model.update_support(
            OrderedDict((label, support[label]) for label in (2, 0, 1))
        )
    out = model.predict(x)
    predicted_labels = torch.tensor([2, 0, 1])[out.classes.argmax(dim=1)]
    summary = eq.utils.generate_model_summary(model, out, predicted_labels)
    assert summary["accuracy"] == pytest.approx(1.0)
    reference.calibrate_temperature(x, y, num_calibration_epochs=3)
    model.calibrate_temperature(x, y, num_calibration_epochs=3)
    torch.testing.assert_close(model.temperature, reference.temperature)


def test_predict_names_support_labels_without_an_outlier_kde() -> None:
    model, x, y = quick_protonet(labels=(0, 1, 2))
    with torch.no_grad():
        model.model.update_support(
            eq.utils.generate_support(x, y + 3, 5, [3.0, 4.0, 5.0])
        )
    with pytest.raises(ValueError, match=r"support labels \[3, 4, 5\]"):
        model.predict(x[:3])
    model.update_support(x, y + 3, calib_frac=0.2)
    assert model.predict(x[:3]).classes.shape == (3, 3)


def test_calibrate_temperature_needs_a_support() -> None:
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, use_temperature=True
    )
    with pytest.raises(ValueError, match="No support examples found"):
        model.calibrate_temperature(x[:10], y[:10].float())


def test_calibrate_temperature_restores_the_temperature_when_a_later_epoch_raises():
    model, x, y = quick_protonet()
    calls = []

    def interrupt_the_second_epoch(*_):
        calls.append(None)
        if len(calls) == 2:
            raise KeyboardInterrupt

    model.model.register_forward_hook(interrupt_the_second_epoch)
    with torch.no_grad():
        model.temperature.fill_(0.5)
    with pytest.raises(KeyboardInterrupt):
        model.calibrate_temperature(x, y, num_calibration_epochs=2, calibration_lr=0.1)
    assert model.temperature.item() == 0.5
    assert not model.temperature.requires_grad


def _hand_ood_distances(**kwargs) -> list[float]:
    """``_ood_dist_and_magnitude``'s OOD distances in float64 with unit diagonal
    covariances: class prototypes [0, 0] and [10, 10], global mean [0, 4]; the
    query [3, 4] is predicted as class 0 and [10, 0] as class 1. Their squared
    Mahalanobis distances are 25 and 100 to the predicted class and 9 and 116 to
    the global mean."""
    with golden_dtype():
        model = eq.EquineProtonet(BasicEmbeddingModel(2, 2), 2, **kwargs)
        model.model.global_mean = torch.tensor([0.0, 4.0])
        model.model.global_covariance = torch.ones(1, 2)
        queries = torch.tensor([[3.0, 4.0], [10.0, 0.0]])
        distances = model.model.compute_distance(
            queries, torch.tensor([[0.0, 0.0], [10.0, 10.0]]), torch.ones(2, 2)
        )
        predictions = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        return model._ood_dist_and_magnitude(queries, predictions, distances)[
            0
        ].tolist()


def _distance(squared: float) -> float:
    """The distance ``compute_distance`` returns for a squared Mahalanobis distance."""
    return math.sqrt(squared + DEFAULT_EPSILON)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        pytest.param({"ood_distance": "rmd_sq"}, [16.0, -16.0], id="rmd_sq"),
        *[
            pytest.param(
                options,
                [_distance(25) - _distance(9), _distance(100) - _distance(116)],
                id=name,
            )
            for name, options in (
                ("default", {}),
                ("rmd_sqrt", {"ood_distance": "rmd_sqrt"}),
            )
        ],
        pytest.param(
            {"relative_mahal": False},
            [_distance(25), _distance(100)],
            id="absolute",
        ),
        pytest.param(
            {"relative_mahal": False, "ood_distance": "rmd_sq"},
            [_distance(25), _distance(100)],
            id="absolute-rmd_sq",
        ),
    ],
)
def test_ood_distance_of_hand_computed_queries(kwargs, expected) -> None:
    assert _hand_ood_distances(**kwargs) == pytest.approx(expected, abs=1e-9, rel=0)


@pytest.mark.parametrize("temperature", [0.5, 1e8, None], ids=str)
@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"ood_distance": "rmd_sq"}, id="rmd_sq"),
        pytest.param({}, id="rmd_sqrt"),
        pytest.param({"relative_mahal": False}, id="absolute"),
        pytest.param(
            {"relative_mahal": False, "ood_distance": "rmd_sq"},
            id="absolute-rmd_sq",
        ),
    ],
)
def test_the_temperature_scales_the_class_probabilities_and_not_the_ood_scores(
    kwargs, temperature
) -> None:
    """At 0.5, 1e8 (where the float32 class probabilities of some examples tie and
    their argmax is another class) and the calibrated temperature (None), the
    temperature changes the class probabilities, and the OOD scores of either
    statistic, relative or not, are the same bits as at a temperature of 1 and
    without ``use_temperature``."""
    model, x, _ = quick_protonet(use_temperature=True, **kwargs)
    if temperature is not None:
        model.temperature.fill_(temperature)
    scaled = model.predict(x)
    model.temperature.fill_(1.0)
    plain = model.predict(x)
    assert not torch.equal(scaled.classes, plain.classes)
    moved = not torch.equal(scaled.classes.argmax(1), plain.classes.argmax(1))
    assert moved == (temperature == 1e8)
    assert torch.equal(scaled.ood_scores, plain.ood_scores)
    model.use_temperature = False
    assert torch.equal(model.predict(x).ood_scores, plain.ood_scores)


def test_ood_distance_is_checked_at_construction_and_assignment() -> None:
    """A wrong ``ood_distance`` is refused before the embedding moves to
    ``device``, and when assigned."""
    message = r"ood_distance must be one of \['rmd_sq', 'rmd_sqrt'\]; got 'rmd'"
    embedding = BasicEmbeddingModel(2, 2)
    device = available_devices()[-1]
    with pytest.raises(ValueError, match=message):
        eq.EquineProtonet(embedding, 2, ood_distance="rmd", device=device)
    assert all(p.device.type == "cpu" for p in embedding.parameters())
    model = eq.EquineProtonet(BasicEmbeddingModel(2, 2), 2)
    with pytest.raises(ValueError, match=message):
        model.ood_distance = "rmd"
    assert model.ood_distance == "rmd_sqrt"


@pytest.mark.contracts
def test_an_ood_distance_of_the_wrong_type_is_refused_by_beartype() -> None:
    with pytest.raises(BeartypeCallHintParamViolation):
        eq.EquineProtonet(BasicEmbeddingModel(2, 2), 2, ood_distance=1)


_EPSILON_REFUSED = (
    r"^epsilon must be 0, or a number that float32 holds as a finite value above 0, "
    r"such as 1e-5; got {}; assign 0 or such a number\.$"
)


@pytest.mark.parametrize(
    "value",
    [-1e-3, float("nan"), float("inf"), float("-inf"), 1e-46, 5e-324]
    + [1e39, 1e308, 10**39],
)
@pytest.mark.parametrize("owner", ["model", "model.model"])
def test_epsilon_is_checked_at_assignment(owner, value) -> None:
    """Assigning ``epsilon`` a value other than 0, or a number that float32 holds as
    a finite value above 0 (1e39, 1e308 and 10**39 are infinite in float32), through
    ``model.epsilon`` or ``model.model.epsilon``, raises ValueError naming epsilon,
    the value and the repair, and leaves epsilon as it was; 0, 1e-45 and 1e-5 are
    accepted, and with 1e-5 the model fits and predicts."""
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    target = model if owner == "model" else model.model
    with pytest.raises(
        ValueError, match=_EPSILON_REFUSED.format(re.escape(repr(float(value))))
    ):
        target.epsilon = value
    assert model.epsilon == DEFAULT_EPSILON
    for accepted in (0.0, 1e-45, DEFAULT_EPSILON):
        target.epsilon = accepted
        assert model.model.epsilon == accepted
    model.update_support(x, y, calib_frac=0.2)
    assert_valid_prediction(model.predict(x[:4]), 4, CLASSES)


@pytest.mark.parametrize(
    "value",
    [
        0,
        np.float32(1e-5),
        torch.tensor(1e-5),
        torch.tensor([[1e-5]]),
        torch.tensor(1e-5, requires_grad=True) * 2,
        Fraction(1, 10**5),
    ],
    ids=["int", "numpy-float32", "tensor", "1x1-tensor", "non-leaf-tensor", "fraction"],
)
@pytest.mark.parametrize("owner", ["model", "model.model"])
def test_epsilon_takes_a_real_number_or_a_tensor_of_one_as_a_float(
    owner, value
) -> None:
    """``model.epsilon`` and ``model.model.epsilon`` take an int, a numpy float32,
    a tensor of one element (also one that requires grad) and a Fraction, with
    contracts on and off, and store each as a float; True, Fraction(10**400) and
    10**400 raise the epsilon ValueError."""
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    target = model if owner == "model" else model.model
    target.epsilon = value
    assert type(model.model.epsilon) is float
    assert model.epsilon == model.model.epsilon == float(value)
    for refused, shown in (
        (True, "a bool"),
        (Fraction(10**400), "a Fraction"),
        (10**400, "a int"),
    ):
        with pytest.raises(ValueError, match=_EPSILON_REFUSED.format(shown)):
            target.epsilon = refused


def test_an_epsilon_tensor_edited_in_place_after_the_fit_leaves_epsilon_as_it_was(
    tmp_path,
) -> None:
    """A model fitted with epsilon given as a tensor keeps the float it stored when
    the tensor is filled in place after the fit; it predicts, and its file holds
    that float."""
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    given = torch.tensor(2e-5)
    model.model.epsilon = given
    model.update_support(x, y, calib_frac=0.2)
    given.fill_(0.1)
    assert model.model.epsilon == float(torch.tensor(2e-5))
    assert_valid_prediction(model.predict(x[:4]), 4, CLASSES)
    path = tmp_path / "m.eq"
    model.save(path)
    assert _model_file.read(str(path))["settings"]["epsilon"] == model.model.epsilon


def test_epsilon_that_float32_rounds_to_0_is_refused_under_a_float64_default() -> None:
    """Under a float64 default dtype, which holds 1e-46 above 0, assigning epsilon
    1e-46 raises the same ValueError as under float32."""
    with golden_dtype(torch.float64):
        model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
        with pytest.raises(ValueError, match=_EPSILON_REFUSED.format("1e-46")):
            model.model.epsilon = 1e-46


@pytest.mark.parametrize("value", [0, -1, True, 3.0, np.int64(3)])
def test_min_kde_samples_is_checked_at_assignment(value) -> None:
    """Assigning ``min_kde_samples`` a value other than None or an int of at least 1
    raises ValueError naming it and the value, and leaves it as it was; None and 2
    are accepted, and with 2 the model fits and predicts."""
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, min_kde_samples=3
    )
    with pytest.raises(
        ValueError,
        match=r"^min_kde_samples must be a positive integer \(an int >= 1, not a "
        rf"bool\); got {type(value).__name__}",
    ):
        model.min_kde_samples = value
    assert model.min_kde_samples == 3
    for accepted in (None, 2):
        model.min_kde_samples = accepted
        assert model.min_kde_samples == accepted
    model.update_support(x, y, calib_frac=0.2)
    assert_valid_prediction(model.predict(x[:4]), 4, CLASSES)


@pytest.mark.parametrize("pred_cov_type", [eq.CovType.DIAGONAL, eq.CovType.FULL])
def test_a_non_finite_embedding_weight_is_named_where_distances_are_refused(
    pred_cov_type,
) -> None:
    """With a NaN embedding weight set after the fit, ``predict``, ``update_support``
    and ``predict`` after a float64 cast raise ValueError naming the weight and the
    repair; after ``load_state_dict`` from the fitted weights and ``update_support``,
    as the message asks, the model predicts."""
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, pred_cov_type=pred_cov_type
    ).eval()
    model.update_support(x, y, calib_frac=0.2)
    fitted = copy.deepcopy(model.embedding_model.state_dict())
    name, weight = next(iter(model.embedding_model.named_parameters()))
    with torch.no_grad():
        weight.view(-1)[0] = float("nan")
    message = (
        rf"^The embedding model's parameter {re.escape(name)} holds NaN or infinite "
        r"values, .*; restore finite weights \(load_state_dict from a good state\) "
        r"and call update_support, or train a new model\.$"
    )
    for call in (
        lambda: model.predict(x[:4]),
        lambda: model.update_support(x, y, calib_frac=0.2),
        lambda: model.double().predict(x[:4].double()),
    ):
        with pytest.raises(ValueError, match=message):
            call()
    model.float().embedding_model.load_state_dict(fitted)
    model.update_support(x, y, calib_frac=0.2)
    assert_valid_prediction(model.predict(x[:4]), 4, CLASSES)


def test_a_frozen_non_finite_parameter_is_not_named_where_distances_are_refused() -> (
    None
):
    """A frozen embedding parameter holding NaN, whose embeddings are then NaN, is
    not named: ``predict`` raises the ValueError naming X and the support."""
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES).eval()
    model.update_support(x, y, calib_frac=0.2)
    _, weight = next(iter(model.embedding_model.named_parameters()))
    weight.requires_grad_(False)
    with torch.no_grad():
        weight.view(-1)[0] = float("nan")
    with pytest.raises(ValueError, match=r"the embeddings of X or of the support"):
        model.predict(x[:4])


def _outlier_scores_per_sample(model, ood_dists, predictions):
    """
    The OOD score of each example from ``integrate_box_1d`` of its predicted
    label's KDE at its distance in float64, one example at a time.
    """
    label_order = model._label_order()
    ood_scores = torch.zeros_like(ood_dists)
    for i in range(len(predictions)):
        kde = model.outlier_score_kde[label_order[int(torch.argmax(predictions[i]))]]
        p_value = kde.integrate_box_1d(ood_dists[i].double().cpu().numpy(), np.inf)
        ood_scores[i] = 1.0 - np.clip(p_value, 0.0, 1.0)
    return ood_scores


@pytest.mark.parametrize("bandwidth", ["scott", "silverman", 0.05, 0.3, 3.0])
@pytest.mark.parametrize("n", [2, 3, 8, 100])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)
def test_outlier_scores_match_scipy_per_sample(dtype, n, bandwidth) -> None:
    """
    Scores from KDEs of ``n`` points with the given bandwidth, at the points,
    across the bulk, in both tails and at infinity, for examples predicted as
    the first or last label (none as the middle one).
    """
    model, _, _ = quick_protonet(labels=(0, 2, 5))
    gen = torch.Generator().manual_seed(n)
    data = OrderedDict(
        [
            (0, 3.0 * torch.randn(n, generator=gen, dtype=torch.float64) - 1.0),
            (2, torch.rand(n, generator=gen, dtype=torch.float64)),
            (5, 1000.0 + torch.rand(n, generator=gen, dtype=torch.float64)),
        ]
    )
    model.outlier_score_kde = OrderedDict()
    for label, points in data.items():
        kde = gaussian_kde(points.to(dtype).numpy())
        kde.set_bandwidth(bandwidth)
        model.outlier_score_kde[label] = kde
    k = torch.tensor([5.0, 8.0, 10.0, 40.0, 1e3], dtype=torch.float64)
    queries, columns = [], []
    for column, label in ((0, 0), (2, 5)):
        points = data[label].to(dtype).double()
        h = float(np.sqrt(model.outlier_score_kde[label].covariance[0, 0]))
        lo, hi = float(points.min()) - 3 * h, float(points.max()) + 3 * h
        mean, std = points.mean(), points.std()
        column_queries = torch.cat(
            [
                points,
                torch.linspace(lo, hi, 50, dtype=torch.float64),
                mean - k * std,
                mean + k * std,
                torch.tensor([float("inf"), float("-inf")], dtype=torch.float64),
            ]
        )
        queries.append(column_queries)
        columns.append(torch.full((len(column_queries),), column))
    order = torch.randperm(sum(len(q) for q in queries), generator=gen)
    ood_dists = torch.cat(queries)[order].to(dtype)
    predictions = torch.nn.functional.one_hot(torch.cat(columns)[order], 3).to(dtype)

    ood_scores = model._compute_outlier_scores(ood_dists, predictions)

    assert ood_scores.dtype == dtype
    assert ood_scores.device == ood_dists.device
    expected = _outlier_scores_per_sample(model, ood_dists, predictions)
    torch.testing.assert_close(ood_scores, expected, atol=1e-12, rtol=0)


def test_outlier_scores_follow_kde_weights() -> None:
    """A KDE with non-uniform weights scores as ``integrate_box_1d`` does."""
    model, _, _ = quick_protonet(labels=(0, 2, 5))
    kde = gaussian_kde(np.array([0.0, 1.0, 2.0, 10.0]), weights=[0.7, 0.1, 0.1, 0.1])
    model.outlier_score_kde = OrderedDict((label, kde) for label in (0, 2, 5))
    ood_dists = torch.tensor([-3.0, 1.0, 5.0, 12.0], dtype=torch.float64)
    predictions = torch.nn.functional.one_hot(torch.tensor([0, 1, 2, 1]), 3).double()

    ood_scores = model._compute_outlier_scores(ood_dists, predictions)

    expected = _outlier_scores_per_sample(model, ood_dists, predictions)
    torch.testing.assert_close(ood_scores, expected, atol=1e-12, rtol=0)


def test_save_refuses_a_kde_with_unequal_weights(tmp_path) -> None:
    """save refuses a KDE with unequal weights and writes nothing; after
    update_support, as the message says, the saved file predicts as the model
    does."""
    model, x, y = quick_protonet()
    points = model.outlier_score_kde[0].dataset
    weights = np.arange(1.0, points.shape[1] + 1)
    model.outlier_score_kde[0] = gaussian_kde(points, weights=weights)
    path = tmp_path / "model.eq"
    with pytest.raises(
        ValueError,
        match=r"^Cannot save: outlier_score_kde\[0\] has unequal weights, which a "
        "model file does not store; refit the outlier scores with update_support",
    ):
        model.save(str(path))
    assert not path.exists()
    model.update_support(x, y, calib_frac=0.2)
    model.save(str(path))
    loaded = eq.load_equine_model(str(path))
    torch.testing.assert_close(
        loaded.predict(x).ood_scores, model.predict(x).ood_scores
    )


def test_outlier_scores_refuse_a_kde_with_more_than_one_dimension() -> None:
    model, _, _ = quick_protonet(labels=(0, 2, 5))
    model.outlier_score_kde[2] = gaussian_kde(
        np.random.default_rng(0).normal(size=(2, 9))
    )
    predictions = torch.nn.functional.one_hot(torch.tensor([1]), 3).double()
    with pytest.raises(ValueError, match="KDE of support label 2 has 2 dimensions"):
        model._compute_outlier_scores(
            torch.tensor([0.5], dtype=torch.float64), predictions
        )


def _direct_outlier_cdf(kde, dists: torch.Tensor) -> torch.Tensor:
    """The CDF of a one-dimensional ``kde`` at ``dists``, summed over its points in
    float64."""
    points = torch.from_numpy(kde.dataset[0]).double()
    weights = torch.from_numpy(kde.weights).double()
    z = (dists.double()[:, None] - points) / float(np.sqrt(kde.covariance[0, 0]))
    upper = 1.0 - torch.special.ndtr(z)
    if bool((weights == weights[0]).all()):
        return 1.0 - upper.mean(dim=1)
    return 1.0 - (upper @ weights).clamp(0.0, 1.0)


@functools.cache
def _model_with_labels_0_2_5():
    """A model trained on labels 0, 2 and 5 that has not predicted; tests that
    change it take a copy."""
    model, _, _ = quick_protonet(labels=(0, 2, 5))
    return model


def _first_label_predictions(rows: int) -> torch.Tensor:
    """Predictions of the first support label for ``rows`` examples."""
    return torch.nn.functional.one_hot(torch.zeros(rows, dtype=torch.long), 3).double()


def _build(points, weights, bandwidth):
    """``_OutlierGrid.build`` for as many rows as a grid can have nodes."""
    grid_class = eq.equine_protonet._OutlierGrid
    return grid_class.build(points, weights, bandwidth, grid_class.MAX_NODES)


def _heavy_tail(n: int, gen: np.random.Generator) -> np.ndarray:
    points = np.abs(gen.standard_normal(n))
    points[: max(1, n // 100)] *= 50.0
    return points


# ``n`` points of each kind of KDE, drawn from ``gen``.
KDE_POINTS = {
    "halfnormal": lambda n, gen: np.abs(gen.standard_normal(n)),
    "lognormal": lambda n, gen: gen.lognormal(0.0, 1.5, n),
    "heavy_tail": _heavy_tail,
    "two_clusters": lambda n, gen: np.where(
        gen.random(n) < 0.5, gen.normal(1.0, 0.1, n), gen.normal(10.0, 0.3, n)
    ),
    "ties": lambda n, gen: np.round(gen.lognormal(0.0, 1.0, n) * 3.0),
    "around_zero": lambda n, gen: 5.0 * gen.standard_normal(n),
    "far_from_zero": lambda n, gen: 1000.0 + gen.random(n),
}


def _assert_grid_matches_direct_sum(kde, extra=None):
    """
    Score ``kde`` with a model whose labels all have it, at its points, across
    their range and 12 bandwidths beyond it, at minus and plus infinity and at
    the float64 distances ``extra``. Assert that the scores come from a grid, are
    within 1e-13 of the CDF summed over the KDE's points and lie in [0, 1].
    Returns the grid.
    """
    model = copy.deepcopy(_model_with_labels_0_2_5())
    model.outlier_score_kde = OrderedDict((label, kde) for label in (0, 2, 5))
    points = torch.from_numpy(kde.dataset[0]).double()
    h = float(np.sqrt(kde.covariance[0, 0]))
    lo, hi = float(points.min()) - 12 * h, float(points.max()) + 12 * h
    parts = [
        points,
        torch.linspace(lo, hi, 4001, dtype=torch.float64),
        torch.tensor([-math.inf, math.inf], dtype=torch.float64),
    ]
    if extra is not None:
        parts.append(extra)
    dists = torch.cat(parts)

    scores = model._compute_outlier_scores(dists, _first_label_predictions(len(dists)))

    assert list(model._outlier_grids) == [0]
    expected = _direct_outlier_cdf(kde, dists)
    torch.testing.assert_close(scores, expected, atol=1e-13, rtol=0)
    assert bool(((scores >= 0.0) & (scores <= 1.0)).all())
    return model._outlier_grids[0][1]


@pytest.mark.parametrize("weighted", [False, True], ids=["uniform", "weighted"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("n", [10, 1000])
@pytest.mark.parametrize("kind", KDE_POINTS)
def test_outlier_grid_scores_match_the_direct_sum(kind, n, dtype, weighted) -> None:
    """
    Scores read from the grid match the direct sum (see
    ``_assert_grid_matches_direct_sum``). The ``far_from_zero`` KDE has points in
    [1000, 1001] and a bandwidth factor of 0.05.
    """
    gen = np.random.default_rng(n)
    weights = gen.dirichlet(np.ones(n)) if weighted else None
    kde = gaussian_kde(KDE_POINTS[kind](n, gen).astype(dtype), weights=weights)
    if kind == "far_from_zero":
        kde.set_bandwidth(0.05)
    _assert_grid_matches_direct_sum(kde)


def test_outlier_grid_built_in_several_chunks_matches_the_direct_sum() -> None:
    """A grid of a 5,000-point KDE has more nodes than one chunk of the build
    holds (2**22 (node, point) pairs) and matches the direct sum."""
    points = np.abs(np.random.default_rng(5000).standard_normal(5000))
    grid = _assert_grid_matches_direct_sum(gaussian_kde(points))
    assert len(grid.table) > 2**22 // 5000


def test_outlier_grid_with_a_dominant_cluster_matches_the_direct_sum() -> None:
    """A KDE of one point at 0 and 1,999 points at 1000 (one of them 1e-9 higher)
    gets a grid of more than 7,000 nodes that matches the direct sum, across
    [990, 1010] and at 1002.9813258381799."""
    kde = gaussian_kde(np.r_[0.0, 1000.0 + 1e-9, np.full(1998, 1000.0)])
    extra = torch.cat(
        [
            torch.linspace(990.0, 1010.0, 4001, dtype=torch.float64),
            torch.tensor([1002.9813258381799], dtype=torch.float64),
        ]
    )
    grid = _assert_grid_matches_direct_sum(kde, extra)
    assert len(grid.table) > 7000


def test_outlier_grid_of_unnormalized_equal_weights_matches_the_direct_sum() -> None:
    """A KDE whose weights are all 0.5 keeps its grid, which matches the direct
    sum."""
    kde = gaussian_kde(np.abs(np.random.default_rng(0).standard_normal(50)))
    kde.weights[:] = 0.5
    _assert_grid_matches_direct_sum(kde)


def test_outlier_grid_scores_the_top_point_when_its_reach_rounds_away() -> None:
    """A KDE of 3.0 and the next float64 above it, with a bandwidth below their
    spacing, gets a grid that scores both points as the direct sum does."""
    top = float(np.nextafter(3.0, np.inf))
    kde = gaussian_kde(np.array([3.0, top]), bw_method=0.017)
    _assert_grid_matches_direct_sum(kde)


def test_outlier_grid_takes_unequal_weights_within_1e_14_of_summing_to_1() -> None:
    """``build`` returns None for unequal weights whose sum is 2e-14 from 1 and a
    grid for unequal weights whose sum is 5e-15 from 1."""
    build = _build
    points = torch.tensor([0.0, 1.0], dtype=torch.float64)
    off = torch.tensor([0.5, 0.5 + 2e-14], dtype=torch.float64)
    near = torch.tensor([0.5, 0.5 + 5e-15], dtype=torch.float64)
    assert build(points, off, 0.3) is None
    assert build(points, near, 0.3) is not None


def test_outlier_grid_is_0_below_1_above_nan_at_nan_and_clamped() -> None:
    """Below its first node the grid gives 0, above its upper end 1, at NaN NaN,
    and between nodes its interpolant clamped to [0, 1]."""
    # Tables whose interpolant rises above 1 or falls below 0 between the nodes.
    above = torch.tensor([[1.0, 0.5, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    below = torch.tensor([[0.0, -0.5, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    dists = torch.tensor(
        [-math.inf, -1.0, 0.5, 2.0, math.inf, math.nan], dtype=torch.float64
    )
    rises = eq.equine_protonet._OutlierGrid(0.0, 1.0, above, 1.0)(dists)
    falls = eq.equine_protonet._OutlierGrid(0.0, 1.0, below, 1.0)(dists)
    assert rises[:5].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0]
    assert falls[:5].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert math.isnan(rises[5]) and math.isnan(falls[5])


# Writes (attribute, index, value) that change a KDE in place into one that
# ``_OutlierGrid.build`` does not tabulate.
OFF_THE_GRID = {
    "nan_point": [("dataset", (0, 0), np.nan)],
    "infinite_point": [("dataset", (0, 0), np.inf)],
    "nan_weight": [("weights", 0, np.nan)],
    "infinite_weights": [("weights", slice(None), np.inf)],
    "negative_weight": [("weights", 0, -0.01), ("weights", 1, 0.05)],
    "weights_summing_below_1": [("weights", 0, 0.0)],
    "weights_summing_above_1": [("weights", 0, 0.5)],
    "tied_points_below_an_ulp": [
        ("dataset", (0, slice(None)), 3.0),
        ("covariance", (0, 0), 1e-34),
    ],
    "zero_bandwidth": [("covariance", (0, 0), 0.0)],
    "nan_bandwidth": [("covariance", (0, 0), np.nan)],
    "infinite_bandwidth": [("covariance", (0, 0), np.inf)],
}


@pytest.mark.parametrize("change", OFF_THE_GRID)
def test_outlier_scores_of_a_kde_off_the_grid_are_summed_directly(change) -> None:
    """A KDE that ``_OutlierGrid.build`` does not tabulate is scored by the
    direct sum, and the grid kept for its label is dropped."""
    model = copy.deepcopy(_model_with_labels_0_2_5())
    kde = gaussian_kde(np.abs(np.random.default_rng(0).standard_normal(50)))
    model.outlier_score_kde = OrderedDict((label, kde) for label in (0, 2, 5))
    dists = torch.linspace(-1.0, 4.0, 1001, dtype=torch.float64)
    predictions = _first_label_predictions(len(dists))
    model._compute_outlier_scores(dists, predictions)
    assert list(model._outlier_grids) == [0]
    for attribute, index, value in OFF_THE_GRID[change]:
        getattr(kde, attribute)[index] = value

    scores = model._compute_outlier_scores(dists, predictions)

    assert model._outlier_grids == {}
    expected = _direct_outlier_cdf(kde, dists)
    torch.testing.assert_close(scores, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_zero_bandwidth_kde_scores_a_tie_at_one_half(dtype) -> None:
    """An assigned KDE of bandwidth 0 scores a distance as the weight of the points
    below it plus half the weight of the points equal to it."""
    model = copy.deepcopy(_model_with_labels_0_2_5()).to(dtype)
    kde = gaussian_kde([0.5, 1.5, 2.5], bw_method=1e-200)
    assert kde.covariance[0, 0] == 0.0
    model.outlier_score_kde = OrderedDict((label, kde) for label in (0, 2, 5))
    dists = torch.tensor([0.5, 1.0, 2.5, 3.0], dtype=dtype)
    scores = model._compute_outlier_scores(dists, _first_label_predictions(4))
    expected = torch.tensor([1 / 6, 1 / 3, 5 / 6, 1.0], dtype=dtype)
    torch.testing.assert_close(scores, expected)


def test_a_kde_assigned_on_a_reversed_view_predicts_saves_and_loads(tmp_path) -> None:
    """A KDE assigned on a negative-stride view of its points predicts, and the
    model saves and loads with the same OOD scores."""
    model, x, _ = quick_protonet()
    points = np.sort(model.outlier_score_kde[0].dataset[0])[::-1]
    model.outlier_score_kde[0] = gaussian_kde(points)
    assert model.outlier_score_kde[0].dataset.strides[1] < 0
    scores = model.predict(x).ood_scores
    model.save(str(tmp_path / "model.eq"))
    loaded = eq.load_equine_model(str(tmp_path / "model.eq"))
    assert torch.equal(loaded.predict(x).ood_scores, scores)


def test_outlier_scores_of_a_kde_without_points_raise_zero_division() -> None:
    model = copy.deepcopy(_model_with_labels_0_2_5())
    kde = gaussian_kde(np.abs(np.random.default_rng(0).standard_normal(50)))
    kde.dataset = np.empty((1, 0))
    model.outlier_score_kde = OrderedDict((label, kde) for label in (0, 2, 5))
    with pytest.raises(ZeroDivisionError):
        model._compute_outlier_scores(
            torch.tensor([0.5], dtype=torch.float64), _first_label_predictions(1)
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("cap", ["MAX_NODES", "MAX_PAIRS"])
def test_a_kde_over_a_cap_is_summed_directly(monkeypatch, cap, dtype) -> None:
    """A KDE whose grid would need more than ``MAX_NODES`` nodes or more than
    ``MAX_PAIRS`` (node, point) pairs is scored by the direct sum in float64; one
    that needs exactly the cap gets a grid. The KDE's points and the distances
    have ``dtype``."""
    gen = torch.Generator().manual_seed(0)
    kde = gaussian_kde(torch.randn(50, generator=gen).abs().to(dtype).numpy())
    points = torch.from_numpy(kde.dataset[0]).double()
    weights = torch.from_numpy(kde.weights).double()
    bandwidth = float(np.sqrt(kde.covariance[0, 0]))
    grid = _build(points, weights, bandwidth)
    assert grid is not None
    nodes = len(grid.table)
    limit = nodes if cap == "MAX_NODES" else nodes * len(points)
    dists = torch.linspace(-1.0, 4.0, 2001, dtype=dtype)
    predictions = _first_label_predictions(len(dists))
    model = copy.deepcopy(_model_with_labels_0_2_5())
    model.outlier_score_kde = OrderedDict((label, kde) for label in (0, 2, 5))

    monkeypatch.setattr(eq.equine_protonet._OutlierGrid, cap, limit - 1)
    direct = model._compute_outlier_scores(dists.double(), predictions)
    assert model._outlier_grids == {}
    assert torch.equal(direct, _direct_outlier_cdf(kde, dists))
    assert torch.equal(
        model._compute_outlier_scores(dists, predictions), direct.to(dtype)
    )

    monkeypatch.setattr(eq.equine_protonet._OutlierGrid, cap, limit)
    tabulated = model._compute_outlier_scores(dists.double(), predictions)
    assert len(model._outlier_grids[0][1].table) == nodes
    torch.testing.assert_close(tabulated, direct, atol=1e-13, rtol=0)


def test_outlier_grid_is_not_built_with_a_zero_node_spacing() -> None:
    """``build`` returns None when the spacing of the nodes rounds to 0."""
    grid = _build(
        torch.tensor([0.0, 2e-322], dtype=torch.float64),
        torch.full((2,), 0.5, dtype=torch.float64),
        5e-324,
    )
    assert grid is None


def test_outlier_grid_is_built_for_at_least_an_eighth_as_many_rows_as_nodes() -> None:
    """``build`` tabulates a KDE whose grid has 800 nodes for 100 rows and returns
    None for 99."""
    grid_class = eq.equine_protonet._OutlierGrid
    points = torch.tensor([0.0, 6.96875], dtype=torch.float64)
    weights = torch.full((2,), 0.5, dtype=torch.float64)
    grid = grid_class.build(points, weights, 1.0, 100)
    assert grid is not None
    assert len(grid.table) == 800
    assert grid_class.build(points, weights, 1.0, 99) is None


def _model_with_one_kde():
    """A copy of ``_model_with_labels_0_2_5()`` whose labels share one KDE of 50
    points, the KDE, and the fewest rows for which ``build`` tabulates it."""
    model = copy.deepcopy(_model_with_labels_0_2_5())
    kde = gaussian_kde(np.abs(np.random.default_rng(0).standard_normal(50)))
    model.outlier_score_kde = OrderedDict((label, kde) for label in (0, 2, 5))
    points = torch.from_numpy(kde.dataset[0]).double()
    weights = torch.from_numpy(kde.weights).double()
    nodes = len(_build(points, weights, float(np.sqrt(kde.covariance[0, 0]))).table)
    per_row = eq.equine_protonet._OutlierGrid.MAX_NODES_PER_ROW
    return model, kde, math.ceil(nodes / per_row)


def test_a_call_builds_the_grid_of_each_label_it_predicts_often_enough() -> None:
    """A call that predicts the first label for the fewest examples ``build``
    tabulates its KDE for, and the second label for one fewer, builds and reads
    the first label's grid and sums the second label's KDE directly."""
    model, kde, rows = _model_with_one_kde()
    dists = torch.linspace(-1.0, 4.0, 2 * rows - 1, dtype=torch.float64)
    columns = torch.arange(len(dists)) % 2
    first, second = columns == 0, columns == 1
    assert int(first.sum()) == rows
    assert int(second.sum()) == rows - 1
    predictions = torch.nn.functional.one_hot(columns, 3).double()

    scores = model._compute_outlier_scores(dists, predictions)

    assert list(model._outlier_grids) == [0]
    grid = model._outlier_grids[0][1]
    assert torch.equal(scores[first], grid(dists[first]))
    assert torch.equal(scores[second], _direct_outlier_cdf(kde, dists[second]))


def test_a_kept_grid_scores_a_single_example(monkeypatch) -> None:
    """After a call builds the first label's grid, a call that predicts the first
    label for one example reads that grid without summing the KDE or building
    another grid."""
    model, _, rows = _model_with_one_kde()
    dists = torch.linspace(-1.0, 4.0, rows, dtype=torch.float64)
    model._compute_outlier_scores(dists, _first_label_predictions(rows))
    grid = model._outlier_grids[0][1]

    def fail(*args):
        raise AssertionError("summed or built")

    monkeypatch.setattr(eq.equine_protonet, "_upper_tail", fail)
    monkeypatch.setattr(eq.equine_protonet._OutlierGrid, "build", staticmethod(fail))
    one = torch.tensor([1.234], dtype=torch.float64)

    score = model._compute_outlier_scores(one, _first_label_predictions(1))

    assert torch.equal(score, grid(one))
    assert model._outlier_grids[0][1] is grid


def test_a_call_with_too_few_examples_drops_a_stale_grid_and_sums_directly() -> None:
    """After the KDE of a label with a grid changes, a call that predicts the label
    for one example drops the grid and sums the KDE directly."""
    model, kde, rows = _model_with_one_kde()
    dists = torch.linspace(-1.0, 4.0, rows, dtype=torch.float64)
    model._compute_outlier_scores(dists, _first_label_predictions(rows))
    assert list(model._outlier_grids) == [0]
    kde.set_bandwidth(kde.factor * 2.0)
    one = torch.tensor([1.234], dtype=torch.float64)

    score = model._compute_outlier_scores(one, _first_label_predictions(1))

    assert model._outlier_grids == {}
    assert torch.equal(score, _direct_outlier_cdf(kde, one))


def test_predict_of_one_example_builds_no_grid() -> None:
    """A ``predict`` of one example on a model without grids keeps no grid."""
    model = copy.deepcopy(_model_with_labels_0_2_5())
    _, x, _ = separable_dataset()
    model.predict(x[:1])
    assert model._outlier_grids == {}


def _model_with_grids():
    """A copy of ``_model_with_labels_0_2_5()``, its training rows and labels, the
    rows repeated 4 times, and the OOD scores of its first ``predict`` of those,
    which builds a grid for each label."""
    model = copy.deepcopy(_model_with_labels_0_2_5())
    _, x, y = separable_dataset()
    y = torch.tensor([0.0, 2.0, 5.0])[y]
    queries = x.repeat(4, 1)
    scores = model.predict(queries).ood_scores
    assert sorted(model._outlier_grids) == [0, 2, 5]
    return model, x, y, queries, scores


def _scores_from_new_grids(model, x) -> torch.Tensor:
    """``predict``'s OOD scores of ``x`` with grids built from the model's KDEs as
    they are now; the grids the model keeps are left as they were."""
    kept = model._outlier_grids
    model._outlier_grids = {}
    try:
        return model.predict(x).ood_scores
    finally:
        model._outlier_grids = kept


def _change_kde_of_label_2(model, change: str) -> None:
    kde = model.outlier_score_kde[2]
    if change == "set_bandwidth":
        kde.set_bandwidth(kde.factor * 3.0)
    elif change == "dataset_in_place":
        kde.dataset[0] += 0.5
    elif change == "weights_in_place":
        kde.weights[:] = np.random.default_rng(0).dirichlet(np.ones(kde.n))
    elif change == "assign_entry":
        model.outlier_score_kde[2] = gaussian_kde(kde.dataset[0] * 2.0)
    else:
        model.outlier_score_kde = OrderedDict(
            (label, gaussian_kde(other.dataset[0] * 2.0))
            for label, other in model.outlier_score_kde.items()
        )


@pytest.mark.parametrize(
    "change",
    [
        "set_bandwidth",
        "dataset_in_place",
        "weights_in_place",
        "assign_entry",
        "assign_dict",
    ],
)
def test_predict_rebuilds_the_grid_of_a_changed_kde(change) -> None:
    model, _, _, queries, before = _model_with_grids()
    _change_kde_of_label_2(model, change)
    expected = _scores_from_new_grids(model, queries)
    assert not torch.equal(expected, before)
    assert torch.equal(model.predict(queries).ood_scores, expected)


def test_predict_keeps_the_grid_of_a_kde_replaced_by_an_equal_one() -> None:
    model, _, _, queries, before = _model_with_grids()
    grid = model._outlier_grids[2][1]
    model.outlier_score_kde[2] = copy.deepcopy(model.outlier_score_kde[2])
    assert torch.equal(model.predict(queries).ood_scores, before)
    assert model._outlier_grids[2][1] is grid


def test_update_support_and_train_model_drop_the_grids() -> None:
    model, x, y, queries, before = _model_with_grids()
    model.update_support(x, y, calib_frac=0.5)
    assert model._outlier_grids == {}
    expected = _scores_from_new_grids(model, queries)
    assert not torch.equal(expected, before)
    assert torch.equal(model.predict(queries).ood_scores, expected)
    assert sorted(model._outlier_grids) == [0, 2, 5]
    before = expected
    model.train_model(
        torch.utils.data.TensorDataset(x, y),
        num_episodes=2,
        calib_frac=0.3,
        support_size=10,
        way=3,
        episode_size=30,
    )
    assert model._outlier_grids == {}
    expected = _scores_from_new_grids(model, queries)
    assert not torch.equal(expected, before)
    assert torch.equal(model.predict(queries).ood_scores, expected)


def test_a_failed_update_support_keeps_the_grids(monkeypatch) -> None:
    """``update_support`` that fails after refitting the KDEs restores the KDEs and
    the grids built from them."""
    model, x, y, queries, before = _model_with_grids()
    grids = model._outlier_grids
    kept = dict(grids)
    fit = model._fit_outlier_scores

    def fit_then_fail(ood_dists, calib_y, ood_magnitudes, calib_x):
        fit(ood_dists, calib_y, ood_magnitudes, calib_x)
        raise ValueError("a later step failed")

    monkeypatch.setattr(model, "_fit_outlier_scores", fit_then_fail)
    with pytest.raises(ValueError, match="a later step failed"):
        model.update_support(x, y, calib_frac=0.5)
    assert model._outlier_grids is grids
    assert grids == kept
    assert torch.equal(model.predict(queries).ood_scores, before)
    assert all(grids[label][1] is kept[label][1] for label in kept)


def test_load_unpickling_and_deepcopy_start_without_grids(tmp_path) -> None:
    model, _, _, queries, before = _model_with_grids()
    assert "_outlier_grids" not in model.__getstate__()
    assert sorted(model._outlier_grids) == [0, 2, 5]
    path = str(tmp_path / "protonet.eq")
    model.save(path)
    for other in (
        eq.load_equine_model(path),
        pickle.loads(pickle.dumps(model)),
        copy.deepcopy(model),
    ):
        assert other._outlier_grids == {}
        assert torch.equal(other.predict(queries).ood_scores, before)
        assert sorted(other._outlier_grids) == [0, 2, 5]
    assert sorted(model._outlier_grids) == [0, 2, 5]


def test_two_threads_predicting_at_once_get_the_scores_of_one(monkeypatch) -> None:
    """Two threads that build the grids of a model at the same time both get the
    scores of a single-threaded ``predict``, and the model keeps a grid per
    label."""
    model = copy.deepcopy(_model_with_labels_0_2_5())
    queries = separable_dataset()[1].repeat(4, 1)
    expected = _scores_from_new_grids(model, queries)
    build = eq.equine_protonet._OutlierGrid.build
    together = threading.Barrier(2, timeout=30)

    def build_together(points, weights, bandwidth, rows):
        together.wait()
        return build(points, weights, bandwidth, rows)

    monkeypatch.setattr(
        eq.equine_protonet._OutlierGrid, "build", staticmethod(build_together)
    )
    results: list = [None, None]

    def predict(i: int) -> None:
        try:
            results[i] = model.predict(queries).ood_scores
        except Exception as err:
            results[i] = err

    threads = [threading.Thread(target=predict, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for result in results:
        assert isinstance(result, torch.Tensor), result
        assert torch.equal(result, expected)
    assert sorted(model._outlier_grids) == [0, 2, 5]
    monkeypatch.undo()
    assert torch.equal(model.predict(queries).ood_scores, expected)


@pytest.mark.parametrize("label_dtype", [torch.float32, torch.long])
@pytest.mark.parametrize("shift", [0, 7])
def test_update_support_draws_one_permutation_per_class(label_dtype, shift) -> None:
    """After the calibration split, the support and the RNG state after the call
    equal a replay of one ``randperm`` over each class's support rows in ascending
    label order."""
    support_y = torch.tensor([0] * 8 + [1] * 10 + [2] * 12) + shift
    order = torch.randperm(len(support_y), generator=torch.Generator().manual_seed(1))
    support_y = support_y[order].to(label_dtype)
    support_x = torch.rand(
        len(support_y), FEATURES, generator=torch.Generator().manual_seed(2)
    )
    support_x[:, 0] = torch.arange(len(support_y))
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    for seed in range(5):
        torch.manual_seed(seed)
        model.update_support(support_x, support_y, calib_frac=0.25)
        state = torch.get_rng_state()

        torch.manual_seed(seed)
        split_x, _, split_y, _ = eq.utils.stratified_train_test_split(
            support_x, support_y, test_size=0.25
        )
        expected = []
        for label in torch.unique(split_y).tolist():
            rows = torch.argwhere(split_y == label).reshape(-1)
            expected.append((label, split_x[rows[torch.randperm(len(rows))]]))
        support = model.get_support()
        assert list(support) == [label for label, _ in expected]
        for label, rows in expected:
            assert torch.equal(support[label], rows)
        assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("labels", LABEL_KINDS)
@pytest.mark.parametrize("num_episodes", [0, 1])
def test_train_model_refuses_labels_that_are_not_1d_whole_numbers(
    labels, num_episodes
) -> None:
    torch.manual_seed(0)
    dataset, x, y = separable_dataset()
    y, message = labels_of_kind(y, labels)
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, use_temperature=True
    )
    model.eval()
    with torch.no_grad():
        model.temperature.fill_(0.5)
    before = model_state(model)
    with pytest.raises(ValueError, match=f"dataset labels {message}"):
        model.train_model(
            torch.utils.data.TensorDataset(x, y),
            num_episodes=num_episodes,
            support_size=10,
            way=2,
            episode_size=30,
        )
    assert_model_unchanged(model, before)


@pytest.mark.parametrize("trained", [False, True])
def test_update_support_refuses_one_class(trained) -> None:
    if trained:
        model, x, y = quick_protonet()
    else:
        torch.manual_seed(0)
        _, x, y = separable_dataset()
        model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    support = {k: v.clone() for k, v in model.model.support.items()}
    kde_labels = list(model.outlier_score_kde)
    training = model.training
    keep = y == 0
    with pytest.raises(
        ValueError, match="support_y must hold at least 2 classes, got 1"
    ):
        model.update_support(x[keep], y[keep].float(), calib_frac=0.2)
    assert list(model.model.support) == list(support)
    assert all(torch.equal(model.model.support[k], v) for k, v in support.items())
    assert list(model.outlier_score_kde) == kde_labels
    assert model.training == training


@pytest.mark.parametrize("labels", LABEL_KINDS)
@pytest.mark.parametrize("trained", [False, True])
def test_update_support_refuses_labels_that_are_not_1d_whole_numbers(
    labels, trained
) -> None:
    if trained:
        model, x, y = quick_protonet()
    else:
        torch.manual_seed(0)
        _, x, y = separable_dataset()
        model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    y, message = labels_of_kind(y, labels)
    support = {k: v.clone() for k, v in model.model.support.items()}
    kde_labels = list(model.outlier_score_kde)
    training = model.training
    with pytest.raises(ValueError, match=f"support_y {message}"):
        model.update_support(x, y, calib_frac=0.2)
    assert list(model.model.support) == list(support)
    assert all(torch.equal(model.model.support[k], v) for k, v in support.items())
    assert list(model.outlier_score_kde) == kde_labels
    assert model.training == training


def test_two_classes_train_and_update_support() -> None:
    torch.manual_seed(0)
    dataset, x, y = separable_dataset()
    keep = y < 2
    two = torch.utils.data.TensorDataset(x[keep], y[keep].float())
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    model.train_model(two, num_episodes=1, support_size=10, way=2, episode_size=30)
    assert list(model.get_support()) == [0, 1]
    model.update_support(x[keep], y[keep].float(), calib_frac=0.2)
    assert list(model.get_support()) == [0, 1]


def test_a_class_of_2_to_the_15_examples_or_more_is_embedded_in_chunks(
    tmp_path,
) -> None:
    """update_support and load embed a class of 2**15 - 1 support examples in one
    pass, a class of 2**15 in two passes of 2**14 examples and a class of 2**15 + 1
    in passes of 2**14 and 2**14 + 1 examples; each class's embeddings equal
    compute_embeddings of the examples of its passes, concatenated. In training
    mode, Protonet.update_support embeds each class in one pass."""
    sizes = [2**15 - 1, 2**15, 2**15 + 1]
    passes = [[2**15 - 1], [2**14, 2**14], [2**14, 2**14 + 1]]
    gen = torch.Generator().manual_seed(0)
    support_x = torch.randn(sum(sizes), 2, generator=gen)
    support_y = torch.arange(3).repeat_interleave(torch.tensor(sizes))
    calib_x = torch.randn(9, 2, generator=gen)
    rows: list[int] = []

    def recorded(embedding: torch.nn.Module) -> torch.nn.Module:
        embedding.register_forward_pre_hook(lambda _, args: rows.append(len(args[0])))
        return embedding

    model = eq.EquineProtonet(recorded(eq.MLP(2, [4], 2)), 2)
    model.update_support(
        support_x, support_y, calib_x=calib_x, calib_y=torch.arange(9) % 3
    )
    assert rows == [*passes[0], *passes[1], *passes[2], 9]
    path = tmp_path / "m.eq"
    model.save(path)
    rows.clear()
    loaded = eq.EquineProtonet.load(path, embedding_model=recorded(eq.MLP(2, [4], 2)))
    assert [n for n in rows if n > 1] == [*passes[0], *passes[1], *passes[2]]
    for fitted in (model, loaded):
        for label, lengths in enumerate(passes):
            parts = fitted.support[label].split(lengths)
            with torch.no_grad():
                expected = [fitted.model.compute_embeddings(x) for x in parts]
            assert torch.equal(fitted.support_embeddings[label], torch.cat(expected))
    rows.clear()
    loaded.model.train()
    with torch.no_grad():
        loaded.model.update_support(loaded.support)
    assert rows == sizes


def test_update_support_passes_a_0d_class_to_the_embedding_in_either_mode() -> None:
    """In eval mode, as in training mode, Protonet.update_support passes a 0-d class
    tensor to the embedding model, whose error propagates."""
    embedding = eq.MLP(2, [4], 2)
    model = eq.EquineProtonet(embedding, 2)

    def refuse(_, args):
        raise RuntimeError(f"embedding called with {args[0].dim()} dimensions")

    embedding.register_forward_pre_hook(refuse)
    support = OrderedDict([(0, torch.tensor(1.0)), (1, torch.ones(3, 2))])
    for mode in (model.model.train, model.model.eval):
        mode()
        with pytest.raises(RuntimeError, match="^embedding called with 0 dimensions$"):
            model.model.update_support(support)


def test_a_query_of_another_rank_that_the_embedding_reads_predicts() -> None:
    """A Protonet over torch.nn.Flatten whose support rows have shape (12,) predicts
    a query of shape (examples, 2, 6) as it predicts the same rows flattened; a
    query the embedding cannot read, shaped unlike the support, is refused naming
    both shapes."""
    _, x, y = separable_dataset()
    torch.manual_seed(0)
    model = eq.EquineProtonet(torch.nn.Flatten(), 2 * FEATURES)
    flat = x.repeat(1, 2)
    model.update_support(flat, y.float(), calib_frac=0.2)
    out = model.predict(flat.view(-1, 2, FEATURES))
    assert torch.equal(out.classes, model.predict(flat).classes)
    linear, x, _ = quick_protonet()
    with pytest.raises(
        ValueError, match=r"whose examples have shape \(6, 1\) .* have shape \(6,\)"
    ):
        linear.predict(x.unsqueeze(-1))


@pytest.mark.parametrize("name", ["cov_type", "pred_cov_type", "ood_cov_type"])
def test_a_cov_type_that_is_not_a_member_is_refused_naming_its_conversion(name) -> None:
    """The constructor, the cov_type setter and the two covariance helpers refuse a
    value that is not a CovType member: beartype while contracts are on, and under
    python -O a ValueError naming the argument and the conversion. The converted
    value builds a model that trains."""
    dataset, _, _ = separable_dataset()
    error = BeartypeCallHintParamViolation if __debug__ else ValueError
    message = (
        f"{name} must be one of CovType.UNIT, CovType.DIAGONAL, CovType.FULL; "
        "got 'full'. CovType(value) converts one of 'unit', 'diag', 'full'."
    )
    match = "" if __debug__ else f"^{re.escape(message)}$"
    with pytest.raises(error, match=match):
        eq.EquineProtonet(
            BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, **{name: "full"}
        )
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, **{name: eq.CovType("full")}
    )
    model.train_model(dataset, num_episodes=2, support_size=10, way=3, episode_size=30)
    assert getattr(model, name) is eq.CovType.FULL
    if name != "cov_type":
        return
    covariances = OrderedDict((label, torch.ones(CLASSES)) for label in range(CLASSES))
    for refused in (
        lambda: setattr(model, "cov_type", "full"),
        lambda: model.model.compute_covariance_by_type("full", torch.ones(4, CLASSES)),
        lambda: model.model.regularize_covariance(covariances, "full", "epsilon"),
    ):
        with pytest.raises(error, match=match):
            refused()
    assert model.cov_type is eq.CovType.FULL
