# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
import copy
import functools

import pytest
import torch
from builders import quick_gp, quick_protonet
from conftest import BasicEmbeddingModel, assert_valid_prediction, stored_tensors
from golden_data import CLASSES, FEATURES, separable_dataset

import equine as eq
from equine.equine import MIN_TEMPERATURE


def test_get_feature_names():
    num_features = 3
    num_classes = 5
    embed_model = BasicEmbeddingModel(num_features, num_classes)

    model = eq.EquineProtonet(embed_model, num_classes)
    assert eq.Equine.get_feature_names(model) is None

    del model.feature_names
    assert eq.Equine.get_feature_names(model) is None

    model = eq.EquineProtonet(embed_model, num_classes, feature_names=["123", "456"])
    assert eq.Equine.get_feature_names(model) == ["123", "456"]


def test_get_label_names():
    num_features = 3
    num_classes = 5
    embed_model = BasicEmbeddingModel(num_features, num_classes)

    model = eq.EquineProtonet(embed_model, num_classes)
    assert eq.Equine.get_label_names(model) is None

    del model.label_names
    assert eq.Equine.get_label_names(model) is None

    model = eq.EquineProtonet(embed_model, num_classes, label_names=["123", "456"])
    assert eq.Equine.get_label_names(model) == ["123", "456"]


def test_validate_feature_label_names():
    num_features = 3
    num_classes = 5
    embed_model = BasicEmbeddingModel(num_features, num_classes)

    # no feature or label names
    model = eq.EquineProtonet(embed_model, num_classes)
    eq.Equine.validate_feature_label_names(
        model, num_features=num_features, num_classes=num_classes
    )

    # with feature names, no label names
    model = eq.EquineProtonet(
        embed_model, num_classes, feature_names=["correct", "num", "features"]
    )
    eq.Equine.validate_feature_label_names(
        model, num_features=num_features, num_classes=num_classes
    )

    # no feature names, with label names
    model = eq.EquineProtonet(
        embed_model, num_classes, label_names=["correct", "num", "of", "label", "names"]
    )
    eq.Equine.validate_feature_label_names(
        model, num_features=num_features, num_classes=num_classes
    )

    # with feature and label names
    model = eq.EquineProtonet(
        embed_model,
        num_classes,
        feature_names=["correct", "num", "features"],
        label_names=["correct", "num", "of", "label", "names"],
    )
    eq.Equine.validate_feature_label_names(
        model, num_features=num_features, num_classes=num_classes
    )


@pytest.mark.parametrize(
    "names, message",
    [
        (
            {"feature_names": ["only one feature name"]},
            "The length of feature_names (1) does not match the number of data "
            "features (3). Update feature_names or set feature_names to None.",
        ),
        (
            {"feature_names": ["too", "many", "feature", "names"]},
            "The length of feature_names (4) does not match the number of data "
            "features (3). Update feature_names or set feature_names to None.",
        ),
        (
            {"label_names": ["not", "enough", "label", "names"]},
            "The length of label_names (4) does not match the number of classes (5). "
            "Update label_names or set label_names to None.",
        ),
        (
            {"label_names": ["too", "many", "label", "names", "to", "pass", "test"]},
            "The length of label_names (7) does not match the number of classes (5). "
            "Update label_names or set label_names to None.",
        ),
    ],
    ids=["too-few-features", "too-many-features", "too-few-labels", "too-many-labels"],
)
def test_validate_feature_label_names_refuses_a_wrong_length(names, message):
    model = eq.EquineProtonet(BasicEmbeddingModel(3, 5), 5, **names)
    with pytest.raises(ValueError) as exc_info:
        eq.Equine.validate_feature_label_names(model, num_features=3, num_classes=5)
    assert str(exc_info.value) == message


BUILDERS = pytest.mark.parametrize(
    "build", [quick_protonet, quick_gp], ids=["protonet", "gp"]
)


@BUILDERS
def test_predict_refuses_an_empty_batch(build) -> None:
    model, _, _ = build()
    with pytest.raises(
        ValueError, match=r"^X is empty; predict needs at least one example\.$"
    ):
        model.predict(torch.empty(0, FEATURES))


@BUILDERS
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
def test_forward_refuses_an_empty_batch(build, training) -> None:
    """``model(X)`` refuses an empty batch in either mode without embedding it;
    in eval mode, a batch of one example is embedded once."""
    model, _, _ = build()
    model.train(training)
    calls: list[int] = []
    model.embedding_model.register_forward_pre_hook(
        lambda module, args: calls.append(args[0].shape[0])
    )
    with pytest.raises(
        ValueError, match=r"^X is empty; forward needs at least one example\.$"
    ):
        model(torch.empty(0, FEATURES))
    assert calls == []
    model.eval()
    model(torch.zeros(1, FEATURES))
    assert calls == [1]


@BUILDERS
@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "-inf"]
)
@pytest.mark.parametrize("method", ["predict", "forward"])
def test_predict_and_forward_refuse_non_finite_embeddings(build, value, method) -> None:
    model, x, _ = build()
    with pytest.raises(ValueError, match="embeddings of X.* hold NaN or infinite"):
        getattr(model, method)(torch.full((3, FEATURES), value))
    getattr(model, method)(x[:3])


class _ImputingEmbedding(torch.nn.Module):
    """A linear embedding that reads a NaN feature as 0."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(FEATURES, CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(torch.nan_to_num(x))


@BUILDERS
def test_predict_accepts_nan_input_that_the_embedding_handles(build) -> None:
    model, x, _ = build(_ImputingEmbedding)
    rows = x[:5].clone()
    rows[:, 0] = float("nan")
    expected = model.predict(torch.nan_to_num(rows))
    out = model.predict(rows)
    assert torch.equal(out.classes, expected.classes)
    assert torch.equal(out.ood_scores, expected.ood_scores)


class _MaskedEmbedding(torch.nn.Module):
    """A linear embedding that zeroes the features its frozen mask holds -inf for."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(FEATURES, CLASSES)
        mask = torch.zeros(FEATURES)
        mask[-1] = float("-inf")
        self.mask = torch.nn.Parameter(mask, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.masked_fill(torch.isinf(self.mask), 0.0))


@BUILDERS
def test_train_model_accepts_a_frozen_parameter_holding_infinity(build) -> None:
    model, x, _ = build(_MaskedEmbedding)
    assert_valid_prediction(model.predict(x), len(x), CLASSES)


def _assert_no_autograd_history(model) -> None:
    """Every tensor ``stored_tensors`` finds on ``model`` has no grad_fn."""
    for name, t in stored_tensors(model).items():
        assert t.grad_fn is None, f"{name} still has a grad_fn"


@pytest.mark.parametrize(
    "build",
    [
        quick_protonet,
        quick_gp,
        functools.partial(quick_gp, vis_support=True, support_size=10),
    ],
    ids=["protonet", "gp", "gp-vis_support"],
)
def test_a_trained_model_keeps_no_autograd_history(build) -> None:
    """A trained model keeps no autograd history; ``copy.deepcopy`` works."""
    model, _, _ = build()
    _assert_no_autograd_history(model)
    copy.deepcopy(model)


@pytest.mark.parametrize(
    "build, options",
    [(quick_protonet, {"calib_frac": 0.2}), (quick_gp, {"support_size": 5})],
    ids=["protonet", "gp"],
)
def test_a_support_with_autograd_history_is_stored_without_it(build, options) -> None:
    """update_support given a ``support_x`` with a grad_fn stores no autograd
    history; ``copy.deepcopy`` works."""
    model, x, y = build()
    model.update_support(x.clone().requires_grad_() * 1.0, y, **options)
    _assert_no_autograd_history(model)
    copy.deepcopy(model)


def test_a_protonet_trains_on_inputs_that_require_grad() -> None:
    """train_model on a dataset whose inputs require grad runs every episode and
    keeps no autograd history."""
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    dataset = torch.utils.data.TensorDataset(x.requires_grad_(), y.float())
    model.train_model(dataset, num_episodes=3, calib_frac=0.2, support_size=10)
    _assert_no_autograd_history(model)


@pytest.mark.parametrize(
    "build",
    [quick_protonet, functools.partial(quick_gp, vis_support=True, support_size=10)],
    ids=["protonet", "gp"],
)
def test_a_model_loaded_from_a_file_keeps_no_autograd_history(build, tmp_path) -> None:
    model, _, _ = build()
    path = str(tmp_path / "model.eq")
    model.save(path)
    loaded = eq.load_equine_model(path)
    _assert_no_autograd_history(loaded)
    copy.deepcopy(loaded)


@pytest.mark.parametrize(
    "build, calibrate",
    [
        (quick_protonet, lambda m, x, y, **kw: m.calibrate_temperature(x, y, **kw)),
        (
            quick_gp,
            lambda m, x, y, **kw: m.calibrate_model(
                torch.utils.data.TensorDataset(x, y), **kw
            ),
        ),
    ],
    ids=["protonet", "gp"],
)
def test_calibration_keeps_the_temperature_at_or_above_the_floor(
    monkeypatch, build, calibrate
) -> None:
    model, x, y = build()
    used = []
    cross_entropy = torch.nn.functional.cross_entropy

    def record(*args, **kwargs):
        used.append(model.temperature.item())
        return cross_entropy(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "cross_entropy", record)
    calibrate(model, x, y, num_calibration_epochs=200, calibration_lr=5.0)
    assert len(used) == 200
    assert min(used) >= MIN_TEMPERATURE
    assert model.temperature.item() >= MIN_TEMPERATURE


def test_a_model_given_only_a_support_lists_no_training_examples(tmp_path) -> None:
    """``numTrainExamples`` of a model that was never trained is an empty list, in
    the model and in the file it saves."""
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    model.update_support(x, y, calib_frac=0.2)
    path = str(tmp_path / "m.eq")
    model.save(path)
    assert model.train_summary["numTrainExamples"] == []
    assert eq.load_equine_model(path).train_summary["numTrainExamples"] == []
