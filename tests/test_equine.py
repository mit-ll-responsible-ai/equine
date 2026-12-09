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
from torchmetrics.classification import MulticlassAccuracy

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


def _calibrate(model, x, y, **options):
    if isinstance(model, eq.EquineGP):
        data = torch.utils.data.TensorDataset(x, y.float())
        return model.calibrate_model(data, **options)
    return model.calibrate_temperature(x, y, **options)


@pytest.mark.parametrize("build", [quick_protonet, quick_gp], ids=["protonet", "gp"])
def test_a_calibration_step_that_overflows_names_calibration_lr(build) -> None:
    """A calibration_lr so large that the optimizer step overflows the temperature's
    dtype is refused naming it and the repair, which calibrates; the temperature is
    left as it was, and EquineProtonet.train_model refuses it before training."""
    model, x, y = build()
    before = copy.deepcopy(model.state_dict())
    calls = [lambda: _calibrate(model, x, y, calibration_lr=1e38)]
    if isinstance(model, eq.EquineProtonet):
        data = torch.utils.data.TensorDataset(x, y)
        calls.append(lambda: model.train_model(data, 2, calibration_lr=1e38))
    for call in calls:
        with pytest.raises(ValueError, match=r"^calibration_lr \(1e\+38\) .* as 0.01"):
            call()
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    _calibrate(model, x, y, calibration_lr=0.01)


def test_a_gp_temperature_made_infinite_names_calibration_lr_as_a_cause() -> None:
    model, x, y = quick_gp()
    with pytest.raises(ValueError, match="or calibration_lr .* is too large"):
        _calibrate(model, x, y, calibration_lr=1e37, num_calibration_epochs=5)


@pytest.mark.parametrize(
    "build, options",
    [
        (quick_protonet, {"calib_frac": 0.2}),
        (functools.partial(quick_gp, vis_support=True), {"support_size": 5}),
    ],
    ids=["protonet", "gp"],
)
@pytest.mark.parametrize(
    "change, examples",
    [
        (lambda x: x[:, :-1], r"\(5,\) and dtype torch.float32"),
        (lambda x: x > 0, r"\(6,\) and dtype torch.bool"),
    ],
    ids=["width", "dtype"],
)
@pytest.mark.parametrize(
    "name, call",
    [
        (
            "support_x",
            lambda model, x, y, options: model.update_support(x, y, **options),
        ),
        ("X", lambda model, x, y, options: model.predict(x[0])),
    ],
    ids=["support_x", "one-example-X"],
)
def test_an_input_the_embedding_cannot_read_is_named_with_its_examples(
    build, options, change, examples, name, call
) -> None:
    """An input whose examples the embedding model cannot read, of another width or
    dtype than the support's, is refused naming the argument and the shape and dtype
    of its examples: a support_x, which update_support embeds one class at a time,
    and an X of one unbatched example."""
    model, x, y = build()
    message = f"could not read {name}, whose examples have shape {examples} "
    with pytest.raises(ValueError, match=message):
        call(model, change(x), y, options)


def _fit_gp(model, x, y, **options):
    data = torch.utils.data.TensorDataset(x, y.float())
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    return model.train_model(data, torch.nn.CrossEntropyLoss(), opt, 1, **options)


_gp_with_support = functools.partial(quick_gp, vis_support=True)


@pytest.mark.parametrize(
    "build, name, call",
    [
        (
            quick_protonet,
            "calib_x",
            lambda m, x, y: m.update_support(x, y, calib_x=x > 0, calib_y=y),
        ),
        (quick_protonet, "calib_x", lambda m, x, y: _calibrate(m, x > 0, y)),
        (_gp_with_support, "dataset", lambda m, x, y: _calibrate(m, x > 0, y)),
        (_gp_with_support, "dataset", lambda m, x, y: _fit_gp(m, x > 0, y)),
        (
            _gp_with_support,
            "validation_dataset",
            lambda m, x, y: _fit_gp(
                m,
                x,
                y,
                validation_dataset=torch.utils.data.TensorDataset(x > 0, y),
                val_metrics=[MulticlassAccuracy(CLASSES)],
            ),
        ),
    ],
    ids=[
        "update_support",
        "calibrate_temperature",
        "calibrate_model",
        "train_model",
        "validation_dataset",
    ],
)
def test_a_batch_the_embedding_cannot_read_is_named_as_its_argument(
    build, name, call
) -> None:
    """A bool calib_x of update_support or calibrate_temperature, dataset or
    validation_dataset, whose examples the embedding model of a model with a support
    cannot read, is refused naming that argument."""
    model, x, y = build()
    examples = r"whose examples have shape \(6,\) and dtype torch.bool "
    with pytest.raises(ValueError, match=f"could not read {name}, {examples}"):
        call(model, x, y)


def test_a_protonet_refuses_x_whose_examples_embed_to_more_than_one_row() -> None:
    model, x, _ = quick_protonet()
    with pytest.raises(ValueError, match=r"pass X with examples of shape \(6,\)"):
        model.predict(x[:5].unsqueeze(1).repeat(1, 2, 1))


@pytest.mark.parametrize("episodes", [None, 2, 0], ids=["X", "episodes", "no-episodes"])
def test_examples_of_the_support_shape_that_embed_to_more_rows_name_the_embedding(
    episodes,
) -> None:
    """Examples of the support's shape that the embedding model maps to more than one
    row each, or to rows with an extra dimension, are refused naming the argument,
    the shape of its examples and the repair in the embedding model: an X whose
    embedding a forward hook gives an extra dimension, and a dataset that train_model
    fits with or without episodes."""
    model, x, y = quick_protonet()
    name, shape, call = "X", r"\(6,\)", functools.partial(model.predict, x)
    if episodes is None:
        model.embedding_model.register_forward_hook(lambda m, i, out: out.unsqueeze(1))
    else:
        name, shape = "dataset", r"\(2, 6\)"
        data = torch.utils.data.TensorDataset(x.unsqueeze(1).repeat(1, 2, 1), y)
        call = functools.partial(
            model.train_model, data, episodes, support_size=10, episode_size=30
        )
    message = rf"for {name}, whose examples have shape {shape}, not one row per "
    message += rf"example; make it output one row per example of shape {shape}\.$"
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize("name", ["support_x", "calib_x"])
def test_update_support_names_the_argument_its_calibration_rows_come_from(name) -> None:
    """Calibration rows whose embedding a forward hook gives an extra dimension are
    refused naming support_x when calib_frac splits them off it, else calib_x."""
    model, x, y = quick_protonet()
    model.embedding_model.register_forward_hook(lambda m, i, out: out.unsqueeze(1))
    calib = dict(calib_frac=0.2) if name == "support_x" else dict(calib_x=x, calib_y=y)
    with pytest.raises(ValueError, match=f"for {name}, .* not one row per example"):
        model.update_support(x, y, **calib)
