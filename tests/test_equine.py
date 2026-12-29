# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
import copy
import functools
import inspect
import math

import pytest
import torch
from builders import quick_gp, quick_protonet
from conftest import (
    BasicEmbeddingModel,
    assert_model_unchanged,
    assert_valid_prediction,
    model_state,
    stored_tensors,
)
from golden_data import (
    CLASSES,
    FEATURES,
    golden_dtype,
    overlapping_dataset,
    separable_dataset,
)
from torchmetrics.classification import MulticlassAccuracy

import equine as eq
from equine import _model_file
from equine.equine import MIN_TEMPERATURE


@pytest.mark.parametrize(
    "cls, names",
    [
        (
            eq.EquineProtonet,
            ["ood_distance", "pred_cov_type", "min_kde_samples", "cov_reg_type"],
        ),
        (eq.EquineGP, ["length_scale"]),
    ],
)
def test_constructor_settings_that_are_keyword_only(cls, names) -> None:
    parameters = inspect.signature(cls).parameters.values()
    assert [p.name for p in parameters if p.kind is p.KEYWORD_ONLY] == names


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
    """train_model on a dataset whose inputs and labels require grad runs every
    episode, keeps no autograd history and returns calibration data without it."""
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    dataset = torch.utils.data.TensorDataset(
        x.requires_grad_(), y.float().requires_grad_()
    )
    result = model.train_model(dataset, num_episodes=3, calib_frac=0.2, support_size=10)
    _assert_no_autograd_history(model)
    assert result["calib_x"].grad_fn is None
    assert result["calib_y"].grad_fn is None


@pytest.mark.parametrize(
    "made", ["before", "inside"], ids=["data-before", "data-inside"]
)
@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize(
    "build",
    [functools.partial(quick_protonet, use_temperature=True), quick_gp],
    ids=["protonet", "gp"],
)
def test_training_and_calibration_run_under_any_grad_mode(build, context, made) -> None:
    """Under ``torch.no_grad()`` or ``torch.inference_mode()``, on data created before
    the context or inside it, a refused train_model call leaves the fit as it was,
    and train_model and calibration run, store no inference tensor or autograd
    history, and leave a model with another temperature that predicts."""
    model, x, y = build(data=overlapping_dataset(240, seed=0), seed=1)
    if isinstance(model, eq.EquineGP):
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        loss = torch.nn.CrossEntropyLoss()
        train = functools.partial(model.train_model, loss_fn=loss, opt=opt)
        refused, fit = dict(num_epochs=0), dict(num_epochs=1, batch_size=32)
    else:
        train = functools.partial(model.train_model, support_size=10, way=3)
        refused, fit = dict(num_episodes=True), dict(num_episodes=2, episode_size=30)
    y = y.float()
    before = model_state(model)
    with context():
        if made == "inside":
            x, y = x.clone(), y.clone()
        assert x.is_inference() == (
            made == "inside" and context is torch.inference_mode
        )
        data = torch.utils.data.TensorDataset(x, y)
        with pytest.raises(ValueError, match="^num_ep"):
            train(data, **refused)
        assert_model_unchanged(model, before)
        train(data, **fit)
        start = model.temperature.item()
        model.calibrate_temperature(x, y)
    assert model.temperature.item() != start
    _assert_no_autograd_history(model)
    assert not [name for name, t in stored_tensors(model).items() if t.is_inference()]
    assert_valid_prediction(model.predict(x), len(x), CLASSES)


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


_UNUSABLE = (
    r"the model's temperature must be a floating-point tensor of shape \(1,\) "
    r"holding a finite value above 0, but it is a tensor of dtype float32 holding "
)
_REPAIR = (
    r"; assign a temperature of at least 0\.001, such as "
    r"model\.temperature = torch\.ones\(1, device=model\.device\), then "
)
_SCALED = [
    functools.partial(quick_protonet, use_temperature=True),
    functools.partial(quick_gp, num_epochs=10),
]


@pytest.mark.parametrize(
    "build",
    [functools.partial(_SCALED[0], ood_distance="rmd_sqrt"), quick_gp],
    ids=["protonet", "gp"],
)
@pytest.mark.parametrize("value", [math.nan, 0.0, -0.5, -1.0, math.inf, 1e-40], ids=str)
def test_a_temperature_the_outputs_cannot_be_divided_by_is_refused(build, value):
    """predict and forward refuse a temperature of NaN, 0, -0.5, -1 or infinity, and
    one of 1e-40, by which the distances or logits overflow, naming the repair;
    following it, the model predicts."""
    model, x, _ = build(data=overlapping_dataset(240, seed=0))
    model.temperature.fill_(value)
    cause = f"{_UNUSABLE}{value}"
    if value == 1e-40:
        cause = r"dividing by the model's temperature \(.*\) overflows torch\.float32"
    for call, use in ((model.predict, "predict"), (model, "call forward")):
        with pytest.raises(
            ValueError, match=rf"^Cannot {use}: {cause}{_REPAIR}{use}\.$"
        ):
            call(x)
    model.temperature = torch.ones(1, device=model.device)
    assert_valid_prediction(model.predict(x), len(x), CLASSES)


@pytest.mark.parametrize("build", _SCALED, ids=["protonet", "gp"])
def test_a_temperature_float32_cannot_hold_is_refused_after_a_cast(build) -> None:
    """A model trained under a float64 default dtype with init_temperature 1e300, set
    to that temperature and cast with float() has an infinite temperature, which
    predict refuses naming the repair; following it, the model predicts."""
    with golden_dtype():
        model, x, _ = build(init_temperature=1e300)
    model.temperature.fill_(model.init_temperature)
    model.float()
    with pytest.raises(ValueError, match=rf"^Cannot predict: {_UNUSABLE}inf{_REPAIR}"):
        model.predict(x.float())
    model.temperature = torch.ones(1, device=model.device)
    assert_valid_prediction(model.predict(x.float()), len(x), CLASSES)


@pytest.mark.parametrize("build", _SCALED, ids=["protonet", "gp"])
def test_calibration_refuses_a_temperature_it_cannot_start_from(build) -> None:
    """Calibration refuses a NaN temperature before anything changes, naming the
    repair; following it, the model calibrates."""
    model, x, y = build(data=overlapping_dataset(240, seed=0), seed=1)
    model.temperature.fill_(math.nan)
    with pytest.raises(
        ValueError, match=rf"^Cannot calibrate: {_UNUSABLE}nan{_REPAIR}calibrate\.$"
    ):
        model.calibrate_temperature(x, y)
    assert bool(model.temperature.isnan().all())
    model.temperature = torch.ones(1, device=model.device)
    model.calibrate_temperature(x, y)
    assert model.temperature.item() >= MIN_TEMPERATURE
    assert model.temperature.item() != 1.0


@pytest.mark.parametrize("build", [quick_protonet, quick_gp], ids=["protonet", "gp"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_a_half_cast_keeps_the_temperature_in_float32(build, dtype) -> None:
    """A model built with init_temperature 1e5, which float16 cannot hold, and cast
    to float16 or bfloat16 keeps its temperature as float32 1e5 and predicts."""
    model, x, _ = build(init_temperature=1e5)
    model.to(dtype)
    assert model.temperature.dtype == torch.float32
    assert model.temperature.item() == 1e5
    assert_valid_prediction(model.predict(x.to(dtype)), len(x), CLASSES)


@pytest.mark.parametrize("build", [quick_protonet, quick_gp], ids=["protonet", "gp"])
@pytest.mark.parametrize(
    "dtype, kept",
    [(torch.complex64, torch.float32), (torch.complex128, torch.float64)],
    ids=["complex64", "complex128"],
)
def test_a_complex_cast_keeps_the_temperature_real(build, dtype, kept) -> None:
    """A model cast to complex64 or complex128 keeps its temperature of 1.0 as a
    float32 or float64 tensor."""
    model = build()[0].to(dtype)
    assert model.temperature.dtype == kept
    assert model.temperature.item() == 1.0


@pytest.mark.parametrize(
    "cls, sizes", [(eq.EquineProtonet, (CLASSES,)), (eq.EquineGP, (CLASSES, CLASSES))]
)
def test_an_init_temperature_float16_rounds_to_infinity_builds_float32(cls, sizes):
    """Under a float16 default dtype, init_temperature 65519.999 (infinite in float16
    when rounded through float32) builds a float32 temperature of 65520."""
    with golden_dtype(torch.float16):
        model = cls(
            BasicEmbeddingModel(FEATURES, CLASSES), *sizes, init_temperature=65519.999
        )
    assert model.temperature.dtype == torch.float32
    assert model.temperature.item() == 65520.0


def test_the_temperature_division_refuses_only_an_overflow_of_finite_values() -> None:
    """``_divided_by_temperature`` divides NaN and infinite values without refusing
    them, refuses a finite value whose quotient overflows, and refuses a temperature
    of -0.5, None, a complex one or one of shape (1, 1), naming the repair."""
    from equine.utils import _divided_by_temperature

    values = torch.tensor([[math.inf, math.nan, 3e38]])
    quotient = _divided_by_temperature(values, torch.full((1,), 2.0), "predict")
    assert torch.equal(quotient[0, ::2], torch.tensor([math.inf, 1.5e38]))
    with pytest.raises(
        ValueError, match=r"^Cannot predict: .* temperature \(0\.5\) overflows"
    ):
        _divided_by_temperature(values, torch.full((1,), 0.5), "predict")
    for temperature, held in [
        (torch.full((1,), -0.5), "a tensor of dtype float32 holding -0.5"),
        (None, "a NoneType"),
        (
            torch.ones(1, dtype=torch.complex64),
            r"a tensor of dtype complex64 and shape \(1,\)",
        ),
        (torch.ones(1, 1), r"a tensor of dtype float32 and shape \(1, 1\)"),
    ]:
        with pytest.raises(ValueError, match=f"but it is {held}; assign a temperature"):
            _divided_by_temperature(torch.ones(1, 3), temperature, "predict")


def test_an_accepted_temperature_division_reads_the_device_once(monkeypatch):
    """An accepted float32 call of ``_divided_by_temperature`` reads one value from
    the device (one ``Tensor.__bool__`` or ``Tensor.item``) and returns
    ``values / temperature``."""
    from equine.utils import _divided_by_temperature

    reads = []
    for name in ("__bool__", "item"):
        read = getattr(torch.Tensor, name)
        monkeypatch.setattr(
            torch.Tensor, name, lambda t, n=name, f=read: reads.append(n) or f(t)
        )
    values, temperature = torch.ones(2, 3), torch.full((1,), 0.5)
    quotient = _divided_by_temperature(values, temperature, "predict")
    monkeypatch.undo()
    assert len(reads) == 1
    assert torch.equal(quotient, values / temperature)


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
        (quick_protonet, "calib_x", lambda m, x, y: m.calibrate_temperature(x > 0, y)),
        (
            _gp_with_support,
            "calib_x",
            lambda m, x, y: m.calibrate_temperature(x > 0, y),
        ),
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
        "protonet-calibrate_temperature",
        "gp-calibrate_temperature",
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


@eq.embedding_architecture("equine.tests.reads_uint16")
class _ReadsUint16(torch.nn.Linear):
    def forward(self, x):
        return super().forward(x.float())


@pytest.mark.parametrize("case", ["entry", "no entry", "uint16"])
def test_a_gp_without_a_support_names_x_by_the_examples_it_trained_on(
    tmp_path, case
) -> None:
    """A GP trained without a support names an X of another width, also once loaded
    from a file with its input_example, and passes the error on from one without."""
    x, y = separable_dataset()[1:]
    make = _ReadsUint16 if case == "uint16" else BasicEmbeddingModel
    x = (x.abs() * 100).to(torch.uint16) if case == "uint16" else x
    model, x, _ = quick_gp(lambda: make(FEATURES, CLASSES), data=(x, y))
    with pytest.raises(ValueError, match="could not read X, whose examples have"):
        model.predict(x[:, :-1])
    path = str(tmp_path / "m.eq")
    model.save(path)
    ckpt = _model_file.read(path)
    if case == "no entry":
        _model_file.write(path, {k: v for k, v in ckpt.items() if k != "input_example"})
    for loaded in (eq.EquineGP.load(path), eq.load_equine_model(path)):
        example = vars(loaded.model).get("_input_example")
        if case != "entry":
            assert example is None
            with pytest.raises(RuntimeError, match="cannot be multiplied"):
                loaded.predict(x[:, :-1])
            continue
        assert (example.shape, example.dtype) == ((0, 6), torch.float32)
        with pytest.raises(ValueError, match=r"examples have shape \(6,\) and dtype"):
            loaded.predict(x[:, :-1])
        fixed = torch.nn.functional.pad(x[:, :-1], (0, 1))
        assert_valid_prediction(loaded.predict(fixed), len(x), CLASSES)


def test_a_gp_names_x_by_the_examples_it_trained_on_over_its_support() -> None:
    """A GP trained on (6,) examples given a support of (2, 3) ones names (6,)."""
    flat = torch.nn.Sequential(torch.nn.Flatten(), BasicEmbeddingModel(6, 3))
    model, x, y = quick_gp(lambda: flat)
    model.update_support(x.reshape(-1, 2, 3), y, support_size=5)
    with pytest.raises(ValueError, match=r"this model's examples have shape \(6,\)"):
        model.predict(x[:, :-1])


def _raise(error):
    raise error


@pytest.mark.parametrize(
    "error",
    [None, RuntimeError("deliberate"), torch.OutOfMemoryError("deliberate")],
    ids=["reads", "raises", "out-of-memory"],
)
def test_a_gp_runs_its_embedding_model_on_x_of_another_shape(error) -> None:
    """A GP trained on (6,) examples predicts on (8,) ones its embedding model reads;
    an error on them is refused with its text and as its cause, unless out of memory."""
    pool = torch.nn.Sequential(torch.nn.AdaptiveAvgPool1d(1), torch.nn.Linear(1, 3))
    model, x, _ = quick_gp(lambda: pool)
    wide = torch.cat([x, x[:, :2]], 1)
    assert_valid_prediction(model.predict(x), len(x), CLASSES)
    if error is None:
        return assert_valid_prediction(model.predict(wide), len(x), CLASSES)
    pool.register_forward_pre_hook(lambda *_: _raise(error))
    raised = (ValueError, torch.OutOfMemoryError)
    with pytest.raises(raised, match=r"\(8,\) .*deliberate|^deliberate$") as caught:
        model.predict(wide)
    oom = isinstance(error, torch.OutOfMemoryError)
    assert (caught.value if oom else caught.value.__cause__) is error


def test_a_gp_retrained_on_other_examples_names_x_by_them() -> None:
    """A GP trained on (6,) examples, then on (8,) ones, names a bool X with (8,)."""
    pool = torch.nn.Sequential(torch.nn.AdaptiveAvgPool1d(1), torch.nn.Linear(1, 3))
    model, x, y = quick_gp(lambda: pool)
    _fit_gp(model, torch.cat([x, x[:, :2]], 1), y)
    assert model.model._input_example.shape == (0, 8)
    pool.register_forward_pre_hook(lambda *_: _raise(RuntimeError("deliberate")))
    with pytest.raises(ValueError, match=r"this model's examples have shape \(8,\)"):
        model.predict(torch.ones(4, 8, dtype=torch.bool))


@pytest.mark.parametrize("whole", [True, False], ids=["model", "model.model"])
def test_a_gp_cast_after_training_counts_floating_dtypes_as_one(whole) -> None:
    """A float32 GP cast to float64, whole or its Laplace module, with an embedding
    model that raises, names a bool X and passes the error on for a float X."""
    model, x, _ = quick_gp()
    (model if whole else model.model).double()
    model.embedding_model.register_forward_pre_hook(
        lambda *_: _raise(RuntimeError("deliberate"))
    )
    with pytest.raises(ValueError, match=r"could not read X, .* dtype torch\.bool "):
        model.predict(x > 0)
    with pytest.raises(RuntimeError, match="^deliberate$"):
        model.predict(x)


@pytest.mark.parametrize("vis_support", [True, False], ids=["support", "no-support"])
def test_a_gp_pickled_without_an_input_example_predicts(tmp_path, vis_support) -> None:
    """A GP pickled without an input example predicts, and names a bool X against its
    support or, without one, passes the error on."""
    model, x, _ = quick_gp(vis_support=vis_support)
    vars(model.model).pop("_input_example", None)
    torch.save(model, tmp_path / "m.pt")
    loaded = torch.load(tmp_path / "m.pt", weights_only=False)
    assert_valid_prediction(loaded.predict(x), len(x), CLASSES)
    with pytest.raises(ValueError if vis_support else RuntimeError):
        loaded.predict(x > 0)


@pytest.mark.parametrize("kind", ["protonet", "gp"])
def test_examples_with_an_extra_dimension_are_refused(kind) -> None:
    """Examples of shape (2, 6), which the embedding model maps to two rows each, are
    refused by predict, forward, update_support and calibration naming the argument
    and the shape (6,) of the model's examples; the model stays as it was."""
    model, x, y = (quick_protonet if kind == "protonet" else quick_gp)()
    size = {"calib_frac": 0.2} if kind == "protonet" else {"support_size": 5}
    before = model_state(model)
    x = x.unsqueeze(1).repeat(1, 2, 1)
    for name, call in {
        "X": lambda: model.predict(x),
        " X": lambda: model(x),
        "support_x": lambda: model.update_support(x, y, **size),
        "calib_x": lambda: model.calibrate_temperature(x, y),
    }.items():
        message = rf"of {name.strip()}, not one row per example; pass {name.strip()} "
        with pytest.raises(
            ValueError, match=message + r"with examples of shape \(6,\)"
        ):
            call()
        assert_model_unchanged(model, before)


@pytest.mark.parametrize(
    "case", ["protonet", "gp", "protonet-episodes", "protonet-no-episodes", "gp-train"]
)
def test_an_embedding_that_gives_rows_an_extra_dimension_is_refused(case) -> None:
    """An embedding model whose output a forward hook gives an extra dimension is
    refused by predict, of a batch and of one unbatched example, and by train_model,
    with or without episodes, naming the argument and the repair in the embedding."""
    model, x, y = (quick_gp if case.startswith("gp") else quick_protonet)()
    data, name = torch.utils.data.TensorDataset(x, y), "dataset"
    calls = [functools.partial(model.train_model, data, 2 if case[9:10] == "e" else 0)]
    if case == "gp-train":
        loss, opt = torch.nn.CrossEntropyLoss(), torch.optim.SGD(model.parameters())
        calls = [functools.partial(model.train_model, data, loss, opt, num_epochs=1)]
    elif case in ("protonet", "gp"):
        name, calls = "X", [lambda: model.predict(x), lambda: model.predict(x[0])]
    model.embedding_model.register_forward_hook(
        lambda m, i, out: out[..., None, None, :]
    )
    message = (
        rf"of {name}, not one row per example; make it output one row per example\.$"
    )
    for call in calls:
        with pytest.raises(ValueError, match=message):
            call()


class _AddsAChannel(BasicEmbeddingModel):
    """Embeds examples of shape (1, 6), and a batch of them without the 1."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.reshape(-1, FEATURES))


@pytest.mark.parametrize("kind", ["protonet", "gp"])
def test_a_batch_without_its_channel_dimension_predicts(kind) -> None:
    """A model fitted on examples of shape (1, 6), whose embedding model also reads
    rows of 6 numbers, predicts the same for five examples of either shape."""
    _, x, y = separable_dataset()
    model, x, _ = (quick_protonet if kind == "protonet" else quick_gp)(
        lambda: _AddsAChannel(FEATURES, CLASSES), data=(x[:, None], y)
    )
    expected, out = model.predict(x[:5]), model.predict(x[:5, 0])
    assert torch.equal(out.classes, expected.classes)
    assert torch.equal(out.ood_scores, expected.ood_scores)


@pytest.mark.parametrize("made", ["built", "loaded", "embedding", "head"])
@pytest.mark.parametrize("kind", ["protonet", "gp"])
def test_training_a_model_made_under_inference_mode_names_the_repair(
    kind, made, tmp_path
) -> None:
    """train_model refuses a model built or loaded under ``torch.inference_mode()``,
    with its embedding model built there or before, or over an embedding model built
    there, and leaves it as it was; a deep copy trains, and so does the model over
    that embedding model once it is frozen."""
    _, x, y = separable_dataset()
    data = torch.utils.data.TensorDataset(x, y)

    def fit(model):
        if kind == "protonet":
            return model.train_model(data, 2, support_size=10, episode_size=30)
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        return model.train_model(data, torch.nn.CrossEntropyLoss(), opt, num_epochs=1)

    build = eq.EquineProtonet if kind == "protonet" else eq.EquineGP
    sizes = (CLASSES,) if kind == "protonet" else (CLASSES, CLASSES)
    if made == "loaded":
        (quick_protonet if kind == "protonet" else quick_gp)()[0].save(tmp_path / "m")
    embedding = BasicEmbeddingModel(FEATURES, CLASSES)
    with torch.inference_mode():
        if made != "head":
            embedding = BasicEmbeddingModel(FEATURES, CLASSES)
        model = build(embedding, *sizes) if made in ("built", "head") else None
        if made == "loaded":
            model = eq.load_equine_model(tmp_path / "m")
    if made == "embedding":
        model = build(embedding, *sizes)
    before = model_state(model)
    part = "model" if made == "head" else "embedding_model"
    optimizer = "" if kind == "protonet" else ", with an optimizer over its parameters"
    message = rf"train_model cannot train {part}\..* train copy\.deepcopy\(model\)"
    message += rf"{optimizer}\.$"
    with pytest.raises(ValueError, match=message):
        fit(model)
    assert_model_unchanged(model, before)
    trained = [copy.deepcopy(model)]
    if made == "embedding":
        embedding.requires_grad_(False)
        trained.append(model)
    for repaired in trained:
        fit(repaired)
        assert_valid_prediction(repaired.predict(x), len(x), CLASSES)


@pytest.mark.parametrize(("name", "rows"), [("support_x", 24), ("calib_x", 120)])
def test_update_support_names_the_argument_its_calibration_rows_come_from(
    name, rows
) -> None:
    """Calibration rows, the only batch of ``rows``, whose embedding a forward hook
    gives an extra dimension are refused naming support_x when calib_frac splits them
    off it, else calib_x."""
    model, x, y = quick_protonet()
    model.embedding_model.register_forward_hook(
        lambda m, i, out: out.unsqueeze(1) if len(out) == rows else out
    )
    calib = dict(calib_frac=0.2) if name == "support_x" else dict(calib_x=x, calib_y=y)
    with pytest.raises(
        ValueError, match=rf"for the {rows} example\(s\) of {name}, not"
    ):
        model.update_support(x, y, **calib)


@pytest.mark.parametrize("pool", ["first-row", "1-d-mean"])
@pytest.mark.parametrize("kind", ["protonet", "gp"])
def test_an_embedding_that_pools_the_batch_is_refused(kind, pool) -> None:
    """A forward hook added after the fit that pools 5 examples into one row, or into
    one 1-D embedding, makes predict and forward refuse X naming the 5 examples; the
    model predicts again once the hook is removed."""
    model, x, _ = (quick_protonet if kind == "protonet" else quick_gp)()
    pooled = (lambda out: out[:1]) if pool == "first-row" else (lambda out: out.mean(0))
    hook = model.embedding_model.register_forward_hook(lambda m, i, out: pooled(out))
    message = r"outputs shape \((1, 3|3,)\) for the 5 example\(s\) of X, not one row "
    message += r"per example; make it output one row per example\.$"
    for call in (model.predict, model):
        with pytest.raises(ValueError, match=message):
            call(x[:5])
    hook.remove()
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)


@pytest.mark.parametrize("kind", ["protonet", "gp"])
def test_a_batch_of_one_whose_embedding_drops_its_row_dimension_keeps_it(kind) -> None:
    """compute_embeddings of one example in a batch, whose embedding a forward hook
    squeezes to 1-D, returns the row it returns without the hook."""
    model, x, _ = (quick_protonet if kind == "protonet" else quick_gp)()
    embed = (model.model if kind == "protonet" else model).compute_embeddings
    expected = embed(x[:1])
    model.embedding_model.register_forward_hook(lambda m, i, out: out.squeeze(0))
    assert torch.equal(embed(x[:1]), expected)


@pytest.mark.parametrize(
    "case",
    ["protonet-unit", "protonet-diagonal", "gp-train_model", "gp-update_support"],
)
def test_support_and_training_inputs_hold_one_example_per_row_without_a_reference(
    case,
) -> None:
    """A model with no support and no input example, whose embedding a forward hook
    cuts to the first row, refuses a class of support_x, or the first batch of
    dataset, naming its rows; update_support leaves the model as it was."""
    _, x, y = separable_dataset()
    name, rows = "support_x", 20
    if case.startswith("protonet"):
        unit = {"pred_cov_type": eq.CovType.UNIT} if case == "protonet-unit" else {}
        embedding = BasicEmbeddingModel(FEATURES, CLASSES)
        model = eq.EquineProtonet(embedding, CLASSES, **unit).eval()
        call = functools.partial(model.update_support, x, y.float(), calib_frac=0.5)
    elif case == "gp-train_model":
        name, rows, data = "dataset", 32, torch.utils.data.TensorDataset(x, y)
        embedding = BasicEmbeddingModel(FEATURES, CLASSES)
        model = eq.EquineGP(embedding, CLASSES, CLASSES, num_random_features=16)
        loss, opt = torch.nn.CrossEntropyLoss(), torch.optim.SGD(model.parameters())
        fit = dict(num_epochs=1, batch_size=32)
        call = functools.partial(model.train_model, data, loss, opt, **fit)
    else:
        model, x, y = quick_gp()
        del vars(model.model)["_input_example"]
        rows, call = 5, functools.partial(model.update_support, x, y, support_size=5)
    model.embedding_model.register_forward_hook(lambda m, i, out: out[:1])
    before = model_state(model)
    message = (
        rf"\(1, 3\) for the {rows} example\(s\) of {name}, not one row per example"
    )
    with pytest.raises(ValueError, match=message):
        call()
    if case != "gp-train_model":
        assert_model_unchanged(model, before)


class _ChannelMeans(torch.nn.Module):
    """A convolution, then the mean of each output channel: shape (4,) for one
    unbatched example. With ``batch``, a 3-D input first gets a batch dimension."""

    def __init__(self, channels: int, batch: bool = False) -> None:
        super().__init__()
        self.conv, self.batch = torch.nn.Conv2d(channels, 4, 3, padding=1), batch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.batch and x.dim() == 3:
            x = x.unsqueeze(0)
        return self.conv(x).mean((-2, -1))


class _RowMean(torch.nn.Linear):
    """The mean over the second-to-last dimension, then the linear layer."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.mean(-2))


def _gp_without_a_reference(make, shape):
    """``(model, x)``: a GP trained on 40 examples of ``shape`` in 2 classes, then
    left with no support and no input example, and those examples."""
    y = torch.arange(40) % 2
    x = torch.randn(40, *shape) + y.view(-1, *[1] * len(shape))
    model, x, _ = quick_gp(make, data=(x, y), emb_out_dim=4, num_classes=2)
    del vars(model.model)["_input_example"]
    assert not model.support
    return model, x


@pytest.mark.parametrize(
    ("make", "shape"),
    [
        (lambda: _ChannelMeans(3), (3, 5, 5)),
        (lambda: _ChannelMeans(3, batch=True), (3, 5, 5)),
        (lambda: _ChannelMeans(1), (1, 5, 5)),
        (lambda: _RowMean(5, 4), (3, 5)),
    ],
    ids=["image", "image-batched-inside", "one-channel", "sequence"],
)
def test_a_gp_without_a_reference_predicts_one_unbatched_example(make, shape) -> None:
    """A trained GP with no support and no input example takes one unbatched example
    of 2 or more dimensions: predict and forward give what they give for it with a
    batch dimension of one."""
    model, x = _gp_without_a_reference(make, shape)
    one, batch = x[0], x[0].unsqueeze(0)
    torch.testing.assert_close(model.predict(one).classes, model.predict(batch).classes)
    torch.testing.assert_close(model(one), model(batch))


@pytest.mark.parametrize("reference", ["gp-support", "gp-input-example", "protonet"])
def test_a_model_with_a_reference_predicts_one_unbatched_example(reference) -> None:
    """A trained model with a support, or a GP with only the input example it trained
    on, takes one unbatched example of fewer dimensions than its examples: predict
    and forward give what they give for it with a batch dimension of one."""
    y = torch.arange(60) % 3
    x = torch.randn(60, 3, 5, 5) + y.view(-1, 1, 1, 1)
    build = quick_protonet if reference == "protonet" else quick_gp
    model, x, y = build(lambda: _ChannelMeans(3), data=(x, y), emb_out_dim=4)
    if reference == "gp-support":
        del vars(model.model)["_input_example"]
        model.update_support(x, y, support_size=5)
    one, batch = x[0], x[:1]
    torch.testing.assert_close(model.predict(one).classes, model.predict(batch).classes)
    torch.testing.assert_close(model(one), model(batch))


def test_a_gp_without_a_reference_checks_x_once_it_has_a_support() -> None:
    """After update_support, a GP with no input example refuses an X whose embedding
    a forward hook pools into one row."""
    model, x = _gp_without_a_reference(lambda: _ChannelMeans(3), (3, 5, 5))
    model.update_support(x, torch.arange(40) % 2, support_size=5)
    model.embedding_model.register_forward_hook(
        lambda m, i, out: out.mean(0, keepdim=True)
    )
    with pytest.raises(ValueError, match=r"for the 5 example\(s\) of X, not one row"):
        model.predict(x[:5])


def test_a_protonet_without_a_support_embeds_one_unbatched_example() -> None:
    """compute_embeddings of a Protonet with no support takes one unbatched example
    of 3 dimensions as one example."""
    embed = eq.EquineProtonet(_ChannelMeans(3), 4).model.compute_embeddings
    x = torch.randn(2, 3, 5, 5)
    torch.testing.assert_close(embed(x[0]), embed(x[:1])[0])
