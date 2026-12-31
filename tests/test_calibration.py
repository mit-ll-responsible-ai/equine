# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""calibrate_temperature of both models: it sets the temperature with the lowest NLL on
the calibration examples, whose labels an EquineGP smooths, or keeps the temperature,
with a warning, when there is none."""

import contextlib
import math
import re
import warnings

import pytest
import torch
from builders import quick_gp, quick_protonet
from conftest import assert_model_unchanged, model_state
from golden_data import CLASSES, FEATURES, overlapping_dataset
from torch.utils.data import TensorDataset

import equine as eq
import equine.utils
from equine.equine import MIN_TEMPERATURE


def _gp(**kwargs):
    """``quick_gp`` trained for 10 epochs."""
    return quick_gp(num_epochs=10, **kwargs)


_BOTH = pytest.mark.parametrize("build", [quick_protonet, _gp], ids=["protonet", "gp"])


def _nll(model, x, y, temperature: float) -> float:
    """What the calibration minimizes, from ``predict`` at ``temperature``, in float64:
    the NLL, which for an EquineGP has a share of 1 / (rows + 2) spread over all classes
    with the logits of the median example."""
    fitted = model.temperature.clone()
    model.temperature.fill_(temperature)
    log_p = model.predict(x).classes.double().log()
    model.temperature.copy_(fitted)
    nll = -log_p[torch.arange(len(y)), y].mean()
    if isinstance(model, eq.EquineGP):
        largest = log_p.amax(1)
        spread = -largest.mean() - (log_p.mean(1) - largest).median()
        nll = nll.lerp(spread, 1 / (len(y) + 2))
    return nll.item()


@_BOTH
@pytest.mark.parametrize("rows", [30, 600])
def test_calibration_finds_the_temperature_with_the_lowest_nll(build, rows) -> None:
    """The NLL of the calibration examples is lower at the fitted temperature than 2%
    above or below it; the model predicts with it, and another order of the examples
    gives the same one, as do copies of them for an EquineProtonet."""
    model, _, _ = build(data=overlapping_dataset(240, seed=0))
    x, y = overlapping_dataset(rows, seed=1)
    before = model.predict(x).classes
    model.calibrate_temperature(x, y)
    fitted = model.temperature.item()
    assert fitted != 1.0
    assert not torch.equal(model.predict(x).classes, before)
    lowest = _nll(model, x, y, fitted)
    assert lowest < min(_nll(model, x, y, fitted * f) for f in (0.98, 1.02))
    order = torch.arange(rows).flip(0).repeat(2 if build is quick_protonet else 1)
    model.calibrate_temperature(x[order], y[order].float())
    assert model.temperature.item() == pytest.approx(fitted, rel=1e-4)


def test_train_model_fits_the_temperature_on_its_calibration_split() -> None:
    model = eq.EquineProtonet(
        torch.nn.Linear(FEATURES, CLASSES), CLASSES, use_temperature=True
    )
    torch.manual_seed(0)
    dataset = TensorDataset(*overlapping_dataset(240, seed=0))
    split = model.train_model(dataset, 5, support_size=10, episode_size=30)
    fitted = model.temperature.clone()
    model.calibrate_temperature(split["calib_x"], split["calib_y"])
    assert fitted.item() != 1.0
    assert torch.equal(model.temperature, fitted)


@pytest.mark.parametrize(
    "build, labels, predicts",
    [
        (
            quick_protonet,
            "predicted",
            "classifies every calibration example correctly, ",
        ),
        (quick_protonet, "wrong", "classifies every calibration example correctly, "),
        (_gp, "wrong", ""),
    ],
    ids=["protonet-predicted", "protonet-wrong", "gp-wrong"],
)
def test_calibration_without_a_best_temperature_keeps_it_and_warns(
    build, labels, predicts
) -> None:
    """With the labels an EquineProtonet predicts, a lower temperature is always better,
    and with labels a model finds the least likely, a higher one: the model stays as it
    was."""
    model, x, _ = build()
    p = model.predict(x).classes
    y = p.argmax(1) if labels == "predicted" else p.argmin(1)
    before = model_state(model)
    predicts += "or predicts them" if predicts else "predicts the calibration examples"
    message = (
        f"The temperature stays at 1: the model {predicts} so badly that the best "
        "temperature makes the "
        "class probabilities nearly equal, which a far too large value can cause when "
        "there are few examples. To fit one, call calibrate_temperature with more "
        "examples, not used for training."
    )
    with pytest.warns(UserWarning, match=f"^{re.escape(message)}$") as caught:
        model.calibrate_temperature(x, y)
    assert [w.filename for w in caught] == [__file__]
    assert_model_unchanged(model, before)


@pytest.mark.parametrize("rows", [1, 9, 120])
def test_an_equine_gp_that_classifies_every_example_correctly_is_calibrated(
    rows,
) -> None:
    """What the calibration minimizes is lower at the fitted temperature than 2% above
    or below it."""
    model, x, _ = _gp()
    x = x[:rows]
    y = model.predict(x).classes.argmax(1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.calibrate_temperature(x, y)
    fitted = model.temperature.item()
    lowest = _nll(model, x, y, fitted)
    assert lowest < min(_nll(model, x, y, fitted * f) for f in (0.98, 1.02))


@pytest.mark.parametrize("rows, wrong", [(6, 0), (12, 1), (600, 60)])
def test_smoothed_labels_are_those_of_cross_entropy(rows, wrong) -> None:
    """With rows of the same logits in another order, the temperature is where torch's
    cross_entropy with that label_smoothing is lowest."""
    y = torch.arange(rows) % 3
    logits = torch.tensor([[4.0, 1.0, 0.0], [0.0, 4.0, 1.0], [1.0, 0.0, 4.0]])[y]
    y[:wrong] = (y[:wrong] + 1) % 3
    best = equine.utils._best_temperature(logits, y, 1e38, 1.0, smoothed=True)
    grid = torch.linspace(-0.1, 0.1, 201, dtype=torch.float64).exp() * best
    nll = [
        torch.nn.functional.cross_entropy(
            logits.double() / t, y, label_smoothing=1 / (rows + 2)
        )
        for t in grid
    ]
    assert int(torch.stack(nll).argmin()) == 100


def _shifted(rows: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``rows`` examples of 5 overlapping classes with 7 features, and their labels."""
    y = torch.arange(rows) % 5
    x = torch.randn(rows, 7, generator=torch.Generator().manual_seed(seed))
    return x + 2 * torch.nn.functional.one_hot(y, 7), y


@pytest.mark.parametrize("value", [1e2, 1e3, 1e4, 1e5, 1e7, 1e9, 1e12])
def test_an_example_with_a_far_too_large_value_is_left_out_of_the_fit(value) -> None:
    """One such value in one of 200 calibration examples: the temperature is the one
    that the other 199 give, with a warning, or, where the example still counts,
    within 20% of it."""
    model = eq.EquineProtonet(torch.nn.Identity(), 7, use_temperature=True)
    model.update_support(*_shifted(500, 0), calib_frac=0.2)
    left_out = 0
    for row in range(5):
        calib_x, calib_y = _shifted(200, 1)
        others = torch.arange(200) != row
        model.calibrate_temperature(calib_x[others], calib_y[others])
        expected = model.temperature.item()
        calib_x[row, 0] = value
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.calibrate_temperature(calib_x, calib_y)
        if caught:
            assert model.temperature.item() == expected
            message = (
                f"1 of 200 calibration examples (the first in row {row}) are left out of "
                "the temperature's fit: the model prefers another class to their label "
                "by more than 10 times the median range of its logits. Check them for "
                "far too large values."
            )
            assert [str(w.message) for w in caught] == [message]
            assert caught[0].filename == __file__
            left_out += 1
        else:
            assert model.temperature.item() == pytest.approx(expected, rel=0.2)
    assert left_out > 0


@pytest.mark.parametrize(
    "smoothed, wrong, predicts",
    [
        (False, 0, "classifies every other calibration example correctly, or"),
        (True, 1, "predicts the other calibration examples so badly"),
    ],
)
def test_calibration_without_a_fit_for_the_other_examples_keeps_the_temperature(
    smoothed, wrong, predicts
) -> None:
    """With one example left out and every other one classified correctly, or wrongly
    with smoothed labels, the temperature stays, with two warnings."""
    model, _, _ = quick_protonet()
    y = torch.arange(200) % 3
    logits = 5.0 * torch.nn.functional.one_hot((y + wrong) % 3, 3)
    logits[0] = torch.tensor([0.0, 1e6, 0.0])
    with pytest.warns(UserWarning) as caught:
        assert not equine.utils._fit_temperature(model, logits, y, smoothed)
    assert model.temperature.item() == 1.0
    first, second = (str(w.message) for w in caught)
    assert first.startswith(
        "1 of 200 calibration examples (the first in row 0) are left"
    )
    assert predicts in second


@pytest.mark.parametrize("scale", [0.01, 1.0, 100.0])
@pytest.mark.parametrize("classes, errors, gap", [(100, 0.1, 40), (2, 0.002, 20)])
def test_the_errors_of_an_overconfident_model_are_fitted(
    classes, errors, gap, scale
) -> None:
    """A model that separates the classes by 6 and prefers a wrong one by ``gap`` for a
    share ``errors`` of 5,000 examples: none is left out, whatever the logits' scale."""
    y = torch.arange(5000) % classes
    generator = torch.Generator().manual_seed(0)
    wrong = torch.rand(5000, generator=generator) < errors
    favored = torch.nn.functional.one_hot((y + wrong) % classes, classes)
    logits = torch.randn(5000, classes, generator=generator)
    logits += favored * torch.where(wrong, gap, 6)[:, None]
    assert wrong.any()
    assert equine.utils._fitted_examples(scale * logits, y).all()


@pytest.mark.parametrize("rows, far", [(30, 1), (30, 2), (200, 2), (200, 3)])
def test_at_most_one_percent_of_the_examples_is_left_out(rows, far) -> None:
    """Or one; with more, the fit counts them and gives no temperature here."""
    model, _, _ = quick_protonet()
    y = torch.arange(rows) % 5
    logits = 5.0 * torch.nn.functional.one_hot((y + (y == 4)) % 5, 5)
    logits[:far] = 1e9 * torch.nn.functional.one_hot((y[:far] + 1) % 5, 5)
    left_out = far <= max(1, rows // 100)
    with pytest.warns(UserWarning) as caught:
        assert equine.utils._fit_temperature(model, logits, y) == left_out
    effect = "are left out of" if left_out else "are too many to leave out"
    assert effect in str(caught[0].message)
    assert len(caught) == (1 if left_out else 2)
    assert not any("other calibration" in str(warning.message) for warning in caught)


@pytest.mark.parametrize("smoothed", [False, True])
def test_far_examples_that_are_too_many_to_leave_out_come_with_a_warning(
    smoothed,
) -> None:
    """3 of 200 are more than 1%: the temperature is the best one for all 200."""
    model, _, _ = quick_protonet()
    y = torch.arange(200) % 5
    logits = 5.0 * torch.nn.functional.one_hot((y + (y == 4)) % 5, 5)
    logits[1:4] = 60.0 * torch.nn.functional.one_hot((y[1:4] + 1) % 5, 5)
    with pytest.warns(UserWarning) as caught:
        assert equine.utils._fit_temperature(model, logits, y, smoothed)
    best = equine.utils._best_temperature(logits, y, 1e38, 1.0, smoothed)
    assert model.temperature.item() == pytest.approx(best)
    (warning,) = caught
    assert str(warning.message).startswith(
        "3 of 200 calibration examples (the first in row 1) are too many to leave out, "
        "and may decide the temperature: "
    )


def test_no_example_is_left_out_when_most_have_equal_logits() -> None:
    logits = torch.zeros(5, 3)
    logits[0, 1] = 1.0
    y = torch.zeros(5, dtype=torch.int64)
    assert equine.utils._fitted_examples(logits, y).all()


@pytest.mark.parametrize("excess", [0.04, 0.06])
def test_a_fit_that_leaves_the_probabilities_nearly_equal_is_not_used(excess) -> None:
    """At the best temperature, 1, half of the examples get the probabilities
    (1 + excess) / 2 and (1 - excess) / 2: raising the temperature to it from 0.5 is
    used above 5%."""
    model, _, _ = quick_protonet()
    model.temperature.fill_(0.5)
    right = round(1000 * (1 + excess) / 2)
    logits = torch.tensor([math.log((1 + excess) / (1 - excess)), 0.0]).expand(1000, 2)
    y = (torch.arange(1000) >= right).long()
    used = excess > 0.05
    with contextlib.nullcontext() if used else pytest.warns(UserWarning):
        assert equine.utils._fit_temperature(model, logits, y) == used
    assert model.temperature.item() == pytest.approx(1.0 if used else 0.5, rel=1e-4)


def test_the_bad_example_itself_does_not_count_as_a_large_probability() -> None:
    """Among 200 examples of 100 classes, one with a logit of 3,000 for a wrong class
    makes the best temperature about 700, where only its own largest probability is
    far from 0.01: ``_best_temperature`` gives none."""
    y = torch.arange(200) % 100
    logits = 2 * torch.randn(200, 100, generator=torch.Generator().manual_seed(0))
    logits += 6 * torch.nn.functional.one_hot(y, 100)
    assert equine.utils._best_temperature(logits, y, 1e38, 1.0) is not None
    logits[0] = 3000 * torch.nn.functional.one_hot(torch.tensor(1), 100)
    assert equine.utils._best_temperature(logits, y, 1e38, 1.0) is None


def test_a_lower_temperature_is_used_even_if_the_probabilities_stay_nearly_equal() -> (
    None
):
    """Logits of 1e-6 and 0 have their lowest NLL far below the lowest temperature,
    which leaves the probabilities within 5% of equal, but less so than 1 does."""
    model, _, _ = quick_protonet()
    y = (torch.arange(100) >= 90).long()
    assert equine.utils._fit_temperature(
        model, torch.tensor([1e-6, 0.0]).expand(100, 2), y
    )
    assert model.temperature.item() == pytest.approx(MIN_TEMPERATURE)


@pytest.mark.parametrize("init_temperature", [1.0, 2.0])
def test_training_an_equine_gp_again_restarts_its_temperature(
    tmp_path, init_temperature
) -> None:
    """train_model sets the temperature of a calibrated EquineGP, saved and loaded, to
    init_temperature."""
    data = overlapping_dataset(240, seed=0)
    model, x, y = quick_gp(data=data, seed=1, init_temperature=init_temperature)
    model.calibrate_temperature(x, y)
    model.save(tmp_path / "m.eq")
    model = eq.load_equine_model(tmp_path / "m.eq")
    assert model.temperature.item() != init_temperature
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    model.train_model(TensorDataset(x, y), torch.nn.CrossEntropyLoss(), opt, 1)
    assert model.temperature.item() == init_temperature
    assert model.temperature.dtype == torch.float32


@pytest.mark.parametrize("value", [math.nan, 5e-4, 1e300, 1], ids=str)
def test_an_equine_gp_refuses_to_train_from_a_bad_init_temperature(value) -> None:
    """train_model refuses it before anything changes, naming it."""
    model, x, y = quick_gp()
    before = model_state(model)
    model.init_temperature = value
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    with pytest.raises(ValueError, match=r"^model\.init_temperature must be a float"):
        model.train_model(TensorDataset(x, y), torch.nn.CrossEntropyLoss(), opt, 1)
    assert_model_unchanged(model, before)


@pytest.mark.parametrize("build", [quick_protonet, quick_gp], ids=["protonet", "gp"])
def test_an_init_temperature_the_models_dtype_lacks_is_refused_first(build) -> None:
    """With a float64 default dtype, train_model of a float32 model refuses an
    init_temperature of 1e300 before anything changes."""
    options = {"use_temperature": True} if build is quick_protonet else {}
    model, x, y = build(**options)
    before = model_state(model)
    model.init_temperature = 1e300
    data = TensorDataset(x, y)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    call = {
        quick_protonet: (data, 5),
        quick_gp: (data, torch.nn.CrossEntropyLoss(), opt, 1),
    }
    torch.set_default_dtype(torch.float64)
    try:
        with pytest.raises(ValueError, match=r"finite value of torch\.float32"):
            model.train_model(*call[build])
    finally:
        torch.set_default_dtype(torch.float32)
    assert_model_unchanged(model, before)


@_BOTH
@pytest.mark.parametrize("requires_grad", [False, True])
def test_a_temperature_that_is_a_parameter_is_calibrated(build, requires_grad) -> None:
    """Calibration and training write into the same Parameter, which gets the
    temperature that a plain one gets."""
    data = overlapping_dataset(240, seed=0)
    model, x, y = build(data=data)
    model.calibrate_temperature(x, y)
    fitted = model.temperature.item()
    del model.temperature
    parameter = torch.nn.Parameter(torch.ones(1), requires_grad=requires_grad)
    model.temperature = parameter
    model.calibrate_temperature(x, y)
    assert model.temperature is parameter
    assert parameter.requires_grad == requires_grad
    assert parameter.item() == fitted
    if isinstance(model, eq.EquineGP):
        opt = torch.optim.SGD(model.embedding_model.parameters(), lr=0.05)
        model.train_model(TensorDataset(x, y), torch.nn.CrossEntropyLoss(), opt, 1)
        assert model.temperature is parameter
        assert parameter.item() == 1.0


@pytest.mark.parametrize("smoothed, rel", [(False, 1e-6), (True, 0.01)])
def test_a_far_example_that_is_classified_correctly_does_not_move_the_fit(
    smoothed, rel
) -> None:
    """Its NLL is 0 at every temperature near the best one; smoothed labels take the
    logits of the median example for the other classes."""
    model, _, _ = quick_protonet(data=overlapping_dataset(240, seed=0))
    x, y = overlapping_dataset(300, seed=1)
    far = x[:1] * 1e16
    label = model.predict(far).classes.argmax(1)
    fitted = []
    for calib_x, calib_y in [(x, y), (torch.cat([x, far]), torch.cat([y, label]))]:
        logits = -model.model(calib_x)[1]
        best = equine.utils._best_temperature(logits, calib_y, 1e38, 1.0, smoothed)
        fitted.append(best)
    assert fitted[1] == pytest.approx(fitted[0], rel=rel)


@_BOTH
def test_calibration_embeds_each_example_once(build) -> None:
    model, _, _ = build(data=overlapping_dataset(240, seed=0))
    x, y = overlapping_dataset(600, seed=1)
    rows = []
    model.embedding_model.register_forward_hook(lambda m, i, out: rows.append(len(out)))
    model.calibrate_temperature(x, y)
    assert sum(rows) == 600


@_BOTH
@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16, torch.float16])
def test_calibration_in_other_dtypes(build, dtype) -> None:
    """A model cast after training fits about the temperature it fits in float32."""
    model, _, _ = build(data=overlapping_dataset(240, seed=0))
    x, y = overlapping_dataset(300, seed=1)
    model.calibrate_temperature(x, y)
    fitted = model.temperature.item()
    model.temperature.fill_(1.0)
    model.to(dtype)
    model.calibrate_temperature(x.to(dtype), y)
    assert model.temperature.item() == pytest.approx(fitted, rel=0.05)


@_BOTH
def test_calibration_refuses_input_it_cannot_use(build) -> None:
    """No examples, another number of labels, labels that are not 1-D or not whole
    numbers, a label the model does not know, a NaN, values that overflow and, by an
    EquineGP, examples that are single numbers are refused with a message about it,
    and the model stays as it was."""
    model, x, y = build()
    nan = x.clone()
    nan[0, 0] = float("nan")
    if build is _gp:
        unknown = r"^calib_y must be class indices from 0 to 2, got 5\.$"
        overflow = (
            "^The logits of calib_x hold NaN or infinite values: pass calib_x without "
            r"NaN or infinite values, scaled to a smaller range\.$"
        )
    else:
        unknown = r"^Labels \[5\.0, 6\.0, 7\.0\] are not among the class labels"
        overflow = "Pass calib_x and the support without NaN or infinite values, or "
    refused = [
        (x[:0], y[:0], "^calib_x holds no examples; give at least one and its label"),
        (x, y[:-1], r"calib_y 119 label\(s\); give one label per row\.$"),
        (x, y[:, None], r"^calib_y must be 1-D, got shape \(120, 1\)\.$"),
        (x, y + 5, unknown),
        (x, y + 0.5, r"^calib_y must be whole numbers, got 0\.5\.$"),
        (nan, y, overflow),
        (x * 1e38, y, overflow),
    ]
    if build is _gp:
        refused.append((x[:, 0], y, "^calib_x must have a row dimension and at least"))
    # The first prediction fills the GP's cached covariance.
    model.predict(x)
    before = model_state(model)
    for calib_x, calib_y, message in refused:
        with warnings.catch_warnings(), pytest.raises(ValueError, match=message):
            warnings.simplefilter("error")
            model.calibrate_temperature(calib_x, calib_y)
        assert_model_unchanged(model, before)


@_BOTH
def test_a_model_loaded_under_inference_mode_calibrates(build, tmp_path) -> None:
    """Outside and inside inference mode, to the temperature the saved model fits,
    which can then be changed in place."""
    model, x, y = build(data=overlapping_dataset(240, seed=0))
    model.save(str(tmp_path / "m.eq"))
    model.calibrate_temperature(x, y)
    for inside in (False, True):
        with torch.inference_mode():
            loaded = eq.load_equine_model(str(tmp_path / "m.eq"))
        with torch.inference_mode(inside):
            loaded.calibrate_temperature(x, y)
        assert loaded.temperature.item() == model.temperature.item() != 1.0
        loaded.temperature.fill_(1.0)


def test_every_equine_model_declares_calibrate_temperature() -> None:
    assert "calibrate_temperature" in eq.Equine.__abstractmethods__
