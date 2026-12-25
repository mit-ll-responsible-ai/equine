# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""calibrate_temperature of both models: it sets the temperature with the lowest NLL on
the calibration examples, or keeps the temperature, with a warning, when there is
none."""

import re
import warnings

import pytest
import torch
from builders import quick_gp, quick_protonet
from conftest import assert_model_unchanged, model_state
from golden_data import CLASSES, FEATURES, overlapping_dataset
from torch.utils.data import TensorDataset

import equine as eq


def _gp(**kwargs):
    """``quick_gp`` trained for 10 epochs."""
    return quick_gp(num_epochs=10, **kwargs)


_BOTH = pytest.mark.parametrize("build", [quick_protonet, _gp], ids=["protonet", "gp"])


def _nll(model, x, y, temperature: float) -> float:
    """The NLL of ``predict`` at ``temperature``, in float64."""
    fitted = model.temperature.clone()
    model.temperature.fill_(temperature)
    p = model.predict(x).classes.double()
    model.temperature.copy_(fitted)
    return -p[torch.arange(len(y)), y].log().mean().item()


@_BOTH
@pytest.mark.parametrize("rows", [30, 600])
def test_calibration_finds_the_temperature_with_the_lowest_nll(build, rows) -> None:
    """The NLL of the calibration examples is lower at the fitted temperature than 2%
    above or below it; the model predicts with it, and other orders and copies of the
    examples give the same one."""
    model, _, _ = build(data=overlapping_dataset(240, seed=0))
    x, y = overlapping_dataset(rows, seed=1)
    before = model.predict(x).classes
    model.calibrate_temperature(x, y)
    fitted = model.temperature.item()
    assert fitted != 1.0
    assert not torch.equal(model.predict(x).classes, before)
    lowest = _nll(model, x, y, fitted)
    assert lowest < min(_nll(model, x, y, fitted * f) for f in (0.98, 1.02))
    order = torch.arange(rows).flip(0).repeat(2)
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


@_BOTH
@pytest.mark.parametrize("labels", ["predicted", "wrong"])
def test_calibration_without_a_best_temperature_keeps_it_and_warns(
    build, labels
) -> None:
    """With the labels the model predicts, a lower temperature is always better, and
    with labels it finds the least likely, a higher one: the model stays as it was."""
    model, x, _ = build()
    p = model.predict(x).classes
    y = p.argmax(1) if labels == "predicted" else p.argmin(1)
    before = model_state(model)
    message = (
        "The temperature stays at 1: no temperature gives the calibration examples the "
        "lowest NLL, because the model classifies all of them correctly, or no better "
        "than by guessing. To fit one, call calibrate_temperature with more examples, "
        "not used for training."
    )
    with pytest.warns(UserWarning, match=f"^{re.escape(message)}$") as caught:
        model.calibrate_temperature(x, y)
    assert [w.filename for w in caught] == [__file__]
    assert_model_unchanged(model, before)


def test_a_far_example_that_is_classified_correctly_does_not_move_the_fit() -> None:
    """Its NLL is 0 at every temperature near the best one."""
    model, _, _ = quick_protonet(data=overlapping_dataset(240, seed=0))
    x, y = overlapping_dataset(300, seed=1)
    model.calibrate_temperature(x, y)
    fitted = model.temperature.item()
    far = x[:1] * 1e16
    label = model.predict(far).classes.argmax(1)
    model.temperature.fill_(1.0)
    model.calibrate_temperature(torch.cat([x, far]), torch.cat([y, label]))
    assert model.temperature.item() == pytest.approx(fitted, rel=1e-6)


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
