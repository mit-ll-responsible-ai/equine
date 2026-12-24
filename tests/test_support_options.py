# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""EquineProtonet's pred_cov_type and ood_cov_type: prediction, OOD scores and
save/load (UNIT accepts one-example classes); the loader's checks of cov_reg_type;
an explicit calibration set for update_support; and pooled outlier-score KDEs for
sparse classes (min_kde_samples)."""

import pickle

import pytest
import torch
from builders import quick_protonet
from conftest import (
    BasicEmbeddingModel,
    assert_model_unchanged,
    assert_valid_prediction,
    model_state,
)
from golden_data import CLASSES, FEATURES, golden_dtype, separable_dataset
from torch.utils.data import TensorDataset

import equine as eq
from equine import CovType, _model_file


def _identity_embedding():
    """A registered identity embedding, its class defined anew on each call."""

    @eq.embedding_architecture("equine.tests.support_options_identity")
    class IdentityEmbedding(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    return IdentityEmbedding()


def _heads(trained, x, y, option):
    """Heads on ``trained``'s embedding, one per covariance type for ``option``,
    given the same support."""
    heads = {}
    for cov in (CovType.DIAGONAL, CovType.UNIT):
        torch.manual_seed(0)
        heads[cov] = eq.EquineProtonet(
            trained.embedding_model, CLASSES, **{option: cov}
        )
        heads[cov].update_support(x, y, calib_frac=0.2)
        heads[cov].eval()
    return heads


def test_a_default_model_saves_neither_covariance_type(tmp_path) -> None:
    model, _, _ = quick_protonet()
    path = str(tmp_path / "m.eq")
    model.save(path)
    settings = _model_file.read(path)["settings"]
    assert "pred_cov_type" not in settings
    assert "ood_cov_type" not in settings
    assert "cov_reg_type" not in settings


def test_unit_covariance_changes_predictions() -> None:
    trained, x, y = quick_protonet()
    heads = _heads(trained, x, y, "pred_cov_type")
    diag, unit = (
        heads[CovType.DIAGONAL].model.covariance,
        heads[CovType.UNIT].model.covariance,
    )
    assert unit.shape == diag.shape
    assert torch.all(unit == unit.flatten()[0])
    assert not torch.all(diag == diag.flatten()[0])
    probs = {cov: head.predict(x).classes for cov, head in heads.items()}
    assert not torch.allclose(probs[CovType.DIAGONAL], probs[CovType.UNIT], atol=1e-4)


def test_ood_covariance_type_sets_the_global_moments() -> None:
    trained, x, y = quick_protonet()
    heads = _heads(trained, x, y, "ood_cov_type")
    diag, unit = (
        heads[CovType.DIAGONAL].model.global_covariance,
        heads[CovType.UNIT].model.global_covariance,
    )
    assert torch.all(unit == unit.flatten()[0])
    assert not torch.all(diag == diag.flatten()[0])
    scores = {cov: head.predict(x).ood_scores for cov, head in heads.items()}
    assert not torch.allclose(scores[CovType.DIAGONAL], scores[CovType.UNIT])


def test_a_pickle_without_covariance_types_restores_the_defaults() -> None:
    model, x, y = quick_protonet()
    del model.model.__dict__["pred_cov_type"], model.model.__dict__["ood_cov_type"]
    restored = pickle.loads(pickle.dumps(model))
    assert restored.pred_cov_type == CovType.DIAGONAL
    assert restored.ood_cov_type == CovType.DIAGONAL
    restored.update_support(x, y, calib_frac=0.2)


@pytest.mark.parametrize("key", ["cov_type", "pred_cov_type", "ood_cov_type"])
def test_load_refuses_a_covariance_type_and_says_how_to_repair(tmp_path, key) -> None:
    model, _, _ = quick_protonet()
    path = str(tmp_path / "m.eq")
    model.save(path)
    saved = _model_file.read(path)
    saved["settings"][key] = "spherical"
    _model_file.write(path, saved)
    with pytest.raises(
        ValueError,
        match=rf"settings\['{key}'\] .* is not one of .* Save the model again",
    ):
        eq.load_equine_model(path)
    model.save(path)
    assert isinstance(eq.load_equine_model(path), eq.EquineProtonet)


def _file_cov_reg_type_message(problem: str) -> str:
    return (
        f"Model file's settings['cov_reg_type'] {problem}; the file was not written "
        "by save() or was changed after. Save the model again, or upgrade the "
        "original file again with `python -m equine.upgrade`."
    )


_FILE_SHARED_WITH_UNIT = _file_cov_reg_type_message(
    "is 'shared', which pools DIAGONAL or FULL covariances, and cov_type and "
    "pred_cov_type are CovType.UNIT"
)


@pytest.mark.parametrize(
    "changes, message",
    [
        pytest.param(
            {"cov_reg_type": "typo"},
            _file_cov_reg_type_message(
                "must be one of ['epsilon', 'shared']; got 'typo'"
            ),
            id="unknown",
        ),
        pytest.param(
            {"cov_reg_type": 5},
            _file_cov_reg_type_message(
                "must be one of ['epsilon', 'shared']; got a int"
            ),
            id="int",
        ),
        pytest.param(
            {"cov_reg_type": "typo", "cov_type": "unit", "pred_cov_type": "unit"},
            _file_cov_reg_type_message(
                "must be one of ['epsilon', 'shared']; got 'typo'"
            ),
            id="unknown-unit-both",
        ),
        pytest.param(
            {"cov_type": "unit", "pred_cov_type": "unit"},
            _FILE_SHARED_WITH_UNIT,
            id="shared-unit-both",
        ),
    ],
)
def test_load_refuses_a_cov_reg_type_and_says_how_to_repair(
    tmp_path, changes, message
) -> None:
    """A shared model's file edited to hold an unknown ``cov_reg_type``, or UNIT
    for both covariance types, is refused and left as it was; saving the model
    again gives a file that loads as shared."""
    model, x, _ = quick_protonet(cov_type=CovType.DIAGONAL, cov_reg_type="shared")
    path = tmp_path / "m.eq"
    model.save(str(path))
    saved = _model_file.read(str(path))
    assert saved["settings"]["cov_reg_type"] == "shared"
    saved["settings"].update(changes)
    _model_file.write(str(path), saved)
    edited = path.read_bytes()
    for loader in (eq.EquineProtonet.load, eq.load_equine_model):
        with pytest.raises(ValueError) as err:
            loader(str(path))
        assert str(err.value) == message
    assert path.read_bytes() == edited

    model.save(str(path))
    loaded = eq.load_equine_model(str(path))
    assert loaded.model.cov_reg_type == "shared"
    out, reloaded = model.predict(x), loaded.predict(x)
    assert torch.equal(reloaded.classes, out.classes)
    assert torch.equal(reloaded.ood_scores, out.ood_scores)


def test_a_full_file_without_a_cov_reg_type_keeps_its_epsilon_fit(tmp_path) -> None:
    """A file with a FULL ``pred_cov_type`` and no ``cov_reg_type`` loads with
    ``"epsilon"`` and predicts as the ``"epsilon"`` model that wrote it."""
    full = CovType.FULL
    model, x, _ = quick_protonet(pred_cov_type=full, cov_reg_type="epsilon")
    path = str(tmp_path / "m.eq")
    model.save(path)
    saved = _model_file.read(path)
    del saved["settings"]["cov_reg_type"]
    _model_file.write(path, saved)
    loaded = eq.load_equine_model(path)
    assert loaded.cov_reg_type == "epsilon"
    out, reloaded = model.predict(x), loaded.predict(x)
    assert torch.equal(reloaded.classes, out.classes)
    assert torch.equal(reloaded.ood_scores, out.ood_scores)


def _calibration_rows():
    """Rows 0-9, 40-49 and 80-89 of ``separable_dataset``: ten of each class."""
    return torch.cat([torch.arange(0, 10), torch.arange(40, 50), torch.arange(80, 90)])


def test_explicit_calibration_set_keeps_all_support() -> None:
    model, x, y = quick_protonet()
    rows = _calibration_rows()
    model.update_support(x, y, calib_x=x[rows], calib_y=y[rows])
    assert len(model.get_support()[0]) == 40
    out = model.predict(x[:30])
    assert torch.all(torch.isfinite(out.ood_scores))


def test_calib_x_without_calib_y_raises() -> None:
    model, x, y = quick_protonet()
    with pytest.raises(ValueError, match="Give both calib_x and calib_y, or neither"):
        model.update_support(x, y, calib_frac=0.2, calib_x=x[:5])


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda cx, cy: (cx, cy + 0.5), "calib_y must be whole numbers"),
        (lambda cx, cy: (cx, cy[:, None]), "calib_y must be 1-D"),
        (
            lambda cx, cy: (cx, torch.where(cy == 2, 7.0, cy)),
            "calib_y holds label 7(\\.0)?, which support_y does not",
        ),
        (
            lambda cx, cy: (cx[:-1], cy),
            r"calib_x has 29 row\(s\) and calib_y 30 label\(s\)",
        ),
        (
            lambda cx, cy: (cx[:, :-1], cy),
            r"calib_x's rows have shape \(5,\) and support_x's \(6,\)",
        ),
    ],
)
def test_a_calibration_set_unlike_the_support_is_refused(change, message) -> None:
    model, x, y = quick_protonet()
    rows = _calibration_rows()
    calib_x, calib_y = change(x[rows], y[rows])
    before = model.outlier_score_kde
    with pytest.raises(ValueError, match=message):
        model.update_support(x, y, calib_x=calib_x, calib_y=calib_y)
    assert model.outlier_score_kde is before


def test_an_explicit_calibration_set_with_a_sparse_class_is_refused() -> None:
    model, x, y = quick_protonet()
    calib_x = torch.cat([x[0:1], x[40:45], x[80:85]])
    calib_y = torch.cat([y[0:1], y[40:45], y[80:85]])
    before = model.outlier_score_kde
    with pytest.raises(
        ValueError,
        match=r"Class 0(\.0)? has 1 calibration example\(s\) in calib_y; it needs at "
        "least 2",
    ):
        model.update_support(x, y, calib_x=calib_x, calib_y=calib_y)
    assert model.outlier_score_kde is before


def _unheld(label, dtype):
    return (
        f"Class {label} has 0 calibration example(s) in calib_y; it needs at least 2. "
        f"The dtype {dtype} holds no {label}; pass int64 labels."
    )


@pytest.mark.parametrize(
    ("default", "support_y", "calib_y", "message"),
    [
        (
            torch.float32,
            torch.tensor([2048, 2048, 2049, 2049]),
            torch.full((4,), 2048, dtype=torch.float16),
            _unheld(2049, "float16"),
        ),
        (
            torch.float32,
            torch.tensor([2**24, 2**24, 2**24 + 1, 2**24 + 1]),
            torch.full((4,), 2**24, dtype=torch.float32),
            _unheld(2**24 + 1, "float32"),
        ),
        (
            torch.float32,
            torch.tensor([256, 256, 257, 257]),
            torch.full((4,), 256, dtype=torch.bfloat16),
            _unheld(257, "bfloat16"),
        ),
        (
            torch.float32,
            torch.tensor([0, 0, 65536, 65536]),
            torch.zeros(4, dtype=torch.int16),
            _unheld(65536, "int16"),
        ),
        (
            torch.float32,
            torch.tensor([0, 0, 256, 256]),
            torch.zeros(4, dtype=torch.uint8),
            _unheld(256, "uint8"),
        ),
        (
            torch.float32,
            torch.tensor([0, 0, 2**32, 2**32]),
            torch.zeros(4, dtype=torch.int32),
            _unheld(2**32, "int32"),
        ),
        (
            torch.float32,
            torch.tensor([2**24, 2**24, 2**24 + 1, 2**24 + 1], dtype=torch.float64),
            torch.full((4,), 2**24 + 1),
            "Class 16777216 has 0 calibration example(s) in calib_y; it needs at "
            "least 2.",
        ),
        (
            torch.bfloat16,
            torch.tensor([256, 256, 257, 257], dtype=torch.float64),
            torch.full((4,), 257),
            "Class 256 has 0 calibration example(s) in calib_y; it needs at least 2.",
        ),
    ],
)
def test_a_calibration_count_takes_only_rows_equal_to_each_label(
    default, support_y, calib_y, message
) -> None:
    """A class that ``calib_y``'s dtype cannot hold, or that the default dtype rounds
    onto its neighbour when an int64 ``calib_y`` meets float labels, has no
    calibration examples; the refusal adds a hint when int64 holds the class and
    ``calib_y``'s dtype does not."""
    model = eq.EquineProtonet(torch.nn.Identity(), emb_out_dim=1)
    before = model_state(model)
    with pytest.raises(ValueError) as refusal, golden_dtype(default):
        model.update_support(
            torch.tensor([[0.0], [1.0], [10.0], [11.0]]),
            support_y,
            calib_x=torch.tensor([[0.2], [0.9], [10.2], [10.9]]),
            calib_y=calib_y,
        )
    assert str(refusal.value) == message
    assert_model_unchanged(model, before)


def test_a_class_its_calib_y_dtype_cannot_hold_shares_the_pooled_kde() -> None:
    """With ``min_kde_samples``, class 2049, which a float16 ``calib_y`` cannot hold,
    has no calibration examples and shares the KDE of all 7."""
    model = eq.EquineProtonet(torch.nn.Identity(), emb_out_dim=1, min_kde_samples=2)
    model.update_support(
        torch.tensor([[0.0], [1.0], [10.0], [11.0], [20.0], [21.0]]),
        torch.tensor([0, 0, 2048, 2048, 2049, 2049]),
        calib_x=torch.tensor([[0.2], [0.9], [0.5], [0.7], [10.2], [10.9], [10.5]]),
        calib_y=torch.tensor([0, 0, 0, 0, 2048, 2048, 2048]).half(),
    )
    assert [kde.n for kde in model.outlier_score_kde.values()] == [4, 3, 7]


@pytest.mark.parametrize(
    "support_rows, explicit, message",
    [
        (
            range(0, 82),
            False,
            r"Class 2(\.0)? has 0 calibration example\(s\) after the calib_frac split; "
            "it needs at least 2",
        ),
        (
            range(39, 120),
            True,
            r"Class 0(\.0)? has 1 support example\(s\) in support_y; it needs at least 2",
        ),
    ],
)
def test_a_class_with_too_few_examples_is_refused_naming_where(
    support_rows, explicit, message
) -> None:
    model, x, y = quick_protonet()
    rows = torch.tensor(list(support_rows))
    calibration = _calibration_rows()
    keywords = (
        {"calib_x": x[calibration], "calib_y": y[calibration]}
        if explicit
        else {"calib_frac": 0.2}
    )
    with pytest.raises(ValueError, match=message):
        model.update_support(x[rows], y[rows], **keywords)


def test_min_kde_samples_pools_sparse_and_degenerate_classes() -> None:
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, min_kde_samples=3
    )
    # class 0 has one calibration example, class 1 two identical ones, class 2 five
    calib_x = torch.cat([x[0:1], x[40:42], x[80:85]])
    calib_y = torch.cat([y[0:1], y[40:42], y[80:85]])
    calib_x[2] = calib_x[1]
    model.update_support(x, y, calib_x=calib_x, calib_y=calib_y)
    kde = model.outlier_score_kde
    assert kde[0] is kde[1] and kde[2] is not kde[0]
    out = model.predict(x[:30])
    assert torch.all((out.ood_scores >= 0) & (out.ood_scores <= 1))


@pytest.mark.parametrize("value", [0, -1, True])
def test_min_kde_samples_not_a_positive_int_raises(value) -> None:
    with pytest.raises(ValueError, match="min_kde_samples must be a positive integer"):
        eq.EquineProtonet(torch.nn.Identity(), emb_out_dim=4, min_kde_samples=value)


def test_min_kde_samples_pools_in_train_model() -> None:
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    keep = torch.cat([torch.arange(0, 80), torch.arange(80, 88)])
    # class 2 has 8 examples: under 2 after the calibration split
    x, y = x[keep], y[keep]
    kwargs = dict(
        num_episodes=20, way=3, support_size=5, episode_size=15, calib_frac=0.1
    )
    strict = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    with pytest.raises(ValueError, match="calibration"):
        strict.train_model(TensorDataset(x, y), **kwargs)
    pooled = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, min_kde_samples=4
    )
    pooled.train_model(TensorDataset(x, y), **kwargs)
    kde = pooled.outlier_score_kde
    # classes 0 and 1 keep their own KDE; class 2 shares one fitted on every example
    assert kde[0] is not kde[1] and kde[2].n >= kde[0].n + kde[1].n
    out = pooled.eval().predict(x[:10])
    assert torch.all((out.ood_scores >= 0) & (out.ood_scores <= 1))


def test_unit_covariance_accepts_single_example_classes(tmp_path) -> None:
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    x = torch.cat([x, torch.randn(1, x.shape[1]) + 9.0])
    y = torch.cat([y, torch.tensor([3])])  # a fourth class with one example
    model = eq.EquineProtonet(
        _identity_embedding(),
        emb_out_dim=x.shape[1],
        pred_cov_type=CovType.UNIT,
        ood_cov_type=CovType.UNIT,
        min_kde_samples=5,
    )
    model.update_support(x, y, calib_x=x, calib_y=y)
    assert len(model.get_support()[3]) == 1
    out = model.predict(x[-1:])
    assert (
        int(out.classes.argmax()) == 3
    )  # the single example is its own nearest prototype
    path = str(tmp_path / "single.eq")
    model.save(path)
    loaded = eq.load_equine_model(path)
    assert torch.equal(loaded.predict(x[:10]).classes, model.predict(x[:10]).classes)


@pytest.mark.parametrize(
    "pred, rows, minimum", [(CovType.DIAGONAL, 1, 2), (CovType.UNIT, 0, 1)]
)
def test_load_refuses_too_small_support_naming_its_minimum(
    tmp_path, pred, rows, minimum
) -> None:
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(
        _identity_embedding(), emb_out_dim=x.shape[1], pred_cov_type=pred
    )
    model.update_support(x, y, calib_frac=0.2)
    path = str(tmp_path / "small.eq")
    model.save(path)
    saved = _model_file.read(path)
    saved["support"][0] = saved["support"][0][:rows]
    _model_file.write(path, saved)
    with pytest.raises(
        ValueError,
        match=rf"pred_cov_type '{pred.value}' needs at least {minimum} per class\. "
        "Save the model again",
    ):
        eq.load_equine_model(path)


def test_diagonal_covariance_still_refuses_single_example_classes() -> None:
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    x = torch.cat([x, torch.randn(1, x.shape[1]) + 9.0])
    y = torch.cat([y, torch.tensor([3])])
    model = eq.EquineProtonet(
        _identity_embedding(), emb_out_dim=x.shape[1], min_kde_samples=5
    )
    with pytest.raises(
        ValueError,
        match=r"Class 3 has 1 support example\(s\) in support_y; it needs at least 2",
    ):
        model.update_support(x, y, calib_x=x, calib_y=y)


def _pooled_model(min_kde_samples, calibration_rows):
    """An untrained model on ``separable_dataset`` with ``min_kde_samples``, given
    all rows as its support and ``calibration_rows`` as its calibration set."""
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(
        BasicEmbeddingModel(FEATURES, CLASSES), CLASSES, min_kde_samples=min_kde_samples
    )
    rows = torch.tensor(calibration_rows)
    model.update_support(x, y, calib_x=x[rows], calib_y=y[rows])
    return model, len(rows)


def test_a_class_with_enough_equal_distances_shares_the_pooled_kde() -> None:
    # class 1's three calibration rows are the same row
    model, n = _pooled_model(2, [*range(0, 5), 40, 40, 40, *range(80, 85)])
    kde = model.outlier_score_kde
    assert kde[1].n == n
    assert kde[0].n == 5 and kde[2].n == 5


def test_a_min_kde_samples_of_1_pools_a_class_with_one_example() -> None:
    model, n = _pooled_model(1, [0, *range(40, 45), *range(80, 85)])
    kde = model.outlier_score_kde
    assert kde[0].n == n
    assert kde[1].n == 5 and kde[2].n == 5


_POOLED_REFUSAL = (
    r"^The pooled outlier-score KDE needs at least 2 calibration examples, not all "
    r"copies of one row, whose OOD distances differ by more than rounding; give "
    r"more calibration examples with different inputs and OOD distances "
    r"\(calib_x and calib_y, or a larger calib_frac\)\.$"
)


@pytest.mark.parametrize(
    "ood_dists, calib_y",
    [([0.5], [0]), ([0.5, 0.5, 0.5], [0, 1, 2])],
    ids=["one-example", "equal"],
)
def test_the_pooled_kde_refuses_too_few_distinct_distances(ood_dists, calib_y) -> None:
    model, _ = _pooled_model(5, [*range(0, 5), *range(40, 45), *range(80, 85)])
    before = model.outlier_score_kde
    ood_dists = torch.tensor(ood_dists)
    with pytest.raises(ValueError, match=_POOLED_REFUSAL):
        model._fit_outlier_scores(
            ood_dists,
            torch.tensor(calib_y),
            ood_dists.abs(),
            torch.arange(len(ood_dists))[:, None],
        )
    assert model.outlier_score_kde is before


def _six_at_the_tolerance(dtype, magnitude, first, wider):
    """Six OOD distances, two per class, that span exactly 64 machine epsilons of
    ``dtype`` times ``magnitude`` from ``first``, or one representable value more
    when ``wider``; their magnitudes, of which the fifth is ``magnitude`` and the
    others are half or a quarter of it; their labels."""
    tolerance = 64 * torch.finfo(dtype).eps * magnitude
    last = torch.tensor(first + tolerance, dtype=dtype)
    assert float(last) - first == tolerance
    if wider:
        last = torch.nextafter(last, torch.tensor(float("inf"), dtype=dtype))
    ood_dists = torch.cat([torch.full((5,), first, dtype=dtype), last.reshape(1)])
    magnitudes = magnitude * torch.tensor([0.5, 0.25, 0.5, 0.25, 1.0, 0.5], dtype=dtype)
    return ood_dists, magnitudes, torch.tensor([0, 0, 1, 1, 2, 2])


_AT_THE_TOLERANCE = pytest.mark.parametrize(
    "magnitude, first",
    [(1.0, -1.0), (8.0, 0.0), (2.0**20, -(2.0**20))],
    ids=["at -1", "near 0", "at -2**20"],
)
_DTYPES = pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)


@_AT_THE_TOLERANCE
@_DTYPES
def test_the_pooled_kde_refuses_distances_equal_up_to_rounding(
    dtype, magnitude, first
) -> None:
    """Calibration OOD distances that span exactly 64 machine epsilons of their
    magnitude are refused and the KDEs are kept; one representable value wider,
    every class shares the KDE fitted on them."""
    model, _ = _pooled_model(5, [*range(0, 5), *range(40, 45), *range(80, 85)])
    before = model.outlier_score_kde
    ood_dists, magnitudes, calib_y = _six_at_the_tolerance(
        dtype, magnitude, first, False
    )
    with pytest.raises(ValueError, match=_POOLED_REFUSAL):
        model._fit_outlier_scores(
            ood_dists, calib_y, magnitudes, torch.arange(6)[:, None]
        )
    assert model.outlier_score_kde is before
    ood_dists, magnitudes, calib_y = _six_at_the_tolerance(
        dtype, magnitude, first, True
    )
    model._fit_outlier_scores(ood_dists, calib_y, magnitudes, torch.arange(6)[:, None])
    kde = model.outlier_score_kde
    assert kde[0] is kde[1] is kde[2]
    assert kde[0].dataset[0].tolist() == ood_dists.tolist()


@_AT_THE_TOLERANCE
@_DTYPES
def test_a_class_equal_up_to_rounding_shares_the_pooled_kde(
    dtype, magnitude, first
) -> None:
    """With min_kde_samples, a class whose OOD distances span exactly 64 machine
    epsilons of their magnitude shares the pooled KDE; one representable value
    wider, it gets its own."""
    model, _ = _pooled_model(2, [*range(0, 5), *range(40, 45), *range(80, 85)])
    for wider in (False, True):
        class_1, magnitudes_1, _ = _six_at_the_tolerance(dtype, magnitude, first, wider)
        ood_dists = torch.cat(
            [
                torch.tensor([2.0, 3.0], dtype=dtype),
                class_1[-2:],
                torch.tensor([4.0, 5.0], dtype=dtype),
            ]
        )
        magnitudes = ood_dists.abs()
        magnitudes[2:4] = magnitudes_1[-2:]
        model._fit_outlier_scores(
            ood_dists,
            torch.tensor([0, 0, 1, 1, 2, 2]),
            magnitudes,
            torch.arange(6)[:, None],
        )
        kde = model.outlier_score_kde
        assert kde[0].n == 2 and kde[2].n == 2
        assert kde[1].n == (2 if wider else 6)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_the_pooled_kde_refuses_a_nan_or_infinite_distance(bad) -> None:
    model, _ = _pooled_model(5, [*range(0, 5), *range(40, 45), *range(80, 85)])
    before = model.outlier_score_kde
    ood_dists = torch.tensor([0.1, bad, 0.3, 0.4, 0.5, 0.6])
    calib_y = torch.tensor([0, 0, 1, 1, 2, 2])
    with pytest.raises(
        ValueError,
        match="has a NaN or infinite OOD distance; fitting the outlier scores needs "
        "finite values",
    ):
        model._fit_outlier_scores(
            ood_dists, calib_y, ood_dists.abs(), torch.arange(6)[:, None]
        )
    assert model.outlier_score_kde is before
    ood_dists[1] = 0.2
    model._fit_outlier_scores(
        ood_dists, calib_y, ood_dists.abs(), torch.arange(6)[:, None]
    )
    assert model.outlier_score_kde is not before


@pytest.mark.parametrize(
    "ood_dists, calib_y",
    [([float("inf"), float("inf")], [0, 1]), ([float("nan")], [0])],
    ids=["all-inf", "one-nan"],
)
def test_the_pooled_kde_names_a_non_finite_distance_first(ood_dists, calib_y) -> None:
    model, _ = _pooled_model(5, [*range(0, 5), *range(40, 45), *range(80, 85)])
    before = model.outlier_score_kde
    with pytest.raises(
        ValueError,
        match="has a NaN or infinite OOD distance; fitting the outlier scores needs "
        "finite values",
    ):
        ood_dists = torch.tensor(ood_dists)
        model._fit_outlier_scores(
            ood_dists,
            torch.tensor(calib_y),
            ood_dists.abs(),
            torch.arange(len(ood_dists))[:, None],
        )
    assert model.outlier_score_kde is before


class _PositionShift(torch.nn.Module):
    """The first ``CLASSES`` features of each row plus 0.01 times the row's position
    in its batch."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        steps = torch.arange(len(x), dtype=x.dtype)[:, None]
        return x[:, :CLASSES] + 0.01 * steps


@pytest.mark.parametrize(
    "dtype, seed, make, options",
    [
        (
            torch.float64,
            13,
            lambda: BasicEmbeddingModel(FEATURES, CLASSES),
            {"pred_cov_type": CovType.FULL, "ood_cov_type": CovType.FULL},
        ),
        (torch.float32, 0, _PositionShift, {}),
    ],
    ids=["float64-full-seed-13", "position-shift"],
)
def test_the_pooled_kde_refuses_a_calibration_set_of_one_repeated_row(
    dtype, seed, make, options
) -> None:
    """With min_kde_samples, update_support refuses a calibration set of 7 copies of
    one row of class 1 and leaves the model as it was; with the last copy replaced
    by another row of class 1, or given the calibration rows of a 0.2 split, it
    fits."""
    with golden_dtype(dtype):
        torch.manual_seed(seed)
        _, x, y = separable_dataset(seed)
        model = eq.EquineProtonet(make(), CLASSES, min_kde_samples=2, **options)
        sx, cx, sy, cy = eq.utils.stratified_train_test_split(x, y, test_size=0.2)
        copies, labels = cx[cy == 1][0].expand(7, -1).clone(), torch.full((7,), 1)
        before = model_state(model)
        with pytest.raises(ValueError, match=_POOLED_REFUSAL):
            model.update_support(sx, sy, calib_x=copies, calib_y=labels)
        assert_model_unchanged(model, before)
        copies[-1] = cx[cy == 1][1]
        model.update_support(sx, sy, calib_x=copies, calib_y=labels)
        assert sorted(model.outlier_score_kde) == [0, 1, 2]
        model.update_support(sx, sy, calib_x=cx, calib_y=cy)
        sizes = [int((cy == label).sum()) for label in range(CLASSES)]
        assert [kde.n for kde in model.outlier_score_kde.values()] == sizes
        assert_valid_prediction(model.predict(x), len(x), CLASSES)


def test_train_model_refuses_a_calibration_set_of_one_repeated_row() -> None:
    """With min_kde_samples, train_model on 30 copies of one row labelled 0, 1 and 2
    in turn refuses the calibration set its 0.2 split takes and leaves the model
    untrained; on ``separable_dataset`` it fits a KDE per class."""
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(_PositionShift(), CLASSES, min_kde_samples=2)
    labels = torch.arange(CLASSES).repeat(10).float()
    copies = TensorDataset(x[:1].expand(30, -1).clone(), labels)
    settings = dict(num_episodes=0, calib_frac=0.2, support_size=5)
    with pytest.raises(ValueError, match=_POOLED_REFUSAL):
        model.train_model(copies, **settings)
    assert len(model.support) == 0 and len(model.outlier_score_kde) == 0
    model.train_model(TensorDataset(x, y.float()), **settings)
    assert sorted(model.outlier_score_kde) == [0, 1, 2]


def test_a_pickle_without_min_kde_samples_restores_none(tmp_path) -> None:
    model, x, y = quick_protonet()
    del model.__dict__["min_kde_samples"]
    restored = pickle.loads(pickle.dumps(model))
    assert restored.min_kde_samples is None
    restored.update_support(x, y, calib_frac=0.2)
    restored.save(str(tmp_path / "m.eq"))


@pytest.mark.parametrize("value", [0, True, "a"])
def test_load_refuses_a_min_kde_samples_and_says_how_to_repair(tmp_path, value) -> None:
    model, _ = _pooled_model(3, [*range(0, 5), *range(40, 45), *range(80, 85)])
    path = str(tmp_path / "m.eq")
    model.save(path)
    saved = _model_file.read(path)
    saved["settings"]["min_kde_samples"] = value
    _model_file.write(path, saved)
    with pytest.raises(
        ValueError, match=r"settings\['min_kde_samples'\].* Save the model again"
    ):
        eq.load_equine_model(path)
    model.save(path)
    assert eq.load_equine_model(path).min_kde_samples == 3
