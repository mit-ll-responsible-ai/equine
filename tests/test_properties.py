# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""One property per invariant of the models, their files and the utilities. Each
property runs on generated inputs; a ``_defects`` test runs it on fixed inputs named
by defect id, except refuse-or-work, whose test calls every entry point with every
junk value. Trained models are built once per set of options and copied for each
use."""

import contextlib
import copy
import errno
import functools
import io
import itertools
import os
import tempfile
import traceback
import typing
from collections import OrderedDict
from enum import Enum
from unittest import mock

import icontract
import numpy as np
import pytest
import torch
from beartype.door import is_bearable
from beartype.roar import BeartypeCallHintParamViolation
from builders import quick_gp, quick_protonet
from conftest import (
    HAS_MPS,
    MPS_STATUS,
    BasicEmbeddingModel,
    RecordingEmbedding,
    assert_model_unchanged,
    assert_on_device,
    assert_valid_prediction as assert_valid,
    available_devices,
    model_state,
    stored_tensors,
    use_save_load_model_tests,
)
from golden_data import CLASSES, FEATURES, golden_dtype, separable_dataset
from hypothesis import given, reject, strategies as st
from torch.utils.data import TensorDataset
from torchmetrics.classification import MulticlassAccuracy

import equine as eq
from equine import _model_file, utils

BUILD = {
    "protonet": quick_protonet,
    "gp": functools.partial(quick_gp, vis_support=True),
}
both_kinds = pytest.mark.parametrize("kind", list(BUILD))
F32, F64, BF16 = torch.float32, torch.float64, torch.bfloat16
UNIT, DIAGONAL, FULL = eq.CovType
NAN, INF = float("nan"), float("inf")
COUNTER = itertools.count()
# Beartype's refusal of an argument, raised only while contracts are on.
CONTRACT = BeartypeCallHintParamViolation if __debug__ else ()
dropout_embedding = functools.partial(RecordingEmbedding, FEATURES, CLASSES)


def double_embedding():
    return BasicEmbeddingModel(FEATURES, CLASSES).double()


@eq.embedding_architecture("equine.tests.mixing")
class Mixing(torch.nn.Linear):
    """A linear layer whose output is multiplied by a non-persistent identity buffer."""

    def __init__(self, tensor_dim: int, num_classes: int) -> None:
        super().__init__(tensor_dim, num_classes)
        self.register_buffer("mix", torch.eye(num_classes), persistent=False)

    def forward(self, x):
        return super().forward(x) @ self.mix


def defects(run, rows):
    """A test that calls ``run(*arguments)`` (the body of ``run`` when it is a
    Hypothesis test) for the arguments of each defect id in ``rows``, one test id per
    defect."""
    run = getattr(getattr(run, "hypothesis", run), "inner_test", run)

    @pytest.mark.parametrize("arguments", rows.values(), ids=list(rows))
    def test(arguments):
        run(*arguments)

    return test


@functools.cache
def _built(kind, **options):
    model, x, y = BUILD[kind](**options)
    # The first prediction fills the GP's cached covariance.
    model.predict(x)
    return model, x, y


def trained(kind, **options):
    """A copy of the model ``BUILD[kind](**options)`` trains, and its data; the
    utilities ("utils") use the Protonet's, "gp-no-support" a GP's without a support."""
    if kind == "gp-no-support":
        kind, options = "gp", {**options, "vis_support": False}
    model, x, y = _built(kind if kind in BUILD else "protonet", **options)
    return copy.deepcopy(model), x, y


def same(a, b, classes=0.0, ood=0.0):
    """Whether two predictions have one dtype and differ by at most the tolerances."""
    pairs = ((a.classes, b.classes, classes), (a.ood_scores, b.ood_scores, ood))
    return all(
        s.dtype == t.dtype and s.shape == t.shape and bool(((s - t).abs() <= e).all())
        for s, t, e in pairs
    )


def assert_same_model(model, other, x):
    """``other`` predicts, is set (plain public attributes of the model and of its
    inner module) and stores what ``model`` does, bit for bit; its KDE objects and
    the time it was trained at may differ."""
    assert same(model.predict(x), other.predict(x))
    plain = (bool, int, float, str, Enum, list, type(None))
    settings = [
        {
            (depth, name): value
            for depth, holder in enumerate((m, m.model))
            for name, value in vars(holder).items()
            if isinstance(value, plain) and name[0] != "_"
        }
        for m in (model, other)
    ]
    assert settings[0] == settings[1]
    own = {k: model_state(other)[k] for k in ("outlier_score_kde", "train_summary")}
    assert_model_unchanged(other, {**model_state(model), **own})
    dated = ({**m.train_summary, "dateTrained": None} for m in (model, other))
    assert next(dated) == next(dated)


def assert_rolled_back(model, before, x, path, may_untrain=False):
    """The model is as ``before`` or, where ``may_untrain``, refuses to predict and
    to save, naming the call that repairs it."""
    try:
        assert_model_unchanged(model, before)
    except AssertionError:
        assert may_untrain, "the failed call left the model changed"
        for call in (lambda: model.predict(x), lambda: model.save(path)):
            with pytest.raises((ValueError, RuntimeError), match="train_model|update_"):
                call()


def assert_refusal(error):
    """``error`` refuses an argument: a ValueError, TypeError or LinAlgError that a
    ``raise`` of EQUINE raised, an OSError from a line of EQUINE or, with contracts
    on, beartype's refusal of an argument or an icontract precondition (a
    postcondition is about ``result``)."""
    if isinstance(error, icontract.ViolationError):
        assert "result" not in str(error).partition(":\n")[2].partition(":")[0]
        return
    last = traceback.extract_tb(error.__traceback__)[-1]
    if not last.filename.startswith(os.path.dirname(eq.__file__)):
        assert isinstance(error, CONTRACT), f"raised {error!r}"
        return
    worded = (ValueError, TypeError, torch.linalg.LinAlgError)
    raised = isinstance(error, worded) and last.line.startswith("raise")
    assert raised or isinstance(error, OSError), f"raised {error!r}"


def poisoned(tensor, value):
    """A float copy of ``tensor`` whose first entry is ``value``."""
    result = tensor.detach().clone().float()
    if result.numel():
        result.view(-1)[0] = value
    return result


NUMBERS = {str(v): v for v in (None, NAN, INF, -INF, 0, 0.0, 1, -1, -1.5, 1e30)}
TENSORS = {
    "None": lambda t: None,
    "empty": lambda t: t[:0],
    "short": lambda t: t[:-1],
    "rank": lambda t: t.unsqueeze(-1),
    "complex": lambda t: t.to(torch.complex64),
    **{str(v): functools.partial(poisoned, value=v) for v in (NAN, INF, -INF, 1e30)},
    **{str(v): functools.partial(poisoned, value=v) for v in (-1, 0.5)},
    "zeros": torch.zeros_like,
    "0-d": lambda t: t.flatten()[0],
    "bool": lambda t: t > 0,
    "width": lambda t: t[..., :-1] if t.dim() > 1 else t,
}
PARTS = [key for key in TENSORS if key not in ("None", "empty", "short", "0-d")]
DESCRIPTOR, FOLDER = "<a descriptor of the saved file>", "<the folder>"


def junk(name, valid):
    """``{label: junk value}`` for the parameter ``name`` whose valid value is
    ``valid``; empty when the parameter takes none."""
    if name in ("path", "model_path"):
        return {"None": None, "descriptor": DESCRIPTOR, "folder": FOLDER}
    if isinstance(valid, torch.Tensor):
        return {label: make(valid) for label, make in TENSORS.items()}
    if isinstance(valid, TensorDataset):
        x, y = valid.tensors
        rows = {"None": None, "empty": TensorDataset(x[:0], y[:0])}
        rows |= {"x 0-d rows": TensorDataset(x[:, 0], y)}
        rows |= {f"x {k}": TensorDataset(TENSORS[k](x), y) for k in PARTS}
        return rows | {f"y {k}": TensorDataset(x, TENSORS[k](y)) for k in PARTS}
    if isinstance(valid, (str, Enum)):
        return {"None": None, "bogus": "bogus", "3": 3}
    if isinstance(valid, list):
        return {"None": None, "short": valid[:-1], "nones": [None] * len(valid), "3": 3}
    if isinstance(valid, bool):
        return {"1": 1, "0": 0, "None": None, "bogus": "bogus"}
    if isinstance(valid, (int, float)):
        return NUMBERS
    objects = (torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler)
    if callable(valid) or isinstance(valid, (*objects, eq.EquineOutput)):
        return {"None": None, "bogus": "bogus"}
    return {}


UTILITIES = "brier_score brier_skill_score expected_calibration_error generate_support"
UTILITIES += " generate_episode generate_model_metrics generate_model_summary"
UTILITIES += " generate_train_summary mahalanobis_distance_nosq"
UTILITIES = [
    *UTILITIES.split(),
    "get_num_examples_per_label",
    "stratified_train_test_split",
]
METHODS = "init train_model update_support calibrate predict forward save load"
METHODS = [*METHODS.split(), "load_equine_model"]


def entries(kind, model, x, y, folder):
    """The public entry points of ``kind`` ("utils": ``UTILITIES`` of ``equine`` and
    ``equine.utils``; else ``METHODS``) as ``{name: (function, valid keyword
    arguments)}`` for ``model`` and its data."""
    data, saved = TensorDataset(x, y), os.path.join(folder, "saved.eq")
    if kind == "utils":
        out, labels = model.predict(x), y.long()
        metric = dict(y_hat=out.classes, y_test=labels)
        rows = dict(train_x=x, train_y=y, support_size=5)
        spread = dict(x=out.embeddings.T.repeat(CLASSES, 1, 1))
        spread["cov"] = model.model.covariance.diag_embed()
        valid = [
            metric,
            metric,
            metric,
            rows | dict(selected_labels=[0, 1, 2]),
            rows | dict(way=2, episode_size=10),
            dict(eq_preds=out, true_y=labels, label_order=[0, 1, 2]),
            dict(model=model, eq_preds=out, test_y=labels),
            dict(model=model, train_y=y, date_trained=""),
            spread,
            dict(Y=labels),
            dict(X=x, Y=y, test_size=0.25),
        ]
        functions = [
            getattr(eq, name, None) or getattr(utils, name) for name in UTILITIES
        ]
        return dict(zip(UTILITIES, zip(functions, valid)))
    embedding = dict(embedding_model=BasicEmbeddingModel(FEATURES, CLASSES))
    init = dict(emb_out_dim=CLASSES, init_temperature=1.0, device="cpu", **embedding)
    init |= dict(feature_names=list("abcdef"), label_names=list("xyz"))
    # 4 examples of each class have another class's label; a GP embeds them in batches.
    calibration = dict(calib_x=x.repeat(3, 1), calib_y=y.roll(4).repeat(3))
    if kind.startswith("gp"):
        train = functools.wraps(model.train_model)(
            lambda **kw: model.train_model(**kw)["val_metrics"]
        )
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        fit = dict(dataset=TensorDataset(x.repeat(2, 1), y.repeat(2)), num_epochs=1)
        fit |= dict(loss_fn=torch.nn.CrossEntropyLoss(), batch_size=32, support_size=5)
        fit |= dict(opt=opt, scheduler=torch.optim.lr_scheduler.StepLR(opt, 1))
        fit |= dict(validation_dataset=data, val_metrics=[MulticlassAccuracy(CLASSES)])
        fit |= dict(vis_support=True)
        init |= dict(num_classes=CLASSES)
        support = dict(support_x=x, support_y=y, support_size=5)
    else:
        init |= dict(relative_mahal=True, use_temperature=False)
        train = model.train_model
        fit = dict(dataset=data, num_episodes=2, calib_frac=0.2, support_size=10)
        fit |= dict(way=3, episode_size=30)
        fit |= dict(
            loss_fn=torch.nn.functional.cross_entropy, opt_class=torch.optim.Adam
        )
        support = dict(support_x=x[1::2], support_y=y[1::2], calib_frac=0.2)
        support |= dict(calib_x=x[::2], calib_y=y[::2], label_names=list("xyz"))
    build = functools.wraps(type(model).__init__)(
        lambda embedding_model, **kw: BUILD[kind](lambda: embedding_model, **kw)[0]
    )
    functions = [build, train, model.update_support, model.calibrate_temperature]
    functions += [model.predict, model.forward, model.save, type(model).load]
    functions += [eq.load_equine_model]
    valid = [init, fit, support, calibration, dict(X=x), dict(X=x), dict(path=saved)]
    valid += [dict(path=saved, **embedding), dict(model_path=saved, **embedding)]
    return dict(zip(METHODS, zip(functions, valid)))


def call(kind, model, x, y, name, seed=0):
    """Seed torch and call the entry point ``name`` of ``model`` with its valid
    arguments."""
    function, valid = entries(kind, model, x, y, "")[name]
    torch.manual_seed(seed)
    return function(**valid)


def lists(elements, size, **options):
    return st.lists(elements, min_size=size, max_size=size, **options)


LABELS = lists(st.integers(-9, 99), CLASSES, unique=True)
COVARIANCES = {
    "pred_cov_type": st.sampled_from(eq.CovType),
    "cov_reg_type": st.sampled_from(["epsilon", "shared"]),
    "ood_distance": st.sampled_from(["rmd_sq", "rmd_sqrt"]),
    "relative_mahal": st.booleans(),
}
PROTONET_OPTIONS = {
    **COVARIANCES,
    "cov_type": st.sampled_from(eq.CovType),
    "use_temperature": st.booleans(),
    "min_kde_samples": st.integers(1, 40),
    "labels": LABELS.map(tuple),
}
OPTIONS = {
    "init_temperature": st.floats(0.5, 2.0),
    "dtype": st.sampled_from([F32, F64]),
    "feature_names": lists(st.text(max_size=4), FEATURES),
    "label_names": lists(st.text(max_size=4), CLASSES),
    # Values for the embedding's int8 buffer that int8 does not hold.
    "steps": lists(st.integers(2**7, 2**40), 2),
    # A Mixing embedding, unless "steps" is drawn.
    "mix": st.booleans(),
    "vis_support": st.booleans(),
    **PROTONET_OPTIONS,
}
# Settings of the inner Protonet that a caller assigns after construction.
ASSIGNED = [("pred_cov_type", UNIT), ("cov_reg_type", "shared")]
ASSIGNED = st.none() | st.sampled_from([*ASSIGNED, ("epsilon", 0.5)])
# A NaN or infinity and the index of the floating-point tensor it goes into (of
# the GP's Laplace module, precision and the feature extractor's weights excluded,
# or of the Protonet's head), or a state: the examples of the support's second class
# cut to one feature fewer in the dictionary get_support() returns ("column"), a
# key 0.5, -1 or CLASSES (by index modulo 3) added to that dictionary with the
# first class's rows ("key"), the GP's precision matrix reset (any other state, or
# "column" or "key" on a GP without a support), or the Protonet's support cut to one
# class ("state"), its first class cut to one example fewer than pred_cov_type needs
# ("rows"), its examples cut to one feature fewer ("width"), its relative_mahal
# (even index) or use_temperature set to 1 ("flag"), or 0.1 added to its embedding
# model's first weight (even index) or a NaN put into its first class's last support
# row ("embedding"); for either model, emb_out_dim set to 0 (Protonet), or
# num_deep_features, num_random_features or num_outputs (index modulo 3) increased by
# 1 (GP) ("copy"),
# feature_names (even index) or label_names set to a string ("names"), or the train
# summary's modelType set to "Equine" (index modulo 4 is 0) or an entry of it set to
# an OrderedDict whose _metadata is a list, a torch.Size with a negative size or a
# nested tensor (1, 2 or 3) ("summary").
FAULTS = ["state", "rows", "width", "flag", "column", "key", "embedding"]
FAULTS += ["copy", "names", "summary"]
FAULTS = st.sampled_from([NAN, -INF, *FAULTS])
FAULTS = st.tuples(FAULTS, st.integers())


def factors(matrix):
    """Whether ``matrix`` is finite, symmetric and has a Cholesky factor."""
    finite = bool(torch.isfinite(matrix).all()) and torch.equal(matrix, matrix.mT)
    return finite and not int(torch.linalg.cholesky_ex(matrix).info)


def spoil(model, fault, index):
    """Put ``fault`` (see ``FAULTS``) into ``model``'s entries in memory."""
    inner, gp = model.model, isinstance(model, eq.EquineGP)
    if fault == "column" and len(model.support if gp else inner.support) > 1:
        support = model.get_support()
        label = list(support)[1]
        support[label] = support[label][:, :-1]
        return
    if fault == "key" and len(model.support if gp else inner.support) > 0:
        support = model.get_support()
        support[(0.5, -1, CLASSES)[index % 3]] = next(iter(support.values()))
        return
    if fault == "copy" and not gp:
        model.emb_out_dim = 0
        return
    if fault == "copy":
        name = ("num_deep_features", "num_random_features", "num_outputs")[index % 3]
        return setattr(model, name, getattr(model, name) + 1)
    if fault == "names":
        return setattr(model, ("feature_names", "label_names")[index % 2], "abcd")
    if fault == "summary":
        entry = OrderedDict(step=1)
        entry._metadata = [1]
        ragged = torch.nested.nested_tensor([torch.zeros(1), torch.zeros(2)])
        values = ["Equine", entry, torch.Size([-1, FEATURES]), ragged]
        key = "entry" if index % 4 else "modelType"
        model.train_summary[key] = values[index % 4]
        return
    if isinstance(fault, str) and gp:
        return inner.reset_precision_matrix()
    if fault == "embedding":
        with torch.no_grad():
            if index % 2:
                next(iter(inner.support.values()))[-1].view(-1)[0] = NAN
            else:
                next(model.embedding_model.parameters()).view(-1)[0] += 0.1
        return
    if fault == "flag":
        return setattr(model, ("relative_mahal", "use_temperature")[index % 2], 1)
    if fault == "state":
        label = next(iter(inner.support))
        inner.support = {label: inner.support[label]}
        model.outlier_score_kde = {label: model.outlier_score_kde[label]}
        return
    if fault == "rows":
        label, examples = next(iter(inner.support.items()))
        cut = examples[: int(inner.pred_cov_type != UNIT)]
        inner.support = {**inner.support, label: cut}
        return
    if fault == "width":
        inner.support = {k: examples[:, :-1] for k, examples in inner.support.items()}
        return
    weights = (inner if gp else inner.model_head).state_dict(keep_vars=True)
    weights = [
        w
        for k, w in weights.items()
        if w.is_floating_point() and "feature_ex" not in k and k != "precision"
    ]
    with torch.no_grad():
        weights[index % len(weights)].view(-1)[0] = fault


@both_kinds
@given(
    options=st.fixed_dictionaries({}, optional=OPTIONS),
    assigned=ASSIGNED,
    refit=st.booleans(),
    untrained=st.integers(0, 3).map(lambda draw: draw == 0),
    fault=st.none(),
)
def test_round_trip(kind, options, assigned, refit, untrained, fault):
    """A calibrated model built with generated options, or an untrained one (a
    Protonet given its support), loads from its file, through either loader and
    again after a second save, with the same settings, stored tensors and
    predictions (a GP's support embeddings and prototypes are those load computes
    from its support with the file's weights). With a setting (refitted or not) or
    an embedding buffer assigned
    after training, or over an embedding with a non-persistent floating buffer, it
    does the same. A model that refuses to save writes no file,
    with ValueError, or with a RuntimeError that save documents (untrained; or
    LinAlgError for a precision or covariance that does not invert)."""
    only = PROTONET_OPTIONS if kind == "gp" else ["vis_support"]
    options = {key: value for key, value in options.items() if key not in only}
    make = None
    mix = options.pop("mix", False)
    if steps := options.pop("steps", None):

        @eq.embedding_architecture(f"equine.tests.steps.{next(COUNTER)}")
        class Steps(torch.nn.Linear):
            def __init__(self, tensor_dim: int, num_classes: int) -> None:
                super().__init__(tensor_dim, num_classes)
                self.register_buffer("steps", torch.zeros(2, dtype=torch.int8))

        make = functools.partial(Steps, FEATURES, CLASSES)
    elif mix:
        make = functools.partial(Mixing, FEATURES, CLASSES)
    try:
        model, x, y = BUILD[kind](make, **options)
    except ValueError:
        reject()
    if steps:
        model.embedding_model.steps = torch.tensor(steps)
    if untrained:
        sizes = [CLASSES] * (1 + (kind == "gp"))
        model = type(model)(BasicEmbeddingModel(FEATURES, CLASSES), *sizes).eval()
        if kind == "protonet":
            model.update_support(x.float(), y, calib_frac=0.2)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model.eq")
        with contextlib.suppress(ValueError, RuntimeError):
            call(kind, model, x, y, "calibrate")
            if assigned is not None and kind == "protonet":
                setattr(model.model, *assigned)
                if refit:
                    model.update_support(x, y, calib_frac=0.2)
        if fault is not None:
            spoil(model, *fault)
        try:
            model.save(path)
        except (ValueError, RuntimeError) as err:
            assert os.listdir(folder) == []
            gp = kind == "gp"
            if isinstance(err, torch.linalg.LinAlgError):
                matrices = (model.model.precision, model.model.covariance) if gp else ()
                assert not all(map(factors, matrices)), (
                    "LinAlgError for a Laplace that inverts"
                )
            elif isinstance(err, RuntimeError):
                trained = model.model.num_data if gp else model.model.support
                assert not trained, "save raised RuntimeError for a trained model"
            return
        assert fault is None, "saved a model with a fault"
        for load in (type(model).load, eq.load_equine_model):
            loaded = load(path)
            assert_same_model(model, loaded, x)
            assert loaded.train_summary == model.train_summary
        loaded.save(path)
        assert_same_model(model, type(model).load(path), x)


@both_kinds
@given(
    options=st.fixed_dictionaries({}, optional=OPTIONS),
    assigned=ASSIGNED,
    refit=st.booleans(),
    untrained=st.integers(0, 3).map(lambda draw: draw == 0),
    fault=FAULTS,
)
def test_save_refuses_a_fault(kind, options, assigned, refit, untrained, fault):
    """``test_round_trip`` on a model given a fault (``FAULTS``): save refuses."""
    run = test_round_trip.hypothesis.inner_test
    run(kind, options, assigned, refit, untrained, fault)


ROUND_TRIP = {
    "int8-buffer-at-128": ("protonet", {"steps": [128, 128]}, None, False, False, None),
    "unit-pred-cov-type": ("protonet", {}, ("pred_cov_type", UNIT), False, False, None),
    "unit-pred-cov-type-pooled-kde": (
        "protonet",
        {"min_kde_samples": 5},
        ("pred_cov_type", UNIT),
        False,
        False,
        None,
    ),
    "shared-cov-refit": ("protonet", {}, ("cov_reg_type", "shared"), True, False, None),
    "nan-laplace-weight": ("gp", {}, None, False, False, (NAN, 0)),
    "infinite-head-weight": ("protonet", {}, None, False, False, (-INF, 0)),
    "reset-precision-matrix": ("gp", {}, None, False, False, ("state", 0)),
    "one-class-support": ("protonet", {}, None, False, False, ("state", 0)),
    "one-support-row": ("protonet", {}, None, False, False, ("rows", 0)),
    "no-support-rows-unit-cov": (
        "protonet",
        {"pred_cov_type": UNIT},
        None,
        False,
        False,
        ("rows", 0),
    ),
    "int-relative-mahal": ("protonet", {}, None, False, False, ("flag", 0)),
    "int-use-temperature": ("protonet", {}, None, False, False, ("flag", 1)),
    "narrow-support-rows": ("protonet", {}, None, False, False, ("width", 0)),
    "narrow-second-class-protonet": ("protonet", {}, None, False, False, ("column", 0)),
    "narrow-second-class-gp": ("gp", {}, None, False, False, ("column", 0)),
    "gp-fractional-support-key": ("gp", {}, None, False, False, ("key", 0)),
    "gp-negative-support-key": ("gp", {}, None, False, False, ("key", 1)),
    "gp-support-key-past-the-classes": ("gp", {}, None, False, False, ("key", 2)),
    "protonet-embedding-weight-changed": (
        "protonet",
        {},
        None,
        False,
        False,
        ("embedding", 0),
    ),
    "protonet-nan-support-row": ("protonet", {}, None, False, False, ("embedding", 1)),
    "zero-emb-out-dim": ("protonet", {}, None, False, False, ("copy", 0)),
    "gp-num-deep-features-assigned": ("gp", {}, None, False, False, ("copy", 0)),
    "gp-num-random-features-assigned": ("gp", {}, None, False, False, ("copy", 1)),
    "gp-num-outputs-assigned": ("gp", {}, None, False, False, ("copy", 2)),
    "string-feature-names": ("protonet", {}, None, False, False, ("names", 0)),
    "gp-string-label-names": ("gp", {}, None, False, False, ("names", 1)),
    "protonet-model-type-of-another-class": (
        "protonet",
        {},
        None,
        False,
        False,
        ("summary", 0),
    ),
    "gp-model-type-of-another-class": ("gp", {}, None, False, False, ("summary", 0)),
    "protonet-summary-metadata-a-list": (
        "protonet",
        {},
        None,
        False,
        False,
        ("summary", 1),
    ),
    "gp-summary-negative-size": ("gp", {}, None, False, False, ("summary", 2)),
    "protonet-summary-nested-tensor": (
        "protonet",
        {},
        None,
        False,
        False,
        ("summary", 3),
    ),
    "float64-non-persistent-buffer": (
        "protonet",
        {"dtype": F64, "mix": True},
        None,
        False,
        False,
        None,
    ),
    "gp-float64-non-persistent-buffer": (
        "gp",
        {"dtype": F64, "mix": True},
        None,
        False,
        False,
        None,
    ),
}
test_round_trip_defects = defects(test_round_trip, ROUND_TRIP)


@both_kinds
@given(
    name=st.sampled_from(["predict", "forward", "calibrate"]),
    training=st.booleans(),
    frozen=st.booleans(),
)
def test_purity(kind, name, training, frozen):
    """A trained model stores no tensor with a grad_fn. predict, forward and
    calibration over an embedding with dropout, called in training or eval mode,
    with the embedding in the same mode or frozen in eval mode: the result is the
    eval-mode result, only a calibrated temperature and a Protonet's
    ``use_temperature`` change, every module keeps its mode, and no stored tensor
    gains a grad_fn or requires_grad. A training-mode forward may be refused
    instead."""
    options = {"num_epochs": 10} if kind == "gp" else {}
    model, x, y = _built(kind, make_embedding=dropout_embedding, **options)
    assert all(t.grad_fn is None for t in stored_tensors(model).values())
    model, reference = copy.deepcopy(model), copy.deepcopy(model)
    expected = call(kind, reference, x, y, name)
    assert (reference.temperature.item() != 1.0) == (name == "calibrate")
    model.train(training)
    model.embedding_model.train(training and not frozen)
    before = {**model_state(model), "temperature": reference.temperature.clone()}
    before["use_temperature"] = model_state(reference)["use_temperature"]
    grads = {key: t.requires_grad for key, t in stored_tensors(model).items()}
    if training and name == "forward":
        with contextlib.suppress(RuntimeError):
            call(kind, model, x, y, name)
    else:
        result = call(kind, model, x, y, name)
        if name == "predict":
            assert same(result, expected) and result.classes.grad_fn is None
        assert name != "forward" or torch.equal(result, expected)
    assert_model_unchanged(model, before)
    after = stored_tensors(model)
    assert grads == {key: t.requires_grad for key, t in after.items()}
    assert all(t.grad_fn is None for t in after.values())


PURITY = {
    "gp-train-mode-calibrate": ("gp", "calibrate", True, False),
    "gp-train-mode-forward": ("gp", "forward", True, False),
}
test_purity_defects = defects(test_purity, PURITY)


@both_kinds
@given(
    name=st.sampled_from("train_model update_support calibrate save load".split()),
    count=st.integers(min_value=1),
    error=st.sampled_from([RuntimeError, ValueError, KeyboardInterrupt, MemoryError]),
    training=st.booleans(),
)
def test_atomicity(kind, name, count, error, training):
    """A call, in training or eval mode, whose embedding pass number ``count``
    raises (for load, a pass of the embedding model it is given), ``count`` taken
    modulo the number of passes a clean train_model call makes, or a save over a good
    file whose new file raises once created (when ``count`` is even) or whose write
    fails midway, leaves the model, the file and the values of the embedding model
    given to load as they were; a failed train_model may instead leave a model that
    refuses and names the repair. A call that the failure does not reach leaves a
    model that predicts."""

    class HalfWriter(io.FileIO):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if count % 2 == 0:
                self.close()
                raise raised

        def write(self, data):
            super().write(data[: len(data) // 2])
            raise OSError(errno.ENOSPC, "No space left on device")

    def forward(*args, calls=itertools.count(1), original=None):
        if next(calls) == count:
            raise raised
        return original(*args)

    model, x, y = trained(kind)
    clean = trained(kind)[0]
    spy = mock.patch.object(
        clean.embedding_model, "forward", wraps=clean.embedding_model.forward
    )
    with spy as passes:
        call(kind, clean, x, y, "train_model")
    count = 1 + (count - 1) % passes.call_count
    with tempfile.TemporaryDirectory() as folder:
        function, valid = entries(kind, model, x, y, folder)[name]
        saved = os.path.join(folder, "saved.eq")
        model.save(saved)
        good, raised = open(saved, "rb").read(), error("injected")
        model.train(training)
        before = model_state(model)
        embedding = valid.get("embedding_model", model.embedding_model)
        kept = copy.deepcopy(embedding.state_dict())
        failure = mock.patch.object(_model_file, "open", HalfWriter, create=True)
        if name != "save":
            forward = functools.partial(forward, original=embedding.forward)
            failure = mock.patch.object(embedding, "forward", forward)
        torch.manual_seed(count)
        try:
            with failure:
                function(**valid)
        except BaseException as caught:
            if name == "load" and caught is not raised:
                caught = caught.__cause__
            assert caught is raised or (name == "save" and isinstance(caught, OSError))
            assert_rolled_back(model, before, x, saved, name == "train_model")
            assert name != "load" or all(
                torch.equal(t, kept[k]) for k, t in embedding.state_dict().items()
            )
        else:
            assert_valid(model.predict(x), len(x), CLASSES)
        assert os.listdir(folder) == ["saved.eq"]
        assert name != "save" or open(saved, "rb").read() == good


ATOMICITY = {
    "protonet-train-memory-error": ("protonet", "train_model", 1, MemoryError, False),
    "protonet-train-last-pass-fails": ("protonet", "train_model", 0, ValueError, False),
    "gp-update-support-fails": ("gp", "update_support", 1, RuntimeError, False),
    "gp-train-mode-calibrate-fails": ("gp", "calibrate", 2, RuntimeError, True),
    "protonet-save-write-fails": ("protonet", "save", 1, RuntimeError, False),
    "save-interrupted-at-open": ("protonet", "save", 2, KeyboardInterrupt, False),
    "load-fails-in-given-embedding": ("protonet", "load", 1, ValueError, False),
    "load-interrupted": ("protonet", "load", 1, KeyboardInterrupt, False),
}
test_atomicity_defects = defects(test_atomicity, ATOMICITY)


def refuse_or_work(kind, entry, name, label):
    """Call ``entry`` with the junk ``label`` as ``name``. It is accepted, is of the
    parameter's type unless that is bool, gives a valid result (a model it returns
    also saves and loads) and leaves a model that predicts; or it is refused
    (``assert_refusal``) and the model is unchanged (a refused train_model may leave
    an untrained model)."""
    model, x, y = trained(kind)
    with tempfile.TemporaryDirectory() as folder:
        function, valid = entries(kind, model, x, y, folder)[entry]
        saved = os.path.join(folder, "saved.eq")
        model.save(saved)
        value = junk(name, valid[name])[label]
        if value is DESCRIPTOR or value is FOLDER:
            value = folder if value is FOLDER else os.open(saved, os.O_RDWR)
        before = model_state(model)
        torch.manual_seed(0)
        try:
            result = function(**{**valid, name: value})
        except Exception as error:
            assert_refusal(error)
            return assert_rolled_back(model, before, x, saved, entry == "train_model")
        hint = typing.get_type_hints(function).get(name, typing.Any)
        assert hint is bool or is_bearable(value, hint), (
            "accepted a value of the wrong type"
        )
        if isinstance(result, eq.Equine):
            result = use_save_load_model_tests(result, x).predict(x)
        if isinstance(result, eq.EquineOutput):
            assert_valid(result, len(result.classes), CLASSES)
        elif isinstance(result, torch.Tensor):
            assert result.numel() and torch.isfinite(result).all()
        elif isinstance(result, float):
            assert result <= 2, "larger than the largest Brier score"
        assert_valid(model.predict(x), len(x), CLASSES)


ENTRIES = [(kind, entry) for kind in BUILD for entry in METHODS]
NO_SUPPORT = dict(predict="X", forward="X", update_support="support_x")
NO_SUPPORT |= dict(
    train_model="dataset validation_dataset", calibrate="calib_x calib_y"
)
ENTRIES += [("gp-no-support", entry) for entry in NO_SUPPORT]
ENTRIES += [("utils", name) for name in UTILITIES]


@pytest.mark.parametrize("kind,entry", ENTRIES, ids=map("-".join, ENTRIES))
def test_refuse_or_work(kind, entry):
    """Every junk value (NaN, infinities, 0, 1, negatives, 1e30, None, a non-member,
    wrong length, rank or dtype, a 0-d or bool tensor, inputs of one number per
    example, an int for a list, an int or a string for a bool, a string for a
    callable or an optimizer) in each parameter of a public entry point is refused
    or works (``refuse_or_work``), and in each input of a GP without a support; the
    failures are listed together."""
    valid = entries(kind, *trained(kind), "")[entry][1]
    names = NO_SUPPORT[entry].split() if kind == "gp-no-support" else valid
    failures = []
    for name, label in [(n, label) for n in names for label in junk(n, valid[n])]:
        try:
            refuse_or_work(kind, entry, name, label)
        except (Exception, pytest.fail.Exception) as failure:
            failures.append(f"{name} [{label}]: {str(failure)[:200]}")
    assert not failures, "\n".join(failures)


@both_kinds
@pytest.mark.parametrize("device", available_devices())
@given(
    dtype=st.sampled_from([F32, F64]),
    embedding=st.sampled_from([None, double_embedding, torch.nn.Flatten]),
    default=st.sampled_from([F32, F64, BF16]),
    query=st.sampled_from([F32, F64]),
    default_device=st.sampled_from(available_devices()),
)
def test_dtype_and_device(
    kind, device, dtype, embedding, default, query, default_device
):
    """On each device, for a model cast to float32 or float64, or built over an
    embedding in float64 or without parameters: stored tensors are on the device;
    predictions are valid, in the model's dtype and on its device for a float32 or
    float64 query, and the same bits under another default dtype and under another
    default device (``torch.set_default_device``). The model cast to
    the other precision, and the model trained, given a support and calibrated under
    another default, agree within 1e-4 (800 float32 epsilons). A GP built under that
    default predicts in it, a Protonet in it or float32, whichever is wider."""
    if device == "mps" and (F64 in (dtype, default) or embedding is double_embedding):
        reject()
    options = {"dtype": dtype} if embedding is None else {"make_embedding": embedding}
    if embedding is torch.nn.Flatten:
        options["emb_out_dim"] = FEATURES
    model, x, y = trained(kind, device=device, **options)
    try:
        out = model.predict(x.to(query))
    except ValueError:
        assert device == "mps" and query == F64
    else:
        weights = list(model.embedding_model.parameters())
        if kind == "gp":
            weights = [model.model.beta.weight]
        expected = weights[0].dtype if weights else query
        assert out.classes.dtype == out.ood_scores.dtype == expected
        assert out.classes.device.type == out.ood_scores.device.type == device
        assert_on_device(model, device)
        assert_valid(out, len(x), CLASSES)
        with golden_dtype(default):
            assert same(model.predict(x.to(query)), out)
        torch.set_default_device(default_device)
        try:
            assert same(model.predict(x.to(query)), out)
        finally:
            torch.set_default_device(None)
    if embedding is None and device != "mps":
        other = copy.deepcopy(model).to(F64 if dtype == F32 else F32)
        assert all(t.dtype != dtype for t in stored_tensors(other).values())
        wide, narrow = model.predict(x), other.predict(x)
        assert (wide.classes - narrow.classes).abs().max() <= 1e-4
        assert (wide.ood_scores - narrow.ood_scores).abs().max() <= 1e-4
    outputs = []
    for under in (F32, default):
        clone = copy.deepcopy(model)
        with golden_dtype(under):
            for name in ("train_model", "update_support", "calibrate"):
                call(kind, clone, x, y, name)
        outputs.append(clone.predict(x))
    assert same(*outputs, 1e-4, 1e-4)
    with golden_dtype(default):
        out = BUILD[kind](device=device, data=(x, y.long()))[0].predict(x)
    built = default if kind == "gp" else torch.promote_types(default, F32)
    assert out.classes.dtype == out.ood_scores.dtype == built
    assert_valid(out, len(x), CLASSES)


DTYPE_AND_DEVICE = {
    "gp-float64-embedding": ("gp", "cpu", F32, double_embedding, F32, F32, "cpu"),
    "gp-bfloat16-default": ("gp", "cpu", F32, None, BF16, F32, "cpu"),
    "protonet-bfloat16-default": ("protonet", "cpu", F32, None, BF16, F32, "cpu"),
    "protonet-float64-default": ("protonet", "cpu", F32, None, F64, F32, "cpu"),
    "protonet-mps-default-device": pytest.param(
        ("protonet", "cpu", F32, None, F32, F32, "mps"),
        marks=[
            pytest.mark.accelerator,
            pytest.mark.skipif(not HAS_MPS, reason=MPS_STATUS),
        ],
    ),
}
test_dtype_and_device_defects = defects(test_dtype_and_device, DTYPE_AND_DEVICE)

# The largest float16 class probability error allowed, per covariance type.
HALF_TOLERANCE = {UNIT: 0.15, DIAGONAL: 0.01, FULL: 0.01}


@given(
    width=st.integers(2, 8),
    scale=st.sampled_from([0.1, 1.0, 10.0, 30.0, 60.0]),
    rows=st.integers(10, 96),
    seed=st.integers(0, 99),
    pred_cov_type=st.sampled_from(eq.CovType),
    cov_reg_type=st.sampled_from(["epsilon", "shared"]),
)
def test_float16_protonet(width, scale, rows, seed, pred_cov_type, cov_reg_type):
    """A float16 Protonet over an orthogonal ``Linear(width, width)`` embedding whose
    weights equal a float32 copy's, given the copy's support (``rows`` examples per
    class of standard deviation ``scale``, float16 values; for a FULL covariance at
    least 4 per dimension) by update_support, predicts float32 class probabilities
    within ``HALF_TOLERANCE`` of the copy's."""
    if cov_reg_type == "shared" and pred_cov_type == UNIT:
        reject()
    if pred_cov_type == FULL and rows < 4 * width:
        reject()
    gen = torch.Generator().manual_seed(seed)
    means = 2 * torch.randn(CLASSES, width, generator=gen)

    def draw(count):
        y = torch.arange(CLASSES).repeat_interleave(count)
        x = scale * (means[y] + torch.randn(len(y), width, generator=gen))
        return x.half().float(), y.float()

    (sx, sy), (cx, cy), (x, _) = draw(rows), draw(20), draw(10)
    torch.manual_seed(seed)
    embedding = torch.nn.Linear(width, width)
    torch.nn.init.orthogonal_(embedding.weight)
    embedding = embedding.half().float()
    options = {"pred_cov_type": pred_cov_type, "cov_reg_type": cov_reg_type}
    model = eq.EquineProtonet(embedding, width, **options)
    half = copy.deepcopy(model).half()
    model.update_support(sx, sy, calib_x=cx, calib_y=cy)
    half.update_support(sx.half(), sy, calib_x=cx.half(), calib_y=cy)
    out = half.predict(x.half())
    assert same(out, model.predict(x), HALF_TOLERANCE[pred_cov_type], INF)


FLOAT16_PROTONET = {
    "float16-shared-covariance": (2, 30.0, 96, 1, DIAGONAL, "shared"),
    "float16-full-covariance-overflow": (4, 60.0, 96, 0, FULL, "epsilon"),
    "float16-squared-distance-overflow": (4, 60.0, 10, 0, UNIT, "epsilon"),
}
test_float16_protonet_defects = defects(test_float16_protonet, FLOAT16_PROTONET)


@both_kinds
@given(labels=LABELS)
def test_equivariance(kind, labels):
    """Each row of a batch predicts alone, as a batch of one and (GP) unbatched,
    what it predicts in the batch, within 1e-6 (classes) and 1e-5 (OOD scores), 8
    and 80 float32 epsilons; forward gives predict's classes (the GP's as logits).
    Relabelling a Protonet's classes by an injective map permutes its columns and
    keeps its OOD scores and calibrated temperature."""

    def close(a, b, rows=slice(None), columns=slice(None)):
        assert torch.allclose(a.classes, b.classes[rows][:, columns], rtol=0, atol=1e-6)
        assert torch.allclose(a.ood_scores, b.ood_scores[rows], rtol=0, atol=1e-5)

    model, x, y = trained(kind)
    model.calibrate_temperature(x, y.roll(4))
    batch = x[::15]
    out = model.predict(batch)
    forward = model(batch).softmax(1) if kind == "gp" else model(batch)
    assert torch.equal(forward, out.classes)
    for row, single in enumerate(batch):
        for alone in [single[None]] + [single] * (kind == "gp"):
            close(model.predict(alone), out, slice(row, row + 1))
    if kind == "protonet":
        renamed, columns = copy.deepcopy(model), torch.tensor(labels).argsort()
        for clone, new in (
            (model, y),
            (renamed, torch.tensor(labels)[y.long()].float()),
        ):
            torch.manual_seed(0)
            clone.update_support(x[1::2], new[1::2], calib_x=x[::2], calib_y=new[::2])
            clone.temperature.fill_(1.0)
            clone.calibrate_temperature(x[::2], new.roll(4)[::2])
            assert clone.temperature.item() != 1.0
        close(renamed.predict(x), model.predict(x), columns=columns)
        assert torch.allclose(renamed.temperature, model.temperature, rtol=1e-5)


@both_kinds
@given(rows=st.integers(1, 30), count=st.integers(0, 60), extra=st.integers(0, 2))
def test_one_row_per_example(kind, rows, count, extra):
    """With an embedding model that gives ``count`` rows with ``extra`` more dimensions
    for every batch, predict and forward of ``rows`` examples refuse with a ValueError
    naming one row per example, unless ``count`` is ``rows`` and ``extra`` is 0."""
    model, x, _ = trained(kind)
    model.embedding_model.register_forward_hook(
        lambda module, args, out: out[torch.arange(count) % len(out)].reshape(
            count, *[1] * extra, -1 if count else out.shape[-1]
        )
    )
    for function in (model.predict, model.forward):
        refused = pytest.raises(ValueError, match="one row per example")
        with refused if count != rows or extra else contextlib.nullcontext():
            function(x[:rows])


ONE_ROW = {
    "protonet-embedding-keeps-the-first-row": ("protonet", 5, 1, 0),
    "gp-embedding-keeps-the-first-row": ("gp", 5, 1, 0),
    "gp-embedding-adds-a-dimension": ("gp", 5, 5, 1),
}
test_one_row_per_example_defects = defects(test_one_row_per_example, ONE_ROW)


@given(
    options=st.fixed_dictionaries(COVARIANCES),
    temperature=st.sampled_from([0.5, 1e8]) | st.floats(1e-3, 1e8),
)
def test_temperature_independence(options, temperature):
    """A trained Protonet's OOD scores are the same bits at its calibrated
    temperature, at a generated one from 1e-3 to 1e8, at 1 and without
    ``use_temperature``."""
    try:
        model, x, y = trained("protonet", **options)
    except ValueError:
        reject()
    model.calibrate_temperature(x, y.roll(4))
    assert model.temperature.item() != 1.0
    calibrated = model.predict(x).ood_scores
    for value in (temperature, 1.0):
        model.temperature.fill_(value)
        assert torch.equal(model.predict(x).ood_scores, calibrated)
    model.use_temperature = False
    assert torch.equal(model.predict(x).ood_scores, calibrated)


TEMPERATURE_INDEPENDENCE = {
    "rmd_sqrt-scaled-distances": ({"ood_distance": "rmd_sqrt"}, 0.5),
    "ood-class-from-tied-probabilities": ({}, 1e8),
}
test_temperature_independence_defects = defects(
    test_temperature_independence, TEMPERATURE_INDEPENDENCE
)


@both_kinds
@given(
    rows=st.integers(1, 240),
    scale=st.sampled_from([1e-30, 1e-6, 1.0, 1e6, 1e30]),
    dtype=st.sampled_from([F32, F64, BF16]),
    cov_type=st.sampled_from(eq.CovType),
    hot=st.sampled_from([1.0, 1e8]),
)
def test_range_and_finiteness(kind, rows, scale, dtype, cov_type, hot):
    """Training in each dtype, covariance type and starting temperature on ``rows``
    scaled examples per class is refused (a ValueError or LinAlgError that
    ``assert_refusal`` accepts) or returns a model with finite stored tensors;
    calibrating it is refused with such a ValueError or leaves finite tensors and a
    temperature of at least 1e-3. Its predictions for queries, some too large to
    embed, are valid or refused with such a ValueError."""
    parts = [separable_dataset(seed)[1:] for seed in range(6)]
    x, y = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    x, y = x[y.argsort(stable=True)], y.sort().values
    x, y = (t.view(CLASSES, 240, *t.shape[1:])[:, :rows].flatten(0, 1) for t in (x, y))
    x = x * scale
    options = {"cov_type": cov_type} if kind == "protonet" else {}
    with golden_dtype(dtype):
        try:
            model = BUILD[kind](data=(x, y), init_temperature=hot, **options)[0]
        except (ValueError, torch.linalg.LinAlgError) as error:
            return assert_refusal(error)
        function, valid = entries(kind, model, x, y.to(x.dtype), "")["calibrate"]
        try:
            function(**valid)
        except ValueError as error:
            assert_refusal(error)
        assert all(t.isfinite().all() for t in stored_tensors(model).values())
        assert model.temperature.item() >= 1e-3
        for query in (x, x[:1], -x, x * 1e30, torch.zeros_like(x)):
            try:
                assert_valid(model.predict(query), len(query), CLASSES)
            except ValueError as error:
                assert_refusal(error)


RANGE_AND_FINITENESS = {
    "gp-inputs-scaled-1e30": ("gp", 11, 1e30, F32, UNIT, 1.0),
    "protonet-full-cov-bfloat16": ("protonet", 14, 1.0, BF16, FULL, 1.0),
    "protonet-inputs-scaled-1e-6": ("protonet", 14, 1e-6, F32, UNIT, 1.0),
    "gp-float16-init-temperature": ("gp", 14, 1.0, torch.float16, UNIT, 65519.999),
}
test_range_and_finiteness_defects = defects(
    test_range_and_finiteness, RANGE_AND_FINITENESS
)


@both_kinds
@given(labels=LABELS, start=st.integers(0, 3), step=st.integers(1, 3))
def test_support_equivalence(kind, labels, start, step):
    """A trained model given a generated support predicts, and has the prototypes,
    of a model with its weights that had no support before; its support and its
    outlier KDEs have the new support's labels."""
    model, x, y = trained(kind)
    sx, sy, extra = x[start::step], y[start::step], {"support_size": 5}
    if kind == "protonet":
        sy, extra = torch.tensor(labels)[sy.long()].float(), {"calib_frac": 0.25}
        fresh = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
        fresh.load_state_dict(model.state_dict())
    else:
        fresh = trained(kind, vis_support=False)[0]
    for clone in (model, fresh):
        torch.manual_seed(start)
        clone.update_support(sx, sy, **extra)
    assert same(model.predict(x), fresh.predict(x))
    assert torch.equal(model.get_prototypes(), fresh.get_prototypes())
    kept = getattr(model, "outlier_score_kde", model.get_support())
    assert list(kept) == list(model.get_support()) == sorted(set(sy.long().tolist()))


@both_kinds
@given(
    where=st.integers(0, 999),
    value=st.sampled_from(["drop", "nan", None, 0, -1, 1.5, True, "x", [], {}]),
    fault=st.booleans(),
)
def test_file_robustness(kind, where, value, fault):
    """A saved file with one entry (the one at the path ``where``, or number
    ``where`` of all its entries) dropped, made NaN or replaced by ``value`` (set
    to ``value`` at a path the file lacks) is
    refused (a ValueError or LinAlgError that ``assert_refusal`` accepts) or loads
    into a model with a training summary, outlier KDEs of its support's labels only
    and valid predictions, by each loader; the class's loader loads what
    load_equine_model loads; an I/O error while opening (``fault``) is raised as
    itself; only that file is in the folder."""

    def places(node):
        for key, entry in node.items():
            yield node, key
            if isinstance(entry, dict):
                yield from places(entry)

    model, x, _ = trained(kind)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model.eq")
        model.save(path)
        checkpoint = _model_file.read(path)
        spots = list(places(checkpoint))
        node, key = spots[where % len(spots)] if isinstance(where, int) else ({}, 0)
        if isinstance(where, str):
            *keys, key = [int(k) if k.isdigit() else k for k in where.split("/")]
            node = functools.reduce(lambda inner, k: inner.get(k, {}), keys, checkpoint)
        nan = value == "nan"
        missing = key not in node and (nan or value == "drop")
        if not fault and (missing or nan and not torch.is_tensor(node.get(key))):
            reject()
        if not fault and value == "drop":
            del node[key]
        elif not fault:
            node[key] = poisoned(node[key], NAN) if nan else value
        try:
            _model_file.write(path, checkpoint)
        except ValueError:
            reject()
        error = OSError(errno.EIO, "Input/output error")
        failing = mock.patch.object(_model_file, "safe_open", side_effect=error)
        content, loaded = open(path, "rb").read(), {}
        for load in (eq.EquineGP.load, eq.EquineProtonet.load, eq.load_equine_model):
            try:
                with failing if fault else contextlib.nullcontext():
                    other = load(path)
                    out = other.predict(x)
            except Exception as error:
                wanted = OSError if fault else (ValueError, torch.linalg.LinAlgError)
                assert isinstance(error, wanted), f"raised {error!r}"
                if not fault:
                    assert_refusal(error)
                loaded[load] = False
                continue
            assert not fault
            assert isinstance(other.train_summary["modelType"], str)
            assert_valid(out, len(x), out.classes.shape[1])
            kdes = getattr(other, "outlier_score_kde", None)
            assert kdes is None or set(kdes) <= set(other.get_support())
            loaded[load] = True
        assert loaded[type(model).load] or not loaded[eq.load_equine_model]
        assert os.listdir(folder) == ["model.eq"]
        assert open(path, "rb").read() == content


FILE_ROBUSTNESS = {
    "io-error-while-opening": ("gp", 0, None, True),
    "gp-num-data-none": ("gp", "num_data", None, False),
    "gp-temperature-1e-40": ("gp", "temperature", torch.full((1,), 1e-40), False),
    "embedding-buffer-dtypes-a-list": (
        "protonet",
        "embedding_buffer_dtypes",
        [],
        False,
    ),
    "embedding-buffer-dtypes-int64": (
        "gp",
        "embedding_buffer_dtypes",
        {"mix": "int64"},
        False,
    ),
}
test_file_robustness_defects = defects(test_file_robustness, FILE_ROBUSTNESS)


@both_kinds
@given(seed=st.integers(0, 2**31 - 1))
def test_determinism(kind, seed):
    """Two builds with one seed store and predict the same bits; training further
    gives the same bits whether or not the model had predicted."""
    first, x, y = BUILD[kind](seed=seed)
    second, fresh = BUILD[kind](seed=seed)[0], BUILD[kind](seed=seed)[0]
    assert_same_model(first, second, x)
    for model in (fresh, second):
        call(kind, model, x, y, "train_model", seed)
    assert_same_model(fresh, second, x)


def covariances(groups, kind, shared, epsilon):
    """The covariance matrix of each group of rows: identity, diagonal or full,
    shrunk towards the pooled covariance when ``shared``, plus ``epsilon``."""
    width = groups[0].shape[1]
    if kind == UNIT:
        return [np.eye(width)] * len(groups)
    covs = [np.cov(g.T) if kind == FULL else np.diag(g.var(0, ddof=1)) for g in groups]
    if shared:
        weighted = sum((len(g) - 1) * c for g, c in zip(groups, covs))
        pooled = weighted / (sum(map(len, groups)) - len(groups))
        covs = [(len(g) * c + pooled) / (len(g) + 1) for g, c in zip(groups, covs)]
    return [c + epsilon * np.eye(width) for c in covs]


def distances(rows, means, covs, epsilon):
    """``sqrt(d**2 + epsilon)`` for the Mahalanobis distance ``d`` of each row to
    each mean."""
    gaps = (rows[:, None] - np.stack(means)).swapaxes(0, 1)
    solved = [np.linalg.solve(c, g.T).T for c, g in zip(covs, gaps)]
    return np.sqrt((gaps * np.stack(solved)).sum(-1).T + epsilon)


@pytest.mark.parametrize("kind", [*BUILD, "utils"])
@given(
    options=st.fixed_dictionaries(COVARIANCES),
    seed=st.integers(0, 99),
    rows=st.integers(2, 30),
    dtype=st.sampled_from([F64, F32, torch.float16, BF16]),
)
def test_reference(kind, options, seed, rows, dtype):
    """A float64 model's stored quantities and predictions equal a NumPy reference
    within 1e-8: the Protonet's covariances and class probabilities, and its outlier
    scores, within 1e-8, between scipy's KDE integral at the reference statistic
    moved either way by 1e-6 times one plus its magnitude, for generated covariance
    settings and a support with classes of
    different sizes; the GP's precision matrix. The Brier score and the skill score
    of generated inputs in ``dtype`` equal their definitions on those values within
    1e-8 (float64) or 1e-5, the skill score's uniform forecast held in ``dtype``; the
    Mahalanobis distance of generated inputs equals its definition."""
    close = functools.partial(np.testing.assert_allclose, rtol=1e-8, atol=1e-8)
    rng = np.random.default_rng(seed)
    if kind == "utils":
        p, t = rng.dirichlet(np.ones(CLASSES), rows), rng.integers(0, CLASSES, rows)
        y_hat, y_test = torch.tensor(p).to(dtype), torch.tensor(t)
        p, uniform = y_hat.double().numpy(), torch.tensor(1 / CLASSES, dtype=dtype)
        brier, chance = (
            ((q - np.eye(CLASSES)[t]) ** 2).sum(1).mean() for q in (p, uniform.item())
        )
        tol = dict.fromkeys(["rtol", "atol"], 1e-8 if dtype == F64 else 1e-5)
        close(eq.brier_score(y_hat, y_test), brier, **tol)
        close(eq.brier_skill_score(y_hat, y_test), 1 - brier / chance, **tol)
        x, root = rng.normal(size=(CLASSES, 4, rows)), rng.normal(size=(CLASSES, 4, 4))
        cov = root @ root.swapaxes(1, 2) + np.eye(4)
        nosq = eq.mahalanobis_distance_nosq(torch.tensor(x), torch.tensor(cov))
        return close(nosq, np.einsum("cde,cdf,cfe->ce", x, np.linalg.inv(cov), x))
    try:
        model, x, y = trained(
            kind, dtype=F64, **(options if kind == "protonet" else {})
        )
        if kind == "protonet":
            torch.manual_seed(seed)
            model.update_support(x[rows:], y[rows:], calib_frac=0.2)
    except ValueError:
        reject()
    out = model.predict(x)
    emb = out.embeddings.numpy()
    if kind == "gp":
        ridge = model.model.ridge_penalty * np.eye(emb.shape[1])
        return close(model.model.precision, ridge + emb.T @ emb)
    inner, shared = model.model, options["cov_reg_type"] == "shared"
    groups = [e.numpy() for e in inner.support_embeddings.values()]
    covs = covariances(groups, inner.pred_cov_type, shared, inner.epsilon)
    stored = inner.covariance.numpy()
    close(stored if stored.ndim == 3 else [np.diag(c) for c in stored], covs)
    dist = distances(emb, [g.mean(0) for g in groups], covs, inner.epsilon)
    close(out.classes, np.exp(-dist) / np.exp(-dist).sum(1, keepdims=True))
    pooled = [np.concatenate(groups)]
    spread = covariances(pooled, DIAGONAL, False, inner.epsilon)
    null = distances(emb, [pooled[0].mean(0)], spread, inner.epsilon)[:, 0]
    statistic = dist.min(1)
    if options["relative_mahal"]:
        power = 2 if options["ood_distance"] == "rmd_sq" else 1
        statistic = statistic**power - null**power
    kdes = [model.outlier_score_kde[label] for label in inner.support_embeddings]
    nearest, slack = dist.argmin(1), 1e-6 * (1 + abs(statistic))
    scores = [
        np.array([kdes[c].integrate_box_1d(-np.inf, s) for c, s in zip(nearest, edge)])
        for edge in (statistic - slack, statistic + slack)
    ]
    found = out.ood_scores.numpy()
    assert ((scores[0] - 1e-8 <= found) & (found <= scores[1] + 1e-8)).all()


REFERENCE = {
    "float64-brier-skill-score": ("utils", dict.fromkeys(COVARIANCES), 0, 2, F64),
    "float16-brier-score": ("utils", dict.fromkeys(COVARIANCES), 0, 2, torch.float16),
}
test_reference_defects = defects(test_reference, REFERENCE)
