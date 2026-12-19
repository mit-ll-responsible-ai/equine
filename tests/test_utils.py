# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

import math
import re
import sys
import warnings

import hypothesis.extra.numpy as hnp
import numpy as np
import pytest
import torch
from beartype.roar import BeartypeCallHintParamViolation
from conftest import (
    BasicEmbeddingModel,
    epochs_message,
    lr_message,
    positive_int_message,
)
from golden_data import golden_dtype
from hypothesis import given, settings, strategies as st

import equine as eq
from equine.utils import (
    _cholesky_with_jitter,
    _EpisodeSampler,
    _require_calibration_settings,
    _require_fraction,
)


@st.composite
def support_dataset(draw):
    torch.manual_seed(draw(st.integers(min_value=0, max_value=2**31 - 1)))
    support_sz = draw(st.integers(min_value=2, max_value=25))
    task_count = draw(st.integers(min_value=2, max_value=10))
    tasks = [x for x in range(task_count)]
    dataset_row_count = draw(
        st.integers(min_value=(support_sz + 1) * task_count, max_value=1000)
    )
    dataset_col_count = draw(st.integers(min_value=1, max_value=1000))
    shape = (dataset_row_count, dataset_col_count)
    dataset_x = torch.rand(shape)
    dataset_y = []
    for task in tasks:
        dataset_y += [task] * (support_sz + 1)

    if len(dataset_x) > len(dataset_y):
        pad = (
            torch.randint(0, task_count, (len(dataset_x) - len(dataset_y), 1))
            .flatten()
            .tolist()
        )
        dataset_y += pad

    dataset_y = torch.Tensor(dataset_y)
    way = draw(st.integers(min_value=2, max_value=task_count))

    return dataset_x, dataset_y, support_sz, tasks, way


@given(dataset=support_dataset())
@settings(deadline=None)
def test_generate_support(dataset):
    train_x, train_y, support_sz, tasks, _ = dataset
    support = eq.utils.generate_support(train_x, train_y, support_sz, tasks)
    assert set(support.keys()) == set(tasks)
    for label, examples in support.items():
        assert examples.shape == (support_sz, train_x.shape[1])
        row_idxs = (train_y == label).nonzero().flatten()
        assert all(
            (train_x[row_idxs] == example).all(dim=1).any() for example in examples
        )


@given(dataset=support_dataset())
@settings(deadline=None)
def test_generate_episode(dataset) -> None:
    train_x, train_y, support_sz, tasks, way = dataset
    episode_size = max(len(tasks), train_x.shape[0] // 4)
    support, episode_x, episode_y = eq.utils.generate_episode(
        train_x, train_y, support_sz, way, episode_size
    )
    assert list(support.keys()) == list(range(way))
    assert all(examples.shape[0] == support_sz for examples in support.values())
    assert episode_x.shape[0] == episode_y.shape[0]
    assert episode_x.shape[0] <= episode_size
    assert episode_y.dtype == torch.long
    assert set(episode_y.tolist()) == set(range(way))
    with pytest.raises(ValueError):
        eq.utils.generate_episode(
            train_x, train_y, support_sz, len(tasks) + 1, episode_size
        )


def test_generate_support_refuses_support_size_larger_than_a_class() -> None:
    # Class 0 has three examples; a support of four cannot be drawn from it.
    # Labels are a float tensor; the message names the class as 0.
    x = torch.rand(8, 2)
    y = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1]).float()
    message = (
        "Class 0 has 3 example(s) in train_y; support_size 4 needs at least 4; pass "
        "a support_size of at most 3, or leave class 0 out of selected_labels."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        eq.generate_support(x, y, support_size=4, selected_labels=[0, 1])


@pytest.mark.parametrize(
    ("small", "support_size", "repair"),
    [
        (1, 1, "leave class 2 out of train_x and train_y"),
        (
            3,
            3,
            "pass a support_size of at most 2, or leave class 2 out of train_x "
            "and train_y",
        ),
    ],
)
def test_generate_episode_refuses_a_class_with_too_few_examples_whatever_the_draw(
    small, support_size, repair
) -> None:
    """A class with no more examples than support_size is refused for every seed,
    whichever classes the episode would draw, before any random number is drawn,
    naming the repair; each repair it names gives an episode."""
    x = torch.rand(12 + small, 4)
    y = torch.tensor([0] * 6 + [1] * 6 + [2] * small)
    message = (
        f"Class 2 has {small} examples; an episode needs more than support_size "
        f"({support_size}); {repair}."
    )
    for seed in range(12):
        torch.manual_seed(seed)
        state = torch.get_rng_state()
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            eq.generate_episode(x, y, support_size, way=2, episode_size=4)
        assert torch.equal(torch.get_rng_state(), state)
    kept = y != 2
    repaired = [(x[kept], y[kept], support_size)]
    if small > 1:
        repaired.append((x, y, small - 1))
    for train_x, train_y, size in repaired:
        support, query_x, query_y = eq.generate_episode(
            train_x, train_y, size, way=2, episode_size=4
        )
        assert len(support) == 2 and len(query_x) == len(query_y) > 0


def test_generate_episode_refuses_support_size_larger_than_a_class() -> None:
    x = torch.rand(8, 2)
    y = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1]).float()
    with pytest.raises(ValueError, match="Class 0 has 3 examples"):
        eq.generate_episode(x, y, support_size=4, way=2, episode_size=2)


_ROWS_X = torch.arange(24.0).reshape(12, 2)
_ROWS_Y = torch.tensor([0] * 4 + [1] * 4 + [2] * 4)


def _rows_of(train_y, labels):
    return {label: torch.argwhere(train_y == label).reshape(-1) for label in labels}


def _same_length_message(x_name, x_rows, y_name, y_labels):
    return (
        f"{x_name} has {x_rows} row(s) and {y_name} {y_labels} label(s); give "
        "one label per row."
    )


def _no_row_dimension_message(name):
    return (
        f"{name} must have a row dimension; got shape (); pass a tensor with one "
        "entry per row along its first dimension."
    )


def _on_meta_message(name, other):
    return (
        f"{name} (meta) and {other} (cpu) are on different devices; put {name} on cpu."
    )


def _entry_message(got):
    return (
        "shuffled_indexes[0] must be a 1-D tensor of int64 or int32 row positions of "
        f"train_x from 0 to 11, its first support_size (2) distinct; got {got}."
    )


@pytest.mark.parametrize(
    ("changes", "message", "repair"),
    [
        pytest.param(
            {"support_size": 0},
            positive_int_message("support_size", "int 0"),
            {"support_size": 2},
            id="support_size=0",
        ),
        pytest.param(
            {"support_size": -1},
            positive_int_message("support_size", "int -1"),
            {"support_size": 2},
            id="support_size=-1",
        ),
        pytest.param(
            {"support_size": True},
            positive_int_message("support_size", "bool"),
            {"support_size": 1},
            id="support_size=True",
        ),
        pytest.param(
            {"selected_labels": []},
            "selected_labels is empty; give at least one label of train_y.",
            {"selected_labels": [0, 1, 2]},
            id="no-selected-labels",
        ),
        pytest.param(
            {"selected_labels": [0, 1, 0]},
            "selected_labels holds 0 more than once; give each label once.",
            {"selected_labels": [0, 1]},
            id="a-repeated-label",
        ),
        pytest.param(
            {"train_x": torch.arange(28.0).reshape(14, 2)},
            _same_length_message("train_x", 14, "train_y", 12),
            {"train_y": torch.tensor([0] * 4 + [1] * 4 + [2] * 6)},
            id="train_x-longer",
        ),
        pytest.param(
            {"train_x": torch.tensor(0.0)},
            _no_row_dimension_message("train_x"),
            {"train_x": _ROWS_X},
            id="0-d-train_x",
        ),
        pytest.param(
            {"train_x": _ROWS_X[:8]},
            _same_length_message("train_x", 8, "train_y", 12),
            {"train_y": _ROWS_Y[:8], "selected_labels": [0, 1]},
            id="train_x-shorter",
        ),
        pytest.param(
            {
                "train_y": torch.tensor([0.5] * 4 + [0.75] * 4 + [1.0] * 4),
                "selected_labels": [0.5, 0.75, 1.0],
            },
            "train_y must be whole numbers, got 0.5.",
            {"train_y": _ROWS_Y.float(), "selected_labels": [0.0, 1.0, 2.0]},
            id="fractional-labels",
        ),
        pytest.param(
            {"train_y": _ROWS_Y.reshape(12, 1)},
            "train_y must be 1-D, got shape (12, 1).",
            {"train_y": _ROWS_Y},
            id="2-d-train_y",
        ),
        pytest.param(
            {"support_size": 5},
            "Class 0 has 4 example(s) in train_y; support_size 5 needs at least 5; "
            "pass a support_size of at most 4, or leave class 0 out of "
            "selected_labels.",
            {"support_size": 4},
            id="support_size-above-a-class",
        ),
        pytest.param(
            {"selected_labels": [0, 1, 3]},
            "Class 3 has 0 example(s) in train_y; support_size 2 needs at least 2; "
            "leave class 3 out of selected_labels.",
            {"selected_labels": [0, 1, 2]},
            id="a-label-without-examples",
        ),
        pytest.param(
            {
                "shuffled_indexes": {
                    **_rows_of(_ROWS_Y, [0, 1, 2]),
                    1: _rows_of(_ROWS_Y, [1])[1][:1],
                }
            },
            "shuffled_indexes[1] holds 1 index(es); support_size 2 needs at least 2; "
            "give it at least 2 indexes, or pass a smaller support_size.",
            {"shuffled_indexes": _rows_of(_ROWS_Y, [0, 1, 2])},
            id="shuffled_indexes-entry-too-short",
        ),
        pytest.param(
            {"shuffled_indexes": _rows_of(_ROWS_Y, [0, 1])},
            "shuffled_indexes must hold one entry per label in selected_labels "
            "([0, 1, 2]); got entries for [0, 1].",
            {"shuffled_indexes": _rows_of(_ROWS_Y, [0, 1, 2])},
            id="shuffled_indexes-missing-a-label",
        ),
        pytest.param(
            {
                "shuffled_indexes": {
                    **_rows_of(_ROWS_Y, [0, 1]),
                    5: _rows_of(_ROWS_Y, [2])[2],
                }
            },
            "shuffled_indexes must hold one entry per label in selected_labels "
            "([0, 1, 2]); got entries for [0, 1, 5].",
            {"shuffled_indexes": _rows_of(_ROWS_Y, [0, 1, 2])},
            id="shuffled_indexes-with-a-wrong-key",
        ),
        pytest.param(
            {
                "selected_labels": [0, 1],
                "shuffled_indexes": _rows_of(_ROWS_Y, [0, 1, 2]),
            },
            "shuffled_indexes must hold one entry per label in selected_labels "
            "([0, 1]); got entries for [0, 1, 2].",
            {"shuffled_indexes": _rows_of(_ROWS_Y, [0, 1])},
            id="shuffled_indexes-with-another-label",
        ),
        pytest.param(
            {"train_y": _ROWS_Y.float().to("meta")},
            _on_meta_message("train_y", "train_x"),
            {"train_y": _ROWS_Y.float()},
            id="train_y-on-another-device",
        ),
        *[
            pytest.param(
                {"shuffled_indexes": {**_rows_of(_ROWS_Y, [0, 1, 2]), 0: entry}},
                message,
                {"shuffled_indexes": {**_rows_of(_ROWS_Y, [0, 1, 2]), 0: repaired}},
                id=f"shuffled_indexes-{name}",
            )
            for name, entry, message, repaired in (
                (
                    "on-another-device",
                    torch.tensor([0, 1], device="meta"),
                    _on_meta_message("shuffled_indexes[0]", "train_y"),
                    torch.tensor([0, 1]),
                ),
                (
                    "repeating-in-its-head",
                    torch.tensor([0, 0, 1]),
                    _entry_message("torch.int64 [0, 0, 1]"),
                    torch.tensor([0, 1, 1]),
                ),
                (
                    "past-the-last-row",
                    torch.tensor([0, 1, 12]),
                    _entry_message("torch.int64 [0, 1, 12]"),
                    torch.tensor([0, 1, 3]),
                ),
                (
                    "negative",
                    torch.tensor([0, 1, -1]),
                    _entry_message("torch.int64 [0, 1, -1]"),
                    torch.tensor([0, 1]),
                ),
                (
                    "of-floats",
                    torch.tensor([0.0, 1.0]),
                    _entry_message("torch.float32 [0.0, 1.0]"),
                    torch.tensor([0, 1], dtype=torch.int32),
                ),
                (
                    "2-d",
                    torch.tensor([[0, 1], [2, 3]]),
                    _entry_message("torch.int64 [[0, 1], [2, 3]]"),
                    torch.tensor([0, 1, 2, 3]),
                ),
            )
        ],
    ],
)
def test_generate_support_refuses_bad_input(changes, message, repair) -> None:
    """Each refusal names the argument, draws no random numbers and leaves the
    inputs unchanged; the call its message asks for draws the support."""
    args = {
        "train_x": _ROWS_X,
        "train_y": _ROWS_Y,
        "support_size": 2,
        "selected_labels": [0, 1, 2],
        "shuffled_indexes": None,
        **changes,
    }
    tensors = [
        args["train_x"],
        args["train_y"],
        *(args["shuffled_indexes"] or {}).values(),
    ]
    before = [tensor.clone() for tensor in tensors]
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match=re.escape(message)):
        eq.generate_support(**args)
    assert torch.equal(torch.get_rng_state(), rng), "the refusal drew random numbers"
    assert all(t.is_meta or torch.equal(t, b) for t, b in zip(tensors, before))

    args.update(repair)
    support = eq.generate_support(**args)
    assert list(support) == [int(label) for label in args["selected_labels"]]
    assert all(len(rows) == args["support_size"] for rows in support.values())


@pytest.mark.parametrize(
    ("train_y", "support_size"),
    [([0, 0, 0, 0], 4), ([0, 1, 2], 1)],
    ids=["support_size-equal-to-the-rows", "as-many-labels-as-rows"],
)
def test_generate_support_accepts_a_support_of_every_row(train_y, support_size) -> None:
    """A support may take every row of ``train_x``."""
    train_x = torch.arange(2.0 * len(train_y)).reshape(-1, 2)
    labels = sorted(set(train_y))
    support = eq.generate_support(train_x, torch.tensor(train_y), support_size, labels)
    assert list(support) == labels
    rows = torch.cat(list(support.values()))
    assert sorted(rows[:, 0].tolist()) == train_x[:, 0].tolist()


@pytest.mark.parametrize(
    ("error", "message"),
    [
        pytest.param(
            BeartypeCallHintParamViolation,
            None,
            marks=pytest.mark.contracts,
            id="contracts-on",
        ),
        pytest.param(
            ValueError,
            "shuffled_indexes[0] must be a torch.Tensor; got list.",
            marks=pytest.mark.skipif(
                __debug__, reason="beartype refuses a list entry first"
            ),
            id="python-O",
        ),
    ],
)
def test_generate_support_refuses_shuffled_indexes_of_lists(error, message) -> None:
    """Entries that are lists are a type error while contracts are on and a
    ``ValueError`` under python -O; the tensors the message asks for draw the
    support."""
    rows = _rows_of(_ROWS_Y, [0, 1, 2])
    lists = {label: entry.tolist() for label, entry in rows.items()}
    with pytest.raises(error, match=None if message is None else re.escape(message)):
        eq.generate_support(_ROWS_X, _ROWS_Y, 2, [0, 1, 2], lists)
    assert list(eq.generate_support(_ROWS_X, _ROWS_Y, 2, [0, 1, 2], rows)) == [0, 1, 2]


@pytest.mark.parametrize(
    ("changes", "message", "repair"),
    [
        pytest.param(
            {"support_size": 0},
            positive_int_message("support_size", "int 0"),
            {"support_size": 1},
            id="support_size=0",
        ),
        pytest.param(
            {"support_size": -1},
            positive_int_message("support_size", "int -1"),
            {"support_size": 2},
            id="support_size=-1",
        ),
        pytest.param(
            {"support_size": True},
            positive_int_message("support_size", "bool"),
            {"support_size": 1},
            id="support_size=True",
        ),
        pytest.param(
            {"way": 0}, positive_int_message("way", "int 0"), {"way": 2}, id="way=0"
        ),
        pytest.param(
            {"way": -1}, positive_int_message("way", "int -1"), {"way": 2}, id="way=-1"
        ),
        pytest.param(
            {"episode_size": 0},
            positive_int_message("episode_size", "int 0"),
            {"episode_size": 6},
            id="episode_size=0",
        ),
        pytest.param(
            {"episode_size": -3},
            positive_int_message("episode_size", "int -3"),
            {"episode_size": 6},
            id="episode_size=-3",
        ),
        pytest.param(
            {"train_x": _ROWS_X[:, 0]},
            "train_x must have a row dimension and at least one feature dimension; "
            "got shape (12,).",
            {"train_x": _ROWS_X[:, :1]},
            id="1-d-train_x",
        ),
        pytest.param(
            {"train_x": torch.arange(30.0).reshape(15, 2)},
            _same_length_message("train_x", 15, "train_y", 12),
            {"train_y": torch.tensor([0] * 4 + [1] * 4 + [2] * 7)},
            id="train_x-longer",
        ),
        pytest.param(
            {"train_x": _ROWS_X[:11]},
            _same_length_message("train_x", 11, "train_y", 12),
            {"train_y": _ROWS_Y[:11]},
            id="train_x-shorter",
        ),
        pytest.param(
            {"train_y": _ROWS_Y.reshape(12, 1)},
            "train_y must be 1-D, got shape (12, 1).",
            {"train_y": _ROWS_Y},
            id="2-d-train_y",
        ),
        pytest.param(
            {"train_y": _ROWS_Y + 0.5},
            "train_y must be whole numbers, got 0.5.",
            {"train_y": _ROWS_Y.float()},
            id="fractional-labels",
        ),
        pytest.param(
            {"train_y": _ROWS_Y.to("meta")},
            _on_meta_message("train_y", "train_x"),
            {"train_y": _ROWS_Y},
            id="train_y-on-another-device",
        ),
    ],
)
def test_generate_episode_refuses_bad_input(changes, message, repair) -> None:
    """Each refusal names the argument, draws no random numbers and leaves the
    inputs unchanged; the call its message asks for draws the episode."""
    args = {
        "train_x": _ROWS_X,
        "train_y": _ROWS_Y,
        "support_size": 2,
        "way": 2,
        "episode_size": 6,
        **changes,
    }
    before = [args["train_x"].clone(), args["train_y"].clone()]
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match=re.escape(message)):
        eq.generate_episode(**args)
    assert torch.equal(torch.get_rng_state(), rng), "the refusal drew random numbers"
    assert torch.equal(args["train_x"], before[0])
    assert args["train_y"].is_meta or torch.equal(args["train_y"], before[1])

    args.update(repair)
    support, query_x, query_y = eq.generate_episode(**args)
    assert list(support) == list(range(args["way"]))
    assert all(len(rows) == args["support_size"] for rows in support.values())
    assert len(query_x) == len(query_y) > 0


def test_generate_episode_accepts_a_support_of_one_example() -> None:
    """``support_size=1`` draws one support example per selected class, from that
    class, and fills the queries from the rest."""
    train_x, train_y = _indexed_rows(torch.long)
    torch.manual_seed(0)
    support, query_x, query_y = eq.generate_episode(train_x, train_y, 1, 2, 6)
    assert list(support) == [0, 1]
    assert all(rows.shape == (1, 1) for rows in support.values())
    assert query_x.shape == (6, 1)
    assert query_y.tolist() == [0, 0, 0, 1, 1, 1]
    for position in (0, 1):
        support_label = train_y[support[position][0, 0]]
        query_labels = train_y[query_x[query_y == position, 0]]
        assert (query_labels == support_label).all()


@st.composite
def draw_two_tensors(draw: st.DrawFn) -> tuple[torch.Tensor, torch.Tensor]:
    num_classes = draw(st.integers(min_value=2, max_value=128))
    num_examples = draw(st.integers(min_value=2, max_value=100))
    yh = draw(
        hnp.arrays(
            shape=st.just((num_examples, num_classes)),
            dtype=np.float32,
            elements=st.floats(
                allow_nan=False,
                allow_infinity=False,
                width=32,
                min_value=9.9999998245167e-15,
                max_value=1.0,
            ),
        ).map(lambda arr: torch.tensor(arr, dtype=torch.float32))
    )
    yh = yh / yh.sum(dim=1).unsqueeze(-1)
    true_class = draw(
        st.lists(
            st.integers(min_value=0, max_value=num_classes - 1),
            min_size=num_examples,
            max_size=num_examples,
        ).map(lambda lst: torch.as_tensor(lst, dtype=torch.int64))
    )
    return yh, true_class


@pytest.mark.parametrize(
    "metric, in_bounds",
    [
        (eq.utils.brier_score, lambda value: value >= 0.0),
        (eq.utils.brier_skill_score, lambda value: value <= 1.0),
        (eq.utils.expected_calibration_error, lambda value: value <= 1.0),
    ],
    ids=["brier", "brier-skill", "ece"],
)
@given(two_tensors=draw_two_tensors())
@settings(deadline=None)
def test_metric_bounds(metric, in_bounds, two_tensors) -> None:
    yh, yt = two_tensors
    assert in_bounds(metric(yh, yt))
    assert in_bounds(metric(yh, yt.int()))  # int32 labels as well as int64


_EMPTY = "y_hat and y_test are empty; pass at least one example."
_X4 = torch.zeros(4, 2)


@pytest.mark.parametrize(
    "function, refused, repaired, message",
    [
        (
            eq.brier_score,
            (torch.empty(0, 3), torch.empty(0)),
            (torch.full((1, 3), 1 / 3), torch.zeros(1)),
            _EMPTY,
        ),
        (
            eq.expected_calibration_error,
            (torch.empty(0, 3), torch.empty(0)),
            (torch.full((1, 3), 1 / 3), torch.zeros(1)),
            _EMPTY,
        ),
        (
            eq.brier_skill_score,
            (torch.ones(4, 1), torch.zeros(4)),
            (torch.full((4, 2), 0.5), torch.tensor([0, 1, 0, 1])),
            "pass the probabilities of 2 classes or more",
        ),
        (
            eq.utils.stratified_train_test_split,
            (_X4, torch.tensor([0.0, 0.0, 1.0, math.nan]), 0.5),
            (_X4, torch.tensor([0.0, 0.0, 1.0, 1.0]), 0.5),
            "pass Y without NaN",
        ),
    ],
    ids=["brier_score-empty", "ece-empty", "brier_skill_score-one-class", "split-nan"],
)
def test_metrics_and_split_refuse_what_they_cannot_score_naming_the_repair(
    function, refused, repaired, message
) -> None:
    """Both inputs of a metric empty, ``brier_skill_score`` with one class and a NaN
    label of ``stratified_train_test_split`` raise ``ValueError`` naming the repair,
    with contracts on or off; the repaired call returns its result."""
    with pytest.raises(ValueError, match=re.escape(message)):
        function(*refused)
    result = function(*repaired)
    if function is eq.utils.stratified_train_test_split:
        assert sum(len(part) for part in result[:2]) == len(repaired[0])
    else:
        assert math.isfinite(result)


@pytest.mark.parametrize(
    "metric",
    [eq.brier_score, eq.brier_skill_score, eq.expected_calibration_error],
    ids=["brier_score", "brier_skill_score", "expected_calibration_error"],
)
@pytest.mark.parametrize(
    ("rows", "labels"),
    [(10, (1,)), (1, (10,)), (10, (8,)), (1, ()), (None, (1,))],
    ids=[
        "10-rows-1-label",
        "1-row-10-labels",
        "10-rows-8-labels",
        "0-d-y_test",
        "0-d-y_hat",
    ],
)
def test_metrics_refuse_a_label_count_other_than_the_rows(metric, rows, labels) -> None:
    """Each metric refuses ``y_test`` without one label per row of ``y_hat``, and a
    0-d ``y_hat`` or ``y_test``, and leaves its inputs unchanged; one row of
    probabilities per label gives a finite value."""
    torch.manual_seed(0)
    if rows is None:
        y_hat = torch.tensor(0.5)
        message = _no_row_dimension_message("y_hat")
    else:
        y_hat = torch.softmax(torch.randn(rows, 3), dim=1)
        message = (
            _same_length_message("y_hat", rows, "y_test", labels[0])
            if labels
            else _no_row_dimension_message("y_test")
        )
    y_test = torch.randint(0, 3, labels)
    y_hat_before, y_test_before = y_hat.clone(), y_test.clone()
    with pytest.raises(ValueError, match=re.escape(message)):
        metric(y_hat, y_test)
    assert torch.equal(y_hat, y_hat_before)
    assert torch.equal(y_test, y_test_before)

    if rows is None:
        y_hat = torch.softmax(torch.randn(len(y_test), 3), dim=1)
    assert math.isfinite(metric(y_hat, torch.randint(0, 3, (len(y_hat),))))


@pytest.mark.parametrize(
    ("train_y", "repair"),
    [
        pytest.param(
            torch.nn.functional.one_hot(torch.arange(6) % 3, 3),
            lambda y: y.argmax(dim=1),
            id="one-hot",
        ),
        pytest.param(
            torch.zeros(0, dtype=torch.long), lambda y: torch.arange(6) % 3, id="empty"
        ),
        pytest.param(torch.tensor(2), lambda y: y.reshape(1), id="0-d"),
    ],
)
def test_generate_train_summary_refuses_labels_that_are_not_1d_or_hold_none(
    train_y, repair
) -> None:
    """Labels that are not 1-D, or no labels, are refused with the labels unchanged;
    the labels the message asks for are counted."""
    model = eq.EquineProtonet(BasicEmbeddingModel(2, 3), 3)
    before = train_y.clone()
    message = (
        "train_y must be a 1-D tensor with at least one label; got shape "
        f"{tuple(train_y.shape)}."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        eq.generate_train_summary(model, train_y, "today")
    assert torch.equal(train_y, before)

    fixed = repair(train_y)
    summary = eq.generate_train_summary(model, fixed, "today")
    labels, counts = torch.unique(fixed, return_counts=True)
    assert summary["numTrainExamples"] == [
        {"label": label, "numExamples": count}
        for label, count in zip(labels.tolist(), counts.tolist())
    ]


@given(draw_two_tensors())
@settings(deadline=None)
def test_metric_summary(two_tensors) -> None:
    yh, yt = two_tensors
    eq_out = eq.EquineOutput(yh, torch.ones(yt.size()), torch.ones(yt.size()))
    metrics = eq.utils.generate_model_metrics(eq_out, yt)
    assert "accuracy" in metrics
    assert "microF1Score" in metrics
    assert "brierScore" in metrics
    assert "brierSkillScore" in metrics
    assert "expectedCalibrationError" in metrics


EPS = 1e-4


@pytest.mark.parametrize(
    "cov, target",
    [
        (torch.eye(10) * (1 + EPS), 10 / (1 + EPS)),
        (torch.diag(torch.tensor([1 + EPS] + [EPS] * 9)), 9 / EPS + 1 / (1 + EPS)),
        (
            torch.eye(10) * EPS + torch.ones(10, 10),
            10 / EPS - 100 / (EPS**2 + EPS * 10),
        ),
    ],
    ids=["identity", "one-unit-variance", "ones-plus-ridge"],
)
def test_mahalanobis(cov, target):
    dist = eq.mahalanobis_distance_nosq(torch.ones((10, 1)), cov.unsqueeze(0))
    assert torch.isclose(dist[0, 0], torch.tensor(target, dtype=dist.dtype))


_SPLIT_X = torch.arange(20.0).unsqueeze(1)
_SPLIT_Y = torch.tensor([0] * 10 + [1] * 10)


@pytest.mark.parametrize(
    ("changes", "message", "repair"),
    [
        pytest.param(
            {"X": torch.arange(22.0).unsqueeze(1)},
            _same_length_message("X", 22, "Y", 20),
            {"Y": torch.tensor([0] * 11 + [1] * 11)},
            id="X-longer",
        ),
        pytest.param(
            {"X": _SPLIT_X[:18]},
            _same_length_message("X", 18, "Y", 20),
            {"Y": _SPLIT_Y[:18]},
            id="X-shorter",
        ),
        pytest.param(
            {"Y": torch.tensor(0)},
            _no_row_dimension_message("Y"),
            {"Y": _SPLIT_Y},
            id="0-d-Y",
        ),
        pytest.param(
            {"X": torch.tensor(0.0)},
            _no_row_dimension_message("X"),
            {"X": _SPLIT_X},
            id="0-d-X",
        ),
        pytest.param(
            {"Y": _SPLIT_Y.to("meta")},
            _on_meta_message("Y", "X"),
            {"Y": _SPLIT_Y},
            id="Y-on-another-device",
        ),
        *[
            pytest.param(
                {"test_size": test_size},
                "test_size must be a number strictly between 0 and 1; got "
                f"{test_size!r}.",
                {"test_size": 0.25},
                id=f"test_size={test_size}",
            )
            for test_size in (0.0, 1.0, 1.5, -0.25, math.nan, math.inf)
        ],
    ],
)
def test_stratified_split_refuses_bad_input(changes, message, repair) -> None:
    """Each refusal names the argument, draws no random numbers and leaves the
    inputs unchanged; the call its message asks for splits every class."""
    args = {"X": _SPLIT_X, "Y": _SPLIT_Y, "test_size": 0.25, **changes}
    before = {key: value.clone() for key, value in args.items() if key != "test_size"}
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match=re.escape(message)):
        eq.utils.stratified_train_test_split(**args)
    assert torch.equal(torch.get_rng_state(), rng), "the refusal drew random numbers"
    assert all(v.is_meta or torch.equal(args[k], v) for k, v in before.items())

    args.update(repair)
    train_x, test_x, train_y, test_y = eq.utils.stratified_train_test_split(**args)
    assert len(train_x) + len(test_x) == len(args["X"])
    assert set(train_y.tolist()) == set(test_y.tolist()) == {0, 1}


@pytest.mark.parametrize(
    ("test_size", "error", "message"),
    [
        *[
            pytest.param(
                test_size,
                BeartypeCallHintParamViolation,
                None,
                marks=pytest.mark.contracts,
                id=f"int-{test_size}-contracts-on",
            )
            for test_size in (0, 1)
        ],
        *[
            pytest.param(
                test_size,
                ValueError,
                "test_size must be a number strictly between 0 and 1; got "
                f"{test_size}.",
                marks=pytest.mark.skipif(
                    __debug__, reason="beartype refuses an int test_size first"
                ),
                id=f"int-{test_size}-python-O",
            )
            for test_size in (0, 1)
        ],
    ],
)
def test_stratified_split_refuses_an_int_test_size(test_size, error, message) -> None:
    """An int ``test_size`` is a type error while contracts are on and a
    ``ValueError`` under python -O, with no random draw; the float the message asks
    for splits every class."""
    rng = torch.get_rng_state()
    with pytest.raises(error, match=None if message is None else re.escape(message)):
        eq.utils.stratified_train_test_split(_SPLIT_X, _SPLIT_Y, test_size)
    assert torch.equal(torch.get_rng_state(), rng), "the refusal drew random numbers"

    _, _, train_y, test_y = eq.utils.stratified_train_test_split(
        _SPLIT_X, _SPLIT_Y, 0.25
    )
    assert set(train_y.tolist()) == set(test_y.tolist()) == {0, 1}


@pytest.mark.parametrize(
    "value",
    [True, "0.25", None, torch.tensor(0.25), 1, 0, -0.5, math.nan],
    ids=["bool", "str", "None", "tensor", "int-1", "int-0", "negative", "nan"],
)
def test_require_fraction_refuses_what_is_not_a_number_between_0_and_1(
    value,
) -> None:
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"calib_frac must be a number strictly between 0 and 1; got {value!r}."
        ),
    ):
        _require_fraction(value, "calib_frac")
    assert _require_fraction(0.25, "calib_frac") is None


@pytest.mark.parametrize(
    ("epochs", "lr", "message"),
    [
        *[
            pytest.param(value, 0.01, epochs_message(shown), id=f"epochs-{name}")
            for value, shown, name in (
                (-1, "int -1", "negative"),
                (True, "bool", "bool"),
                (1.0, "float", "float"),
                ("1", "str", "str"),
                (None, "NoneType", "None"),
            )
        ],
        *[
            pytest.param(1, value, lr_message(value), id=f"lr-{name}")
            for value, name in (
                (0, "int-0"),
                (1, "int-1"),
                (0.0, "zero"),
                (-0.5, "negative"),
                (math.nan, "nan"),
                (math.inf, "inf"),
                (True, "bool"),
                ("0.01", "str"),
                (None, "None"),
                (torch.tensor(0.01), "tensor"),
            )
        ],
    ],
)
def test_require_calibration_settings_refuses_what_is_not_a_count_and_a_rate(
    epochs, lr, message
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        _require_calibration_settings(epochs, lr, torch.float32)
    assert _require_calibration_settings(0, 0.01, torch.float32) is None
    assert _require_calibration_settings(2, 1.0, torch.float32) is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_require_calibration_settings_refuses_a_first_adam_step_past_the_dtype(dtype):
    """calibration_lr is refused when Adam's first step size, calibration_lr / (1 -
    0.9), exceeds the largest value of the temperature's dtype."""
    bound = torch.finfo(dtype).max * (1 - 0.9)
    assert _require_calibration_settings(1, bound * 0.99, dtype) is None
    with pytest.raises(ValueError, match=r"^calibration_lr \(.*\) is too large for a"):
        _require_calibration_settings(1, bound * 1.01, dtype)


def test_stratified_split_imbalanced_classes():
    X = torch.arange(50).float().unsqueeze(1)
    Y = torch.cat(
        [torch.zeros(45, dtype=torch.long), torch.ones(5, dtype=torch.long)]
    )  # Imbalanced

    _, _, train_y, test_y = eq.utils.stratified_train_test_split(X, Y, test_size=0.2)

    # Check that minority class is present in both splits
    assert (train_y == 1).sum().item() > 0
    assert (test_y == 1).sum().item() > 0

    # Verify counts
    total_counts = torch.tensor([(Y == cls).sum().item() for cls in torch.unique(Y)])
    expected_test_counts = (total_counts.float() * 0.2).round().long()
    expected_train_counts = total_counts - expected_test_counts

    actual_train_counts = torch.tensor(
        [(train_y == cls).sum().item() for cls in torch.unique(Y)]
    )
    actual_test_counts = torch.tensor(
        [(test_y == cls).sum().item() for cls in torch.unique(Y)]
    )

    assert torch.all(actual_train_counts == expected_train_counts)
    assert torch.all(actual_test_counts == expected_test_counts)


def _probs(rows):
    return torch.tensor(rows, dtype=torch.float32)


def test_brier_score_known_values() -> None:
    # brier_score = mean over rows of sum_j (f_ij - o_ij)^2, o = one-hot(y)
    y = torch.tensor([0, 1, 2])
    # perfect one-hot predictions -> every term is 0
    assert eq.utils.brier_score(
        _probs([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), y
    ) == pytest.approx(0.0)
    # uniform over K classes: (1 - 1/K)^2 + (K-1)(1/K)^2 = (K-1)/K per row
    k = 3
    assert eq.utils.brier_score(_probs([[1 / k] * k] * 3), y) == pytest.approx(
        (k - 1) / k, abs=1e-6
    )
    # confidently wrong: (0-1)^2 + (1-0)^2 = 2 per row
    assert eq.utils.brier_score(
        _probs([[0, 1, 0], [0, 0, 1], [1, 0, 0]]), y
    ) == pytest.approx(2.0)
    # float16: 69999 squared errors of 1 sum past float16's largest value
    wide = torch.ones(1, 70000, dtype=torch.float16)
    assert eq.utils.brier_score(wide, torch.tensor([0])) == 69999.0
    # float32: summed in float32, bit for bit
    gen = torch.Generator().manual_seed(0)
    p = torch.rand(5, 7, generator=gen)
    labels = torch.tensor([0, 1, 2, 3, 4])
    in_float32 = torch.mean(torch.sum((p - torch.eye(7)[labels]) ** 2, dim=1)).item()
    assert eq.utils.brier_score(p, labels) == in_float32
    # float64: summed in float64, bit for bit
    p = torch.rand(5, 7, dtype=torch.float64, generator=gen)
    one_hot = torch.eye(7, dtype=torch.float64)[labels]
    in_float64 = torch.mean(torch.sum((p - one_hot) ** 2, dim=1)).item()
    assert eq.utils.brier_score(p, labels) == in_float64


def test_brier_skill_score_known_values() -> None:
    # brier_skill_score = 1 - BS / BS_ref, where the reference forecast is the
    # uniform guess 1/K for every class, so BS_ref = (K-1)/K = 2/3 for K=3.
    y = torch.tensor([0, 1, 2])
    # perfect: BS=0 -> 1 - 0 = 1
    assert eq.utils.brier_skill_score(
        _probs([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), y
    ) == pytest.approx(1.0, abs=1e-6)
    # uniform: BS=BS_ref -> 1 - 1 = 0 (no skill over the reference)
    assert eq.utils.brier_skill_score(_probs([[1 / 3] * 3] * 3), y) == pytest.approx(
        0.0, abs=1e-6
    )
    # confidently wrong: BS=2 -> 1 - 2 / (2/3) = 1 - 3 = -2
    assert eq.utils.brier_skill_score(
        _probs([[0, 1, 0], [0, 0, 1], [1, 0, 0]]), y
    ) == pytest.approx(-2.0, abs=1e-6)
    # imbalanced labels: rows with y=0 score 0.3^2 + 0.2^2 + 0.1^2 = 0.14 and the
    # y=1 row 0.7^2 + 0.8^2 + 0.1^2 = 1.14, so BS = 0.39 -> 1 - 0.39 / (2/3) = 0.415
    # (a class-frequency reference, BS_ref = 0.375, would give -0.04)
    assert eq.utils.brier_skill_score(
        _probs([[0.7, 0.2, 0.1]] * 4), torch.tensor([0, 0, 0, 1])
    ) == pytest.approx(0.415, abs=1e-6)


def test_expected_calibration_error_known_values() -> None:
    # ECE (torchmetrics MulticlassCalibrationError, n_bins=25, norm="l1") bins
    # rows by max probability and sums |accuracy_bin - confidence_bin| weighted
    # by the fraction of rows in the bin. The first three cases put all rows in
    # a single bin, so ECE = |accuracy - confidence| of that bin.
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    # confidence 1, accuracy 1 -> 0
    right = torch.nn.functional.one_hot(y, 2).float()
    assert eq.utils.expected_calibration_error(right, y) == pytest.approx(0.0, abs=1e-6)
    # confidence 1, accuracy 0 -> 1
    wrong = torch.nn.functional.one_hot(1 - y, 2).float()
    assert eq.utils.expected_calibration_error(wrong, y) == pytest.approx(1.0, abs=1e-6)
    # confidence 0.6 on every row, 6 of 10 right -> |0.6 - 0.6| = 0
    calibrated = _probs([[0.6, 0.4]] * 10)
    y_cal = torch.tensor([0] * 6 + [1] * 4)
    assert eq.utils.expected_calibration_error(calibrated, y_cal) == pytest.approx(
        0.0, abs=1e-6
    )
    # two bins of 5 rows: confidence 0.9 with accuracy 1, and confidence 0.6
    # with accuracy 1/5 -> 0.5 * |1 - 0.9| + 0.5 * |0.2 - 0.6| = 0.25
    # (one pooled bin would give |0.6 - 0.75| = 0.15)
    two_bins = _probs([[0.9, 0.1]] * 5 + [[0.6, 0.4]] * 5)
    y_two = torch.tensor([0] * 5 + [0, 1, 1, 1, 1])
    assert eq.utils.expected_calibration_error(two_bins, y_two) == pytest.approx(
        0.25, abs=1e-6
    )
    # logits, finite and outside [0, 1], score as their softmax
    logits = torch.tensor([[2.0, -1.0], [0.5, 3.0]] * 5)
    assert eq.utils.expected_calibration_error(logits, y) == pytest.approx(
        eq.utils.expected_calibration_error(logits.softmax(1), y), abs=1e-6
    )


@pytest.mark.parametrize(
    "metric", ["brier_score", "brier_skill_score", "expected_calibration_error"]
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_the_metrics_refuse_a_y_hat_that_is_not_finite(metric, value) -> None:
    y_hat = torch.full((4, 3), 1 / 3)
    y_hat[0, 0] = value
    with pytest.raises(ValueError, match="^y_hat holds NaN or infinite values; "):
        getattr(eq.utils, metric)(y_hat, torch.tensor([0, 1, 2, 0]))


def test_mahalanobis_computes_a_half_precision_cov_in_float32() -> None:
    x, root = torch.randn(2, 3, 5), torch.randn(2, 3, 3)
    cov = root @ root.mT + torch.eye(3)
    for dtype in (torch.float16, torch.bfloat16):
        half = eq.utils.mahalanobis_distance_nosq(x.to(dtype), cov.to(dtype))
        wide = eq.utils.mahalanobis_distance_nosq(
            x.to(dtype).float(), cov.to(dtype).float()
        )
        assert half.dtype == torch.float32 and torch.equal(half, wide)


def test_generate_model_metrics_known_confusion_matrix() -> None:
    y_true = torch.tensor([0, 0, 0, 0, 1, 2])
    probs = torch.nn.functional.one_hot(torch.tensor([0, 0, 0, 1, 1, 1]), 3).float()
    out = eq.EquineOutput(classes=probs, ood_scores=torch.zeros(6), embeddings=probs)
    metrics = eq.utils.generate_model_metrics(out, y_true)
    # MulticlassAccuracy(num_classes=3) defaults to average="macro": the mean of
    # the per-class recalls. class 0 -> 3/4, class 1 -> 1/1, class 2 -> 0/1,
    # so (0.75 + 1 + 0) / 3 = 7/12. With the arguments swapped the "classes"
    # are the predicted labels and the value comes out as 4/9.
    assert metrics["accuracy"] == pytest.approx(7 / 12)
    # rows = true class, columns = predicted class. The swapped call returns the
    # transpose, [[3, 0, 0], [1, 1, 1], [0, 0, 0]].
    assert metrics["confusionMatrix"] == [[3, 1, 0], [0, 1, 0], [0, 1, 0]]


@pytest.mark.parametrize(
    "platform, version, torch_version, warns",
    [
        ("darwin", (3, 15, 0), "2.14.1", True),
        ("darwin", (3, 16, 0), "2.14.1+cpu", True),
        ("darwin", (3, 15, 0), "2.15.0", False),
        ("darwin", (3, 14, 3), "2.14.1", False),
        ("linux", (3, 15, 0), "2.14.1", False),
    ],
)
def test_warns_where_torch_crashes_with_threads(
    monkeypatch, platform, version, torch_version, warns
):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(sys, "version_info", version)
    monkeypatch.setattr(torch, "__version__", torch_version)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        eq.utils._warn_if_torch_crashes_with_threads()
    assert any("several threads" in str(w.message) for w in record) == warns


def _spd(classes: int, dim: int) -> torch.Tensor:
    m = torch.randn(classes, dim, dim, dtype=torch.float64)
    return m @ m.transpose(1, 2) + torch.eye(dim, dtype=torch.float64)


@pytest.mark.parametrize(
    "x_shape, classes, dim",
    [((3, 4, 5), 3, 4), ((4, 5), 3, 4), ((3, 3), 3, 3), ((4,), 3, 4)],
    ids=["classes-dim-examples", "dim-examples", "dim-examples-square", "dim"],
)
def test_mahalanobis_is_x_cinv_x_for_every_input_shape(x_shape, classes, dim):
    """A 2-D ``x`` holds examples as columns and is shared by every class, even when its
    shape equals (classes, dim)."""
    torch.manual_seed(0)
    cov = _spd(classes, dim)
    x = torch.randn(*x_shape, dtype=torch.float64)
    inv = torch.linalg.inv(cov)
    if x.dim() == 1:
        expected = torch.einsum("d,kde,e->k", x, inv, x)
    elif x.dim() == 2:
        expected = torch.einsum("dn,kde,en->kn", x, inv, x)
    else:
        expected = torch.einsum("kdn,kde,ken->kn", x, inv, x)
    dist = eq.mahalanobis_distance_nosq(x, cov)
    assert dist.shape == expected.shape
    torch.testing.assert_close(dist, expected)


@pytest.mark.parametrize(
    "cov",
    [
        torch.eye(4) * 1e-5,
        torch.ones(4, 4) + 1e-5 * torch.eye(4),
    ],
    ids=["all-eigenvalues-equal", "rank-one-plus-epsilon"],
)
def test_mahalanobis_gradient_is_finite_with_repeated_eigenvalues(cov):
    """The distance has finite gradients when the covariance has repeated
    eigenvalues."""
    cov = cov.expand(2, 4, 4).clone().requires_grad_()
    x = torch.rand(2, 4, 3, requires_grad=True)
    eq.mahalanobis_distance_nosq(x, cov).sum().backward()
    assert torch.isfinite(cov.grad).all()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize(
    "cov",
    [torch.ones(1, 3, 3), torch.diag(torch.tensor([1.0, -1.0, 1.0])).unsqueeze(0)],
    ids=["singular", "indefinite"],
)
def test_mahalanobis_raises_on_a_covariance_that_is_not_positive_definite(cov):
    """A covariance whose Cholesky factorization fails raises."""
    with pytest.raises(torch.linalg.LinAlgError, match="positive-definite"):
        eq.mahalanobis_distance_nosq(torch.ones(1, 3, 2), cov)


@pytest.mark.parametrize(
    ("x_shape", "cov", "repair"),
    [
        pytest.param(
            (4, 5), lambda: _spd(1, 4)[0], lambda cov: cov.unsqueeze(0), id="dim-dim"
        ),
        pytest.param(
            (4,), lambda: _spd(1, 4)[0], lambda cov: cov.unsqueeze(0), id="dim-dim-1d-x"
        ),
        pytest.param(
            (2, 4, 5),
            lambda: torch.rand(2, 4, 3, dtype=torch.float64),
            lambda cov: _spd(2, 4),
            id="not-square",
        ),
        pytest.param(
            (4, 5),
            lambda: _spd(1, 4).unsqueeze(0),
            lambda cov: cov.squeeze(0),
            id="4-d",
        ),
    ],
)
def test_mahalanobis_refuses_a_cov_that_is_not_classes_dim_dim(
    x_shape, cov, repair
) -> None:
    """A covariance that is not one square matrix per class is refused, with the
    inputs unchanged; the covariance its message asks for gives the distances."""
    torch.manual_seed(0)
    x = torch.randn(*x_shape, dtype=torch.float64)
    cov = cov()
    x_before, cov_before = x.clone(), cov.clone()
    message = (
        "cov must have shape (classes, dim, dim), one square matrix per class (a "
        f"single matrix as cov.unsqueeze(0)); got shape {tuple(cov.shape)}."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        eq.mahalanobis_distance_nosq(x, cov)
    assert torch.equal(x, x_before)
    assert torch.equal(cov, cov_before)

    fixed = repair(cov)
    dist = eq.mahalanobis_distance_nosq(x, fixed)
    examples = () if len(x_shape) == 1 else (x_shape[-1],)
    assert dist.shape == (fixed.shape[0], *examples)
    assert torch.isfinite(dist).all()


def test_cholesky_with_jitter_factors_only_the_matrices_that_need_it():
    """A rank-deficient float32 covariance at a large scale is indefinite by
    rounding and gets a small jitter; a well-conditioned one is left unchanged."""
    torch.manual_seed(0)
    emb = (torch.randn(50, 2) @ torch.randn(2, 8)) * 1000
    rounded = torch.cov(emb.T) + 1e-5 * torch.eye(8)
    m = torch.randn(8, 8)
    good = m @ m.T + torch.eye(8)
    cov = torch.stack([good, rounded])
    assert torch.linalg.cholesky_ex(rounded)[1].item() != 0
    factor = _cholesky_with_jitter(cov)
    assert torch.equal(factor[0], torch.linalg.cholesky(good))
    assert torch.isfinite(factor[1]).all()
    largest = rounded.diagonal().max().item()
    torch.testing.assert_close(
        factor[1] @ factor[1].T, rounded, rtol=0, atol=1e-3 * largest
    )


def test_cholesky_with_jitter_raises_when_no_jitter_helps():
    """A NaN covariance does not factor with any jitter."""
    with pytest.raises(torch.linalg.LinAlgError, match="not positive definite"):
        _cholesky_with_jitter(torch.full((1, 3, 3), float("nan")))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("power", [0, 1, 2, 3, "top"])
def test_cholesky_with_jitter_uses_the_smallest_jitter_that_factors(dtype, power):
    """A pivot of -0.5 * eps * 10**power factors with exactly the jitter eps * 10**power."""
    eps = torch.finfo(dtype).eps
    if power == "top":
        power = int(math.log10(1e-3 / eps))
    pivots = torch.tensor([1.0, 1.0, -0.5 * eps * 10**power], dtype=dtype)
    cov = torch.diag(pivots).unsqueeze(0)
    eye = torch.eye(3, dtype=dtype)
    expected = torch.linalg.cholesky(cov + eps * 10**power * eye)
    assert torch.equal(_cholesky_with_jitter(cov), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cholesky_with_jitter_stops_at_its_cap(dtype):
    """A pivot of -5e-4 needs more jitter than the largest rung, which stays at or
    below 1e-3 of the largest variance; the error names that largest rung."""
    eps = torch.finfo(dtype).eps
    top = eps * 10 ** int(math.log10(1e-3 / eps))
    cov = torch.diag(torch.tensor([1.0, 1.0, -5e-4], dtype=dtype)).unsqueeze(0)
    with pytest.raises(torch.linalg.LinAlgError, match=f"jitter of {top:.1e} times"):
        _cholesky_with_jitter(cov)


def test_cholesky_with_jitter_treats_a_non_finite_factor_as_a_failure(monkeypatch):
    """A NaN factor from a factorization that reports success raises."""

    real = torch.linalg.cholesky

    def nan_factor(cov):
        factor = real(cov).clone()
        factor[..., -1, -1] = float("nan")
        return factor, torch.zeros(cov.shape[:-2], dtype=torch.int32)

    monkeypatch.setattr(torch.linalg, "cholesky_ex", nan_factor)
    with pytest.raises(torch.linalg.LinAlgError, match="not positive definite"):
        _cholesky_with_jitter(torch.eye(3).unsqueeze(0))


def test_mahalanobis_works_under_vmap():
    """The distance can be batched with torch.func.vmap."""
    torch.manual_seed(0)
    m = torch.randn(4, 2, 3, 3)
    cov = m @ m.transpose(-1, -2) + torch.eye(3)
    x = torch.randn(4, 2, 3, 5)
    batched = torch.func.vmap(eq.mahalanobis_distance_nosq)(x, cov)
    looped = torch.stack([eq.mahalanobis_distance_nosq(x[i], cov[i]) for i in range(4)])
    torch.testing.assert_close(batched, looped)


@pytest.mark.parametrize(
    ("where", "error", "message"),
    [
        ("x", ValueError, "x gives NaN or infinite distances"),
        ("cov", ValueError, "cov holds NaN or infinite values"),
        ("indefinite", torch.linalg.LinAlgError, "A matrix of cov is not positive"),
    ],
)
def test_mahalanobis_refuses_under_vmap(where, error, message) -> None:
    """Under torch.func.vmap, one batch element with a NaN x, a NaN cov or an
    indefinite cov is refused with the message of an unbatched call."""
    torch.manual_seed(0)
    m = torch.randn(4, 2, 3, 3)
    cov = m @ m.transpose(-1, -2) + torch.eye(3)
    x = torch.randn(4, 2, 3, 5)
    if where == "x":
        x[2, 1, 0, 0] = float("nan")
    elif where == "cov":
        cov[2, 1, 0, 0] = float("nan")
    else:
        cov[2, 1] = -torch.eye(3)
    for distance in (torch.func.vmap(eq.mahalanobis_distance_nosq), _batch_of(2)):
        with pytest.raises(error, match=f"^{re.escape(message)}"):
            distance(x, cov)


def _batch_of(index):
    return lambda x, cov: eq.mahalanobis_distance_nosq(x[index], cov[index])


def test_require_device_accepts_settings_without_a_device() -> None:
    assert eq.utils._require_device({}) is None


def test_require_device_refuses_a_device_type_this_build_cannot_query() -> None:
    with pytest.raises(ValueError, match="'xla'.* is not available on this machine"):
        eq.utils._require_device({"device": "xla"})


def test_dtype_kind_mismatch_skips_the_values_of_a_meta_tensor() -> None:
    module = {"steps": torch.zeros(2, dtype=torch.int8)}
    stored = {"steps": torch.zeros(2, dtype=torch.int64, device="meta")}
    assert eq.utils._dtype_kind_mismatch(module, stored) is None


def test_dtype_kind_mismatch_refuses_only_integer_values_the_module_cannot_hold():
    """For every pair of integer or bool dtypes, a stored tensor of the other dtype is
    accepted when its values fit the module's dtype, and described when its smallest
    or largest value does not. The values of a sparse tensor are not read."""
    sparse = {"steps": torch.tensor([0, 300], dtype=torch.int16).to_sparse()}
    module = {"steps": torch.zeros(2, dtype=torch.int8)}
    assert eq.utils._dtype_kind_mismatch(module, sparse) is None
    kinds = [torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32]
    kinds += [torch.int64, torch.uint16, torch.uint32, torch.uint64]

    def bounds(dtype):
        info = None if dtype == torch.bool else torch.iinfo(dtype)
        return (0, 1) if info is None else (info.min, info.max)

    for want, have in [(a, b) for a in kinds for b in kinds if a != b]:
        module = {"steps": torch.zeros(2, dtype=want)}
        fits = {"steps": torch.tensor([0, 1], dtype=have)}
        assert eq.utils._dtype_kind_mismatch(module, fits) is None, (want, have)
        low, high = bounds(have)
        for value in (bounds(want)[0] - 1, bounds(want)[1] + 1):
            if low <= value <= high:
                stored = {"steps": torch.tensor([0, value], dtype=have)}
                problem = eq.utils._dtype_kind_mismatch(module, stored)
                assert problem is not None and "cannot hold" in problem, (want, have)


def test_shuffle_idxs_keep_a_class_with_one_example() -> None:
    train_y = torch.tensor([0, 0, 0, 1, 1, 1, 2])
    idxs = eq.utils._get_shuffle_idxs_by_class(train_y, [0, 1, 2])
    assert idxs[2].tolist() == [6]
    assert sorted(idxs[0].tolist()) == [0, 1, 2]


def test_shuffle_idxs_refuse_a_label_without_examples() -> None:
    train_y = torch.tensor([0, 0, 1, 1])
    with pytest.raises(ValueError, match="Class 2 has no examples"):
        eq.utils._get_shuffle_idxs_by_class(train_y, [0, 1, 2])


def test_generate_support_refuses_indexes_of_another_label() -> None:
    train_x = torch.rand(6, 2)
    train_y = torch.tensor([0, 0, 0, 1, 1, 1])
    with pytest.raises(ValueError, match="shuffled indexes for label 0"):
        eq.utils.generate_support(
            train_x, train_y, 2, [0], shuffled_indexes={0: torch.tensor([3, 4])}
        )


def test_generate_episode_names_a_large_integer_label_exactly() -> None:
    train_x = torch.rand(9, 2)
    train_y = torch.tensor([1234567] * 4 + [7] * 5)
    with pytest.raises(ValueError, match="Class 1234567 has 4 examples"):
        eq.utils.generate_episode(
            train_x, train_y, support_size=4, way=2, episode_size=4
        )


def _one_hot_output(columns):
    probs = torch.nn.functional.one_hot(torch.tensor(columns), 3).float()
    return eq.EquineOutput(
        classes=probs, ood_scores=torch.zeros(len(columns)), embeddings=probs
    )


@pytest.mark.parametrize("label_order", [[0, 2, 5], [5, 0, 2]])
@pytest.mark.parametrize("true_y", [[0, 0, 2, 2, 5, 5], [0, 0, 2, 2]])
def test_generate_model_metrics_maps_true_labels_through_label_order(
    true_y, label_order
) -> None:
    """Perfect predictions: label ``label_order[j]`` in column ``j``. The second
    case of ``true_y`` leaves out label 5."""
    columns = [label_order.index(label) for label in true_y]
    metrics = eq.generate_model_metrics(
        _one_hot_output(columns), torch.tensor(true_y), label_order=label_order
    )
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["microF1Score"] == pytest.approx(1.0)
    assert metrics["brierScore"] == pytest.approx(0.0)
    matrix = metrics["confusionMatrix"]
    assert sum(matrix[i][j] for i in range(3) for j in range(3) if i != j) == 0


def test_generate_model_metrics_compares_true_labels_with_label_order_exactly() -> None:
    """A float32 ``true_y`` of 16777216 is column 1's label, not column 0's 16777217,
    which float32 rounds to 16777216; 0 is column 2's label. An empty float16 ``y``
    maps to no columns when float16 holds none of the labels."""
    metrics = eq.generate_model_metrics(
        _one_hot_output([1, 2]),
        torch.tensor([16777216.0, 0.0]),
        label_order=[16777217, 16777216, 0],
    )
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["confusionMatrix"] == [[0, 0, 0], [0, 1, 0], [0, 0, 1]]
    empty = torch.zeros(0, dtype=torch.float16)
    assert eq.utils._labels_to_columns(empty, [2049, 2051]).tolist() == []


def test_generate_model_metrics_rejects_labels_outside_label_order() -> None:
    out = _one_hot_output([0, 1, 2, 2])
    with pytest.raises(ValueError, match=r"Labels \[3\] are not among"):
        eq.generate_model_metrics(
            out, torch.tensor([0, 2, 3, 5]), label_order=[0, 2, 5]
        )
    for label_order in ([0, 2], [0, 2, 2], [0, 1, 1, 2]):
        with pytest.raises(ValueError, match="must hold 3 distinct labels"):
            eq.generate_model_metrics(
                out, torch.tensor([0, 2, 2, 2]), label_order=label_order
            )
    empty = eq.EquineOutput(
        classes=torch.zeros(2, 0),
        ood_scores=torch.zeros(2),
        embeddings=torch.ones(2, 1),
    )
    with pytest.raises(ValueError, match=r"Labels \[0\.0\] are not among .* \[\]\.$"):
        eq.generate_model_metrics(empty, torch.tensor([0.0, 0.0]), label_order=[])


@pytest.mark.parametrize("shape", [(2,), (2, 2, 1)])
@pytest.mark.parametrize("label_order", [None, [0, 1]])
def test_generate_model_metrics_refuses_classes_that_are_not_2d(
    shape, label_order
) -> None:
    classes = torch.full(shape, 0.5)
    out = eq.EquineOutput(
        classes=classes, ood_scores=torch.zeros(2), embeddings=classes
    )
    message = (
        "eq_preds.classes must be of shape (examples, classes), one row of class "
        f"probabilities per example; got shape {shape}."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        eq.generate_model_metrics(out, torch.tensor([0, 1]), label_order=label_order)


def _indexed_rows(label_dtype):
    """Rows whose only feature is the row index, with labels -7, 3 and 42 in classes
    of 9, 5 and 11 rows, interleaved."""
    train_y = torch.tensor([-7] * 9 + [3] * 5 + [42] * 11)
    order = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(1))
    return torch.arange(len(train_y))[:, None], train_y[order].to(label_dtype)


def _permuted_rows(train_y, label):
    """The indices of ``label``'s rows in ascending order, permuted by one
    ``randperm``."""
    rows = torch.argwhere(train_y == label).reshape(-1)
    return rows[torch.randperm(len(rows))]


@pytest.mark.parametrize("label_dtype", [torch.float32, torch.long])
def test_generate_support_draws_one_permutation_per_label_in_order(
    label_dtype,
) -> None:
    """The support and the RNG state after the call equal a replay of one
    ``randperm`` over each label's rows, in ``selected_labels`` order."""
    train_x, train_y = _indexed_rows(label_dtype)
    selected_labels = [42, -7, 3]
    for seed in range(10):
        torch.manual_seed(seed)
        support = eq.generate_support(train_x, train_y, 4, selected_labels)
        state = torch.get_rng_state()

        torch.manual_seed(seed)
        expected = [
            (label, _permuted_rows(train_y, label)) for label in selected_labels
        ]
        assert list(support) == selected_labels
        for label, rows in expected:
            assert torch.equal(support[label], train_x[rows[:4]])
        assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("label_dtype", [torch.float32, torch.long])
def test_generate_episode_draws_the_labels_then_each_selected_class(
    label_dtype,
) -> None:
    """The support, the queries, their labels and the RNG state after the call equal
    a replay of one ``randperm`` over the labels, then one over each selected class's
    rows in ascending label order."""
    train_x, train_y = _indexed_rows(label_dtype)
    support_size, way, episode_size = 3, 2, 8
    for seed in range(20):
        torch.manual_seed(seed)
        support, query_x, query_y = eq.generate_episode(
            train_x, train_y, support_size, way, episode_size
        )
        state = torch.get_rng_state()

        torch.manual_seed(seed)
        labels = torch.unique(train_y)
        selected = sorted(labels[torch.randperm(len(labels))][:way].tolist())
        queries = []
        for position, label in enumerate(selected):
            rows = _permuted_rows(train_y, label)
            assert torch.equal(support[position], train_x[rows[:support_size]])
            queries.append(rows[support_size : support_size + episode_size // way])
        expected_y = [torch.full((len(q),), p) for p, q in enumerate(queries)]
        assert torch.equal(query_x, train_x[torch.cat(queries)])
        assert torch.equal(query_y, torch.cat(expected_y))
        assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("label_dtype", [torch.float32, torch.long])
@pytest.mark.parametrize(
    ("support_size", "way", "episode_size"),
    [(3, 2, 8), (2, 3, 30), (4, 1, 1), (1, 2, 6)],
)
def test_episode_sampler_matches_generate_episode(
    label_dtype, support_size, way, episode_size
) -> None:
    """Consecutive ``_EpisodeSampler.sample`` calls return the tensors that
    ``generate_episode`` returns from the same seed, and leave the same RNG state."""
    train_x, train_y = _indexed_rows(label_dtype)
    sampler = _EpisodeSampler(train_x, train_y)
    torch.manual_seed(0)
    expected = [
        eq.generate_episode(train_x, train_y, support_size, way, episode_size)
        for _ in range(10)
    ]
    state = torch.get_rng_state()
    torch.manual_seed(0)
    got = [sampler.sample(support_size, way, episode_size) for _ in range(10)]
    assert torch.equal(torch.get_rng_state(), state)
    for (support_e, x_e, y_e), (support_g, x_g, y_g) in zip(expected, got):
        assert list(support_g) == list(support_e)
        for key in support_e:
            assert torch.equal(support_g[key], support_e[key])
        assert torch.equal(x_g, x_e)
        assert torch.equal(y_g, y_e)
        assert y_g.dtype == y_e.dtype


def test_generate_episode_query_labels_are_exact_under_a_bfloat16_default() -> None:
    """Under a bfloat16 default dtype, which rounds 257 to 256, the query labels of
    an episode of 258 classes are 0 to 257."""
    train_y = torch.arange(258).repeat(2)
    with golden_dtype(torch.bfloat16):
        _, _, query_y = eq.generate_episode(torch.zeros(516, 1), train_y, 1, 258, 258)
    assert torch.equal(query_y, torch.arange(258))


@pytest.mark.parametrize(
    ("train_y", "labels"),
    [
        pytest.param(
            torch.arange(60) % 20,
            [torch.tensor(label) for label in range(20)],
            id="0-d-tensor-labels",
        ),
        pytest.param(
            torch.tensor([*range(20), 2048, 2050]).repeat(3).half(),
            [*range(20), 2048.0, 2050.0],
            id="float16-y",
        ),
        pytest.param(
            torch.tensor([*range(20), 2**24, 2**24 + 1]).repeat(2),
            [*map(float, range(20)), 2.0**24 + 1],
            id="float-labels-int64-y",
        ),
    ],
)
def test_shuffled_indexes_of_many_labels_select_what_each_comparison_selects(
    train_y, labels, monkeypatch
) -> None:
    """With more than 16 labels, no label goes through ``torch.argwhere``, and the
    indexes and the RNG state after the call equal a replay of ``_permuted_rows``
    (``train_y == int(label)``) for each label in order: 2**24 + 1.0 selects only
    int64 2**24 + 1's rows."""
    argwhere = torch.argwhere
    calls = []
    monkeypatch.setattr(
        torch, "argwhere", lambda *args: calls.append(args) or argwhere(*args)
    )
    for seed in range(3):
        torch.manual_seed(seed)
        before = len(calls)
        shuffled = eq.utils._get_shuffle_idxs_by_class(train_y, labels)
        state = torch.get_rng_state()
        assert len(calls) == before

        torch.manual_seed(seed)
        expected = [_permuted_rows(train_y, int(label)) for label in labels]
        assert list(shuffled) == labels
        for label, rows in zip(labels, expected):
            assert torch.equal(shuffled[label], rows)
        assert torch.equal(torch.get_rng_state(), state)


def test_shuffled_indexes_of_a_label_its_float16_y_cannot_hold_are_refused() -> None:
    """2049.0, which float16 rounds to 2048, selects none of 2048's rows."""
    train_y = torch.tensor([*range(20), 2048, 2050]).repeat(3).half()
    with pytest.raises(ValueError, match=r"^Class 2049\.0 has no examples\.$"):
        eq.utils._get_shuffle_idxs_by_class(train_y, [*range(20), 2048.0, 2049.0])


def test_generate_support_takes_0_d_tensor_labels_of_many_classes() -> None:
    train_x, train_y = torch.arange(60)[:, None], torch.arange(60) % 20
    labels = [torch.tensor(label) for label in range(20)]
    torch.manual_seed(0)
    support = eq.generate_support(train_x, train_y, 2, labels)

    torch.manual_seed(0)
    assert list(support) == list(range(20))
    for label in labels:
        rows = _permuted_rows(train_y, label)
        assert torch.equal(support[int(label)], train_x[rows[:2]])


def _labelled_rows(classes, per_class, seed=0):
    """``per_class`` rows of 4 features for each of ``classes`` classes, interleaved,
    the features shifted by the class index modulo 5."""
    y = torch.arange(classes * per_class) % classes
    x = torch.randn(len(y), 4, generator=torch.Generator().manual_seed(seed))
    return x + y[:, None] % 5, y


def _recorded_label_comparisons(monkeypatch, length):
    """A list to which each ``t == value`` appends ``value`` when ``t`` is 1-D with at
    least ``length`` elements and ``value`` is a number or a 0-d tensor."""
    comparisons = []
    compare = torch.Tensor.__eq__

    def recorded(self, other):
        if (
            self.dim() == 1
            and len(self) >= length
            and (not isinstance(other, torch.Tensor) or other.dim() == 0)
        ):
            comparisons.append(other)
        return compare(self, other)

    monkeypatch.setattr(torch.Tensor, "__eq__", recorded)
    return comparisons


_COMPARISONS_PER_CLASS = {
    "train_model": 7,
    "update_support": 5,
    "update_support with calib_x": 4,
    "update_support with min_kde_samples": 4,
    "generate_support": 2,
    "stratified_train_test_split": 1,
}


@pytest.mark.parametrize("classes", [3, 20])
@pytest.mark.parametrize("call", list(_COMPARISONS_PER_CLASS))
def test_labels_of_more_than_16_classes_are_not_compared_class_by_class(
    call, classes, monkeypatch
) -> None:
    """With 3 classes each call compares its labels with each class
    ``_COMPARISONS_PER_CLASS[call]`` times; with 20 classes it compares none."""
    x, y = _labelled_rows(classes, 300 // classes)
    calib_x, calib_y = _labelled_rows(classes, 60 // classes, seed=1)
    torch.manual_seed(0)
    model = eq.EquineProtonet(
        eq.MLP(4, [8], 4), 4, min_kde_samples=2 if "min_kde" in call else None
    )
    calls = {
        "train_model": lambda: model.train_model(
            torch.utils.data.TensorDataset(x, y),
            num_episodes=2,
            support_size=3,
            way=3,
            episode_size=30,
        ),
        "update_support": lambda: model.update_support(x, y, calib_frac=0.2),
        "update_support with calib_x": lambda: model.update_support(
            x, y, calib_x=calib_x, calib_y=calib_y
        ),
        "update_support with min_kde_samples": lambda: model.update_support(
            x, y, calib_frac=0.2
        ),
        "generate_support": lambda: eq.generate_support(x, y, 3, list(range(classes))),
        "stratified_train_test_split": lambda: eq.utils.stratified_train_test_split(
            x, y, 0.2
        ),
    }
    comparisons = _recorded_label_comparisons(monkeypatch, 60)
    calls[call]()
    expected = _COMPARISONS_PER_CLASS[call] * classes if classes <= 16 else 0
    assert len(comparisons) == expected


@pytest.mark.parametrize("shape", [(60,), (60, 1)])
def test_stratified_split_of_20_classes_selects_what_each_comparison_selects(
    shape,
) -> None:
    """The split of 20 classes of 3 rows, with ``Y`` of shape (60,) or (60, 1), and
    the RNG state after it equal a replay of ``torch.where(Y == label)[0]`` permuted
    by one ``randperm`` per label in ascending order, its first row calibrating."""
    X, Y = torch.arange(60)[:, None], (torch.arange(60) % 20).reshape(shape)
    torch.manual_seed(0)
    train_x, calib_x, train_y, calib_y = eq.utils.stratified_train_test_split(
        X, Y, 0.34
    )
    state = torch.get_rng_state()

    torch.manual_seed(0)
    permuted = []
    for label in range(20):
        rows = torch.where(Y == label)[0]
        permuted.append(rows[torch.randperm(len(rows))])
    train = torch.cat([rows[1:] for rows in permuted])
    calib = torch.cat([rows[:1] for rows in permuted])
    assert torch.equal(train_x, X[train]) and torch.equal(train_y, Y[train])
    assert torch.equal(calib_x, X[calib]) and torch.equal(calib_y, Y[calib])
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("min_kde_samples", [None, 4])
def test_outlier_kdes_of_20_classes_hold_the_distances_each_class_selects(
    min_kde_samples,
) -> None:
    """With 20 classes, the outlier-score KDE of each class with at least
    ``min_kde_samples`` calibration examples (every class when it is None) holds the
    OOD distances of the rows ``calib_y == label`` selects, in row order, and every
    other class the pooled KDE of all of them."""
    x, y = _labelled_rows(20, 15)
    calib_x, calib_y = _labelled_rows(20, 4, seed=1)
    calib_x, calib_y = calib_x[:70], calib_y[:70]

    def fitted(min_kde_samples):
        torch.manual_seed(0)
        model = eq.EquineProtonet(eq.MLP(4, [8], 4), 4, min_kde_samples=min_kde_samples)
        model.update_support(x, y, calib_x=calib_x, calib_y=calib_y)
        return model

    distances = fitted(10**6).outlier_score_kde[0].dataset[0]
    assert distances.shape == (70,)
    model = fitted(min_kde_samples)
    for label in range(20):
        rows = (calib_y == label).numpy()
        own = min_kde_samples is None or rows.sum() >= min_kde_samples
        expected = distances[rows] if own else distances
        assert np.array_equal(model.outlier_score_kde[label].dataset[0], expected)


def test_refusals_of_20_classes_name_each_class_count() -> None:
    x, y = _labelled_rows(20, 15)
    calib_x, calib_y = _labelled_rows(20, 3, seed=1)
    keep = (y != 5) | (torch.arange(len(y)) < 40)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Class 5 has 2 example(s) in train_y; support_size 3 needs at least 3; "
            "pass a support_size of at most 2, or leave class 5 out of "
            "selected_labels."
        ),
    ):
        eq.generate_support(x[keep], y[keep], 3, list(range(20)))
    calib_keep = (calib_y != 5) | (torch.arange(len(calib_y)) < 20)
    model = eq.EquineProtonet(eq.MLP(4, [8], 4), 4)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Class 5 has 1 calibration example(s) in calib_y; it needs at least 2."
        ),
    ):
        model.update_support(
            x, y, calib_x=calib_x[calib_keep], calib_y=calib_y[calib_keep]
        )


@pytest.mark.parametrize(
    ("default", "train_y", "labels", "rows"),
    [
        (torch.float32, [16777216, 16777217, 16777217, 5], [16777217.0], {1, 2}),
        (torch.bfloat16, [256, 256, 257, 257], [257.0], {2, 3}),
        (torch.float32, [2048, 2049, 5, 5], [2049], {1}),
        (torch.float32, [*range(17), 2.0**70], [*range(17), 2**70], {17}),
    ],
)
def test_generate_support_takes_only_rows_equal_to_each_label(
    default, train_y, labels, rows
) -> None:
    """A float label that the default dtype rounds onto its neighbour in an int64
    ``train_y`` selects only its own rows, and 2**70 of 18 labels selects its row of a
    float32 ``train_y``. ``rows`` holds the rows the last label may select. The third
    case is the int64 repair that the float16 refusal names."""
    train_y = torch.tensor(train_y)
    with golden_dtype(default):
        support = eq.generate_support(
            torch.arange(len(train_y))[:, None], train_y, 1, labels
        )
    assert list(support) == [int(label) for label in labels]
    assert int(support[int(labels[-1])][0, 0]) in rows


def _no_examples(label, hint=""):
    return (
        f"Class {label} has 0 example(s) in train_y; support_size 1 needs at least 1; "
        f"leave class {label} out of selected_labels.{hint}"
    )


_FLOAT16_2049 = _no_examples(
    2049, " The dtype float16 holds no 2049; pass int64 labels."
)


@pytest.mark.parametrize(
    ("train_y", "labels", "message"),
    [
        (torch.tensor([2048, 2048, 5, 5]).half(), [2049.0], _FLOAT16_2049),
        (
            torch.tensor([*range(100, 118), 2048, 2048]).half(),
            [*range(100, 118), 2049.0],
            _FLOAT16_2049,
        ),
        (torch.tensor([2048.0]).half(), [2048.0, 2049.0], _FLOAT16_2049),
        (
            torch.tensor([0, 0, 5, 5], dtype=torch.uint8),
            [0, 256],
            _no_examples(256, " The dtype uint8 holds no 256; pass int64 labels."),
        ),
        (torch.tensor([0, 0, 5, 5]), [3], _no_examples(3)),
        (torch.tensor([0, 0, 5, 5]), [2**70], _no_examples(2**70)),
        (torch.tensor([0.0, 0.0, 5.0, 5.0]), [2**1024], _no_examples(2**1024)),
        (torch.tensor([0, 0, 5, 5]), [2.5], _no_examples(2.5)),
        (torch.tensor([0, 0, 5, 5]), ["a"], _no_examples("a")),
        (torch.tensor([0, 0, 5, 5]), [[0, 5]], _no_examples([0, 5])),
        (torch.tensor([0, 0, 5, 5]), [(0, 5)], _no_examples((0, 5))),
        (
            torch.tensor([0, 0, 5, 5]),
            [torch.tensor([1, 2])],
            _no_examples("tensor([1, 2])"),
        ),
        (
            torch.tensor([2**53, 2**53, 2**53 + 2, 2**53 + 2], dtype=torch.float64),
            [np.int64(2**53 + 1)],
            _no_examples(
                2**53 + 1,
                f" The dtype float64 holds no {2**53 + 1}; pass int64 labels.",
            ),
        ),
        (
            torch.tensor([2.0**63, 2.0**63, 5.0, 5.0]),
            [np.uint64(2**63 + 1)],
            _no_examples(2**63 + 1),
        ),
    ],
)
def test_generate_support_counts_only_rows_equal_to_each_label(
    train_y, labels, message
) -> None:
    """A label that ``train_y``'s dtype cannot hold has no examples; the refusal adds
    a hint when int64 holds the label and ``train_y``'s dtype does not."""
    with pytest.raises(ValueError) as refusal:
        eq.generate_support(torch.zeros(len(train_y), 1), train_y, 1, labels)
    assert str(refusal.value) == message


def _distinct_in_range(positions, n, k):
    return (
        len(positions) == k
        and len(set(positions.tolist())) == k
        and 0 <= int(positions.min())
        and int(positions.max()) < n
    )


def test_draw_returns_k_distinct_positions_of_range_n(monkeypatch) -> None:
    """``k`` distinct positions in ``range(n)``. For ``n <= 64 * k + 4096`` (every
    ``1 <= k <= n <= 40``, and ``n`` at that bound for ``k`` 1 and 58) the positions
    and the RNG state equal ``torch.randperm(n)[:k]``'s. Above it ``torch.randint``
    draws them on the CPU, and draws again when its first draw repeats one position."""
    small = [(n, k) for n in range(1, 41) for k in range(1, n + 1)]
    for n, k in small + [(64 * k + 4096, k) for k in (1, 58)]:
        torch.manual_seed(n + k)
        positions = eq.utils._draw(n, k)
        state = torch.get_rng_state()
        torch.manual_seed(n + k)
        assert _distinct_in_range(positions, n, k)
        assert torch.equal(positions, torch.randperm(n)[:k])
        assert torch.equal(torch.get_rng_state(), state)

    randint = torch.randint
    calls = []
    devices = set()

    def first_repeated(*args, **kwargs):
        calls.append(args)
        devices.add(kwargs.get("device"))
        if len(calls) == 1:
            return torch.zeros(args[1], dtype=torch.long)
        return randint(*args, **kwargs)

    monkeypatch.setattr(torch, "randint", first_repeated)
    positions = eq.utils._draw(64 * 58 + 4097, 58)
    assert len(calls) >= 2 and _distinct_in_range(positions, 64 * 58 + 4097, 58)
    for n, k in ((64 + 4097, 1), (200_000, 58)):
        before = len(calls)
        positions = eq.utils._draw(n, k)
        assert len(calls) > before and _distinct_in_range(positions, n, k)
    assert devices == {"cpu"}


def _drawn_rows(rows, k):
    """``k`` of ``rows`` as an episode draws them: one ``randperm`` when ``len(rows)``
    is at most ``64 * k + 4096``; otherwise ``2 * k`` ``randint`` positions without
    the repeats, drawn again while fewer than ``k``, then ``k`` of them in the order
    of one ``randperm``."""
    n = len(rows)
    if n <= 64 * k + 4096:
        return rows[torch.randperm(n)[:k]]
    positions = torch.unique(torch.randint(n, (2 * k,)))
    while len(positions) < k:
        positions = torch.unique(torch.cat([positions, torch.randint(n, (2 * k,))]))
    return rows[positions[torch.randperm(len(positions))[:k]]]


def test_episodes_of_large_classes_draw_their_rows_with_randint() -> None:
    """Classes of 6,000, 4,544 and 4,545 rows, 7 rows of each per episode (4,544 is
    64 * 7 + 4096): the support and the queries are distinct rows of their class and,
    with the RNG state after the call, equal a replay of one ``randperm`` over the
    labels, then ``_drawn_rows`` for each class in ascending label order;
    ``_EpisodeSampler.sample`` returns the same."""
    train_y = torch.tensor([4] * 6000 + [5] * 4544 + [9] * 4545)
    order = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(2))
    train_x, train_y = torch.arange(len(train_y))[:, None], train_y[order]
    support_size, way, episode_size = 3, 3, 12
    sampler = _EpisodeSampler(train_x, train_y)
    for seed in range(10):
        torch.manual_seed(seed)
        support, query_x, query_y = eq.generate_episode(
            train_x, train_y, support_size, way, episode_size
        )
        state = torch.get_rng_state()
        torch.manual_seed(seed)
        sampled = sampler.sample(support_size, way, episode_size)
        assert torch.equal(torch.get_rng_state(), state)
        assert list(sampled[0]) == list(support)
        assert all(torch.equal(sampled[0][key], support[key]) for key in support)
        assert torch.equal(sampled[1], query_x) and torch.equal(sampled[2], query_y)
        drawn = torch.cat([*support.values(), query_x]).reshape(-1)
        assert len(set(drawn.tolist())) == len(drawn)

        torch.manual_seed(seed)
        labels = torch.unique(train_y)
        selected = sorted(labels[torch.randperm(len(labels))][:way].tolist())
        queries = []
        for position, label in enumerate(selected):
            rows = _drawn_rows(torch.argwhere(train_y == label).reshape(-1), 7)
            assert torch.equal(support[position], train_x[rows[:support_size]])
            queries.append(rows[support_size:])
        expected_y = [torch.full((len(q),), p) for p, q in enumerate(queries)]
        assert torch.equal(query_x, train_x[torch.cat(queries)])
        assert torch.equal(query_y, torch.cat(expected_y))
        assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize(
    ("support_size", "way", "message"),
    [
        (5, 3, "Class 3 has 5 examples; an episode needs more than support_size"),
        (2, 4, "The way .* 4, must be <= number of labels, 3"),
    ],
)
def test_generate_episode_refuses_a_way_or_support_size_too_large(
    support_size, way, message
) -> None:
    train_x, train_y = _indexed_rows(torch.long)
    torch.manual_seed(0)
    with pytest.raises(ValueError, match=message):
        eq.generate_episode(train_x, train_y, support_size, way, 10)


def test_generate_episode_with_one_query_example() -> None:
    train_x = torch.rand(8, 3)
    train_y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    support, query_x, query_y = eq.generate_episode(
        train_x, train_y, support_size=3, way=1, episode_size=1
    )
    assert list(support.keys()) == [0]
    assert query_x.shape == (1, 3)
    assert query_y.shape == (1,)
    assert query_y.dtype == torch.long
    assert query_y.tolist() == [0]
