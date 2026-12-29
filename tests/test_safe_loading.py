# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""
The file-reading layer (``equine.utils.load_checkpoint``) and ``python -m
equine.upgrade``: files from earlier releases (PyTorch archives and pickles) are
refused without being unpickled, and the upgrade rewrites them in the current format;
it refuses a file from a development build before format 4 without unpickling it.
The file format itself is tested in test_model_file.py, the model layer on top
(recipes, save/load) in test_persistence.py.
"""

import collections
import contextlib
import io
import itertools
import json
import os
import re
import sys
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import (
    HAS_MPS,
    MPS_STATUS,
    BasicEmbeddingModel,
    archive_buffer,
    archive_tensor,
    assert_on_device,
    assert_predictions_close,
)
from golden_data import overlapping_dataset
from safetensors.torch import save_file
from scipy.stats import gaussian_kde

import equine as eq
import equine.upgrade
import equine.utils
from equine.upgrade import main, upgrade_model_file
from equine.utils import (
    EQUINE_FORMAT_VERSION,
    LegacyFormatError,
    load_checkpoint,
)


class _MakesDirectoryWhenUnpickled:
    """Stand-in for a malicious pickle payload: unpickling it creates a directory."""

    def __init__(self, marker: str) -> None:
        self.marker = marker

    def __reduce__(self):
        return (os.mkdir, (self.marker,))


def _tiny_dataset(seed: int = 0):
    torch.manual_seed(seed)
    X = torch.rand(120, 6)
    Y = torch.tensor([0] * 40 + [1] * 40 + [2] * 40)
    return torch.utils.data.TensorDataset(X, Y), X


def _trained_protonet(
    cov_type=eq.CovType.UNIT, use_temperature=False, labels=(0, 1, 2)
):
    """A Protonet trained on ``overlapping_dataset`` with ``ood_distance="rmd_sqrt"``,
    and class ``k`` of the dataset labelled ``labels[k]``."""
    torch.manual_seed(0)
    X, Y = overlapping_dataset(120, seed=0)
    dataset = torch.utils.data.TensorDataset(X, torch.tensor(labels)[Y])
    model = eq.EquineProtonet(
        BasicEmbeddingModel(6, 3),
        3,
        cov_type=cov_type,
        use_temperature=use_temperature,
        ood_distance="rmd_sqrt",
    )
    model.train_model(
        dataset, num_episodes=5, calib_frac=0.2, support_size=10, way=3, episode_size=30
    )
    return model, X


def _trained_gp(embedding=None, vis_support=True):
    dataset, X = _tiny_dataset()
    embedding = BasicEmbeddingModel(6, 3) if embedding is None else embedding
    model = eq.EquineGP(embedding, 3, 3, num_random_features=16)
    model.train_model(
        dataset,
        torch.nn.CrossEntropyLoss(),
        torch.optim.SGD(model.parameters(), lr=0.001),
        num_epochs=1,
        batch_size=32,
        vis_support=vis_support,
    )
    return model, X


def _assert_same_predictions(a, b, X):
    out_a, out_b = a.predict(X[1:10]), b.predict(X[1:10])
    assert torch.equal(out_a.classes, out_b.classes)
    assert torch.equal(out_a.ood_scores, out_b.ood_scores)


_RECIPE = (
    '{"builder": "equine.tests.basic", "kwargs": {"tensor_dim": 6, "num_classes": 3}}'
)


def _upgrade(path, out_path=None, **kwargs):
    """``upgrade_model_file`` with the test architecture the files were built from."""
    return upgrade_model_file(path, BasicEmbeddingModel(6, 3), out_path, **kwargs)


@contextlib.contextmanager
def _default_dtype(dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _write_legacy_protonet_file(model, path: str) -> None:
    """Write a Protonet file in the legacy layout: BytesIO, Enum and scipy objects.

    The settings hold no ``ood_distance``; ``model`` must use ``"rmd_sqrt"``.
    """
    assert model.ood_distance == "rmd_sqrt"
    torch.save(
        {
            "embed_jit_save": archive_buffer(model.model.embedding_model),
            "feature_names": model.feature_names,
            "label_names": model.label_names,
            "model_head_save": model.model.model_head.state_dict(),
            "outlier_kde": model.outlier_score_kde,
            "settings": {
                "cov_type": model.cov_type,
                "emb_out_dim": model.emb_out_dim,
                "use_temperature": model.use_temperature,
                "init_temperature": model.temperature.item(),
                "relative_mahal": model.relative_mahal,
                "device": model.device,
            },
            "support": model.model.support,
            "train_summary": model.train_summary,
        },
        path,
    )


def _write_legacy_gp_file(model, path: str) -> None:
    """Write a GP file in the legacy layout: BytesIO buffer and raw OrderedDicts."""
    laplace_sd = {
        k: v
        for k, v in model.model.state_dict().items()
        if "feature_extractor" not in k
    }
    torch.save(
        {
            "embed_jit_save": archive_buffer(model.model.feature_extractor),
            "feature_names": model.feature_names,
            "label_names": model.label_names,
            "laplace_model_save": laplace_sd,
            "num_data": model.model.num_data,
            "settings": {
                "emb_out_dim": model.num_deep_features,
                "num_classes": model.num_outputs,
                "num_random_features": model.num_random_features,
                "init_temperature": model.temperature.item(),
                "device": model.device,
            },
            "support": model.support,
            "train_batch_size": model.model.train_batch_size,
            "train_summary": model.train_summary,
        },
        path,
    )


def _write_0_1_7_gp_file(model, path: str) -> None:
    """Write a GP file as EQUINE 0.1.7 did, without ``num_random_features``."""
    _write_legacy_gp_file(model, path)
    checkpoint = torch.load(path, weights_only=False)
    del checkpoint["settings"]["num_random_features"]
    torch.save(checkpoint, path)


LEGACY_CASES = [
    pytest.param(_trained_protonet, _write_legacy_protonet_file, id="protonet"),
    pytest.param(_trained_gp, _write_legacy_gp_file, id="gp"),
]


# ---------------------------------------------------------------------------
# Untrusted files must not run pickle payloads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "loader",
    [
        lambda p: eq.load_equine_model(p),
        lambda p: eq.EquineProtonet.load(p),
        lambda p: eq.EquineGP.load(p),
    ],
    ids=["load_equine_model", "EquineProtonet.load", "EquineGP.load"],
)
def test_loading_untrusted_file_does_not_execute_payload(tmp_path, loader) -> None:
    marker = tmp_path / "pwned"
    path = tmp_path / "evil.eq"
    torch.save(
        {
            "train_summary": {"modelType": "EquineProtonet"},
            "payload": _MakesDirectoryWhenUnpickled(str(marker)),
        },
        path,
    )

    with pytest.raises(ValueError, match="not in the current EQUINE model format"):
        loader(str(path))

    assert not marker.exists(), "unpickling the model file executed its payload"


# ---------------------------------------------------------------------------
# Files written by save() hold the embedding as a recipe and weights
# ---------------------------------------------------------------------------


def _assert_data_only_layout(path: str) -> dict:
    checkpoint = load_checkpoint(path)
    assert checkpoint["equine_format_version"] == EQUINE_FORMAT_VERSION
    assert isinstance(checkpoint["embedding_recipe"]["builder"], str)
    assert "embedding_state_dict" in checkpoint
    assert "embed_jit_save" not in checkpoint
    assert "contains_executable" not in checkpoint
    return checkpoint


def test_protonet_save_writes_a_data_only_file(tmp_path) -> None:
    model, X = _trained_protonet(cov_type=eq.CovType.DIAGONAL, use_temperature=True)
    # A non-default bandwidth catches a factor dropped or misapplied on reload.
    model.outlier_score_kde[1].set_bandwidth(0.3)
    path = str(tmp_path / "protonet.eq")
    model.save(path)

    checkpoint = _assert_data_only_layout(path)
    assert checkpoint["settings"]["cov_type"] == "diag"

    reloaded = eq.load_equine_model(path)

    assert isinstance(reloaded, eq.EquineProtonet)
    assert reloaded.cov_type is eq.CovType.DIAGONAL
    assert reloaded.use_temperature is True
    assert list(reloaded.outlier_score_kde.keys()) == list(
        model.outlier_score_kde.keys()
    )
    for label, kde in model.outlier_score_kde.items():
        rebuilt = reloaded.outlier_score_kde[label]
        rebuilt.set_bandwidth()  # recomputes the covariance with the KDE's bandwidth
        assert rebuilt.factor == pytest.approx(kde.factor)
        np.testing.assert_allclose(rebuilt.covariance, kde.covariance)
        np.testing.assert_array_equal(rebuilt.dataset, kde.dataset)
    assert reloaded.outlier_score_kde[1].factor == pytest.approx(0.3)
    _assert_same_predictions(model, reloaded, X)


def test_gp_save_writes_a_data_only_file(tmp_path) -> None:
    model, X = _trained_gp()
    path = str(tmp_path / "gp.eq")
    model.save(path)

    _assert_data_only_layout(path)

    reloaded = eq.load_equine_model(path)

    assert isinstance(reloaded, eq.EquineGP)
    assert list(reloaded.support.keys()) == list(model.support.keys())
    _assert_same_predictions(model, reloaded, X)


# ---------------------------------------------------------------------------
# Files from earlier releases are refused; `python -m equine.upgrade` rewrites them
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("train, write_legacy", LEGACY_CASES)
def test_legacy_file_is_refused_and_names_the_upgrade(
    tmp_path, train, write_legacy
) -> None:
    model, _ = train()
    path = str(tmp_path / "legacy.eq")
    write_legacy(model, path)

    with pytest.raises(eq.LegacyFormatError, match="python -m equine.upgrade"):
        eq.load_equine_model(path)
    with pytest.raises(eq.LegacyFormatError, match="python -m equine.upgrade"):
        type(model).load(path)


def test_legacy_format_error_is_public_and_a_value_error() -> None:
    assert "LegacyFormatError" in eq.__all__
    assert eq.LegacyFormatError is LegacyFormatError
    assert issubclass(LegacyFormatError, ValueError)


@pytest.mark.parametrize(
    "train, write_legacy",
    [
        *LEGACY_CASES,
        pytest.param(_trained_gp, _write_0_1_7_gp_file, id="gp-0.1.7"),
    ],
)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_rewrites_legacy_file_as_a_data_only_file(
    tmp_path, train, write_legacy
) -> None:
    """A legacy file's TorchScript embedding becomes the supplied architecture's
    recipe and weights."""
    model, X = train()
    legacy_path = str(tmp_path / "legacy.eq")
    write_legacy(model, legacy_path)
    out_path = str(tmp_path / "upgraded.eq")

    with pytest.warns(FutureWarning, match="deprecated"):
        assert _upgrade(legacy_path, out_path) == out_path

    _assert_data_only_layout(out_path)
    reloaded = eq.load_equine_model(out_path)
    assert type(reloaded) is type(model)
    _assert_same_predictions(model, reloaded, X)


@pytest.mark.parametrize(
    "train, write_legacy",
    [
        pytest.param(
            lambda: _trained_protonet(use_temperature=True),
            _write_legacy_protonet_file,
            id="protonet",
        ),
        pytest.param(_trained_gp, _write_legacy_gp_file, id="gp"),
    ],
)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_stores_the_calibrated_temperature_as_a_tensor(
    tmp_path, train, write_legacy
) -> None:
    """A legacy file's init_temperature, its calibrated temperature, becomes the
    upgraded file's float32 temperature tensor, and its init_temperature the
    constructor default 1.0."""
    model, X = train()
    model.temperature.fill_(5e-4)
    path = str(tmp_path / "legacy.eq")
    write_legacy(model, path)
    _upgrade(path)
    upgraded = load_checkpoint(path)
    assert torch.equal(upgraded["temperature"], torch.tensor([5e-4]))
    assert upgraded["settings"]["init_temperature"] == 1.0
    reloaded = eq.load_equine_model(path)
    assert reloaded.init_temperature == 1.0
    _assert_same_predictions(model, reloaded, X)


@pytest.mark.parametrize("via", ["api", "cli"])
@pytest.mark.parametrize("broken", ["nan-precision", "indefinite-inverse"])
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refuses_a_gp_whose_precision_cannot_be_inverted(
    tmp_path, capsys, monkeypatch, broken, via
) -> None:
    """A legacy EquineGP file whose precision matrix holds NaN, or whose inverse has
    no Cholesky factor, is refused, naming the repair, and left unchanged."""
    model, _ = _trained_gp()
    if broken == "nan-precision":
        model.model.precision.fill_(float("nan"))
    else:
        monkeypatch.setattr(
            equine.upgrade, "_covariance_from", lambda p: -torch.eye(len(p))
        )
    path = tmp_path / "legacy.eq"
    _write_legacy_gp_file(model, str(path))
    before = path.read_bytes()
    refusal = "positive-definite covariance .* it was left unchanged. To convert it"
    if via == "api":
        with pytest.raises(ValueError, match=refusal):
            _upgrade(str(path))
    else:
        capsys.readouterr()  # training progress
        assert main([str(path), "--recipe", _RECIPE]) == 1
        assert re.search(refusal, capsys.readouterr().err)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["legacy.eq"]


# The repair a refusal of a 0.1.x file whose embedding holds NaN or infinite values
# names.
_NON_FINITE_REPAIR = (
    "it was left unchanged. Train a new model and save it, or replace those values "
    "with finite ones in EQUINE 0.1.x, save the model again and upgrade that file."
)


@pytest.mark.parametrize(
    "kind, value",
    [
        ("protonet", float("nan")),
        ("protonet", float("inf")),
        ("protonet-buffer", float("nan")),
        ("protonet-attribute", float("nan")),
        ("gp", float("nan")),
        ("gp-complex", complex(float("nan"), 0.0)),
    ],
    ids=[
        "protonet-nan",
        "protonet-inf",
        "protonet-nan-buffer",
        "protonet-nan-attribute",
        "gp-nan-precision",
        "gp-complex-nan",
    ],
)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refuses_an_embedding_holding_non_finite_values(
    tmp_path, kind, value
) -> None:
    """A 0.1.x file whose embedding holds a NaN or infinite parameter (real or
    complex), or a NaN buffer or tensor attribute that the supplied architecture
    stores, is refused, naming the file, those tensors and the repair, and left
    unchanged; an EquineGP whose precision matrix is NaN too gets the
    same refusal.
    Replacing those values with finite ones and saving the file again converts it
    (the GP once its precision is finite too)."""

    @eq.embedding_architecture("equine.tests.scaled")
    class Scaled(BasicEmbeddingModel):
        def __init__(self, tensor_dim: int, num_classes: int) -> None:
            super().__init__(tensor_dim, num_classes)
            self.register_buffer("scale", torch.ones(tensor_dim))

        def forward(self, x):
            return self.linear_relu_stack(x * self.scale)

    class ScaledAttribute(BasicEmbeddingModel):
        def __init__(self, tensor_dim: int, num_classes: int) -> None:
            super().__init__(tensor_dim, num_classes)
            self.scale = torch.ones(tensor_dim)

        def forward(self, x):
            return self.linear_relu_stack(x * self.scale)

    @eq.embedding_architecture("equine.tests.complex_linear")
    class ComplexLinear(torch.nn.Module):
        def __init__(self, tensor_dim: int, num_classes: int) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(tensor_dim, num_classes, dtype=torch.complex64)

        def forward(self, x):
            return self.lin(x.to(torch.complex64)).abs()

    if kind == "gp":
        model, X = _trained_gp()
        write_legacy, architecture = _write_legacy_gp_file, BasicEmbeddingModel
    elif kind == "gp-complex":
        model, X = _trained_gp(ComplexLinear(6, 3))
        write_legacy, architecture = _write_legacy_gp_file, ComplexLinear
    else:
        dataset, X = _tiny_dataset()
        embedding = (ScaledAttribute if kind == "protonet-attribute" else Scaled)(6, 3)
        model = eq.EquineProtonet(embedding, 3, ood_distance="rmd_sqrt")
        model.train_model(
            dataset,
            num_episodes=5,
            calib_frac=0.2,
            support_size=10,
            way=3,
            episode_size=30,
        )
        write_legacy, architecture = _write_legacy_protonet_file, Scaled
    embedding = model.embedding_model
    tensors = dict(
        itertools.chain(embedding.named_parameters(), embedding.named_buffers())
    )
    if isinstance(getattr(embedding, "scale", None), torch.Tensor):
        tensors["scale"] = embedding.scale
    spoiled = {
        "protonet": ["linear_relu_stack.0.weight"],
        "protonet-buffer": ["scale"],
        "protonet-attribute": ["scale"],
        "gp": [name for name, _ in embedding.named_parameters()],
        "gp-complex": ["lin.weight"],
    }[kind]
    kept = {name: tensors[name].detach().clone() for name in spoiled}
    precision = model.model.precision.clone() if kind == "gp" else None
    with torch.no_grad():
        for name in spoiled:
            tensors[name].view(-1)[0] = value
        if precision is not None:
            model.model.precision.fill_(value)
    path = tmp_path / "legacy.eq"
    write_legacy(model, str(path))
    before = path.read_bytes()

    with pytest.raises(ValueError) as err:
        upgrade_model_file(str(path), architecture(6, 3))

    assert str(err.value) == (
        f"'{path}' holds an embedding with NaN or infinite values in "
        f"{', '.join(spoiled[:5])}; {_NON_FINITE_REPAIR}"
    )
    assert path.read_bytes() == before
    with torch.no_grad():
        for name in spoiled:
            tensors[name].copy_(kept[name])
    write_legacy(model, str(path))
    if precision is not None:
        with pytest.raises(ValueError, match=r"precision'\] does not invert"):
            upgrade_model_file(str(path), architecture(6, 3))
        model.model.precision.copy_(precision)
        write_legacy(model, str(path))
    assert upgrade_model_file(str(path), architecture(6, 3)) == str(path)
    _assert_same_predictions(model, eq.load_equine_model(str(path)), X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_converts_an_embedding_whose_buffer_holds_infinities(tmp_path) -> None:
    """A 0.1.x file whose embedding holds a buffer of minus infinities (a mask) is
    converted, and the converted file predicts the same."""

    @eq.embedding_architecture("equine.tests.masked")
    class Masked(BasicEmbeddingModel):
        def __init__(self, tensor_dim: int, num_classes: int) -> None:
            super().__init__(tensor_dim, num_classes)
            mask = torch.full((num_classes, num_classes), float("-inf")).triu(1)
            self.register_buffer("mask", mask)

        def forward(self, x):
            h = self.linear_relu_stack(x)
            return h + (h.unsqueeze(-2) + self.mask).softmax(-1).sum(-2)

    dataset, X = _tiny_dataset()
    model = eq.EquineProtonet(Masked(6, 3), 3, ood_distance="rmd_sqrt")
    model.train_model(
        dataset, num_episodes=5, calib_frac=0.2, support_size=10, way=3, episode_size=30
    )
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)

    assert upgrade_model_file(path, Masked(6, 3)) == path

    reloaded = eq.load_equine_model(path)
    assert torch.equal(reloaded.embedding_model.mask, model.embedding_model.mask)
    _assert_same_predictions(model, reloaded, X)


@pytest.mark.parametrize(
    "temperature, shown",
    [
        (-64.5, "-64.5"),
        (0.0, "0.0"),
        (float("nan"), "nan"),
        (torch.tensor([1.0, 2.0]), "a torch.float32 tensor of shape (2,)"),
        (torch.ones(0, dtype=torch.float64), "a torch.float64 tensor of shape (0,)"),
    ],
    ids=["-64.5", "0.0", "nan", "two-values", "empty"],
)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refuses_a_calibrated_temperature_that_is_not_positive(
    tmp_path, temperature, shown
) -> None:
    """A legacy file whose calibrated temperature is not a finite number above 0 is
    refused, naming it (a tensor by its dtype and shape) and the repair, and left
    unchanged; the repair upgrades it."""
    model, X = _trained_protonet(use_temperature=True)
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    checkpoint["settings"]["init_temperature"] = temperature
    torch.save(checkpoint, str(path))
    before = path.read_bytes()
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"settings['init_temperature'] holds the calibrated temperature {shown}, "
        )
        + r".* left unchanged. To convert it, read it with `torch\.load\(path, "
        r"map_location='cpu', weights_only=False\)`, .* change that value",
    ):
        _upgrade(str(path))
    assert path.read_bytes() == before
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    checkpoint["settings"]["init_temperature"] = 1.0
    torch.save(checkpoint, str(path))
    _upgrade(str(path))
    model.temperature.fill_(1.0)
    _assert_same_predictions(model, eq.load_equine_model(str(path)), X)


@pytest.mark.parametrize(
    "entry, key",
    [
        ("laplace_model_save", "precision"),
        ("settings", "init_temperature"),
        ("support", 0),
    ],
    ids=["precision", "init_temperature", "support"],
)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refuses_an_entry_that_holds_no_values(tmp_path, entry, key) -> None:
    """A legacy EquineGP file whose precision matrix, calibrated temperature or support
    rows are a meta tensor is refused, naming it and the repair, and left unchanged;
    the repair upgrades it."""
    model, X = _trained_gp()
    path = tmp_path / "legacy.eq"
    _write_legacy_gp_file(model, str(path))
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    value = checkpoint[entry][key]
    checkpoint[entry][key] = torch.atleast_1d(torch.as_tensor(value)).to("meta")
    torch.save(checkpoint, str(path))
    before = path.read_bytes()
    with pytest.raises(
        ValueError,
        match=re.escape(f"{entry}[{key!r}] is a meta tensor, which holds no values)")
        + r".* left unchanged. To convert it, read it with `torch\.load\(path, "
        r"map_location='cpu', weights_only=False\)`, .* change that value",
    ):
        _upgrade(str(path))
    assert path.read_bytes() == before
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    checkpoint[entry][key] = value
    torch.save(checkpoint, str(path))
    _upgrade(str(path))
    _assert_same_predictions(model, eq.load_equine_model(str(path)), X)


def test_a_meta_tensor_in_a_container_reached_deep_first_is_found() -> None:
    """A container reached first where the depth bound cuts off its contents, then at
    the top level, is searched again, and its meta tensor is found as ``b[0][0]``."""
    shared = [[torch.empty(1, device="meta")]]
    deep = shared
    for _ in range(equine._model_file._MAX_DEPTH - 2):
        deep = [deep]
    assert equine.upgrade._meta_entry({"a": deep, "b": shared}) == "b[0][0]"


def test_a_meta_tensor_under_a_repeated_long_key_is_named_in_bounded_memory() -> None:
    """The path of a meta tensor under a chain of dicts that repeat one 100 KB key
    shows each key's repr cut to 40 characters, and finding it allocates under 2 MiB
    at its peak."""
    key, levels = "k" * 100_000, equine._model_file._MAX_DEPTH - 2
    chain = [torch.empty(1, device="meta")]
    for _ in range(levels):
        chain = {key: chain}
    tracemalloc.start()
    try:
        where = equine.upgrade._meta_entry({"a": chain})
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    shown = f"['{'k' * 39}...(truncated)]"
    assert where == "a" + shown * levels + "[0]"
    assert peak < 2 * 2**20


_DEPRECATION_TEXT = (
    "Converting files whose embedding is TorchScript (files from EQUINE 0.1.x) is "
    "deprecated: equine.upgrade is removed in the next release. Convert your files "
    "with this release."
)


@pytest.mark.parametrize("via", ["api", "cli"])
def test_upgrade_says_it_is_removed_in_the_next_release(tmp_path, capsys, via) -> None:
    """The upgrade of a legacy file emits the deprecation as a FutureWarning; the
    command line prints it."""
    model, _ = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    capsys.readouterr()  # training progress
    if via == "api":
        with pytest.warns(FutureWarning) as caught:
            assert _upgrade(path) == path
        assert _DEPRECATION_TEXT in [str(w.message) for w in caught]
    else:
        assert main([path, "--recipe", _RECIPE]) == 0
        assert capsys.readouterr() == (
            f"Upgraded {path} in place.\n",
            f"{_DEPRECATION_TEXT}\n",
        )


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_reads_a_legacy_file_when_torch_allows_its_globals(tmp_path) -> None:
    model, _ = _trained_gp()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_gp_file(model, path)
    with torch.serialization.safe_globals([io.BytesIO]):
        with pytest.raises(LegacyFormatError):
            load_checkpoint(path)
        assert _upgrade(path) == path


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_replaces_the_file_in_place_by_default(tmp_path) -> None:
    model, X = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)

    assert _upgrade(path) == path

    _assert_data_only_layout(path)
    _assert_same_predictions(model, eq.load_equine_model(path), X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.skipif(os.name == "nt", reason="os.pathconf is POSIX only")
def test_upgrade_writes_the_longest_file_name_its_directory_takes(tmp_path) -> None:
    model, X = _trained_protonet()
    name = "m" * (os.pathconf(tmp_path, "PC_NAME_MAX") - 3) + ".eq"
    path = str(tmp_path / name)
    _write_legacy_protonet_file(model, path)

    assert _upgrade(path) == path

    assert [p.name for p in tmp_path.iterdir()] == [name]
    _assert_same_predictions(model, eq.load_equine_model(path), X)


def test_upgrade_leaves_a_current_file_alone(tmp_path) -> None:
    """Nothing is written and no deprecation is issued."""
    model, _ = _trained_protonet()
    path = str(tmp_path / "current.eq")
    model.save(path)
    before = Path(path).read_bytes()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _upgrade(path, str(tmp_path / "copy.eq")) is None

    assert Path(path).read_bytes() == before
    assert not (tmp_path / "copy.eq").exists()


def _newer_model_file(path) -> None:
    newer = EQUINE_FORMAT_VERSION + 1
    save_file(
        {},
        str(path),
        metadata={
            "equine_format_version": str(newer),
            "equine": json.dumps({"equine_format_version": newer}),
        },
    )


@pytest.mark.parametrize(
    "write, message",
    [
        (_newer_model_file, "Upgrade EQUINE"),
        (
            lambda path: torch.save({"equine_format_version": 5}, path),
            r"is a PyTorch archive with equine_format_version 5, which no EQUINE "
            r"version wrote\. Upgrade a file that EQUINE saved\.",
        ),
        (
            lambda path: torch.save({"equine_format_version": 2}, path),
            r"is a format-2 file, written by a development build of EQUINE before "
            r"format 4; the upgrade converts only files saved by EQUINE 0\.1\.x\. "
            r"Save the model again with this EQUINE, or retrain it\.",
        ),
        (
            lambda path: torch.save({"equine_format_version": 3}, path),
            r"is a format-3 file, written by a development build of EQUINE before "
            r"format 4; the upgrade converts only files saved by EQUINE 0\.1\.x\. "
            r"Save the model again with this EQUINE, or retrain it\.",
        ),
    ]
    + [
        (
            lambda path, value=value: torch.save(
                {"equine_format_version": value}, path
            ),
            re.escape(
                f"is a PyTorch archive with equine_format_version {value!r}, which "
                "no EQUINE version wrote. Upgrade a file that EQUINE saved."
            ),
        )
        for value in (torch.tensor([2, 3]), torch.tensor([2]), 2.0)
    ],
    ids=["newer-model-file", "archive", "format-2", "format-3"]
    + ["tensor-2-3", "tensor-2", "float-2"],
)
def test_upgrade_does_not_downgrade_a_newer_format(
    tmp_path, capsys, write, message
) -> None:
    """A model file written by a newer EQUINE is refused by the loader with its own
    message, and a PyTorch archive declaring a format version is refused, through the
    API and the command line: format 2 or 3 as a development build's file, any other
    as a format no EQUINE version wrote. The upgrade must not unpickle any of them and
    re-stamp it as the current version."""
    path = tmp_path / "newer.eq"
    write(path)
    before = path.read_bytes()

    with pytest.raises(ValueError, match=message):
        _upgrade(str(path))
    assert main([str(path), "--recipe", _RECIPE]) == 1
    assert re.search(message, capsys.readouterr().err)

    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["newer.eq"]


def test_upgrade_refuses_to_run_on_old_torch(tmp_path, monkeypatch) -> None:
    """On torch < 2.6 the unrestricted unpickler must not run either."""
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    before = path.read_bytes()
    monkeypatch.setattr(equine.upgrade, "_torch_version", lambda: (2, 5))
    loads: list = []
    real_load = torch.load
    monkeypatch.setattr(
        torch, "load", lambda *a, **k: loads.append(k) or real_load(*a, **k)
    )

    with pytest.raises(ValueError, match="CVE-2025-32434"):
        _upgrade(str(path))

    assert path.read_bytes() == before
    assert loads == []  # the upgrade refuses before torch.load is ever called


@pytest.mark.parametrize(
    "key, value, reason",
    [
        ("blob", io.BytesIO(b"opaque"), "['blob'] is a BytesIO"),
        ("blob", b"opaque", "['blob'] is a bytes"),
        ("blob", {1, 2}, "['blob'] is a set"),
        ("label_names", np.array("abc"), "['label_names'] is a ndarray"),
        (
            "label_names",
            np.array([["a", "b"], ["c", "d"]]),
            "['label_names'] is a ndarray",
        ),
    ],
    ids=["bytesio", "bytes", "set", "names-0-d", "names-2-d"],
)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_leaves_the_original_when_the_result_is_refused(
    tmp_path, key, value, reason
) -> None:
    """A legacy file holding a value a model file does not store cannot be rewritten.
    Names are converted only from a list, a tuple or a one-dimensional array. The
    original stays, and the error says why. The directory name holds ". ", which the
    message must not be cut at."""
    model, _ = _trained_protonet()
    tmp_path = tmp_path / "my. models"
    tmp_path.mkdir()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    checkpoint = torch.load(path, weights_only=False)
    if key == "blob":
        checkpoint["train_summary"]["blob"] = value
    else:
        checkpoint[key] = value
    torch.save(checkpoint, path)
    before = path.read_bytes()

    with pytest.raises(ValueError) as err:
        _upgrade(str(path))

    assert re.fullmatch(
        f"'{re.escape(str(path))}' holds a value the upgrade does not convert "
        rf"\(Cannot save: checkpoint.*{re.escape(reason)}, which a model file does "
        r"not store; .*\); it was left unchanged\. To convert it, read it with "
        r"`torch\.load\(path, map_location='cpu', weights_only=False\)`, which runs "
        r"code from the file, so only if you trust it, change that value, write it "
        r"back with torch\.save, and upgrade it again\.",
        str(err.value),
    ), str(err.value)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["legacy.eq"]


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refusing_a_deeply_nested_value_names_its_key_and_type(
    tmp_path,
) -> None:
    """A legacy file whose train_summary holds an array ten keys deep, under keys of up
    to 95 characters, is refused naming the array's own key, its type and every type
    a model file stores, in a reason of at most 500 characters."""
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    checkpoint = torch.load(path, weights_only=False)
    entry: object = np.arange(4)
    for key in reversed(
        [
            "cross_validation",
            "fold_3",
            "data_sources",
            "/mnt/shared/projects/vehicle-classification/datasets/2023-q4/"
            "train_split_v3_balanced.parquet",
            "per_class",
            "Vehicle - heavy goods (articulated, more than 7.5 tonnes)",
            "confused_with",
            "Vehicle - light goods (rigid, up to 3.5 tonnes, incl. vans)",
            "example_indices",
        ]
    ):
        entry = {key: entry}
    checkpoint["train_summary"]["report"] = entry
    torch.save(checkpoint, path)

    with pytest.raises(ValueError) as err:
        _upgrade(str(path))

    found = re.search(r"\((Cannot save: .*)\); it was left unchanged", str(err.value))
    assert found is not None, str(err.value)
    reason = found.group(1)
    assert reason.startswith("Cannot save: checkpoint['train_summary']['report']")
    assert reason.endswith(
        "['example_indices'] is a ndarray, which a model file does not store; use "
        "None, bool, int, float, str, list, tuple, dict, OrderedDict, torch.Size or "
        "torch.Tensor."
    ), reason
    assert len(reason) <= 500


@pytest.mark.parametrize("train, write_legacy", LEGACY_CASES)
@pytest.mark.parametrize(
    "container", [list, tuple, np.array], ids=["list", "tuple", "ndarray"]
)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_turns_names_into_a_list_of_plain_strings(
    tmp_path, train, write_legacy, container
) -> None:
    """Names from LabelEncoder are numpy strings or arrays, which a model file does
    not store; the loaders also require a list, whatever the file held."""
    model, _ = train()
    model.feature_names = container([np.str_(f"f{i}") for i in range(6)])
    model.label_names = container([np.str_(n) for n in ("a", "b", "c")])
    path = str(tmp_path / "legacy.eq")
    write_legacy(model, path)

    _upgrade(path)

    checkpoint = load_checkpoint(path)
    features = [f"f{i}" for i in range(6)]
    for key, expected in (
        ("label_names", ["a", "b", "c"]),
        ("feature_names", features),
    ):
        names = checkpoint[key]
        assert type(names) is list and all(type(n) is str for n in names)
        assert names == expected
    reloaded = eq.load_equine_model(path)
    assert reloaded.label_names == ["a", "b", "c"]
    assert reloaded.feature_names == features


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refuses_names_the_loader_would_refuse(tmp_path) -> None:
    """A value the loader refuses fails the upgrade's reload check; the original
    stays."""
    model, _ = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["label_names"] = "ab"
    torch.save(checkpoint, path)
    before = Path(path).read_bytes()

    with pytest.raises(
        ValueError,
        match=r"holds a value the upgrade does not convert \(Model file's label_names "
        r"must be None or a list of strings; got 'ab'\.\); it was left unchanged",
    ):
        _upgrade(path)
    assert Path(path).read_bytes() == before
    assert not list(tmp_path.glob(".*.upgrading"))


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_in_place_keeps_a_relative_path(tmp_path, monkeypatch, capsys) -> None:
    """The documented invocation is `python -m equine.upgrade old.eq --recipe ...`
    from the file's directory; the result must be reported as an in-place upgrade."""
    model, X = _trained_protonet()
    _write_legacy_protonet_file(model, str(tmp_path / "old.eq"))
    _write_legacy_protonet_file(model, str(tmp_path / "old2.eq"))
    monkeypatch.chdir(tmp_path)

    assert _upgrade("old.eq") == "old.eq"
    assert main(["old2.eq", "--recipe", _RECIPE]) == 0
    assert "Upgraded old2.eq in place." in capsys.readouterr().out
    _assert_same_predictions(model, eq.load_equine_model("old2.eq"), X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_turns_numpy_scalars_into_python_values(tmp_path) -> None:
    """A numpy integer anywhere in the settings or the training summary is written
    as a Python int."""
    model, X = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["settings"]["emb_out_dim"] = np.int64(3)
    checkpoint["train_summary"]["numTrainExamples"][0]["numExamples"] = np.int64(40)
    torch.save(checkpoint, path)

    _upgrade(path)

    upgraded = load_checkpoint(path)
    assert type(upgraded["settings"]["emb_out_dim"]) is int
    assert type(upgraded["train_summary"]["numTrainExamples"][0]["numExamples"]) is int
    _assert_same_predictions(model, eq.load_equine_model(path), X)


def _refuse_read_only_targets(monkeypatch) -> None:
    """Make os.replace and os.remove refuse a read-only file, as Windows does."""
    replace, remove = os.replace, os.remove

    def read_only(path) -> bool:
        return os.path.exists(path) and not os.stat(path).st_mode & 0o200

    def windows_replace(src, dst):
        if read_only(dst):
            raise PermissionError(13, "Access is denied", dst)
        replace(src, dst)

    def windows_remove(path):
        if read_only(path):
            raise PermissionError(13, "Access is denied", path)
        remove(path)

    monkeypatch.setattr(os, "replace", windows_replace)
    monkeypatch.setattr(os, "remove", windows_remove)
    monkeypatch.setattr(equine.upgrade, "_RENAME_NEEDS_A_WRITABLE_TARGET", True)


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("fchmod", [True, False], ids=["fchmod", "no-fchmod"])
def test_upgrade_replaces_a_read_only_file_the_os_refuses_to_replace(
    tmp_path, monkeypatch, fchmod
) -> None:
    model, X = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    os.chmod(path, 0o444)
    _refuse_read_only_targets(monkeypatch)
    if not fchmod:
        monkeypatch.delattr(os, "fchmod", raising=False)

    _upgrade(str(path))

    assert os.stat(path).st_mode & 0o777 == 0o444
    assert not list(tmp_path.glob(".*.upgrading"))
    _assert_same_predictions(model, eq.load_equine_model(str(path)), X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("fchmod", [True, False], ids=["fchmod", "no-fchmod"])
def test_upgrade_restores_a_read_only_file_when_the_move_fails(
    tmp_path, monkeypatch, fchmod
) -> None:
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    os.chmod(path, 0o444)
    before = path.read_bytes()
    _refuse_read_only_targets(monkeypatch)
    if not fchmod:
        monkeypatch.delattr(os, "fchmod", raising=False)

    def refuse(src, dst):
        raise PermissionError(13, "Access is denied", dst)

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(PermissionError):
        _upgrade(str(path))

    assert os.stat(path).st_mode & 0o777 == 0o444
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".*.upgrading"))


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
@pytest.mark.parametrize("windows", [False, True], ids=["posix", "windows-link"])
def test_upgrade_leaves_files_alone_when_a_retry_cannot_help(
    tmp_path, monkeypatch, windows
) -> None:
    """A refused rename is retried only where a read-only target blocks it
    (Windows), and not when the target has become a link in the meantime: no
    file's mode is changed."""
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    os.chmod(victim, 0o600)
    output = tmp_path / "out.eq"
    output.write_bytes(b"theirs")
    os.chmod(output, 0o444)
    monkeypatch.setattr(equine.upgrade, "_RENAME_NEEDS_A_WRITABLE_TARGET", windows)
    chmodded = []
    chmod = os.chmod

    def spy(target, mode, **kwargs):
        chmodded.append(os.fspath(target))
        chmod(target, mode, **kwargs)

    def refuse(src, dst):
        if windows:  # a link swapped in while the rename was refused
            os.remove(dst)
            os.symlink(victim, dst)
        raise PermissionError(1, "Operation not permitted", dst)

    monkeypatch.setattr(os, "chmod", spy)
    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(PermissionError):
        _upgrade(str(path), str(output))

    assert str(output) not in chmodded
    assert os.stat(victim).st_mode & 0o777 == 0o600
    assert victim.read_text() == "keep me"


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.skipif(os.name == "nt", reason="group and other bits are POSIX")
@pytest.mark.parametrize("fchmod", [True, False], ids=["fchmod", "no-fchmod"])
@pytest.mark.parametrize("mode", [0o640, 0o444])
def test_upgrade_moves_a_file_that_already_has_the_targets_bits(
    tmp_path, monkeypatch, mode, fchmod
) -> None:
    model, X = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    os.chmod(path, mode)
    if not fchmod:
        monkeypatch.delattr(os, "fchmod", raising=False)
    modes_at_move = []
    chmodded = []
    replace, chmod = os.replace, os.chmod

    def replace_spy(src, dst):
        modes_at_move.append(os.stat(src).st_mode & 0o777)
        replace(src, dst)

    def chmod_spy(target, mode, **kwargs):
        chmodded.append(os.fspath(target))
        chmod(target, mode, **kwargs)

    monkeypatch.setattr(os, "replace", replace_spy)
    monkeypatch.setattr(os, "chmod", chmod_spy)
    old_umask = os.umask(0o077)
    try:
        _upgrade(str(path))
    finally:
        os.umask(old_umask)

    assert modes_at_move == [mode]
    assert [os.path.basename(p).endswith(".upgrading") for p in chmodded] == (
        [] if fchmod else [True]
    )
    assert os.stat(path).st_mode & 0o777 == mode
    _assert_same_predictions(model, eq.load_equine_model(str(path)), X)


def _swap_during_the_checks(monkeypatch, swap) -> None:
    """Run ``swap`` once the rewritten file is written and read back, before
    its embedding is compared and it is moved into place."""
    compare = equine.upgrade._require_same_embedding
    swapped = []

    def spy(*args):
        if not swapped:
            swapped.append(True)
            swap()
        return compare(*args)

    monkeypatch.setattr(equine.upgrade, "_require_same_embedding", spy)


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.skipif(os.name == "nt", reason="needs POSIX links and permission bits")
@pytest.mark.parametrize("existing", [True, False], ids=["existing", "new"])
@pytest.mark.parametrize(
    "replacement",
    ["symlink", "symlink-to-written", "dangling-symlink", "hard-link", "removed"],
)
def test_upgrade_refuses_a_rewritten_file_swapped_before_the_move(
    tmp_path, monkeypatch, replacement, existing
) -> None:
    """Another file put at the temp name is neither given the target's bits
    nor moved into place, even when the target's bits were changed too."""
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    output = tmp_path / "out.eq"
    if existing:
        output.write_bytes(b"theirs")
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    os.chmod(victim, 0o600)

    def swap():
        (partial,) = tmp_path.glob(".*.upgrading")
        if existing:
            os.chmod(output, 0o666)
        if replacement == "symlink-to-written":
            written = tmp_path / "written.eq"
            partial.rename(written)
            partial.symlink_to(written)
            return
        partial.unlink()
        if replacement == "symlink":
            partial.symlink_to(victim)
        elif replacement == "dangling-symlink":
            partial.symlink_to(tmp_path / "missing")
        elif replacement == "hard-link":
            os.link(victim, partial)

    _swap_during_the_checks(monkeypatch, swap)
    with pytest.raises(OSError, match="replaced or removed before it could be moved"):
        _upgrade(str(path), str(output))

    assert os.stat(victim).st_mode & 0o777 == 0o600
    assert victim.read_text() == "keep me"
    if existing:
        assert not output.is_symlink()
        assert output.read_bytes() == b"theirs"
    else:
        assert not os.path.lexists(output)
    assert not list(tmp_path.glob(".*.upgrading"))


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.skipif(os.name == "nt", reason="the temp file is checked on POSIX")
def test_upgrade_reports_the_refusal_when_a_directory_is_swapped_in(
    tmp_path, monkeypatch
) -> None:
    """A directory put at the temp name, which the clean-up cannot remove,
    does not hide the refusal."""
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    output = tmp_path / "out.eq"
    output.write_bytes(b"theirs")

    def swap():
        (partial,) = tmp_path.glob(".*.upgrading")
        partial.unlink()
        partial.mkdir()
        (partial / "theirs.txt").write_text("")

    _swap_during_the_checks(monkeypatch, swap)
    with pytest.raises(OSError, match="replaced or removed before it could be moved"):
        _upgrade(str(path), str(output))

    assert output.read_bytes() == b"theirs"
    (left,) = tmp_path.glob(".*.upgrading")
    assert left.is_dir()


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("failing", ["flush", "close"])
def test_upgrade_reports_a_write_that_fails_when_flushed(
    tmp_path, monkeypatch, failing
) -> None:
    """A rewritten file that cannot be flushed, when it is written or when it
    is closed before the move, is reported with its name and removed."""
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    before = path.read_bytes()

    class FullDisk(io.BufferedWriter):
        closing = False

        def flush(self):
            if failing == "flush" or self.closing:
                raise OSError(28, "No space left on device")
            super().flush()

        def close(self):
            self.closing = True
            super().close()

    monkeypatch.setattr(
        os, "fdopen", lambda descriptor, *args: FullDisk(io.FileIO(descriptor, "wb"))
    )
    with pytest.raises(
        OSError, match=r"Could not write '.*\.upgrading'.*No space left on device"
    ):
        _upgrade(str(path))

    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["legacy.eq"]


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_reports_a_failed_check_when_the_file_cannot_be_closed(
    tmp_path, monkeypatch
) -> None:
    """An error from closing the rewritten file does not hide the error that
    stopped the upgrade."""
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    before = path.read_bytes()

    class QuotaAtClose(io.FileIO):
        def close(self):
            super().close()
            raise OSError(122, "Disk quota exceeded")

    def refuse(*args):
        raise ValueError("does not reproduce the archive's outputs")

    monkeypatch.setattr(
        os,
        "fdopen",
        lambda descriptor, *args: io.BufferedWriter(QuotaAtClose(descriptor, "wb")),
    )
    monkeypatch.setattr(equine.upgrade, "_require_same_embedding", refuse)
    with pytest.raises(ValueError, match="does not reproduce"):
        _upgrade(str(path))

    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["legacy.eq"]


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_closes_the_rewritten_file_before_moving_it(
    tmp_path, monkeypatch
) -> None:
    """The rewritten file is closed before it is renamed."""
    model, X = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    opened = []
    closed_at_move = []
    fdopen, replace = os.fdopen, os.replace

    def fdopen_spy(*args, **kwargs):
        opened.append(fdopen(*args, **kwargs))
        return opened[-1]

    def replace_spy(src, dst):
        closed_at_move.append([file.closed for file in opened])
        replace(src, dst)

    monkeypatch.setattr(os, "fdopen", fdopen_spy)
    monkeypatch.setattr(os, "replace", replace_spy)
    _upgrade(str(path))

    assert closed_at_move == [[True]]
    _assert_same_predictions(model, eq.load_equine_model(str(path)), X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_upgrade_refuses_an_output_link_that_cannot_be_followed(
    tmp_path, capsys
) -> None:
    """Refused, like the other arguments, before the file is unpickled."""
    path, marker = _legacy_file_with_payload(tmp_path)
    loop = tmp_path / "loop.eq"
    loop.symlink_to(loop)
    capsys.readouterr()  # training progress

    with pytest.raises(ValueError, match="is a symbolic link that cannot be followed"):
        _upgrade(path, str(loop))
    assert main([path, "--recipe", _RECIPE, "-o", str(loop)]) == 1
    assert "cannot be followed" in capsys.readouterr().err

    assert not marker.exists()
    assert loop.is_symlink()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["legacy.eq", "loop.eq"]


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_upgrade_refuses_a_target_that_became_a_link(tmp_path, monkeypatch) -> None:
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    output = tmp_path / "out.eq"
    output.write_bytes(b"theirs")
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    os.chmod(victim, 0o600)

    def swap():
        output.unlink()
        output.symlink_to(victim)

    _swap_during_the_checks(monkeypatch, swap)
    with pytest.raises(OSError, match="became a symbolic link during the upgrade"):
        _upgrade(str(path), str(output))

    assert output.is_symlink()
    assert os.stat(victim).st_mode & 0o777 == 0o600
    assert victim.read_text() == "keep me"
    assert not list(tmp_path.glob(".*.upgrading"))


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize(
    "folder",
    [
        "models",
        pytest.param(
            "back\\slash",
            marks=pytest.mark.skipif(
                os.name == "nt", reason="backslash is a path separator"
            ),
        ),
    ],
)
@pytest.mark.parametrize("fchmod", [True, False], ids=["fchmod", "no-fchmod"])
@pytest.mark.parametrize("via", ["api", "cli"])
def test_upgrade_warns_when_the_mode_cannot_be_copied(
    tmp_path, monkeypatch, capsys, folder, fchmod, via
) -> None:
    """A filesystem that rejects mode changes still gets the upgraded file, with a
    warning from the API and a note on the command line's stderr."""
    model, X = _trained_protonet()
    (tmp_path / folder).mkdir()
    path = str(tmp_path / folder / "legacy.eq")
    _write_legacy_protonet_file(model, path)

    def refuse(target, mode, **kwargs):
        raise PermissionError(1, "Operation not permitted", os.fspath(target))

    def refuse_descriptor(descriptor, mode):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "chmod", refuse)
    if fchmod:
        monkeypatch.setattr(os, "fchmod", refuse_descriptor, raising=False)
    else:
        monkeypatch.delattr(os, "fchmod", raising=False)
    capsys.readouterr()  # training progress
    if via == "api":
        with pytest.warns(
            UserWarning, match="permission bits of '.*legacy.eq'"
        ) as caught:
            _upgrade(path)
        assert not any(".upgrading" in str(w.message) for w in caught)
    else:
        assert main([path, "--recipe", _RECIPE]) == 0
        out, err = capsys.readouterr()
        assert out == f"Upgraded {path} in place.\n"
        assert err.startswith(f"note: Could not copy the permission bits of '{path}'")
        assert ".upgrading" not in err
    _assert_same_predictions(model, eq.load_equine_model(path), X)

    # The warning names the file whose bits were read: the one being replaced.
    other = str(tmp_path / "other.eq")
    _write_legacy_protonet_file(model, other)
    existing = str(tmp_path / "existing.eq")
    _write_legacy_protonet_file(model, existing)
    if via == "api":
        with pytest.warns(UserWarning, match="permission bits of '.*existing.eq'"):
            _upgrade(other, existing)
    else:
        assert main([other, "-o", existing, "--recipe", _RECIPE]) == 0
        assert capsys.readouterr().err.startswith(
            f"note: Could not copy the permission bits of '{existing}'"
        )


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_a_converted_file_that_reads_back_different_is_not_kept(
    tmp_path, monkeypatch
) -> None:
    model, _ = _trained_protonet()
    path = str(tmp_path / "m.eq")
    _write_legacy_protonet_file(model, path)
    before = Path(path).read_bytes()

    def altered(file: str) -> dict:
        checkpoint = load_checkpoint(file)
        checkpoint["support"][0] = checkpoint["support"][0] + 1
        return checkpoint

    monkeypatch.setattr(equine.upgrade, "load_checkpoint", altered)
    with pytest.raises(ValueError, match="does not read back as written; '.*m.eq' was"):
        _upgrade(path)
    assert Path(path).read_bytes() == before
    assert os.listdir(tmp_path) == ["m.eq"]


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_the_repair_for_a_weighted_outlier_kde_lets_the_file_convert(tmp_path) -> None:
    """A legacy file whose outlier KDE has unequal weights is refused; the repair the
    refusal names, followed with only the file, converts it."""
    model, X = _trained_protonet()
    points = model.outlier_score_kde[0].dataset
    weights = np.arange(1.0, points.shape[1] + 1)
    model.outlier_score_kde[0] = gaussian_kde(points, weights=weights)
    path = str(tmp_path / "m.eq")
    _write_legacy_protonet_file(model, path)
    with pytest.raises(
        ValueError,
        match=re.escape("outlier_kde[0] has unequal weights")
        + ".*"
        + re.escape(
            "read it with `torch.load(path, map_location='cpu', weights_only=False)`"
        ),
    ):
        _upgrade(path)

    repaired = torch.load(path, map_location="cpu", weights_only=False)
    repaired["outlier_kde"][0] = gaussian_kde(repaired["outlier_kde"][0].dataset)
    torch.save(repaired, path)
    assert _upgrade(path) == path
    model.outlier_score_kde[0] = repaired["outlier_kde"][0]
    _assert_same_predictions(model, eq.load_equine_model(path), X)


@pytest.mark.parametrize("tag", ["cpu", "meta"])
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_the_repair_a_refused_upgrade_names_lets_the_file_convert(
    tmp_path, monkeypatch, tag
) -> None:
    """The repair a refused upgrade names, followed as written, converts the file,
    also when its storages are tagged for another device ("meta", whose tensors
    hold no data)."""
    model, X = _trained_protonet()
    path = str(tmp_path / "m.eq")
    _write_legacy_protonet_file(model, path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["train_summary"]["blob"] = torch.ones(2, dtype=torch.uint16)
    with monkeypatch.context() as patch:
        patch.setattr(torch.serialization, "location_tag", lambda storage: tag)
        torch.save(checkpoint, path)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "read it with `torch.load(path, map_location='cpu', weights_only=False)`"
        ),
    ):
        _upgrade(path)

    repaired = torch.load(path, map_location="cpu", weights_only=False)
    repaired["train_summary"]["blob"] = repaired["train_summary"]["blob"].int()
    torch.save(repaired, path)
    assert _upgrade(path) == path
    _assert_same_predictions(model, eq.load_equine_model(path), X)


def _nested(levels: int):
    """1 inside ``levels`` nested lists."""
    value = 1
    for _ in range(levels):
        value = [value]
    return value


def _list_holding_itself():
    loop = []
    loop.append(loop)
    return loop


_PROTONET = (_trained_protonet, _write_legacy_protonet_file)
_GP = (_trained_gp, _write_legacy_gp_file)
# Most levels of _nested that a model file holds as a value in its train_summary.
_DEEPEST = equine._model_file._MAX_DEPTH - 2

# The route a refusal of a value of a 0.1.x file names.
_ROUTE = (
    "it was left unchanged. To convert it, read it with `torch.load(path, "
    "map_location='cpu', weights_only=False)`, which runs code from the file, so only "
    "if you trust it, change that value, write it back with torch.save, and upgrade "
    "it again."
)
_ARCHITECTURE = (
    "pass the registered architecture the file's embedding was built from "
    "(embedding_model=, or --recipe on the command line)"
)


@pytest.mark.parametrize(
    "train, write_legacy, keys, change, reason",
    [
        pytest.param(
            *_PROTONET,
            ["train_summary"],
            lambda c: c["train_summary"].pop("modelType"),
            "Model file has a malformed train_summary",
            id="train-summary-without-model-type",
        ),
        pytest.param(
            *_PROTONET,
            ["outlier_kde"],
            lambda c: c["outlier_kde"].update({9: c["outlier_kde"][0]}),
            "Model file's outlier_kde has labels [0, 1, 2, 9]",
            id="kde-label-not-in-support",
        ),
        pytest.param(
            *_PROTONET,
            ["outlier_kde"],
            lambda c: c["outlier_kde"].pop(0),
            "Model file's outlier_kde has labels [1, 2]",
            id="support-label-without-kde",
        ),
        pytest.param(
            *_GP,
            ["num_data"],
            lambda c: c.update(num_data=4 * c["num_data"]),
            "Model file's laplace_model_save['seen_data']",
            id="num-data-above-seen-data",
        ),
        pytest.param(
            *_GP,
            ["laplace_model_save"],
            lambda c: c["laplace_model_save"]["beta.weight"].fill_(float("nan")),
            "Model file's laplace_model_save['beta.weight'] holds NaN",
            id="nan-laplace-weight",
        ),
        pytest.param(
            *_PROTONET,
            ["support", "outlier_kde"],
            lambda c: [
                c[k].pop(label) for k in ("support", "outlier_kde") for label in (1, 2)
            ],
            "Model file's support holds one class",
            id="one-class",
        ),
        pytest.param(
            *_PROTONET,
            ["support"],
            lambda c: c["support"].update({0: c["support"][0][:1]}),
            "Model file's support holds 1 example(s) of class 0",
            id="one-row",
        ),
        pytest.param(
            *_PROTONET,
            ["support"],
            lambda c: c["support"].update({0: torch.zeros(4, 7)}),
            "Model file's support is malformed",
            id="support-the-archive-cannot-read",
        ),
        pytest.param(
            *_PROTONET,
            ["settings"],
            lambda c: c["settings"].update(extra=1),
            "Model file's settings contain 1 key(s)",
            id="unknown-setting",
        ),
        pytest.param(
            *_PROTONET,
            ["settings"],
            lambda c: c["settings"].update(emb_out_dim=7),
            "Model file's settings['emb_out_dim'] is not the 3 features its "
            "embedding model outputs, which the model head takes.)",
            id="emb-out-dim-not-the-embedding-width",
        ),
        pytest.param(
            *_PROTONET,
            ["train_summary"],
            lambda c: c.update(train_summary=[""]),
            "Model file has a malformed train_summary",
            id="train-summary-not-a-dictionary",
        ),
        pytest.param(
            *_GP,
            ["train_summary"],
            lambda c: c["train_summary"].update(extra=_nested(_DEEPEST + 1)),
            "train_summary nests values more than",
            id="train-summary-nested-too-deep",
        ),
        pytest.param(
            *_GP,
            ["train_summary"],
            lambda c: c["train_summary"].update(extra=_list_holding_itself()),
            "train_summary nests values more than",
            id="train-summary-holding-itself",
        ),
        pytest.param(
            *_PROTONET,
            ["embed_jit_save"],
            lambda c: c.update(embed_jit_save=42),
            "embed_jit_save is not the io.BytesIO of a TorchScript archive",
            id="archive-not-a-bytesio",
        ),
        pytest.param(
            *_GP,
            ["laplace_model_save"],
            lambda c: c["laplace_model_save"]["precision"].fill_(float("nan")),
            "laplace_model_save['precision'] does not invert",
            id="precision",
        ),
    ],
)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_a_refused_0_1_x_file_converts_once_the_named_value_is_changed(
    tmp_path, monkeypatch, train, write_legacy, keys, change, reason
) -> None:
    """A 0.1.x file holding a value that the upgrade or the loader refuses is refused,
    naming that value and the route someone holding only the file can follow. The
    file's storages are tagged for a device this machine lacks; the route, followed as
    written with the right values for ``keys``, converts the file."""
    model, X = train()
    path = str(tmp_path / "m.eq")
    write_legacy(model, path)
    original = torch.load(path, map_location="cpu", weights_only=False)
    changed = torch.load(path, map_location="cpu", weights_only=False)
    change(changed)
    with monkeypatch.context() as patch:
        patch.setattr(torch.serialization, "location_tag", lambda storage: "meta")
        torch.save(changed, path)
    before = Path(path).read_bytes()

    with pytest.raises(ValueError) as err:
        _upgrade(path)

    start = f"'{path}' holds a value the upgrade does not convert ("
    end = "); " + _ROUTE
    message = str(err.value)
    assert message.startswith(start + reason) and message.endswith(end), message
    loader_repair = r"save\(\)|Save |[Tt]rain |[Ll]oad the file|[Bb]uild the model"
    assert not re.search(loader_repair, message[len(start) : -len(end)]), message
    assert Path(path).read_bytes() == before
    repaired = torch.load(path, map_location="cpu", weights_only=False)
    repaired.update({key: original[key] for key in keys})
    torch.save(repaired, path)
    assert _upgrade(path) == path
    _assert_same_predictions(model, eq.load_equine_model(path), X)


@pytest.mark.parametrize(
    "case, repair",
    [
        (
            "archive-does-not-load",
            "Save the model again with the EQUINE 0.1.x code that built it, and "
            "upgrade that file.",
        ),
        ("loader-type-error", _ROUTE),
        ("other-weights", _ARCHITECTURE + "."),
        (
            "unreadable-check-inputs",
            _ARCHITECTURE + ", and check inputs that embedding reads.",
        ),
        ("other-output-shape", _ARCHITECTURE + "."),
        ("other-outputs", _ARCHITECTURE + "."),
    ],
)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refusals_name_a_repair_the_file_allows(
    tmp_path, monkeypatch, case, repair
) -> None:
    """Each refusal of the upgrade names a repair someone holding only the 0.1.x file
    can follow, and leaves the file unchanged. The archive and architecture repairs
    are followed here; the route of the file's values is followed in
    test_a_refused_0_1_x_file_converts_once_the_named_value_is_changed, and the
    loader's TypeError is simulated, with no value of the file to change."""
    model, X, path = _gp_file_without_support(tmp_path)
    rows = X[:16]

    @eq.embedding_architecture("equine.tests.another_forward")
    class AnotherForward(BasicEmbeddingModel):
        def forward(self, x):
            out = super().forward(x)
            return out[:, :2] if case == "other-output-shape" else torch.tanh(out)

    def type_error(*args, **kwargs):
        raise TypeError("a loader defect")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if case == "archive-does-not-load":
        checkpoint["embed_jit_save"] = io.BytesIO(b"not an archive")
    torch.save(checkpoint, path)
    before = Path(path).read_bytes()
    embedding = {
        "other-weights": BasicEmbeddingModel(6, 4),
        "other-output-shape": AnotherForward(6, 3),
        "other-outputs": AnotherForward(6, 3),
    }.get(case, BasicEmbeddingModel(6, 3))
    inputs = rows[:, :5] if case == "unreadable-check-inputs" else rows

    with monkeypatch.context() as patch:
        if case == "loader-type-error":
            patch.setattr(eq.EquineGP, "load", type_error)
        with pytest.raises(ValueError) as err:
            upgrade_model_file(path, embedding, check_inputs=inputs)

    assert str(err.value).endswith(repair), str(err.value)
    assert Path(path).read_bytes() == before
    if repair == _ROUTE:
        return
    if case == "archive-does-not-load":
        _write_legacy_gp_file(model, path)
    assert _upgrade(path, check_inputs=rows) == path
    _assert_same_predictions(model, eq.load_equine_model(path), X)


def test_upgrade_converts_a_shared_value_once_and_refuses_one_nested_too_deep() -> None:
    """A list reached along two paths of a train_summary is converted once. A list
    nested as deep as a model file refuses is refused by name, at any depth; one level
    less converts."""
    from equine.upgrade import _current_layout

    shared = [np.float64(1.5)]
    layout = _current_layout({"train_summary": {"a": shared, "b": shared}})
    summary = layout["train_summary"]
    assert summary == {"a": [1.5], "b": [1.5]} and summary["a"] is summary["b"]
    deepest = {"train_summary": {"x": _nested(_DEEPEST)}}
    equine._model_file.encode(_current_layout(deepest))
    for levels in (_DEEPEST + 1, 5000):
        checkpoint = {"train_summary": {"x": _nested(levels)}}
        with pytest.raises(ValueError, match="nests values more than"):
            equine._model_file.encode(checkpoint)
        with pytest.raises(ValueError, match="^train_summary nests values more than"):
            _current_layout(checkpoint)


def test_upgrade_refuses_a_shared_value_reached_again_too_deep() -> None:
    """A list reached first near the top of a train_summary, then again so deep that
    its contents are nested as deep as a model file refuses, is refused by name."""
    shared = _nested(_DEEPEST - 4)
    deep = shared
    for _ in range(5):
        deep = [deep]
    checkpoint = {"train_summary": {"a": shared, "b": deep}}
    with pytest.raises(ValueError, match="^train_summary nests values more than"):
        equine.upgrade._current_layout(checkpoint)


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refuses_a_file_holding_contains_executable_before_converting_it(
    tmp_path, monkeypatch, value
) -> None:
    """A file without a format version that holds contains_executable, which no file
    from EQUINE 0.1.x holds, is refused before it is converted. The refusal's repair,
    saving the model again, gives a file that loads."""
    model, X = _trained_protonet()
    path = str(tmp_path / "m.eq")
    _write_legacy_protonet_file(model, path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint["contains_executable"] = value
    torch.save(checkpoint, path)
    before = Path(path).read_bytes()

    def converted(*args):
        raise AssertionError("the file was converted")

    with monkeypatch.context() as patch:
        patch.setattr(equine._model_file, "to_bytes", converted)
        with pytest.raises(ValueError) as err:
            _upgrade(path)
    assert str(err.value) == (
        f"'{path}' holds contains_executable, which no file from EQUINE 0.1.x holds, "
        "so this file was not saved by an EQUINE version the upgrade converts. Save "
        "the model again with this EQUINE, or retrain it."
    )
    assert Path(path).read_bytes() == before
    model.save(path)
    assert _upgrade(path) is None
    _assert_same_predictions(model, eq.load_equine_model(path), X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_of_a_torchscript_embedding_with_complex_weights(tmp_path) -> None:
    """Complex weights and a complex128 buffer of a 0.1.x file's TorchScript embedding
    are converted bit for bit, and the model predicts the same."""

    @eq.embedding_architecture("equine.tests.complex_weights")
    class ComplexWeights(torch.nn.Module):
        def __init__(self, tensor_dim: int, num_classes: int) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(tensor_dim, num_classes, dtype=torch.complex64)
            angles = torch.arange(float(num_classes**2)).reshape(num_classes, -1)
            phase = torch.polar(torch.ones_like(angles), angles)
            self.register_buffer("phase", phase.to(torch.complex128))

        def forward(self, x):
            hidden = self.lin(x.to(torch.complex64))
            return (hidden @ self.phase.to(torch.complex64)).abs()

    model, X = _trained_gp(ComplexWeights(6, 3))
    path = str(tmp_path / "m.eq")
    _write_legacy_gp_file(model, path)

    assert upgrade_model_file(path, ComplexWeights(6, 3)) == path

    reloaded = eq.load_equine_model(path)
    for name, tensor in model.embedding_model.state_dict().items():
        stored = reloaded.embedding_model.state_dict()[name]
        assert stored.dtype == tensor.dtype and torch.equal(stored, tensor), name
    _assert_same_predictions(model, reloaded, X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_follows_a_symlink_and_keeps_the_mode(tmp_path) -> None:
    model, X = _trained_protonet()
    target = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(target))
    os.chmod(target, 0o600)
    link = tmp_path / "link.eq"
    link.symlink_to(target)

    assert _upgrade(str(link)) == str(target.resolve())

    assert link.is_symlink()
    assert os.stat(target).st_mode & 0o777 == 0o600
    _assert_same_predictions(model, eq.load_equine_model(str(link)), X)


@contextlib.contextmanager
def _umask(mask):
    previous = os.umask(mask)
    try:
        yield
    finally:
        os.umask(previous)


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_writes_a_private_file_for_a_private_original(
    tmp_path, monkeypatch
) -> None:
    """The written file has the original's permission bits, not the umask's,
    while it is written and while it is checked; a new output gets the
    umask's, as save() does."""
    model, X = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    os.chmod(path, 0o600)
    write_modes: list = []

    class Recording(io.BufferedWriter):
        def write(self, data):
            write_modes.append(os.fstat(self.fileno()).st_mode & 0o777)
            return super().write(data)

    modes: list = []
    compare = equine.upgrade._require_same_embedding

    def spy(*args):
        modes.extend(p.stat().st_mode & 0o777 for p in tmp_path.glob(".*.upgrading"))
        return compare(*args)

    monkeypatch.setattr(
        os, "fdopen", lambda descriptor, *args: Recording(io.FileIO(descriptor, "wb"))
    )
    monkeypatch.setattr(equine.upgrade, "_require_same_embedding", spy)
    with _umask(0o022):
        _upgrade(str(path))
    assert write_modes and set(write_modes) == {0o600}
    assert modes and set(modes) == {0o600}
    assert path.stat().st_mode & 0o777 == 0o600
    _assert_same_predictions(model, eq.load_equine_model(str(path)), X)

    _write_legacy_protonet_file(model, str(path))
    out = tmp_path / "new.eq"
    write_modes.clear()
    with _umask(0o027):
        _upgrade(str(path), str(out))
    assert write_modes and set(write_modes) == {0o640}
    assert out.stat().st_mode & 0o777 == 0o640


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX permission bits, which root bypasses",
)
@pytest.mark.parametrize("mode", [0o200, 0o000], ids=["write-only", "no-access"])
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_replaces_an_output_its_owner_cannot_read(tmp_path, mode) -> None:
    """The written file can be read back while it is checked, and the result
    gets the exact permission bits of the file it replaces."""
    model, X = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    out = tmp_path / "out.eq"
    out.write_bytes(b"replaced")
    os.chmod(out, mode)

    assert _upgrade(str(path), str(out)) == str(out)

    assert out.stat().st_mode & 0o777 == mode
    assert sorted(p.name for p in tmp_path.iterdir()) == ["legacy.eq", "out.eq"]
    os.chmod(out, 0o600)
    _assert_same_predictions(model, eq.load_equine_model(str(out)), X)


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_does_not_follow_a_link_planted_at_the_temp_name(
    tmp_path, monkeypatch
) -> None:
    """The written file is created exclusively under a random name: links at
    a predictable name, or at the name drawn, are left alone."""
    model, X = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    names = itertools.cycle(["planted", "fresh"])
    monkeypatch.setattr(equine.upgrade, "token_hex", lambda nbytes: next(names))
    links = [
        tmp_path / ".legacy.eq.upgrading",
        tmp_path / ".planted.upgrading",
    ]
    for link in links:
        link.symlink_to(victim)

    _upgrade(str(path))

    assert victim.read_text() == "keep me"
    assert not path.is_symlink()
    for link in links:
        assert link.is_symlink() and link.resolve() == victim.resolve()
    assert not (tmp_path / ".fresh.upgrading").exists()
    _assert_same_predictions(model, eq.load_equine_model(str(path)), X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_removes_its_file_when_the_write_fails(tmp_path, monkeypatch) -> None:
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    before = path.read_bytes()

    class FailingWrite(io.BufferedWriter):
        def write(self, data):
            super().write(b"partial")
            raise RuntimeError("disk full")

    monkeypatch.setattr(
        os,
        "fdopen",
        lambda descriptor, *args: FailingWrite(io.FileIO(descriptor, "wb")),
    )
    with pytest.raises(OSError, match=r"Could not write '.*\.upgrading'.*disk full"):
        _upgrade(str(path))

    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["legacy.eq"]


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize(
    "where, caller, error",
    [
        ("open", "_require_output", KeyboardInterrupt),
        ("open", "_write_checked", KeyboardInterrupt),
        ("open", "_write_checked", RuntimeError),
        ("close", "_require_output", KeyboardInterrupt),
        ("_create_partial", "_require_output", KeyboardInterrupt),
        ("_create_partial", "_write_checked", KeyboardInterrupt),
    ],
)
def test_an_interrupted_upgrade_leaves_no_file_beside_the_original(
    tmp_path, monkeypatch, where, caller, error
) -> None:
    """``error`` (a KeyboardInterrupt or a RuntimeError) raised as ``where`` returns,
    for the probe (``_require_output``) or the written file (``_write_checked``),
    leaves the original as it was and no ``.upgrading`` file, and closes the
    descriptor ``_create_partial`` returned."""
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    before = path.read_bytes()
    module = equine.upgrade if where == "_create_partial" else os
    real = getattr(module, where)
    returned = []

    def interrupted(*args, **kwargs):
        result = real(*args, **kwargs)
        frame = sys._getframe(1)
        while frame is not None and frame.f_code.co_name != caller:
            frame = frame.f_back
        if frame is None or (where == "open" and not args[0].endswith(".upgrading")):
            return result
        returned.append(result)
        if where == "open":
            os.close(result)
        raise error

    monkeypatch.setattr(module, where, interrupted)
    with pytest.raises(error):
        _upgrade(str(path))

    assert len(returned) == 1
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["legacy.eq"]
    if where == "_create_partial":
        with pytest.raises(OSError):
            os.fstat(returned[0][0])


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("where", ["fdopen", "load_checkpoint"])
def test_an_upgrade_stopped_once_its_file_is_opened_leaves_the_close_to_it(
    tmp_path, monkeypatch, where
) -> None:
    """A KeyboardInterrupt raised once ``os.fdopen`` has the written file's
    descriptor (as it returns, or as the file is read back) leaves closing it to
    the file object: ``_write_checked`` calls ``os.close`` on nothing."""
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    module = os if where == "fdopen" else equine.upgrade
    real = getattr(module, where)
    close = os.close
    callers = []

    def interrupted(*args, **kwargs):
        result = real(*args, **kwargs)
        if where == "fdopen":
            result.close()
        raise KeyboardInterrupt

    def recorded(descriptor):
        callers.append(sys._getframe(1).f_code.co_name)
        close(descriptor)

    monkeypatch.setattr(module, where, interrupted)
    monkeypatch.setattr(os, "close", recorded)
    with pytest.raises(KeyboardInterrupt):
        _upgrade(str(path))

    assert callers == ["_require_output"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["legacy.eq"]


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_gives_up_when_every_temp_name_is_taken(tmp_path, monkeypatch) -> None:
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    before = path.read_bytes()
    taken = tmp_path / ".taken.upgrading"
    taken.write_text("someone else's")
    monkeypatch.setattr(equine.upgrade, "token_hex", lambda nbytes: "taken")

    with pytest.raises(ValueError, match="each of 100 random names already exists"):
        _upgrade(str(path))

    assert path.read_bytes() == before
    assert taken.read_text() == "someone else's"


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_keeps_use_temperature_for_protonet_files(tmp_path) -> None:
    """EquineProtonet still uses use_temperature; only EquineGP files lose the key."""
    model, X = _trained_protonet(use_temperature=True)
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)

    _upgrade(path)

    assert load_checkpoint(path)["settings"]["use_temperature"] is True
    reloaded = eq.load_equine_model(path)
    assert reloaded.use_temperature is True
    _assert_same_predictions(model, reloaded, X)


def test_upgrade_refuses_a_file_that_is_not_an_equine_model(tmp_path) -> None:
    path = tmp_path / "other.pt"
    torch.save({"weights": torch.zeros(2)}, path)

    with pytest.warns(FutureWarning), pytest.raises(ValueError, match="not an EQUINE"):
        _upgrade(str(path))


class _RaisesALongErrorWhenUnpickled:
    """Unpickling it raises an AttributeError whose message is 10,000 characters."""

    def __reduce__(self):
        return (getattr, (0, "a" * 10_000))


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_cuts_a_long_unpickling_error_it_reports(tmp_path) -> None:
    """A file whose unrestricted unpickling raises is refused with the error's first
    200 characters."""
    path = tmp_path / "long.eq"
    torch.save({"value": _RaisesALongErrorWhenUnpickled()}, path)

    with pytest.raises(ValueError) as err:
        _upgrade(str(path))

    shown = "AttributeError: 'int' object has no attribute '" + "a" * 153
    assert str(err.value) == (
        f"'{path}' could not be read as a PyTorch file ({shown}...(truncated)). "
        "Upgrade a file that EQUINE saved."
    )


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_command_line(tmp_path, capsys) -> None:
    model, X = _trained_gp()
    legacy_path = str(tmp_path / "legacy.eq")
    _write_legacy_gp_file(model, legacy_path)
    out_path = str(tmp_path / "upgraded.eq")

    assert main([legacy_path, "-o", out_path, "--recipe", _RECIPE]) == 0
    captured = capsys.readouterr()
    assert f"Upgraded {legacy_path} -> {out_path}" in captured.out
    assert "deprecated" in captured.err
    _assert_same_predictions(model, eq.load_equine_model(out_path), X)

    assert main([str(tmp_path / "missing.eq")]) == 1
    assert "error:" in capsys.readouterr().err

    assert main([out_path]) == 0  # already current
    captured = capsys.readouterr()
    assert "already in the current format; nothing written" in captured.out
    assert "Upgraded" not in captured.out

    garbage = tmp_path / "garbage.eq"
    garbage.write_bytes(b"hello world, not a pickle")
    assert main([str(garbage), "--recipe", _RECIPE]) == 1
    assert f"error: '{garbage}' is not an EQUINE model file" in capsys.readouterr().err
    garbage.write_bytes(b"PK\x03\x04" + bytes(64))
    assert main([str(garbage), "--recipe", _RECIPE]) == 1
    assert f"error: '{garbage}' could not be read as a PyTorch file" in (
        capsys.readouterr().err
    )
    garbage.write_bytes(b"\x80\x02cnonexistent_module_for_this_test\nthing\nq\x00.")
    assert main([str(garbage), "--recipe", _RECIPE]) == 1
    err = capsys.readouterr().err
    assert (
        f"error: '{garbage}' could not be read as a PyTorch file (ModuleNotFoundError"
        in err
    )
    assert err.endswith("). Upgrade a file that EQUINE saved.\n")

    assert main([str(tmp_path)]) == 1  # a directory
    assert "error:" in capsys.readouterr().err

    legacy3 = str(tmp_path / "legacy3.eq")
    _write_legacy_gp_file(model, legacy3)
    assert (
        main(
            [
                legacy3,
                "-o",
                str(tmp_path / "missing_dir" / "out.eq"),
                "--recipe",
                _RECIPE,
            ]
        )
        == 1
    )
    assert "missing_dir' is not an existing directory" in capsys.readouterr().err

    # In place; Linear-head weights are kept, without a note.
    kept = str(tmp_path / "head.eq")
    protonet, _ = _trained_protonet()
    _write_legacy_protonet_file(protonet, kept)
    checkpoint = torch.load(kept, weights_only=False)
    checkpoint["model_head_save"] = dict(_LINEAR_HEAD)
    torch.save(checkpoint, kept)
    assert main([kept, "--recipe", _RECIPE]) == 0
    captured = capsys.readouterr()
    assert f"Upgraded {kept} in place." in captured.out
    assert "note:" not in captured.err
    head = load_checkpoint(kept)["model_head_save"]
    assert all(torch.equal(head[k], v) for k, v in _LINEAR_HEAD.items())


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_converts_non_zip_files(tmp_path) -> None:
    """The loader refuses torch's pre-1.6 format; the upgrade rewrites it."""
    model, X = _trained_protonet()
    checkpoint_path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, checkpoint_path)
    old_format = str(tmp_path / "old_format.eq")
    torch.save(
        torch.load(checkpoint_path, weights_only=False),
        old_format,
        _use_new_zipfile_serialization=False,
    )

    with pytest.raises(ValueError, match="python -m equine.upgrade"):
        load_checkpoint(old_format)
    _upgrade(old_format)
    _assert_same_predictions(model, eq.load_equine_model(old_format), X)


_LINEAR_HEAD = {"weight": 2 * torch.eye(3), "bias": torch.ones(3)}


@eq.embedding_architecture("equine.tests.scripted_merging")
class _ScriptedMerging(torch.nn.Linear):
    """A frozen linear layer with an adapter that eval mode adds to its weight, as
    loralib's ``merge_weights=True`` does."""

    def __init__(self) -> None:
        super().__init__(6, 3)
        self.weight.requires_grad_(False)
        self.delta = torch.nn.Parameter(torch.full((3, 6), 0.1))
        self.merged = False

    @torch.jit.unused
    def train(self, mode: bool = True) -> "_ScriptedMerging":
        super().train(mode)
        if self.merged == mode:
            self.weight.data += -self.delta if mode else self.delta
            self.merged = not mode
        return self

    def forward(self, x):
        out = torch.nn.functional.linear(x, self.weight, self.bias)
        if self.merged:
            return out
        return out + x @ self.delta.t()


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("mode", ["eval", "train"])
@pytest.mark.parametrize("kind", ["protonet", "gp"])
def test_upgrade_keeps_merged_weights_and_frozen_layers(tmp_path, kind, mode) -> None:
    """A 0.1.x file of a merging layer, written in eval or training mode, upgrades to a
    model that predicts the same and trains the same parameters."""
    if kind == "gp":
        model, X = _trained_gp(_ScriptedMerging())
        write = _write_legacy_gp_file
    else:
        _, X = _tiny_dataset()
        model = eq.EquineProtonet(_ScriptedMerging(), 3)
        model.train_model(_tiny_dataset()[0], 5, support_size=10, episode_size=30)
        write = _write_legacy_protonet_file
    model.embedding_model.bias.requires_grad_(False)
    expected = model.predict(X).classes
    getattr(model, mode)()
    path = str(tmp_path / "old.eq")
    write(model, path)
    upgrade_model_file(path, _ScriptedMerging(), str(tmp_path / "new.eq"))
    loaded = eq.load_equine_model(tmp_path / "new.eq")
    torch.testing.assert_close(loaded.predict(X).classes, expected, rtol=0, atol=1e-5)
    flags = [
        {n: p.requires_grad for n, p in m.named_parameters()} for m in (model, loaded)
    ]
    assert flags[0] == flags[1]


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_keeps_legacy_linear_head_weights(tmp_path) -> None:
    """A legacy Linear head's weights are kept, without a note, and the upgraded
    model's head holds them."""
    model, _ = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["model_head_save"] = dict(_LINEAR_HEAD)
    torch.save(checkpoint, path)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _upgrade(path)

    stored = load_checkpoint(path)["model_head_save"]
    assert set(stored) == set(_LINEAR_HEAD)
    assert all(torch.equal(stored[k], v) for k, v in _LINEAR_HEAD.items())
    head = eq.load_equine_model(path).model.model_head
    assert torch.equal(head.weight, _LINEAR_HEAD["weight"])
    assert torch.equal(head.bias, _LINEAR_HEAD["bias"])


def test_linear_head_weights_in_a_current_file_are_loaded(tmp_path) -> None:
    model, _ = _trained_protonet()
    path = str(tmp_path / "m.eq")
    model.save(path)
    checkpoint = load_checkpoint(path)
    checkpoint["model_head_save"] = dict(_LINEAR_HEAD)
    equine._model_file.write(path, checkpoint)

    for loader in (eq.EquineProtonet.load, eq.load_equine_model):
        head = loader(path).model.model_head
        assert torch.equal(head.weight, _LINEAR_HEAD["weight"])
        assert torch.equal(head.bias, _LINEAR_HEAD["bias"])


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize(
    "cov_type",
    [eq.CovType.UNIT, eq.CovType.DIAGONAL, eq.CovType.FULL],
    ids=["unit", "diagonal", "full"],
)
@pytest.mark.parametrize(
    "emb_out_dim, width",
    [(3, 3), (1, 3), (1, 1)],
    ids=["width", "one", "one-wide"],
)
def test_upgrade_of_a_file_without_head_weights(
    tmp_path, emb_out_dim, width, cov_type
) -> None:
    """A legacy file whose model head holds no weights, as EquineProtonet 0.1.7 and
    0.1.8 saved it, upgrades and predicts the same bits with the identity head. An
    emb_out_dim of 1 with a wider embedding becomes the embedding's width, with a
    note."""
    dataset, X = _tiny_dataset()
    torch.manual_seed(0)
    model = eq.EquineProtonet(
        BasicEmbeddingModel(6, width),
        emb_out_dim,
        cov_type=cov_type,
        ood_distance="rmd_sqrt",
    )
    model.model.model_head = torch.nn.Identity()
    model.train_model(
        dataset, num_episodes=5, calib_frac=0.2, support_size=10, way=3, episode_size=30
    )
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        upgrade_model_file(path, BasicEmbeddingModel(6, width))
    notes = [str(w.message) for w in caught if w.category is UserWarning]
    if emb_out_dim != width:
        assert len(notes) == 1
        assert re.search(
            rf"settings\['emb_out_dim'\] was 1 while its embedding model outputs "
            rf"{width} features; it was set to {width}",
            notes[0],
        )
    else:
        assert notes == []

    checkpoint = load_checkpoint(path)
    assert checkpoint["model_head_save"] == {}
    assert checkpoint["settings"]["emb_out_dim"] == width
    loaded = eq.load_equine_model(path)
    out, back = model.predict(X[1:10]), loaded.predict(X[1:10])
    assert torch.equal(out.classes, back.classes)
    assert torch.equal(out.ood_scores, back.ood_scores)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_drops_use_temperature_from_gp_settings(tmp_path) -> None:
    """Legacy EquineGP files may store use_temperature, which EquineGP does not
    accept; the upgrade drops it and keeps the calibrated temperature."""
    model, X = _trained_gp()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_gp_file(model, path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["settings"]["use_temperature"] = True
    torch.save(checkpoint, path)

    _upgrade(path)

    assert "use_temperature" not in load_checkpoint(path)["settings"]
    _assert_same_predictions(model, eq.load_equine_model(path), X)


def _slices_of_one_tensor(support):
    """The same support rows, re-stored as views of a single tensor."""
    base = torch.cat(list(support.values()))
    out, start = type(support)(), 0
    for label, rows in support.items():
        out[label] = base[start : start + len(rows)]
        start += len(rows)
    return out


@pytest.mark.parametrize("train, write_legacy", LEGACY_CASES)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_copies_aliased_support_apart(tmp_path, train, write_legacy) -> None:
    """Legacy files may store support tensors that share one storage; the upgrade
    writes each label's rows."""
    model, X = train()
    support = model.model.support if isinstance(model, eq.EquineProtonet) else None
    if support is not None:
        model.model.support = _slices_of_one_tensor(support)
    else:
        model.support = _slices_of_one_tensor(model.support)
    legacy_path = str(tmp_path / "legacy.eq")
    write_legacy(model, legacy_path)
    stored = torch.load(legacy_path, weights_only=False)["support"]
    storages = {t.untyped_storage().data_ptr() for t in stored.values()}
    assert len(storages) == 1, "the legacy file must hold aliased support"

    _upgrade(legacy_path)

    _assert_same_predictions(model, eq.load_equine_model(legacy_path), X)


@eq.embedding_architecture("equine.tests.normalized")
class _Normalized(torch.nn.Module):
    """The registered form of an embedding that normalizes with stored statistics."""

    def __init__(self, tensor_dim: int, num_classes: int) -> None:
        super().__init__()
        self.register_buffer("train_means", torch.zeros(tensor_dim))
        self.register_buffer("train_deviations", torch.ones(tensor_dim))
        self.stack = torch.nn.Sequential(
            torch.nn.Linear(tensor_dim, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, num_classes),
        )

    def forward(self, x):
        return self.stack((x - self.train_means) / self.train_deviations)


class _NormalizedWithAttributes(torch.nn.Module):
    """The same embedding with the statistics as plain tensor attributes."""

    def __init__(self, tensor_dim: int, num_classes: int) -> None:
        super().__init__()
        self.train_means = torch.randn(tensor_dim)
        self.train_deviations = torch.rand(tensor_dim) + 0.5
        self.stack = torch.nn.Sequential(
            torch.nn.Linear(tensor_dim, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, num_classes),
        )

    def forward(self, x):
        return self.stack((x - self.train_means) / self.train_deviations)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_takes_tensors_the_archive_keeps_as_attributes(tmp_path) -> None:
    dataset, X = _tiny_dataset()
    model = eq.EquineProtonet(
        _NormalizedWithAttributes(6, 3), 3, ood_distance="rmd_sqrt"
    )
    model.train_model(
        dataset, num_episodes=5, calib_frac=0.2, support_size=10, way=3, episode_size=30
    )
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)

    upgrade_model_file(path, _Normalized(6, 3))

    _assert_same_predictions(model, eq.load_equine_model(path), X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refuses_an_architecture_that_computes_differently(tmp_path) -> None:
    """Same weight names and shapes, different forward: the check catches it."""

    @eq.embedding_architecture("equine.tests.tanh_variant")
    class TanhVariant(BasicEmbeddingModel):
        def forward(self, x):
            return torch.tanh(super().forward(x))

    model, _ = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    before = Path(path).read_bytes()

    with pytest.raises(ValueError, match="does not reproduce the file's embedding"):
        upgrade_model_file(path, TanhVariant(6, 3))
    assert Path(path).read_bytes() == before
    assert not list(tmp_path.glob(".*.upgrading"))


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_checks_the_written_file_not_the_callers_instance(tmp_path) -> None:
    """Statistics set on the instance are not stored. The check runs on the written
    file and fails."""

    @eq.embedding_architecture("equine.tests.instance_stats")
    class InstanceStats(torch.nn.Module):
        def __init__(self, tensor_dim: int, num_classes: int) -> None:
            super().__init__()
            self.train_means = torch.zeros(tensor_dim)
            self.train_deviations = torch.ones(tensor_dim)
            self.stack = torch.nn.Sequential(
                torch.nn.Linear(tensor_dim, 16),
                torch.nn.ReLU(),
                torch.nn.Linear(16, num_classes),
            )

        def forward(self, x):
            return self.stack((x - self.train_means) / self.train_deviations)

    dataset, _ = _tiny_dataset()
    legacy = eq.EquineProtonet(
        _NormalizedWithAttributes(6, 3), 3, ood_distance="rmd_sqrt"
    )
    legacy.train_model(
        dataset, num_episodes=5, calib_frac=0.2, support_size=10, way=3, episode_size=30
    )
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(legacy, path)
    target = InstanceStats(6, 3)
    target.train_means = legacy.model.embedding_model.train_means.clone()
    target.train_deviations = legacy.model.embedding_model.train_deviations.clone()

    with pytest.raises(ValueError, match="does not match|does not reproduce"):
        upgrade_model_file(path, target)


class _LegacyWithBuffer(torch.nn.Module):
    """A legacy embedding with a non-persistent buffer (listed in its scripted
    state_dict)."""

    def __init__(self, tensor_dim: int, num_classes: int) -> None:
        super().__init__()
        self.linear_relu_stack = torch.nn.Sequential(
            torch.nn.Linear(tensor_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, num_classes),
        )
        self.register_buffer("scale", torch.full((1,), 2.0), persistent=False)

    def forward(self, x):
        return self.linear_relu_stack(x) * self.scale


@eq.embedding_architecture("equine.tests.with_extras")
class _WithExtras(torch.nn.Module):
    """The registered form, with the same buffer and an extra state."""

    def __init__(self, tensor_dim: int, num_classes: int) -> None:
        super().__init__()
        self.linear_relu_stack = torch.nn.Sequential(
            torch.nn.Linear(tensor_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, num_classes),
        )
        self.register_buffer("scale", torch.full((1,), 2.0), persistent=False)

    def forward(self, x):
        return self.linear_relu_stack(x) * self.scale

    def get_extra_state(self):
        return {"version": 1}

    def set_extra_state(self, state):
        if state != {"version": 1}:
            raise ValueError(f"unexpected extra state {state!r}")


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_keeps_extra_state_and_non_persistent_buffers(tmp_path) -> None:
    dataset, X = _tiny_dataset()
    model = eq.EquineProtonet(_LegacyWithBuffer(6, 3), 3, ood_distance="rmd_sqrt")
    model.train_model(
        dataset, num_episodes=5, calib_frac=0.2, support_size=10, way=3, episode_size=30
    )
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)

    upgrade_model_file(path, _WithExtras(6, 3))

    _assert_same_predictions(model, eq.load_equine_model(path), X)


@eq.embedding_architecture("equine.tests.uint16_extra_state")
class _Uint16ExtraState(torch.nn.Module):
    """``_WithExtras`` with an extra state that a model file does not store."""

    def __init__(self, tensor_dim: int, num_classes: int) -> None:
        super().__init__()
        self.linear_relu_stack = torch.nn.Sequential(
            torch.nn.Linear(tensor_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, num_classes),
        )
        self.register_buffer("scale", torch.full((1,), 2.0), persistent=False)

    def forward(self, x):
        return self.linear_relu_stack(x) * self.scale

    def get_extra_state(self):
        return torch.ones(2, dtype=torch.uint16)

    def set_extra_state(self, state):
        pass


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_names_the_embedding_model_for_a_value_a_file_does_not_store(
    tmp_path,
) -> None:
    dataset, _ = _tiny_dataset()
    model = eq.EquineProtonet(_LegacyWithBuffer(6, 3), 3, ood_distance="rmd_sqrt")
    model.train_model(
        dataset, num_episodes=5, calib_frac=0.2, support_size=10, way=3, episode_size=30
    )
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    before = Path(path).read_bytes()

    with pytest.raises(
        ValueError,
        match=r"^The supplied embedding_model \(_Uint16ExtraState\) holds a value a "
        r"model file does not store \(Cannot save: "
        r"checkpoint\['embedding_state_dict'\]\['_extra_state'\] is a uint16 tensor",
    ):
        upgrade_model_file(path, _Uint16ExtraState(6, 3))
    assert Path(path).read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["legacy.eq"]


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_reports_names_for_a_mismatched_architecture(tmp_path) -> None:
    model, _ = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    with pytest.raises(ValueError, match="does not match the file's TorchScript"):
        upgrade_model_file(path, eq.MLP(6, [7], 3))


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refuses_an_unregistered_module(tmp_path) -> None:
    model, _ = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)

    class Plain(torch.nn.Module):
        pass

    with pytest.raises(ValueError, match="embedding_architecture"):
        upgrade_model_file(path, Plain())


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_of_a_gpu_trained_file_on_the_cpu(tmp_path, monkeypatch) -> None:
    """The settings name cuda and the archive is read onto the CPU."""
    model, X = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["settings"]["device"] = "cuda"
    torch.save(checkpoint, path)
    locations = []
    real_load = torch.jit.load

    def spy(buffer, map_location=None, **kwargs):
        locations.append(map_location)
        return real_load(buffer, map_location=map_location, **kwargs)

    monkeypatch.setattr(torch.jit, "load", spy)

    _upgrade(path)

    assert locations == ["cpu"]

    assert load_checkpoint(path)["settings"]["device"] == "cuda"
    _assert_same_predictions(model, eq.load_equine_model(path, device="cpu"), X)


def _gp_file_without_support(tmp_path, support=None, embedding=None):
    """A legacy GP file whose support is None, missing or empty
    (``vis_support=False``, the default)."""
    model, X = _trained_gp(embedding, vis_support=False)
    path = str(tmp_path / "legacy.eq")
    _write_legacy_gp_file(model, path)
    checkpoint = torch.load(path, weights_only=False)
    assert checkpoint["support"] is None or len(checkpoint["support"]) == 0
    if support == "missing":
        del checkpoint["support"]
    else:
        checkpoint["support"] = support
    torch.save(checkpoint, path)
    return model, X, path


_NO_SUPPORT = pytest.mark.parametrize(
    "support", [{}, "missing", None], ids=["empty", "0.1.2", "0.1.5"]
)


@_NO_SUPPORT
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refuses_a_file_without_rows_to_compare_on(
    tmp_path, monkeypatch, support
) -> None:
    """Without support rows or check_inputs the rebuilt embedding cannot be
    checked: nothing is written, before the archive is even loaded."""
    _, _, path = _gp_file_without_support(tmp_path, support)
    before = Path(path).read_bytes()
    loads: list = []
    monkeypatch.setattr(torch.jit, "load", lambda *a, **k: loads.append(1))

    with pytest.raises(ValueError, match="stores no support rows") as err:
        _upgrade(path)

    for hint in ("check_inputs=", "--check-inputs FILE", "allow_unchecked=True"):
        assert hint in str(err.value)
    assert "--no-check" in str(err.value)
    assert loads == []
    assert Path(path).read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["legacy.eq"]


@_NO_SUPPORT
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_of_a_gp_file_without_support_with_allow_unchecked(
    tmp_path, support
) -> None:
    model, X, path = _gp_file_without_support(tmp_path, support)

    with pytest.warns(UserWarning, match="not compared"):
        assert _upgrade(path, allow_unchecked=True) == path

    reloaded = eq.load_equine_model(path)
    assert len(reloaded.support) == 0
    assert torch.equal(
        reloaded.predict(X[1:10]).classes, model.predict(X[1:10]).classes
    )


_MLP_RECIPE = (
    '{"builder": "equine.mlp", "kwargs": {"in_features": 6, "hidden_sizes": [8], '
    '"out_features": 3%s}}'
)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_command_line_without_support_rows(tmp_path, capsys) -> None:
    """A tanh MLP upgraded with the default (relu) recipe: refused without rows
    to compare on, caught with --check-inputs, written unchecked with --no-check."""
    model, X, path = _gp_file_without_support(
        tmp_path, {}, eq.MLP(6, [8], 3, activation="tanh")
    )
    before = Path(path).read_bytes()
    relu, tanh = _MLP_RECIPE % "", _MLP_RECIPE % ', "activation": "tanh"'
    rows = str(tmp_path / "rows.pt")
    torch.save(X[:16], rows)
    capsys.readouterr()  # training progress

    assert main([path, "--recipe", relu]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "stores no support rows" in err
    assert "--check-inputs FILE" in err and "--no-check" in err
    assert main([path, "--recipe", relu, "--check-inputs", rows]) == 1
    assert "does not reproduce the file's embedding" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([path, "--recipe", tanh, "--check-inputs", rows, "--no-check"])
    capsys.readouterr()
    assert Path(path).read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["legacy.eq", "rows.pt"]

    checked = str(tmp_path / "checked.eq")
    assert main([path, "-o", checked, "--recipe", tanh, "--check-inputs", rows]) == 0
    assert "note:" not in capsys.readouterr().err
    _assert_same_predictions(model, eq.load_equine_model(checked), X)

    assert main([path, "--recipe", relu, "--no-check"]) == 0
    captured = capsys.readouterr()
    assert f"Upgraded {path} in place." in captured.out
    assert "note:" in captured.err and "not compared" in captured.err


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_without_the_check_still_compares_support_rows(
    tmp_path, capsys
) -> None:
    """allow_unchecked (--no-check) waives only a comparison there are no rows
    for: a tanh MLP's support rows still refuse the default (relu) recipe."""
    dataset, _ = _tiny_dataset()
    model = eq.EquineProtonet(
        eq.MLP(6, [8], 3, activation="tanh"), 3, ood_distance="rmd_sqrt"
    )
    model.train_model(
        dataset, num_episodes=5, calib_frac=0.2, support_size=10, way=3, episode_size=30
    )
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    before = path.read_bytes()
    capsys.readouterr()  # training progress

    with pytest.raises(ValueError, match="does not reproduce"):
        upgrade_model_file(str(path), eq.MLP(6, [8], 3), allow_unchecked=True)
    assert path.read_bytes() == before
    assert main([str(path), "--recipe", _MLP_RECIPE % "", "--no-check"]) == 1
    assert "does not reproduce the file's embedding" in capsys.readouterr().err
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["legacy.eq"]


@pytest.mark.parametrize(
    "rows, message",
    [
        ({"x": torch.zeros(2, 6)}, "holds a dict"),
        (torch.tensor(1.0), r"holds a tensor of shape \(\)"),
        (torch.zeros(0, 6), r"holds a tensor of shape \(0, 6\)"),
        (b"not a torch file", "could not be read"),
        (None, "could not be read"),
    ],
    ids=["dict", "0-d", "no-rows", "not-torch", "missing"],
)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_command_line_refuses_check_inputs_that_are_not_rows(
    tmp_path, capsys, rows, message
) -> None:
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    before = path.read_bytes()
    rows_path = tmp_path / "rows.pt"
    if isinstance(rows, bytes):
        rows_path.write_bytes(rows)
    elif rows is not None:
        torch.save(rows, rows_path)
    capsys.readouterr()  # training progress

    assert main([str(path), "--recipe", _RECIPE, "--check-inputs", str(rows_path)]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"error: --check-inputs '{rows_path}'")
    assert re.search(message, err)
    assert path.read_bytes() == before


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_compares_on_check_inputs_when_given(tmp_path) -> None:
    model, X = _trained_gp()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_gp_file(model, path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["support"] = None
    torch.save(checkpoint, path)

    @eq.embedding_architecture("equine.tests.tanh_variant_gp")
    class TanhVariant(BasicEmbeddingModel):
        def forward(self, x):
            return torch.tanh(super().forward(x))

    with pytest.raises(ValueError, match="does not reproduce"):
        upgrade_model_file(path, TanhVariant(6, 3), check_inputs=X[:16])
    import warnings as _warnings

    with _warnings.catch_warnings(record=True) as record:
        _warnings.simplefilter("always")
        _upgrade(path, check_inputs=X[:16])
    assert not any("not compared" in str(w.message) for w in record)


@pytest.mark.parametrize("via", ["api", "cli"])
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_of_a_float64_file(tmp_path, via) -> None:
    """A float64 legacy model upgrades under the default float32 dtype: the
    check casts the rows to each module's own dtype."""
    with _default_dtype(torch.float64):
        model, X = _trained_protonet()
        path = str(tmp_path / "legacy.eq")
        _write_legacy_protonet_file(model, path)
    if via == "api":
        _upgrade(path)
    else:
        assert main([path, "--recipe", _RECIPE]) == 0
    reloaded = eq.load_equine_model(path)
    a, b = model.predict(X[1:10]), reloaded.predict(X[1:10].float())
    assert torch.allclose(a.classes, b.classes.to(a.classes.dtype), atol=1e-5)
    assert torch.allclose(a.ood_scores, b.ood_scores.to(a.ood_scores.dtype), atol=1e-5)


class _Tokens(torch.nn.Module):
    """A legacy embedding over integer token ids (scriptable)."""

    def __init__(self, vocab: int, dim: int) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, dim)
        self.out = torch.nn.Linear(dim, 3)

    def forward(self, x):
        return self.out(self.embed(x).mean(dim=1))


@eq.embedding_architecture("equine.tests.tokens")
class _RegisteredTokens(_Tokens):
    """The registered form of ``_Tokens``."""


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_of_a_model_over_integer_inputs(tmp_path) -> None:
    """Integer support rows reach both modules uncast."""
    torch.manual_seed(0)
    x = torch.randint(0, 50, (120, 5))
    y = torch.arange(3).repeat_interleave(40)
    dataset = torch.utils.data.TensorDataset(x, y)
    model = eq.EquineProtonet(_Tokens(50, 8), 3, ood_distance="rmd_sqrt")
    model.train_model(
        dataset, num_episodes=5, calib_frac=0.2, support_size=10, way=3, episode_size=30
    )
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    assert all(
        not s.is_floating_point()
        for s in torch.load(path, weights_only=False)["support"].values()
    )

    upgrade_model_file(
        path, _RegisteredTokens(50, 8), check_inputs=torch.randint(0, 50, (4, 9))
    )

    _assert_same_predictions(model, eq.load_equine_model(path), x)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgraded_file_loads_without_torchscript(tmp_path, monkeypatch) -> None:
    model, X = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    _upgrade(path)

    def refuse(*args, **kwargs):
        raise AssertionError("torch.jit.load called")

    monkeypatch.setattr(torch.jit, "load", refuse)
    _assert_same_predictions(model, eq.load_equine_model(path), X)


def test_upgrade_command_line_recipe_and_import(tmp_path, capsys, monkeypatch) -> None:
    model, X = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)

    assert main([path]) == 1
    assert "--recipe is required" in capsys.readouterr().err
    assert main([path, "--recipe", "{not json"]) == 1
    assert "not valid JSON" in capsys.readouterr().err
    assert main([path, "--recipe", '{"builder": "nobody.registered"}']) == 1
    err = capsys.readouterr().err
    assert "error:" in err and "--import" in err and "embedding_model=" not in err
    assert main([path, "--recipe", "[1, 2]"]) == 1
    assert '"builder" string' in capsys.readouterr().err
    assert main([path, "--recipe", _RECIPE, "--import", "no_such_module_xyz"]) == 1
    assert "Could not import" in capsys.readouterr().err

    (tmp_path / "my_arch.py").write_text(
        "import torch, equine\n"
        "@equine.embedding_architecture('my_arch.net')\n"
        "class Net(torch.nn.Module):\n"
        "    def __init__(self, tensor_dim: int, num_classes: int):\n"
        "        super().__init__()\n"
        "        self.linear_relu_stack = torch.nn.Sequential(\n"
        "            torch.nn.Linear(tensor_dim, 32), torch.nn.ReLU(),\n"
        "            torch.nn.Linear(32, 32), torch.nn.ReLU(),\n"
        "            torch.nn.Linear(32, num_classes))\n"
        "    def forward(self, x):\n"
        "        return self.linear_relu_stack(x)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    recipe = '{"builder": "my_arch.net", "kwargs": {"tensor_dim": 6, "num_classes": 3}}'
    assert main([path, "--recipe", recipe, "--import", "my_arch"]) == 0
    assert f"Upgraded {path} in place." in capsys.readouterr().out
    import my_arch  # noqa: F401  (registered by the CLI's import)

    _assert_same_predictions(model, eq.load_equine_model(path), X)


def test_upgrade_command_line_shows_warnings_but_torchs_torchscript_notice(
    tmp_path, monkeypatch
) -> None:
    """The warnings raised during an upgrade from the command line, here by a module
    given with --import and by loading the archive, are shown; torch's notice that
    torch.jit.load is deprecated is not."""
    model, X = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    (tmp_path / "warning_arch.py").write_text(
        "import warnings\nwarnings.warn('warning_arch: a slow path', UserWarning)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    jit_load = torch.jit.load

    def load(*args, **kwargs):
        warnings.warn("an archive notice", FutureWarning)
        return jit_load(*args, **kwargs)

    monkeypatch.setattr(torch.jit, "load", load)
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        assert main([path, "--recipe", _RECIPE, "--import", "warning_arch"]) == 0

    messages = [str(w.message) for w in shown]
    expected = ["warning_arch: a slow path", "an archive notice"]
    assert [m for m in messages if m in expected] == expected, messages
    assert not [m for m in messages if m.startswith("`torch.jit.load` is ")]
    _assert_same_predictions(model, eq.load_equine_model(path), X)


def _legacy_file_with_payload(tmp_path):
    """A legacy file whose unpickling creates a directory: its path and the
    directory's."""
    model, _ = _trained_protonet()
    path = tmp_path / "legacy.eq"
    _write_legacy_protonet_file(model, str(path))
    checkpoint = torch.load(path, weights_only=False)
    marker = tmp_path / "pwned"
    checkpoint["train_summary"]["payload"] = _MakesDirectoryWhenUnpickled(str(marker))
    torch.save(checkpoint, path)
    return str(path), marker


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_command_line_checks_its_arguments_before_unpickling(
    tmp_path, capsys
) -> None:
    path, marker = _legacy_file_with_payload(tmp_path)
    rows_marker = tmp_path / "pwned_by_rows"
    payload_rows = tmp_path / "payload_rows.pt"
    torch.save(_MakesDirectoryWhenUnpickled(str(rows_marker)), payload_rows)
    unbuildable = (
        '{"builder": "equine.mlp", "kwargs": {"in_features": 0, '
        '"hidden_sizes": [], "out_features": 3}}'
    )
    capsys.readouterr()  # training progress
    for args in (
        [],
        ["--recipe", "{bad"],
        ["--recipe", '{"builder": "nobody.registered"}'],
        ["--recipe", _RECIPE, "--import", "no_such_module_xyz"],
        ["--recipe", unbuildable],
        ["--recipe", _RECIPE, "--check-inputs", str(tmp_path / "missing.pt")],
        ["--recipe", _RECIPE, "--check-inputs", str(payload_rows)],
        ["--recipe", _RECIPE, "-o", str(tmp_path / "no_such_dir" / "out.eq")],
        ["--recipe", _RECIPE, "-o", str(tmp_path)],
        ["--recipe", _RECIPE, "-o", str(tmp_path / "no_such_dir") + os.sep],
        ["--recipe", _RECIPE, "-o", os.path.join(tmp_path, "no_such_dir", os.curdir)],
        ["--recipe", _RECIPE, "-o", os.path.join(tmp_path, "no_such_dir", os.pardir)],
    ):
        assert main([path, *args]) == 1
        assert capsys.readouterr().err.startswith("error: ")
        assert not marker.exists(), f"the file was unpickled for {args}"
    assert not rows_marker.exists()

    # A valid invocation unpickles the file: the payload is live.
    assert main([path, "--recipe", _RECIPE]) == 0
    assert marker.exists()


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="chmod does not stop this user from writing to a directory",
)
@pytest.mark.parametrize("mode", [0o500, 0o600], ids=["read-only", "no-search"])
def test_upgrade_refuses_an_unwritable_output_directory_before_unpickling(
    tmp_path, capsys, mode
) -> None:
    path, marker = _legacy_file_with_payload(tmp_path)
    locked = tmp_path / "locked"
    locked.mkdir()
    os.chmod(locked, mode)
    try:
        capsys.readouterr()  # training progress
        assert main([path, "--recipe", _RECIPE, "-o", str(locked / "out.eq")]) == 1
        assert "cannot be written" in capsys.readouterr().err
        with pytest.raises(ValueError, match="cannot be written"):
            _upgrade(path, str(locked / "out.eq"))
    finally:
        os.chmod(locked, 0o700)
    assert not marker.exists()
    assert not list(locked.iterdir())


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.skipif(
    os.name == "nt", reason="Windows removes '..' from a path without looking it up"
)
def test_upgrade_refuses_an_output_through_a_missing_directory(
    tmp_path, capsys
) -> None:
    path, marker = _legacy_file_with_payload(tmp_path)
    output = os.path.join(tmp_path, "no_such_dir", os.pardir, "out.eq")
    capsys.readouterr()  # training progress
    assert main([path, "--recipe", _RECIPE, "-o", output]) == 1
    assert "is not an existing directory" in capsys.readouterr().err
    with pytest.raises(ValueError, match="is not an existing directory"):
        _upgrade(path, output)
    assert not marker.exists()


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_checks_its_arguments_before_unpickling(tmp_path) -> None:
    path, marker = _legacy_file_with_payload(tmp_path)

    class Plain(torch.nn.Module):
        pass

    with pytest.raises(ValueError, match="pass embedding_model"):
        upgrade_model_file(path)
    with pytest.raises(ValueError, match="embedding_architecture"):
        upgrade_model_file(path, Plain())
    with pytest.raises(ValueError, match="check_inputs must be a tensor"):
        _upgrade(path, check_inputs=torch.zeros(0, 6))
    with pytest.raises(ValueError, match="no_such_dir' is not an existing directory"):
        _upgrade(path, str(tmp_path / "no_such_dir" / "out.eq"))
    for output in (
        str(tmp_path),
        str(tmp_path / "no_such_dir") + os.sep,
        os.path.join(tmp_path, "no_such_dir", os.curdir),
        os.path.join(tmp_path, "no_such_dir", os.pardir),
    ):
        with pytest.raises(ValueError, match="names a directory"):
            _upgrade(path, output)
    assert not marker.exists()

    _upgrade(path)
    assert marker.exists()


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_of_a_current_file_needs_no_recipe(tmp_path, capsys) -> None:
    model, _ = _trained_protonet()
    path = str(tmp_path / "current.eq")
    model.save(path)
    before = Path(path).read_bytes()

    assert main([path, "--recipe", "{bad", "--check-inputs", "missing.pt"]) == 0
    assert "nothing written" in capsys.readouterr().out
    assert Path(path).read_bytes() == before


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_names_shape_and_layer_mismatches(tmp_path, capsys) -> None:
    model, _ = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)

    with pytest.raises(
        ValueError, match="different shapes: linear_relu_stack.4.weight"
    ):
        upgrade_model_file(path, BasicEmbeddingModel(6, 4))
    wrong = '{"builder": "equine.tests.basic", "kwargs": {"tensor_dim": 6, "num_classes": 4}}'
    assert main([path, "--recipe", wrong]) == 1
    assert "error:" in capsys.readouterr().err

    @eq.embedding_architecture("equine.tests.shorter")
    class Shorter(torch.nn.Module):
        def __init__(self, tensor_dim: int, num_classes: int) -> None:
            super().__init__()
            self.linear_relu_stack = torch.nn.Sequential(
                torch.nn.Linear(tensor_dim, 32),
                torch.nn.ReLU(),
                torch.nn.Linear(32, 32),
            )

        def forward(self, x):
            return self.linear_relu_stack(x)

    with pytest.raises(ValueError, match="not in the supplied architecture"):
        upgrade_model_file(path, Shorter(6, 3))


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_raises_an_os_error_reading_its_file_back_as_itself(
    tmp_path, monkeypatch
) -> None:
    """An OSError while the rewritten file is read back is raised as it is, and the
    file is left unchanged, with no other file next to it."""
    _, X, path = _gp_file_without_support(tmp_path)
    before = Path(path).read_bytes()

    def unreadable(*args, **kwargs):
        raise OSError("the disk failed")

    monkeypatch.setattr(eq.EquineGP, "load", unreadable)
    with pytest.raises(OSError, match="^the disk failed$"):
        upgrade_model_file(path, BasicEmbeddingModel(6, 3), check_inputs=X[:16])
    assert Path(path).read_bytes() == before
    assert os.listdir(tmp_path) == ["legacy.eq"]


@pytest.mark.parametrize(
    "bad",
    [torch.tensor(1.0), torch.zeros(0, 6), [[0.0] * 6]],
    ids=["0-d", "no-rows", "list"],
)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refuses_check_inputs_that_are_not_rows(tmp_path, bad) -> None:
    _, _, path = _gp_file_without_support(tmp_path)
    with pytest.raises(ValueError, match="check_inputs must be a tensor"):
        _upgrade(path, check_inputs=bad)


_OTHER_DEVICE = "cuda" if torch.cuda.is_available() else "mps" if HAS_MPS else None


@pytest.mark.accelerator
@pytest.mark.skipif(
    _OTHER_DEVICE is None, reason=f"needs a CUDA or MPS device; {MPS_STATUS}"
)
def test_load_checkpoint_maps_tensors_to_the_requested_device(tmp_path) -> None:
    base = torch.arange(100.0)
    path = str(tmp_path / "t.pt")
    equine._model_file.write(
        path,
        {
            "a": base,
            "view": base[10:20],
            "equine_format_version": EQUINE_FORMAT_VERSION,
        },
    )
    loaded = load_checkpoint(path, map_location=_OTHER_DEVICE)
    tensors = [v for v in loaded.values() if isinstance(v, torch.Tensor)]
    assert {t.device.type for t in tensors} == {_OTHER_DEVICE}
    assert torch.equal(loaded["view"].cpu(), torch.arange(10.0, 20.0))


@pytest.mark.accelerator
@pytest.mark.skipif(not HAS_MPS, reason=MPS_STATUS)
@pytest.mark.parametrize("train, write_legacy", LEGACY_CASES)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgraded_legacy_file_loads_onto_mps_and_predicts(
    tmp_path, train, write_legacy
) -> None:
    """A legacy file reaches an accelerator through the upgrade:
    every tensor lands on the device, and the model predicts there."""
    model, X = train()  # float32, trained on the CPU
    path = str(tmp_path / "legacy.eq")
    write_legacy(model, path)
    _upgrade(path)

    checkpoint = load_checkpoint(path, map_location="mps")
    tensors = equine.utils._unique_tensors(checkpoint)
    assert tensors and {t.device.type for t in tensors} == {"mps"}

    expected = model.predict(X[1:10])
    for loader in (type(model).load, eq.load_equine_model):
        loaded = loader(path, device="mps")
        assert loaded.device == "mps"
        assert_on_device(loaded, "mps")
        assert_predictions_close(expected, loaded.predict(X[1:10]))


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refuses_a_file_without_an_archive(tmp_path) -> None:
    """A file with no format version that holds no TorchScript archive is refused. The
    refusal's repair, saving the model again, gives a file that loads."""
    model, X = _trained_protonet()
    path = str(tmp_path / "m.eq")
    torch.save(_in_format(model, path, None), path)
    before = Path(path).read_bytes()

    with pytest.raises(ValueError) as err:
        _upgrade(path)
    assert str(err.value) == (
        f"'{path}' holds no TorchScript archive to upgrade from: files from EQUINE "
        "0.1.x store one in embed_jit_save, so this file was not saved by an EQUINE "
        "version the upgrade converts. Save the model again with this EQUINE, or "
        "retrain it."
    )
    assert Path(path).read_bytes() == before
    assert os.listdir(tmp_path) == ["m.eq"]

    model.save(path)
    _assert_same_predictions(model, eq.load_equine_model(path), X)


class _DropoutEmbedding(torch.nn.Module):
    """A legacy embedding whose output depends on the mode (scriptable)."""

    def __init__(self, tensor_dim: int, num_classes: int) -> None:
        super().__init__()
        self.stack = torch.nn.Sequential(
            torch.nn.Linear(tensor_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.stack(x)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_compares_in_eval_mode(tmp_path) -> None:
    """An archive saved in training mode still compares equal in eval mode."""

    @eq.embedding_architecture("equine.tests.dropout")
    class Registered(_DropoutEmbedding):
        pass

    dataset, X = _tiny_dataset()
    model = eq.EquineProtonet(_DropoutEmbedding(6, 3), 3, ood_distance="rmd_sqrt")
    model.train_model(
        dataset, num_episodes=5, calib_frac=0.2, support_size=10, way=3, episode_size=30
    )
    model.train()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)

    upgrade_model_file(path, Registered(6, 3))

    model.eval()
    _assert_same_predictions(model, eq.load_equine_model(path), X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_without_torchscript_in_torch(tmp_path, monkeypatch) -> None:
    model, _ = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    before = Path(path).read_bytes()
    monkeypatch.delattr(torch.jit, "load")
    with pytest.raises(ValueError, match="has no torch.jit.load"):
        _upgrade(path)
    assert Path(path).read_bytes() == before


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_refuses_support_rows_without_a_row_dimension(tmp_path) -> None:
    model, _ = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["support"][0] = torch.tensor(1.0)
    torch.save(checkpoint, path)
    before = Path(path).read_bytes()
    with pytest.raises(ValueError):
        _upgrade(path)
    assert Path(path).read_bytes() == before


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_reports_an_architecture_the_model_cannot_use(tmp_path) -> None:
    """An embedding whose output the model cannot use fails the reload; the refusal
    names the supplied architecture, not a value of the file."""

    @eq.embedding_architecture("equine.tests.integer_output")
    class IntegerOutput(BasicEmbeddingModel):
        def forward(self, x):
            return super().forward(x).long()

    model, _ = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    before = Path(path).read_bytes()
    with pytest.raises(
        ValueError,
        match=r"^The supplied architecture does not reproduce the file's embedding",
    ):
        upgrade_model_file(path, IntegerOutput(6, 3))
    assert Path(path).read_bytes() == before


def _train_subclass_protonet():
    class MyProtonet(eq.EquineProtonet):
        pass

    dataset, X = _tiny_dataset()
    model = MyProtonet(BasicEmbeddingModel(6, 3), 3, ood_distance="rmd_sqrt")
    model.train_model(
        dataset, num_episodes=5, calib_frac=0.2, support_size=10, way=3, episode_size=30
    )
    return model, X


def _train_subclass_gp():
    class MyGP(eq.EquineGP):
        pass

    dataset, X = _tiny_dataset()
    model = MyGP(BasicEmbeddingModel(6, 3), 3, 3, num_random_features=16)
    model.train_model(
        dataset,
        torch.nn.CrossEntropyLoss(),
        torch.optim.SGD(model.parameters(), lr=0.001),
        num_epochs=1,
        batch_size=32,
        vis_support=True,
    )
    return model, X


@pytest.mark.parametrize(
    "train, write_legacy",
    [
        (_train_subclass_protonet, _write_legacy_protonet_file),
        (_train_subclass_gp, _write_legacy_gp_file),
    ],
    ids=["protonet", "gp"],
)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_of_a_file_saved_from_a_subclass(tmp_path, train, write_legacy) -> None:
    model, X = train()
    assert model.train_summary["modelType"] == type(model).__name__
    path = str(tmp_path / "legacy.eq")
    write_legacy(model, path)

    _upgrade(path)

    reloaded = type(model).load(path)
    assert type(reloaded) is type(model)
    _assert_same_predictions(model, reloaded, X)


def _protonet_given_its_support_only():
    """A Protonet over a frozen embedding given its support by update_support
    alone."""
    dataset, X = _tiny_dataset()
    model = eq.EquineProtonet(BasicEmbeddingModel(6, 3), 3, ood_distance="rmd_sqrt")
    model.eval()
    model.update_support(*dataset.tensors, calib_frac=0.2)
    return model, X


@pytest.mark.parametrize(
    "train, write_legacy",
    [
        (_protonet_given_its_support_only, _write_legacy_protonet_file),
        (_trained_gp, _write_legacy_gp_file),
    ],
    ids=["protonet-support-only", "gp"],
)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_names_the_class_of_a_file_whose_model_type_is_empty(
    tmp_path, train, write_legacy
) -> None:
    """A 0.1.x file whose train_summary holds an empty modelType is written with the
    name of the class its layout converts to, and load_equine_model loads it."""
    model, X = train()
    model.train_summary["modelType"] = ""
    path = str(tmp_path / "legacy.eq")
    write_legacy(model, path)

    assert _upgrade(path) == path

    name = type(model).__name__
    assert load_checkpoint(path)["train_summary"]["modelType"] == name
    reloaded = eq.load_equine_model(path)
    assert type(reloaded) is type(model)
    assert reloaded.train_summary["modelType"] == name
    _assert_same_predictions(model, reloaded, X)


@pytest.mark.parametrize(
    "err, expected",
    [
        (RuntimeError(), "RuntimeError."),
        (RuntimeError("bad shape"), "RuntimeError: bad shape."),
        (ValueError("bad shape at '/tmp/.m.upgrading'"), "bad shape at 'm.eq'."),
        (ValueError("Bad file. Rewrite it once with `python -m ...`"), "Bad file."),
        (
            ValueError(
                "Model file's header is malformed (x); the file was not written by "
                "save() or was changed after. Save the model again, or upgrade the "
                "original file again with `python -m equine.upgrade`."
            ),
            "Model file's header is malformed (x).",
        ),
        (
            ValueError(
                "Refusing to build the embedding recipe 'x' stored in the file: the "
                "recipe does not match the weights. Load the file with "
                "embedding_model= a module whose parameters and buffers match its "
                "embedding weights, or save the model again from the code that "
                "built it."
            ),
            "Refusing to build the embedding recipe 'x' stored in the file: the "
            "recipe does not match the weights.",
        ),
        (
            ValueError(
                "Model file's settings['emb_out_dim'] is not the 3 features; build "
                "the model with emb_out_dim=3, give it its support, and save it again."
            ),
            "Model file's settings['emb_out_dim'] is not the 3 features.",
        ),
    ],
    ids=[
        "no-message",
        "other-type",
        "temp-path",
        "upgrade-hint",
        "malformed",
        "recipe",
        "emb-out-dim",
    ],
)
def test_upgrade_error_reasons_read_as_one_sentence(err, expected) -> None:
    from equine.upgrade import _reason

    assert _reason(err, "/tmp/.m.upgrading", "m.eq") == expected


def test_upgrade_error_reasons_name_a_quoted_temp_path_as_the_target() -> None:
    from equine.upgrade import _reason

    partial = "C:\\models\\.m.eq.0123.upgrading"
    path = "C:\\models\\m.eq"
    err = FileNotFoundError(2, "No such file or directory", partial)

    assert _reason(err, partial, path) == (
        f"FileNotFoundError: [Errno 2] No such file or directory: {path!r}."
    )


def test_upgrade_error_reasons_name_a_plainly_quoted_temp_path_as_the_target() -> None:
    from equine.upgrade import _reason

    partial = "/out/.o.eq.0123.upgrading"
    path = "/src/back\\slash/m.eq"
    err = ValueError(f"'{partial}' is not an EQUINE model file")

    assert _reason(err, partial, path) == f"'{path}' is not an EQUINE model file."


def test_upgrade_error_reasons_name_an_escaped_temp_path_both_ways_quoted() -> None:
    from equine.upgrade import _reason

    partial = "C:\\models\\.m.eq.0123.upgrading"
    path = "C:\\models\\m.eq"
    err = ValueError(f"'{partial}' holds {partial!r}")

    assert _reason(err, partial, path) == f"'{path}' holds {path!r}."


# ---------------------------------------------------------------------------
# The torch floor (weights_only=True is bypassable before torch 2.6)
# ---------------------------------------------------------------------------


def test_declared_torch_floor_is_at_least_2_6() -> None:
    import tomllib

    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    with open(pyproject_path, "rb") as f:
        data = tomllib.load(f)

    dependencies = data["project"]["dependencies"]
    torch_deps = [dep for dep in dependencies if re.match(r"^torch\b", dep)]

    unconditional = [dep for dep in torch_deps if ";" not in dep]
    assert len(unconditional) == 1, (
        f"expected exactly one torch dependency without a marker, got {torch_deps}"
    )

    matches = [re.search(r">=\s*(\d+)\.(\d+)", dep) for dep in torch_deps]
    assert all(matches), f"could not find a >= floor in {torch_deps}"
    floor = min((int(m.group(1)), int(m.group(2))) for m in matches)
    assert floor >= (2, 6), f"declared torch floor {floor} is below the required (2, 6)"


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_keeps_the_support_order_of_a_legacy_file(tmp_path) -> None:
    model, X = _trained_protonet()
    support = model.get_support()
    model.model.update_support(
        collections.OrderedDict((label, support[label]) for label in (2, 0, 1))
    )
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)

    assert _upgrade(path) == path

    loaded = eq.load_equine_model(path)
    assert list(loaded.get_support()) == [2, 0, 1]
    _assert_same_predictions(model, loaded, X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_keeps_the_non_contiguous_labels_of_a_legacy_file(tmp_path) -> None:
    model, X = _trained_protonet(labels=(0, 2, 5))
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)

    assert _upgrade(path) == path

    loaded = eq.load_equine_model(path)
    assert list(loaded.get_support()) == [0, 2, 5]
    assert list(loaded.outlier_score_kde) == [0, 2, 5]
    _assert_same_predictions(model, loaded, X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgraded_protonet_file_has_no_ood_distance_and_loads_as_rmd_sqrt(
    tmp_path,
) -> None:
    model, X = _trained_protonet()
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    _upgrade(path)

    checkpoint = load_checkpoint(path)
    assert checkpoint["equine_format_version"] == EQUINE_FORMAT_VERSION
    assert "ood_distance" not in checkpoint["settings"]
    upgraded = eq.load_equine_model(path)
    assert upgraded.ood_distance == "rmd_sqrt"
    _assert_same_predictions(model, upgraded, X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_an_upgraded_protonet_scores_ood_without_its_temperature(tmp_path) -> None:
    """A legacy file of a Protonet with ``use_temperature`` and a temperature of 2.0
    loads, upgraded, as ``"rmd_sqrt"`` with the OOD scores the model gives at a
    temperature of 1 and the class probabilities it gives at 2.0."""
    model, X = _trained_protonet(use_temperature=True)
    model.temperature.fill_(1.0)
    plain = model.predict(X)
    model.temperature.fill_(2.0)
    path = str(tmp_path / "legacy.eq")
    _write_legacy_protonet_file(model, path)
    _upgrade(path)

    upgraded = eq.load_equine_model(path)
    assert upgraded.ood_distance == "rmd_sqrt"
    out = upgraded.predict(X)
    assert torch.equal(out.ood_scores, plain.ood_scores)
    assert torch.equal(out.classes, model.predict(X).classes)
    assert not torch.equal(out.classes, plain.classes)


# ---------------------------------------------------------------------------
# PyTorch archives that torch.load(weights_only=True) reads
# ---------------------------------------------------------------------------


def _weights_only_load(real_load):
    """``torch.load`` that fails the test when called with ``weights_only=False``."""

    def load(*args, **kwargs):
        if kwargs.get("weights_only") is False:
            pytest.fail("torch.load ran with weights_only=False")
        return real_load(*args, **kwargs)

    return load


def _in_format(model, path: str, version: int | None) -> dict:
    """``model``'s saved checkpoint declaring format ``version`` (no version for
    None), for the caller to write."""
    model.save(path)
    checkpoint = load_checkpoint(path)
    if version is None:
        del checkpoint["equine_format_version"]
    else:
        checkpoint["equine_format_version"] = version
    return checkpoint


def _with_archive(model, path: str, version: int | None) -> dict:
    """``_in_format``'s checkpoint with its embedding as a TorchScript archive: an
    ``io.BytesIO`` without a version, as EQUINE 0.1.x stores it, and a ``uint8``
    tensor with one."""
    checkpoint = _in_format(model, path, version)
    del checkpoint["embedding_recipe"], checkpoint["embedding_state_dict"]
    checkpoint["embed_jit_save"] = (
        archive_buffer if version is None else archive_tensor
    )(
        model.model.embedding_model
        if isinstance(model, eq.EquineProtonet)
        else model.model.feature_extractor
    )
    return checkpoint


@pytest.mark.parametrize("train, write_legacy", LEGACY_CASES)
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_converts_a_file_without_a_version_whose_support_is_aliased(
    tmp_path, train, write_legacy
) -> None:
    model, X = train()
    path = str(tmp_path / "m.eq")
    checkpoint = _with_archive(model, path, None)
    checkpoint["support"] = _slices_of_one_tensor(checkpoint["support"])
    torch.save(checkpoint, path)
    with pytest.raises(LegacyFormatError):
        load_checkpoint(path)

    assert _upgrade(path) == path

    _assert_same_predictions(model, eq.load_equine_model(path), X)


@pytest.mark.parametrize("via", ["api", "cli"])
@pytest.mark.parametrize("archive", [False, True], ids=["data-only", "archive"])
@pytest.mark.parametrize("version", [2, 3])
def test_upgrade_refuses_a_file_of_format_2_or_3_without_unpickling_it(
    tmp_path, monkeypatch, capsys, version, archive, via
) -> None:
    """A PyTorch archive of format 2 or 3, with or without a TorchScript archive, is
    refused from the safe read and nothing is written. The refusal's repair, saving
    the model again with this EQUINE, gives a file that loads."""
    model, X = _trained_protonet()
    path = str(tmp_path / "m.eq")
    torch.save((_with_archive if archive else _in_format)(model, path, version), path)
    before = Path(path).read_bytes()
    message = (
        f"'{path}' is a format-{version} file, written by a development build of "
        "EQUINE before format 4; the upgrade converts only files saved by EQUINE "
        "0.1.x. Save the model again with this EQUINE, or retrain it."
    )
    capsys.readouterr()  # training progress

    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", _weights_only_load(torch.load))
        if via == "api":
            with pytest.raises(ValueError) as err:
                _upgrade(path)
            assert str(err.value) == message
        else:
            assert main([path, "--recipe", _RECIPE]) == 1
            assert capsys.readouterr() == ("", f"error: {message}\n")
    assert Path(path).read_bytes() == before
    assert os.listdir(tmp_path) == ["m.eq"]

    model.save(path)
    _assert_same_predictions(model, eq.load_equine_model(path), X)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_upgrade_names_what_a_file_without_a_train_summary_lacks(tmp_path) -> None:
    path = str(tmp_path / "x.pt")
    torch.save({"embed_jit_save": torch.zeros(3, dtype=torch.uint8)}, path)
    with pytest.raises(
        ValueError,
        match="is not an EQUINE model file: every EQUINE model file is a dictionary "
        r"with a train_summary\. Upgrade a file that EQUINE saved\.$",
    ):
        _upgrade(path)
