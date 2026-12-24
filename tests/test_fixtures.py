# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""Cross-version compatibility: files saved by an earlier code version load, or are
upgraded with ``equine.upgrade``, and predict what expected.json records.

tests/fixtures/*_v4*.eq are fixed format-4, float32 files saved from the recipes
of the ``fixture_*`` functions in golden_data; they are checked as stored. tests/fixtures/*_0_1_8.eq are files
saved by EQUINE 0.1.8's own save(), with the script in golden_data's
``FIXTURES_0_1_8_SCRIPT``; their test upgrades a copy.

expected.json records each file's SHA-256, asserted before the file is read, and
its predictions on ``fixture_query_batch()``. For the format-4 files it also
records the persisted metadata (names, temperature, model type), which is asserted
after load.
"""

import hashlib
import json
import os
import shutil

import pytest
import torch
from conftest import HAS_TORCHSCRIPT
from golden_data import fixture_dataset, fixture_query_batch

import equine as eq
from equine import _model_file
from equine.upgrade import upgrade_model_file

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
with open(os.path.join(FIXTURES, "expected.json")) as f:
    EXPECTED = json.load(f)

# How each key of expected.json's "metadata" is read back from a loaded model.
METADATA_ACCESSORS = {
    "feature_names": lambda model: model.get_feature_names(),
    "label_names": lambda model: model.get_label_names(),
    "temperature": lambda model: float(model.temperature),
    "init_temperature": lambda model: model.init_temperature,
    "modelType": lambda model: model.train_summary["modelType"],
    "cov_type": lambda model: model.cov_type.value,
    "relative_mahal": lambda model: model.relative_mahal,
    "ood_distance": lambda model: model.ood_distance,
}

# expected.json key -> (fixture file, class). The *_nondefault fixtures carry
# non-default settings (names, temperature, and for the Protonet a full covariance
# and absolute Mahalanobis distance). The Protonet fixtures hold no ood_distance
# setting and load as "rmd_sqrt".
FIXTURE_FILES = {
    "protonet": ("protonet_v4.eq", eq.EquineProtonet),
    "gp": ("gp_v4.eq", eq.EquineGP),
    "protonet_nondefault": ("protonet_v4_nondefault.eq", eq.EquineProtonet),
    "gp_nondefault": ("gp_v4_nondefault.eq", eq.EquineGP),
}

# expected.json key -> (file saved by EQUINE 0.1.8, class). Each file's TorchScript
# embedding has the layers of equine.MLP(6, [16], 3).
FIXTURES_0_1_8 = {
    "protonet_0_1_8": ("protonet_0_1_8.eq", eq.EquineProtonet),
    "gp_0_1_8": ("gp_0_1_8.eq", eq.EquineGP),
}


def _fixture(filename: str) -> str:
    """The path of the committed fixture ``filename``."""
    return os.path.join(FIXTURES, filename)


@pytest.mark.parametrize("name", list(FIXTURE_FILES))
def test_v4_fixture_loads_and_predicts_the_same(name) -> None:
    filename, cls = FIXTURE_FILES[name]
    with open(_fixture(filename), "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == EXPECTED[name]["sha256"]
    model = eq.load_equine_model(_fixture(filename))
    assert isinstance(model, cls)
    for key, expected in EXPECTED[name]["metadata"].items():
        assert key in METADATA_ACCESSORS, f"no accessor for metadata key {key!r}"
        if isinstance(expected, float):
            expected = pytest.approx(expected)
        assert METADATA_ACCESSORS[key](model) == expected, key
    out = model.predict(fixture_query_batch())
    # rtol=0: atol is the whole bound.
    assert torch.allclose(
        out.classes, torch.tensor(EXPECTED[name]["classes"]), atol=1e-5, rtol=0
    )
    assert torch.allclose(
        out.ood_scores, torch.tensor(EXPECTED[name]["ood_scores"]), atol=1e-5, rtol=0
    )


@pytest.mark.parametrize("name", ["protonet", "protonet_nondefault"])
def test_v4_protonet_fixture_without_head_weights_loads_the_identity_head(name) -> None:
    """The format-4 Protonet fixtures hold no head weights; each loads with the
    identity head."""
    path = _fixture(FIXTURE_FILES[name][0])
    assert _model_file.read(path)["model_head_save"] == {}
    head = eq.load_equine_model(path).model.model_head
    assert isinstance(head, torch.nn.Linear)
    assert torch.equal(head.weight, torch.eye(3))
    assert torch.equal(head.bias, torch.zeros(3))


@pytest.mark.parametrize("name", list(FIXTURES_0_1_8))
def test_0_1_8_fixture_upgrades_and_predicts_the_same(name, tmp_path) -> None:
    """A file saved by EQUINE 0.1.8, upgraded with the architecture of its embedding,
    predicts what the 0.1.8 model predicted. The upgraded file holds the calibrated
    temperature (1.0 in both files) as a float32 tensor, the constructor's
    init_temperature 1.0, and for an EquineGP the inverse of its precision matrix
    plus a jitter of 1e-7 as its covariance. On a torch without TorchScript the
    upgrade refuses the file, naming the missing torch.jit.load."""
    filename, cls = FIXTURES_0_1_8[name]
    with open(_fixture(filename), "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == EXPECTED[name]["sha256"]
    path = str(tmp_path / filename)
    shutil.copy(_fixture(filename), path)
    with pytest.warns(FutureWarning, match="deprecated"):
        if not HAS_TORCHSCRIPT:
            with pytest.raises(ValueError, match="has no torch.jit.load"):
                upgrade_model_file(path, eq.MLP(6, [16], 3))
            return
        assert upgrade_model_file(path, eq.MLP(6, [16], 3)) == path
    upgraded = _model_file.read(path)
    assert torch.equal(upgraded["temperature"], torch.ones(1, dtype=torch.float32))
    assert upgraded["settings"]["init_temperature"] == 1.0
    if cls is eq.EquineGP:
        laplace = upgraded["laplace_model_save"]
        precision = laplace["precision"].double()
        inverse = torch.linalg.inv(precision + 1e-7 * torch.eye(len(precision)))
        assert torch.allclose(
            laplace["covariance"].double(), inverse, atol=1e-5, rtol=0
        )
    model = eq.load_equine_model(path)
    assert isinstance(model, cls)
    out = model.predict(fixture_query_batch())
    # rtol=0: atol is the whole bound.
    assert torch.allclose(
        out.classes, torch.tensor(EXPECTED[name]["classes"]), atol=1e-5, rtol=0
    )
    assert torch.allclose(
        out.ood_scores, torch.tensor(EXPECTED[name]["ood_scores"]), atol=1e-5, rtol=0
    )


@pytest.mark.parametrize("name", list(FIXTURES_0_1_8))
def test_0_1_8_fixture_is_refused_with_legacy_format_error(name) -> None:
    """The model loaders refuse a file saved by EQUINE 0.1.8 with
    ``equine.LegacyFormatError``, naming the upgrade."""
    filename, cls = FIXTURES_0_1_8[name]
    for load in (eq.load_equine_model, cls.load):
        with pytest.raises(eq.LegacyFormatError, match="python -m equine.upgrade"):
            load(_fixture(filename))


class _ProtonetWithoutOodDistance(eq.EquineProtonet):
    """An ``EquineProtonet`` subclass whose ``__init__`` does not take
    ``ood_distance``."""

    def __init__(
        self,
        embedding_model: torch.nn.Module,
        emb_out_dim: int,
        cov_type: eq.CovType = eq.CovType.UNIT,
        relative_mahal: bool = True,
        use_temperature: bool = False,
        init_temperature: float = 1.0,
        device: str = "cpu",
    ) -> None:
        super().__init__(
            embedding_model,
            emb_out_dim,
            cov_type=cov_type,
            relative_mahal=relative_mahal,
            use_temperature=use_temperature,
            init_temperature=init_temperature,
            device=device,
        )


def test_subclass_without_ood_distance_refuses_a_file_with_the_setting(
    tmp_path,
) -> None:
    """A file that holds ``ood_distance`` is refused by a subclass whose
    ``__init__`` does not take it, naming the parameter and the repair; a subclass
    that takes it and passes it on loads the file and predicts as the model. A
    file that also holds ``embedding_model`` gets the refusal of keys the class
    does not accept."""
    model = _ProtonetWithoutOodDistance.load(_fixture("protonet_v4.eq"))
    path = str(tmp_path / "saved.eq")
    model.save(path)
    assert _model_file.read(path)["settings"]["ood_distance"] == "rmd_sqrt"
    with pytest.raises(
        ValueError,
        match=r"^_ProtonetWithoutOodDistance.__init__ does not take 'ood_distance', "
        r".*; add each to _ProtonetWithoutOodDistance.__init__ and pass it on to "
        r"EquineProtonet.__init__\.$",
    ):
        _ProtonetWithoutOodDistance.load(path)
    expected = model.predict(fixture_query_batch())
    output = _ProtonetRequiringOodDistance.load(path).predict(fixture_query_batch())
    assert torch.equal(output.classes, expected.classes)
    assert torch.equal(output.ood_scores, expected.ood_scores)
    checkpoint = _model_file.read(path)
    checkpoint["settings"]["embedding_model"] = 1
    _model_file.write(path, checkpoint)
    with pytest.raises(ValueError, match="does not accept, e.g. 'embedding_model'"):
        _ProtonetWithoutOodDistance.load(path)


class _ProtonetRequiringOodDistance(eq.EquineProtonet):
    """An ``EquineProtonet`` subclass whose ``__init__`` requires ``ood_distance``
    and records the value it receives."""

    def __init__(
        self,
        embedding_model: torch.nn.Module,
        emb_out_dim: int,
        ood_distance: str,
        **kwargs,
    ) -> None:
        super().__init__(
            embedding_model, emb_out_dim, ood_distance=ood_distance, **kwargs
        )
        self.received_ood_distance = ood_distance


@pytest.mark.parametrize("ood_distance", ["rmd_sq", "rmd_sqrt"])
def test_subclass_requiring_ood_distance_receives_the_files_value(
    tmp_path, ood_distance
) -> None:
    """A subclass whose ``__init__`` requires ``ood_distance`` receives the value a
    file holds."""
    model = eq.EquineProtonet.load(_fixture("protonet_v4.eq"))
    model.ood_distance = ood_distance
    model.update_support(*fixture_dataset().tensors, calib_frac=0.2)
    path = str(tmp_path / "saved.eq")
    model.save(path)
    loaded = _ProtonetRequiringOodDistance.load(path)
    assert loaded.received_ood_distance == ood_distance
    assert loaded.ood_distance == ood_distance


class _ProtonetWithoutCovRegType(eq.EquineProtonet):
    """An ``EquineProtonet`` subclass whose ``__init__`` does not take
    ``cov_reg_type``."""

    def __init__(
        self,
        embedding_model: torch.nn.Module,
        emb_out_dim: int,
        cov_type: eq.CovType,
        relative_mahal: bool,
        use_temperature: bool,
        init_temperature: float,
        device: str,
        ood_distance: str,
    ) -> None:
        super().__init__(
            embedding_model,
            emb_out_dim,
            cov_type=cov_type,
            relative_mahal=relative_mahal,
            use_temperature=use_temperature,
            init_temperature=init_temperature,
            device=device,
            ood_distance=ood_distance,
        )


class _ProtonetNamingCovRegType(eq.EquineProtonet):
    """An ``EquineProtonet`` subclass whose ``__init__`` takes ``cov_reg_type`` with a
    default of its own and records the value it receives."""

    def __init__(self, *args, cov_reg_type: str = "epsilon", **kwargs) -> None:
        super().__init__(*args, cov_reg_type=cov_reg_type, **kwargs)
        self.received = cov_reg_type


class _ProtonetRequiringCovRegType(eq.EquineProtonet):
    """An ``EquineProtonet`` subclass whose ``__init__`` requires ``cov_reg_type`` and
    records the value it receives."""

    def __init__(self, *args, cov_reg_type: str | None, **kwargs) -> None:
        super().__init__(*args, cov_reg_type=cov_reg_type, **kwargs)
        self.received = cov_reg_type


@pytest.mark.parametrize("cov_reg_type", [None, "epsilon", "shared"])
@pytest.mark.parametrize(
    "cls",
    [
        _ProtonetWithoutCovRegType,
        _ProtonetNamingCovRegType,
        _ProtonetRequiringCovRegType,
    ],
)
def test_subclass_loads_a_file_with_its_cov_reg_type(
    tmp_path, cls, cov_reg_type
) -> None:
    """A subclass whose ``__init__`` does not take ``cov_reg_type``, one with a default
    for it, which receives a value that is not None, and one that requires it, which
    receives every value, load a file with its ``cov_reg_type``, None included, and
    predict as the model that wrote it."""
    model = eq.EquineProtonet.load(_fixture("protonet_v4.eq"))
    model.cov_reg_type = cov_reg_type
    model.update_support(*fixture_dataset().tensors, calib_frac=0.2)
    path = str(tmp_path / "saved.eq")
    model.save(path)
    loaded = cls.load(path)
    assert loaded.cov_reg_type == cov_reg_type
    if cls is _ProtonetNamingCovRegType:
        assert loaded.received == (cov_reg_type or "epsilon")
    elif cls is _ProtonetRequiringCovRegType:
        assert loaded.received == cov_reg_type
    queries = fixture_query_batch()
    output, expected = loaded.predict(queries), model.predict(queries)
    assert torch.equal(output.classes, expected.classes)
    assert torch.equal(output.ood_scores, expected.ood_scores)


class _RequiringInitTemperature:
    """A base for a model subclass whose ``__init__`` requires ``init_temperature``
    and records the value it receives."""

    def __init__(self, *args, init_temperature: float, **kwargs) -> None:
        super().__init__(*args, init_temperature=init_temperature, **kwargs)
        self.received = init_temperature


class _DefaultingInitTemperature:
    """The same with ``init_temperature`` defaulting to 1.0."""

    def __init__(self, *args, init_temperature: float = 1.0, **kwargs) -> None:
        super().__init__(*args, init_temperature=init_temperature, **kwargs)
        self.received = init_temperature


@pytest.mark.parametrize("name", ["protonet", "gp"])
@pytest.mark.parametrize("value, received", [(2.5, 2.5), (5e-4, 1.0)])
def test_subclass_taking_init_temperature_receives_the_files_value(
    tmp_path, name, value, received
) -> None:
    """A subclass whose ``__init__`` requires ``init_temperature``, and one that
    defaults it, receive the value a file holds, or 1.0 for one below the
    constructor's floor; both load with the file's value as ``init_temperature``."""
    filename, base = FIXTURE_FILES[name]
    model = base.load(_fixture(filename))
    model.init_temperature = value
    path = str(tmp_path / "saved.eq")
    model.save(path)
    for taking in (_DefaultingInitTemperature, _RequiringInitTemperature):
        loaded = type(taking.__name__, (taking, base), {}).load(path)
        assert loaded.received == received
        assert loaded.init_temperature == value


class _ProtonetSwallowingKwargs(eq.EquineProtonet):
    """An ``EquineProtonet`` subclass whose ``__init__`` takes ``**kwargs`` and
    does not pass them on."""

    def __init__(
        self,
        embedding_model: torch.nn.Module,
        emb_out_dim: int,
        cov_type: eq.CovType = eq.CovType.UNIT,
        relative_mahal: bool = True,
        use_temperature: bool = False,
        init_temperature: float = 1.0,
        device: str = "cpu",
        **extra,
    ) -> None:
        super().__init__(
            embedding_model,
            emb_out_dim,
            cov_type=cov_type,
            relative_mahal=relative_mahal,
            use_temperature=use_temperature,
            init_temperature=init_temperature,
            device=device,
        )


class _PassThroughProtonet(_ProtonetWithoutOodDistance):
    """A subclass that passes ``*args`` and ``**kwargs`` to a parent whose
    ``__init__`` does not take ``ood_distance``."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)


@pytest.mark.parametrize(
    "cls",
    [_ProtonetWithoutOodDistance, _ProtonetSwallowingKwargs, _PassThroughProtonet],
    ids=["without-ood-distance", "swallowing-kwargs", "pass-through"],
)
def test_subclass_loads_a_file_without_ood_distance(cls) -> None:
    """A subclass whose ``__init__`` does not take ``ood_distance``, whose
    ``**kwargs`` drops it, or that passes ``*args, **kwargs`` to a parent that does
    not take it loads a file without the setting and scores with ``"rmd_sqrt"``."""
    path = _fixture("protonet_v4.eq")
    model = cls.load(path)
    assert model.ood_distance == "rmd_sqrt"
    queries = fixture_query_batch()
    assert torch.equal(
        model.predict(queries).ood_scores,
        eq.EquineProtonet.load(path).predict(queries).ood_scores,
    )
