# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

import contextlib
import copy
import gc
import glob
import io
import math
import os
import tempfile
import warnings
from collections.abc import Iterator

import pytest
import safetensors.torch
import torch
from hypothesis import settings, strategies as st

import equine as eq

# Every run draws the same examples; EQUINE_HYPOTHESIS_PROFILE=thorough draws random
# ones, 1000 for each test that does not set its own max_examples (100 by default).
settings.register_profile(
    "thorough", max_examples=1000, deadline=None, derandomize=False
)
settings.register_profile("default", max_examples=100, deadline=None, derandomize=True)
settings.load_profile(os.environ.get("EQUINE_HYPOTHESIS_PROFILE", "default"))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "accelerator: needs a CUDA or MPS device (skipped without one)"
    )
    config.addinivalue_line(
        "markers",
        "device: parametrized over available_devices() (informational)",
    )
    config.addinivalue_line(
        "markers",
        "contracts: expects an icontract or beartype error (skipped under python -O)",
    )


CONTRACTS_SKIP_REASON = "icontract and beartype are off under python -O"


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if __debug__:
        return
    skip = pytest.mark.skip(reason=CONTRACTS_SKIP_REASON)
    for item in items:
        if item.get_closest_marker("contracts") is not None:
            item.add_marker(skip)


def _saves_uint16() -> bool:
    """Whether ``safetensors.torch.save`` writes a uint16 tensor."""
    try:
        safetensors.torch.save({"x": torch.zeros(1, dtype=torch.uint16)})
    except KeyError:
        return False
    return True


NEEDS_UINT16_SAVE = pytest.mark.skipif(
    not _saves_uint16(), reason="needs a safetensors.torch.save that writes uint16"
)


HAS_TORCHSCRIPT = all(hasattr(torch.jit, name) for name in ("script", "save", "load"))


def skip_without_torchscript() -> None:
    """Skip the calling test on a torch whose ``torch.jit`` lacks TorchScript."""
    if not HAS_TORCHSCRIPT:
        pytest.skip(
            "needs TorchScript (torch.jit.script, save and load), which this torch "
            "does not have; run on torch 2.15 or earlier"
        )


def script_module(module: torch.nn.Module) -> torch.jit.ScriptModule:
    """``torch.jit.script`` for the tests' TorchScript embeddings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # torch's TorchScript notice
        return torch.jit.script(module)


def archive_buffer(module: torch.nn.Module) -> io.BytesIO:
    """A scripted copy of ``module`` as the ``io.BytesIO`` an EQUINE 0.1.x file stores."""
    skip_without_torchscript()
    buffer = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        torch.jit.save(script_module(module), buffer)
    return buffer


def archive_tensor(module: torch.nn.Module) -> torch.Tensor:
    """A scripted copy of ``module`` as a ``uint8`` tensor."""
    return torch.frombuffer(
        bytearray(archive_buffer(module).getvalue()), dtype=torch.uint8
    )


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Snapshot and restore the registry's name -> class mapping. Tests can reuse names
    freely.

    This isolates registered NAMES only: registering a class wraps that
    class's ``__init__`` in place, and that wrapping is never undone when the
    snapshot is restored. Tests that register a name must define the class inside the
    test body (a fresh class object each time), not reuse a module-level one.

    This fixture runs once per test *function*, not once per Hypothesis
    example inside a ``@given``-decorated test; registrations made across
    examples within the same test accumulate in the same snapshot.
    """
    from equine import registry

    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))


@pytest.fixture(autouse=True)
def _seed_torch() -> None:
    """Seed the torch RNGs of the CPU and of the accelerator with 0 before each test.

    Runs once per test *function*, not once per Hypothesis example inside a
    ``@given``-decorated test.
    """
    torch.manual_seed(0)


@pytest.fixture(scope="session", autouse=True)
def _no_stray_model_files_in_cwd():
    """The test session must not leave ``*.eq`` files in the directory it started in.

    Snapshots the ``*.eq`` files in the working directory when the session
    starts and, at session teardown, fails if any new ones appeared in that
    directory. Under xdist this runs on every worker at that worker's end and
    covers every writer, wherever it was collected.
    """
    directory = os.getcwd()
    before = set(glob.glob("*.eq", root_dir=directory))
    yield
    new_files = sorted(set(glob.glob("*.eq", root_dir=directory)) - before)
    assert new_files == [], f"tests wrote model files into {directory}: {new_files}"


@eq.embedding_architecture("equine.tests.basic")
class BasicEmbeddingModel(torch.nn.Module):
    def __init__(self, tensor_dim: int, num_classes: int) -> None:
        super().__init__()
        self.linear_relu_stack = torch.nn.Sequential(
            torch.nn.Linear(tensor_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.linear_relu_stack(x)
        return logits


class CountingEmbedding(torch.nn.Module):
    """``BasicEmbeddingModel`` that counts its ``forward`` calls.

    Not registered in the architecture registry: tests build it directly and
    read ``calls`` to assert how many embedding passes an operation made.
    """

    def __init__(self, tensor_dim: int, num_classes: int) -> None:
        super().__init__()
        self.inner = BasicEmbeddingModel(tensor_dim, num_classes)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.inner(x)


class RecordingEmbedding(torch.nn.Module):
    """``BasicEmbeddingModel`` behind ``Dropout(0.5)``, recording each forward's mode.

    In training mode the dropout makes two forwards of the same input differ. ``modes``
    holds ``self.training`` as seen by each forward; ``fail_next`` makes the next
    forward raise ``RuntimeError`` once. Not registered in the architecture registry.
    """

    def __init__(self, tensor_dim: int, num_classes: int) -> None:
        super().__init__()
        self.dropout = torch.nn.Dropout(0.5)
        self.inner = BasicEmbeddingModel(tensor_dim, num_classes)
        self.modes: list[bool] = []
        self.fail_next = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("embedding failed")
        self.modes.append(self.training)
        return self.inner(self.dropout(x))


@st.composite
def random_dataset(draw):
    """A labelled dataset plus the training arguments that fit its shape.

    Returns ``(dataset, num_classes, train_kwargs)``. ``train_kwargs`` is passed to
    ``EquineProtonet.train_model`` (GP tests take what they need from it) and is sized
    to the drawn dataset. Torch is seeded from a drawn integer. This reseeds the
    process-global torch RNG until ``_seed_torch`` seeds it with 0 before the next test.

    Shape: 2..5 balanced classes, every class has >= 30 rows, 120 <= rows <= 200.
    """
    seed = draw(st.integers(min_value=0, max_value=2**31 - 1))
    torch.manual_seed(seed)
    num_classes = draw(st.sampled_from([3, 2, 4, 5]))
    rows_per_class = draw(
        st.integers(
            min_value=max(30, math.ceil(120 / num_classes)),
            max_value=200 // num_classes,
        )
    )
    rows = rows_per_class * num_classes
    cols = draw(st.integers(min_value=1, max_value=64))
    dataset_x = torch.rand(rows, cols)
    dataset_y = torch.arange(num_classes).repeat_interleave(rows_per_class).float()
    dataset = torch.utils.data.TensorDataset(dataset_x, dataset_y)

    # Each class keeps at least per_class_train rows after train_model holds out
    # round(calib_frac * r) of them; the sizes below fit within that.
    calib_frac = 0.2
    per_class_train = int(rows_per_class * (1 - calib_frac))
    way = min(3, num_classes)
    support_size = 10
    episode_size = min(50, way * (per_class_train - support_size))
    train_kwargs = {
        "calib_frac": calib_frac,
        "way": way,
        "support_size": support_size,
        "episode_size": episode_size,
    }
    return dataset, num_classes, train_kwargs


def use_basic_embedding_model(random_dataset):
    dataset, num_classes, train_kwargs = random_dataset
    X, _ = dataset.tensors
    embedding_model = BasicEmbeddingModel(X.shape[1], num_classes)
    return dataset, num_classes, X, embedding_model, train_kwargs


def assert_valid_prediction(
    out: eq.EquineOutput, num_rows: int, num_classes: int
) -> None:
    """Shape and value checks on the EquineOutput that predict() returns."""
    assert out.classes.shape == (num_rows, num_classes)
    assert out.ood_scores.shape == (num_rows,)
    assert torch.isfinite(out.classes).all()
    assert torch.isfinite(out.ood_scores).all()
    assert torch.all(out.classes >= 0) and torch.all(out.classes <= 1)
    row_sums = out.classes.sum(dim=1)
    atol = max(1e-5, 4 * torch.finfo(row_sums.dtype).eps)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=atol)
    assert torch.all(out.ood_scores >= 0) and torch.all(out.ood_scores <= 1)
    if out.variances is not None:
        assert out.variances.shape == (num_rows,)
        assert torch.isfinite(out.variances).all() and torch.all(out.variances >= 0)


def _detect_mps() -> tuple[str | None, bool, str]:
    """The MPS device torch reports: its name (None without one), whether the tests
    count it, and a sentence naming it for skip reasons.

    A device whose name contains "Paravirtual" is a virtual GPU and is not counted.
    """
    if not torch.backends.mps.is_available():
        return None, False, "torch reports no MPS device"
    name = torch.backends.mps.get_name()
    if "Paravirtual" in name:
        return name, False, f"MPS device {name!r} is a virtual GPU"
    return name, True, f"MPS device {name!r} is used"


MPS_NAME, HAS_MPS, MPS_STATUS = _detect_mps()


def pytest_report_header() -> str:
    """Header line naming the MPS device and whether the tests use it."""
    if MPS_NAME is None:
        return "MPS: unavailable"
    return f"MPS: {MPS_NAME} ({'used' if HAS_MPS else 'not used'})"


def available_devices() -> list[str]:
    """CPU, plus CUDA when torch reports it and MPS when ``HAS_MPS`` is True.

    On CI, Ubuntu has no accelerator and macOS has only a virtual GPU, which is not
    counted, so only the CPU cases run there.
    """
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if HAS_MPS:
        devices.append("mps")
    return devices


@contextlib.contextmanager
def gc_paused() -> Iterator[None]:
    """Turn the cyclic garbage collector off for the block, and back on after it if it
    was on when the block started."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def stored_tensors(model: eq.Equine) -> dict[str, torch.Tensor]:
    """Every tensor a trained equine model keeps: parameters, buffers, support,
    prototypes, covariances. Used to assert device placement after train/load.

    The derived tensors live on the inner module for the Protonet
    (``model.model.prototypes`` ...) and on the wrapper for the GP
    (``model.prototypes``, ``model.support``); both are looked up and a
    missing attribute is simply absent from the result.
    """
    found: dict[str, torch.Tensor] = {}
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        found[name] = t
    holders = [("", model)]
    inner = getattr(model, "model", None)
    if inner is not None:
        holders.append(("model.", inner))
    for attr in ("prototypes", "covariance", "global_mean", "global_covariance"):
        for prefix, holder in holders:
            t = getattr(holder, attr, None)
            if torch.is_tensor(t) and t.numel() > 0:
                found[f"{prefix}{attr}"] = t
    for attr in ("support", "support_embeddings"):
        for prefix, holder in holders:
            d = getattr(holder, attr, None) or {}
            for label, t in d.items():
                if torch.is_tensor(t) and t.numel() > 0:
                    found[f"{prefix}{attr}[{label}]"] = t
    return found


def model_state(model: eq.Equine) -> dict[str, object]:
    """A copy of what a refused call must leave as it was.

    Every tensor in ``stored_tensors(model)`` (cloned), each submodule's training
    flag, the temperature's ``requires_grad``, the Laplace head's training
    parameters, ``_seen_count`` and its input example's shape and dtype, floating
    dtypes as one (EquineGP), the feature and label names, the training summary,
    and the outlier-score KDE objects (EquineProtonet).
    """
    state: dict[str, object] = {
        name: t.detach().clone() for name, t in stored_tensors(model).items()
    }
    for name, module in model.named_modules():
        state[f"training[{name}]"] = module.training
    state["temperature.requires_grad"] = model.temperature.requires_grad
    for attr in ("num_data", "train_batch_size"):
        if hasattr(model.model, attr):
            state[f"model.{attr}"] = getattr(model.model, attr)
    if hasattr(model.model, "_seen_count"):
        state["model._seen_count"] = model.model._seen_count
    if (example := getattr(model.model, "_input_example", None)) is not None:
        kind = example.is_floating_point() or example.dtype
        state["model._input_example"] = (example.shape, kind)
    state["feature_names"] = model.feature_names
    state["label_names"] = model.label_names
    state["train_summary"] = copy.deepcopy(getattr(model, "train_summary", None))
    state["outlier_score_kde"] = list(getattr(model, "outlier_score_kde", {}).items())
    return state


def assert_model_unchanged(model: eq.Equine, before: dict[str, object]) -> None:
    """Fail, naming what changed, unless ``model_state(model)`` equals ``before``."""
    after = model_state(model)

    def same(a: object, b: object) -> bool:
        if torch.is_tensor(a) and torch.is_tensor(b):
            return a.dtype == b.dtype and torch.equal(a, b)
        if (
            isinstance(a, list)
            and isinstance(b, list)
            and a
            and isinstance(a[0], tuple)
        ):
            return len(a) == len(b) and all(
                ka == kb and va is vb for (ka, va), (kb, vb) in zip(a, b)
            )
        return a == b

    changed = sorted(
        key
        for key in before.keys() | after.keys()
        if key not in before or key not in after or not same(before[key], after[key])
    )
    assert changed == [], f"the refusal changed the model: {changed}"


def assert_on_device(model: eq.Equine, device: str) -> None:
    """Fail unless every tensor in ``stored_tensors(model)`` is on ``device``."""
    wrong = {
        name: str(t.device)
        for name, t in stored_tensors(model).items()
        if t.device.type != torch.device(device).type
    }
    assert wrong == {}, f"tensors not on {device}: {wrong}"


def assert_predictions_close(
    expected: eq.EquineOutput, actual: eq.EquineOutput
) -> None:
    """Fail unless ``actual``'s classes and OOD scores are within 1e-5 of ``expected``'s,
    compared on the CPU."""
    for a, e in (
        (actual.classes, expected.classes),
        (actual.ood_scores, expected.ood_scores),
    ):
        torch.testing.assert_close(a.cpu(), e.cpu(), atol=1e-5, rtol=0)
    assert (actual.variances is None) == (expected.variances is None)
    if expected.variances is not None:
        torch.testing.assert_close(
            actual.variances.cpu(), expected.variances.cpu(), atol=1e-5, rtol=1e-4
        )


def use_save_load_model_tests(model, X):
    """Save, reload through load_equine_model, and assert predictions are unchanged.

    Writes into a temporary directory that is removed on return.
    """
    old_output = model.predict(X[1:10])
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = os.path.join(tmp_dir, "model.eq")
        model.save(path)
        new_model = eq.load_equine_model(path)
    new_output = new_model.predict(X[1:10])
    assert torch.equal(old_output.classes, new_output.classes), (
        "Class predictions changed on reload"
    )
    assert torch.equal(old_output.ood_scores, new_output.ood_scores), (
        "OOD predictions changed on reload"
    )
    return new_model


LABEL_KINDS = ["fraction", "merged", "infinite", "nan", "column"]


def labels_of_kind(y: torch.Tensor, kind: str) -> tuple[torch.Tensor, str]:
    """Labels 0, 1 and 2 turned into labels of ``kind``, and the refusal's words."""
    if kind == "fraction":
        return y.float() + 0.5, "must be whole numbers, got 0.5"
    if kind == "merged":
        return y.float() / 2, "must be whole numbers, got 0.5"
    if kind == "infinite":
        return torch.where(
            y == 2, torch.inf, y.float()
        ), "must be whole numbers, got inf"
    if kind == "nan":
        return torch.where(
            y == 2, torch.nan, y.float()
        ), "must be whole numbers, got nan"
    return y.float()[:, None], r"must be 1-D, got shape \(\d+, 1\)"


def positive_int_message(name: str, shown: str) -> str:
    """The refusal of a ``name`` that is not a positive int; ``shown`` names the value."""
    return f"{name} must be a positive integer (an int >= 1, not a bool); got {shown}."


def calib_frac_message(value: object) -> str:
    """The refusal of a ``calib_frac`` of ``value``."""
    return f"calib_frac must be a number strictly between 0 and 1; got {value!r}."


def epochs_message(shown: str) -> str:
    """The refusal of a ``num_calibration_epochs`` that ``shown`` names."""
    return (
        "num_calibration_epochs must be a non-negative integer (an int >= 0, not a "
        f"bool; 0 leaves the temperature unchanged); got {shown}."
    )


def lr_message(value: object) -> str:
    """The refusal of a ``calibration_lr`` of ``value``."""
    return (
        "calibration_lr must be a finite float above 0 (not an int or a bool), such as "
        f"0.01 or 1.0; got {value!r}."
    )
