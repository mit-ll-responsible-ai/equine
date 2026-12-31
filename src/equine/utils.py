# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

import contextlib
import functools
import inspect
import itertools
import math
import numbers
import os
import sys
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import icontract
import torch
from beartype import beartype
from scipy.stats import gaussian_kde
from torchmetrics.classification import (
    MulticlassCalibrationError,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
)

from . import _model_file
from ._model_file import EQUINE_FORMAT_VERSION
from .equine import (
    MIN_TEMPERATURE,
    Equine,
    _eval_mode,
    _restore_modes,
    _temperature_dtype,
)
from .equine_output import EquineOutput
from .registry import (
    _check_plain,
    _describe_error,
    _message_or_type,
    _positive_int,
    _truncate,
    build_from_recipe,
    embedding_recipe,
)

# Values of the ``EquineProtonet`` setting ``ood_distance``.
_OOD_DISTANCES = ("rmd_sq", "rmd_sqrt")

_UPGRADE_HINT = "python -m equine.upgrade"

# The floating dtypes a model file stores, by name.
_FLOATING_DTYPES = {
    str(d).removeprefix("torch."): d for d in _model_file._DTYPES if d.is_floating_point
}

_FILE_REPAIR = (
    "the file was not written by save() or was changed after. Save the model again "
    "from the code that built it."
)

_UPGRADE_USAGE = (
    f"`{_UPGRADE_HINT} {{path}} --recipe '<recipe JSON>' [--import MODULE]`, or "
    "`from equine.upgrade import upgrade_model_file; upgrade_model_file({path!r}, "
    "<an instance of your registered architecture>)`"
)

_TORCHSCRIPT_FILE_ERROR = (
    f"'{{path}}' is a format-{EQUINE_FORMAT_VERSION} model file holding a TorchScript "
    "embedding (embed_jit_save, or contains_executable set to true), which save() "
    "never writes and EQUINE does not load; the file was not written by save() or "
    "was changed after. Save the model again with save() from the code that built "
    "it, or upgrade the original EQUINE 0.1.x file again with "
    f"`{_UPGRADE_HINT}`."
)

_LEGACY_FILE_ERROR = (
    "'{path}' is not in the current EQUINE model format (a safetensors file, format "
    f"{EQUINE_FORMAT_VERSION}): it is a PyTorch archive or a pickle, as files saved "
    "by EQUINE 0.1.x are. Rewrite it once with its embedding architecture: "
    + _UPGRADE_USAGE
    + ". Only upgrade such files if you trust them: the upgrade unpickles a file "
    "from EQUINE 0.1.x without restrictions and loads TorchScript, either of which "
    "can run code embedded in the file. A file written by a development build "
    f"before format {EQUINE_FORMAT_VERSION} is not converted: save the model again, "
    "or retrain it."
)


class LegacyFormatError(ValueError):
    """
    A model file is a PyTorch archive or a pickle of protocol 2 or later, as every
    file saved by EQUINE 0.1.x is, not a safetensors file.

    ``load_checkpoint`` raises it (its docstring gives the exact rule), and so do
    ``load_equine_model``, ``EquineGP.load`` and ``EquineProtonet.load``. Exported as
    ``equine.LegacyFormatError``. ``python -m equine.upgrade`` rewrites a file from
    EQUINE 0.1.x once; a file written by a development build before format 4 is not
    converted.
    """


# The first bytes of a PyTorch zip archive, and of a pickle (protocol 2 or later).
_ZIP_SIGNATURE = b"PK\x03\x04"
_PICKLE_SIGNATURE = b"\x80"

# Longest header, in bytes, that safetensors reads; a safetensors file starts with
# its header's length as an 8-byte little-endian integer.
_SAFETENSORS_MAX_HEADER = 100_000_000


def _torch_version() -> tuple[int, int]:
    """Return the installed torch version as an ``(major, minor)`` tuple."""
    major, minor = (int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    return (major, minor)


def _require_path(path: object, name: str) -> None:
    """
    Refuse ``path`` unless it is a ``str`` or an ``os.PathLike`` (a file descriptor
    is refused).

    Raises
    ------
    ValueError
        Naming ``name``, before any file is opened.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(
            f"{name} must be the path of the model file, a str or os.PathLike such "
            f"as 'model.eq'; got {type(path).__name__}."
        )


def load_checkpoint(
    path: str | os.PathLike[str], map_location: str | None = None
) -> dict[str, Any]:
    """
    Read a saved EQUINE model file: a safetensors file (see ``equine._model_file``).

    The metadata, the JSON and the tensor references in the header are checked before
    any tensor is read, and each tensor is read once. A PyTorch archive or a pickle is
    refused: ``python -m equine.upgrade`` rewrites a file from EQUINE 0.1.x; a format 2
    or 3 file, from a development build, is not converted (save the model again, or
    retrain it).

    The file contains no executable code: the embedding model is stored as a recipe and
    weights.

    Parameters
    ----------
    path : str | os.PathLike[str]
        Filename of the saved model.
    map_location : str | None
        Device to move the loaded tensors to; with None they stay on the CPU,
        whatever device they were saved from. It must name the CPU or an
        accelerator available on this machine, with an index below its device count;
        anything else, ``meta`` included, is refused before the file is opened.

    Returns
    -------
    dict[str, Any]
        The saved checkpoint dictionary.

    Raises
    ------
    ValueError
        If ``path`` is not a str or os.PathLike (a file descriptor included), before
        anything is read. If ``map_location`` names a device this machine cannot build
        on, or an accelerator without a dtype the file holds (float64 on MPS). If the
        file is not a safetensors file, declares a format version this EQUINE does not
        know, or its header is malformed. If the file holds a TorchScript embedding
        (``embed_jit_save``, or ``contains_executable`` set to true), which ``save``
        never writes. A file that starts like a PyTorch archive, or like a pickle with
        first 8 bytes that safetensors cannot take for a header length, raises
        ``LegacyFormatError``, a ``ValueError``.
    """
    _require_path(path, "path")
    if map_location is not None:
        # Checked before the file is opened.
        _require_device({"device": map_location}, what="The requested device")
    with open(path, "rb") as file:
        start = file.read(8)
    try:
        checkpoint = _model_file.read(path)
    except _model_file.NotSafetensorsError as err:
        if start.startswith(_ZIP_SIGNATURE) or (
            start.startswith(_PICKLE_SIGNATURE)
            and int.from_bytes(start, "little") > _SAFETENSORS_MAX_HEADER
        ):
            raise LegacyFormatError(_LEGACY_FILE_ERROR.format(path=path)) from err
        raise
    if "embed_jit_save" in checkpoint or checkpoint.get("contains_executable") is True:
        raise ValueError(_TORCHSCRIPT_FILE_ERROR.format(path=path))
    if map_location is not None:
        device = torch.device(map_location)
        tensors = _unique_tensors(checkpoint)
        _require_supported_dtypes(tensors, device)
        for tensor in tensors:
            tensor.data = tensor.to(device)
    return checkpoint


def _load_checkpoint_for_device(
    path: str | os.PathLike[str], device: str | None
) -> dict[str, Any]:
    """
    ``load_checkpoint(path)`` for a model loader that builds on ``device``.

    The tensors stay on the CPU; the loader builds the model from them and
    moves it to ``device``. An explicit ``device`` is checked as
    ``map_location`` is: before the file is opened, and against the dtypes
    of the tensors the file holds, except those of an ``EquineProtonet``'s ``fit``,
    whose float64 FULL covariance stays on the CPU for a model on MPS.
    """
    if device is not None:
        _require_device({"device": device}, what="The requested device")
    checkpoint = load_checkpoint(path)
    if device is not None:
        tensors = _unique_tensors({**checkpoint, "fit": None})
        _require_supported_dtypes(tensors, torch.device(device))
    return checkpoint


def _plain_names(names: list[str] | None, what: str) -> list[str] | None:
    """
    ``feature_names`` / ``label_names`` (``what``) as plain ``str`` for a checkpoint.

    Names often come from numpy (``LabelEncoder.inverse_transform`` returns
    ``numpy.str_``), which a model file does not store. A ``str`` raises
    ``ValueError`` naming ``model.<what>``.
    """
    if isinstance(names, str):
        raise _model_file._cannot_save(
            f"model.{what}",
            f"is the string {_shown(names)}, not a list of strings; assign a list "
            "of strings, then save",
        )
    return None if names is None else [str(name) for name in names]


def _require_size_copy(model: Any, name: str, size: int) -> None:
    """Raise ``ValueError`` naming ``model.<name>`` unless it is exactly the int ``size``."""
    value = getattr(model, name)
    if type(value) is not int or value != size:
        raise _model_file._cannot_save(
            f"model.{name}",
            f"({_truncate(repr(value), 40)}) is not the model's {size}; assign {size}, "
            "then save",
        )


def _plain_train_summary(summary: Any, model_type: str) -> Any:
    """
    Return ``summary`` after the plain-value check, accepting tensors (not quantized,
    without Python attributes), ``torch.Size`` and ``OrderedDict`` too, and str, int,
    float, bool and None dict keys. A refused entry, or a summary that is not a
    dictionary whose ``modelType`` is ``model_type``, raises ``ValueError``.
    """
    if not (isinstance(summary, dict) and isinstance(summary.get("modelType"), str)):
        raise ValueError(
            "Cannot save: the model's train_summary must be a dictionary with a "
            f"string 'modelType', but it is {_shown(summary)}; set it to a dictionary "
            "whose 'modelType' is the model's class name, then save."
        )
    if summary["modelType"] != model_type:
        raise ValueError(
            "Cannot save: the model's train_summary['modelType'] is "
            f"{_shown(summary['modelType'])}, not its class {model_type!r}; set it "
            f"to {model_type!r}, then save."
        )
    try:
        _check_plain(
            {"train_summary": summary},
            allow_tensors=True,
            what="Training summary entry",
            owner="the model",
            key_types=(str, int, float, bool, type(None)),
            for_constructor=False,
        )
    except TypeError as err:
        raise ValueError(f"Cannot save: {err}") from err
    return summary


def _train_summary_from_file(model_save: Mapping[str, Any]) -> dict[str, Any]:
    """
    A checkpoint's ``train_summary``: a dictionary with a string ``modelType``.
    Anything else is refused with a ValueError.
    """
    summary = model_save.get("train_summary")
    if not (isinstance(summary, dict) and isinstance(summary.get("modelType"), str)):
        raise ValueError(
            "Model file has a malformed train_summary (expected a dictionary with a "
            f"string 'modelType'); {_FILE_REPAIR}"
        )
    return summary


def _unique_tensors(obj: Any) -> list[torch.Tensor]:
    """
    Every tensor reachable from ``obj`` through dict values, an OrderedDict's
    ``_metadata``, lists and tuples.

    Walks without recursion; other objects are not inspected.
    """
    tensors: list[torch.Tensor] = []
    pending = [obj]
    while pending:
        item = pending.pop()
        if isinstance(item, torch.Tensor):
            tensors.append(item)
        elif isinstance(item, dict):
            pending.extend(item.values())
            pending.append(getattr(item, "_metadata", None))
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
    return tensors


def _require_supported_dtypes(
    tensors: list[torch.Tensor], device: torch.device, what: str = "a {} tensor"
) -> None:
    """
    Refuse ``tensors`` if ``device`` lacks one of their dtypes (MPS has no float64),
    naming each as ``what`` with the dtype's name in place of ``{}``.

    A file saved from a float64 model, or holding float64 support, loads onto
    MPS only with ``device="cpu"``.
    """
    for dtype in dict.fromkeys(tensor.dtype for tensor in tensors):
        try:
            torch.empty(0, dtype=dtype, device=device)
        except (TypeError, RuntimeError) as err:
            raise ValueError(
                f"Model file holds {what.format(str(dtype).removeprefix('torch.'))}, "
                f"which {device.type} does not support; load it with device='cpu'"
            ) from err


def _is_extra_state_key(key: str) -> bool:
    """Whether ``key`` is a module's ``get_extra_state`` entry in a state_dict."""
    return key == "_extra_state" or key.endswith("._extra_state")


def _state_dict_mismatch(
    expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> str | None:
    """
    Check that ``actual`` (weights from a file) can fill ``expected`` (a module).

    ``expected`` should come from ``state_dict(keep_vars=True)``. Parameter names and
    shapes must agree. Extra-state entries are skipped and left to ``load_state_dict``.
    Returns None when the weights fit, otherwise a short description whose
    length does not depend on the (possibly file-supplied) key names.
    """
    expected_shapes = {
        k: tuple(v.shape) for k, v in expected.items() if not _is_extra_state_key(k)
    }
    actual_shapes = {
        k: tuple(v.shape) for k, v in actual.items() if not _is_extra_state_key(k)
    }
    differing = sorted(
        k
        for k in expected_shapes.keys() | actual_shapes.keys()
        if expected_shapes.get(k) != actual_shapes.get(k)
    )
    if differing:
        examples = ", ".join(_truncate(repr(k), 80) for k in differing[:3])
        return f"{len(differing)} parameter(s) differ in name or shape, e.g. {examples}"
    return None


def _dtype_kind(dtype: torch.dtype) -> str:
    """Whether ``dtype`` is floating point, complex, or neither (integer or bool)."""
    if dtype.is_floating_point:
        return "floating-point"
    if dtype.is_complex:
        return "complex"
    return "integer or bool"


def _dtype_kind_mismatch(
    expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> str | None:
    """
    Describe the first tensor whose dtype kind differs between ``expected``
    (a module's tensors) and ``actual`` (weights from a file), or whose integer
    or bool values lie outside the range of the module's dtype (0 to 1 for bool),
    if any.

    ``load_state_dict`` converts each stored tensor to the dtype of the
    module's tensor without complaint, even floating-point weights into an
    integer buffer, or an integer into a narrower one that wraps it. Extra-state
    entries, which it hands to ``set_extra_state`` unchanged, and the values of
    meta, quantized and sparse tensors are skipped. The description's length does
    not depend on the key names.
    """
    for key, tensor in expected.items():
        stored = actual.get(key)
        if _is_extra_state_key(key) or not (
            isinstance(tensor, torch.Tensor) and isinstance(stored, torch.Tensor)
        ):
            continue
        have, want = _dtype_kind(stored.dtype), _dtype_kind(tensor.dtype)
        if have != want:
            return (
                f"{_truncate(repr(key), 80)} is {have} in the file but {want} in "
                "the model"
            )
        if (
            have != "integer or bool"
            or stored.dtype == tensor.dtype
            or stored.is_meta
            or stored.is_quantized
            or stored.layout != torch.strided
            or not stored.numel()
        ):
            continue
        values = stored.detach().cpu().numpy()
        info = None if tensor.dtype == torch.bool else torch.iinfo(tensor.dtype)
        low, high = (0, 1) if info is None else (info.min, info.max)
        if int(values.min()) < low or int(values.max()) > high:
            return (
                f"{_truncate(repr(key), 80)} holds {stored.dtype} values in the "
                f"file that {tensor.dtype} in the model cannot hold"
            )
    return None


def _adopt_stored_dtypes(
    module: torch.nn.Module,
    stored: Mapping[str, Any],
    key: str,
    device: str | None = None,
) -> None:
    """
    Give each floating-point and complex tensor of ``module`` the dtype of the
    tensor stored under its name in ``model_save[key]``; with ``device``, a tensor
    whose dtype changes is moved to ``device`` first.

    A module is built at the dtypes its constructor chooses (usually torch's default
    dtype). Converting each parameter and buffer in place first keeps every stored
    precision, tensor by tensor, and keeps tied parameters tied. A stored tensor of
    another kind is refused (see ``_dtype_kind_mismatch``); names the module lacks are
    left to ``load_state_dict``.
    """
    owned = dict(
        itertools.chain(
            module.named_parameters(remove_duplicate=False),
            module.named_buffers(remove_duplicate=False),
        )
    )
    mismatch = _dtype_kind_mismatch(owned, stored)
    if mismatch is not None:
        raise ValueError(
            f"Model file's {key} does not match the model it describes "
            f"({mismatch}); {_FILE_REPAIR}"
        )
    for name, tensor in owned.items():
        value = stored.get(name)
        if (
            isinstance(value, torch.Tensor)
            and tensor.dtype != value.dtype
            and (tensor.is_floating_point() or tensor.is_complex())
        ):
            tensor.data = tensor.data.to(device or tensor.device).to(value.dtype)


def _require_weights_dict(
    value: Any, key: str, allow_extra_state: bool = False
) -> None:
    """
    Refuse ``model_save[key]`` unless it maps parameter names to tensors.

    With ``allow_extra_state`` (an embedding's ``state_dict``), a module's
    ``get_extra_state`` entries may hold other plain values; ``load_state_dict``
    validates those.
    """
    if not (
        isinstance(value, dict)
        and all(
            isinstance(k, str)
            and (
                isinstance(v, torch.Tensor)
                or (allow_extra_state and _is_extra_state_key(k))
            )
            for k, v in value.items()
        )
    ):
        raise ValueError(
            f"Model file's {key} is malformed (expected a dictionary of parameter "
            "names to tensors)."
        )


def _require_matching_weights(
    expected: Mapping[str, torch.Tensor], stored: Any, key: str
) -> None:
    """
    Refuse stored weights ``model_save[key]`` that cannot fill ``expected``.

    ``expected`` holds meta tensors with the names and shapes that the model's
    ``settings`` would build; the check runs before the model is constructed (see
    ``_state_dict_mismatch``).
    """
    _require_weights_dict(stored, key)
    mismatch = _state_dict_mismatch(expected, stored)
    if mismatch is not None:
        raise ValueError(
            f"Model file's {key} does not match the model its settings describe "
            f"({mismatch}); {_FILE_REPAIR}"
        )


def _require_finite_weights(
    stored: Mapping[str, torch.Tensor], key: str, saving: bool = False
) -> None:
    """Refuse weights ``model_save[key]`` of a model file or, with ``saving``, of
    the model being saved, in which a tensor holds a NaN or infinite value."""
    owner = "Cannot save: " if saving else "Model file's "
    for name, tensor in stored.items():
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(
                f"{owner}{key}[{_truncate(repr(name), 80)}] holds NaN or infinite "
                "values; train a new model and save it."
            )


def _unembedded_support(
    err: Exception, supplied: bool, label: int | None = None
) -> ValueError:
    """The refusal of a model file for ``err``, raised while the model was rebuilt
    from its support (from class ``label`` of it, when given); with ``supplied``, one
    naming the ``embedding_model`` passed to the loader as what raised it."""
    reason = _truncate(_describe_error(err), 200)
    where = "the model file's support"
    if label is not None:
        where = f"class {label} of {where}"
    if supplied:
        return ValueError(
            f"The embedding_model could not embed {where} ({reason}); "
            "pass an embedding_model that embeds it, or none to rebuild the file's own."
        )
    return ValueError(
        f"The model could not be rebuilt from {where} ({reason}); {_FILE_REPAIR}"
    )


def _require_entries(
    model_save: dict[str, Any], keys: tuple[str, ...], cls: type
) -> None:
    """Refuse a checkpoint that lacks any of the entries ``cls`` rebuilds itself from."""
    missing = [key for key in keys if key not in model_save]
    if missing:
        raise ValueError(
            f"Model file is missing {', '.join(repr(key) for key in missing)}, which "
            f"{cls.__name__} needs; the file is incomplete or was not written by "
            "EQUINE."
        )


def _shown(value: Any) -> str:
    """A bounded description of a file-supplied value for an error message."""
    if isinstance(value, str):
        return _truncate(repr(value), 80)
    return f"a {type(value).__name__}"


def _input_to_model(
    X: torch.Tensor, module: torch.nn.Module, device: str, name: str = "X"
) -> torch.Tensor:
    """
    Move ``X`` to ``device`` for ``module``, casting a floating input to its dtype.

    A floating-point input is cast to the dtype of the module's first registered
    parameter (a mixed-dtype module follows whichever parameter is registered first). A
    non-floating input (integer indices for an ``nn.Embedding``, booleans) keeps its
    dtype and is only moved, as is any input to a module without parameters.

    Raises
    ------
    ValueError
        Naming ``X`` ``name``: if ``X`` is not a tensor; is complex and the module's
        first parameter is not (or it has none); or is float64, ``device`` is an MPS
        device and ``module`` has no parameters.
    """
    _require_tensor(X, name)
    param = next(module.parameters(), None)
    if X.is_complex() and not (param is not None and param.is_complex()):
        raise ValueError(
            f"{name} is complex ({X.dtype}) and the model's parameters are real; "
            f"pass a real-valued {name}."
        )
    if param is None or not X.is_floating_point():
        if X.dtype == torch.float64 and torch.device(device).type == "mps":
            raise ValueError(
                f"{name} is float64, which the mps device does not hold, and the "
                f"embedding model has no parameters to cast it to; pass {name} as "
                "float32."
            )
        return X.to(device=device)
    return X.to(device=device, dtype=param.dtype)


def _embed(
    embedding: torch.nn.Module,
    X: torch.Tensor,
    support: Mapping[Any, torch.Tensor],
    name: str = "X",
    example: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    ``embedding(X)``. ``X`` holds one example when it has fewer dimensions than the
    tensors of ``support``, else one example per row; an ``X`` named other than
    ``"X"`` (support, calibration and training inputs) holds one example per row
    whenever it has a dimension. A tensor output that is not one row per example
    raises a ValueError naming ``X`` as ``name``; for a batch of one, a 1-D output
    gets a row dimension, and for a single example, any output of fewer than 3
    dimensions is returned as it is. An ``X`` named ``"X"`` is not checked when
    ``support`` is empty and no ``example`` is given.
    When ``embedding`` raises an ``Exception`` and the examples of ``X`` have another
    shape or dtype than those of ``support``, a ValueError naming ``X`` as ``name`` and
    the shape and dtype of both is raised from it; otherwise, also when ``support`` is
    empty, the error propagates as it is. A given ``example`` (zero rows) takes the
    place of ``support``, and floating dtypes count as one against it.
    ``torch.OutOfMemoryError`` propagates as it is.
    """
    try:
        output = embedding(X)
    except torch.OutOfMemoryError:
        raise
    except Exception as err:
        floats = example is not None and example.is_floating_point()
        floats = floats and X.is_floating_point()
        if example is None:
            example = next(iter(support.values()), None)
        if example is None:
            raise
        shape = X.shape[1:] if X.dim() >= example.dim() else X.shape
        if shape == example.shape[1:] and (floats or X.dtype == example.dtype):
            raise
        raise ValueError(
            f"The embedding model could not read {name}, whose examples have shape "
            f"{_truncate(str(tuple(shape)), 80)} and dtype {X.dtype} "
            f"({_truncate(_describe_error(err), 200)}); this model's examples have "
            f"shape {_truncate(str(tuple(example.shape[1:])), 80)} and dtype "
            f"{example.dtype}; pass {name} with examples of that shape and dtype, or "
            "make the embedding model read these."
        ) from err
    reference = example if example is not None else next(iter(support.values()), None)
    rows_from = 1 if name != "X" else None if reference is None else reference.dim()
    if rows_from is None or not isinstance(output, torch.Tensor):
        return output
    single = X.dim() < rows_from
    if single and output.dim() < 3:
        return output
    rows = 1 if single else len(X)
    if output.dim() == 1 and rows == 1:
        return output.unsqueeze(0)
    if output.dim() != 2 or len(output) != rows:
        fix = "make it output one row per example"
        shape = X.shape if single else X.shape[1:]
        if reference is not None and shape != reference.shape[1:]:
            shape = _truncate(str(tuple(reference.shape[1:])), 80)
            fix = f"pass {name} with examples of shape {shape}"
        raise ValueError(
            f"The embedding model outputs shape {_truncate(str(tuple(output.shape)), 80)}"
            f" for the {rows} example(s) of {name}, not one row per example; {fix}."
        )
    return output


def _autocast_off(device_type: str) -> contextlib.AbstractContextManager[Any]:
    """``torch.autocast(device_type, enabled=False)`` when autocast is available and
    on for ``device_type``; otherwise ``contextlib.nullcontext()``."""
    if torch.amp.is_autocast_available(device_type) and torch.is_autocast_enabled(
        device_type
    ):
        return torch.autocast(device_type, enabled=False)
    return contextlib.nullcontext()


_MODULE_EXAMPLE = "a torch.nn.Module, such as equine.MLP(6, [16], 3)"
_LOSS_EXAMPLE = "a callable loss, such as torch.nn.functional.cross_entropy"


def _require_instance(value: object, kind: Any, name: str, example: str) -> None:
    """
    Refuse ``value`` unless it is an instance of ``kind`` (a type or a tuple of
    types), with a ValueError naming ``name`` and ``example``, what to pass instead.
    """
    if not isinstance(value, kind):
        raise ValueError(f"{name} must be {example}; got {type(value).__name__}.")


def _require_tensor(value: object, name: str, real: bool = False) -> None:
    """
    Refuse ``value`` unless it is a tensor and, with ``real``, not a complex one.

    Raises
    ------
    ValueError
        Naming ``name``.
    """
    if not isinstance(value, torch.Tensor) or (real and value.is_complex()):
        held = getattr(value, "dtype", type(value).__name__)
        kind = "real-valued tensor" if real else "torch.Tensor"
        raise ValueError(f"{name} must be a {kind}; got {held}.")


def _require_emb_out_dim(output: torch.Tensor, emb_out_dim: int) -> None:
    """
    Refuse an embedding model's ``output`` whose last dimension is not
    ``emb_out_dim``.

    Raises
    ------
    ValueError
        If ``output`` is 0-d or its last dimension is not ``emb_out_dim``.
    """
    if output.dim() == 0 or output.shape[-1] != emb_out_dim:
        raise ValueError(
            f"The embedding model's output has shape {tuple(output.shape)}, but "
            f"the model head takes emb_out_dim={emb_out_dim} features in its last "
            "dimension; build the model with emb_out_dim set to the number of "
            "features the embedding model outputs."
        )


def _require_examples(X: torch.Tensor, method: str) -> None:
    """
    Refuse an empty input batch to ``method``.

    Raises
    ------
    ValueError
        If ``X`` is not a tensor or has no elements.
    """
    _require_tensor(X, "X")
    if X.numel() == 0:
        raise ValueError(f"X is empty; {method} needs at least one example.")


def _require_finite_embeddings(embeddings: torch.Tensor) -> None:
    """
    Refuse embeddings that hold a NaN or infinite value.

    Raises
    ------
    ValueError
        If ``embeddings`` holds a NaN or infinite value.
    """
    if not bool(torch.isfinite(embeddings).all()):
        raise ValueError(
            "The embeddings of X hold NaN or infinite values; check X and the "
            "embedding model."
        )


def _require_finite_parameters(module: torch.nn.Module, what: str) -> None:
    """
    Refuse a module whose parameters that require grad hold a NaN or infinite
    value, with one read back to the host for a model on one device.

    Raises
    ------
    ValueError
        Naming ``what`` and the first such parameter.
    """
    named = [(name, p) for name, p in module.named_parameters() if p.requires_grad]
    if not named:
        return
    device = named[0][1].device
    finite = torch.stack([torch.isfinite(p).all().to(device) for _, p in named])
    finite = finite.tolist()
    if not all(finite):
        raise ValueError(
            f"{what} made the parameter {named[finite.index(False)][0]} NaN or "
            "infinite. Train a new model on inputs without NaN or infinite values, "
            "scaled to a smaller range, or with a lower learning rate; for a float16 "
            "model, use an optimizer epsilon that float16 holds, for example "
            "Adam(eps=1e-4)."
        )


def _require_whole_number_labels(
    y: torch.Tensor, labels: list[Any] | None, name: str
) -> None:
    """
    Refuse labels that are not 1-D or not whole numbers.

    Parameters
    ----------
    y : torch.Tensor
        The labels.
    labels : list[Any] or None
        The distinct values in ``y``. With None, they are computed from ``y``
        when ``y`` is a floating-point tensor.
    name : str
        What ``y`` is, named in the message.

    Raises
    ------
    ValueError
        If ``y`` is not a real-valued tensor or not 1-D, or ``y`` is a
        floating-point tensor and a value in ``labels`` is not a whole number (a
        fraction, an infinity or NaN).
    """
    _require_tensor(y, name, real=True)
    if y.dim() != 1:
        raise ValueError(f"{name} must be 1-D, got shape {tuple(y.shape)}.")
    if y.is_floating_point():
        values = torch.unique(y).tolist() if labels is None else labels
        fractional = [label for label in values if not label.is_integer()]
        if fractional:
            raise ValueError(f"{name} must be whole numbers, got {fractional[0]}.")


def _require_same_length(
    x: torch.Tensor, y: torch.Tensor, x_name: str, y_name: str
) -> None:
    """
    Refuse rows ``x`` and labels ``y`` of different lengths.

    Parameters
    ----------
    x : torch.Tensor
        The rows.
    y : torch.Tensor
        The labels.
    x_name : str
        What ``x`` is, named in the message.
    y_name : str
        What ``y`` is, named in the message.

    Raises
    ------
    ValueError
        If ``x`` is not a tensor, ``y`` is not a real-valued tensor, either is 0-d,
        or ``len(x)`` and ``len(y)`` differ.
    """
    _require_tensor(x, x_name)
    _require_tensor(y, y_name, real=True)
    for tensor, name in ((x, x_name), (y, y_name)):
        if tensor.dim() == 0:
            raise ValueError(
                f"{name} must have a row dimension; got shape (); pass a tensor "
                "with one entry per row along its first dimension."
            )
    if len(x) != len(y):
        raise ValueError(
            f"{x_name} has {len(x)} row(s) and {y_name} {len(y)} label(s); give "
            "one label per row."
        )


def _require_one_device(
    a: torch.Tensor, b: torch.Tensor, a_name: str, b_name: str, cpu: bool = False
) -> None:
    """
    Refuse ``b`` on another device than ``a``; with ``cpu``, ``b`` may also be on the
    CPU. Compares the devices only.

    Raises
    ------
    ValueError
        Naming ``a_name`` and ``b_name``, their devices and the device to put ``b``
        on.
    """
    if b.device == a.device or (cpu and b.device.type == "cpu"):
        return
    where = str(a.device)
    if cpu and a.device.type != "cpu":
        where = f"the CPU or {a.device}"
    raise ValueError(
        f"{b_name} ({b.device}) and {a_name} ({a.device}) are on different devices; "
        f"put {b_name} on {where}."
    )


def _require_fraction(value: object, name: str) -> None:
    """
    Refuse ``value`` unless it is an int or float strictly between 0 and 1.

    Parameters
    ----------
    value : object
        The value to check.
    name : str
        What ``value`` is, named in the message.

    Raises
    ------
    ValueError
        If ``value`` is not an int or float, or is not strictly between 0 and 1;
        no bool, NaN or infinity is.
    """
    if not isinstance(value, (int, float)) or not 0.0 < value < 1.0:
        raise ValueError(
            f"{name} must be a number strictly between 0 and 1; got "
            f"{_truncate(repr(value), 80)}."
        )


def _require_rows(x: torch.Tensor, name: str) -> None:
    """
    Refuse a tensor without a row dimension and a feature dimension.

    Parameters
    ----------
    x : torch.Tensor
        The rows.
    name : str
        What ``x`` is, named in the message.

    Raises
    ------
    ValueError
        If ``x`` is not a tensor or has fewer than 2 dimensions.
    """
    _require_tensor(x, name)
    if x.dim() < 2:
        raise ValueError(
            f"{name} must have a row dimension and at least one feature dimension; "
            f"got shape {tuple(x.shape)}."
        )


def _warn_at_caller(message: str) -> None:
    """``warnings.warn(message, UserWarning)`` attributed to the innermost caller
    outside EQUINE, beartype's wrappers and torch's function decorators."""
    internal = (os.path.dirname(__file__) + os.sep, "<@beartype(")
    frame, stacklevel = sys._getframe(1), 2
    while frame.f_back is not None and (
        frame.f_code.co_filename.startswith(internal)
        or frame.f_globals.get("__name__") == "torch.utils._contextlib"
    ):
        frame, stacklevel = frame.f_back, stacklevel + 1
    warnings.warn(message, UserWarning, stacklevel=stacklevel)


def _require_calibration_examples(calib_x: torch.Tensor, calib_y: torch.Tensor) -> None:
    """Raise ``ValueError`` when ``calib_x`` and ``calib_y`` hold no example, or as
    ``_require_same_length`` and ``_require_whole_number_labels`` do."""
    _require_same_length(calib_x, calib_y, "calib_x", "calib_y")
    _require_whole_number_labels(calib_y, None, "calib_y")
    if calib_x.numel() == 0:
        raise ValueError("calib_x holds no examples; give at least one and its label.")


def _fitted_examples(logits: torch.Tensor, columns: torch.Tensor) -> torch.Tensor:
    """
    Whether the largest logit of each row exceeds that of its class column by at most
    10 times the median range (largest minus smallest logit) of the rows, on the CPU;
    True for every row when that median is 0.
    """
    logits = logits.detach().cpu().to(torch.float64)
    largest = logits.amax(dim=1)
    excess = largest - logits.gather(1, columns.cpu()[:, None])[:, 0]
    typical = (largest - logits.amin(dim=1)).median()
    return (excess <= 10 * typical) | (typical == 0)


def _best_temperature(
    logits: torch.Tensor,
    columns: torch.Tensor,
    highest: float,
    current: float,
    smoothed: bool = False,
) -> float | None:
    """
    The temperature ``T`` from ``MIN_TEMPERATURE`` to ``highest`` with the lowest
    cross-entropy between ``logits / T`` and the class ``columns``, by bisection in
    float64 on the CPU; None when every row's column has its largest logit, when the
    logits predict the columns no better than equal probabilities do, or when it is
    above ``current`` and the largest probability of the median row would be within 5%
    of an equal share. With ``smoothed``, a share 1 / (rows + 2) of each row's label is
    spread over all classes, with the logits of the row whose mean logit is the median
    one; rows whose columns all have the largest logit then have a best temperature.
    """
    logits = logits.detach().cpu().to(torch.float64)
    # Each row's largest logit is 0 from here on, which leaves its softmax as it was.
    logits = logits - logits.amax(dim=1, keepdim=True)
    labelled = logits.gather(1, columns.cpu()[:, None]).mean()
    if smoothed:
        spread = logits.mean(dim=1).median()
        labelled = labelled.lerp(spread, 1 / (len(logits) + 2))
    if not logits.mean() < labelled < 0:
        return None

    def expected(log_temperature: float) -> torch.Tensor:
        # The cross-entropy falls with a lower T where this is below ``labelled``.
        p = (logits / math.exp(log_temperature)).softmax(dim=1)
        return (p * logits).sum(dim=1).mean()

    low, high = math.log(MIN_TEMPERATURE), math.log(highest)
    for _ in range(64):
        middle = (low + high) / 2
        if expected(middle) < labelled:
            high = middle
        else:
            low = middle
    best = min(math.exp(high), highest)
    share = (logits / best).softmax(dim=1).amax(dim=1).median() * logits.shape[1]
    return best if best <= current or share >= 1.05 else None


def _fit_temperature(
    model: Equine, logits: torch.Tensor, columns: torch.Tensor, smoothed: bool = False
) -> bool:
    """Set ``model.temperature`` to the ``_best_temperature`` of the
    ``_fitted_examples``, or of all examples when more than 1% of them, and more than
    one, are not among these, with ``smoothed`` labels or not, and return True; without
    one, warn, leave it as it is and return False. Warn with the number of the other
    examples, if any."""
    logits, columns = logits.detach().cpu(), columns.cpu()
    fitted = _fitted_examples(logits, columns)
    far = len(fitted) - int(fitted.sum())
    left_out = 0 < far <= max(1, len(fitted) // 100)
    if far > 0:
        effect = (
            "are left out of the temperature's fit"
            if left_out
            else "are too many to leave out, and may decide the temperature"
        )
        _warn_at_caller(
            f"{far} of {len(fitted)} calibration examples (the first in row "
            f"{int((~fitted).nonzero()[0])}) {effect}: the "
            "model prefers another class to their label by more than 10 times the median "
            "range of its logits. Check them for far too large values."
        )
    if not left_out:
        fitted = torch.ones_like(fitted)
    dtypes = (model.temperature.dtype, torch.float32)
    highest = min(torch.finfo(dtype).max for dtype in dtypes)
    best = _best_temperature(
        logits[fitted], columns[fitted], highest, model.temperature.item(), smoothed
    )
    if best is None:
        example = f"{'other ' if left_out else ''}calibration example"
        predicts = (
            f"predicts the {example}s"
            if smoothed
            else f"classifies every {example} correctly, or predicts them"
        )
        _warn_at_caller(
            f"The temperature stays at {model.temperature.item():g}: the model "
            f"{predicts} so badly that the best temperature makes the "
            "class probabilities nearly equal, which a far too large value can cause "
            "when there are few examples. To fit one, call calibrate_temperature with "
            "more examples, not used for training."
        )
        return False
    _set_temperature(model, torch.full_like(model.temperature, best))
    return True


def _set_temperature(model: Equine, value: torch.Tensor) -> None:
    """Make ``model.temperature`` an ordinary tensor holding ``value`` on its device; a
    temperature that is a Parameter stays the same object."""
    held = model.temperature
    with torch.inference_mode(False):
        value = value.detach().to(held.device, copy=True)
        if isinstance(held, torch.nn.Parameter):
            held.data = value
        else:
            model.temperature = value


def _restart_temperature(model: Equine) -> torch.Tensor:
    """``model.init_temperature`` as ``_initial_temperature`` builds it, in
    ``_temperature_dtype`` of the dtype of ``model.temperature``."""
    dtype = _temperature_dtype(model.temperature.dtype)
    return _initial_temperature(model.init_temperature, "model.init_temperature", dtype)


def _require_support(support: Mapping[Any, Any], method: str, train_call: str) -> None:
    """
    Refuse a call to ``method`` on a model without a support.

    Parameters
    ----------
    support : Mapping
        The model's support, keyed by label.
    method : str
        The method called, named in the message.
    train_call : str
        The training call that stores a support, named in the message.

    Raises
    ------
    ValueError
        If ``support`` is empty.
    """
    if len(support) == 0:
        raise ValueError(
            f"{method} needs a support, and this model has none; call {train_call} "
            "or update_support first."
        )


def _require_class_indices(y: torch.Tensor, num_classes: int, name: str) -> None:
    """
    Refuse labels that are not class indices of a model with ``num_classes`` classes.

    Parameters
    ----------
    y : torch.Tensor
        The labels, 1-D and of whole numbers.
    num_classes : int
        The number of classes.
    name : str
        What ``y`` is, named in the message.

    Raises
    ------
    ValueError
        If a value of ``y``, converted to ``torch.long``, is negative or at least
        ``num_classes``.
    """
    classes = y.to(torch.long)
    outside = (classes < 0) | (classes >= num_classes)
    if bool(outside.any()):
        raise ValueError(
            f"{name} must be class indices from 0 to {num_classes - 1}, got "
            f"{_label_text(y[outside][0].item())}."
        )


def _label_text(label: Any) -> str:
    """``label`` as text, with an integral float shown as an integer."""
    if isinstance(label, float) and label.is_integer():
        return str(int(label))
    return str(label)


def _require_device(
    settings: dict[str, Any],
    hint: str = "",
    what: str = "Model file's settings['device']",
) -> None:
    """
    Refuse a file's ``settings["device"]`` unless this machine can build on it.

    It must name a torch device that is the CPU or an accelerator available here, with
    an index below that accelerator's device count when it has one (``cuda:7`` on a one-
    GPU machine, or ``mps:1``, is refused); ``meta`` is refused. ``hint`` is appended to
    the message for an unavailable device or index. ``what`` opens every message and
    names the value being checked (``load_checkpoint`` and
    ``_load_checkpoint_for_device`` pass "The requested device" for a caller's
    ``map_location`` or ``device``).
    """
    if "device" not in settings:
        return
    value = settings["device"]
    try:
        if not isinstance(value, str):
            raise TypeError("not a string")
        device = torch.device(value)
    except (TypeError, ValueError, RuntimeError) as err:
        raise ValueError(
            f"{what} is not a torch device name such as 'cpu', 'cuda:0' or 'mps' "
            f"({_shown(value)})."
        ) from err
    if device.type == "cpu":
        return
    if device.type == "meta":
        raise ValueError(f"{what} is 'meta', which holds no data; refusing to load.")
    try:
        is_available = getattr(torch.get_device_module(device.type), "is_available")
        available = bool(is_available())
    except Exception:  # an unknown or unregistered device type
        available = False
    if not available:
        raise ValueError(
            f"{what} ({_shown(value)}) is not available on this machine{hint}."
        )
    if device.index is not None:
        device_count = getattr(
            torch.get_device_module(device.type), "device_count", None
        )
        count = device_count() if device_count is not None else None
        if count is not None and device.index >= count:
            raise ValueError(
                f"{what} ({_shown(value)}) names device index {device.index}, but "
                f"this machine has {count} {device.type} device(s){hint}."
            )


def _int_label(label: Any) -> int | None:
    """
    ``label`` as an ``int`` if it is a whole number that ``int()`` converts exactly.

    A ``bool`` or ``str`` is refused, as is anything ``int()`` changes (``1.5``)
    or cannot convert (``inf``, ``nan``, None); returns None then.
    """
    if isinstance(label, (bool, str)):
        return None
    try:
        converted = int(label)
    except (TypeError, ValueError, OverflowError):
        return None
    return converted if converted == label else None


def _support_from_file(support: Any) -> OrderedDict[int, torch.Tensor]:
    """
    A checkpoint's ``support`` as ``{label: tensor}`` with distinct ``int`` labels.

    Each tensor holds rows of examples and has at least one dimension; every label's
    examples have the same shape. Anything else is refused with a bounded ValueError
    (see ``_int_label``).
    """
    error = ValueError(
        "Model file's support is malformed (expected a dictionary of distinct "
        "integer labels to tensors of rows that share one example shape)."
    )
    if not isinstance(support, dict):
        raise error
    converted: OrderedDict[int, torch.Tensor] = OrderedDict()
    example_shape: torch.Size | None = None
    for label, rows in support.items():
        key = _int_label(label)
        if key is None or not isinstance(rows, torch.Tensor):
            raise error
        if rows.dim() == 0 or (
            example_shape is not None and rows.shape[1:] != example_shape
        ):
            raise error
        example_shape = rows.shape[1:]
        converted[key] = rows
    return converted


def _embeds_support(
    embeddings: Any, support: Mapping[int, torch.Tensor], width: int
) -> bool:
    """
    Whether ``embeddings`` is a dictionary of the labels of ``support``, in its order,
    to finite floating-point tensors, each a row of ``width`` features for each example
    of its label.
    """
    return (
        isinstance(embeddings, dict)
        and list(embeddings) == list(support)
        and all(
            isinstance(rows, torch.Tensor)
            and rows.is_floating_point()
            and rows.shape == (len(support[label]), width)
            and bool(torch.isfinite(rows).all())
            for label, rows in embeddings.items()
        )
    )


def _support_embeddings_from_file(
    embeddings: Any, support: Mapping[int, torch.Tensor], width: int, device: str
) -> OrderedDict[int, torch.Tensor]:
    """
    A checkpoint's ``support_embeddings`` on ``device``.

    Raises
    ------
    ValueError
        If they do not fit ``support`` and ``width`` (see ``_embeds_support``), or
        ``device`` lacks the dtype of one.
    """
    if not _embeds_support(embeddings, support, width):
        raise ValueError(
            "Model file's support_embeddings are not one finite floating-point row of "
            f"{width} features for each example of its support, under the support's "
            "labels in their order; " + _FILE_REPAIR
        )
    _require_supported_dtypes(list(embeddings.values()), torch.device(device))
    return OrderedDict((label, embeddings[label].to(device)) for label in support)


def _embed_first_examples(
    embedding: torch.nn.Module,
    support: Mapping[int, torch.Tensor],
    device: str,
    refusal: Callable[[int, Exception], Exception],
) -> list[torch.Tensor]:
    """
    ``embedding`` of the first example of each class of ``support`` on ``device``, in
    eval mode and without autograd; every submodule's mode is restored (see
    ``_eval_mode``). An exception raised on the example of class ``label``, or for an
    output that is not one row for it (see ``_embed``), is replaced by
    ``refusal(label, exception)``, raised from it.
    """
    embedded = []
    with _eval_mode(embedding), torch.no_grad():
        for label, rows in support.items():
            try:
                x = _input_to_model(rows[:1], embedding, device)
                embedded.append(_embed(embedding, x, {}, "support_x"))
            except Exception as err:
                raise refusal(label, err) from err
    return embedded


def _require_embedded_support(
    embedding: torch.nn.Module,
    support: Mapping[int, torch.Tensor],
    device: str,
    update_support: str,
) -> None:
    """Refuse to save a model whose ``embedding`` raises on the first example of a
    class of its ``support`` or does not output one row for it (see
    ``_embed_first_examples``), naming the class and ``update_support`` as the
    repair."""
    _embed_first_examples(
        embedding,
        support,
        device,
        lambda label, err: _model_file._cannot_save(
            "the embedding model",
            f"raised on the first example of class {label} of the support "
            f"({_truncate(_describe_error(err), 200)}); save once it embeds the "
            f"support, refitting a support it cannot read with {update_support}",
        ),
    )


def _require_stored_support(support: Any, update_support: str) -> None:
    """Refuse to save a checkpoint whose ``support`` ``_support_from_file`` refuses (a
    class whose examples have another shape than the first class's), naming that
    class and ``update_support`` as the repair."""
    try:
        _support_from_file(support)
    except ValueError as err:
        labels = iter(support)
        first = next(labels)
        shape = support[first].shape[1:]
        label = next(k for k in labels if support[k].shape[1:] != shape)
        raise _model_file._cannot_save(
            f"class {label} of the support",
            f"holds examples of another shape than class {first}'s; refit it with "
            f"{update_support}",
        ) from err


_TEMPERATURE_REPAIR = (
    f"assign a temperature of at least {MIN_TEMPERATURE}, such as "
    "model.temperature = torch.ones(1, device=model.device)"
)


def _checked_temperature(
    checkpoint: Mapping[str, Any], use: str | None = None
) -> torch.Tensor:
    """
    A checkpoint's ``temperature``, cast to ``_temperature_dtype`` of its dtype: a
    floating-point tensor of shape (1,) holding a finite value above 0, with a
    ``settings["init_temperature"]`` that, when it is a number, is finite and above
    0. A missing temperature or any other value is refused with a ValueError whose
    repair is for a model file, or, with ``use`` (such as ``"save"`` or
    ``"predict"``), for the model ``use`` is called on.
    """
    value = checkpoint.get("temperature")
    settings = checkpoint.get("settings")
    initial = settings.get("init_temperature") if isinstance(settings, dict) else 1.0
    number = _finite_float(initial) if type(initial) in (int, float) else 1.0
    rule, repair = None, _TEMPERATURE_REPAIR
    if isinstance(value, torch.Tensor):
        held = f"a tensor of dtype {str(value.dtype).removeprefix('torch.')}"
        if not (value.is_floating_point() and value.shape == (1,)):
            held += f" and shape {tuple(value.shape)}"
        elif not 0 < value.item() < math.inf:
            held += f" holding {value.item()}"
        elif number is None or number <= 0:
            shown = repr(initial) if isinstance(initial, float) else "an int"
            rule = (
                f"init_temperature must be a finite number above 0, but it is {shown}"
            )
            repair = (
                "build the model with an init_temperature of at least "
                f"{MIN_TEMPERATURE}"
            )
        else:
            return value.to(_temperature_dtype(value.dtype))
    else:
        held = _shown(value) if "temperature" in checkpoint else "missing"
    rule = rule or (
        "temperature must be a floating-point tensor of shape (1,) holding a finite "
        f"value above 0, but it is {held}"
    )
    if use:
        raise ValueError(f"Cannot {use}: the model's {rule}; {repair}, then {use}.")
    raise ValueError(f"Model file's {rule}; {_model_file._FILE_CHANGED}")


def _divided_by_temperature(
    values: torch.Tensor, temperature: torch.Tensor, use: str
) -> torch.Tensor:
    """``values / temperature`` for ``use``. A temperature ``_checked_temperature``
    refuses, and a quotient that is NaN or infinite where ``values`` is finite, are
    refused with a ValueError naming the repair."""
    if not (
        isinstance(temperature, torch.Tensor)
        and temperature.is_floating_point()
        and temperature.shape == (1,)
    ):
        _checked_temperature({"temperature": temperature}, use)
    quotient = values / temperature
    # Finite only when every quotient is finite and 0 < temperature < inf.
    if not bool(torch.isfinite(quotient.sum() + temperature.log())):
        _checked_temperature({"temperature": temperature}, use)
        if bool((torch.isfinite(values) & ~torch.isfinite(quotient)).any()):
            raise ValueError(
                f"Cannot {use}: dividing by the model's temperature "
                f"({temperature.item()}) overflows {quotient.dtype}; "
                f"{_TEMPERATURE_REPAIR}, then {use}."
            )
    return quotient


def _initial_temperature(
    value: object, name: str = "init_temperature", dtype: torch.dtype | None = None
) -> torch.Tensor:
    """``value`` as the (1,) CPU temperature a model starts from, in
    ``_temperature_dtype`` of the default dtype, then cast to ``dtype`` if given. A
    value that is not a float (an int or a bool is refused) of at least
    ``MIN_TEMPERATURE`` that the last of these dtypes holds as a finite value is
    refused with a ValueError that calls it ``name``."""
    default = _temperature_dtype(torch.get_default_dtype())
    dtype = dtype or default
    if isinstance(value, float) and value >= MIN_TEMPERATURE:
        built = torch.tensor([value], dtype=default, device="cpu").to(dtype)
        if math.isfinite(built.item()):
            return built
    raise ValueError(
        f"{name} must be a float from {MIN_TEMPERATURE} to the largest finite value "
        f"of {dtype}, not an int or a bool, such as 1.0, which leaves the outputs "
        f"unscaled; got {_truncate(repr(value), 80)}."
    )


def _constructor_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """``settings`` with an ``init_temperature`` that ``_initial_temperature``
    refuses replaced by 1.0."""
    try:
        _initial_temperature(settings.get("init_temperature", 1.0))
    except ValueError:
        return {**settings, "init_temperature": 1.0}
    return settings


def _finite_float(value: Any) -> float | None:
    """
    ``value`` as a finite ``float`` if it is exactly an ``int`` or ``float``.

    Returns None for anything else, including an ``int`` too large for a
    ``float`` and an infinite or NaN ``float``. A ``bool`` is refused.
    """
    if type(value) not in (int, float):
        return None
    try:
        converted = float(value)
    except OverflowError:
        return None
    return converted if math.isfinite(converted) else None


def _require_epsilon(value: Any, what: str, repair: str) -> float:
    """``value`` as a ``float`` if it is 0, or a number that float32 holds as a finite
    value above 0, given as a real number or a tensor of one (a ``bool`` is refused);
    else ``ValueError`` naming ``what`` and the value, then ``repair``."""
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        value = value.item()
    if isinstance(value, numbers.Real) and type(value) not in (bool, int):
        with contextlib.suppress(OverflowError):
            value = float(value)
    number = _finite_float(value)
    if number is not None and (
        number == 0
        or 0 < float(torch.tensor(number, dtype=torch.float32, device="cpu")) < math.inf
    ):
        return number
    as_float = isinstance(value, float) or number is not None
    raise ValueError(
        f"{what} must be 0, or a number that float32 holds as a finite value above "
        f"0, such as 1e-5; got {repr(float(value)) if as_float else _shown(value)}; "
        f"{repair}"
    )


def _kde_from_state(state: Any) -> gaussian_kde:
    """Rebuild one outlier-score KDE from the state that ``save`` writes."""
    if not (isinstance(state, dict) and set(state) == {"dataset", "bw_factor"}):
        raise ValueError(
            "Model file's outlier_kde is malformed (each entry must be a dictionary "
            "with exactly 'dataset' and 'bw_factor')."
        )
    dataset, bw_factor = state["dataset"], state["bw_factor"]
    if not (
        isinstance(dataset, torch.Tensor)
        and (dataset.dim() == 1 or (dataset.dim() == 2 and dataset.shape[0] == 1))
    ):
        raise ValueError(
            "Model file's outlier_kde is malformed ('dataset' must be a 1-D or "
            "(1, n) tensor)."
        )
    bandwidth = _finite_float(bw_factor)
    if bandwidth is None or bandwidth <= 0:
        raise ValueError(
            "Model file's outlier_kde is malformed ('bw_factor' must be a positive "
            f"finite number; got {_shown(bw_factor)})."
        )
    try:
        kde = gaussian_kde(dataset.detach().cpu().numpy(), bw_method=bandwidth)
    except Exception as err:  # e.g. too few points for a covariance
        raise ValueError(
            "Model file's outlier_kde could not be rebuilt "
            f"({_truncate(_describe_error(err), 200)})."
        ) from err
    # scipy's covariance_factor() returns the bandwidth, here from a picklable object.
    kde.covariance_factor = functools.partial(float, bandwidth)
    return kde


def _outlier_kde_from_file(value: Any) -> OrderedDict[int, gaussian_kde]:
    """
    A checkpoint's ``outlier_kde`` as ``{label: gaussian_kde}`` with distinct labels.

    Each KDE is stored as ``{"dataset": tensor, "bw_factor": number}`` (see
    ``_kde_from_state``).
    """
    if not isinstance(value, dict):
        raise ValueError(
            "Model file's outlier_kde is malformed (expected a dictionary of labels "
            "to KDE states)."
        )
    kdes: OrderedDict[int, gaussian_kde] = OrderedDict()
    for label, state in value.items():
        key = _int_label(label)
        if key is None:
            raise ValueError(
                "Model file's outlier_kde is malformed (its labels must be distinct "
                "integers)."
            )
        kdes[key] = _kde_from_state(state)
    return kdes


def _require_names(value: Any, what: str) -> None:
    """Refuse ``feature_names`` / ``label_names`` that are not None or a list of str."""
    if value is None or (
        isinstance(value, list) and all(isinstance(name, str) for name in value)
    ):
        return
    raise ValueError(f"{what} must be None or a list of strings; got {_shown(value)}.")


def _require_init_arguments(
    embedding_model: object,
    init_temperature: object,
    device: object,
    feature_names: object,
    label_names: object,
) -> None:
    """
    Refuse the constructor arguments that ``EquineGP`` and ``EquineProtonet`` share.

    Raises
    ------
    ValueError
        If ``embedding_model`` is not a ``torch.nn.Module``; ``init_temperature``
        is not a float (an int or a bool is refused) of at least ``MIN_TEMPERATURE``
        that float32 (float64 under a float64 default dtype) holds as a finite value
        (see ``_initial_temperature``); ``device`` is not the name of a device this
        machine has (see ``_require_device``); or ``feature_names`` or
        ``label_names`` is not None or a list of strings.
    """
    _require_instance(
        embedding_model, torch.nn.Module, "embedding_model", _MODULE_EXAMPLE
    )
    _initial_temperature(init_temperature)
    _require_device({"device": device}, what="device")
    _require_names(feature_names, "feature_names")
    _require_names(label_names, "label_names")


def _checked_settings(cls: type, settings: Any, base: type) -> dict[str, Any]:
    """
    Return a copy of a file's ``settings`` once ``cls`` (``base`` or a subclass of
    it) is known to accept them.

    The settings are passed as ``cls(embedding, **_constructor_settings(settings))``.
    Keys must be strings naming a parameter of ``cls.__init__`` (other than
    ``self`` and ``embedding_model``); a constructor taking ``**kwargs``
    accepts any string key. Keys that ``base.__init__`` takes and a subclass's
    ``__init__`` does not are refused with a message naming them. The plain values
    common to the model classes are type-checked here (an ``int`` temperature
    becomes a ``float``), and so is
    ``ood_distance``, which must be one of ``_OOD_DISTANCES``; sizes,
    ``cov_type``, ``cov_reg_type`` and ``device`` are checked by the caller.
    """
    if not (isinstance(settings, dict) and all(isinstance(k, str) for k in settings)):
        raise ValueError(
            "Model file's settings are malformed (expected a dictionary with "
            "string keys)."
        )
    parameters = inspect.signature(cls.__init__).parameters
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        accepted = set(parameters) - {"self", "embedding_model"}
        unknown = sorted(k for k in settings if k not in accepted)
        inherited = set(inspect.signature(base.__init__).parameters) - {
            "self",
            "embedding_model",
        }
        if unknown and cls is not base and set(unknown) <= inherited:
            missing = ", ".join(map(repr, unknown))
            raise ValueError(
                f"{cls.__name__}.__init__ does not take {missing}, which the model "
                f"file's settings hold and {base.__name__}.__init__ "
                f"takes; add each to {cls.__name__}.__init__ and pass it on to "
                f"{base.__name__}.__init__."
            )
        if unknown:
            examples = ", ".join(_truncate(repr(k), 80) for k in unknown[:3])
            raise ValueError(
                f"Model file's settings contain {len(unknown)} key(s) that "
                f"{cls.__name__} does not accept, e.g. {examples}; load the file with "
                "the EQUINE version that wrote it, or save the model again from the "
                "code that built it."
            )
    checked = dict(settings)
    if "init_temperature" in checked:
        temperature = checked["init_temperature"]
        if type(temperature) not in (int, float):
            raise ValueError(
                "Model file's settings['init_temperature'] must be a number; got "
                f"{_shown(temperature)}."
            )
        try:
            checked["init_temperature"] = float(temperature)
        except OverflowError as err:
            raise ValueError(
                "Model file's settings['init_temperature'] is an int too large for "
                "a float."
            ) from err
    for key in ("relative_mahal", "use_temperature"):
        if key in checked and type(checked[key]) is not bool:
            raise ValueError(
                f"Model file's settings[{key!r}] must be True or False; got "
                f"{_shown(checked[key])}."
            )
    if "ood_distance" in checked:
        ood_distance = checked["ood_distance"]
        if not (isinstance(ood_distance, str) and ood_distance in _OOD_DISTANCES):
            raise ValueError(
                "Model file's settings['ood_distance'] must be one of "
                f"{list(_OOD_DISTANCES)}; got {_shown(ood_distance)}."
            )
    for key in ("feature_names", "label_names"):
        if key in checked:
            _require_names(checked[key], f"Model file's settings[{key!r}]")
    return checked


def _off_meta_tensors(module: torch.nn.Module) -> list[str]:
    """Names of the parameters and buffers a meta-device build left off the meta device."""
    owned = itertools.chain(module.named_parameters(), module.named_buffers())
    return [name for name, tensor in owned if not tensor.is_meta]


def _submodule_layout(module: torch.nn.Module) -> list[tuple[str, str, str, str]]:
    """
    Name, class (module and qualified name) and hyper-parameters of every
    submodule of ``module``.

    A class is identified by its module and qualified name. A class created anew for
    each instance (as torch's parametrizations do) or defined again by re-running its
    definition matches. Hyper-parameters come from ``extra_repr`` for torch's and
    EQUINE's own layers only. For a user-defined module only its class is compared (its
    children are listed separately).
    """
    own = ("torch.", "equine.")
    return [
        (
            name,
            type(sub).__module__,
            type(sub).__qualname__,
            sub.extra_repr() if type(sub).__module__.startswith(own) else "",
        )
        for name, sub in module.named_modules()
    ]


def _submodule_difference(
    rebuilt: torch.nn.Module, live: torch.nn.Module
) -> str | None:
    """Where ``live``'s submodules differ from those its recipe rebuilds, if anywhere."""

    def describe(
        entry: tuple[str, str, str, str] | None,
        other: tuple[str, str, str, str] | None,
    ) -> str:
        if entry is None:
            return "nothing"
        _, module, qualname, hyper = entry
        shown = qualname.rpartition(".")[2]
        # Two classes with the same name are told apart by where they are defined.
        if other is not None and other[2].rpartition(".")[2] == shown:
            if other[1] != module:
                shown = f"{module}.{qualname}"
            elif other[2] != qualname:
                shown = qualname
        return _truncate(f"{shown}({hyper})", 100)

    expected, actual = _submodule_layout(rebuilt), _submodule_layout(live)
    for want, have in itertools.zip_longest(expected, actual):
        if want != have:
            name = (have or want)[0]
            return (
                f"its submodules differ from those its recipe builds (at "
                f"{_truncate(repr(name), 80)}: {describe(have, want)} in the model, "
                f"{describe(want, have)} from the recipe); every architectural choice "
                "must be a constructor argument, not set after construction"
            )
    return None


def _recipe_problem(
    recipe: Any,
    state_dict: Mapping[str, Any],
    live: torch.nn.Module | None = None,
) -> str | None:
    """
    Why ``recipe`` cannot be trusted to rebuild a module holding ``state_dict``.

    Returns None when it can. The recipe is built on the meta device (no memory) and
    checked before anything is allocated: the constructor must leave every tensor on the
    meta device, ``state_dict()`` (including ``get_extra_state``) must run there,
    and the stored weights must match it in names, shapes and dtype kinds, with
    integer and bool values its dtypes hold (see ``_state_dict_mismatch`` and
    ``_dtype_kind_mismatch``). With ``live``, the module being saved, its submodules
    must also match the rebuild. The rebuild is in eval mode, as the weights are,
    unless its ``eval()`` raises. A recipe that cannot be built at all raises
    ``build_from_recipe``'s ValueError.
    """
    with torch.device("meta"):
        skeleton = build_from_recipe(recipe)
    off_meta = _off_meta_tensors(skeleton)
    if off_meta:
        return (
            f"its constructor allocated {len(off_meta)} tensor(s) off the meta "
            f"device, e.g. {_truncate(repr(off_meta[0]), 80)}, so its size cannot be "
            "checked before it is built"
        )
    with contextlib.suppress(Exception):
        skeleton.eval()
    try:
        expected = skeleton.state_dict(keep_vars=True)
    except Exception as err:
        return (
            "its state_dict()/get_extra_state could not run on the meta device "
            f"({_truncate(_describe_error(err), 300)})"
        )
    if live is not None:
        difference = _submodule_difference(skeleton, live)
        if difference is not None:
            return difference
    mismatch = _state_dict_mismatch(expected, state_dict) or _dtype_kind_mismatch(
        expected, state_dict
    )
    if mismatch is not None:
        return f"the recipe does not match the weights ({mismatch})"
    return None


def _require_rebuildable(
    embedding: torch.nn.Module, recipe: dict[str, Any], state_dict: Mapping[str, Any]
) -> None:
    """
    Refuse to save an embedding that the loader could not rebuild from its recipe.

    Runs the loader's ``_recipe_problem`` check, and also compares the rebuild's
    submodules with the live module. Extra state (``get_extra_state``) holding anything
    but plain values and tensors (not quantized, without Python attributes) is refused
    too.
    """
    extra_state = {k: v for k, v in state_dict.items() if _is_extra_state_key(k)}
    try:
        _check_plain(
            extra_state, allow_tensors=True, what="Extra state", for_constructor=False
        )
    except TypeError as err:
        raise ValueError(
            f"Cannot save the embedding model ({type(embedding).__name__}): {err}"
        ) from err
    try:
        problem = _recipe_problem(recipe, state_dict, live=embedding)
    except ValueError as err:
        problem = f"building it on the meta device failed ({_truncate(str(err), 300)})"
    if problem is not None:
        raise ValueError(
            f"Cannot save: the embedding model ({type(embedding).__name__}, registered "
            f"as {recipe['builder']!r}) cannot be rebuilt from its recipe: {problem}. "
            "It may have been modified after construction, or its constructor may not "
            "run on the meta device; see the constructor requirements in the "
            "equine.embedding_architecture docstring."
        )


def _embedding_checkpoint(embedding: torch.nn.Module) -> dict[str, Any]:
    """
    The checkpoint entries describing an embedding model: its recipe and its
    ``state_dict``, after checking that the recipe rebuilds the same module
    (see ``_require_rebuildable``), and, when it has floating buffers outside its
    ``state_dict`` of dtypes a model file stores, ``embedding_buffer_dtypes``: the
    name of each such buffer and of its dtype.
    """
    recipe = embedding_recipe(embedding)
    if recipe is None:
        raise ValueError(
            f"Cannot save: the embedding model ({type(embedding).__name__}) is not a "
            "registered architecture, so it has no recipe to store. Register it with "
            "@equine.embedding_architecture('yourproject.name') and construct it "
            "with plain-valued arguments."
        )
    state_dict = embedding.state_dict()
    _require_rebuildable(embedding, recipe, state_dict)
    entries = {"embedding_recipe": recipe, "embedding_state_dict": state_dict}
    if dtypes := {
        name: str(buffer.dtype).removeprefix("torch.")
        for name, buffer in embedding.named_buffers(remove_duplicate=False)
        if name not in state_dict and buffer.dtype in _FLOATING_DTYPES.values()
    }:
        entries["embedding_buffer_dtypes"] = dtypes
    return entries


def _adopt_buffer_dtypes(
    module: torch.nn.Module, model_save: Mapping[str, Any], device: str
) -> None:
    """
    Give each floating buffer of ``module`` outside ``embedding_state_dict`` that
    ``embedding_buffer_dtypes`` names the dtype recorded there, on the CPU. Refuses
    an ``embedding_buffer_dtypes`` that is not a dict from strings to names in
    ``_FLOATING_DTYPES``, and such a buffer in a dtype ``device`` lacks (see
    ``_require_supported_dtypes``), with a ValueError.
    """
    recorded = model_save.get("embedding_buffer_dtypes", {})
    if not isinstance(recorded, dict) or any(
        type(k) is not str or type(v) is not str or v not in _FLOATING_DTYPES
        for k, v in recorded.items()
    ):
        raise ValueError(
            "Model file's embedding_buffer_dtypes is malformed (expected a dict from "
            f"buffer names to {', '.join(sorted(_FLOATING_DTYPES))}); {_FILE_REPAIR}"
        )
    persistent = model_save.get("embedding_state_dict") or {}
    for name, buffer in module.named_buffers(remove_duplicate=False):
        if name in recorded and name not in persistent and buffer.is_floating_point():
            buffer.data = buffer.data.to("cpu").to(_FLOATING_DTYPES[recorded[name]])
            what = f"the non-persistent embedding buffer {name!r} as {{}}"
            _require_supported_dtypes([buffer], torch.device(device), what)


def _load_embedding_weights(
    module: torch.nn.Module, state_dict: Mapping[str, Any]
) -> None:
    """Put ``module`` in eval mode, the mode the file's weights were saved in, then
    ``load_state_dict``, with any failure reported as a bounded ValueError."""
    try:
        module.eval()
        module.load_state_dict(state_dict)
    except Exception as err:
        raise ValueError(
            "Could not load the embedding weights stored in the file: "
            f"{_truncate(_message_or_type(err))}"
        ) from err


@contextlib.contextmanager
def _restored_on_failure(module: Any) -> Iterator[None]:
    """
    When the body raises, give each parameter and buffer of ``module``, if a
    ``torch.nn.Module``, back to its submodule with its device, dtype, values and
    (a leaf's) ``.grad``, and each submodule its mode (see ``_restore_modes``);
    set_extra_state's writes stay.
    """
    if not isinstance(module, torch.nn.Module):
        yield
        return
    kept = [
        (sub, name, tensor, tensor.grad if tensor.is_leaf else None)
        for sub in module.modules()
        for store in (sub._parameters, sub._buffers)
        for name, tensor in store.items()
        if tensor is not None
    ]
    values = [(t, t.data.clone()) for entry in kept for t in entry[2:] if t is not None]
    modes = {m: m.training for m in module.modules()}
    try:
        yield
    except BaseException:
        try:
            _restore_modes(modes)
        finally:
            for t, data in values:
                t.data = data
            for sub, name, tensor, grad in kept:
                if tensor.is_leaf:
                    tensor.grad = grad
                setattr(sub, name, tensor)
        raise


def _frozen_parameters(model: Equine, embedding: torch.nn.Module) -> list[str]:
    """
    The names of the parameters without ``requires_grad``, as a model loaded with
    ``embedding`` as its embedding model names them.
    """
    held = ("embedding_model.", "model.embedding_model.", "model.feature_extractor.")
    named = [(f"embedding_model.{name}", p) for name, p in embedding.named_parameters()]
    named += [
        (name, p) for name, p in model.named_parameters() if not name.startswith(held)
    ]
    return [name for name, p in named if not p.requires_grad]


def _freeze_as_saved(model: torch.nn.Module, model_save: Mapping[str, Any]) -> None:
    """
    Set ``requires_grad`` of each parameter of ``model`` to False if the file's
    ``frozen`` names it, else True. A file without ``frozen`` leaves them as they are;
    one that is not a list of parameter names raises a ValueError and changes nothing.
    """
    frozen = model_save.get("frozen")
    if frozen is None:
        return
    parameters = dict(model.named_parameters())
    if not isinstance(frozen, list) or any(
        type(name) is not str or name not in parameters for name in frozen
    ):
        raise ValueError(
            "Model file's frozen is not a list of names of the model's parameters; "
            + _FILE_REPAIR
        )
    for name, parameter in parameters.items():
        parameter.requires_grad_(name not in frozen)


def _rebuild_embedding(
    model_save: dict[str, Any], embedding_model: torch.nn.Module | None
) -> torch.nn.Module:
    """
    Reconstitute an embedding model from a checkpoint: a caller-supplied
    module (the file's stored dtypes and weights loaded into it), else the
    file's recipe rebuilt through the registry.
    """
    _require_instance(
        embedding_model,
        (torch.nn.Module, type(None)),
        "embedding_model",
        f"{_MODULE_EXAMPLE} of the file's architecture, or None",
    )
    state_dict = model_save.get("embedding_state_dict")
    if state_dict is not None:
        _require_weights_dict(
            state_dict, "embedding_state_dict", allow_extra_state=True
        )

    if embedding_model is not None:
        if state_dict is None:
            raise ValueError(
                "Model file contains no embedding weights to load into the "
                "supplied embedding_model (no embedding_state_dict)."
            )
        embedding_model.eval()
        owned = embedding_model.state_dict(keep_vars=True)
        mismatch = _state_dict_mismatch(owned, state_dict) or _dtype_kind_mismatch(
            owned, state_dict
        )
        if mismatch is not None:
            raise ValueError(
                f"The supplied embedding_model ({type(embedding_model).__name__}) does "
                f"not match the weights stored in the file ({mismatch}); pass a module "
                "of the architecture the file was saved with."
            )
        # Converted on the CPU; the model's constructor then moves the module to the
        # model's device.
        embedding_model.to("cpu")
        _adopt_stored_dtypes(embedding_model, state_dict, "embedding_state_dict")
        _load_embedding_weights(embedding_model, state_dict)
        return embedding_model

    if "embedding_recipe" in model_save:
        recipe = model_save["embedding_recipe"]
        # Checked on the meta device against the file's weights first.
        problem = _recipe_problem(recipe, state_dict or {})
        if problem is not None:
            raise ValueError(
                f"Refusing to build the embedding recipe {recipe.get('builder')!r} "
                f"stored in the file: {problem}. Load the file with embedding_model= "
                "a module whose parameters and buffers match its embedding weights in "
                "names, shapes and dtypes, or save the model again from the code that "
                "built it."
            )
        embedding = build_from_recipe(recipe)
        _adopt_stored_dtypes(
            embedding, state_dict or {}, "embedding_state_dict", device="cpu"
        )
        _load_embedding_weights(embedding, state_dict or {})
        return embedding

    raise ValueError("Model file contains no embedding model (no recipe).")


def _metric_inputs(y_hat: torch.Tensor, y_test: torch.Tensor) -> int:
    """
    The number of classes of ``y_hat``, once ``y_hat`` and ``y_test`` are known to
    be finite class scores and class indices of one example per row, and not empty;
    otherwise a ValueError, as ``expected_calibration_error`` documents.
    """
    _require_same_length(y_hat, y_test, "y_hat", "y_test")
    if len(y_test) == 0:
        raise ValueError("y_hat and y_test are empty; pass at least one example.")
    if y_hat.dim() != 2 or not y_hat.is_floating_point():
        raise ValueError(
            "y_hat must be a floating-point tensor of shape (examples, classes), one "
            f"row of class probabilities per example; got {y_hat.dtype} of shape "
            f"{tuple(y_hat.shape)}."
        )
    if not bool(torch.isfinite(y_hat).all()):
        raise ValueError(
            "y_hat holds NaN or infinite values; pass the finite class probabilities "
            "of each example."
        )
    _require_whole_number_labels(y_test, None, "y_test")
    _require_class_indices(y_test, y_hat.shape[1], "y_test")
    return y_hat.shape[1]


@icontract.ensure(lambda result: result >= 0.0)
@beartype
def brier_score(y_hat: torch.Tensor, y_test: torch.Tensor) -> float:
    """
    Compute the Brier score for a multiclass problem:
    $$ \\frac{1}{N} \\sum_{i=1}^{N} \\sum_{j=1}^{M} (f_{ij} - o_{ij})^2 , $$
    where $f_{ij}$ is the predicted probability of class $j$ for inference sample $i$
    and $o_{ij}$ is the one-hot encoded ground truth label.

    Parameters
    ----------
    y_hat : torch.Tensor
        Probabilities for each class.
    y_test : torch.Tensor
        Integer argument class labels (ground truth), moved to ``y_hat``'s device.

    Returns
    -------
    float
        Brier score.

    Raises
    ------
    ValueError
        If ``y_hat`` is not a floating-point tensor of shape (examples, classes)
        holding values from 0 to 1, or ``y_test`` is not 1-D, not whole numbers,
        not class indices of ``y_hat``'s columns, or not one label per row of
        ``y_hat``, or both are empty.
    """
    num_classes = _metric_inputs(y_hat, y_test)
    if not bool(((y_hat >= 0) & (y_hat <= 1)).all()):
        raise ValueError(
            "y_hat must hold class probabilities from 0 to 1; it holds a value "
            "outside that range."
        )
    one_hot_y_test = torch.nn.functional.one_hot(
        y_test.long().to(y_hat.device), num_classes=num_classes
    )
    wide = y_hat.to(torch.promote_types(y_hat.dtype, torch.float32))
    bs = torch.mean(torch.sum((wide - one_hot_y_test) ** 2, dim=1)).item()
    return bs


@beartype
def brier_skill_score(y_hat: torch.Tensor, y_test: torch.Tensor) -> float:
    """
    Compute the Brier skill score as compared to randomly guessing.

    Parameters
    ----------
    y_hat : torch.Tensor
        Probabilities for each class.
    y_test : torch.Tensor
        Integer argument class labels (ground truth), moved to ``y_hat``'s device.

    Returns
    -------
    float
        Brier skill score.

    Raises
    ------
    ValueError
        As ``brier_score`` raises it, and if ``y_hat`` holds one class.
    """
    num_classes = _metric_inputs(y_hat, y_test)
    if num_classes < 2:
        raise ValueError(
            "brier_skill_score compares y_hat with a random guess, which scores 0 "
            "with one class; pass the probabilities of 2 classes or more."
        )
    random_guess = torch.full_like(y_hat, 1.0 / num_classes)
    bs0 = brier_score(random_guess, y_test)
    bs1 = brier_score(y_hat, y_test)
    bss = 1.0 - bs1 / bs0
    return bss


@icontract.ensure(lambda result: (0.0 <= result) and (result <= 1.0))
@beartype
def expected_calibration_error(y_hat: torch.Tensor, y_test: torch.Tensor) -> float:
    """
    Compute the expected calibration error (ECE) for a multiclass problem.

    Parameters
    ----------
    y_hat : torch.Tensor
        Probabilities for each class, or scores such as logits: when a value lies
        outside [0, 1], each row of ``y_hat`` is passed through a softmax first.
    y_test : torch.Tensor
        Class label indices (ground truth), moved to ``y_hat``'s device.

    Returns
    -------
    float
        Expected calibration error.

    Raises
    ------
    ValueError
        If ``y_hat`` is not a floating-point tensor of shape (examples, classes) or
        holds a NaN or infinite value, or ``y_test`` is not 1-D, not whole numbers,
        not class indices of ``y_hat``'s columns, or not one label per row of
        ``y_hat``, or both are empty.
    """
    num_classes = _metric_inputs(y_hat, y_test)
    metric = MulticlassCalibrationError(num_classes=num_classes, n_bins=25, norm="l1")
    ece = metric.to(y_hat.device)(y_hat, y_test.long().to(y_hat.device)).item()
    return ece


def _rows_from_sort(
    y: torch.Tensor, labels: list[Any]
) -> Iterator[torch.Tensor | None]:
    """
    Yield, for each of ``labels`` in order, the rows of ``y`` whose value equals the
    label exactly, in ascending order, or None. Above 16 labels and for a 1-D ``y``,
    a label that equals a value of ``y`` (a 0-d CPU tensor by its ``item()``) takes
    that value's rows from one stable argsort of ``y``; every other label gives None.
    """
    groups: dict[Any, torch.Tensor] = {}
    if len(labels) > 16 and y.dim() == 1:
        order = torch.argsort(y, stable=True)
        values, counts = torch.unique_consecutive(y[order], return_counts=True)
        groups = dict(zip(values.tolist(), torch.split(order, counts.tolist())))
    for label in labels:
        key = label
        if isinstance(label, torch.Tensor) and label.dim() == 0 and label.is_cpu:
            key = label.item()
        yield groups.get(key) if isinstance(key, (int, float)) else None


def _label_in_dtype(label: Any, dtype: torch.dtype) -> torch.Tensor | None:
    """
    ``label`` (a number, or a tensor or numpy scalar whose ``item()`` is one) as a
    0-d CPU tensor of ``dtype``, or None when ``dtype`` does not hold it exactly.
    """
    try:
        value = label.item() if hasattr(label, "item") else label
        held = torch.tensor(value, dtype=dtype, device="cpu")
        return held if held.item() == value else None
    except (TypeError, ValueError, RuntimeError, OverflowError):
        return None


def _label_mask(y: torch.Tensor, label: Any) -> torch.Tensor:
    """The rows of ``y`` whose value equals ``label`` exactly, as a bool mask."""
    held = _label_in_dtype(label, y.dtype)
    return torch.zeros_like(y, dtype=torch.bool) if held is None else y == held


def _unheld_label_hint(y: torch.Tensor, label: Any) -> str:
    """
    " The dtype <dtype> holds no <label>; pass int64 labels." when int64 holds
    ``label`` and ``y``'s dtype does not; otherwise "".
    """
    if (
        _label_in_dtype(label, y.dtype) is not None
        or _label_in_dtype(label, torch.int64) is None
    ):
        return ""
    dtype = str(y.dtype).removeprefix("torch.")
    return f" The dtype {dtype} holds no {_label_text(label)}; pass int64 labels."


def _indices_by_label(y: torch.Tensor, labels: list[Any]) -> Iterator[torch.Tensor]:
    """
    Yield, for each of ``labels`` in order, the rows of ``y`` whose value equals the
    label exactly: the rows ``_rows_from_sort`` gives, or ``_label_mask``'s where it
    gives None.
    """
    for label, rows in zip(labels, _rows_from_sort(y, labels)):
        yield torch.argwhere(_label_mask(y, label)).flatten() if rows is None else rows


@icontract.require(
    lambda train_y, selected_labels: len(selected_labels) <= len(train_y)
)
@beartype
def _get_shuffle_idxs_by_class(
    train_y: torch.Tensor, selected_labels: list
) -> dict[Any, torch.Tensor]:
    """
    Internal helper function to randomly select indices of example classes for a given
    set of labels.

    Parameters
    ----------
    train_y : torch.Tensor
        Label data.
    selected_labels : list
        list of unique labels found in the label data.

    Returns
    -------
    dict[Any, torch.Tensor]
        Tensor of indices corresponding to each label.

    Raises
    ------
    ValueError
        If a label in ``selected_labels`` has no examples in ``train_y``.
    """
    shuffled_idxs_by_class = OrderedDict()
    for label, label_idxs in zip(
        selected_labels, _indices_by_label(train_y, selected_labels)
    ):
        if label_idxs.shape[0] == 0:
            raise ValueError(f"Class {label} has no examples.")
        shuffled_idxs_by_class[label] = label_idxs[
            torch.randperm(label_idxs.shape[0], device="cpu")
        ]

    return shuffled_idxs_by_class


@beartype
def generate_support(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    support_size: int,
    selected_labels: list[Any],
    shuffled_indexes: dict[Any, torch.Tensor] | None = None,
) -> OrderedDict[int, torch.Tensor]:
    """
    Randomly select `support_size` examples of each class in `selected_labels` from the examples in
    `train_x` with corresponding labels in `train_y` and return them as a dictionary.

    Parameters
    ----------
    train_x : torch.Tensor
        Input training data.
    train_y : torch.Tensor
        Corresponding classification labels.
    support_size : int
        Number of support examples for each class.
    selected_labels : list
        Selected class labels to generate examples from.
    shuffled_indexes: dict[Any, torch.Tensor] | None, optional
        Simply use the precomputed indexes if they are available

    Returns
    -------
    OrderedDict[int, torch.Tensor]
        Ordered dictionary of class labels with corresponding support examples.

    Raises
    ------
    ValueError
        If ``support_size`` is not a positive integer; ``selected_labels`` is
        empty or holds a label more than once; ``train_y`` is not 1-D or, as a
        floating-point tensor, holds a value that is not a whole number;
        ``train_x`` has no row dimension, or ``train_x`` and ``train_y`` hold
        different numbers of rows; ``train_y`` is on another device than
        ``train_x`` and not on the CPU; a selected
        class has fewer than ``support_size`` examples in ``train_y``;
        ``shuffled_indexes`` does not hold exactly one entry per label in
        ``selected_labels``; an entry is not a 1-D int64 or int32 tensor on
        ``train_y``'s device or the CPU, holds a position outside ``train_x``'s
        rows, repeats a position among its first ``support_size`` or holds fewer
        than ``support_size`` indexes; or ``shuffled_indexes`` for a label selects
        no example or an example of another label.
    """
    _positive_int(support_size, "support_size")
    _require_instance(selected_labels, list, "selected_labels", "a list of labels")
    if not selected_labels:
        raise ValueError(
            "selected_labels is empty; give at least one label of train_y."
        )
    for position, label in enumerate(selected_labels):
        if label in selected_labels[:position]:
            raise ValueError(
                f"selected_labels holds {_label_text(label)} more than once; give "
                "each label once."
            )
    _require_same_length(train_x, train_y, "train_x", "train_y")
    _require_one_device(train_x, train_y, "train_x", "train_y", cpu=True)
    _require_whole_number_labels(train_y, None, "train_y")
    for label, rows in zip(selected_labels, _rows_from_sort(train_y, selected_labels)):
        count = int(_label_mask(train_y, label).sum()) if rows is None else len(rows)
        if count < support_size:
            shown = _label_text(label)
            repair = f"leave class {shown} out of selected_labels"
            if count > 0:
                repair = f"pass a support_size of at most {count}, or {repair}"
            raise ValueError(
                f"Class {shown} has {count} example(s) in train_y; support_size "
                f"{support_size} needs at least {support_size}; {repair}."
                + _unheld_label_hint(train_y, label)
            )
    if shuffled_indexes is not None:
        if len(shuffled_indexes) != len(selected_labels) or any(
            label not in shuffled_indexes for label in selected_labels
        ):
            raise ValueError(
                "shuffled_indexes must hold one entry per label in selected_labels "
                f"({_truncate(str(selected_labels), 200)}); got entries for "
                f"{_truncate(str(list(shuffled_indexes)), 200)}."
            )
        for label in selected_labels:
            entry = shuffled_indexes[label]
            name = f"shuffled_indexes[{_label_text(label)}]"
            _require_tensor(entry, name)
            _require_one_device(train_y, entry, "train_y", name, cpu=True)
            if (
                entry.dim() != 1
                or entry.dtype not in (torch.int64, torch.int32)
                or bool(((entry < 0) | (entry >= len(train_y))).any())
                or len(torch.unique(entry[:support_size])) < len(entry[:support_size])
            ):
                raise ValueError(
                    f"{name} must be a 1-D tensor of int64 or int32 row positions of "
                    f"train_x from 0 to {len(train_y) - 1}, its first support_size "
                    f"({support_size}) distinct; got {entry.dtype} "
                    f"{_truncate(str(entry.tolist()), 120)}."
                )
            held = len(entry)
            if held < support_size:
                raise ValueError(
                    f"{name} holds {held} index(es); "
                    f"support_size {support_size} needs at least {support_size}; "
                    f"give it at least {support_size} indexes, or pass a smaller "
                    "support_size."
                )
    if shuffled_indexes is None:
        shuffled_idxs = _get_shuffle_idxs_by_class(train_y, selected_labels)
    else:
        shuffled_idxs = shuffled_indexes

    support = OrderedDict[int, torch.Tensor]()
    for label in selected_labels:
        selected_support = train_x[shuffled_idxs[label][:support_size]]

        if torch.unique(train_y[shuffled_idxs[label]]).tolist() != [label]:
            raise ValueError(
                f"The shuffled indexes for label {label} must select at least one "
                "example, and only examples of that label."
            )
        support[int(label)] = selected_support

    return support


@beartype
def generate_episode(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    support_size: int,
    way: int,
    episode_size: int,
) -> tuple[OrderedDict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Generate a single episode of data for a few-shot learning task.

    Parameters
    ----------
    train_x : torch.Tensor
        Input training data.
    train_y : torch.Tensor
        Corresponding classification labels.
    support_size : int
        Number of support examples for each class.
    way : int
        Number of classes in the episode.
    episode_size : int
        Upper bound on the number of query examples; each class contributes
        up to ``episode_size // way``.

    Returns
    -------
    tuple[OrderedDict[int, torch.Tensor], torch.Tensor, torch.Tensor]
        tuple of the support examples keyed ``0`` to ``way - 1`` in ascending
        order of the selected labels, the query examples, and the query labels
        (the same indices).

    Raises
    ------
    ValueError
        If ``support_size``, ``way`` or ``episode_size`` is not a positive
        integer; ``train_x`` has fewer than 2 dimensions; ``train_y`` is not
        1-D or, as a floating-point tensor, holds a value that is not a whole
        number; ``train_x`` and ``train_y`` hold different numbers of rows;
        ``train_y`` is on another device than ``train_x`` and not on the CPU;
        ``way`` exceeds the number of labels; or a class has no more than
        ``support_size`` examples, whichever classes the episode draws. A refusal
        draws no random number.
    """
    _positive_int(support_size, "support_size")
    _positive_int(way, "way")
    _positive_int(episode_size, "episode_size")
    _require_rows(train_x, "train_x")
    _require_same_length(train_x, train_y, "train_x", "train_y")
    _require_one_device(train_x, train_y, "train_x", "train_y", cpu=True)
    labels, counts = torch.unique(train_y, return_counts=True)
    _require_whole_number_labels(train_y, labels.tolist(), "train_y")
    if way > len(labels):
        raise ValueError(
            f"The way (#classes in each episode), {way}, must be <= number of labels, {len(labels)}"
        )
    for label, count in zip(labels.tolist(), counts.tolist()):
        if count <= support_size:
            shown = _label_text(label)
            repair = f"leave class {shown} out of train_x and train_y"
            if count > 1:
                repair = f"pass a support_size of at most {count - 1}, or {repair}"
            raise ValueError(
                f"Class {shown} has {count} examples; an episode needs more than "
                f"support_size ({support_size}); {repair}."
            )

    selected_labels = sorted(
        labels[torch.randperm(labels.shape[0], device="cpu")][:way].tolist()
    )  # need to be in same order every time
    examples_per_task = episode_size // way

    episode_data_list = []
    episode_label_list = []
    episode_support = OrderedDict()
    for episode_label, label in enumerate(selected_labels):
        label_idxs = torch.argwhere(train_y == label).reshape(-1)
        n = len(label_idxs)
        shuffled = label_idxs[
            _draw(n, support_size + min(n - support_size, examples_per_task))
        ]
        query_idxs = shuffled[support_size:]

        episode_data_list.append(train_x[query_idxs])
        episode_label_list.append(
            torch.full(
                (len(query_idxs),), episode_label, dtype=torch.long, device="cpu"
            )
        )
        episode_support[episode_label] = train_x[shuffled[:support_size]]

    episode_x = torch.concat(episode_data_list)
    episode_y = torch.concat(episode_label_list)

    return episode_support, episode_x, episode_y


def _draw(n: int, k: int) -> torch.Tensor:
    """
    ``k`` distinct positions of ``range(n)`` in random order, drawn on the CPU:
    ``torch.randperm(n)[:k]`` when ``n <= 64 * k + 4096``, otherwise ``k`` of the
    distinct positions ``torch.randint`` draws ``2 * k`` at a time until ``k`` are
    distinct, in a ``torch.randperm`` order.
    """
    if n <= 64 * k + 4096:
        return torch.randperm(n, device="cpu")[:k]
    positions = torch.unique(torch.randint(n, (2 * k,), device="cpu"))
    while len(positions) < k:
        positions = torch.unique(
            torch.cat([positions, torch.randint(n, (2 * k,), device="cpu")])
        )
    return positions[torch.randperm(len(positions), device="cpu")[:k]]


class _EpisodeSampler:
    """
    ``generate_episode`` for fixed ``train_x`` and ``train_y``.

    The labels and the indices of each label's examples are computed once, here.
    ``sample`` then makes the same random draws as ``generate_episode`` with the
    same arguments and returns equal tensors. The arguments are not checked.
    """

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor) -> None:
        self.train_x = train_x
        self.labels = torch.unique(train_y)
        labels = self.labels.tolist()
        self.indices = dict(zip(labels, _indices_by_label(train_y, labels)))

    def sample(
        self, support_size: int, way: int, episode_size: int
    ) -> tuple[OrderedDict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        One episode, as ``generate_episode(train_x, train_y, support_size, way,
        episode_size)`` returns it.
        """
        selected_labels = sorted(
            self.labels[torch.randperm(self.labels.shape[0], device="cpu")][
                :way
            ].tolist()
        )
        examples_per_task = episode_size // way
        episode_support = OrderedDict()
        episode_data_list = []
        episode_label_list = []
        for episode_label, label in enumerate(selected_labels):
            label_idxs = self.indices[label]
            n = len(label_idxs)
            shuffled = label_idxs[
                _draw(n, support_size + min(n - support_size, examples_per_task))
            ]
            query_idxs = shuffled[support_size:]
            episode_support[episode_label] = self.train_x[shuffled[:support_size]]
            episode_data_list.append(self.train_x[query_idxs])
            episode_label_list.append(
                torch.full(
                    (len(query_idxs),), episode_label, dtype=torch.long, device="cpu"
                )
            )
        return (
            episode_support,
            torch.concat(episode_data_list),
            torch.concat(episode_label_list),
        )


def _labels_to_columns(y: torch.Tensor, label_order: list[int]) -> torch.Tensor:
    """
    The column of each label in ``y``, where column ``j`` holds ``label_order[j]``.
    A label equals ``label_order[j]`` only when ``y``'s dtype holds that value exactly.

    Parameters
    ----------
    y : torch.Tensor
        Class labels.
    label_order : list[int]
        The class label of each column, in column order.

    Returns
    -------
    torch.Tensor
        ``torch.long`` column indices, one per element of ``y``, on its device.

    Raises
    ------
    ValueError
        If ``y`` holds a value that is not in ``label_order``.
    """
    held = [_label_in_dtype(label, y.dtype) for label in label_order]
    kept = [(j, h.item()) for j, h in enumerate(held) if h is not None]
    order = torch.tensor([v for _, v in kept], dtype=y.dtype, device=y.device)
    columns = torch.tensor([j for j, _ in kept], dtype=torch.long, device=y.device)
    matches = y.reshape(-1, 1) == order
    unknown = ~matches.any(dim=1)
    if bool(unknown.any()):
        shown = torch.unique(y.reshape(-1)[unknown])[:5].tolist()
        raise ValueError(
            f"Labels {shown} are not among the class labels "
            f"{_truncate(str(label_order), 200)}."
        )
    return columns[matches.long().argmax(dim=1)] if len(columns) else columns


@beartype
def generate_model_metrics(
    eq_preds: EquineOutput,
    true_y: torch.Tensor,
    *,
    label_order: list[int] | None = None,
) -> dict[str, Any]:
    """
    Generate various metrics for evaluating a model's performance.

    Parameters
    ----------
    eq_preds : EquineOutput
        Model predictions.
    true_y : torch.Tensor
        True class labels, moved to the device of ``eq_preds.classes``, where
        the metrics are computed.
    label_order : list[int] | None, optional
        Keyword-only. The class label of each column of ``eq_preds.classes``,
        in column order (for an ``EquineProtonet``, ``list(model.get_support())``);
        ``true_y`` is mapped to column indices through it. With None, column
        ``j`` holds label ``j``.

    Returns
    -------
    dict[str, Any]
        Dictionary of model metrics. ``"accuracy"`` is the share of examples whose
        most probable class is the true one, as is ``"microF1Score"``;
        ``"balancedAccuracy"`` is the mean of that share over the classes in
        ``true_y``. ``"confusionMatrix"`` has one row per true class and one column
        per predicted class, in column order.

    Raises
    ------
    ValueError
        If ``true_y`` is not 1-D, not whole numbers or not one label per row of
        ``eq_preds.classes``; ``label_order`` does not name one distinct label per
        column, or ``true_y`` holds a label that is not in it; or, without
        ``label_order``, ``true_y`` holds a label that is not a column index; or if
        ``eq_preds.classes`` is not of shape (examples, classes).
    """
    _require_instance(eq_preds, EquineOutput, "eq_preds", "the EquineOutput of predict")
    _require_instance(label_order, (list, type(None)), "label_order", "a list or None")
    _require_same_length(eq_preds.classes, true_y, "eq_preds.classes", "true_y")
    if eq_preds.classes.dim() != 2:
        raise ValueError(
            "eq_preds.classes must be of shape (examples, classes), one row of class "
            f"probabilities per example; got shape {tuple(eq_preds.classes.shape)}."
        )
    _require_whole_number_labels(true_y, None, "true_y")
    device = eq_preds.classes.device
    if label_order is None:
        _require_class_indices(true_y, eq_preds.classes.shape[1], "true_y")
    else:
        columns = eq_preds.classes.shape[1]
        if len(label_order) != columns or len(set(label_order)) != columns:
            raise ValueError(
                f"label_order must hold {columns} distinct labels, one per column "
                f"of predictions; got {_truncate(str(label_order), 200)}."
            )
        true_y = _labels_to_columns(true_y, label_order)
    true_y = true_y.long().to(device)
    pred_y = torch.argmax(eq_preds.classes, dim=1)
    f1_score = MulticlassF1Score(
        num_classes=eq_preds.classes.shape[1], average="micro"
    ).to(device)
    confusion_matrix = MulticlassConfusionMatrix(
        num_classes=eq_preds.classes.shape[1]
    ).to(device)(pred_y, true_y)
    right, examples = confusion_matrix.diagonal(), confusion_matrix.sum(dim=1)
    metrics = {
        "accuracy": right.sum() / examples.sum(),
        "balancedAccuracy": (right / examples)[examples > 0].mean(),
        "microF1Score": f1_score(pred_y, true_y),
        "confusionMatrix": confusion_matrix.tolist(),
        "brierScore": brier_score(eq_preds.classes, true_y),
        "brierSkillScore": brier_skill_score(eq_preds.classes, true_y),
        "expectedCalibrationError": expected_calibration_error(
            eq_preds.classes, true_y
        ),
    }
    return metrics


@beartype
def get_num_examples_per_label(Y: torch.Tensor) -> list[dict[str, Any]]:
    """
    Get the number of examples per label in the given tensor.

    Parameters
    ----------
    Y : torch.Tensor
        Tensor of class labels.

    Returns
    -------
    list[dict[str, Any]]
        list of dictionaries containing label and number of examples.

    Raises
    ------
    ValueError
        If ``Y`` is not a real-valued tensor or not 1-D.
    """
    _require_tensor(Y, "Y", real=True)
    if Y.dim() != 1:
        raise ValueError(f"Y must be 1-D, got shape {tuple(Y.shape)}.")
    tensor_labels, tensor_counts = Y.unique(return_counts=True)

    examples_per_label = []
    for i, label in enumerate(tensor_labels):
        examples_per_label.append(
            {"label": label.item(), "numExamples": tensor_counts[i].item()}
        )

    return examples_per_label


@beartype
def generate_train_summary(
    model: Equine, train_y: torch.Tensor, date_trained: str
) -> dict[str, Any]:
    """
    Generate a summary of the training data.

    Parameters
    ----------
    model : Equine
        Model object.
    train_y : torch.Tensor
        Training labels.
    date_trained : str
        Date of training.

    Returns
    -------
    dict[str, Any]
        Dictionary containing training summary.

    Raises
    ------
    ValueError
        If ``train_y`` is not a real-valued tensor, is not 1-D or holds no label,
        or ``date_trained`` is not a str.
    """
    _require_instance(model, Equine, "model", "an EquineGP or EquineProtonet")
    _require_tensor(train_y, "train_y", real=True)
    if not isinstance(date_trained, str):
        raise ValueError(
            f"date_trained must be a str; got {type(date_trained).__name__}."
        )
    if train_y.dim() != 1 or train_y.shape[0] == 0:
        raise ValueError(
            "train_y must be a 1-D tensor with at least one label; got shape "
            f"{tuple(train_y.shape)}."
        )
    train_summary = {
        "numTrainExamples": get_num_examples_per_label(train_y),
        "dateTrained": date_trained,
        "modelType": model.__class__.__name__,
    }
    return train_summary


@beartype
def generate_model_summary(
    model: Equine,
    eq_preds: EquineOutput,
    test_y: torch.Tensor,
) -> dict[str, Any]:
    """
    Generate a summary of the model's performance.

    Parameters
    ----------
    model : Equine
        Model object.
    eq_preds : EquineOutput
        Model predictions.
    test_y : torch.Tensor
        True class labels.

    Returns
    -------
    dict[str, Any]
        Computed metrics and ``numTestExamples``, then ``train_summary`` keys they lack.

    Raises
    ------
    ValueError
        If ``test_y`` is not 1-D, not whole numbers, not one label per row of
        ``eq_preds.classes``, or holds a label the model's columns do not; or if
        ``eq_preds.classes`` is not of shape (examples, classes).
    """
    _require_instance(model, Equine, "model", "an EquineGP or EquineProtonet")
    _require_instance(eq_preds, EquineOutput, "eq_preds", "the EquineOutput of predict")
    _require_same_length(eq_preds.classes, test_y, "eq_preds.classes", "test_y")
    _require_whole_number_labels(test_y, None, "test_y")
    summary = generate_model_metrics(eq_preds, test_y, label_order=model._label_order())
    summary["numTestExamples"] = get_num_examples_per_label(test_y)
    summary.update(
        (key, value) for key, value in model.train_summary.items() if key not in summary
    )

    return summary


def _in_float64(x: torch.Tensor) -> torch.Tensor:
    """``x`` in float64, on the CPU when ``x`` is on MPS, which has no float64."""
    return (x.cpu() if x.device.type == "mps" else x).to(torch.float64)


def _mahalanobis_from_factor(x: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    """``x^T C^{-1} x`` per column of ``x`` (classes, dim, examples), from ``C = L L^T``."""
    return torch.sum(torch.linalg.solve_triangular(factor, x, upper=False) ** 2, dim=1)


def _cholesky_with_jitter(cov: torch.Tensor) -> torch.Tensor:
    """
    Cholesky factors of a batch of covariance matrices, shape (classes, dim, dim).

    A matrix that factors as it is gets no jitter. A matrix whose factorization
    fails gets a diagonal jitter of machine epsilon times its largest variance,
    multiplied by 10 until the factorization succeeds, as long as the jitter
    stays at or below 1e-3 of that variance.

    Raises
    ------
    torch.linalg.LinAlgError
        If a matrix does not factor with the largest jitter. The message names
        the cause for the finite covariances ``Protonet.compute_distance`` passes
        (an epsilon of 0 or below) and the repair.
    """
    factor, info = torch.linalg.cholesky_ex(cov)
    failed = (info != 0) | ~torch.isfinite(factor).flatten(-2).all(-1)
    if not bool(failed.any()):
        return factor
    eps = torch.finfo(cov.dtype).eps
    largest = cov.detach().diagonal(dim1=-2, dim2=-1).amax(dim=-1)
    eye = torch.eye(cov.shape[-1], dtype=cov.dtype, device=cov.device)
    steps = int(math.log10(1e-3 / eps)) + 1
    jitter = torch.zeros_like(largest)
    for power in range(steps):
        jitter = torch.where(failed, eps * 10.0**power * largest, jitter)
        factor, info = torch.linalg.cholesky_ex(cov + jitter[:, None, None] * eye)
        failed = (info != 0) | ~torch.isfinite(factor).flatten(-2).all(-1)
        if not bool(failed.any()):
            return factor
    raise torch.linalg.LinAlgError(  # type: ignore
        "A covariance matrix is not positive definite even with a diagonal "
        f"jitter of {eps * 10.0 ** (steps - 1):.1e} times its largest variance: it "
        "is singular or indefinite, as with an epsilon of 0 or below and a class "
        "whose support embeddings are all equal. Set model.epsilon to a positive "
        "value (such as 1e-5), then call update_support or train_model."
    )


def mahalanobis_distance_nosq(x: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """
    Compute the squared Mahalanobis distance $x^T C^{-1} x$ (no square root).

    Computed as the squared norm of $L^{-1} x$, where $C = L L^T$ is the Cholesky
    factorization, in the dtype that ``x``'s, ``cov``'s and float32 promote to. The
    result is never negative, and the gradient is finite whenever $C$ is positive
    definite, including when it has repeated eigenvalues.

    Parameters
    ----------
    x : torch.Tensor
        Vectors, shape ``(classes, dim, examples)``. A ``(1, dim, examples)``,
        ``(dim, examples)`` or ``(dim,)`` tensor is used for every class, and a
        ``cov`` of one matrix for every matrix of ``x``.
    cov : torch.Tensor
        Symmetric positive-definite covariance matrices, shape
        ``(classes, dim, dim)``.

    Returns
    -------
    torch.Tensor
        Distances, shape ``(classes, examples)``, or ``(classes,)`` for a
        ``(dim,)`` input.

    Raises
    ------
    ValueError
        If ``x`` or ``cov`` is not a real-valued tensor, ``x`` and ``cov`` are on
        different devices, ``cov`` does not have shape
        ``(classes, dim, dim)`` or holds a NaN or infinite value, ``x`` does not
        have one of the shapes above for that ``cov``, or a distance is NaN or
        infinite. Under ``torch.func.vmap`` these checks cover the whole batch.
    torch.linalg.LinAlgError
        If the Cholesky factorization of a covariance matrix fails. A singular
        matrix that rounding leaves positive definite gives very large
        distances instead.
    """
    _require_tensor(x, "x", real=True)
    _require_tensor(cov, "cov", real=True)
    if cov.dim() != 3 or cov.shape[-2] != cov.shape[-1]:
        raise ValueError(
            "cov must have shape (classes, dim, dim), one square matrix per class "
            f"(a single matrix as cov.unsqueeze(0)); got shape {tuple(cov.shape)}."
        )
    classes, dim = cov.shape[0], cov.shape[-1]
    rows = x if x.dim() > 1 else x.unsqueeze(-1)
    if not (
        rows.dim() in (2, 3)
        and rows.shape[-2] == dim
        and (
            rows.dim() == 2 or rows.shape[0] == classes or 1 in (rows.shape[0], classes)
        )
    ):
        raise ValueError(
            f"x must have shape ({'k' if classes == 1 else classes}, {dim}, examples), "
            f"(1, {dim}, examples), ({dim}, examples) or ({dim},) for a cov of shape "
            f"{tuple(cov.shape)}; got shape {tuple(x.shape)}."
        )
    _require_one_device(x, cov, "x", "cov")
    # Tensor._is_all_true also reduces over a torch.func.vmap batch.
    if not bool(torch.isfinite(cov)._is_all_true()):
        raise ValueError(
            "cov holds NaN or infinite values; pass finite covariance matrices."
        )
    dtype = torch.promote_types(torch.promote_types(x.dtype, cov.dtype), torch.float32)
    factor, info = torch.linalg.cholesky_ex(cov.to(dtype))
    if not bool((info == 0)._is_all_true()):
        raise torch.linalg.LinAlgError(  # type: ignore
            "A matrix of cov is not positive definite, so its Cholesky "
            "factorization failed; pass symmetric positive-definite covariance "
            "matrices."
        )
    dist = _mahalanobis_from_factor(rows.to(dtype), factor)
    if not bool(torch.isfinite(dist)._is_all_true()):
        raise ValueError(
            "x gives NaN or infinite distances; pass an x of finite values whose "
            f"squared distances stay finite in {dist.dtype}."
        )
    return dist if x.dim() > 1 else dist.squeeze(-1)


@icontract.ensure(
    lambda result: len(result) == 4, "Function must return four elements."
)
@icontract.ensure(
    lambda X, result: result[0].shape[0] + result[1].shape[0] == X.shape[0],
    "Total samples must be preserved.",
)
@icontract.ensure(
    lambda Y, result: result[2].shape[0] + result[3].shape[0] == Y.shape[0],
    "Total labels must be preserved.",
)
@icontract.ensure(
    lambda result: result[0].shape[0] == result[2].shape[0],
    "Train features and labels must match in size.",
)
@icontract.ensure(
    lambda result: result[1].shape[0] == result[3].shape[0],
    "Test features and labels must match in size.",
)
@beartype
def stratified_train_test_split(
    X: torch.Tensor, Y: torch.Tensor, test_size: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    A pytorch-ified version of sklearn's train_test_split with data stratification

    Parameters
    ----------
    X : torch.Tensor
        Input features tensor of shape (n_samples, n_features).
    Y : torch.Tensor
        Labels tensor of shape (n_samples,).
    test_size : float
        Proportion of the dataset to include in the test split, strictly between 0.0
        and 1.0.

    Returns
    -------
    train_x : torch.Tensor
        Training set features.
    calib_x : torch.Tensor
        Test set features.
    train_y : torch.Tensor
        Training set labels.
    calib_y : torch.Tensor
        Test set labels.

    Raises
    ------
    ValueError
        If ``X`` or ``Y`` has no row dimension, ``Y`` does not hold one label per
        row of ``X``, is on another device than ``X`` and not on the CPU, or holds
        NaN, or ``test_size`` is 0.0, 1.0 or outside (0, 1).
        An ``int`` ``test_size`` raises it under ``python -O`` only.
    beartype.roar.BeartypeCallHintParamViolation
        If ``test_size`` is not a float, an ``int`` included, while contracts are
        on.
    """
    _require_same_length(X, Y, "X", "Y")
    _require_one_device(X, Y, "X", "Y", cpu=True)
    if bool(torch.isnan(Y).any()):
        raise ValueError(
            "Y holds NaN, which no label equals, so its rows would be in neither "
            "split; pass Y without NaN."
        )
    _require_fraction(test_size, "test_size")
    unique_classes, class_counts = torch.unique(Y, return_counts=True)
    test_counts = (class_counts.float() * test_size).round().long()
    train_indices = []
    test_indices = []

    for cls, rows, test_count in zip(
        unique_classes, _rows_from_sort(Y, unique_classes.tolist()), test_counts
    ):
        cls_indices = torch.where(Y == cls)[0] if rows is None else rows
        cls_indices = cls_indices[torch.randperm(len(cls_indices), device="cpu")]
        test_idx = cls_indices[:test_count]
        train_idx = cls_indices[test_count:]
        train_indices.append(train_idx)
        test_indices.append(test_idx)

    train_indices = torch.cat(train_indices)
    test_indices = torch.cat(test_indices)

    train_x = X[train_indices]
    train_y = Y[train_indices]
    calib_x = X[test_indices]
    calib_y = Y[test_indices]

    return train_x, calib_x, train_y, calib_y
