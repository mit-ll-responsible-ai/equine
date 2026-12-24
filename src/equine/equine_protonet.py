# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
from __future__ import annotations

import contextlib
import hashlib
import inspect
import math
import os
import sys
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterator
from datetime import datetime
from enum import Enum
from typing import Any, Self, cast

import icontract
import numpy as np
import torch
from beartype import beartype
from scipy.stats import gaussian_kde
from torch.utils.data import TensorDataset
from tqdm import tqdm

from . import _model_file
from .equine import (
    MIN_TEMPERATURE,
    Equine,
    EquineOutput,
    _apply_to_stored_tensors,
    _eval_mode,
    _temperature_dtype,
)
from .registry import _describe_error, _positive_int, _truncate
from .utils import (
    _FILE_REPAIR,
    _LOSS_EXAMPLE,
    _OOD_DISTANCES,
    EQUINE_FORMAT_VERSION,
    _adopt_buffer_dtypes,
    _adopt_stored_dtypes,
    _autocast_off,
    _checked_settings,
    _checked_temperature,
    _cholesky_with_jitter,
    _constructor_settings,
    _divided_by_temperature,
    _dtype_kind_mismatch,
    _embed,
    _embed_first_examples,
    _embedding_checkpoint,
    _EpisodeSampler,
    _get_shuffle_idxs_by_class,
    _initial_temperature,
    _input_to_model,
    _label_mask,
    _label_text,
    _labels_to_columns,
    _load_checkpoint_for_device,
    _mahalanobis_from_factor,
    _outlier_kde_from_file,
    _plain_names,
    _plain_train_summary,
    _rebuild_embedding,
    _require_calibration_settings,
    _require_device,
    _require_emb_out_dim,
    _require_embedded_support,
    _require_entries,
    _require_epsilon,
    _require_examples,
    _require_finite_parameters,
    _require_finite_weights,
    _require_fraction,
    _require_init_arguments,
    _require_instance,
    _require_names,
    _require_one_device,
    _require_path,
    _require_rows,
    _require_same_length,
    _require_size_copy,
    _require_stored_support,
    _require_support,
    _require_tensor,
    _require_weights_dict,
    _require_whole_number_labels,
    _restored_on_failure,
    _rows_from_sort,
    _shown,
    _state_dict_mismatch,
    _support_from_file,
    _train_summary_from_file,
    _unembedded_support,
    _unheld_label_hint,
    generate_support,
    generate_train_summary,
    stratified_train_test_split,
)

_ONE_CLASS = (
    "The model's support holds one class; an EquineProtonet needs at least 2. Call "
    "update_support or train_model with examples of at least 2 classes."
)
_REFIT_AFTER_CAST = (
    "call update_support after casting, which rebuilds the covariances from the cast "
    "model's embeddings"
)


#####################################
class CovType(Enum):
    """
    Enum class for covariance types used in EQUINE.
    """

    UNIT = "unit"
    DIAGONAL = "diag"
    FULL = "full"


PRED_COV_TYPE = CovType.DIAGONAL
OOD_COV_TYPE = CovType.DIAGONAL
DEFAULT_EPSILON = 1e-5
# OOD distances that span at most this many machine epsilons of the largest
# distance they are computed from count as equal.
_SPREAD_EPSILONS = 64


def _kde_to_state(kde: gaussian_kde, where: str) -> dict[str, Any]:
    """
    Reduce a fitted ``gaussian_kde``, named ``where``, to tensors/scalars for safe
    saving.

    Raises
    ------
    ValueError
        If the KDE's weights are not all equal.
    """
    if np.ptp(kde.weights) != 0:
        raise _model_file._cannot_save(
            where,
            "has unequal weights, which a model file does not store; refit the "
            "outlier scores with update_support, or assign a gaussian_kde built "
            "without weights",
        )
    return {
        "dataset": torch.as_tensor(np.ascontiguousarray(kde.dataset), device="cpu"),
        "bw_factor": float(cast(float, kde.factor)),
    }


def _upper_tail(z: torch.Tensor, weights: torch.Tensor, uniform: bool) -> torch.Tensor:
    """
    A KDE's mass above each row's distance, from the standardized differences
    ``z`` (one row per distance, one column per KDE point): the mean of
    ``1 - Phi(z)`` over the columns when ``uniform``, otherwise its
    ``weights``-weighted sum clamped to [0, 1].
    """
    upper = 1.0 - torch.special.ndtr(z)
    if uniform:
        return upper.mean(dim=1)
    return (upper @ weights).clamp(0.0, 1.0)


def _equal_up_to_rounding(dists: torch.Tensor, magnitudes: torch.Tensor) -> bool:
    """
    Whether ``dists`` span (largest minus smallest) at most ``_SPREAD_EPSILONS``
    times the machine epsilon of their dtype times the largest of ``magnitudes``.
    """
    eps = torch.finfo(dists.dtype).eps
    tolerance = _SPREAD_EPSILONS * eps * float(magnitudes.max())
    return float(dists.max() - dists.min()) <= tolerance


def _outlier_kde(
    dists: torch.Tensor,
    label: int | None,
    *,
    share_hint: bool = False,
    sharers: list[int] | None = None,
) -> gaussian_kde:
    """A ``gaussian_kde`` fitted on the finite OOD distances ``dists`` of the
    calibration examples of class ``label`` (of every class when None); else
    ``ValueError`` when float64 cannot compute its covariance (as when the variance
    of ``dists`` overflows) or the covariance is below float64's smallest normal
    number, ``np.finfo(np.float64).tiny``. With ``share_hint``, the error for
    distances that differ too little also names ``min_kde_samples`` as a repair;
    ``sharers`` are the classes the error names as sharing the pooled KDE."""
    with np.errstate(all="ignore"), contextlib.suppress(ValueError):
        kde = gaussian_kde(dists.cpu().detach().numpy())
        if kde.covariance[0, 0] >= np.finfo(np.float64).tiny:
            return kde
    whose = "the calibration examples" if label is None else f"class {label}"
    span = f"{float(dists.min())} to {float(dists.max())}"
    shared = ""
    if sharers:
        shared = f" Classes that share this pooled KDE: {', '.join(map(str, sharers))}."
    if float(dists.max() - dists.min()) > 1.0:
        raise ValueError(
            f"The OOD distances of {whose} ({span}) spread too far for float64 to "
            "hold their variance; give calibration examples whose OOD distances "
            "spread less (calib_x and calib_y) or, with ood_distance='rmd_sq', use "
            f"ood_distance='rmd_sqrt', which does not square the distances.{shared}"
        )
    pooled = ", or build the model with min_kde_samples to share the pooled KDE"
    raise ValueError(
        f"The OOD distances of {whose} ({span}) differ too little for float64 to "
        "hold the covariance of their KDE in full precision, as with a "
        "model.epsilon at or near 0; give calibration examples whose OOD distances "
        f"differ by more (calib_x and calib_y){pooled if share_hint else ''}.{shared}"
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


def _same_rows(rows: torch.Tensor) -> bool:
    """Whether every row of ``rows`` equals its first row."""
    return bool((rows == rows[:1]).all())


class _OutlierGrid:
    """
    The CDF ``F(d) = sum_i w_i Phi((d - x_i) / h)`` of a one-dimensional KDE with
    points ``x_i``, weights ``w_i`` and bandwidth ``h``, tabulated in float64.

    ``F`` (1 minus ``_upper_tail``), ``F'`` and ``F''`` are tabulated at evenly
    spaced nodes at most ``h / NODES_PER_BANDWIDTH`` apart over
    ``[min x - REACH * h, max x + REACH * h]``. Between two nodes, ``F`` is the
    quintic Hermite interpolant that matches the three values at both nodes,
    clamped to [0, 1]. Below the first node it is 0, above ``max x + REACH * h``
    1, and at NaN it is NaN.
    """

    NODES_PER_BANDWIDTH = 32
    REACH = 9.0
    MAX_NODES = 2**13
    MAX_PAIRS = 2**27
    MAX_NODES_PER_ROW = 8
    WEIGHT_SUM_TOLERANCE = 1e-14

    def __init__(
        self, low: float, step: float, table: torch.Tensor, high: float
    ) -> None:
        self.low = low
        self.step = step
        self.high = high
        # One row per node: F, step * F' and step**2 * F''.
        self.table = table

    @classmethod
    def build(
        cls, points: torch.Tensor, weights: torch.Tensor, bandwidth: float, rows: int
    ) -> _OutlierGrid | None:
        """
        Tabulate the CDF of the KDE with these float64 ``points`` and ``weights``
        and this ``bandwidth``, for a call that scores ``rows`` distances with it.

        Returns
        -------
        _OutlierGrid | None
            The grid; None when the KDE has no points, a point or weight is NaN
            or infinite, a weight is negative, the weights are not all equal and
            their sum differs from 1 by more than ``WEIGHT_SUM_TOLERANCE``, the
            bandwidth is not a positive finite number, the grid would have zero
            width or zero node spacing, or it would need more than ``MAX_NODES``
            nodes, more than ``MAX_PAIRS`` (node, point) pairs or more than
            ``MAX_NODES_PER_ROW`` nodes per row.
        """
        if len(points) == 0 or not bandwidth > 0.0:
            return None
        if not (bool(torch.isfinite(weights).all()) and bool((weights >= 0.0).all())):
            return None
        uniform = bool((weights == weights[0]).all())
        if not uniform and abs(float(weights.sum()) - 1.0) > cls.WEIGHT_SUM_TOLERANCE:
            return None
        low = float(points.min()) - cls.REACH * bandwidth
        high = float(points.max()) + cls.REACH * bandwidth
        intervals = (high - low) / bandwidth * cls.NODES_PER_BANDWIDTH
        if not 0.0 < intervals <= cls.MAX_NODES - 1:
            return None
        nodes = math.ceil(intervals) + 1
        if nodes * len(points) > cls.MAX_PAIRS:
            return None
        if nodes > cls.MAX_NODES_PER_ROW * rows:
            return None
        step = (high - low) / (nodes - 1)
        if not step > 0.0:
            return None
        ratio = step / bandwidth
        offsets = points - low
        table = torch.empty(nodes, 3, dtype=torch.float64, device="cpu")
        # At most 2**22 (node, point) pairs at a time, or one node at a time for
        # more than 2**22 points
        size = max(1, 2**22 // len(points))
        for start in range(0, nodes, size):
            stop = min(start + size, nodes)
            node_offsets = (
                torch.arange(start, stop, dtype=torch.float64, device="cpu") * step
            )
            z = (node_offsets[:, None] - offsets) / bandwidth
            density = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
            curvature = -z * density
            if uniform:
                density, curvature = density.mean(dim=1), curvature.mean(dim=1)
            else:
                density, curvature = density @ weights, curvature @ weights
            table[start:stop, 0] = 1.0 - _upper_tail(z, weights, uniform)
            table[start:stop, 1] = ratio * density
            table[start:stop, 2] = ratio * ratio * curvature
        return cls(low, step, table, high)

    def __call__(self, distances: torch.Tensor) -> torch.Tensor:
        """``F`` at each of the float64 ``distances``."""
        last = len(self.table) - 1
        position = (distances - self.low) / self.step
        index = position.clamp(0.0, last - 1.0).nan_to_num().floor()
        t = (position - index).clamp(0.0, 1.0)
        start = self.table[index.long()]
        end = self.table[index.long() + 1]
        t2 = t * t
        t3 = t2 * t
        u = 1.0 - t
        value = (
            start[:, 0]
            + t3 * (10.0 - 15.0 * t + 6.0 * t2) * (end[:, 0] - start[:, 0])
            + (t - t3 * (6.0 - 8.0 * t + 3.0 * t2)) * start[:, 1]
            - t3 * (4.0 - 7.0 * t + 3.0 * t2) * end[:, 1]
            + 0.5 * t2 * u * u * u * start[:, 2]
            + 0.5 * t3 * u * u * end[:, 2]
        )
        value = torch.where(position < 0.0, 0.0, value)
        value = torch.where(distances > self.high, 1.0, value)
        return value.clamp(0.0, 1.0)


COV_REG_TYPE = "epsilon"
_COV_REG_TYPES = ("epsilon", "shared")


def _require_ood_distance(ood_distance: object) -> None:
    """Raise ``ValueError`` unless ``ood_distance`` is one of ``_OOD_DISTANCES``."""
    if ood_distance not in _OOD_DISTANCES:
        raise ValueError(
            f"ood_distance must be one of {list(_OOD_DISTANCES)}; got "
            f"{_shown(ood_distance)}."
        )


def _require_cov_type(cov_type: object, name: str = "cov_type") -> None:
    """Raise ``ValueError`` naming ``name`` unless ``cov_type`` is a ``CovType``."""
    if not isinstance(cov_type, CovType):
        members = ", ".join(f"CovType.{member.name}" for member in CovType)
        values = ", ".join(repr(member.value) for member in CovType)
        raise ValueError(
            f"{name} must be one of {members}; got {_shown(cov_type)}. "
            f"CovType(value) converts one of {values}."
        )


def _require_cov_reg_type(
    cov_reg_type: object,
    cov_type: object = None,
    pred_cov_type: object = None,
    *,
    name: str = "cov_reg_type",
    unknown_repair: str | None = None,
    unknown_unit_repair: str | None = (
        "pass cov_reg_type='epsilon', or 'shared' with a cov_type or pred_cov_type "
        "of CovType.DIAGONAL or CovType.FULL."
    ),
    unit_repair: str = (
        "pass a cov_type or pred_cov_type of CovType.DIAGONAL or CovType.FULL, or "
        "cov_reg_type='epsilon'."
    ),
) -> None:
    """
    Raise ``ValueError`` unless ``cov_reg_type`` is one of ``_COV_REG_TYPES``, or
    when it is ``"shared"`` and both ``cov_type`` and ``pred_cov_type`` are
    ``CovType.UNIT``. ``name`` names ``cov_reg_type`` in the message. For a value
    not in ``_COV_REG_TYPES`` the message ends with ``unknown_unit_repair`` when
    both types are UNIT and with ``unknown_repair`` otherwise (each when given);
    for ``"shared"`` with both types UNIT it ends with ``unit_repair``. The
    defaults are the constructor's repairs.
    """
    both_unit = cov_type is CovType.UNIT and pred_cov_type is CovType.UNIT
    if not (isinstance(cov_reg_type, str) and cov_reg_type in _COV_REG_TYPES):
        repair = unknown_unit_repair if both_unit else unknown_repair
        ending = "." if repair is None else f"; {repair}"
        raise ValueError(
            f"{name} must be one of {list(_COV_REG_TYPES)}; got "
            f"{_shown(cov_reg_type)}{ending}"
        )
    if cov_reg_type == "shared" and both_unit:
        raise ValueError(
            f"{name} is 'shared', which pools DIAGONAL or FULL covariances, and "
            f"cov_type and pred_cov_type are CovType.UNIT; {unit_repair}"
        )


def _require_finite_embedding_parameters(embedding_model: torch.nn.Module) -> None:
    """Raise ``ValueError`` naming the first parameter of ``embedding_model`` that
    requires grad and holds a NaN or infinite value."""
    for name, parameter in embedding_model.named_parameters():
        if parameter.requires_grad and not bool(torch.isfinite(parameter).all()):
            raise ValueError(
                f"The embedding model's parameter {name} holds NaN or infinite "
                "values, as after a training step or load_state_dict outside "
                "train_model; restore finite weights (load_state_dict from a good "
                "state) and call update_support, or train a new model."
            )


class _LinearHead(torch.nn.Linear):
    """
    ``torch.nn.Linear`` that computes in the dtype of its input: ``forward`` casts
    the weight and bias to that dtype and turns autocast off on the input's device
    type. ``Protonet.create_model_head`` builds it.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        ``input @ weight.T + bias``, in ``input``'s dtype, under autocast too.

        Raises
        ------
        ValueError
            If ``input`` is 0-d or its last dimension is not ``in_features``.
        """
        _require_emb_out_dim(input, self.in_features)
        weight, bias = self.weight.to(input.dtype), self.bias.to(input.dtype)
        with _autocast_off(input.device.type):
            return torch.nn.functional.linear(input, weight, bias)


def _load_head_weights(head: torch.nn.Module, stored: dict[str, Any]) -> None:
    """
    Load a model file's ``model_head_save`` into ``head``; each floating-point
    tensor of ``head`` takes the dtype stored for it.

    Raises
    ------
    ValueError
        If the stored names, shapes, dtype kinds or extra-state entries differ
        from ``head``'s, a stored integer or bool tensor holds a value its dtype in
        ``head`` cannot hold, or a stored tensor holds a NaN or infinite value.
    """
    owned = head.state_dict(keep_vars=True)
    problem = _state_dict_mismatch(owned, stored) or _dtype_kind_mismatch(owned, stored)
    if problem is None and set(owned) != set(stored):
        problem = "an extra-state entry differs"
    if problem is not None:
        raise ValueError(
            "Model file's model_head_save does not match the model head its "
            f"settings build ({problem}); {_model_file._FILE_CHANGED}"
        )
    _require_finite_weights(stored, "model_head_save")
    _adopt_stored_dtypes(head, stored, "model_head_save")
    head.load_state_dict(stored)


###############################################


@beartype
class Protonet(torch.nn.Module):
    """
    Private class that implements a prototypical neural network for use in EQUINE.
    """

    # The _weights_fingerprint the last eval-mode update_support took; None without one.
    _fitted_weights: bytes | None = None

    def __init__(
        self,
        embedding_model: torch.nn.Module,
        emb_out_dim: int,
        cov_type: CovType,
        cov_reg_type: str | None,
        epsilon: float,
        device: str = "cpu",
        pred_cov_type: CovType | None = None,
        ood_cov_type: CovType | None = None,
    ) -> None:
        """
        Protonet class constructor.

        Parameters
        ----------
        embedding_model : torch.nn.Module
            The PyTorch embedding model to generate logits with.
        emb_out_dim : int
            Dimension size of given embedding model's output.
        cov_type : CovType
            Covariance type of the class distances in training mode [unit, diag, full].
        cov_reg_type : str | None
            Type of regularization to use when generating the covariance matrix
            [epsilon, shared]; None uses shared for a FULL covariance and epsilon
            otherwise.
        epsilon : float
            Epsilon value to use for covariance regularization.
        device : str, optional
            The device to train the protonet model on (defaults to cpu).
        pred_cov_type : CovType, optional
            Covariance of the class distances in eval mode; None selects the module
            default ``PRED_COV_TYPE`` (DIAGONAL).
        ood_cov_type : CovType, optional
            Covariance of the distance to the global mean in the relative
            Mahalanobis OOD score; None selects the module default ``OOD_COV_TYPE``
            (DIAGONAL).
        """
        super().__init__()
        self.embedding_model = embedding_model
        self.cov_type = cov_type
        self.cov_reg_type = cov_reg_type
        self.epsilon = epsilon
        self.emb_out_dim = emb_out_dim
        self.pred_cov_type: CovType = (
            PRED_COV_TYPE if pred_cov_type is None else pred_cov_type
        )
        self.ood_cov_type: CovType = (
            OOD_COV_TYPE if ood_cov_type is None else ood_cov_type
        )
        self.to(device)
        self.device = device

        self.support: OrderedDict[int, torch.Tensor] = OrderedDict()
        self.support_embeddings: OrderedDict[int, torch.Tensor] = OrderedDict()
        self.model_head: torch.nn.Module = self.create_model_head(emb_out_dim)
        self.model_head.to(device)

    @property
    def epsilon(self) -> Any:
        """What is added to the variances and squared distances: 0, or a number that
        float32 holds as a finite value above 0, stored as a ``float``."""
        return vars(self)["epsilon"]

    @epsilon.setter
    def epsilon(self, value: object) -> None:
        vars(self)["epsilon"] = _require_epsilon(
            value, "epsilon", "assign 0 or such a number."
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        """
        Restore a pickled Protonet; a pickle without ``pred_cov_type`` or
        ``ood_cov_type`` uses the module default for it. An ``epsilon`` the setter
        takes is stored as the ``float`` it stores; any other is kept.
        """
        state.setdefault("pred_cov_type", PRED_COV_TYPE)
        state.setdefault("ood_cov_type", OOD_COV_TYPE)
        with contextlib.suppress(ValueError):
            state["epsilon"] = _require_epsilon(state.get("epsilon"), "epsilon", "")
        super().__setstate__(state)

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> Protonet:
        """
        ``nn.Module._apply``, extended to the support, its embeddings, the prototypes and the covariances.

        ``to``, ``cpu``, ``cuda`` and the dtype casts call it. Moving the model moves
        every tensor the Protonet keeps and updates its ``device`` (see
        ``equine._apply_to_stored_tensors``). When a FULL ``covariance`` or
        ``global_covariance`` is float16 or bfloat16 before or after ``fn``, the
        Protonet records that dtype as ``_covariances_rounded_to`` unless it already
        holds a record; ``compute_distance`` refuses FULL covariances while the record
        is held, and ``update_support`` removes it. It casts in ``_cast_keeping_fit``.
        """
        stored = ("covariance", "global_covariance")
        held = [self.__dict__.get(name) for name in stored]
        with self._cast_keeping_fit():
            super()._apply(fn, recurse)
            _apply_to_stored_tensors(self, fn, recurse)
        held += [self.__dict__.get(name) for name in stored]
        for cov in held:
            if isinstance(cov, torch.Tensor) and cov.dim() == 3:
                if cov.dtype in (torch.float16, torch.bfloat16):
                    self.__dict__.setdefault("_covariances_rounded_to", cov.dtype)
        return self

    @contextlib.contextmanager
    def _cast_keeping_fit(self) -> Iterator[None]:
        """Run a cast with ``_fitted_weights`` None, then set it to the fingerprint
        taken after the cast if the one before it matched, else to its prior value."""
        fitted = self._fitted_weights
        kept = fitted is not None and fitted == self._weights_fingerprint()
        self._fitted_weights = None
        try:
            yield
        finally:
            self._fitted_weights = fitted
        if kept:
            self._fitted_weights = self._weights_fingerprint()

    def _weights_fingerprint(self) -> bytes | None:
        """
        A sha256 of the support's labels, then of the shape, dtype and values of the
        floating and complex parameters and persistent buffers and each class's rows,
        each moved to the CPU, made dense, with its conjugate and negative bits
        resolved, then cast to float64 or complex128 if floating or complex; None if
        one of them is on the meta device.
        """
        digest = hashlib.sha256()
        tensors = [
            t
            for m in self.modules()
            for name, t in [*m._parameters.items(), *m._buffers.items()]
            if t is not None
            and name not in m._non_persistent_buffers_set
            and (t.is_floating_point() or t.is_complex())
        ]
        digest.update(repr(list(self.support)).encode())
        tensors += self.support.values()
        for t in tensors:
            if t.is_meta:
                return None
            t = t.detach().to("cpu").resolve_conj().resolve_neg()
            if t.layout != torch.strided:
                t = t.to_dense()
            if t.is_floating_point() or t.is_complex():
                t = t.to(torch.promote_types(t.dtype, torch.float64))
            digest.update(repr((tuple(t.shape), t.dtype)).encode())
            digest.update(t.contiguous().reshape(-1).view(torch.uint8).numpy().data)
        return digest.digest()

    def create_model_head(self, emb_out_dim: int) -> torch.nn.Linear:
        """
        Build the model head, the layer between the embedding model's output and the
        embeddings that the class distances are computed on: a
        ``torch.nn.Linear(emb_out_dim, emb_out_dim)`` with weight ``I`` and bias 0,
        built without drawing random numbers and without ``requires_grad``.
        ``train_model`` trains it when no parameter of the model requires grad, as
        with a frozen embedding model; ``model_head.requires_grad_(True)`` trains it
        together with the embedding model. It computes in the dtype of its input (its
        weight and bias are cast to that dtype), under ``torch.autocast`` too; until
        it is trained, it returns a finite input unchanged. An input whose last
        dimension is not ``emb_out_dim`` raises ``ValueError``.

        Parameters
        ----------
        emb_out_dim : int
            Dimension size of the embedding model output.

        Returns
        -------
        torch.nn.Linear
            The model head, on the CPU in the default dtype; the constructor moves
            it to the model's device.
        """
        head = cast(
            _LinearHead, torch.nn.utils.skip_init(_LinearHead, emb_out_dim, emb_out_dim)
        )
        with torch.no_grad():
            head.weight.zero_()
            head.weight.diagonal().fill_(1)
            head.bias.zero_()
        return head.requires_grad_(False)

    def compute_embeddings(self, X: torch.Tensor) -> torch.Tensor:
        """
        Method for calculating model embeddings using both the given embedding model and the added model head.

        Parameters
        ----------
        X : torch.Tensor
            Input tensor to compute embeddings on.

        Returns
        -------
        torch.Tensor
            Fully computed embedding tensors for the given X tensor.
        """
        return self._embeddings(X)

    def _embeddings(self, X: torch.Tensor, name: str = "X") -> torch.Tensor:
        """``compute_embeddings(X)``, an error of the embedding model naming ``X`` as
        ``name`` (see ``utils._embed``)."""
        X = _input_to_model(X, self.embedding_model, self.device)
        model_embeddings = _embed(self.embedding_model, X, self.support, name)
        head_embeddings = self.model_head(model_embeddings)
        return head_embeddings

    @icontract.require(lambda self: len(self.support_embeddings) > 0)
    def compute_prototypes(self) -> torch.Tensor:
        """
        Method for computing class prototypes based on given support examples.
        ``Prototypes'' in this context are the means of the support embeddings for each class.

        Returns
        -------
        torch.Tensor
            Tensors of prototypes for each of the given classes in the support.
        """
        return torch.stack([e.mean(dim=0) for e in self.support_embeddings.values()])

    def _working_dtype(self) -> torch.dtype:
        """
        The dtype the covariances are built in: the one that the support embeddings'
        dtype and float32 promote to, or the default dtype without a support.
        """
        embeddings = next(iter(self.support_embeddings.values()), None)
        if embeddings is None:
            return torch.get_default_dtype()
        return torch.promote_types(embeddings.dtype, torch.float32)

    @icontract.require(lambda self: len(self.support_embeddings) > 0)
    def compute_covariance(self, cov_type: CovType) -> torch.Tensor:
        """
        Method for generating the (regularized) support example covariance matrix(es) used for calculating distances.
        Note that this method is only called once per episode, and the resulting tensor is used for all queries.

        Parameters
        ----------
        cov_type : CovType
            Type of covariance to use [unit, diag, full].

        Returns
        -------
        torch.Tensor
            Tensor containing the generated regularized covariance matrix.
        """
        class_cov_dict = OrderedDict(
            (label, self.compute_covariance_by_type(cov_type, embeddings))
            for label, embeddings in self.support_embeddings.items()
        )
        reg_covariance_dict = self.regularize_covariance(
            class_cov_dict, cov_type, self._cov_reg_type_for(cov_type)
        )
        return torch.stack(list(reg_covariance_dict.values()))

    def _cov_reg_type_for(self, cov_type: object) -> str:
        """``cov_reg_type``, or for None ``"shared"`` for FULL and ``"epsilon"``
        otherwise."""
        if self.cov_reg_type is not None:
            return self.cov_reg_type
        return "shared" if cov_type == CovType.FULL else COV_REG_TYPE

    def compute_covariance_by_type(
        self, cov_type: CovType, embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Select the appropriate covariance matrix type based on cov_type.

        Parameters
        ----------
        cov_type : CovType
            Type of covariance to use: ``CovType.UNIT``, ``CovType.DIAGONAL`` or
            ``CovType.FULL``.
        embedding : torch.Tensor
            Embedding tensor to use when generating the covariance matrix.

        Returns
        -------
        torch.Tensor
            Tensor containing the requested covariance matrix.

        Raises
        ------
        ValueError
            If ``cov_type`` is ``FULL`` or ``DIAGONAL`` and ``embedding`` has
            fewer than 2 rows.
        ValueError
            If ``cov_type`` is not a ``CovType`` member; beartype refuses it
            first unless Python runs with ``-O``.
        """
        _require_cov_type(cov_type)
        if cov_type in (CovType.FULL, CovType.DIAGONAL) and embedding.shape[0] < 2:
            raise ValueError(
                f"A {cov_type.value!r} covariance needs at least 2 examples per "
                f"class; got {embedding.shape[0]}."
            )
        embedding = embedding.to(torch.promote_types(embedding.dtype, torch.float32))
        if cov_type == CovType.FULL:
            class_covariance = torch.cov(embedding.T)
        elif cov_type == CovType.DIAGONAL:
            class_covariance = torch.var(embedding, dim=0)
        else:
            class_covariance = torch.ones(
                self.emb_out_dim, dtype=self._working_dtype(), device=self.device
            )

        return class_covariance

    def regularize_covariance(
        self,
        class_cov_dict: OrderedDict[int, torch.Tensor],
        cov_type: CovType,
        cov_reg_type: str,
    ) -> OrderedDict[int, torch.Tensor]:
        """
        Method to add regularization to each class covariance matrix based on the selected regularization type.

        Parameters
        ----------
        class_cov_dict : OrderedDict[int, torch.Tensor]
            A dictionary containing each class and the corresponding covariance matrix.
        cov_type : CovType
            Type of covariance to use [unit, diag, full].
        cov_reg_type : str
            Regularization type: ``"epsilon"`` or ``"shared"``. ``"shared"``
            applies to DIAGONAL and FULL covariances; a UNIT covariance is used as
            is.

        Returns
        -------
        OrderedDict[int, torch.Tensor]
            Dictionary containing the regularized class covariance matrices.

        Raises
        ------
        ValueError
            If ``cov_type`` is not a ``CovType`` member, or ``cov_reg_type`` is not
            ``"epsilon"`` or ``"shared"``; beartype refuses either first unless
            Python runs with ``-O``.
        """
        _require_cov_type(cov_type)
        like = {"dtype": self._working_dtype(), "device": self.device}
        if cov_type == CovType.FULL:
            regularization = torch.diag(
                self.epsilon * torch.ones(self.emb_out_dim, **like)
            )
        elif cov_type == CovType.DIAGONAL:
            regularization = self.epsilon * torch.ones(self.emb_out_dim, **like)
        else:
            regularization = torch.zeros(self.emb_out_dim, **like)

        if cov_reg_type == "shared":
            if cov_type != CovType.FULL and cov_type != CovType.DIAGONAL:
                return class_cov_dict

            shared_covariance = self.compute_shared_covariance(class_cov_dict, cov_type)

            for label in self.support_embeddings:
                num_class_support = self.support_embeddings[label].shape[0]
                lamb = num_class_support / (num_class_support + 1)

                class_cov_dict[label] = (
                    lamb * class_cov_dict[label]
                    + (1 - lamb) * shared_covariance
                    + regularization
                )

        elif cov_reg_type == "epsilon":
            for label in class_cov_dict.keys():
                class_cov_dict[label] = (
                    class_cov_dict[label].to(self.device) + regularization
                )
        else:
            _require_cov_reg_type(cov_reg_type)

        return class_cov_dict

    def compute_shared_covariance(
        self, class_cov_dict: OrderedDict[int, torch.Tensor], cov_type: CovType
    ) -> torch.Tensor:
        """
        Method to calculate a shared covariance matrix.

        The shared covariance is the within-class covariance pooled over the
        classes, each class weighted by its degrees of freedom: the sum over the
        classes of ``(n_k - 1) * C_k``, divided by ``N - K``. ``C_k`` is the
        covariance of class ``k``, ``n_k`` its number of support embeddings, ``N``
        the number of support embeddings of the classes in ``class_cov_dict``
        and ``K`` the number of those classes.

        Parameters
        ----------
        class_cov_dict : OrderedDict[int, torch.Tensor]
            A dictionary containing each class and the corresponding covariance
            matrix; every class must be in the support.
        cov_type : CovType
            Type of the covariances: ``CovType.DIAGONAL`` or ``CovType.FULL``.

        Returns
        -------
        torch.Tensor
            Tensor containing the shared covariance matrix.

        Raises
        ------
        ValueError
            If ``cov_type`` is ``CovType.UNIT``.
        ValueError
            If ``cov_type`` is not a ``CovType`` member; beartype refuses it
            first unless Python runs with ``-O``.
        ValueError
            If the model has no support embeddings.
        ValueError
            If a label in ``class_cov_dict`` has no support embeddings.
        ValueError
            If the classes in ``class_cov_dict`` have no more support embeddings
            than there are classes (``N - K < 1``), as for an empty
            ``class_cov_dict`` or classes of one support embedding each.
        """
        if cov_type == CovType.FULL:
            shape = (self.emb_out_dim, self.emb_out_dim)
        elif cov_type == CovType.DIAGONAL:
            shape = (self.emb_out_dim,)
        else:
            shown = (
                f"CovType.{cov_type.name}"
                if isinstance(cov_type, CovType)
                else _shown(cov_type)
            )
            raise ValueError(
                "compute_shared_covariance pools DIAGONAL or FULL covariances; got "
                f"{shown}. Pass CovType.DIAGONAL or CovType.FULL."
            )

        if not self.support_embeddings:
            raise ValueError(
                "compute_shared_covariance pools the covariances of the support "
                "classes, and the model has no support; call update_support first."
            )

        missing = [
            label for label in class_cov_dict if label not in self.support_embeddings
        ]
        if missing:
            raise ValueError(
                f"class_cov_dict has labels {missing}, which have no support "
                "embeddings; pass the covariances of the support classes "
                f"{list(self.support_embeddings)}."
            )

        shared_covariance = torch.zeros(
            shape, dtype=self._working_dtype(), device=self.device
        )
        total_support = 0
        for label, class_covariance in class_cov_dict.items():
            num_class_support = self.support_embeddings[label].shape[0]
            total_support += num_class_support
            shared_covariance = (
                shared_covariance + (num_class_support - 1) * class_covariance
            )

        if total_support - len(class_cov_dict) < 1:
            raise ValueError(
                "compute_shared_covariance divides by the number of support examples "
                f"minus the number of classes, {total_support} - {len(class_cov_dict)} "
                "here; pooling needs more support examples than classes; pass the "
                "covariances of classes with at least 2 support examples."
            )

        return shared_covariance / (total_support - len(class_cov_dict))

    @icontract.require(lambda X_embed, mu: X_embed.shape[-1] == mu.shape[-1])
    def compute_distance(
        self,
        X_embed: torch.Tensor,
        mu: torch.Tensor,
        cov: torch.Tensor,
        *,
        _name: str = "X",
    ) -> torch.Tensor:
        """
        Method to compute the distances to class prototypes for the given embeddings.

        Parameters
        ----------
        X_embed : torch.Tensor
            The embeddings of the query examples.
        mu : torch.Tensor
            The class prototypes (means of the support embeddings).
        cov : torch.Tensor
            The support covariance matrix.
        _name : str, optional
            Private, keyword-only. What the query examples are, named when a
            distance is NaN or infinite.

        Returns
        -------
        torch.Tensor
            The calculated distances from each of the class prototypes for the given embeddings.

        Raises
        ------
        ValueError
            If ``cov`` is a float16 or bfloat16 full covariance (as after casting a
            fitted model), or a full one while the model records that a cast rounded
            its covariances to float16 or bfloat16 (see ``_apply``), or holds a NaN or
            infinite value, or a distance is NaN or infinite: the embeddings or the
            prototypes hold a NaN or infinite value, or lie too far apart for the
            distances' dtype, or a diagonal variance is 0 or below; or if a full
            ``cov`` is on another device than ``X_embed``. When ``cov`` or a distance
            holds a NaN or infinite value, a parameter of the embedding model that
            requires grad and holds one is named first.
        torch.linalg.LinAlgError
            If a full covariance does not factor with the largest jitter (see
            ``utils._cholesky_with_jitter``).
        """
        half = cov.dtype in (torch.float16, torch.bfloat16)
        if half and len(cov.shape) == 3:
            raise ValueError(
                f"The covariances are {cov.dtype}, as after casting a fitted model, "
                f"and a full covariance cannot be factored in {cov.dtype}; "
                f"{_REFIT_AFTER_CAST}."
            )
        rounded = self.__dict__.get("_covariances_rounded_to")
        if rounded is not None and len(cov.shape) == 3:
            raise ValueError(
                f"The covariances were rounded to {rounded} by a cast of the fitted "
                "model, and a full covariance is not used until it is rebuilt; "
                f"{_REFIT_AFTER_CAST}."
            )
        if len(cov.shape) == 3:
            _require_one_device(X_embed, cov, "X_embed", "cov")
        _queries = torch.unsqueeze(X_embed, 1)  # examples x 1 x dimension
        dtype = torch.promote_types(
            torch.promote_types(mu.dtype, X_embed.dtype), cov.dtype
        )
        diff = torch.sub(mu.to(dtype), _queries.to(dtype))

        if len(cov.shape) == 2:  # (diagonal covariance)
            # examples x classes x dimension
            sq_diff = diff**2
            dist = torch.div(sq_diff.to(self.device), cov.to(self.device))
            dist = torch.sum(dist, dim=2)  # examples x classes
            dist = dist.squeeze(dim=1)
            dist = torch.sqrt(dist + self.epsilon)  # examples x classes
        else:  # len(cov.shape) == 3: (full covariance)
            diff = diff.permute(1, 2, 0)  # classes x dimension x examples
            try:
                factor = _cholesky_with_jitter(cov)
            except torch.linalg.LinAlgError:  # type: ignore
                self._require_finite_covariance(cov)
                raise
            dist = _mahalanobis_from_factor(diff, factor)
            dist = torch.sqrt(dist.permute(1, 0) + self.epsilon)  # examples x classes
            dist = dist.squeeze(dim=1)
        finite = torch.isfinite(dist).all()
        if len(cov.shape) == 2:
            finite = finite & torch.isfinite(cov).all()
        if not bool(finite):
            _require_finite_embedding_parameters(self.embedding_model)
            self._require_finite_covariance(cov)
            cause = (
                f"the embeddings of {_name} or of the support hold NaN or infinite "
                f"values, or those of {_name} lie too far from the prototypes for "
                f"{dist.dtype}"
            )
            repair = (
                f"Pass {_name} and the support without NaN or infinite values, or "
                f"cast the model and {_name} to float64 (moving a model on MPS to the "
                "CPU first)."
            )
            if dist.dtype == torch.float64:
                repair = (
                    f"Pass {_name} and the support without NaN or infinite values, "
                    f"and {_name} without rows this far from the prototypes."
                )
            if half:
                repair = (
                    f"The covariances are {cov.dtype}, as after casting a fitted "
                    f"model: {_REFIT_AFTER_CAST}, and pass {_name} and the support "
                    "without NaN or infinite values and with embeddings within the "
                    f"range of {cov.dtype}."
                )
            if len(cov.shape) == 2 and not bool((cov > 0).all()):
                cause = (
                    "a variance of the covariances is 0 or below, as with an epsilon of "
                    "0 or below and a class whose support embeddings are all equal "
                    "along a feature"
                )
                repair = (
                    "Set model.epsilon to a positive value (such as 1e-5), then call "
                    "update_support or train_model."
                )
                if half:
                    cause = (
                        f"a variance of the {cov.dtype} covariances is 0 or below, as "
                        "after casting a fitted model rounded a small variance to 0"
                    )
                    repair = f"The covariances are {cov.dtype}: {_REFIT_AFTER_CAST}."
            raise ValueError(
                f"The {dist.dtype} distances from the embeddings to the prototypes "
                f"hold NaN or infinite values: {cause}. {repair}"
            )
        return dist

    def _require_finite_covariance(self, cov: torch.Tensor) -> None:
        """Raise a ValueError naming the causes and the repair if ``cov`` holds a NaN
        or infinite value."""
        if bool(torch.isfinite(cov).all()):
            return
        _require_finite_embedding_parameters(self.embedding_model)
        working = self._working_dtype()
        wider = " or cast the model to float64 (moving a model on MPS to the CPU first)"
        raise ValueError(
            f"The {cov.dtype} covariances hold NaN or infinite values: the support "
            "embeddings hold NaN or infinite values or lie too far apart for "
            f"{cov.dtype}, or a cast of the fitted model overflowed them. Call "
            "update_support or train_model, which rebuild the covariances from the "
            f"model's embeddings in {working}, with support examples without NaN or "
            f"infinite values; if they lie too far apart for {working}, first scale "
            f"them to a smaller range{'' if working == torch.float64 else wider}."
        )

    def compute_classes(self, distances: torch.Tensor) -> torch.Tensor:
        """
        Method to compute predicted classes from distances via a softmax function.

        Parameters
        ----------
        distances : torch.Tensor
            The distances of embeddings to class prototypes.

        Returns
        -------
        torch.Tensor
            Class probabilities: the softmax of the negated distances.
        """
        softmax = torch.nn.functional.softmax(torch.neg(distances), dim=-1)
        return softmax

    def forward(
        self, X: torch.Tensor, *, _name: str = "X"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Protonet forward function, generates class probability predictions and distances from prototypes.

        Parameters
        ----------
        X : torch.Tensor
            Input tensor of queries for generating predictions.
        _name : str, optional
            Private, keyword-only. What ``X`` is, named when the embedding model
            cannot read it or does not embed it to one row per example.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            tuple containing class probability predictions, and class distances from prototypes.

        Raises
        ------
        ValueError
            If the model's support holds fewer than 2 classes; ``X`` is not a tensor,
            is complex while the embedding model's parameters are real, or makes the
            embedding model raise (not ``torch.OutOfMemoryError``) while its
            examples are shaped unlike the support examples or of another dtype; the
            embedding model does not embed ``X`` to one row per example; the
            embeddings of ``X`` or their distances to the prototypes hold a NaN or
            infinite value; or the covariance holds a NaN or infinite value or is a
            float16 or bfloat16 FULL one, as after casting a fitted model, or a FULL
            one a cast of the fitted model rounded to float16 or bfloat16 (see
            ``compute_distance``).
        torch.linalg.LinAlgError
            If a FULL covariance does not factor (see ``compute_distance``).
        """
        classes, distances, _ = self._forward_with_embeddings(X, _name)
        return classes, distances

    def _forward_with_embeddings(
        self, X: torch.Tensor, name: str = "X"
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        ``forward`` that also returns the embeddings it computed; its errors about
        ``X`` name it as ``name`` (see ``utils._embed``).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Class probability predictions, class distances from prototypes,
            and the embeddings (``compute_embeddings(X)``, single examples
            unsqueezed to a batch of one).

        Raises
        ------
        ValueError
            If the model's support holds fewer than 2 classes; ``X`` is not a tensor,
            is complex while the embedding model's parameters are real, or makes the
            embedding model raise (not ``torch.OutOfMemoryError``) while its
            examples are shaped unlike the support examples or of another dtype; the
            embedding model does not embed ``X`` to one row per example; the
            embeddings of ``X`` or their distances to the prototypes hold a NaN or
            infinite value; or the covariance holds a NaN or infinite value or is a
            float16 or bfloat16 FULL one, as after casting a fitted model, or a FULL
            one a cast of the fitted model rounded to float16 or bfloat16 (see
            ``compute_distance``).
        torch.linalg.LinAlgError
            If a FULL covariance does not factor (see ``compute_distance``).
        """
        if len(self.support) == 0 or len(self.support_embeddings) == 0:
            raise ValueError(
                "No support examples found. Protonet Model requires model support to "
                "be set with the 'update_support()' method before calling forward."
            )
        if len(self.support) == 1:
            raise ValueError(_ONE_CLASS)

        X_embed = self._embeddings(X, name)
        if X_embed.shape == torch.Size([self.emb_out_dim]):
            X_embed = X_embed.unsqueeze(dim=0)  # handle single examples
        if X_embed.dim() != 2:
            support = next(iter(self.support.values()))
            shape = X.shape[1:] if X.dim() >= support.dim() else X.shape
            fix = f"pass {name} with examples"
            if shape == support.shape[1:]:
                fix = "make it output one row per example"
            raise ValueError(
                f"The embedding model outputs shape {tuple(X_embed.shape)} for {name}, "
                f"whose examples have shape {tuple(shape)}, not one row per example; "
                f"{fix} of shape {tuple(support.shape[1:])}."
            )
        distances = self.compute_distance(
            X_embed, self.prototypes, self.covariance, _name=name
        )
        classes = self.compute_classes(distances)

        return classes, distances, X_embed

    def update_support(
        self,
        support: OrderedDict[int, torch.Tensor],
        *,
        _global_moments: bool = True,
        _name: str = "support_x",
    ) -> None:
        """
        Method to update the support examples, and all the calculations that rely on them.

        The global moments of the support embeddings (used for the OOD score)
        are computed whatever mode the caller left the model in (via
        ``train()``/``eval()``). The covariance type depends on the
        mode: ``pred_cov_type`` in eval mode, ``cov_type`` in training mode. It
        removes the record of covariances a cast rounded (see ``_apply``), and sets
        ``_fitted_weights`` to ``_weights_fingerprint()`` in eval mode, None otherwise.

        In eval mode, a class of 2**15 examples or more is embedded in chunks of
        2**14 examples starting at each multiple of 2**14, the last chunk taking the
        rest (2**14 to 2**15 - 1 examples); a smaller class, and every class in
        training mode, is embedded in one pass. For an embedding model that embeds
        each example independently of the others in its batch, the chunked
        embeddings equal those of one pass up to rounding.

        Parameters
        ----------
        support : OrderedDict
            Ordered dict containing class labels and their associated support examples.
        _global_moments : bool, optional
            Private, keyword-only. False skips the global moments; only the episode loop
            of ``EquineProtonet.train_model`` passes it.
        _name : str, optional
            Private, keyword-only. What the support examples are, named when the
            embedding model cannot read them.
        """
        # Through the model boundary: on the device and, for floating support, in the
        # embedding's dtype; embedded while the model holds its previous support.
        moved = OrderedDict(
            (
                label,
                _input_to_model(
                    x, self.embedding_model, self.device, "support_x"
                ).detach(),
            )
            for label, x in support.items()
        )

        def embedded(x: torch.Tensor) -> torch.Tensor:
            if self.training or x.dim() == 0 or len(x) < 2**15:
                return self._embeddings(x, _name)
            cuts = list(range(2**14, len(x) - 2**14 + 1, 2**14))
            return torch.cat([self._embeddings(c, _name) for c in x.tensor_split(cuts)])

        self.support_embeddings = OrderedDict(
            (label, embedded(x)) for label, x in moved.items()
        )
        self.support = moved

        self.prototypes: torch.Tensor = self.compute_prototypes()
        if _global_moments:
            self.compute_global_moments()

        if self.training is False:
            self.covariance: torch.Tensor = self.compute_covariance(
                cov_type=self.pred_cov_type
            )
        else:
            self.covariance: torch.Tensor = self.compute_covariance(
                cov_type=self.cov_type
            )
        self.__dict__.pop("_covariances_rounded_to", None)
        self._fitted_weights = None if self.training else self._weights_fingerprint()

    @icontract.require(lambda self: len(self.support_embeddings) > 0)
    def compute_global_moments(self) -> None:
        """Method to calculate the global moments of the support embeddings for use in OOD score generation"""
        embeddings = torch.cat(list(self.support_embeddings.values()))
        self.global_covariance = torch.unsqueeze(
            self.compute_covariance_by_type(self.ood_cov_type, embeddings), dim=0
        )
        self.global_covariance: torch.Tensor = self.regularize_covariance(
            OrderedDict({0: self.global_covariance}), self.ood_cov_type, "epsilon"
        )[0]
        self.global_mean: torch.Tensor = torch.mean(embeddings, dim=0)


def _require_examples_per_class(
    y: torch.Tensor,
    labels: list[int],
    part: str,
    minimum: int,
    where: str = "after the calib_frac split",
) -> None:
    """
    Refuse a class with too few examples on one side of a ``calib_frac`` split or
    in an explicit calibration set.

    Parameters
    ----------
    y : torch.Tensor
        Labels of one side.
    labels : list[int]
        Every class the model is given.
    part : str
        The side, named in the message.
    minimum : int
        The fewest examples each class needs on this side.
    where : str, optional
        Where the examples come from, named in the message.

    Raises
    ------
    ValueError
        If a class in ``labels`` has fewer than ``minimum`` examples in ``y``.
    """
    for label, rows in zip(labels, _rows_from_sort(y, labels)):
        count = int(_label_mask(y, label).sum()) if rows is None else len(rows)
        if count < minimum:
            raise ValueError(
                f"Class {_label_text(label)} has {count} {part} example(s) {where}; "
                f"it needs at least {minimum}." + _unheld_label_hint(y, label)
            )


def _require_calibration_set(
    support_x: torch.Tensor,
    labels: list[int],
    calib_x: torch.Tensor,
    calib_y: torch.Tensor,
) -> None:
    """
    Refuse an explicit calibration set that does not match the support.

    Raises
    ------
    ValueError
        If ``calib_y`` is not 1-D or not whole numbers, ``calib_x`` is not a tensor
        or has no row dimension, ``calib_x`` and ``calib_y`` differ in length,
        ``calib_x``'s rows are shaped unlike ``support_x``'s, or ``calib_y`` holds a
        label that is not in ``labels``.
    """
    _require_whole_number_labels(calib_y, None, "calib_y")
    _require_same_length(calib_x, calib_y, "calib_x", "calib_y")
    if calib_x.shape[1:] != support_x.shape[1:]:
        raise ValueError(
            f"calib_x's rows have shape {tuple(calib_x.shape[1:])} and support_x's "
            f"{tuple(support_x.shape[1:])}; give calibration examples shaped like the "
            "support."
        )
    unknown = sorted(set(torch.unique(calib_y).tolist()) - set(labels))
    if unknown:
        raise ValueError(
            f"calib_y holds label {_label_text(unknown[0])}, which support_y does not; "
            "give calibration examples of the support's classes only."
        )


###############################################
@beartype
class EquineProtonet(Equine):
    """
    A class representing an EQUINE model that utilizes protonets and (optionally) relative Mahalanobis distances
    to generate OOD and model confidence scores. This wraps any pytorch embedding neural network
    and provides the `forward`, `predict`, `save`, and `load` methods required by Equine.
    """

    temperature: torch.Tensor

    def __init__(
        self,
        embedding_model: torch.nn.Module,
        emb_out_dim: int,
        cov_type: CovType = CovType.UNIT,
        relative_mahal: bool = True,
        use_temperature: bool = False,
        init_temperature: float = 1.0,
        device: str = "cpu",
        feature_names: list[str] | None = None,
        label_names: list[str] | None = None,
        ood_distance: str = "rmd_sqrt",
        pred_cov_type: CovType | None = None,
        ood_cov_type: CovType | None = None,
        min_kde_samples: int | None = None,
        cov_reg_type: str | None = None,
    ) -> None:
        """
        EquineProtonet class constructor

        After a fit (``train_model``, ``update_support`` or ``load``), assigning a new
        value to ``relative_mahal``, to ``ood_distance`` with ``relative_mahal``, or to
        the ``pred_cov_type``, ``ood_cov_type``, ``epsilon`` or (unless
        ``pred_cov_type`` is UNIT) ``cov_reg_type`` of ``model.model`` (which
        ``model.epsilon`` and ``model.cov_reg_type`` set) makes ``forward``,
        ``predict``, ``calibrate_temperature`` and ``save`` raise ``ValueError``
        naming the setting, until ``update_support`` or ``train_model`` refits the
        covariances and outlier-score KDEs or the fitted value is assigned back.

        Parameters
        ----------
        embedding_model : torch.nn.Module
            Neural Network feature embedding model.
        emb_out_dim : int
            The number of output features from the embedding model, which the model
            head (see ``Protonet.create_model_head``) maps to as many features. A
            model whose embedding model outputs another number of features raises
            ``ValueError`` when it first embeds.
        cov_type : CovType, optional
            The type of covariance to use when training the protonet [UNIT, DIAG, FULL], by default CovType.UNIT.
        relative_mahal : bool, optional
            Use relative mahalanobis distance for OOD calculations. If false, uses standard mahalanobis distance instead, by default True.
        use_temperature : bool, optional
            Whether to use temperature scaling after training, by default False.
        init_temperature : float, optional
            What to use as the initial temperature (1.0 has no effect), by default 1.0.
        device : str, optional
            The device to train the equine model on (defaults to cpu).
        feature_names : list[str], optional
            List of strings of the names of the tabular features (ex ["duration", "fiat_mean", ...])
        label_names : list[str], optional
            List of strings of the names of the labels (ex ["streaming", "voip", ...])
        ood_distance : str, optional
            The OOD statistic, by default ``"rmd_sqrt"``. With ``relative_mahal``:
            the Mahalanobis distance to the predicted class prototype minus the
            Mahalanobis distance to the mean of the support embeddings; without
            it, the Mahalanobis distance to the predicted class prototype.
            ``"rmd_sq"``: with ``relative_mahal`` it subtracts the squared
            distances; without it, both values give the same
            scores. Both are computed without the temperature. A model file
            without this setting loads as ``"rmd_sqrt"``. With
            ``relative_mahal``, the outlier-score KDEs are fitted for the
            statistic in use: after changing ``ood_distance``, refit them with
            ``update_support`` or ``train_model`` (see above). Without it, the
            KDEs are the same for both values.
        pred_cov_type : CovType, optional
            Covariance of the class distances at prediction time; None selects the
            module default ``PRED_COV_TYPE`` (DIAGONAL). UNIT uses Euclidean
            distances and accepts classes with a single support example.
        ood_cov_type : CovType, optional
            Covariance of the distance to the global mean in the relative
            Mahalanobis OOD score; None selects the module default ``OOD_COV_TYPE``
            (DIAGONAL). The score subtracts this distance from the class distance, so
            along a direction in which this one grows faster, examples score as less
            unusual the farther they are. A UNIT ``pred_cov_type``, or a DIAGONAL one
            with a FULL ``ood_cov_type``, is the most prone to it. The best pair
            depends on the data: compare them on examples known to be OOD, or on a
            class left out of training. ``relative_mahal=False`` subtracts nothing.
        min_kde_samples : int, optional
            None (the default) fits one outlier-score KDE per class and refuses a
            class with fewer than 2 calibration examples or with OOD distances that
            are equal up to rounding: that span (largest minus smallest) at most 64
            times the machine epsilon of their dtype times the largest magnitude
            among the distances they are computed from (with ``relative_mahal``,
            the distance to the predicted class prototype and the distance to the
            mean of the support embeddings, both squared for ``"rmd_sq"``; without
            it, the distance to the predicted class prototype). An int pools
            instead: a class with fewer than ``min_kde_samples`` calibration
            examples, or whose distances are equal up to rounding (a single
            example's always are), shares one KDE fitted on every calibration
            example, and fewer than 2 calibration examples, every calibration row
            the same, or all their OOD distances equal up to rounding are refused.
            With None, a class is also refused when float64 cannot compute the
            covariance of its KDE or the covariance is below float64's smallest
            normal number. With an int, such a class with at least
            ``min_kde_samples`` calibration examples shares the KDE fitted on every
            calibration example, with a ``UserWarning`` naming the class, and that
            KDE is refused when float64 cannot compute its covariance or the
            covariance is below float64's smallest normal number.
        cov_reg_type : str, optional
            How the class covariances are regularized. None (the default) uses
            ``"shared"`` for FULL covariances and ``"epsilon"`` for the others.
            ``"epsilon"`` adds ``DEFAULT_EPSILON`` to the variances of each
            DIAGONAL or FULL class covariance. ``"shared"`` also blends each
            DIAGONAL or FULL class covariance with the covariance pooled over the
            classes, and uses a UNIT covariance as is; it needs a DIAGONAL or FULL
            ``cov_type`` or ``pred_cov_type``. A FULL covariance of a class with at
            most ``emb_out_dim`` support examples is singular: with ``"epsilon"``,
            the directions its examples do not span can dominate the distances. The
            pooled covariance spans every direction only when the support holds at
            least ``emb_out_dim`` more examples than classes.

        Raises
        ------
        ValueError
            If ``embedding_model`` is not a ``torch.nn.Module``, ``init_temperature``
            is not a float of at least ``MIN_TEMPERATURE`` (1e-3) that float32
            (float64 under a float64 default dtype) holds as a finite value,
            ``device`` is not a device this machine has, ``feature_names`` or
            ``label_names`` is not None or a list of strings, ``emb_out_dim`` is not
            a positive integer, ``relative_mahal`` or ``use_temperature`` is not True
            or False,
            or ``cov_type``, ``pred_cov_type`` or ``ood_cov_type`` is not a
            ``CovType`` member (beartype refuses these first unless Python runs
            with ``-O``). If ``ood_distance`` is not ``"rmd_sq"`` or ``"rmd_sqrt"``, or
            ``min_kde_samples`` is not None or an int of at least 1 (a bool is
            refused), the rule ``load`` applies to a model file. If
            ``cov_reg_type`` is not None, ``"epsilon"`` or ``"shared"`` (beartype
            refuses another type first unless Python runs with ``-O``), or is
            ``"shared"`` with a UNIT ``cov_type`` and ``pred_cov_type``; ``load``
            refuses a model file with such settings.
        """
        _require_init_arguments(
            embedding_model, init_temperature, device, feature_names, label_names
        )
        _positive_int(emb_out_dim, "emb_out_dim")
        _require_instance(relative_mahal, bool, "relative_mahal", "True or False")
        _require_instance(use_temperature, bool, "use_temperature", "True or False")
        _require_cov_type(cov_type)
        for value, name in (
            (pred_cov_type, "pred_cov_type"),
            (ood_cov_type, "ood_cov_type"),
        ):
            if value is not None:
                _require_cov_type(value, name)
        if min_kde_samples is not None:
            _positive_int(min_kde_samples, "min_kde_samples")
        _require_ood_distance(ood_distance)
        if cov_reg_type is not None:
            _require_cov_reg_type(
                cov_reg_type,
                cov_type,
                PRED_COV_TYPE if pred_cov_type is None else pred_cov_type,
            )
        super().__init__(
            embedding_model,
            device=device,
            feature_names=feature_names,
            label_names=label_names,
        )
        self.relative_mahal = relative_mahal
        self.ood_distance = ood_distance
        self.min_kde_samples = min_kde_samples
        self.emb_out_dim = emb_out_dim
        self.outlier_score_kde: OrderedDict[int, gaussian_kde] = OrderedDict()
        # Per label: the KDE's points, weights and bandwidth, and their grid.
        self._outlier_grids: dict[
            int, tuple[tuple[bytes, bytes, float], _OutlierGrid]
        ] = {}
        self.model_summary: dict[str, Any] = dict()
        self.use_temperature = use_temperature
        self.init_temperature = init_temperature
        self.register_buffer("temperature", _initial_temperature(self.init_temperature))

        self.model: Protonet = Protonet(
            embedding_model,
            self.emb_out_dim,
            cov_type,
            cov_reg_type,
            DEFAULT_EPSILON,
            device=device,
            pred_cov_type=pred_cov_type,
            ood_cov_type=ood_cov_type,
        )
        # Moves the temperature buffer onto the model's device.
        self.to(self.device)

    @property
    def pred_cov_type(self) -> CovType:
        """The covariance of the class distances at prediction time. Read-only."""
        return self.model.pred_cov_type

    @property
    def ood_cov_type(self) -> CovType:
        """The covariance of the distance to the global mean in the OOD score. Read-only."""
        return self.model.ood_cov_type

    @property
    def cov_type(self) -> CovType:
        """
        The covariance of the class distances in training, the model's
        ``Protonet``'s; assigning one sets it there, for the next ``train_model``.
        """
        return self.model.cov_type

    @cov_type.setter
    def cov_type(self, value: CovType) -> None:
        _require_cov_type(value)
        self.model.cov_type = value

    @property
    def cov_reg_type(self) -> str | None:
        """
        How the class covariances are regularized, the model's ``Protonet``'s (None when
        not chosen, see ``__init__``); assigning one sets it there, and a fitted model
        then refuses to predict or save until ``update_support`` or ``train_model``
        refits it (see ``__init__``).
        """
        return self.model.cov_reg_type

    @cov_reg_type.setter
    def cov_reg_type(self, value: str | None) -> None:
        self.model.cov_reg_type = value

    @property
    def epsilon(self) -> float:
        """
        What is added to the variances and squared distances, the model's
        ``Protonet``'s; assigning one sets it there, and a fitted model then
        refuses to predict or save until ``update_support`` or ``train_model``
        refits it (see ``__init__``). Assigning a value other than 0, or a number
        that float32 holds as a finite value above 0, raises ``ValueError``.
        """
        return self.model.epsilon

    @epsilon.setter
    def epsilon(self, value: object) -> None:
        self.model.epsilon = value

    @property
    def ood_distance(self) -> str:
        """
        The OOD statistic, ``"rmd_sq"`` or ``"rmd_sqrt"`` (see ``__init__``);
        assigning another value raises ``ValueError``.
        """
        return vars(self)["ood_distance"]

    @ood_distance.setter
    def ood_distance(self, value: str) -> None:
        _require_ood_distance(value)
        vars(self)["ood_distance"] = value

    @property
    def min_kde_samples(self) -> Any:
        """None or an int of at least 1 (see ``__init__``); assigning another value
        raises ``ValueError``."""
        return vars(self)["min_kde_samples"]

    @min_kde_samples.setter
    def min_kde_samples(self, value: object) -> None:
        if value is not None:
            _positive_int(value, "min_kde_samples")
        vars(self)["min_kde_samples"] = value

    @property
    def support(self) -> OrderedDict[int, torch.Tensor]:
        """
        The support examples of each class, keyed by label: the dict that
        ``get_support()`` returns, empty before the first support update.
        Read-only.
        """
        return self.model.support

    @property
    def support_embeddings(self) -> OrderedDict[int, torch.Tensor]:
        """
        The embeddings of the support examples, keyed by label; empty before the
        first support update. Read-only.
        """
        return self.model.support_embeddings

    @property
    def prototypes(self) -> torch.Tensor:
        """
        The class prototypes: the tensor that ``get_prototypes()`` returns, an
        empty tensor before the first support update. Read-only.
        """
        return self.model.__dict__.get("prototypes", torch.Tensor())

    def __getstate__(self) -> dict[str, Any]:
        """
        The state that pickling and ``copy.deepcopy`` copy: the instance dict
        without the tabulated outlier scores.
        """
        state = super().__getstate__()
        state.pop("_outlier_grids", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """
        Restore a pickled model; a pickle without ``ood_distance`` uses
        ``"rmd_sqrt"``, and one without ``min_kde_samples`` uses None.
        ``support``, ``support_embeddings``, ``prototypes``, ``cov_type``,
        ``cov_reg_type`` and ``epsilon`` entries in its instance dict are dropped:
        these names are properties that read the model's ``Protonet``. The model
        starts with no tabulated outlier scores.
        """
        state.setdefault("ood_distance", "rmd_sqrt")
        state.setdefault("min_kde_samples", None)
        for name in (
            "support",
            "support_embeddings",
            "prototypes",
            "cov_type",
            "cov_reg_type",
            "epsilon",
        ):
            state.pop(name, None)
        state["_outlier_grids"] = {}
        super().__setstate__(state)

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> EquineProtonet:
        """``Equine._apply``, run within the model's ``Protonet._cast_keeping_fit``."""
        inner = self._modules.get("model")
        fit = inner._cast_keeping_fit() if isinstance(inner, Protonet) else None
        with fit or contextlib.nullcontext():
            super()._apply(fn, recurse)
        return self

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Generates class probabilities based on the input tensor.

        Computes in the mode the caller left the model in (via
        ``train()``/``eval()``), with autograd.

        Parameters
        ----------
        X : torch.Tensor
            The input tensor for generating predictions.

        Returns
        -------
        torch.Tensor
            Class probabilities: the softmax of the negated distances to the
            class prototypes, with the distances divided by ``temperature``
            first when ``use_temperature`` is True. In eval mode, equal to
            ``predict(X).classes``.

        Raises
        ------
        ValueError
            If ``X`` is empty, the model's support holds fewer than 2 classes, a
            setting was assigned after the fit (see ``__init__``), the embeddings
            of ``X`` or their distances to the prototypes hold a NaN or infinite value,
            or the ``pred_cov_type`` covariances hold one or, FULL, are float16 or
            bfloat16, as after casting a fitted model, or were rounded to either by a
            cast of the fitted model (see ``Protonet.compute_distance``).
            If ``X`` is float64 on MPS and the embedding model has no parameters,
            or is input the model cannot use (see ``Equine``).
            With ``use_temperature``, if the temperature is not a floating-point
            tensor of shape (1,) holding a finite value above 0, or the distances
            divided by it overflow (see ``utils._divided_by_temperature``).
        torch.linalg.LinAlgError
            If a FULL covariance does not factor (see ``Protonet.compute_distance``).
        """
        _require_examples(X, "forward")
        self._require_fitted_settings("forward")
        preds, dists = self.model(X)
        if self.use_temperature:
            scaled = _divided_by_temperature(dists, self.temperature, "call forward")
            preds = torch.softmax(torch.negative(scaled), dim=1).to(preds.dtype)
        return preds

    @torch.inference_mode(False)
    def train_model(
        self,
        dataset: TensorDataset,
        num_episodes: int,
        calib_frac: float = 0.2,
        support_size: int = 25,
        way: int = 3,
        episode_size: int = 100,
        loss_fn: Callable = torch.nn.functional.cross_entropy,
        opt_class: Callable = torch.optim.Adam,
        num_calibration_epochs: int = 2,
        calibration_lr: float = 0.01,
    ) -> dict[str, Any]:
        """
        Train or fine-tune an EquineProtonet model: the parameters that require grad,
        or the model head when none does (see ``Protonet.create_model_head``).

        Parameters
        ----------
        dataset : TensorDataset
            Input pytorch TensorDataset of training data for model, with at least
            2 classes, its inputs of shape (examples, features...).
        num_episodes : int
            The desired number of episodes to use for training.
        calib_frac : float, optional
            Fraction of given training data to reserve for model calibration,
            strictly between 0 and 1, by default 0.2.
        support_size : int, optional
            Number of support examples to generate for each class, by default 25.
        way : int, optional
            Number of classes to train on per episode, from 2 to the number of
            classes in ``dataset`` when ``num_episodes`` is positive, by default 3.
        episode_size : int, optional
            Upper bound on the number of query examples per episode, each class
            contributing up to ``episode_size // way``; at least ``way`` when
            ``num_episodes`` is positive, by default 100.
        loss_fn : Callable, optional
            A pytorch loss function, eg., torch.nn.CrossEntropyLoss(), by default torch.nn.functional.cross_entropy.
        opt_class : Callable, optional
            A pytorch optimizer, e.g., torch.optim.Adam, by default torch.optim.Adam.
        num_calibration_epochs : int, optional
            The desired number of epochs to use for temperature scaling, at least 0
            (0 leaves the temperature at ``init_temperature``), by default 2.
        calibration_lr : float, optional
            Learning rate for temperature scaling, a finite float above 0, by
            default 0.01.

        Returns
        -------
        dict[str, Any]
            ``"train_summary"``: the training summary (also kept as
            ``self.train_summary``); ``"calib_x"`` and ``"calib_y"``: the held
            out calibration data and labels as split from ``dataset`` (on its
            device and in its dtypes, without autograd history; the copies of the
            examples, and of labels off the CPU, that the model moves to its device
            are internal); ``"train_loss"``: a list of
            floats holding each episode's loss in episode order, kept in float32
            on the loss's device or, from the first float64 loss on, in float64 on
            that loss's device, and read once after the last episode (empty when
            no episode ran).

        Raises
        ------
        ValueError
            If ``num_episodes`` is not an int (a bool is refused); ``support_size`` is
            not an int of at least 2; ``calib_frac`` is not strictly between 0 and 1;
            ``num_calibration_epochs`` is not an int of at least 0 (a bool is refused)
            or ``calibration_lr`` is not a finite float above 0 or is too large for the
            temperature's dtype (see ``calibrate_temperature``), whether or not
            ``use_temperature`` is set; ``loss_fn`` or ``opt_class`` is not callable
            (beartype refuses it first unless Python runs with ``-O``); ``dataset`` is
            not a ``TensorDataset``; the inputs of ``dataset`` have fewer than 2
            dimensions or are complex while the model's parameters are real;
            ``dataset`` has fewer than 2 classes, or its labels are complex, not 1-D,
            not whole numbers, or on another device than its inputs and not on the
            CPU; if ``num_episodes`` is positive and ``way`` is not an
            int between 2 and the number of classes, or ``episode_size`` is not an int
            of at least ``way``; or if the ``calib_frac`` split leaves a class with
            fewer than 2 calibration examples (with ``min_kde_samples`` None; otherwise
            such a class shares the pooled KDE) or too few training examples (more than
            ``support_size`` when ``num_episodes`` is positive, ``support_size``
            otherwise); or, with ``use_temperature``, if ``init_temperature`` is not
            one the constructor accepts (``model.init_temperature = 1.0`` is); the
            model is then unchanged. An ``int`` ``calib_frac``, or an
            ``int`` or bool ``calibration_lr``, raises it under ``python -O`` only.
            Also, if the inputs of ``dataset`` are input the model cannot use in
            another way (see ``Equine``), training made a parameter NaN or infinite,
            a covariance or a distance from an embedding to a prototype is NaN or
            infinite, a calibration example's embedding or OOD distance holds a NaN
            or infinite value; with ``min_kde_samples`` None, a class's calibration
            examples all have the same OOD distance up to rounding, or float64
            cannot compute the covariance of their KDE or it is below float64's
            smallest normal number; with it set, the calibration examples are fewer
            than 2 in all, are all one row, or have OOD distances all equal up to
            rounding, or a class shares the KDE fitted on every calibration example
            and float64 cannot compute that KDE's covariance or it is below float64's
            smallest normal number (see ``min_kde_samples``). The model is then
            untrained (see Notes).
            If ``dataset``'s inputs are float64 on MPS and the embedding model has
            no parameters; the model is then unchanged.
        torch.linalg.LinAlgError
            If a FULL covariance does not factor (see ``Protonet.compute_distance``);
            the model is then untrained.
        beartype.roar.BeartypeCallHintParamViolation
            If ``calib_frac`` or ``calibration_lr`` is not a float (an ``int``
            included, and a bool ``calibration_lr``), or ``num_calibration_epochs``
            is not an int, while contracts are on.

        Warns
        -----
        UserWarning
            With ``min_kde_samples`` set, once the pooled KDE fits, once per class
            whose own outlier-score KDE is refused (see ``min_kde_samples``), naming
            the class and the refusal; the class shares the pooled KDE.

        Notes
        -----
        If anything raises after the argument checks (an episode, the support
        update, the outlier-score fit, the temperature calibration or the train
        summary), ``KeyboardInterrupt`` included, the error propagates and the model
        is untrained: it has no support and no outlier-score KDEs, and every module
        is in eval mode. ``forward``, ``predict``, ``calibrate_temperature`` and
        ``save`` then refuse it until ``update_support`` or a ``train_model`` call
        returns. The weights keep the optimizer steps taken before the error.
        Runs with autograd on under the caller's grad or inference mode, also on
        inputs created under it (see ``Equine``).
        """
        if type(num_episodes) is not int:
            raise ValueError(
                "num_episodes must be an int (not a bool), 0 to fit only the support; "
                f"got {type(num_episodes).__name__}."
            )
        if _positive_int(support_size, "support_size") < 2:
            raise ValueError(
                f"support_size must be at least 2, got {support_size}: the support's "
                "diagonal covariance needs 2 examples per class."
            )
        _require_fraction(calib_frac, "calib_frac")
        _require_calibration_settings(
            num_calibration_epochs, calibration_lr, self.temperature.dtype
        )
        restart = None
        if self.use_temperature:
            restart = _initial_temperature(
                self.init_temperature, "model.init_temperature"
            )
        _require_instance(loss_fn, Callable, "loss_fn", _LOSS_EXAMPLE)
        _require_instance(
            opt_class,
            Callable,
            "opt_class",
            "an optimizer class or factory, such as torch.optim.Adam",
        )
        if not isinstance(dataset, TensorDataset):
            raise ValueError(
                "dataset must be a TensorDataset(inputs, labels); got "
                f"{type(dataset).__name__}."
            )
        X, Y = dataset[:]
        _require_rows(X, "dataset inputs")
        _require_tensor(Y, "dataset labels", real=True)
        _require_one_device(X, Y, "dataset inputs", "dataset labels", cpu=True)
        labels = torch.unique(Y).tolist()
        if len(labels) < 2:
            raise ValueError(
                f"dataset must hold at least 2 classes, got {len(labels)}."
            )
        _require_whole_number_labels(Y, labels, "dataset labels")
        if num_episodes > 0:
            if type(way) is not int or not 2 <= way <= len(labels):
                raise ValueError(
                    f"way must be between 2 and the number of classes ({len(labels)}) "
                    f"when num_episodes is positive, got {way}."
                )
            if type(episode_size) is not int or episode_size < way:
                raise ValueError(
                    f"episode_size must be at least way ({way}) when num_episodes "
                    f"is positive, got {episode_size}."
                )

        self.validate_feature_label_names(X.shape[-1], len(labels))

        train_x, calib_x, train_y, calib_y = stratified_train_test_split(
            X.detach(), Y.detach(), test_size=calib_frac
        )
        episode_queries = 1 if num_episodes > 0 else 0
        _require_examples_per_class(
            train_y, labels, "training", support_size + episode_queries
        )
        if self.min_kde_samples is None:
            _require_examples_per_class(calib_y, labels, "calibration", 2)

        # Episodes and the support are sampled from train_x/train_y on the
        # dataset's device and cross to self.device at the model boundary. The
        # model uses the calibration examples on self.device and the calibration
        # labels on the CPU or self.device; the caller's are returned.
        model_calib_x = _input_to_model(
            calib_x, self.embedding_model, self.device, "dataset"
        )
        model_calib_y = calib_y
        if calib_y.device.type != "cpu":
            model_calib_y = calib_y.to(self.device)

        head = self.model.model_head
        frozen = not any(p.requires_grad for p in self.parameters())
        try:
            self.train()
            if frozen:
                head.requires_grad_(True)

            if restart is not None:
                # init_temperature in _temperature_dtype of the buffer's dtype.
                dtype = _temperature_dtype(self.temperature.dtype)
                self.temperature = restart.to(dtype).to(self.temperature.device)

            optimizer = opt_class(self.parameters())

            sampler = _EpisodeSampler(train_x, train_y)
            train_loss = torch.zeros(
                max(num_episodes, 0), dtype=torch.float32, device=self.device
            )
            for episode in tqdm(range(num_episodes)):
                optimizer.zero_grad()

                support, episode_x, episode_y = sampler.sample(
                    support_size, way, episode_size
                )
                # Episodes read only the prototypes and the covariance; the
                # global moments are computed by the full-support update below.
                self.model.update_support(
                    support, _global_moments=False, _name="dataset"
                )

                try:
                    _, dists = self.model(episode_x, _name="dataset")
                except (ValueError, torch.linalg.LinAlgError):  # type: ignore
                    # A non-finite parameter raises ValueError here, naming it.
                    _require_finite_parameters(self, "EquineProtonet.train_model")
                    raise
                loss_value = loss_fn(
                    torch.neg(dists).to(self.device), episode_y.to(self.device)
                )
                loss_value.backward()
                optimizer.step()
                value = loss_value.detach()
                if train_loss.dtype != torch.float64:
                    train_loss = train_loss.to(value.device)
                if value.dtype == torch.float64:
                    train_loss = train_loss.double()
                train_loss[episode] = value.to(train_loss.device)
            _require_finite_parameters(self, "EquineProtonet.train_model")

            self.eval()
            full_support = generate_support(
                train_x,
                train_y,
                support_size,
                selected_labels=labels,
            )

            # Embedded without autograd: the result carries no graph.
            with torch.no_grad():
                self.model.update_support(
                    full_support, _name="dataset"
                )  # update support with final selected examples

            # The OOD-calibration pass records no autograd graph.
            with torch.no_grad():
                pred_probs, dists, X_embed = self.model._forward_with_embeddings(
                    model_calib_x, "dataset"
                )
                ood_dists, magnitudes = self._ood_dist_and_magnitude(
                    X_embed, pred_probs, dists, "dataset"
                )
                self._fit_outlier_scores(
                    ood_dists, model_calib_y, magnitudes, model_calib_x
                )

            if self.use_temperature:
                self.calibrate_temperature(
                    model_calib_x, model_calib_y, num_calibration_epochs, calibration_lr
                )

            date_trained = datetime.now().strftime("%m/%d/%Y, %H:%M:%S")
            self.train_summary: dict[str, Any] = generate_train_summary(
                self, train_y, date_trained
            )
            return_dict: dict[str, Any] = dict()
            return_dict["train_summary"] = self.train_summary
            return_dict["calib_x"] = calib_x
            return_dict["calib_y"] = calib_y
            return_dict["train_loss"] = train_loss.tolist()
            return return_dict
        except BaseException:
            self.eval()
            self.model.support = OrderedDict()
            self.model.support_embeddings = OrderedDict()
            fitted = ("prototypes", "covariance", "global_mean", "global_covariance")
            for name in fitted:
                self.model.__dict__.pop(name, None)
            self.outlier_score_kde, self._outlier_grids = OrderedDict(), {}
            raise
        finally:
            if frozen:
                head.requires_grad_(False)

    def _fit_settings(self) -> dict[str, tuple[Any, Any]]:
        """
        Each setting the covariances and outlier-score KDEs depend on, by name, as its
        value and the part of it the fit uses: ``relative_mahal``, ``ood_distance``
        with it, and the ``pred_cov_type``, ``ood_cov_type``, ``epsilon`` and (unless
        ``pred_cov_type`` is UNIT) ``cov_reg_type`` of the model's ``Protonet``.
        """
        model, mahal = self.model, self.relative_mahal
        unit = model.pred_cov_type == CovType.UNIT
        return {
            "relative_mahal": (mahal, mahal),
            "ood_distance": (self.ood_distance, mahal and self.ood_distance),
            "model.model.pred_cov_type": (model.pred_cov_type, model.pred_cov_type),
            "model.model.ood_cov_type": (model.ood_cov_type, model.ood_cov_type),
            "model.model.cov_reg_type": (
                model.cov_reg_type,
                "epsilon" if unit else model._cov_reg_type_for(model.pred_cov_type),
            ),
            "model.model.epsilon": (model.epsilon, model.epsilon),
        }

    def _require_fitted_settings(self, method: str) -> None:
        """
        Raise ``ValueError`` when the part the fit uses of a setting of
        ``_fit_settings()`` differs from that part when the outlier-score KDEs were
        last fitted, naming each setting whose value differs; a model whose KDEs were
        never fitted passes.
        """
        now = self._fit_settings()
        fitted = vars(self).get("_fitted_settings", now)
        if any(fitted[name][1] != used for name, (_, used) in now.items()):
            changed = [
                name for name, (value, _) in now.items() if fitted[name][0] != value
            ]
            raise ValueError(
                f"EquineProtonet.{method}: {', '.join(changed)} changed after the "
                "covariances and outlier scores were fitted; refit them with "
                "update_support or train_model, or assign the value each had then."
            )

    @torch.inference_mode(False)
    def calibrate_temperature(
        self,
        calib_x: torch.Tensor,
        calib_y: torch.Tensor,
        num_calibration_epochs: int = 1,
        calibration_lr: float = 0.01,
    ) -> None:
        """
        Fine-tune the temperature on the given examples. After each optimizer step
        the temperature is clamped to at least ``MIN_TEMPERATURE`` (1e-3). A call
        that raises, ``KeyboardInterrupt`` included, leaves the temperature as it
        was. ``train_model`` calls this method when ``use_temperature`` is True.
        Runs with autograd on under the caller's grad or inference mode, also on
        inputs created under it (see ``Equine``).

        Calibration uses evaluation mode and restores the previous training modes.

        Parameters
        ----------
        calib_x : torch.Tensor
            Training data to be used for temperature calibration.
        calib_y : torch.Tensor
            Class labels corresponding to `calib_x`, each one of the support's
            labels.
        num_calibration_epochs : int, optional
            Number of epochs to tune temperature, at least 0 (0 leaves the
            temperature unchanged), by default 1.
        calibration_lr : float, optional
            Learning rate for temperature optimization, a finite float above 0,
            by default 0.01.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If ``num_calibration_epochs`` is not an int of at least 0 (a bool is
            refused) or ``calibration_lr`` is not a finite float above 0 (an
            ``int`` or bool ``calibration_lr`` raises it under ``python -O``
            only) or is too large for the temperature's dtype (see
            ``utils._require_calibration_settings``), ``calib_x`` is not a tensor,
            ``calib_y`` is not a real-valued one, they hold different numbers of
            rows, the model has no support, or a setting was assigned after the fit
            (see ``__init__``), before anything changes; or if ``calib_x`` is
            otherwise input the model cannot use (see ``Equine``),
            `calib_y` holds a label that is not in the support, the embeddings
            of ``calib_x`` or their distances to the prototypes hold a NaN or
            infinite value, or the ``pred_cov_type`` covariances hold one or, FULL,
            are float16 or bfloat16, as after casting a fitted model, or were rounded
            to either by a cast of the fitted model (see
            ``Protonet.compute_distance``).
            If ``calib_x`` is float64 on MPS and the embedding model has no
            parameters.
            If the temperature is not a floating-point tensor of shape (1,) holding a
            finite value above 0 (see ``utils._checked_temperature``), before
            anything changes; or an epoch made it NaN or infinite, and it is then
            restored.
        torch.linalg.LinAlgError
            If a FULL covariance does not factor (see ``Protonet.compute_distance``).
        beartype.roar.BeartypeCallHintParamViolation
            If ``num_calibration_epochs`` is not an int, or ``calibration_lr`` is
            not a float (an ``int`` or bool included), while contracts are on.
        """
        _require_calibration_settings(
            num_calibration_epochs, calibration_lr, self.temperature.dtype
        )
        _require_same_length(calib_x, calib_y, "calib_x", "calib_y")
        if len(self.model.support) == 0:
            raise ValueError(
                "No support examples found; call train_model or update_support "
                "before calibrate_temperature."
            )
        self._require_fitted_settings("calibrate_temperature")
        _checked_temperature({"temperature": self.temperature}, "calibrate")
        calib_x = _input_to_model(calib_x, self.embedding_model, self.device, "calib_x")
        targets = _labels_to_columns(calib_y, self._label_order()).to(self.device)
        # Restored if calibration raises.
        initial_temperature = self.temperature.detach().clone()
        with _eval_mode(self):
            self.temperature.requires_grad = True
            try:
                optimizer = torch.optim.Adam([self.temperature], lr=calibration_lr)
                for _ in range(num_calibration_epochs):
                    optimizer.zero_grad()
                    with torch.no_grad():
                        _, dists = self.model(calib_x, _name="calib_x")
                    dists = dists.to(self.device) / self.temperature.to(self.device)
                    loss = torch.nn.functional.cross_entropy(
                        torch.neg(dists).to(self.device), targets
                    )
                    loss.backward()
                    optimizer.step()
                    with torch.no_grad():
                        self.temperature.clamp_(min=MIN_TEMPERATURE)
                    if not bool(torch.isfinite(self.temperature).all()):
                        raise ValueError(
                            "The temperature became NaN or infinite: calibration_lr "
                            f"({calibration_lr}) is too large, or the temperature is "
                            "float16, in which Adam's eps of 1e-8 is 0. Pass a smaller "
                            "calibration_lr, such as 0.01; a float16 temperature becomes "
                            "float32 with model.temperature = model.temperature.float()."
                        )
            except BaseException:
                with torch.no_grad():
                    self.temperature.copy_(initial_temperature)
                raise
            finally:
                self.temperature.requires_grad = False

    def _fit_outlier_scores(
        self,
        ood_dists: torch.Tensor,
        calib_y: torch.Tensor,
        ood_magnitudes: torch.Tensor,
        calib_x: torch.Tensor,
    ) -> None:
        """
        Private function to fit outlier scores with a kernel density estimate (KDE).

        Replaces ``outlier_score_kde`` with one KDE per support label, keyed
        by label, in support order. With ``min_kde_samples`` None it also drops
        the tabulated outlier scores.

        Parameters
        ----------
        ood_dists : torch.Tensor
            Tensor of computed OOD distances.
        calib_y : torch.Tensor
            Tensor of class labels for `ood_dists` examples. Every class needs
            at least 2 examples when ``min_kde_samples`` is None.
        ood_magnitudes : torch.Tensor
            Per example of `ood_dists`, the largest magnitude among the distances
            its OOD distance is computed from (``_ood_dist_and_magnitude``).
        calib_x : torch.Tensor
            The `ood_dists` examples as passed to the embedding model.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If a class's OOD distances include a NaN or infinite value or are equal
            up to rounding (``_equal_up_to_rounding`` with the class's
            ``ood_magnitudes``; with ``min_kde_samples`` None), the pooled KDE is
            refused (see ``_fit_pooled_outlier_scores``), or fitting a KDE fails; no
            KDE is changed then.
        """
        if self.min_kde_samples is not None:
            self._fit_pooled_outlier_scores(ood_dists, calib_y, ood_magnitudes, calib_x)
            return
        labels = list(self.model.support_embeddings.keys())
        class_ood_dists = OrderedDict()
        for label, rows in zip(
            labels, _rows_from_sort(calib_y, [int(label) for label in labels])
        ):
            if rows is None:
                rows = _label_mask(calib_y, label)
            dists = ood_dists[rows]
            if not bool(torch.isfinite(dists).all()):
                raise ValueError(
                    f"A calibration example of class {label} has a NaN or infinite "
                    "OOD distance; fitting its outlier score needs finite values."
                )
            if _equal_up_to_rounding(dists, ood_magnitudes[rows]):
                raise ValueError(
                    f"Every calibration example of class {label} has the same OOD "
                    f"distance up to rounding ({float(dists.min())} to "
                    f"{float(dists.max())}); fitting its outlier score needs "
                    f"distances that differ by more. Give class {label} calibration "
                    "examples with different OOD distances (calib_x and calib_y, or a "
                    "larger calib_frac), or build the model with min_kde_samples to "
                    "share the pooled KDE."
                )
            class_ood_dists[label] = dists
        fitted = OrderedDict(
            (label, _outlier_kde(dists, label, share_hint=True))
            for label, dists in class_ood_dists.items()
        )
        self.outlier_score_kde = fitted
        self._fitted_settings = self._fit_settings()
        self._outlier_grids = {}

    def _fit_pooled_outlier_scores(
        self,
        ood_dists: torch.Tensor,
        calib_y: torch.Tensor,
        ood_magnitudes: torch.Tensor,
        calib_x: torch.Tensor,
    ) -> None:
        """
        Fit one KDE per class with at least ``min_kde_samples`` calibration
        examples whose OOD distances are not equal up to rounding
        (``_equal_up_to_rounding`` with the class's ``ood_magnitudes``), and share
        one KDE fitted on every calibration example among the rest and any class
        whose KDE ``_outlier_kde`` refuses; that KDE is fitted only when a class
        shares it. After every KDE fits, warn once per class whose KDE was refused,
        naming the class and the refusal.

        Raises
        ------
        ValueError
            If an OOD distance is NaN or infinite, or there are fewer than 2
            calibration examples, all their OOD distances are equal up to
            rounding (with all of ``ood_magnitudes``) or every row of ``calib_x``
            is the same, or a class shares the KDE of every calibration example and
            ``_outlier_kde`` refuses it, naming the classes that share it; no KDE is
            changed then.
        """
        if not bool(torch.isfinite(ood_dists).all()):
            raise ValueError(
                "A calibration example has a NaN or infinite OOD distance; fitting "
                "the outlier scores needs finite values. Check the embedding model's "
                "output for the calibration examples."
            )
        if (
            len(ood_dists) < 2
            or _equal_up_to_rounding(ood_dists, ood_magnitudes)
            or _same_rows(calib_x)
        ):
            raise ValueError(
                "The pooled outlier-score KDE needs at least 2 calibration examples, "
                "not all copies of one row, whose OOD distances differ by more than "
                "rounding; give more calibration examples with different inputs and "
                "OOD distances (calib_x and calib_y, or a larger calib_frac)."
            )
        assert self.min_kde_samples is not None
        own: dict[int, gaussian_kde] = {}
        refused: list[str] = []
        labels = list(self.model.support_embeddings.keys())
        for label, rows in zip(
            labels, _rows_from_sort(calib_y, [int(label) for label in labels])
        ):
            if rows is None:
                rows = _label_mask(calib_y, label)
            dists = ood_dists[rows]
            if len(dists) >= self.min_kde_samples and not _equal_up_to_rounding(
                dists, ood_magnitudes[rows]
            ):
                try:
                    own[label] = _outlier_kde(dists, label)
                except ValueError as error:
                    refused.append(f"{error} Class {label} shares the pooled KDE.")
        sharers = [label for label in labels if label not in own]
        if sharers:
            pooled = _outlier_kde(ood_dists, None, sharers=sharers)
            own.update(dict.fromkeys(sharers, pooled))
        for message in refused:
            _warn_at_caller(message)
        self.outlier_score_kde = OrderedDict((label, own[label]) for label in labels)
        self._fitted_settings = self._fit_settings()

    def _compute_outlier_scores(self, ood_dists, predictions) -> torch.Tensor:
        """
        Private function to compute OOD scores using the calculated kernel density estimate (KDE).

        Each example is scored with the KDE of its predicted label: column
        ``j`` of ``predictions`` is the ``j``-th support label. The score is the
        KDE's CDF at the example's distance, computed in float64 on the CPU and
        cast to the dtype and device of ``ood_dists``. A label's KDE is read
        from the grid kept for the label when that grid was built from the KDE's
        current points, weights and bandwidth. Otherwise ``_OutlierGrid.build``
        is given the number of examples predicted as the label: the grid it
        returns is kept and read, and when it returns None the KDE is summed
        directly.

        Parameters
        ----------
        ood_dists : torch.Tensor
            Tensor of computed OOD distances.
        predictions : torch.Tensor
            Tensor of model protonet predictions.

        Returns
        -------
        torch.Tensor
            Tensor of OOD scores for the given examples.

        Raises
        ------
        ValueError
            If a support label has no outlier-score KDE, or the KDE of a
            predicted label has more than one dimension.
        """
        label_order = self._label_order()
        missing = [
            label for label in label_order if label not in self.outlier_score_kde
        ]
        if missing:
            raise ValueError(
                f"No outlier-score KDE for support labels {missing}; refit the "
                "outlier scores with EquineProtonet.update_support."
            )
        dists = ood_dists.detach().cpu().double()
        columns = torch.argmax(predictions, dim=1).cpu()
        ood_scores = torch.zeros(len(dists), dtype=torch.float64, device="cpu")
        for column, label in enumerate(label_order):
            rows = torch.where(columns == column)[0]
            if len(rows) == 0:
                continue
            kde = self.outlier_score_kde[label]
            if kde.d != 1:
                raise ValueError(
                    f"The outlier-score KDE of support label {label} has {kde.d} "
                    "dimensions; it must have one."
                )
            data = torch.from_numpy(np.ascontiguousarray(kde.dataset[0])).double()
            weights = torch.from_numpy(kde.weights).double()
            bandwidth = float(np.sqrt(kde.covariance[0, 0]))
            grid = self._outlier_grid(label, data, weights, bandwidth, len(rows))
            if grid is not None:
                ood_scores[rows] = grid(dists[rows])
                continue
            uniform = bool((weights == weights[0]).all())
            # 1 minus the KDE's mass above each distance, for at most 2**22
            # (distance, KDE point) pairs at a time, or one distance at a time
            # for a KDE of more than 2**22 points
            for chunk in rows.split(max(1, 2**22 // len(data))):
                diff = dists[chunk, None] - data
                z = torch.where(diff == 0.0, 0.0, diff / bandwidth)
                ood_scores[chunk] = 1.0 - _upper_tail(z, weights, uniform)

        return ood_scores.to(dtype=ood_dists.dtype, device=ood_dists.device)

    def _outlier_grid(
        self,
        label: int,
        points: torch.Tensor,
        weights: torch.Tensor,
        bandwidth: float,
        rows: int,
    ) -> _OutlierGrid | None:
        """
        The tabulated CDF of the outlier-score KDE of ``label``, which has these
        float64 ``points`` and ``weights`` and this ``bandwidth``.

        Returns the grid kept for ``label`` when it was built from the same
        values; otherwise builds one with ``_OutlierGrid.build`` for ``rows``
        distances and keeps it.
        Returns None, and keeps nothing for ``label``, when ``build`` returns
        None.
        """
        grids = self._outlier_grids
        key = (points.numpy().tobytes(), weights.numpy().tobytes(), bandwidth)
        kept = grids.get(label)
        if kept is not None and kept[0] == key:
            return kept[1]
        grid = _OutlierGrid.build(points, weights, bandwidth, rows)
        if grid is None:
            grids.pop(label, None)
        else:
            grids[label] = (key, grid)
        return grid

    def _ood_dist_and_magnitude(
        self,
        X_embeddings: torch.Tensor,
        predictions: torch.Tensor,
        distances: torch.Tensor,
        name: str = "X",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Per example, the OOD distance and the largest magnitude among the distances
        it is computed from. With ``relative_mahal``, the OOD distance is the
        distance to the predicted class minus the distance to the global mean
        (``ood_distance="rmd_sqrt"``), or the difference of their squares
        (``"rmd_sq"``, whose magnitudes are those of the squares); otherwise it is
        the distance to the predicted class. A distance to the global mean that is
        NaN or infinite raises ``ValueError`` naming the examples as ``name``.
        """
        preds = torch.argmax(predictions, dim=1)
        preds = preds.unsqueeze(dim=-1)
        # Calculate (Relative) Mahalanobis Distance:
        if self.relative_mahal:
            null_distance = self.model.compute_distance(
                X_embeddings,
                self.model.global_mean,
                self.model.global_covariance,
                _name=name,
            )
            null_distance = null_distance.unsqueeze(dim=-1)
            class_distance = distances.gather(1, preds)
            if self.ood_distance == "rmd_sq":
                class_distance, null_distance = class_distance**2, null_distance**2
            ood_dist = class_distance - null_distance
            magnitude = torch.maximum(class_distance.abs(), null_distance.abs())
        else:
            ood_dist = distances.gather(1, preds)
            magnitude = ood_dist.abs()

        return torch.reshape(ood_dist, (-1,)), torch.reshape(magnitude, (-1,))

    def predict(self, X: torch.Tensor) -> EquineOutput:
        """Predict function for EquineProtonet, inherited and implemented from Equine.

        Computes in eval mode and leaves the model in the mode the caller had it in (via
        ``train()``/``eval()``); a prediction is the same whatever mode the caller left
        the model in. Every submodule's mode is restored; an embedding frozen with
        ``model.embedding_model.eval()`` during fine-tuning stays frozen.

        The OOD scores are read from a table of the CDF of each predicted class's
        outlier-score KDE. Every call reads a class's table while the class's KDE
        keeps the points, weights and bandwidth the table was built from; a table
        is not read after the class's KDE in ``outlier_score_kde`` changes. A
        call that predicts a class with no table for those values builds one when
        it predicts the class for at least one eighth as many examples as the
        table has nodes (1,024 examples always suffice), and that call takes
        longer than later calls; a call with fewer examples of the class sums its
        KDE over its points. An example's score can differ by up to 1e-13
        depending on whether an earlier call built its class's table. A KDE is
        summed over its points on every call instead when its table would need
        more than 8,192 nodes or more than 2**27 (node, point) pairs (more than
        16,384 points at 8,192 nodes), when it has a NaN or infinite point or
        weight, a negative weight, unequal weights that do not sum to 1, or a
        bandwidth that is not a positive finite number, or when its points are
        all equal and its bandwidth is too small to separate two nodes. A zero
        bandwidth scores a distance equal to a point as half that point's weight.

        Parameters
        ----------
        X : torch.Tensor
            Input tensor. It is moved to the model device and cast to the embedding
            model's parameter dtype; a float64 input to a float32 model is accepted.

        Returns
        -------
        EquineOutput
            Output object containing prediction probabilities, OOD scores and
            embeddings. Column ``j`` of the probabilities is the ``j``-th label
            of ``get_support()``; ``train_model`` and ``update_support`` put
            the labels in ascending order. Computed under ``torch.no_grad()``:
            the tensors carry no autograd graph but are ordinary tensors (not
            inference-mode tensors), which a caller can use in autograd.

        Raises
        ------
        ValueError
            If ``X`` is empty, the model's support holds fewer than 2 classes, a
            setting was assigned after the fit (see ``__init__``), its embeddings or
            their distances to the prototypes hold a NaN or infinite value, a
            support label has no outlier-score KDE, or a covariance it reads (of
            ``pred_cov_type``, and of ``ood_cov_type`` with ``relative_mahal``) holds a
            NaN or infinite value or is a float16 or bfloat16 FULL one, as after
            casting a fitted model, or a FULL one a cast of the fitted model rounded
            to float16 or bfloat16 (see ``Protonet.compute_distance``).
            If ``X`` is float64 on MPS and the embedding model has no parameters,
            or is input the model cannot use (see ``Equine``).
            With ``use_temperature``, as ``forward`` refuses the temperature.
        torch.linalg.LinAlgError
            If a FULL covariance does not factor (see ``Protonet.compute_distance``).
        """
        _require_examples(X, "predict")
        self._require_fitted_settings("predict")
        # One embedding pass, under no_grad.
        with _eval_mode(self), torch.no_grad():
            preds, dists, X_embed = self.model._forward_with_embeddings(X)
            # The temperature scales the returned class probabilities only.
            classes = preds
            if self.use_temperature:
                scaled = _divided_by_temperature(dists, self.temperature, "predict")
                classes = torch.softmax(torch.negative(scaled), dim=1).to(preds.dtype)
            ood_dist = self._ood_dist_and_magnitude(X_embed, preds, dists)[0]
            ood_scores = self._compute_outlier_scores(ood_dist, preds).to(preds.dtype)

        self.validate_feature_label_names(X.shape[-1], preds.shape[-1])

        return EquineOutput(classes=classes, ood_scores=ood_scores, embeddings=X_embed)

    def update_support(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        *args: Any,
        calib_frac: float | None = None,
        label_names: list[str] | None = None,
        calib_x: torch.Tensor | None = None,
        calib_y: torch.Tensor | None = None,
    ) -> None:
        """Function to update protonet support examples with given examples.

        Computes in eval mode and leaves the model in the mode the caller had it in (via
        ``train()``/``eval()``); it works on a freshly constructed model, which is in
        training mode. Every submodule's mode is restored; an embedding frozen with
        ``model.embedding_model.eval()`` during fine-tuning stays frozen. A class of
        2**15 support examples or more is embedded in chunks of 2**14 examples (see
        ``Protonet.update_support``); for an embedding model that embeds each example
        independently of the others in its batch, its embeddings, and the model's
        predictions, equal those of one pass up to rounding.

        Parameters
        ----------
        support_x : torch.Tensor
            Tensor containing support examples for protonet.
        support_y : torch.Tensor
            Tensor containing labels for given support examples, of at least 2
            classes.
        *args : Any
            Options passed by position are refused with a ``TypeError``; pass them
            by keyword.
        calib_frac : float
            Fraction of given support data to use for OOD calibration, strictly
            between 0 and 1. Required, keyword-only, unless ``calib_x`` is given.
        label_names : list[str], optional
            List of strings of the names of the labels (ex ["streaming", "voip", ...]).
            Keyword-only.
        calib_x : torch.Tensor, optional
            An explicit calibration set for the OOD densities, keyword-only. When
            given, all of ``support_x`` is the support and no ``calib_frac`` split is
            made.
        calib_y : torch.Tensor, optional
            Labels of ``calib_x``; given exactly when ``calib_x`` is.

        Raises
        ------
        TypeError
            If ``calib_frac`` is missing (and no ``calib_x`` is given), or an option
            is passed by position.
        ValueError
            If ``calib_frac`` is given and not strictly between 0 and 1 (an
            ``int`` ``calib_frac`` raises it under ``python -O`` only); if
            ``label_names`` is not None or a list of strings; if ``support_x`` is
            not a tensor or ``support_y`` not a real-valued one, either has no row
            dimension, or ``support_y`` does not hold one label per row of
            ``support_x`` or is on another device than ``support_x`` and not on the
            CPU; if ``support_y`` has
            fewer than 2 classes, is not 1-D or holds a label that is not a whole
            number; if only one of ``calib_x`` and ``calib_y`` is given; if
            ``calib_y`` is not 1-D, not whole numbers, not
            one label per ``calib_x`` row or holds a label ``support_y`` does not,
            or ``calib_x``'s rows are shaped unlike ``support_x``'s; if a class has
            fewer than 2 support examples (1 with a UNIT ``pred_cov_type``); or if
            ``support_x`` or ``calib_x`` is input the model cannot use (see
            ``Equine``), a covariance of the support holds a NaN or infinite value,
            or a calibration example's embedding, distance to a prototype or OOD
            distance holds one. With ``min_kde_samples`` None, also if a class has
            fewer than 2 calibration examples, all of them have the same OOD
            distance up to rounding, or float64 cannot compute the covariance of
            their KDE or it is below float64's smallest normal number; with it set,
            if the calibration examples are fewer than 2 in all, are all one row, or
            have OOD distances all equal up to rounding, or a class shares the KDE
            fitted on every calibration example and float64 cannot compute that KDE's
            covariance or it is below float64's smallest normal number (see
            ``min_kde_samples``). A failed update leaves the model as it was.
            If ``support_x`` or ``calib_x`` is float64 on MPS and the embedding
            model has no parameters.
        torch.linalg.LinAlgError
            If a FULL covariance does not factor (see ``Protonet.compute_distance``);
            the model is then as it was.
        beartype.roar.BeartypeCallHintParamViolation
            If ``calib_frac`` is not a float or None (an ``int`` included), while
            contracts are on.

        Warns
        -----
        UserWarning
            With ``min_kde_samples`` set, once the pooled KDE fits, once per class
            whose own outlier-score KDE is refused (see ``min_kde_samples``), naming
            the class and the refusal; the class shares the pooled KDE.
        """
        if args:
            raise TypeError(
                "EquineProtonet.update_support() takes calib_frac and label_names by "
                f"keyword only, but {len(args)} option(s) were given by position: "
                "call update_support(support_x, support_y, calib_frac=...), adding "
                "label_names=... by keyword."
            )
        if (calib_x is None) != (calib_y is None):
            raise ValueError("Give both calib_x and calib_y, or neither.")
        if calib_frac is None and calib_x is None:
            raise TypeError(
                "EquineProtonet.update_support() missing required keyword argument: "
                "'calib_frac'"
            )
        if calib_frac is not None:
            _require_fraction(calib_frac, "calib_frac")
        _require_names(label_names, "label_names")
        _require_same_length(support_x, support_y, "support_x", "support_y")
        _require_one_device(support_x, support_y, "support_x", "support_y", cpu=True)
        with _eval_mode(self):
            all_labels = torch.unique(support_y).tolist()
            if len(all_labels) < 2:
                raise ValueError(
                    f"support_y must hold at least 2 classes, got {len(all_labels)}."
                )
            _require_whole_number_labels(support_y, all_labels, "support_y")
            if calib_x is None or calib_y is None:
                assert calib_frac is not None
                support_x, calib_x, support_y, calib_y = stratified_train_test_split(
                    support_x, support_y, test_size=calib_frac
                )
                where, name = ("after the calib_frac split",) * 2, "support_x"
            else:
                _require_calibration_set(support_x, all_labels, calib_x, calib_y)
                where, name = ("in support_y", "in calib_y"), "calib_x"
            min_support = 1 if self.model.pred_cov_type == CovType.UNIT else 2
            _require_examples_per_class(
                support_y, all_labels, "support", min_support, where[0]
            )
            if self.min_kde_samples is None:
                _require_examples_per_class(
                    calib_y, all_labels, "calibration", 2, where[1]
                )
            # Restored if a later step raises.
            state, model_state = dict(vars(self)), dict(vars(self.model))
            try:
                if label_names is not None:
                    self.label_names = label_names
                self.validate_feature_label_names(support_x.shape[-1], len(all_labels))

                shuffled_idxs = _get_shuffle_idxs_by_class(support_y, all_labels)
                support = OrderedDict(
                    (int(label), support_x[idxs])
                    for label, idxs in shuffled_idxs.items()
                )

                # The support and the calibration pass record no autograd graph.
                with torch.no_grad():
                    self.model.update_support(support)
                    calib_x = _input_to_model(
                        calib_x, self.embedding_model, self.device, name
                    )
                    if calib_y.device.type != "cpu":
                        calib_y = calib_y.to(self.device)
                    preds, dists, X_embed = self.model._forward_with_embeddings(
                        calib_x, name
                    )
                    ood_dists, magnitudes = self._ood_dist_and_magnitude(
                        X_embed, preds, dists, name
                    )
                    self._fit_outlier_scores(ood_dists, calib_y, magnitudes, calib_x)
            except BaseException:
                vars(self).clear()
                vars(self).update(state)
                vars(self.model).clear()
                vars(self.model).update(model_state)
                raise

    def get_support(self) -> OrderedDict[int, torch.Tensor]:
        """
        Get the support examples for the model.

        Returns
        -------
        OrderedDict[int, torch.Tensor]
            The support examples for the model.

        Raises
        ------
        ValueError
            If the model has no support.
        """
        _require_support(
            self.model.support, "EquineProtonet.get_support", "train_model"
        )
        return self.model.support

    def _label_order(self) -> list[int]:
        """
        The class label of each column of ``predict``'s ``classes``: the
        support's labels, in support order.

        Returns
        -------
        list[int]
            The support's labels.
        """
        return list(self.model.support_embeddings)

    def get_prototypes(self) -> torch.Tensor:
        """
        Get the prototypes for the model (the class means of the support embeddings).

        Returns
        -------
        torch.Tensor
            The prototpes for the model.

        Raises
        ------
        ValueError
            If the model has no support.
        """
        _require_support(
            self.model.support, "EquineProtonet.get_prototypes", "train_model"
        )
        return self.model.prototypes

    def save(self, path: str | os.PathLike[str]) -> None:
        """
        Save all model parameters to a file.

        The embedding model is stored as a *recipe* (registered architecture
        name plus constructor arguments) and a ``state_dict``, so the file holds
        only data. A model head equal, dtype included, to the one
        ``Protonet.create_model_head`` builds is not stored; ``load`` builds it
        again, in the default dtype at load time.

        Parameters
        ----------
        path : str | os.PathLike[str]
            Filename to write the model.

        Raises
        ------
        ValueError
            If the support holds one class; ``model.model.cov_reg_type``, set after
            construction, is not None, ``"epsilon"`` or ``"shared"``, or is ``"shared"``
            while ``cov_type`` and ``pred_cov_type`` are both UNIT;
            ``relative_mahal`` or ``use_temperature`` is not True or False; a setting
            was assigned after the fit (see ``__init__``); the support holds a class
            with fewer examples than ``pred_cov_type`` needs (2, or 1 when it is
            UNIT); the embedding model raises on the first example of a class of the
            support; the support's classes hold examples of different shapes; the
            outlier-score KDEs and the support hold different labels; the
            embedding model is not a registered architecture; an outlier-score KDE
            has unequal weights; ``model.epsilon`` is not 0, or a number that
            float32 holds as a finite value above 0, ``min_kde_samples`` is not
            None or an int of at least 1 (only a pickle can hold such a value),
            ``emb_out_dim`` is not ``model.model.emb_out_dim``, or
            ``model.model.cov_type`` is not a ``CovType``; ``feature_names`` or
            ``label_names`` is a string; its
            ``train_summary`` is not a dictionary whose ``modelType`` is the name of
            its class; its temperature is not a finite value above 0; a
            tensor of the model head holds a NaN or infinite value; the model
            holds a value a model file does not store (see ``equine._model_file``);
            or the floating and complex parameters and persistent buffers of the
            embedding model and head in eval mode, or the support, differ from the
            last eval-mode fit's (``update_support``, ``train_model`` or ``load``),
            or no such fit is recorded. A cast of the model or of ``model.model``
            records the cast values when they were those of the fit. Nothing is written.
        RuntimeError
            If the model has no support examples (neither ``train_model`` nor
            ``update_support`` has run).
        """
        _require_path(path, "path")
        if len(self.model.support) == 0:
            raise RuntimeError(
                "The model has no support examples to save; call train_model or "
                "update_support first."
            )
        if len(self.model.support) == 1:
            raise ValueError(_ONE_CLASS)
        if self.model.cov_reg_type is not None:
            repair = "set model.model.cov_reg_type to 'epsilon', then save."
            _require_cov_reg_type(
                self.model.cov_reg_type,
                self.model.cov_type,
                self.model.pred_cov_type,
                name="model.model.cov_reg_type",
                unknown_repair="set it to 'epsilon' or 'shared', then save.",
                unknown_unit_repair=repair,
                unit_repair=repair,
            )
        for flag in ("relative_mahal", "use_temperature"):
            if not isinstance(getattr(self, flag), bool):
                raise _model_file._cannot_save(
                    f"model.{flag}",
                    f"is not True or False; set model.{flag} to True or False, then "
                    "save",
                )
        self._require_fitted_settings("save")
        _require_epsilon(
            self.model.epsilon,
            "Cannot save: model.epsilon",
            "assign 0 or such a number, refit with EquineProtonet.update_support or "
            "train_model, then save.",
        )
        if self.min_kde_samples is not None:
            try:
                _positive_int(self.min_kde_samples, "model.min_kde_samples")
            except ValueError as err:
                raise ValueError(
                    f"Cannot save: {err} Assign None or such an int, then save."
                ) from err
        _require_size_copy(self, "emb_out_dim", self.model.emb_out_dim)
        _require_cov_type(self.model.cov_type, "Cannot save: model.model.cov_type")
        need = 1 if self.model.pred_cov_type == CovType.UNIT else 2
        for label, rows in self.model.support.items():
            if len(rows) < need:
                raise _model_file._cannot_save(
                    "the support",
                    f"holds {len(rows)} example(s) of class {label}; pred_cov_type "
                    f"needs at least {need} per "
                    "class; refit it with EquineProtonet.update_support",
                )
        _require_embedded_support(
            self.embedding_model,
            self.model.support,
            self.device,
            "EquineProtonet.update_support",
        )
        if set(self.outlier_score_kde) != set(self.model.support):
            raise _model_file._cannot_save(
                "outlier_score_kde",
                f"has labels {_truncate(str(sorted(self.outlier_score_kde)), 80)} and "
                f"the support {_truncate(str(sorted(self.model.support)), 80)}; refit "
                "the outlier scores with EquineProtonet.update_support",
            )
        checkpoint = self._to_checkpoint()
        _require_stored_support(checkpoint["support"], "EquineProtonet.update_support")
        _checked_temperature(checkpoint, "save")
        _require_finite_weights(checkpoint["model_head_save"], "model_head_save", True)
        fitted = self.model._fitted_weights
        with _eval_mode(self.model):
            current = self.model._weights_fingerprint()
        if fitted is None or fitted != current:
            raise _model_file._cannot_save(
                "the embedding model, model head or support",
                "differs from that of the last eval-mode fit, or no fit is recorded; "
                "refit with EquineProtonet.update_support or train_model, then save",
            )
        _model_file.write(path, checkpoint)

    def _to_checkpoint(self) -> dict[str, Any]:
        """Build the checkpoint dictionary that ``save`` writes and ``_from_checkpoint`` reads."""
        model_settings = {
            "cov_type": self.cov_type.value,
            "emb_out_dim": self.emb_out_dim,
            "use_temperature": self.use_temperature,
            "init_temperature": float(self.init_temperature),
            "relative_mahal": self.relative_mahal,
            "ood_distance": self.ood_distance,
            "device": self.device,
        }
        # pred_cov_type, ood_cov_type and epsilon are written only when not the
        # default, and cov_reg_type when it is not None or pred_cov_type is FULL.
        if self.model.pred_cov_type != PRED_COV_TYPE:
            model_settings["pred_cov_type"] = self.model.pred_cov_type.value
        if self.model.ood_cov_type != OOD_COV_TYPE:
            model_settings["ood_cov_type"] = self.model.ood_cov_type.value
        full = self.model.pred_cov_type == CovType.FULL
        if self.model.cov_reg_type is not None or full:
            model_settings["cov_reg_type"] = self.model.cov_reg_type
        if self.model.epsilon != DEFAULT_EPSILON:
            model_settings["epsilon"] = float(self.model.epsilon)
        if self.min_kde_samples is not None:
            model_settings["min_kde_samples"] = self.min_kde_samples
        # The head is stored unless it equals, dtype included, the head
        # create_model_head builds.
        head = self.model.model_head.state_dict()
        built = self.model.create_model_head(self.emb_out_dim).state_dict()
        if head.keys() == built.keys() and all(
            value.dtype == built[key].dtype and torch.equal(value.cpu(), built[key])
            for key, value in head.items()
        ):
            head = {}
        save_data: dict[str, Any] = {
            "equine_format_version": EQUINE_FORMAT_VERSION,
            **_embedding_checkpoint(self.model.embedding_model),
            "feature_names": _plain_names(self.feature_names, "feature_names"),
            "label_names": _plain_names(self.label_names, "label_names"),
            "model_head_save": head,
            "outlier_kde": {
                int(label): _kde_to_state(kde, f"outlier_score_kde[{label}]")
                for label, kde in self.outlier_score_kde.items()
            },
            "settings": model_settings,
            "support": {
                int(label): x.detach() for label, x in self.model.support.items()
            },
            "temperature": self.temperature,
            "train_summary": _plain_train_summary(
                self.train_summary, type(self).__name__
            ),
        }
        return save_data

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        device: str | None = None,
        *,
        embedding_model: torch.nn.Module | None = None,
    ) -> Self:
        """
        Load a previously saved EquineProtonet model.

        Loading runs no code from the file: it is a safetensors file (see
        ``utils.load_checkpoint``) and the embedding model is rebuilt from its recipe
        through the architecture registry. The model head takes the weights in the
        file's ``model_head_save``, in their stored dtypes; when it is empty, the head
        stays as ``Protonet.create_model_head`` builds it (the identity). The file's
        support is embedded as ``update_support`` embeds it, a class of 2**15 examples
        or more in chunks of 2**14 examples.

        Parameters
        ----------
        path : str | os.PathLike[str]
            The filename of the saved model.
        device : str | None
            The device to load the model onto. Overrides the device recorded
            in the file; by default the model lands on the saved device.
        embedding_model : torch.nn.Module | None
            Keyword-only. Use this module as the embedding architecture instead
            of rebuilding it from the file's recipe; the file's weights are
            loaded into it, and its floating-point tensors take their stored
            dtypes. A load that raises leaves its tensors, their ``.grad`` and its
            modes as they were; what its ``set_extra_state`` wrote stays.

        Returns
        -------
        EquineProtonet
            The reconstituted EquineProtonet object; its
            ``train_summary['modelType']`` is the name of ``cls``.

        Raises
        ------
        LegacyFormatError
            As ``EquineGP.load`` raises it.
        ValueError
            As ``EquineGP.load`` raises it for the file's format, TorchScript,
            architecture, ``device``, ``temperature`` and ``train_summary``, and
            for a subclass's ``__init__``. If the file's support holds one class.
            If the file's ``cov_reg_type`` is not None,
            ``"epsilon"`` or ``"shared"``, or is ``"shared"`` with a UNIT
            ``cov_type`` and ``pred_cov_type`` (a file without ``cov_reg_type``
            loads as ``"epsilon"`` when ``pred_cov_type`` is FULL and as None
            otherwise). If the file's ``settings['emb_out_dim']`` is
            not the number of features its embedding model outputs, or its
            ``model_head_save`` differs from the model head's weights in names,
            shapes or dtype kinds, or holds an integer or bool value the head's dtype
            for it cannot hold. If the file's ``settings['epsilon']`` is not 0, or a
            number that float32 holds as a finite value above 0. If a tensor of the
            file's ``model_head_save`` holds a
            NaN or infinite value, or its ``outlier_kde`` and ``support`` hold
            different labels.
        """
        model_save = _load_checkpoint_for_device(path, device)
        with _restored_on_failure(embedding_model):
            return cls._from_checkpoint(model_save, device, embedding_model)

    @classmethod
    def _from_checkpoint(
        cls,
        model_save: dict[str, Any],
        device: str | None = None,
        embedding_model: torch.nn.Module | None = None,
    ) -> Self:
        """
        Rebuild an EquineProtonet from an already-loaded checkpoint dictionary.

        Parameters
        ----------
        model_save : dict[str, Any]
            The dictionary returned by ``utils.load_checkpoint``.
        device : str | None
            Device override for the reconstituted model.
        embedding_model : torch.nn.Module | None
            Use this module as the embedding architecture instead of the file's
            recipe; the file's weights are loaded into it, and its
            floating-point tensors take their stored dtypes.

        Returns
        -------
        EquineProtonet
            The reconstituted EquineProtonet object.
        """
        # The embedding is rebuilt first.
        embedding = _rebuild_embedding(model_save, embedding_model)
        _require_entries(
            model_save,
            ("settings", "support", "train_summary", "outlier_kde", "model_head_save"),
            cls,
        )
        support = _support_from_file(model_save["support"])
        if len(support) == 0:
            raise ValueError(
                "Model file's support is empty; an EquineProtonet needs at least one "
                "labelled support example."
            )
        if len(support) == 1:
            raise ValueError(
                "Model file's support holds one class; an EquineProtonet needs at "
                "least 2. Save a model whose support holds 2 classes or more."
            )
        file_settings = model_save["settings"]
        epsilon, cov_reg_type = DEFAULT_EPSILON, None
        if isinstance(file_settings, dict):
            file_settings = dict(file_settings)
            # A file with a FULL pred_cov_type and no cov_reg_type holds a fit with
            # "epsilon".
            full = file_settings.get("pred_cov_type") == CovType.FULL.value
            cov_reg_type = file_settings.pop(
                "cov_reg_type", COV_REG_TYPE if full else None
            )
            # None is passed only to an __init__ that requires cov_reg_type.
            taken = inspect.signature(cls.__init__).parameters.get("cov_reg_type")
            if taken and (cov_reg_type is not None or taken.default is taken.empty):
                file_settings["cov_reg_type"] = cov_reg_type
            epsilon = _require_epsilon(
                file_settings.pop("epsilon", DEFAULT_EPSILON),
                "Model file's settings['epsilon']",
                _model_file._FILE_CHANGED,
            )
        pred_cov_type = (
            file_settings.get("pred_cov_type", PRED_COV_TYPE.value)
            if isinstance(file_settings, dict)
            else PRED_COV_TYPE.value
        )
        min_support = 1 if pred_cov_type == CovType.UNIT.value else 2
        for label, rows in support.items():
            if rows.shape[0] < min_support:
                raise ValueError(
                    f"Model file's support holds {rows.shape[0]} example(s) of class "
                    f"{label}; an EquineProtonet with pred_cov_type "
                    f"{_shown(pred_cov_type)} needs at least {min_support} per class. "
                    "Save the model again, or upgrade the original file again with "
                    "`python -m equine.upgrade`."
                )
        outlier_kde = _outlier_kde_from_file(model_save["outlier_kde"])
        if set(outlier_kde) != set(support):
            raise ValueError(
                "Model file's outlier_kde has labels "
                f"{_truncate(str(sorted(outlier_kde)), 80)} and its support "
                f"{_truncate(str(sorted(support)), 80)}; {_FILE_REPAIR}"
            )
        for key in ("feature_names", "label_names"):
            _require_names(model_save.get(key), f"Model file's {key}")
        head_save = model_save["model_head_save"]
        temperature = _checked_temperature(model_save)
        train_summary = _train_summary_from_file(model_save)

        settings = _checked_settings(cls, file_settings, EquineProtonet)
        # The model is built from the file's settings and then gets the file's
        # ood_distance, or "rmd_sqrt" for a file without it.
        ood_distance = settings.get("ood_distance", "rmd_sqrt")
        # emb_out_dim must be an int >= 1, not a bool.
        _positive_int(
            settings.get("emb_out_dim"), "Model file's settings['emb_out_dim']"
        )
        for key in ("cov_type", "pred_cov_type", "ood_cov_type"):
            if key not in settings:
                continue
            cov_type = settings[key]
            try:
                settings[key] = CovType(cov_type)
            except (ValueError, TypeError) as err:
                raise ValueError(
                    f"Model file's settings['{key}'] ({_shown(cov_type)}) is not "
                    f"one of {[member.value for member in CovType]}; "
                    + _model_file._FILE_CHANGED
                ) from err
        if settings.get("min_kde_samples") is not None:
            try:
                _positive_int(
                    settings["min_kde_samples"],
                    "Model file's settings['min_kde_samples']",
                )
            except ValueError as err:
                raise ValueError(
                    f"{err} Save the model again, or upgrade the original file again "
                    "with `python -m equine.upgrade`."
                ) from err
        if cov_reg_type is not None:
            file_repair = _model_file._FILE_CHANGED
            _require_cov_reg_type(
                cov_reg_type,
                settings.get("cov_type", CovType.UNIT),
                settings.get("pred_cov_type", PRED_COV_TYPE),
                name="Model file's settings['cov_reg_type']",
                unknown_repair=file_repair,
                unknown_unit_repair=file_repair,
                unit_repair=file_repair,
            )
        # Allow the user to override the saved device state dynamically
        if device is not None:
            settings["device"] = device
        else:
            _require_device(settings, hint=" (pass device= to choose another)")
        _adopt_buffer_dtypes(embedding, model_save, settings.get("device", "cpu"))

        _require_weights_dict(head_save, "model_head_save")
        supplied = embedding_model is not None
        # The first row of every class of the support is embedded on the CPU before
        # the model is built; emb_out_dim must be the first class's output width.
        try:
            embedding.to("cpu")
        except Exception as err:
            raise _unembedded_support(err, supplied) from err
        probe = _embed_first_examples(
            embedding,
            support,
            "cpu",
            lambda label, err: _unembedded_support(err, supplied, label),
        )[0]
        width = probe.shape[-1] if probe.dim() > 0 else 1
        if settings["emb_out_dim"] != width:
            raise ValueError(
                "Model file's settings['emb_out_dim'] is not the "
                f"{width} features its embedding model outputs, which the model head "
                f"takes; build the model with emb_out_dim={width}, give it its "
                "support, and save it again."
            )
        # The file's init_temperature is assigned after the build, unchecked.
        init_temperature = settings.get("init_temperature")
        try:
            eq_model = cls(embedding, **_constructor_settings(settings))
        except Exception as err:
            raise ValueError(
                f"Could not build {cls.__name__} from the model file's settings "
                f"({_truncate(_describe_error(err), 200)})."
            ) from err
        if init_temperature is not None:
            eq_model.init_temperature = init_temperature
        eq_model.ood_distance = ood_distance
        eq_model.model.cov_reg_type = cov_reg_type
        eq_model.model.epsilon = epsilon
        eq_model.temperature = temperature.to(eq_model.device)

        if head_save:
            _load_head_weights(eq_model.model.model_head, head_save)
        eq_model.eval()
        try:
            with torch.no_grad():
                eq_model.model.update_support(support)
        except Exception as err:
            raise _unembedded_support(
                err, supplied and not eq_model.model.support
            ) from err

        eq_model.feature_names = model_save.get("feature_names")
        eq_model.label_names = model_save.get("label_names")
        eq_model.outlier_score_kde = outlier_kde
        eq_model._fitted_settings = eq_model._fit_settings()
        eq_model.train_summary = {**train_summary, "modelType": cls.__name__}

        return eq_model
