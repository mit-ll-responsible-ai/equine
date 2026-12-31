# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

import contextlib
import os
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable
from itertools import chain
from typing import Any, Self

import icontract
import torch
from torch._C._nn import _parse_to
from torch.utils.data import TensorDataset

from .equine_output import EquineOutput

MIN_TEMPERATURE = 1e-3  # the smallest temperature calibration leaves


def _temperature_dtype(dtype: torch.dtype) -> torch.dtype:
    """The dtype of the temperature of a model of ``dtype``: float64 for float64 and
    complex128, float32 for any other."""
    return (
        torch.float64 if dtype in (torch.float64, torch.complex128) else torch.float32
    )


@contextlib.contextmanager
def _eval_mode(module: torch.nn.Module):
    """Run the body with ``module`` in eval mode, then restore every submodule's mode.

    The mode of every submodule is recorded and ``module.eval()`` is called. On the way
    out, each submodule whose class overrides ``train()`` is given ``train()`` with its
    recorded mode, which undoes what its ``train(False)`` did on the way in (loralib's
    ``merge_weights=True`` layers, for example, merge their LoRA weights in eval mode
    and unmerge them in training mode). Then every submodule's flag is set back
    individually (``m.training = ...``, which does not propagate). A frozen embedding
    (``model.train(); model.embedding_model.eval()``, which keeps BatchNorm statistics
    and dropout fixed while the head trains) is still frozen afterwards, and so is any
    other mix the caller set.
    """
    modes = {m: m.training for m in module.modules()}
    try:
        module.eval()
        yield
    finally:
        _restore_modes(modes)


def _restore_modes(modes: dict[torch.nn.Module, bool]) -> None:
    """Give each module of ``modes`` its mode back, as ``_eval_mode`` describes."""
    try:
        for m, training in modes.items():
            if type(m).train is not torch.nn.Module.train:
                m.train(training)
    finally:
        for m, training in modes.items():
            m.training = training


def _named_device(name: str) -> torch.device | None:
    """The device a tensor created with ``device=name`` lands on; None if this process has no such device."""
    try:
        return torch.empty(0, dtype=torch.uint8, device=name).device
    except Exception:  # by backend: AssertionError, RuntimeError or ImportError
        return None


# The tensors of a Protonet that update_support computes and predict reads.
_FIT = ("prototypes", "covariance", "global_mean", "global_covariance")


def _moved_in_its_dtype(
    x: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor], device: torch.device
) -> torch.Tensor:
    """``fn(x)`` in ``x``'s dtype, for an ``fn`` that puts tensors on ``device``; on
    the CPU when that is MPS, which has no float64."""
    if device.type == "mps":
        return x.cpu()
    moved = fn(x)
    return moved if moved.dtype == x.dtype else x.to(device)


def _apply_to_stored_tensors(
    module: torch.nn.Module,
    fn: Callable[[torch.Tensor], torch.Tensor],
    recurse: bool = True,
) -> None:
    """
    Apply ``fn`` to the tensors ``module`` keeps outside its parameters and buffers.

    ``nn.Module._apply``, which ``to``, ``cpu``, ``cuda`` and the dtype casts call,
    reaches parameters and buffers only. The model classes call this from their
    ``_apply``, after ``nn.Module._apply`` with the same ``recurse``. It applies ``fn``
    to the plain tensor attributes named in ``_FIT`` and to every tensor in ``support``
    and ``support_embeddings``.
    A ``covariance`` of one matrix per class (FULL) keeps its dtype, and is on the CPU
    when the module is on MPS.

    ``module.device`` then names the device the tensors are on (that of its
    first parameter, buffer or stored tensor): it is kept as given when it
    names that device, and otherwise becomes that device's name (``"mps:0"``
    after ``to("mps")`` from the CPU; ``"cpu"`` after ``cpu()`` or ``float()``
    on a CPU model whose ``device`` names a device this process lacks). A
    module without tensors applies ``fn`` to an empty tensor on ``device``
    instead, or on the CPU when this process lacks ``device``.
    """
    stored: list[torch.Tensor] = []
    for name in _FIT:
        value = module.__dict__.get(name)
        if isinstance(value, torch.Tensor):
            if name == "covariance" and value.dim() == 3:
                moved = _moved_in_its_dtype(value, fn, stored[0].device)
            else:
                moved = fn(value)
            setattr(module, name, moved)
            stored.append(moved)
    for name in ("support", "support_embeddings"):
        value = module.__dict__.get(name)
        if isinstance(value, dict):
            moved_dict = OrderedDict((label, fn(x)) for label, x in value.items())
            setattr(module, name, moved_dict)
            stored.extend(moved_dict.values())
    device = module.__dict__.get("device")
    if isinstance(device, str):
        named = _named_device(device)
        held = chain(
            module.parameters(recurse=recurse), module.buffers(recurse=recurse), stored
        )
        reference = next(held, None)
        if reference is None:
            probe = torch.empty(0, dtype=torch.uint8, device=named or "cpu")
            reference = fn(probe)
        if reference.device != named:
            setattr(module, "device", str(reference.device))


def _refuse_one_step_cast_off_mps(
    model: torch.nn.Module, device: torch.device | None, dtype: torch.dtype | None
) -> None:
    """
    Raise ``ValueError`` naming the two-step move when ``device`` is the CPU,
    ``dtype`` is float64 or complex128 and one of ``model``'s parameters or
    buffers is on MPS.
    """
    repairs = {
        torch.float64: "model.cpu().double()",
        torch.complex128: "model.cpu().to(torch.complex128)",
    }
    if (
        dtype in repairs
        and device is not None
        and device.type == "cpu"
        and any(
            t.device.type == "mps" for t in chain(model.parameters(), model.buffers())
        )
    ):
        name = str(dtype).removeprefix("torch.")
        raise ValueError(
            f"Cannot move this model from MPS to the CPU and cast it to {name} in one "
            "call: torch's one-step copy off MPS gives wrong values (mostly zeros) or "
            "raises an 'Undefined type' error, depending on the torch version. Move "
            f"it first, then cast: {repairs[dtype]}"
        )


def _keep_dtypes(
    module: torch.nn.Module,
    held: dict[str, torch.Tensor | None],
    rules: dict[str, Callable[[torch.dtype], torch.dtype]],
) -> None:
    """
    Called from a ``_apply`` after ``nn.Module._apply``, with ``held`` the tensors
    named in ``rules`` before it: each of them whose new dtype ``d`` has
    ``rules[name](d) != d`` becomes its held tensor cast to ``rules[name](d)``, on
    its new device.
    """
    for name, before in held.items():
        after = getattr(module, name)
        if before is not None and (dtype := rules[name](after.dtype)) != after.dtype:
            setattr(module, name, before.to(dtype).to(after.device))


class Equine(torch.nn.Module, ABC):
    """EQUINE Abstract Base Class (ABC):
    EQUINE is set up to extend torch's nn.Module to enrich it with
    a method that enables uncertainty quantification and visualization. Most
    importantly, the `.predict()` method must be outfitted to return an
    EquineOutput object that contains both the class probabilities
    *and* an out-of-distribution (ood) score.

    Parameters
    ----------
    embedding_model : torch.nn.Module
        The embedding model to use.
    head_layers : int, optional
        Stored as ``head_layers``, by default 1. No model reads it.
    device : str, optional
        The device to train the equine model on (defaults to cpu).
    feature_names : list[str], optional
        List of strings of the names of the tabular features (ex ["duration", "fiat_mean", ...])
    label_names : list[str], optional
        List of strings of the names of the labels (ex ["streaming", "voip", ...])

    Attributes
    ----------
    device : str
        The device to train the equine model on (defaults to cpu).
    embedding_model : torch.nn.Module
        The neural embedding model to enrich with uncertainty quantification. It
        cannot be replaced by another module (``AttributeError``).
    feature_names : list[str], optional
        List of strings of the names of the tabular features (ex ["duration", "fiat_mean", ...])
    head_layers : int
        The ``head_layers`` argument. No model reads it.
    label_names : list[str], optional
        List of strings of the names of the labels (ex ["streaming", "voip", ...])
    train_summary : dict[str, Any]
        A dictionary containing information about the model training.

    Raises
    ------
    TypeError
        If a subclass that does not implement every abstract method is instantiated.

    Notes
    -----
    The methods refuse input a model cannot use with ``ValueError``. They refuse
    examples that are not a tensor, and complex examples while the model's
    parameters are real. They refuse examples whose shape or dtype differs from
    that of the examples an ``EquineGP`` trained on, or else from that of the
    support examples, when the embedding model raises any error on them but
    ``torch.OutOfMemoryError``. Against the examples an ``EquineGP`` trained on,
    any two floating dtypes count as the same. Both models also refuse examples that
    their embedding model embeds to another number of rows than examples, or to rows
    with an extra dimension.
    ``EquineGP.train_model`` and ``calibrate_temperature`` refuse examples that are
    single numbers. A model that has taken in no data (in its first
    ``train_model`` or ``update_support``), and an ``EquineGP`` loaded from a file
    without ``input_example`` and without a support, pass on the embedding model's
    error as it is, and neither checks the rows that the ``X`` of ``predict``,
    ``forward`` or ``compute_embeddings`` embeds to.

    ``train_model`` runs with autograd on under the caller's ``torch.no_grad()`` or
    ``torch.inference_mode()``, also on inputs created under it. It refuses a model
    with a parameter made under ``torch.inference_mode()`` (as when the model is
    built, loaded, copied, cast or moved there), unless that parameter is one of the
    embedding model without ``requires_grad``; behind a trainable layer, such a
    parameter raises torch's ``RuntimeError``. ``copy.deepcopy(model)``, called
    outside that mode, trains in either case.

    ``train_model`` runs the embedding model in training mode, except each submodule
    that has parameters, none of them with ``requires_grad``: it runs in eval mode
    with everything in it, so that its BatchNorm statistics stay as they are and its
    dropout is off.
    """

    temperature: torch.Tensor

    def __init__(
        self,
        embedding_model: torch.nn.Module,
        head_layers: int = 1,
        device: str = "cpu",
        feature_names: list[str] | None = None,
        label_names: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.embedding_model = embedding_model
        self.head_layers = head_layers
        self.train_summary: dict[str, Any] = {
            "numTrainExamples": [],
            "dateTrained": "",
            "modelType": self.__class__.__name__,
        }
        self.device = device
        self.to(device)
        self.embedding_model.to(device)
        self.feature_names = feature_names
        self.label_names = label_names

    def _require_no_inference_parameters(self, optimizer: str = "") -> None:
        """
        Refuse to train a model with a parameter made under ``torch.inference_mode()``,
        unless it is one of the embedding model without ``requires_grad``.
        ``optimizer`` ends the message.

        Raises
        ------
        ValueError
            Naming the parameter and ``copy.deepcopy`` as the repair.
        """
        for name, parameter in self.named_parameters():
            if parameter.is_inference() and (
                parameter.requires_grad or not name.startswith("embedding_model.")
            ):
                raise ValueError(
                    f"{type(self).__name__}.train_model cannot train {name}, made under "
                    "torch.inference_mode() (the model was built, loaded, copied, cast "
                    "or moved there); outside that mode, train copy.deepcopy(model)"
                    f"{optimizer}."
                )

    def __setattr__(self, name: str, value: Any) -> None:
        """``torch.nn.Module.__setattr__``, except that replacing ``embedding_model``
        raises ``AttributeError``."""
        if name == "embedding_model" and value is not self.__dict__.get(
            "_modules", {}
        ).get(name, value):
            kind = type(self).__name__
            raise AttributeError(
                f"{kind}.embedding_model cannot be replaced: the rest of the model was "
                f"fitted on its embeddings; build a new {kind} over the new embedding "
                "model and train it."
            )
        super().__setattr__(name, value)

    def _train_unfrozen(self) -> None:
        """
        Put the model in training mode, except each submodule of the embedding model
        that has parameters and none with ``requires_grad``.
        """
        self.train()
        for module in self.embedding_model.modules():
            trainable = [p.requires_grad for p in module.parameters()]
            if trainable and not any(trainable):
                module.eval()

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> "Equine":
        """
        ``nn.Module._apply``, extended to the stored tensors listed in
        ``_apply_to_stored_tensors``.

        ``to``, ``cpu``, ``cuda`` and the dtype casts call it. ``model.to(device)``
        moves every tensor the model keeps and updates ``device`` (see
        ``_apply_to_stored_tensors``). The ``temperature`` buffer then takes
        ``_temperature_dtype`` of the dtype the cast gave it, cast from the tensor it
        held before (see ``_keep_dtypes``): float32 for a float16, bfloat16, float32
        or complex64 model, float64 for a float64 or complex128 one.
        """
        held = {n: t for n, t in self._buffers.items() if n == "temperature"}
        super()._apply(fn, recurse)
        _apply_to_stored_tensors(self, fn, recurse)
        _keep_dtypes(self, held, {"temperature": _temperature_dtype})
        return self

    def to(self, *args: Any, **kwargs: Any) -> Self:
        """
        ``nn.Module.to``. A move to the CPU with a cast to float64 or complex128,
        while a parameter or buffer is on MPS, raises ``ValueError`` naming the
        two-step move (``model.cpu().double()`` for float64) and leaves the model
        as it was.
        """
        device, dtype, _, _ = _parse_to(*args, **kwargs)
        _refuse_one_step_cast_off_mps(self, device, dtype)
        return super().to(*args, **kwargs)

    def type(self, dst_type: torch.dtype | str) -> Self:
        """
        ``nn.Module.type``. A CPU tensor type of float64 or complex128, by class
        (``torch.DoubleTensor``) or by name (``"torch.DoubleTensor"``,
        ``"torch.ComplexDoubleTensor"``), while a parameter or buffer is on MPS,
        raises ``ValueError`` naming the two-step move (``model.cpu().double()`` for
        float64) and leaves the model as it was.
        """
        if not isinstance(dst_type, torch.dtype):
            target = torch.empty(0, device="cpu").type(dst_type)
            _refuse_one_step_cast_off_mps(self, target.device, target.dtype)
        return super().type(dst_type)

    @abstractmethod
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the model. This is to preserve the usual behavior
        of torch.nn.Module.

        Parameters
        ----------
        X : torch.Tensor
            The input data.

        Returns
        -------
        torch.Tensor
            The output of the model, which depends on the subclass:
            ``EquineGP`` returns logits divided by ``temperature``, in float32
            for a float16 or bfloat16 model;
            ``EquineProtonet`` returns class probabilities, the softmax of the
            negated distances to the class prototypes, with the distances
            divided by ``temperature`` first when ``use_temperature`` is True.

        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: torch.Tensor) -> EquineOutput:
        """
        Upon implementation, predicts the class probabilities and out-of-distribution (ood) scores for the
        given input data.

        Parameters
        ----------
        X : torch.Tensor
            The input data.

        Returns
        -------
        EquineOutput
            An EquineOutput object containing the class probabilities and OOD scores.
        """
        raise NotImplementedError

    @abstractmethod
    def calibrate_temperature(
        self, calib_x: torch.Tensor, calib_y: torch.Tensor
    ) -> None:
        """
        Set ``temperature`` to the one from ``MIN_TEMPERATURE`` (1e-3) up at which the
        class probabilities of ``predict`` have the lowest NLL on the given examples,
        which should not be training examples; an ``EquineGP`` smooths their labels
        (see its ``calibrate_temperature``). Leaves out examples for which the model
        prefers another class to the label by more than 10 times the median range of its
        logits, unless they are more than 1% of the examples (and more than one).
        Computes in eval mode and restores the previous training modes.

        Parameters
        ----------
        calib_x : torch.Tensor
            The calibration examples.
        calib_y : torch.Tensor
            Their labels.

        Warns
        -----
        UserWarning
            With the number of such examples, left out or not, if any; and if an
            ``EquineProtonet`` classifies every other example correctly, or a model
            predicts them so badly that the best temperature makes the class
            probabilities nearly equal: the model then stays as it was.
        """
        raise NotImplementedError

    @abstractmethod
    def train_model(
        self, dataset: TensorDataset, *args: Any, **kwargs: Any
    ) -> dict[str, Any]:
        """
        Upon implementation, train the model on the given dataset.

        Parameters
        ----------
        dataset : TensorDataset
            TensorDataset containing the training data.
        **kwargs
            Additional keyword arguments to pass to the training function.

        Returns
        -------
        dict[str, Any]
            Dictionary containing summary training information and any other data
            Note that at least one key should be 'train_summary'
        """
        raise NotImplementedError

    @abstractmethod
    def update_support(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """
        Upon implementation, replace the model's support with examples taken from
        the given ones.

        Parameters
        ----------
        support_x : torch.Tensor
            Tensor containing the examples to take the support from.
        support_y : torch.Tensor
            Tensor containing the label of each example in ``support_x``.
        *args, **kwargs
            The options of the implementation: ``calib_frac`` and ``label_names``
            for ``EquineProtonet``, ``support_size`` for ``EquineGP``, each passed
            by keyword.
        """
        raise NotImplementedError

    @abstractmethod
    def get_support(self) -> OrderedDict[int, torch.Tensor]:
        """
        Upon implementation, returns the support examples.

        Returns
        -------
        OrderedDict[int, torch.Tensor]
            The support examples of each class, keyed by label.
        """
        raise NotImplementedError

    @abstractmethod
    def get_prototypes(self) -> torch.Tensor:
        """
        Upon implementation, returns the prototype embeddings

        Returns
        -------
        torch.Tensor
            A torch tensor of the prototype embeddings
        """
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str | os.PathLike[str]) -> None:
        """
        Upon implementation, save the model to the given file path.

        Parameters
        ----------
        path : str | os.PathLike[str]
            File path to save the model to.
        """
        raise NotImplementedError

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Self:
        """
        Upon implementation, load the model from the given file path.

        Parameters
        ----------
        path : str | os.PathLike[str]
            File path to load the model from.

        Returns
        -------
        Equine
            Loaded model object.
        """
        raise NotImplementedError

    def get_label_names(self) -> list[str] | None:
        """
        Retrieve the label names used in the model.

        Returns
        -------
        list[str] | None
            A list of label names if available; otherwise, None.
        """
        if hasattr(self, "label_names"):
            return self.label_names
        return None

    def _label_order(self) -> list[int] | None:
        """
        The class label of each column of ``predict``'s ``classes``.

        Returns
        -------
        list[int] | None
            None: column ``j`` holds label ``j``.
        """
        return None

    def get_feature_names(self) -> list[str] | None:
        """
        Retrieve the feature names used in the model.

        Returns
        -------
        list[str] | None
            A list of feature names if available; otherwise, None.
        """
        if hasattr(self, "feature_names"):
            return self.feature_names
        return None

    @icontract.require(
        lambda num_features, num_classes: num_features > 0 and num_classes > 0
    )
    def validate_feature_label_names(self, num_features: int, num_classes: int) -> None:
        """
        Validate that the feature names and label names, if provided, match the expected counts.

        Parameters
        ----------
        num_features : int
            The expected number of features.
        num_classes : int
            The expected number of classes.

        Raises
        ------
        ValueError
            If the length of `feature_names` does not match `num_features`, or
            if the length of `label_names` does not match `num_classes`.
        """
        feature_names = self.get_feature_names()
        if feature_names is not None and len(feature_names) != num_features:
            raise ValueError(
                f"The length of feature_names ({len(feature_names)}) does not match the number of data features ({num_features}). Update feature_names or set feature_names to None."
            )

        label_names = self.get_label_names()
        if label_names is not None and len(label_names) != num_classes:
            raise ValueError(
                f"The length of label_names ({len(label_names)}) does not match the number of classes ({num_classes}). Update label_names or set label_names to None."
            )
