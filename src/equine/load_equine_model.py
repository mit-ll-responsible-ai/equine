# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT


import os

import torch

from .equine import Equine
from .equine_gp import EquineGP
from .equine_protonet import EquineProtonet
from .registry import _truncate
from .utils import (
    _load_checkpoint_for_device,
    _require_path,
    _restored_on_failure,
    _train_summary_from_file,
)


def load_equine_model(
    model_path: str | os.PathLike[str],
    device: str | None = None,
    *,
    embedding_model: torch.nn.Module | None = None,
) -> Equine:
    """
    Attempt to load an EQUINE model from a file

    Parameters
    ----------
    model_path : str | os.PathLike[str]
        The path to the model file
    device : str | None
        The device to load the model onto. Overrides the device recorded in
        the file; by default the model lands on the saved device.
    embedding_model : torch.nn.Module | None
        Keyword-only. Use this module as the embedding architecture instead of
        rebuilding it from the file's recipe; the file's weights are loaded
        into it, and its floating-point tensors take their stored dtypes. A load
        that raises leaves its tensors, their ``.grad``, their
        ``requires_grad`` and its modes as they were;
        what its ``set_extra_state`` wrote stays.

    Returns
    -------
    Equine
        The loaded EQUINE model

    Raises
    ------
    LegacyFormatError
        If the file is a PyTorch archive or a pickle, as files saved by EQUINE
        0.1.x are (see ``equine.utils.load_checkpoint``); a ``ValueError``.
        Rewrite a file from EQUINE 0.1.x once with ``python -m equine.upgrade``.
    ValueError
        If ``model_path`` is not a str or os.PathLike (a file descriptor
        included), before anything is read.
        If the model type is missing or unknown, the file is not in the
        current EQUINE format, it holds a TorchScript embedding (see
        ``equine.utils.load_checkpoint``), or its recipe names an unregistered
        architecture.
        If ``device`` is unavailable here, names an
        index at or above its device count, or lacks a dtype the file holds
        (float64 on MPS: load such a file with ``device="cpu"``).

    Notes
    -----
    Loading runs no code from the file: it is a safetensors file (see
    ``utils.load_checkpoint``) and its embedding model is rebuilt through the
    architecture registry.
    """
    _require_path(model_path, "model_path")
    model_save = _load_checkpoint_for_device(model_path, device)
    model_type = _train_summary_from_file(model_save)["modelType"]
    classes: dict[str, type[EquineProtonet] | type[EquineGP]] = {
        "EquineProtonet": EquineProtonet,
        "EquineGP": EquineGP,
    }
    if model_type not in classes:
        raise ValueError(
            f"Unknown model type {_truncate(repr(model_type), 80)}; load the file with "
            "the load() of the class that saved it."
        )
    with _restored_on_failure(embedding_model):
        return classes[model_type]._from_checkpoint(model_save, device, embedding_model)
