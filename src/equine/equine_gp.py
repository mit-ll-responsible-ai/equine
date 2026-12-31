# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

import math
import os
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Sized
from datetime import datetime
from itertools import islice
from typing import Any, NoReturn, Self, cast

import icontract
import torch
from beartype import beartype
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    Dataset,
    RandomSampler,
    SequentialSampler,
    TensorDataset,
)
from torchmetrics.metric import Metric
from tqdm import tqdm

from . import _model_file
from .equine import Equine, EquineOutput, _eval_mode, _keep_dtypes
from .registry import _describe_error, _positive_int, _truncate
from .utils import (
    _FILE_REPAIR,
    _LOSS_EXAMPLE,
    EQUINE_FORMAT_VERSION,
    _adopt_buffer_dtypes,
    _adopt_stored_dtypes,
    _autocast_off,
    _checked_settings,
    _checked_temperature,
    _constructor_settings,
    _divided_by_temperature,
    _embed,
    _embedding_checkpoint,
    _embeds_support,
    _fit_temperature,
    _freeze_as_saved,
    _frozen_parameters,
    _get_shuffle_idxs_by_class,
    _in_float64,
    _initial_temperature,
    _input_to_model,
    _int_label,
    _load_checkpoint_for_device,
    _plain_names,
    _plain_train_summary,
    _rebuild_embedding,
    _require_calibration_examples,
    _require_class_indices,
    _require_device,
    _require_emb_out_dim,
    _require_embedded_support,
    _require_entries,
    _require_examples,
    _require_finite_embeddings,
    _require_finite_parameters,
    _require_finite_weights,
    _require_init_arguments,
    _require_instance,
    _require_matching_weights,
    _require_names,
    _require_one_device,
    _require_path,
    _require_rows,
    _require_same_length,
    _require_size_copy,
    _require_stored_support,
    _require_support,
    _require_whole_number_labels,
    _restart_temperature,
    _restored_on_failure,
    _set_temperature,
    _support_embeddings_from_file,
    _support_from_file,
    _train_summary_from_file,
    _unembedded_support,
    generate_train_summary,
)

# -------------------------------------------------------------------------------
# Note that the below code for
# * `_random_ortho`,
# * `_RandomFourierFeatures``, and
# * `_Laplace`
# is copied and modified from https://github.com/y0ast/DUE/blob/main/due/sngp.py
# under its original MIT license, redisplayed here:
# -------------------------------------------------------------------------------
# MIT License
#
# Copyright (c) 2021 Joost van Amersfoort
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ------------------------------------------------------------------------------
# Following the recommendation of their README at https://github.com/y0ast/DUE
# we encourage anyone using this code in their research to cite the following papers:
#
# @article{van2021on,
#   title={On Feature Collapse and Deep Kernel Learning for Single Forward Pass Uncertainty},
#   author={van Amersfoort, Joost and Smith, Lewis and Jesson, Andrew and Key, Oscar and Gal, Yarin},
#   journal={arXiv preprint arXiv:2102.11409},
#   year={2021}
# }
#
# @article{liu2020simple,
#  title={Simple and principled uncertainty estimation with deterministic deep learning via distance awareness},
#  author={Liu, Jeremiah and Lin, Zi and Padhy, Shreyas and Tran, Dustin and Bedrax Weiss, Tania and Lakshminarayanan, Balaji},
#  journal={Advances in Neural Information Processing Systems},
#  volume={33},
#  pages={7498--7512},
#  year={2020}
# }


@beartype
def _random_ortho(n: int, m: int) -> torch.Tensor:
    """
     Generate a random orthonormal matrix.

     Parameters
     ----------
     n : int
         The number of rows.
    m : int
         The number of columns.

     Returns
     -------
     torch.Tensor
         The random orthonormal matrix, on the CPU in the default dtype; it is drawn
         and factored in the dtype that the default dtype and float32 promote to.
    """
    default = torch.get_default_dtype()
    wide = torch.promote_types(default, torch.float32)
    q, _ = torch.linalg.qr(torch.randn(n, m, dtype=wide, device="cpu"))
    return q.to(default)


@beartype
class _RandomFourierFeatures(torch.nn.Module):
    """
    A private class to generate random Fourier features for the embedding model.
    """

    W: torch.Tensor
    b: torch.Tensor
    feature_scale: torch.Tensor

    def __init__(
        self,
        in_dim: int,
        num_random_features: int,
        feature_scale: float,
        length_scale: float | None = None,
    ) -> None:
        """
        Initialize the _RandomFourierFeatures module, which generates random Fourier features
        for the embedding model.

        Parameters
        ----------
        in_dim : int
            The input dimensionality.
        num_random_features : int
            The number of random Fourier features to generate.
        feature_scale : float
            The scaling factor for the random Fourier features.
        length_scale : float, optional
            The length scale of the Gaussian kernel that the features approximate;
            None uses ``sqrt(in_dim)``.
        """
        super().__init__()
        self.register_buffer("feature_scale", torch.tensor(feature_scale, device="cpu"))

        if num_random_features <= in_dim:
            W: torch.Tensor = _random_ortho(in_dim, num_random_features)
        else:
            # generate blocks of orthonormal rows which are not necessarily orthonormal
            # to each other.
            dim_left = num_random_features
            ws = []
            while dim_left > in_dim:
                ws.append(_random_ortho(in_dim, in_dim))
                dim_left -= in_dim
            ws.append(_random_ortho(in_dim, dim_left))
            W: torch.Tensor = torch.cat(ws, 1)

        feature_norm = torch.randn(W.shape, device="cpu") ** 2

        if length_scale is None:
            length_scale = math.sqrt(in_dim)
        W = W * feature_norm.sum(0).sqrt() / length_scale
        self.register_buffer("W", W)

        b: torch.Tensor = torch.empty(num_random_features, device="cpu").uniform_(
            0, 2 * math.pi
        )
        self.register_buffer("b", b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the forward pass of the _RandomFourierFeatures module.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor of shape (batch_size, in_dim).

        Returns
        -------
        torch.Tensor
            The output tensor of shape (batch_size, num_random_features).
        """
        k = torch.cos(x @ self.W + self.b)
        k = k / self.feature_scale

        return k


def _inverse_via_cholesky(a: torch.Tensor) -> torch.Tensor:
    """
    Invert the symmetric positive-definite ``a`` through its Cholesky factor and
    return the inverse averaged with its transpose, which is exactly symmetric.

    Raises
    ------
    torch.linalg.LinAlgError
        If ``a`` holds a NaN or infinite value, or is not positive definite.
    """
    if not bool(torch.isfinite(a).all()):
        raise torch.linalg.LinAlgError(  # type: ignore
            "Precision matrix inversion failed: the matrix holds NaN or "
            "infinite values."
        )
    u, info = torch.linalg.cholesky_ex(a)
    if not bool((info == 0).all()):
        raise torch.linalg.LinAlgError("Precision matrix inversion failed!")  # type: ignore
    inverse = torch.cholesky_solve(torch.eye(len(u), dtype=u.dtype, device=u.device), u)
    return (inverse + inverse.mT) / 2


def _jittered(precision: torch.Tensor) -> torch.Tensor:
    """``utils._in_float64(precision)`` plus a diagonal jitter of 1e-7."""
    wide = _in_float64(precision)
    return wide + 1e-7 * torch.eye(len(wide), dtype=wide.dtype, device=wide.device)


def _covariance_from(precision: torch.Tensor) -> torch.Tensor:
    """
    The inverse of ``_jittered(precision)``, in the dtype that ``precision``'s dtype
    and float32 promote to, on ``precision``'s device.

    Raises
    ------
    torch.linalg.LinAlgError
        As ``_inverse_via_cholesky`` does.
    """
    dtype = torch.promote_types(precision.dtype, torch.float32)
    inverse = _inverse_via_cholesky(_jittered(precision))
    return inverse.to(dtype).to(precision.device)


# The dtype each of these _Laplace buffers keeps when a cast gives it dtype d.
_KEPT_DTYPES: dict[str, Callable[[torch.dtype], torch.dtype]] = dict.fromkeys(
    ("precision", "covariance"),
    lambda d: torch.float32 if d in (torch.float16, torch.bfloat16) else d,
)
_KEPT_DTYPES["seen_data"] = lambda d: torch.int64


def _sync_seen_count(module: "_Laplace", incompatible_keys: Any) -> None:
    """``load_state_dict`` post hook: the Python ``_seen_count`` follows the loaded
    ``seen_data``, ``_wide`` is dropped and ``recompute_covariance`` is set."""
    module._seen_count = int(module.seen_data)
    module._wide = None
    module.recompute_covariance = True


class _Laplace(torch.nn.Module):
    """
    A private class to compute a Laplace approximation to a Gaussian Process (GP)
    """

    random_matrix: torch.nn.Parameter
    covariance: torch.Tensor
    # The float64 sum the training-mode forwards of a pass add to, on the CPU for a
    # model on MPS; precision is its cast.
    _wide: torch.Tensor | None = None
    # Whether training-mode forwards add their batch to the precision matrix.
    _sums_precision: bool = True
    # The tensor _set_covariance last made the covariance buffer from.
    _unrounded: torch.Tensor | None = None
    # Zero rows of the shape and dtype of the batches train_model last trained on,
    # or the input_example of the model file it was loaded from.
    _input_example: torch.Tensor | None = None

    def __init__(
        self,
        feature_extractor: torch.nn.Module,
        num_deep_features: int,
        num_gp_features: int,
        num_random_features: int,
        num_outputs: int,
        feature_scale: float,
        mean_field_factor: float,
        ridge_penalty: float = 1.0,
        length_scale: float | None = None,
    ) -> None:
        """
        Initialize the _Laplace module.

        Parameters
        ----------
        feature_extractor : torch.nn.Module
            The feature extractor module.
        num_deep_features : int
            The number of features output by the feature extractor.
        num_gp_features : int
            The number of features to use in the Gaussian process.
        num_random_features : int
            The number of random Fourier features to use.
        num_outputs : int
            The number of outputs of the model.
        feature_scale : float
            The scaling factor for the random Fourier features.
        mean_field_factor : float
            The mean-field factor for the Gaussian-Softmax approximation.
        ridge_penalty : float, optional
            The ridge penalty for the Laplace approximation.
        length_scale : float, optional
            The length scale of the kernel (see ``_RandomFourierFeatures``).
        """
        super().__init__()
        self.feature_extractor = feature_extractor
        self.mean_field_factor = mean_field_factor
        self.ridge_penalty = ridge_penalty
        self.train_batch_size = 0

        random_matrix = _random_ortho(num_deep_features, num_gp_features).T
        self.random_matrix = torch.nn.Parameter(random_matrix.contiguous())
        self.normalize: torch.nn.LayerNorm = torch.nn.LayerNorm(
            num_gp_features, device="cpu"
        )

        self.rff: _RandomFourierFeatures = _RandomFourierFeatures(
            num_gp_features, num_random_features, feature_scale, length_scale
        )
        self.beta: torch.nn.Linear = torch.nn.Linear(
            num_random_features, num_outputs, device="cpu"
        )

        self.num_data = 0
        self.register_buffer("seen_data", torch.tensor(0, device="cpu"))
        # A Python mirror of seen_data, read back from the buffer after load_state_dict.
        self._seen_count: int = 0
        self.register_load_state_dict_post_hook(_sync_seen_count)

        precision = torch.eye(num_random_features, device="cpu") * self.ridge_penalty
        self.register_buffer("precision", precision)

        self.recompute_covariance = True
        self.register_buffer("covariance", torch.eye(num_random_features, device="cpu"))

    def jl(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project features onto the GP feature space.

        Parameters
        ----------
        x : torch.Tensor
            The feature-extractor output, cast to ``random_matrix``'s dtype.

        Returns
        -------
        torch.Tensor
            The projected features.

        Raises
        ------
        ValueError
            If ``x`` is 0-d or its last dimension is not the ``emb_out_dim`` the
            model was built with.
        """
        _require_emb_out_dim(x, self.random_matrix.shape[1])
        return torch.nn.functional.linear(
            x.to(self.random_matrix.dtype), self.random_matrix
        )

    def reset_precision_matrix(self) -> None:
        """
        Reset the precision matrix to the identity matrix times the ridge penalty,
        in the dtype that the ``beta`` weights' dtype, the default dtype and float32
        promote to (on MPS, which has no float64, the precision matrix's own dtype when
        they promote to float64), and drop ``_wide``.
        """
        dtype = torch.promote_types(self.beta.weight.dtype, torch.get_default_dtype())
        dtype = torch.promote_types(dtype, torch.float32)
        if dtype == torch.float64 and self.precision.device.type == "mps":
            dtype = self.precision.dtype
        identity = torch.eye(
            self.precision.shape[0], dtype=dtype, device=self.precision.device
        )
        self.precision: torch.Tensor = identity * self.ridge_penalty
        self._wide = None
        self.seen_data: torch.Tensor = torch.tensor(0, device=self.precision.device)
        self._seen_count = 0
        self.recompute_covariance = True

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> "_Laplace":
        """
        ``nn.Module._apply``, after which the buffers named in ``_KEPT_DTYPES`` keep
        the dtypes its rules give (see ``equine._keep_dtypes``) and ``_wide`` is
        dropped.
        """
        held = {name: getattr(self, name) for name in _KEPT_DTYPES}
        super()._apply(fn, recurse)
        _keep_dtypes(self, held, _KEPT_DTYPES)
        self._wide = None
        return self

    def _refresh_covariance(self) -> None:
        """``_set_covariance(_covariance_from(precision))``."""
        self._set_covariance(_covariance_from(self.precision))

    def _set_covariance(self, unrounded: torch.Tensor) -> None:
        """
        Make the ``covariance`` buffer an ordinary contiguous tensor holding
        ``unrounded``, cast to the buffer's dtype, keep ``unrounded`` for
        ``_unrounded_covariance`` (the buffer itself when the dtypes are equal), and set
        ``recompute_covariance`` to False.
        """
        with torch.inference_mode(False):
            covariance = unrounded.to(
                self.covariance, copy=True, memory_format=torch.contiguous_format
            )
        self.covariance = covariance
        self._unrounded = (
            covariance if covariance.dtype == unrounded.dtype else unrounded
        )
        self.recompute_covariance: bool = False

    def _unrounded_covariance(self) -> torch.Tensor:
        """
        The covariance the next prediction uses, before it is cast to the
        ``covariance`` buffer's dtype: ``_covariance_from(precision)`` when
        ``recompute_covariance`` is True; otherwise the tensor ``_set_covariance``
        kept, if it casts to the buffer exactly and the buffer is not on MPS, or else
        the buffer. The module is not changed.

        Raises
        ------
        torch.linalg.LinAlgError
            As ``_covariance_from`` does.
        """
        covariance = self.covariance
        if self.recompute_covariance:
            return _covariance_from(self.precision)
        kept = self._unrounded
        if kept is None or covariance.device.type == "mps":
            return covariance
        return kept if torch.equal(kept.to(covariance), covariance) else covariance

    def set_training_params(self, num_data: int, batch_size: int) -> None:
        """
        Set the training parameters for the Laplace approximation.

        Parameters
        ----------
        num_data : int
            The total number of data points.
        batch_size : int
            The batch size to use during training.
        """
        self.num_data: int = num_data
        self.train_batch_size: int = batch_size

    def clear_training_params(self) -> None:
        """
        Set ``num_data`` and the training batch size to 0, as in a newly built
        ``_Laplace``.
        """
        self.num_data = 0
        self.train_batch_size = 0

    def mean_field_logits(
        self, logits: torch.Tensor, pred_var: torch.Tensor, mean_field_factor: float
    ) -> torch.Tensor:
        """
        Compute the mean-field logits for the Gaussian-Softmax approximation:
        ``logits`` divided by ``sqrt(1 + pred_var * mean_field_factor)``, which is
        computed in ``pred_var``'s dtype and cast to ``logits``' dtype.

        Parameters
        ----------
        logits : torch.Tensor
            The logits tensor of shape (batch_size, num_outputs).
        pred_var : torch.Tensor
            The predictive variance of each example, of shape (batch_size,): the
            diagonal of the predictive covariance matrix.
        mean_field_factor : float
            Diagonal scaling factor

        Returns
        -------
        torch.Tensor
            The mean-field logits tensor of shape (batch_size, num_outputs).
        """
        # Mean-Field approximation as alternative to MC integration of Gaussian-Softmax
        # Based on: https://arxiv.org/abs/2006.07584

        logits_scale = torch.sqrt(1.0 + pred_var * mean_field_factor)
        return logits / logits_scale.to(logits.dtype).unsqueeze(-1)

    def forward(
        self,
        x: torch.Tensor,
        support: Mapping[Any, torch.Tensor] | None = None,
        name: str = "X",
    ) -> torch.Tensor:
        """
        Compute the forward pass of the Laplace approximation to the Gaussian Process.

        Requires ``set_training_params`` to have been called.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor of shape (batch_size, num_features).
        support : Mapping[Any, torch.Tensor] | None
            The support of the model, whose examples name the expected shape when
            the feature extractor raises and ``_input_example`` is None (see
            ``utils._embed``).
        name : str
            What ``x`` is, named when the feature extractor cannot read it.

        Returns
        -------
        torch.Tensor
            The logits of shape (batch_size, num_outputs). In training mode
            they are the raw GP mean; in evaluation mode they are mean-field
            adjusted with the predictive variance.
        """
        return self._forward_with_features(x, support, name)[0]

    def _add_to_precision(self, k: torch.Tensor) -> None:
        """
        Add ``k.t() @ k`` to ``_wide``, built from ``precision`` when it is None (see
        ``utils._in_float64``); ``precision`` becomes its cast.
        """
        if self._wide is None:
            self._wide = _in_float64(self.precision)
        k = _in_float64(k)
        if k.device.type == "cpu":
            self._wide += k.t().contiguous() @ k
        else:
            self._wide.addmm_(k.t(), k)
        self.precision.copy_(self._wide)

    def _forward_with_features(
        self,
        x: torch.Tensor,
        support: Mapping[Any, torch.Tensor] | None = None,
        name: str = "X",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        ``forward`` that also returns the random Fourier features and the predictive
        variances it computed.

        The features are the output of ``rff`` (feature_extractor -> jl -> normalize ->
        rff), the same tensor ``EquineGP.compute_embeddings`` returns, except that a
        single unbatched example gets a batch dimension of one here. Requires
        ``set_training_params`` to have been called; ``EquineGP.forward``,
        ``predict`` and ``calibrate_temperature`` check that before they call it. In
        training mode the rows of ``x`` (one for a 0-d or 1-D ``x``) are checked
        against ``num_data`` before the feature extractor runs.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
            The logits ``forward(x)`` returns, the post-``rff`` features and, in eval
            mode, the predictive variance of each example, clamped to at least 0
            (None in training mode).
        """
        rows = x.shape[0] if x.dim() > 1 else 1
        if self.training and self._seen_count + rows > self.num_data:
            raise RuntimeError(
                "Did not reset precision matrix at start of epoch: it holds "
                f"{self._seen_count} of the training set's {self.num_data} rows "
                f"and this training-mode batch has {rows} more. Call "
                "model.eval() to predict or calibrate, and train with "
                "EquineGP.train_model."
            )
        f = _embed(self.feature_extractor, x, support or {}, name, self._input_example)
        f_reduc = self.normalize(self.jl(f))
        if f_reduc.dim() == 1:
            # A single unbatched example: give it a batch dimension of one.
            f_reduc = f_reduc.unsqueeze(0)

        k = self.rff(f_reduc)

        pred = self.beta(k)
        pred_var = None

        if self.training:
            # Detached: the stored precision carries no autograd graph.
            if self._sums_precision:
                self._add_to_precision(k.detach())
            # Marks any covariance cached since the last reset as stale.
            self.recompute_covariance = True
            self.seen_data += rows
            self._seen_count += rows
        else:
            if self._seen_count <= self.num_data - self.train_batch_size:
                raise RuntimeError(
                    f"seen_data ({self._seen_count}) is not above num_data "
                    f"({self.num_data}) minus train_batch_size "
                    f"({self.train_batch_size}); train the model with train_model. "
                    "load_state_dict copies seen_data, not num_data or "
                    "train_batch_size: copy a trained EquineGP with save and "
                    "EquineGP.load."
                )

            if self.recompute_covariance:
                self._refresh_covariance()

            with _autocast_off(k.device.type):
                # The diagonal of k @ covariance @ k.T * ridge_penalty, in the
                # covariance's dtype, with autocast off on k's device type.
                kc = k.to(self.covariance.dtype)
                pred_var = ((kc @ self.covariance) * kc).sum(-1) * self.ridge_penalty
            pred = self.mean_field_logits(pred, pred_var, self.mean_field_factor)
            pred_var = pred_var.clamp(min=0)

        return pred, k, pred_var


_BATCH_DTYPES = frozenset(
    {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    }
)


def _class_means(embeddings: Mapping[Any, torch.Tensor]) -> torch.Tensor:
    """The mean of each class's ``embeddings``, stacked in their order."""
    return torch.stack([e.mean(dim=0) for e in embeddings.values()])


def _row_major_batch(batch: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """The tensors of ``batch``, each contiguous, with row-major strides."""
    return [tensor.contiguous().view(-1).view(tensor.shape) for tensor in batch]


class _CPURandomSampler(RandomSampler):
    """
    ``RandomSampler(data_source, generator=generator)`` that draws on the CPU under
    any default device. Each pass draws a seed from the global CPU generator and
    seeds a CPU generator of its own with it when ``generator`` is None, draws two
    permutations of ``range(len(data_source))`` on the CPU from the generator, and
    yields the first; under the CPU default these are ``RandomSampler``'s draws.
    """

    def __iter__(self) -> Iterator[int]:
        n = len(self.data_source)
        generator = self.generator
        if generator is None:
            seed = int(
                torch.empty((), dtype=torch.int64, device="cpu").random_().item()
            )
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed)
        yield from torch.randperm(n, generator=generator, device="cpu").tolist()
        torch.randperm(n, generator=generator, device="cpu")


def _batch_loader(
    dataset: Dataset[Any],
    batch_size: int,
    shuffle: bool,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """
    ``DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False,
    generator=generator)``, with a ``_CPURandomSampler`` drawing the shuffled order.

    A ``TensorDataset``, not a subclass, of strided, non-nested tensors with at most 4
    dimensions and a dtype in ``_BATCH_DTYPES`` is read with one ``dataset[indices]``
    per batch, with row-major strides. Under the CPU default device, the batches and
    the random draws are those of that ``DataLoader``. Each iteration draws one number
    from ``generator``, or from the global generator of the default device when it is
    ``None``; a shuffled loader then draws its order on the CPU from ``generator``, or
    from a seed it draws from the global CPU generator when ``generator`` is ``None``.
    """
    if type(dataset) is TensorDataset and all(
        tensor.layout == torch.strided
        and not tensor.is_nested
        and tensor.dim() <= 4
        and tensor.dtype in _BATCH_DTYPES
        for tensor in dataset.tensors
    ):
        sampler = (
            _CPURandomSampler(dataset, generator=generator)
            if shuffle
            else SequentialSampler(dataset)
        )
        return DataLoader(
            dataset,
            sampler=BatchSampler(sampler, batch_size, drop_last=False),
            batch_size=None,
            collate_fn=_row_major_batch,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=(
            _CPURandomSampler(cast(Sized, dataset), generator=generator)
            if shuffle
            else None
        ),
        drop_last=False,
        generator=generator,
    )


_DEFAULT_NUM_RANDOM_FEATURES = 1024
# The _Laplace settings that a model file does not store.
_HEAD_SETTINGS = {"mean_field_factor": 25, "ridge_penalty": 1}
_SINGLE_NUMBERS = (
    "dataset's examples are single numbers; pass inputs of shape (examples, "
    "features), such as TensorDataset(inputs.unsqueeze(1), labels)."
)


def _require_examples_in(dataset: object) -> int:
    """
    The number of examples in ``dataset``.

    Raises
    ------
    ValueError
        If ``dataset`` has no ``len()`` or holds no example.
    """
    if not isinstance(dataset, Sized) or len(dataset) == 0:
        raise ValueError(
            "dataset must be a dataset with a len() and at least one example, such "
            f"as a TensorDataset; got {type(dataset).__name__}"
            f"{' of length 0' if isinstance(dataset, Sized) else ''}."
        )
    return len(dataset)


def _expected_laplace_state(settings: dict[str, Any]) -> dict[str, torch.Tensor]:
    """
    The ``_Laplace`` state_dict that ``EquineGP(embedding, **settings)`` builds,
    feature extractor excluded, as meta tensors (names and shapes, no data). Sizes that
    ``EquineGP`` refuses as too small get the shapes that such a model would have.

    Plain arithmetic mirroring ``EquineGP.__init__`` (which always builds ``_Laplace``
    with ``num_gp_features == emb_out_dim`` and normalized GP features),
    ``_Laplace.__init__`` and ``_RandomFourierFeatures.__init__``.
    """
    e, c, n = (
        _positive_int(settings.get(name, default), f"Model file's settings[{name!r}]")
        for name, default in (
            ("emb_out_dim", None),
            ("num_classes", None),
            ("num_random_features", _DEFAULT_NUM_RANDOM_FEATURES),
        )
    )
    shapes: dict[str, tuple[int, ...]] = {
        "random_matrix": (e, e),
        "seen_data": (),
        "precision": (n, n),
        "covariance": (n, n),
        "normalize.weight": (e,),
        "normalize.bias": (e,),
        "rff.feature_scale": (),
        "rff.W": (e, n),
        "rff.b": (n,),
        "beta.weight": (c, n),
        "beta.bias": (c,),
    }
    try:
        return {key: torch.empty(shape, device="meta") for key, shape in shapes.items()}
    except (RuntimeError, TypeError) as err:  # sizes too large to represent
        raise ValueError(
            "Model file's settings describe a model too large to represent; "
            "refusing to load."
        ) from err


def _require_covariance(covariance: torch.Tensor, saving: bool = False) -> None:
    """
    Refuse a floating-point Laplace ``covariance`` unless it is finite, exactly
    symmetric and positive definite up to rounding: with its dtype's eps times its
    Frobenius norm, the most that rounding its entries moves an eigenvalue, added to
    its diagonal, it has a Cholesky factor in float64. It raises a ValueError for a
    model file's, or, with ``saving``, a ``torch.linalg.LinAlgError`` for one about to
    be written. Whether it is the inverse of the stored precision is not checked.
    """
    wide = _in_float64(covariance)
    rounding = torch.finfo(covariance.dtype).eps * torch.linalg.matrix_norm(wide)
    eye = torch.eye(len(wide), dtype=wide.dtype, device=wide.device)
    if (
        bool(torch.isfinite(wide).all())
        and torch.equal(wide, wide.mT)
        and int(torch.linalg.cholesky_ex(wide + rounding * eye).info) == 0
    ):
        return
    if saving:
        raise torch.linalg.LinAlgError(  # type: ignore
            "The covariance is not a finite, symmetric, positive-definite matrix."
        )
    raise ValueError(
        "Model file's laplace_model_save['covariance'] is not a finite, symmetric, "
        "positive-definite matrix; " + _model_file._FILE_CHANGED
    )


def _require_trained_laplace(
    checkpoint: Mapping[str, Any], saving: bool = False
) -> None:
    """
    Refuse a checkpoint whose ``laplace_model_save`` tensors other than ``precision``
    hold a NaN or infinite value, or whose ``seen_data`` is not above ``num_data``
    minus ``train_batch_size``: with a ValueError whose repair is for a model file
    or, with ``saving``, for the model being saved. The message shows at most 80
    digits of ``num_data`` and of ``train_batch_size``.
    """
    laplace = checkpoint["laplace_model_save"]
    weights = {key: value for key, value in laplace.items() if key != "precision"}
    _require_finite_weights(weights, "laplace_model_save", saving)
    seen = int(laplace["seen_data"])
    num_data, batch_size = checkpoint["num_data"], checkpoint["train_batch_size"]
    if seen > num_data - batch_size:
        return
    retrain = "train the model again with train_model, then save."
    owner, repair = (
        ("Cannot save: ", retrain) if saving else ("Model file's ", _FILE_REPAIR)
    )
    raise ValueError(
        f"{owner}laplace_model_save['seen_data'] ({seen}) is not above its num_data "
        f"({_truncate(str(num_data), 80)}) minus its train_batch_size "
        f"({_truncate(str(batch_size), 80)}); {repair}"
    )


def _input_reference(head: "_Laplace") -> torch.nn.Module:
    """The module whose first parameter gives ``head``'s inputs their dtype: the
    embedding model if it has parameters, else ``head``."""
    embedding = head.feature_extractor
    return head if next(embedding.parameters(), None) is None else embedding


def _require_input_example(example: object, model: torch.nn.Module) -> None:
    """Refuse a model file's ``input_example`` unless it is a tensor of shape
    ``(0, ...)`` and of a dtype a model file stores, real unless the first parameter
    of ``model`` is complex."""
    if not (
        isinstance(example, torch.Tensor)
        and example.dim() > 0
        and example.shape[0] == 0
        and example.dtype in _model_file._DTYPES
        and (not example.is_complex() or next(model.parameters()).is_complex())
    ):
        raise ValueError(
            "Model file's input_example is not a tensor of shape (0, ...) and of a "
            "dtype a model file stores, real unless the model's parameters are "
            "complex; " + _FILE_REPAIR
        )


# -------------------------------------------------------------------------------
# EquineGP, below, demonstrates how to adapt that approach in EQUINE
@beartype
class EquineGP(Equine):
    """
    An example of an EQUINE model that builds upon the approach in "Spectral Norm
    Gaussian Processes" (SNGP). This wraps any pytorch embedding neural network and provides
    the `forward`, `predict`, `save`, and `load` methods required by Equine.

    Notes
    -----
    Although this model build upon the approach in SNGP, it does not enforce the spectral normalization
    and ResNet architecture required for SNGP. Instead, it is a simple wrapper around
    any pytorch embedding neural network. Your mileage may vary. ``SpectralResidualMLP``
    provides SNGP's residual blocks under spectral normalization. Once torch's
    power-iteration estimate has converged, each block keeps the distance between two
    hidden states within bounds. Its input projection and output map have no lower
    bound, and the GP's variance is not guaranteed to track how far an input is from
    the training data.

    ``train_model`` does not calibrate the class probabilities. The highest one can be
    far below the accuracy, mostly with few training examples per class. To calibrate
    them, keep some examples out of ``dataset`` and pass them to
    ``calibrate_temperature`` after each training. Calibration also changes
    ``ood_scores``, the normalized entropy of the probabilities, so a threshold for
    them has to be chosen again. It does not change ``variances``.

    >>> model.train_model(dataset, loss_fn, opt, num_epochs)
    >>> model.calibrate_temperature(calib_x, calib_y)
    """

    def __init__(
        self,
        embedding_model: torch.nn.Module,
        emb_out_dim: int,
        num_classes: int,
        num_random_features: int = _DEFAULT_NUM_RANDOM_FEATURES,
        init_temperature: float = 1.0,
        device: str = "cpu",
        feature_names: list[str] | None = None,
        label_names: list[str] | None = None,
        *,
        length_scale: float | None = None,
    ) -> None:
        """
        Initialize the EquineGP model.

        Parameters
        ----------
        embedding_model : torch.nn.Module
            Neural Network feature embedding. The GP multiplies its output by a matrix
            that is orthogonal in a new model and is trained with it, if ``opt`` holds
            it, also over a frozen ``embedding_model``.
        emb_out_dim : int
            The number of deep features from the feature embedding, at least 3.
        num_classes : int
            The number of output classes this model predicts, at least 2.
        num_random_features : int
            The dimension of the output of the RandomFourierFeatures operation
        init_temperature : float, optional
            What to use as the initial temperature (1.0 has no effect).
        device : str, optional
            The device to train the equine model on ('cpu', 'cuda' or 'mps';
            defaults to cpu).
        feature_names : list[str], optional
            List of strings of the names of the tabular features (ex ["duration", "fiat_mean", ...])
        label_names : list[str], optional
            List of strings of the names of the labels (ex ["streaming", "voip", ...])
        length_scale : float, optional
            Keyword-only. The length scale of the GP's Gaussian kernel, which compares
            projected embeddings with a norm of about ``sqrt(emb_out_dim)``; None uses
            ``sqrt(emb_out_dim)``, which suits wide embeddings, such as those of a
            pretrained encoder. For narrow embeddings, or classes that are easy to
            separate, a shorter one such as ``emb_out_dim**0.5 / 2`` can separate OOD
            examples better. With one that is too short for the data, new examples look
            unrelated to the training data and their predictions are close to guesses. A
            model file holds the kernel, which ``load`` restores.

        Raises
        ------
        ValueError
            If ``embedding_model`` is not a ``torch.nn.Module`` (beartype refuses it
            first unless Python runs with ``-O``). If ``emb_out_dim``,
            ``num_classes`` or ``num_random_features`` is not a positive integer,
            ``emb_out_dim`` is below 3, or ``num_classes`` is 1. If ``init_temperature``
            is not a float of at least ``MIN_TEMPERATURE`` (1e-3) that float32
            (float64 under a float64 default dtype) holds as a finite value,
            ``device`` is not a device this machine has, or ``feature_names`` or
            ``label_names`` is not None or a list of strings. If ``length_scale`` is
            not None or a float from 1e-6 to 1e6 (beartype refuses another type first
            unless Python runs with ``-O``).
        """
        _require_init_arguments(
            embedding_model, init_temperature, device, feature_names, label_names
        )
        _positive_int(emb_out_dim, "emb_out_dim")
        if emb_out_dim < 3:
            raise ValueError(
                f"emb_out_dim must be at least 3, got {emb_out_dim}: normalization maps "
                "nearly all embeddings of 1 or 2 features to one or two points. Train a "
                "new model whose embedding model has 3 or more outputs."
            )
        _positive_int(num_classes, "num_classes")
        if num_classes < 2:
            raise ValueError(f"num_classes must be at least 2, got {num_classes}.")
        _positive_int(num_random_features, "num_random_features")
        if length_scale is not None and not (
            isinstance(length_scale, float) and 1e-6 <= length_scale <= 1e6
        ):
            raise ValueError(
                "length_scale must be a float from 1e-6 to 1e6, such as 4.0, or None "
                f"for sqrt(emb_out_dim); got {length_scale!r}."
            )
        super().__init__(
            embedding_model,
            device=device,
            feature_names=feature_names,
            label_names=label_names,
        )
        self.support: OrderedDict[int, torch.Tensor] = OrderedDict()
        self.support_embeddings: OrderedDict[int, torch.Tensor] = OrderedDict()
        self.prototypes: torch.Tensor = torch.Tensor()
        self.num_deep_features = emb_out_dim
        self.num_gp_features = emb_out_dim
        self.num_random_features = num_random_features
        self.num_outputs = num_classes
        self.mean_field_factor: int = _HEAD_SETTINGS["mean_field_factor"]
        self.ridge_penalty: int = _HEAD_SETTINGS["ridge_penalty"]
        self.feature_scale: float = 2.0
        self.init_temperature = init_temperature
        self.register_buffer("temperature", _initial_temperature(self.init_temperature))
        self.model: _Laplace = _Laplace(
            self.embedding_model,
            self.num_deep_features,
            self.num_gp_features,
            self.num_random_features,
            self.num_outputs,
            self.feature_scale,
            self.mean_field_factor,
            self.ridge_penalty,
            length_scale,
        )
        # Moves the temperature buffer and the Laplace head onto the model's device.
        self.to(self.device)

    @property
    def device_type(self) -> NoReturn:
        """
        Reading it raises ``AttributeError``; assigning it raises one that names
        ``device`` and ``model.to(value)``.
        """
        raise AttributeError("device_type")

    @device_type.setter
    def device_type(self, value: object) -> NoReturn:
        """
        Raises ``AttributeError`` naming ``device`` and ``model.to(value)``; the model
        stays where it is.
        """
        raise AttributeError(
            "EquineGP.device_type was removed: read EquineGP.device (a str) instead; "
            "to move the model, call model.to(value)."
        )

    @torch.inference_mode(False)
    def train_model(
        self,
        dataset: Dataset[Any],
        loss_fn: Callable,
        opt: torch.optim.Optimizer,
        num_epochs: int,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        batch_size: int = 64,
        validation_dataset: Dataset[Any] | None = None,
        val_metrics: Iterable[Metric] | None = None,
        vis_support: bool = False,
        support_size: int = 25,
    ) -> dict[str, Any]:
        """
        Train or fine-tune an EquineGP model.

        Parameters
        ----------
        dataset : Dataset
            The training data. ``dataset[:]`` must return the ``(inputs, labels)``
            tensors, as it does for a ``TensorDataset``, a ``Subset`` of one or a
            part returned by ``random_split``.
        loss_fn : Callable
            A pytorch loss function, e.g., torch.nn.CrossEntropyLoss().
        opt : torch.optim.Optimizer
            A pytorch optimizer, e.g., torch.optim.Adam().
        num_epochs : int
            The number of epochs to train for, a positive integer.
        scheduler : torch.optim.lr_scheduler.LRScheduler, optional
            A pytorch scheduler, stepped once after each epoch's training pass.
        validation_dataset: Dataset
            If provided, will compute validation metrics on this dataset after each epoch of training
        val_metrics : Iterable[Metric], optional
            torchmetrics metrics computed on ``validation_dataset`` after each
            epoch. Each one is moved to this model's device in place and reset
            before each epoch's validation pass.
        batch_size : int, optional
            The number of samples to use per batch, a positive integer of at most
            the number of examples in ``dataset``.
        vis_support : bool, optional
            If True, calls ``update_support`` after the last epoch with the inputs
            and labels of ``dataset[:]``, read once before training.
        support_size : int, optional
            Maximum number of support examples per class that ``update_support``
            keeps when ``vis_support`` is True; then a positive integer.

        Returns
        -------
        dict[str, Any]
            ``{"train_summary": ..., "train_loss": ...}``: the dict
            ``generate_train_summary`` builds, also stored on
            ``self.train_summary``, and a list of floats holding, for each
            epoch, the mean of that epoch's batch losses, summed in float32 on
            the loss's device or, from the epoch's first float64 loss on, in
            float64 on that loss's device. Plus, when a
            ``validation_dataset`` was given, ``"val_metrics"``: one list per
            metric in ``val_metrics`` holding what its ``compute()`` returned
            after each epoch, usually a tensor (``None`` when ``val_metrics``
            was not given). The entry for epoch ``n`` covers that epoch's
            validation pass only.

        Raises
        ------
        ValueError
            If ``num_epochs`` or ``batch_size`` is not a positive integer,
            ``init_temperature`` is not one the constructor accepts
            (``model.init_temperature = 1.0`` is), or ``vis_support`` is True and
            ``support_size`` is not; ``loss_fn`` is not callable, ``opt`` is not a ``torch.optim.Optimizer``, ``scheduler`` is not
            an ``LRScheduler`` or None, or ``val_metrics`` is not an iterable or None
            (beartype refuses these first unless Python runs with ``-O``);
            ``val_metrics`` is given without a ``validation_dataset``, or holds an
            object that is not a torchmetrics ``Metric``;
            ``inputs, labels = dataset[:]`` raises, or gives labels that are not a
            tensor or, when ``vis_support`` is True, inputs that are not a tensor or
            labels on another device than the inputs and not on the CPU;
            ``dataset`` holds no example, or its examples are single numbers or have
            no shape (a list, say); the
            feature or label names do not match the data or the number of classes; a
            parameter was made under ``torch.inference_mode()`` (see ``Equine``);
            the labels of ``dataset``, or of ``validation_dataset`` when
            ``val_metrics`` is given, are not 1-D, not whole numbers or not class
            indices (0 to ``num_classes - 1``); ``validation_dataset`` holds no
            example while ``val_metrics`` is given; or
            ``batch_size`` is larger than the number of examples in ``dataset``. The
            model is then unchanged. Also if an epoch's training pass made a parameter
            NaN or infinite, the precision matrix rebuilt after the last epoch, or
            before a validation pass the epoch's, holds a NaN or infinite value or
            has no Cholesky factor with the jitter ``predict`` adds (too many nearly
            equal rows for its dtype; the message names a float64 model), the
            logits of ``validation_dataset`` hold a NaN or infinite value when
            ``val_metrics`` is given (checked after each validation pass, before the
            metrics compute), or a batch of inputs of ``dataset`` or
            ``validation_dataset`` is input the model cannot use (see ``Equine``) or
            embeds to another number of rows than examples; the model is then
            untrained (see Notes).

        Notes
        -----
        Training and eval mode are toggled on this wrapper, which propagates to the
        inner module; frozen submodules of the embedding model stay in eval mode (see
        ``Equine``). The model is left in eval mode, ready to predict.
        Runs with autograd on under the caller's grad or inference mode, also on
        inputs created under it (see ``Equine``).

        After the last epoch's training pass and before its validation pass, the
        precision matrix is rebuilt with the final weights, and a rebuilt matrix that
        holds a NaN or infinite value or that ``predict`` could not invert raises
        ``ValueError`` (checked before each validation pass too); the validation
        passes of earlier epochs use the precision matrix of their own training pass.
        The rebuild resets the precision matrix and passes every example of ``dataset``
        through the model once, in dataset order and in batches of ``batch_size``,
        under ``torch.no_grad()``. The embedding model runs in eval mode and only the
        Laplace head adds the features to the precision matrix. The rebuild's batch
        loader draws no number from the global random number generator, nor does
        the pass over the labels of ``validation_dataset`` before training.

        The training parameters are set, and ``temperature`` is set to
        ``init_temperature``, after the argument checks and after ``val_metrics`` are
        moved to the device; an error before that leaves the model unchanged. If
        anything raises after that (an epoch, the rebuild, a
        validation pass, the scheduler, ``update_support`` or the train summary),
        ``KeyboardInterrupt`` included, the error propagates and the model counts as
        untrained: its training parameters are cleared, its precision matrix is
        reset and every module is in eval mode. ``forward``, ``predict``,
        ``calibrate_temperature`` and ``save`` then refuse it until ``train_model``
        returns. The weights keep the optimizer steps taken before the error.
        """
        _positive_int(num_epochs, "num_epochs")
        _positive_int(batch_size, "batch_size")
        restart = _restart_temperature(self)
        optim = torch.optim
        _require_instance(loss_fn, Callable, "loss_fn", _LOSS_EXAMPLE)
        _require_instance(opt, optim.Optimizer, "opt", "a torch.optim.Optimizer")
        _require_instance(
            scheduler,
            (optim.lr_scheduler.LRScheduler, type(None)),
            "scheduler",
            "a torch.optim.lr_scheduler.LRScheduler or None",
        )
        _require_instance(
            val_metrics,
            (Iterable, type(None)),
            "val_metrics",
            "an iterable of torchmetrics Metric objects, or None",
        )
        if vis_support:
            _positive_int(support_size, "support_size")
        if val_metrics is not None and validation_dataset is None:
            raise ValueError(
                "val_metrics are computed on validation_dataset, and none was given; "
                "pass validation_dataset=..., or leave val_metrics out."
            )
        needs = (
            "dataset[:] must return the (inputs, labels) tensors, as it does for a "
            "TensorDataset or a Subset of one, but for this {}, {}; pass "
            "TensorDataset(inputs, labels) holding the training data."
        )
        try:
            support_x, train_y = dataset[:]
        except Exception as err:
            problem = (
                "'inputs, labels = dataset[:]' raised "
                f"{_truncate(_describe_error(err), 200)}"
            )
            raise ValueError(needs.format(type(dataset).__name__, problem)) from err
        if not isinstance(train_y, torch.Tensor) or (
            vis_support and not isinstance(support_x, torch.Tensor)
        ):
            problem = (
                f"it returned a {type(support_x).__name__} and a "
                f"{type(train_y).__name__}"
            )
            raise ValueError(needs.format(type(dataset).__name__, problem))
        if vis_support:
            _require_one_device(
                support_x, train_y, "dataset inputs", "dataset labels", cpu=True
            )
        else:
            support_x = None
        num_data = _require_examples_in(dataset)
        example = dataset[0][0]
        if isinstance(example, (int, float)) or getattr(example, "ndim", 1) == 0:
            raise ValueError(_SINGLE_NUMBERS)
        if not hasattr(example, "shape"):
            raise ValueError(
                f"dataset[0] gives its example as a {type(example).__name__}, which "
                "does not batch into a tensor; return each example as a tensor or a "
                "NumPy array, as a TensorDataset does."
            )
        self.validate_feature_label_names(example.shape[-1], self.num_outputs)
        self._require_no_inference_parameters(", with an optimizer over its parameters")
        _require_whole_number_labels(train_y, None, "dataset labels")
        _require_class_indices(train_y, self.num_outputs, "dataset labels")
        if batch_size > num_data:
            raise ValueError(
                f"batch_size ({batch_size}) is larger than the dataset ({num_data} "
                f"rows); pass a batch_size of at most {num_data}."
            )

        train_loader = _batch_loader(dataset, batch_size, shuffle=True)

        val_loader: DataLoader | None = None
        if validation_dataset is not None:
            val_loader = _batch_loader(validation_dataset, batch_size, shuffle=False)

        val_metrics_outputs: list[list[Any]] | None = None

        if validation_dataset is not None and val_metrics is not None:
            val_metrics = list(val_metrics)
            if not all(isinstance(metric, Metric) for metric in val_metrics):
                raise ValueError(
                    "val_metrics must hold torchmetrics Metric objects, such as "
                    "MulticlassAccuracy(num_classes); got "
                    f"{[type(metric).__name__ for metric in val_metrics][:5]}."
                )
            examples = 0
            for _, labels_val in _batch_loader(
                validation_dataset,
                batch_size,
                False,
                torch.Generator(torch.get_default_device()),
            ):
                _require_whole_number_labels(
                    labels_val, None, "validation_dataset labels"
                )
                _require_class_indices(
                    labels_val, self.num_outputs, "validation_dataset labels"
                )
                examples += len(labels_val)
            if examples == 0:
                raise ValueError(
                    "validation_dataset holds no example; pass one with at least one "
                    "example, or leave out validation_dataset and val_metrics."
                )
            for metric in val_metrics:
                metric.to(self.device)
            val_metrics_outputs = [[] for _ in val_metrics]

        self.model.set_training_params(num_data, batch_size)
        try:
            _set_temperature(self, restart)
            train_loss: list[float] = []
            for epoch in tqdm(range(num_epochs)):
                last = epoch == num_epochs - 1
                self._train_unfrozen()  # wrapper and inner module together
                self.model.reset_precision_matrix()
                # Only the validation pass of an epoch before the last reads the sum
                # of its training pass.
                validates = val_metrics_outputs is not None
                self.model._sums_precision = validates and not last
                epoch_loss = torch.zeros((), dtype=torch.float32, device=self.device)
                num_batches = 0
                for xs, labels in train_loader:
                    opt.zero_grad()
                    # Drops the copies of the weights a caller's autocast keeps.
                    torch.clear_autocast_cache()
                    xs = self._input_to_model(xs)
                    labels = labels.to(self.device)
                    yhats = self.model(xs, self.support, "dataset")
                    if epoch == num_batches == 0:
                        shape = (0, *xs.shape[1:])
                        self.model._input_example = torch.empty(
                            shape, dtype=xs.dtype, device="cpu"
                        )
                    loss = loss_fn(yhats, labels.to(torch.long))
                    loss.backward()
                    opt.step()
                    value = loss.detach().reshape(())
                    if value.dtype != torch.float64:
                        value = value.float()
                    if epoch_loss.dtype == torch.float64:
                        epoch_loss = epoch_loss + value.to(epoch_loss.device)
                    else:
                        epoch_loss = epoch_loss.to(value.device) + value
                    num_batches += 1
                torch.clear_autocast_cache()
                train_loss.append(epoch_loss.item() / num_batches)
                _require_finite_parameters(self, "EquineGP.train_model")
                if scheduler is not None:
                    scheduler.step()
                self.eval()
                self.model._sums_precision = True
                if last:
                    self._rebuild_precision(dataset, batch_size)
                if last or validates:
                    self._require_usable_precision(last)
                # compute the validation metrics
                if (
                    validation_dataset is not None
                    and val_loader is not None
                    and val_metrics is not None
                    and val_metrics_outputs is not None
                ):
                    for metric in val_metrics:
                        metric.reset()
                    finite = torch.ones((), dtype=torch.bool, device=self.device)
                    with torch.no_grad():
                        for xs_val, labels_val in val_loader:
                            xs_val = self._input_to_model(xs_val)
                            labels_val = labels_val.to(self.device)
                            yhats_val = self.model(
                                xs_val, self.support, "validation_dataset"
                            )
                            finite &= torch.isfinite(yhats_val).all()
                            for metric in val_metrics:
                                metric.update(yhats_val, labels_val)
                    if not bool(finite):
                        raise ValueError(
                            "The logits of validation_dataset hold NaN or infinite "
                            "values: its inputs hold NaN or infinite values or are "
                            "too large for the model's dtype, the embedding model "
                            "maps them to NaN or infinite values, or training made "
                            "the model's weights so large that the logits overflow "
                            "that dtype. Call train_model again with a "
                            "validation_dataset without NaN or infinite values, "
                            "scaled to a smaller range; use an embedding model that "
                            "maps its inputs to finite values; or train a new model "
                            "with a lower learning rate."
                        )
                    for i, metric in enumerate(val_metrics):
                        val_metrics_outputs[i].append(metric.compute())
            if support_x is not None:
                self.update_support(support_x, train_y, support_size=support_size)

            date_trained = datetime.now().strftime("%m/%d/%Y, %H:%M:%S")
            self.train_summary: dict[str, Any] = generate_train_summary(
                self, train_y, date_trained
            )

            return_dict: dict[str, Any] = dict()
            return_dict["train_summary"] = self.train_summary
            return_dict["train_loss"] = train_loss
            if validation_dataset is not None:
                return_dict["val_metrics"] = val_metrics_outputs

            return return_dict
        except BaseException:
            self._mark_untrained()
            raise

    def _mark_untrained(self) -> None:
        """
        Clear the training parameters, put every module in eval mode and reset the
        precision matrix. ``forward``, ``predict``, ``calibrate_temperature`` and ``save``
        then refuse the model until ``train_model`` returns.
        """
        self.model.clear_training_params()
        self.eval()
        self.model._sums_precision = True
        self.model.reset_precision_matrix()

    def _rebuild_precision(self, dataset: Dataset[Any], batch_size: int) -> None:
        """
        Reset the precision matrix and add to it the features of every example of
        ``dataset``, computed with the current weights.

        The examples pass through the model once, in dataset order and in batches of
        ``batch_size``, under ``torch.no_grad()``. The whole model is in eval mode
        except the Laplace head's own training flag, with which the head adds each
        batch's features to the precision matrix: the embedding model's BatchNorm
        statistics are not updated and its dropout is off. The batch loader draws
        from a generator of its own, not from the global one. The head is back in
        eval mode afterwards, also when the pass raises. A pass that returns drops
        ``_Laplace._wide``.
        """
        self.eval()
        self.model.reset_precision_matrix()
        self.model.training = True
        try:
            loader = _batch_loader(
                dataset,
                batch_size,
                shuffle=False,
                generator=torch.Generator(torch.get_default_device()),
            )
            with torch.no_grad():
                for xs, _ in loader:
                    self.model(self._input_to_model(xs), self.support, "dataset")
            self.model._wide = None
        finally:
            self.model.training = False

    def _require_usable_precision(self, rebuilt: bool) -> None:
        """
        Refuse with a ValueError a precision matrix (the one ``_rebuild_precision``
        built when ``rebuilt``, else this epoch's training pass's) that holds a NaN or
        infinite value, or whose ``_jittered`` copy, the matrix ``predict`` inverts,
        has no Cholesky factor. The message names the repair: for the second,
        ``model.double()``, or ``model.cpu().double()`` on MPS, with a new optimizer,
        and for a float64 or complex128 precision matrix
        ``model.model.rff.feature_scale.fill_`` with ``EquineGP.feature_scale`` or a
        larger value.
        """
        precision = self.model.precision
        if not bool(torch.isfinite(precision).all()):
            raise ValueError(
                "The precision matrix "
                + ("rebuilt after the last epoch" if rebuilt else "of the epoch")
                + " holds NaN or infinite values: in "
                + ("eval" if rebuilt else "training")
                + " mode the embedding model maps the inputs of dataset to NaN or "
                "infinite values, or to values too large for the model's dtype, or "
                "training made the model's weights so large that the embeddings "
                "overflow that dtype. Train a new model on the inputs of dataset "
                "scaled to a smaller range or with a lower learning rate; for a "
                "float16 model, train a new model in float32."
            )
        if int(torch.linalg.cholesky_ex(_jittered(precision)).info) != 0:
            cause = (
                f"The {precision.dtype} precision matrix summed over dataset, plus the "
                "jitter predict adds, has no Cholesky factor: dataset holds too many "
                f"rows whose features are nearly equal for a {precision.dtype} "
                f"precision matrix on {precision.device.type}. "
            )
            if precision.dtype in (torch.float64, torch.complex128):
                scale = abs(float(self.model.rff.feature_scale))
                raise ValueError(
                    f"{cause}Its random features reach {1 / scale:.3g} in magnitude (1 / "
                    "model.model.rff.feature_scale): call model.model.rff.feature_scale"
                    f".fill_({self.feature_scale}) (or a larger value), then train_model "
                    "again."
                )
            mps = precision.device.type == "mps"
            raise ValueError(
                f"{cause}Train a float64 model: call "
                f"model.{'cpu().' if mps else ''}double(), then train_model again with "
                "a new optimizer."
            )

    def update_support(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        *args: Any,
        support_size: int | None = None,
    ) -> None:
        """Replace the support with up to ``support_size`` examples of each class,
        and store their embeddings and the class prototypes. ``predict`` and ``forward``
        do not read them: the classes, probabilities, OOD scores and variances stay the
        same.

        Computes in eval mode and leaves the model in the mode the caller had it in (via
        ``train()``/``eval()``).

        Parameters
        ----------
        support_x : torch.Tensor
            Tensor containing the examples to take the support from.
        support_y : torch.Tensor
            Tensor containing the label of each example in ``support_x``.
        *args : Any
            Options passed by position are refused with a ``TypeError``; pass them
            by keyword.
        support_size : int
            Maximum number of support examples to keep per class, a positive
            integer; a class with fewer examples keeps all of them. Required,
            keyword-only.

        Returns
        -------
        None

        Raises
        ------
        TypeError
            If ``support_size`` is missing or an option is passed by position.
        ValueError
            If ``support_size`` is not a positive integer; ``support_x`` is not a
            tensor, or ``support_y`` not a real-valued one; either has no row
            dimension; ``support_x`` and ``support_y`` hold different numbers of
            examples, or none; ``support_y`` is on another device than
            ``support_x`` and not on the CPU;
            ``support_y`` is not 1-D or holds a label that is not a whole number
            or not a class index (0 to ``num_classes - 1``); or ``support_x`` is
            input the model cannot use (see ``Equine``) or a class of it embeds to
            another number of rows than examples. The model is then unchanged, as it
            is when an embedding pass raises.
        """
        if args:
            raise TypeError(
                "EquineGP.update_support() takes support_size by keyword only, but "
                f"{len(args)} option(s) were given by position: call "
                "update_support(support_x, support_y, support_size=...)."
            )
        if support_size is None:
            raise TypeError(
                "EquineGP.update_support() missing required keyword argument: "
                "'support_size'"
            )
        _positive_int(support_size, "support_size")
        _require_same_length(support_x, support_y, "support_x", "support_y")
        _require_one_device(support_x, support_y, "support_x", "support_y", cpu=True)
        if support_y.shape[0] == 0:
            raise ValueError(
                "support_x and support_y hold no examples; give at least one example "
                "and its label."
            )
        with _eval_mode(self):
            labels = torch.unique(support_y)
            _require_whole_number_labels(support_y, labels.tolist(), "support_y")
            _require_class_indices(support_y, self.num_outputs, "support_y")
            shuffled_idxs = _get_shuffle_idxs_by_class(support_y, labels.tolist())
            support = OrderedDict(
                (int(label), support_x[idxs[:support_size]])
                for label, idxs in shuffled_idxs.items()
            )

            # Through the model boundary: on the device and, for floating support, in
            # the model's dtype.
            support = OrderedDict(
                (label, self._input_to_model(x).detach())
                for label, x in support.items()
            )

            # Embedded without autograd: the result carries no graph.
            with torch.no_grad():
                embeddings = OrderedDict(
                    (label, self._embeddings(x, "support_x"))
                    for label, x in support.items()
                )
            prototypes = _class_means(embeddings)
            vars(self).update(
                support=support, support_embeddings=embeddings, prototypes=prototypes
            )

    def compute_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """
        Method for computing deep embeddings for given input tensor.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor for generating embeddings.

        Returns
        -------
        torch.Tensor
            Output embeddings .
        """
        return self._embeddings(x)

    def _embeddings(self, x: torch.Tensor, name: str = "X") -> torch.Tensor:
        """``compute_embeddings(x)``, an error of the feature extractor naming ``x``
        as ``name`` (see ``utils._embed``)."""
        x = self._input_to_model(x)
        example = self.model._input_example
        f = _embed(self.model.feature_extractor, x, self.support, name, example)
        return self.model.rff(self.model.normalize(self.model.jl(f)))

    def compute_prototypes(self) -> torch.Tensor:
        """
        Method for computing class prototypes based on given support examples.
        ``Prototypes'' in this context are the means of the support embeddings for each class.

        Embeds ``self.support`` with the current model (one pass per class)
        and returns the mean of each class's embeddings, in support order.
        Nothing is stored: ``support_embeddings`` and ``prototypes`` are left
        as they are.

        Returns
        -------
        torch.Tensor
            Tensors of prototypes for each of the given classes in the support.

        Raises
        ------
        ValueError
            If the model has no support, or a class of it embeds to another number of
            rows than examples.
        """
        self._require_support_for("compute_prototypes")
        embeddings = [self.compute_embeddings(x) for x in self.support.values()]
        return torch.stack([torch.mean(e, dim=0) for e in embeddings])

    def _prototypes_from_embeddings(self) -> torch.Tensor:
        """Mean of ``self.support_embeddings`` per class, in support order; embeds nothing."""
        return _class_means(self.support_embeddings)

    def get_support(self) -> OrderedDict[int, torch.Tensor]:
        """
        Method for returning support examples used in training.

        Returns
        -------
        OrderedDict[int, torch.Tensor]
            Dictionary containing support examples for each class.

        Raises
        ------
        ValueError
            If the model has no support.
        """
        self._require_support_for("get_support")
        return self.support

    def get_prototypes(self) -> torch.Tensor:
        """
        Method for returning class prototypes.

        Returns
        -------
        torch.Tensor
            Tensors of prototypes for each of the given classes in the support.

        Raises
        ------
        ValueError
            If the model has no support.
        """
        self._require_support_for("get_prototypes")
        return self.prototypes

    def _require_support_for(self, method: str) -> None:
        """
        Refuse a call to ``method`` on a model without a support.

        Raises
        ------
        ValueError
            If the model has no support.
        """
        _require_support(
            self.support,
            f"EquineGP.{method}",
            "train_model (with vis_support=True)",
        )

    def _require_trained_for(self, method: str) -> None:
        """
        Refuse a call to ``method`` on a model whose training parameters are not set.

        Raises
        ------
        ValueError
            If neither ``train_model`` nor ``load`` has set the training parameters.
        """
        if self.model.num_data == 0:
            raise ValueError(
                f"EquineGP.{method} needs a trained model, and this model has not "
                "been trained; call train_model first."
            )

    def calibrate_temperature(
        self, calib_x: torch.Tensor, calib_y: torch.Tensor
    ) -> None:
        """
        Set ``temperature`` to the one from ``MIN_TEMPERATURE`` (1e-3) up at which the
        class probabilities of ``predict`` have the lowest NLL on the given examples,
        which should not be training examples. A share ``1 / (n + 2)`` of the label of
        each of the ``n`` examples is spread over all classes, with the logits of the
        median example, so a model that classifies them all correctly is calibrated too.
        Leaves out examples for which the model prefers another class to the label by
        more than 10 times the median range of its logits, unless they are more than 1%
        of the examples (and more than one). ``train_model`` does not call it, and sets
        ``temperature`` to ``init_temperature`` again. Computes in eval mode, in batches
        of 256 examples, and restores the previous training modes.

        Parameters
        ----------
        calib_x : torch.Tensor
            The calibration examples.
        calib_y : torch.Tensor
            Their labels, class indices from 0 to ``num_classes - 1``.

        Raises
        ------
        ValueError
            If ``calib_x`` is not a tensor or ``calib_y`` not a real-valued one, they
            hold no example or different numbers of them, the model has not been
            trained, ``calib_y`` is not 1-D or holds a label that is not a class
            index, ``calib_x`` is input the model cannot use (see ``Equine``) or of one
            number per example, or its logits hold a NaN or infinite value; or if the
            temperature is not a floating-point tensor of shape (1,) holding a finite
            value above 0 (see ``utils._checked_temperature``). The temperature stays
            as it was.

        Warns
        -----
        UserWarning
            With the number of such examples, left out or not, if any; and if the model
            predicts the others so badly that the best temperature makes the class
            probabilities nearly equal: the temperature then stays as it was.
        """
        _require_calibration_examples(calib_x, calib_y)
        self._require_trained_for("calibrate_temperature")
        _checked_temperature({"temperature": self.temperature}, "calibrate")
        _require_rows(calib_x, "calib_x")
        _require_class_indices(calib_y, self.num_outputs, "calib_y")
        calib_x = self._input_to_model(calib_x)
        with _eval_mode(self), torch.no_grad():
            batches = calib_x.split(256)
            logits = [self.model(x, self.support, "calib_x") for x in batches]
        logits = torch.cat(logits)
        if not bool(torch.isfinite(logits).all()):
            raise ValueError(
                "The logits of calib_x hold NaN or infinite values: pass calib_x "
                "without NaN or infinite values, scaled to a smaller range."
            )
        _fit_temperature(self, logits, calib_y.to(torch.long), smoothed=True)

    def _input_to_model(self, X: torch.Tensor) -> torch.Tensor:
        """
        Move ``X`` to the model device; a floating input is cast to the model's dtype.

        The dtype is that of the embedding model's first parameter, or of the Laplace
        head's if the embedding model has no parameters, such as ``nn.Identity`` (see
        ``_input_reference`` and ``utils._input_to_model``).
        """
        return _input_to_model(X, _input_reference(self.model), self.device)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        EquineGP forward function, generates logits for classification.

        Parameters
        ----------
        X : torch.Tensor
            Input tensor for generating predictions. Moved to the model device
            and cast to the embedding model's parameter dtype.

        Returns
        -------
        torch.Tensor
            Logits divided by ``temperature``, shape (examples, classes), in float32
            for a float16 or bfloat16 model. In eval mode, their gradient includes
            that of the predictive variance.

        Raises
        ------
        ValueError
            If ``X`` is empty or the model has not been trained, or, in training
            mode, the temperature is not a floating-point tensor of shape (1,)
            holding a finite value above 0; the Laplace buffers are then unchanged.
            Also if the embeddings of ``X`` hold a NaN or infinite value, ``X`` is
            input the model cannot use (see ``Equine``), such as one embedded to
            another number of rows than examples, or the temperature is not
            such a tensor or the logits divided by it overflow (see
            ``utils._divided_by_temperature``).
        RuntimeError
            In training mode, if the batch would take the rows in the Laplace
            precision matrix above the training set's size (every batch does after
            ``train_model``), before the embedding model runs; the model is then
            unchanged.
        """
        _require_examples(X, "forward")
        self._require_trained_for("forward")
        if self.training:
            _checked_temperature({"temperature": self.temperature}, "call forward")
        logits, embeddings, _ = self._forward_with_embeddings(X)
        _require_finite_embeddings(embeddings)
        return _divided_by_temperature(logits, self.temperature, "call forward")

    def _forward_with_embeddings(
        self, X: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        The logits of ``X``, not divided by ``temperature``, its embeddings and its
        predictive variances (None in training mode).

        The embeddings are ``compute_embeddings(X)``, with a single unbatched
        example given a batch dimension of one.
        """
        X = self._input_to_model(X)
        return self.model._forward_with_features(X, self.support)

    @icontract.ensure(
        lambda result: torch.all((0 <= result.ood_scores) & (result.ood_scores <= 1.0))
    )
    def predict(self, X: torch.Tensor) -> EquineOutput:
        """
        Predict function for EquineGP, inherited and implemented from Equine.

        Computes in eval mode and leaves the model in the mode the caller had it in (via
        ``train()``/``eval()``). Every submodule's mode is restored; an embedding frozen
        with ``model.embedding_model.eval()`` during fine-tuning stays frozen.

        Parameters
        ----------
        X : torch.Tensor
            Input tensor. It is moved to the model device and cast to the embedding
            model's parameter dtype; a float64 input to a float32 model is accepted.

        Returns
        -------
        EquineOutput
            Output object containing prediction probabilities, OOD scores,
            embeddings and variances. Computed under ``torch.no_grad()``: the
            tensors carry no autograd graph but are ordinary tensors (not
            inference-mode tensors), which a caller can use in autograd.

        Raises
        ------
        ValueError
            If ``X`` is empty, the model has not been trained, or the embeddings of
            ``X`` hold a NaN or infinite value; or if ``X`` is input the model cannot
            use (see ``Equine``), such as one embedded to another number of rows than
            examples; or as ``forward`` refuses the temperature.
        """
        _require_examples(X, "predict")
        self._require_trained_for("predict")
        # One embedding pass, under no_grad.
        with _eval_mode(self), torch.no_grad():
            logits, embeddings, variances = self._forward_with_embeddings(X)
            _require_finite_embeddings(embeddings)
            scaled = _divided_by_temperature(logits, self.temperature, "predict")
            # The probabilities and the OOD score are computed in float32 or wider,
            # the score clamped to [0, 1]; both take the logits' dtype.
            score_dtype = torch.promote_types(scaled.dtype, torch.float32)
            probs = torch.softmax(scaled.to(score_dtype), dim=1)
            equiprobable = (
                torch.ones(self.num_outputs, dtype=score_dtype, device=logits.device)
                / self.num_outputs
            )
            max_entropy = torch.sum(torch.special.entr(equiprobable))
            entropy = torch.sum(torch.special.entr(probs), dim=1)
            ood_score = (entropy / max_entropy).clamp(0, 1).to(logits.dtype)
        eq_out = EquineOutput(
            classes=probs.to(logits.dtype),
            ood_scores=ood_score,
            embeddings=embeddings,
            variances=variances,
        )

        self.validate_feature_label_names(X.shape[-1], self.num_outputs)

        return eq_out

    def save(self, path: str | os.PathLike[str]) -> None:
        """
        Save all model parameters to a file.

        The embedding model (the feature extractor) is stored as a *recipe*
        (registered architecture name plus constructor arguments) and a
        ``state_dict`` taken in eval mode, so the file holds only data. The support is
        stored with ``support_embeddings``, unless they are not one finite row for each
        of its examples, as after removing some without ``update_support``.

        Parameters
        ----------
        path : str | os.PathLike[str]
            Filename to write the model.

        Raises
        ------
        ValueError
            If the embedding model is not a registered architecture, or raises on the
            first example of a class of the support or does not output one row for it,
            a label of the support is not a class index, the support's classes hold
            examples of different shapes, the model holds a value a model file does
            not store (see ``equine._model_file``), its ``feature_names`` or
            ``label_names`` is a string, its ``train_summary`` is not a dictionary
            whose ``modelType`` is the name of its class, its ``num_deep_features``,
            ``num_random_features`` or ``num_outputs`` is not the size of its
            ``_Laplace``, the ``mean_field_factor`` of its ``_Laplace`` is not 25 or the
            ``ridge_penalty`` not 1, its temperature is not a finite value above 0, a
            tensor of its ``_Laplace`` other than the precision matrix holds a NaN or
            infinite value, or its ``seen_data`` is not above ``num_data`` minus
            ``train_batch_size`` (as after ``model.model.reset_precision_matrix()``).
            Nothing is written.
        RuntimeError
            If the model has not been trained with ``train_model``.
        torch.linalg.LinAlgError
            If the covariance to store is not a finite, symmetric, positive-definite
            matrix, or, when the model has not predicted since training, its
            precision matrix cannot be inverted (it holds NaN or infinite values, or
            is not positive definite). Nothing is written.
        """
        _require_path(path, "path")
        if self.model.num_data == 0:
            raise RuntimeError(
                "The model has not been trained; call train_model before save."
            )
        _require_size_copy(self, "num_deep_features", self.model.random_matrix.shape[1])
        _require_size_copy(self, "num_random_features", self.model.precision.shape[0])
        _require_size_copy(self, "num_outputs", self.model.beta.weight.shape[0])
        for name, built in _HEAD_SETTINGS.items():
            value = getattr(self.model, name)
            if not isinstance(value, (int, float)) or value != built:
                raise _model_file._cannot_save(
                    f"model.model.{name}",
                    f"({_truncate(repr(value), 40)}) is not stored in a model file, and "
                    f"a loaded model has {built}; assign {built}, then save",
                )
        for label in self.support:
            if _int_label(label) not in range(self.num_outputs):
                raise _model_file._cannot_save(
                    f"the support's label {_truncate(repr(label), 40)}",
                    f"is not a class index (0 to {self.num_outputs - 1}); refit the "
                    "support with EquineGP.update_support",
                )
        _require_embedded_support(
            self.model.feature_extractor,
            self.support,
            self.device,
            "EquineGP.update_support",
        )
        with _eval_mode(self):
            checkpoint = self._to_checkpoint()
            _require_stored_support(checkpoint["support"], "EquineGP.update_support")
            _checked_temperature(checkpoint, "save")
            _require_trained_laplace(checkpoint, saving=True)
            _model_file.write(path, checkpoint)

    def _to_checkpoint(self) -> dict[str, Any]:
        """
        Build the checkpoint dictionary that ``save`` writes and ``_from_checkpoint``
        reads. Its Laplace covariance is ``_Laplace._unrounded_covariance()``: the
        covariance of the next prediction before it is cast to the ``covariance``
        buffer's dtype. The model is not changed.
        """
        model_settings = {
            "emb_out_dim": self.num_deep_features,
            "num_classes": self.num_outputs,
            "num_random_features": self.num_random_features,
            "init_temperature": float(self.init_temperature),
            "device": self.device,
        }
        # The feature extractor is the embedding model, stored separately.
        laplace_sd = {
            key: value
            for key, value in self.model.state_dict().items()
            if "feature_extractor" not in key
        }
        try:
            laplace_sd["covariance"] = self.model._unrounded_covariance()
            _require_covariance(laplace_sd["covariance"], saving=True)
        except torch.linalg.LinAlgError as err:  # type: ignore
            raise torch.linalg.LinAlgError(  # type: ignore
                "Cannot save: the precision matrix cannot be inverted (it holds NaN or "
                "infinite values, or is not positive definite), or the covariance to "
                "store is not a finite, symmetric, positive-definite matrix; train the "
                "model again with train_model, then save."
            ) from err
        save_data: dict[str, Any] = {
            "equine_format_version": EQUINE_FORMAT_VERSION,
            **_embedding_checkpoint(self.model.feature_extractor),
            "feature_names": _plain_names(self.feature_names, "feature_names"),
            "frozen": _frozen_parameters(self, self.model.feature_extractor),
            "label_names": _plain_names(self.label_names, "label_names"),
            "laplace_model_save": laplace_sd,
            "num_data": self.model.num_data,
            "settings": model_settings,
            "support": {int(label): x.detach() for label, x in self.support.items()},
            "temperature": self.temperature,
            "train_batch_size": self.model.train_batch_size,
            "train_summary": _plain_train_summary(
                self.train_summary, type(self).__name__
            ),
        }
        example = self.model._input_example
        if example is not None and example.dtype in _model_file._DTYPES:
            save_data["input_example"] = self._input_to_model(example)
        embeddings = self.support_embeddings
        if _embeds_support(embeddings, self.support, self.num_random_features):
            save_data["support_embeddings"] = {
                int(label): rows.detach() for label, rows in embeddings.items()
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
        Load a previously saved EquineGP model.

        Loading runs no code from the file: it is a safetensors file (see
        ``utils.load_checkpoint``) and the embedding model is rebuilt from its recipe
        through the architecture registry. ``support_embeddings`` are the file's, and
        ``prototypes`` their means. The first example of the support is embedded, so an
        embedding model that cannot read that example is refused. For a file without
        ``support_embeddings``, as ``equine.upgrade`` writes, the whole support is
        embedded. Each parameter gets the ``requires_grad`` it had in the saved model.

        Parameters
        ----------
        path : str | os.PathLike[str]
            Input filename.
        device : str | None
            The device to load the model onto. Overrides the device recorded
            in the file; by default the model lands on the saved device.
        embedding_model : torch.nn.Module | None
            Keyword-only. Use this module as the embedding architecture instead
            of rebuilding it from the file's recipe; the file's weights are
            loaded into it, and its floating-point tensors take their stored
            dtypes. A load that raises leaves its tensors, their ``.grad``, their
            ``requires_grad`` and its
            modes as they were; what its ``set_extra_state`` wrote stays.

        Returns
        -------
        EquineGP
            The reconstituted EquineGP object; its ``train_summary['modelType']`` is
            the name of ``cls``.

        Raises
        ------
        LegacyFormatError
            If the file is a PyTorch archive or a pickle, as files saved by
            EQUINE 0.1.x are (see ``equine.utils.load_checkpoint``); a
            ``ValueError``. Rewrite a file from EQUINE 0.1.x once with
            ``python -m equine.upgrade``.
        ValueError
            If the file is not in the current EQUINE format, holds a
            TorchScript embedding (see ``equine.utils.load_checkpoint``), or
            names an unregistered architecture.
            If ``device`` is unavailable here, names an index at
            or above its device count, or lacks a dtype the file holds (float64
            on MPS: load such a file with ``device="cpu"``). If the file's
            ``num_classes`` is 1 or its ``emb_out_dim`` below 3. If the file's
            ``temperature`` is missing, or is not a floating-point tensor of shape (1,)
            holding a finite value above 0. If the file's Laplace covariance is not
            finite, not symmetric, or not positive definite. If the file's
            ``train_summary`` is not a dictionary with a string ``modelType``, a tensor
            of its ``laplace_model_save`` other than ``precision`` holds a NaN or
            infinite value, or its ``seen_data`` is not above ``num_data`` minus
            ``train_batch_size``.
            If the file's ``support_embeddings`` are not one finite floating-point row
            of ``num_random_features`` features for each example of its support.
            If ``cls`` is a subclass whose
            ``__init__`` does not take a setting of the file that
            ``EquineGP.__init__`` takes. If the file's ``input_example`` is not a
            tensor of shape ``(0, ...)`` and of a dtype a model file stores, real
            unless the model's parameters are complex, or its ``frozen`` is not a list
            of names of the model's parameters.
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
        Rebuild an EquineGP from an already-loaded checkpoint dictionary.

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
        EquineGP
            The reconstituted EquineGP object.
        """
        # The embedding is rebuilt first.
        embedding = _rebuild_embedding(model_save, embedding_model)
        _require_entries(
            model_save,
            (
                "settings",
                "support",
                "train_summary",
                "laplace_model_save",
                "num_data",
                "train_batch_size",
            ),
            cls,
        )
        stored_support = _support_from_file(model_save["support"])
        num_data = _positive_int(model_save["num_data"], "Model file's num_data")
        batch_size = _positive_int(
            model_save["train_batch_size"], "Model file's train_batch_size"
        )
        if batch_size > num_data:
            raise ValueError(
                "Model file's train_batch_size is larger than its num_data; "
                + _FILE_REPAIR
            )
        for key in ("feature_names", "label_names"):
            _require_names(model_save.get(key), f"Model file's {key}")
        temperature = _checked_temperature(model_save)
        train_summary = _train_summary_from_file(model_save)
        settings = _checked_settings(cls, model_save["settings"], EquineGP)
        # Allow the user to override the saved device state dynamically
        if device is not None:
            settings["device"] = device
        else:
            _require_device(settings, hint=" (pass device= to choose another)")
        _adopt_buffer_dtypes(embedding, model_save, settings.get("device", "cpu"))
        # The stored Laplace weights are checked against the settings before the model
        # is built.
        _require_matching_weights(
            _expected_laplace_state(settings),
            model_save.get("laplace_model_save"),
            "laplace_model_save",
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

        eq_model.feature_names = model_save.get("feature_names")
        eq_model.label_names = model_save.get("label_names")
        eq_model.train_summary = {**train_summary, "modelType": cls.__name__}
        eq_model.temperature = temperature.to(eq_model.device)

        _adopt_stored_dtypes(
            eq_model.model, model_save["laplace_model_save"], "laplace_model_save"
        )
        laplace_save = model_save["laplace_model_save"]
        _require_covariance(laplace_save["covariance"])
        _require_trained_laplace(model_save)
        eq_model.model.load_state_dict(laplace_save, strict=False)
        # The covariance buffer gets the dtype _KEPT_DTYPES gives beta.weight's dtype.
        covariance = eq_model.model.covariance
        dtype = _KEPT_DTYPES["covariance"](eq_model.model.beta.weight.dtype)
        covariance.data = covariance.data.to(dtype)
        eq_model.model._set_covariance(laplace_save["covariance"])

        eq_model.model.set_training_params(num_data, batch_size)
        eq_model.eval()
        if "input_example" in model_save:
            _require_input_example(
                model_save["input_example"], _input_reference(eq_model.model)
            )
            eq_model.model._input_example = model_save["input_example"]

        # load_checkpoint returns CPU tensors; the support goes to the model's device. A
        # file with support_embeddings has the first example of its support embedded.
        stored = "support_embeddings" in model_save
        try:
            support = OrderedDict(
                (label, x.to(eq_model.device)) for label, x in stored_support.items()
            )
            eq_model.support = support
            with torch.no_grad():
                embeddings = OrderedDict(
                    (label, eq_model.compute_embeddings(x[:1] if stored else x))
                    for label, x in islice(support.items(), 1 if stored else None)
                )
        except Exception as err:
            raise _unembedded_support(err, embedding_model is not None) from err
        if stored:
            embeddings = _support_embeddings_from_file(
                model_save["support_embeddings"],
                support,
                eq_model.num_random_features,
                eq_model.device,
            )
        if len(support) > 0:
            eq_model.support_embeddings = embeddings
            eq_model.prototypes = eq_model._prototypes_from_embeddings()

        _freeze_as_saved(eq_model, model_save)
        return eq_model
