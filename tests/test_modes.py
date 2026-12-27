# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""Train/eval mode handling for both model classes.

``predict`` and ``update_support`` are inference entry points: they compute in eval mode
whatever mode the caller left the model in, and leave the model in that mode afterwards;
a GP ``predict`` in training mode leaves the Laplace precision matrix alone.
``Protonet.update_support`` computes the global moments in either mode, and a freshly
constructed (training-mode) model can be given a support set. ``train_model`` must leave
the wrapper and the inner module in the same (eval) mode. CPU only, seeded, short
training like ``tests/test_inference.py``.

The models are built on ``conftest.RecordingEmbedding`` (a dropout plus a record of the
mode each forward ran in). "Computes in eval mode" is asserted directly: every forward
an entry point makes reports eval mode, and its result equals the one computed after
``model.eval()``.
"""

import copy

import pytest
import torch
from builders import quick_gp, quick_protonet
from conftest import BasicEmbeddingModel, RecordingEmbedding, assert_valid_prediction
from golden_data import CLASSES, FEATURES, overlapping_dataset, separable_dataset
from torch.nn.utils.parametrizations import spectral_norm

import equine as eq


def _recording():
    return RecordingEmbedding(FEATURES, CLASSES)


def _protonet(make_embedding=_recording):
    return _protonet_with(make_embedding, use_temperature=True)


def _gp(make_embedding=_recording):
    return _gp_with(make_embedding)


class _FailsToEval(RecordingEmbedding):
    """A ``RecordingEmbedding`` whose ``train(False)`` raises ``RuntimeError`` while
    ``fail_eval`` is set."""

    fail_eval = False

    def train(self, mode: bool = True):
        if self.fail_eval and not mode:
            raise RuntimeError("embedding failed")
        return super().train(mode)


def _fails_to_eval():
    return _FailsToEval(FEATURES, CLASSES)


def _assert_same_output(actual: eq.EquineOutput, expected: eq.EquineOutput) -> None:
    torch.testing.assert_close(actual.classes, expected.classes)
    torch.testing.assert_close(actual.ood_scores, expected.ood_scores)
    torch.testing.assert_close(actual.embeddings, expected.embeddings)


def _ran_in_eval_mode(embedding: RecordingEmbedding) -> None:
    """Every embedding forward since ``modes`` was cleared saw eval mode."""
    assert embedding.modes, "the entry point did not embed anything"
    assert not any(embedding.modes), embedding.modes


_BUILDERS = pytest.mark.parametrize("build", [_protonet, _gp], ids=["protonet", "gp"])


def test_protonet_update_support_on_untrained_model():
    """A freshly constructed EquineProtonet accepts a support set."""
    torch.manual_seed(0)
    _, x, y = separable_dataset()
    model = eq.EquineProtonet(BasicEmbeddingModel(FEATURES, CLASSES), CLASSES)
    assert model.training  # the nn.Module default
    model.update_support(x, y.float(), calib_frac=0.5)
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)


def test_protonet_update_support_in_train_mode_computes_global_moments():
    """The inner Protonet recomputes the global moments in training mode too.

    A direct call to the inner ``update_support`` must leave the moments
    tracking the support in either mode, not only in eval mode. (Only the
    episode loop of ``train_model`` opts out, see the next test.)
    """
    model, x, y = _protonet()
    stale_mean = model.model.global_mean.clone()
    stale_cov = model.model.global_covariance.clone()
    model.train()
    support = eq.utils.generate_support(
        x, y, support_size=5, selected_labels=list(range(CLASSES))
    )
    model.model.update_support(support)
    assert model.model.global_mean.shape == stale_mean.shape
    assert not torch.equal(model.model.global_mean, stale_mean)
    assert model.model.global_covariance.shape == stale_cov.shape
    assert not torch.equal(model.model.global_covariance, stale_cov)
    assert torch.isfinite(model.model.global_covariance).all()
    assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)


def test_protonet_train_model_computes_global_moments_once(monkeypatch):
    """The episode loop skips the global moments; the final full-support update of
    ``train_model`` (in eval mode) is the one call that computes them.
    """
    real = eq.equine_protonet.Protonet.compute_global_moments
    modes: list[bool] = []

    def counting(self):
        modes.append(self.training)
        return real(self)

    monkeypatch.setattr(eq.equine_protonet.Protonet, "compute_global_moments", counting)
    model, _, _ = _protonet()  # 5 episodes
    assert modes == [False]
    assert model.model.global_mean.shape == (CLASSES,)


def test_gp_predict_after_train_mode_does_not_touch_precision():
    """predict() after model.train() leaves the Laplace buffers alone."""
    model, x, _ = _gp()
    model.train()
    precision = model.model.precision.clone()
    seen_data = model.model.seen_data.clone()
    for _ in range(3):
        assert_valid_prediction(model.predict(x[:5]), 5, CLASSES)
    torch.testing.assert_close(model.model.precision, precision, atol=0, rtol=0)
    torch.testing.assert_close(model.model.seen_data, seen_data, atol=0, rtol=0)


@_BUILDERS
def test_train_model_leaves_wrapper_and_inner_in_eval(build):
    model, _, _ = build()
    assert model.training is False
    assert model.model.training is False


_MODES = pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])


def _set_mode(model, training):
    model.train(training)
    assert model.training is training and model.model.training is training


def _assert_mode(model, training):
    assert model.training is training
    assert model.model.training is training


@_MODES
@_BUILDERS
def test_predict_restores_callers_mode(build, training):
    """predict() computes in eval mode and leaves wrapper and inner module in
    the mode the caller had them in."""
    model, x, _ = build()
    _set_mode(model, training)
    model.embedding_model.modes.clear()
    out = model.predict(x[:5])
    _ran_in_eval_mode(model.embedding_model)
    _assert_mode(model, training)
    assert_valid_prediction(out, 5, CLASSES)
    model.eval()
    _assert_same_output(out, model.predict(x[:5]))


@_MODES
def test_protonet_update_support_restores_callers_mode(training):
    """update_support() computes the support covariance, the moments and the
    OOD calibration in eval mode (PRED_COV_TYPE, not the training cov_type),
    whatever mode the caller is in, and restores that mode."""
    model, x, y = _protonet()
    _set_mode(model, training)
    model.embedding_model.modes.clear()
    torch.manual_seed(1)  # the calibration split and support draw
    model.update_support(x, y.float(), calib_frac=0.5)
    _ran_in_eval_mode(model.embedding_model)
    _assert_mode(model, training)
    covariance = model.model.covariance.clone()
    out = model.predict(x[:5])
    assert_valid_prediction(out, 5, CLASSES)

    model.eval()
    torch.manual_seed(1)
    model.update_support(x, y.float(), calib_frac=0.5)
    assert torch.equal(model.model.covariance, covariance)
    _assert_same_output(out, model.predict(x[:5]))


@_MODES
def test_gp_update_support_restores_callers_mode(training):
    model, x, y = _gp()
    _set_mode(model, training)
    precision = model.model.precision.clone()
    seen_data = model.model.seen_data.clone()
    model.embedding_model.modes.clear()
    torch.manual_seed(1)  # the support draw
    model.update_support(x, y.long(), support_size=10)
    _ran_in_eval_mode(model.embedding_model)
    _assert_mode(model, training)
    torch.testing.assert_close(model.model.precision, precision, atol=0, rtol=0)
    torch.testing.assert_close(model.model.seen_data, seen_data, atol=0, rtol=0)
    prototypes = model.prototypes.clone()
    out = model.predict(x[:5])
    assert_valid_prediction(out, 5, CLASSES)

    model.eval()
    torch.manual_seed(1)
    model.update_support(x, y.long(), support_size=10)
    torch.testing.assert_close(model.prototypes, prototypes)
    _assert_same_output(out, model.predict(x[:5]))


def _predict(model, x, y):
    model.predict(x[:5])


def _update_support(model, x, y):
    if isinstance(model, eq.EquineProtonet):
        model.update_support(x, y.float(), calib_frac=0.5)
    else:
        model.update_support(x, y.long(), support_size=10)


def _calibrate(model, x, y):
    model.calibrate_temperature(x, y)


@_MODES
def test_gp_calibrate_temperature_restores_callers_mode(training):
    """calibrate_temperature() computes in eval mode without touching the Laplace
    buffers and restores the caller's mode."""
    model, x, y = _gp()
    precision = model.model.precision.clone()
    seen_data = model.model.seen_data.clone()
    init_temp = model.temperature.clone()

    _set_mode(model, training)
    model.embedding_model.modes.clear()
    model.calibrate_temperature(x, y)
    _ran_in_eval_mode(model.embedding_model)
    _assert_mode(model, training)
    assert not model.temperature.requires_grad
    torch.testing.assert_close(model.model.precision, precision, atol=0, rtol=0)
    torch.testing.assert_close(model.model.seen_data, seen_data, atol=0, rtol=0)
    calibrated = model.temperature.clone()
    assert not torch.equal(calibrated, init_temp)

    model.temperature.copy_(init_temp)
    model.eval()
    model.calibrate_temperature(x, y)
    torch.testing.assert_close(calibrated, model.temperature)


@_MODES
def test_protonet_calibrate_temperature_restores_callers_mode(training):
    """calibrate_temperature() computes in eval mode and restores the caller's mode."""
    model, x, y = _protonet()
    init_temp = model.temperature.clone()

    _set_mode(model, training)
    model.embedding_model.modes.clear()
    model.calibrate_temperature(x, y)
    _ran_in_eval_mode(model.embedding_model)
    _assert_mode(model, training)
    assert not model.temperature.requires_grad
    calibrated = model.temperature.clone()
    assert not torch.equal(calibrated, init_temp)

    model.temperature.copy_(init_temp)
    model.eval()
    model.calibrate_temperature(x, y)
    torch.testing.assert_close(calibrated, model.temperature)


_ENTRY_POINTS = pytest.mark.parametrize(
    "entry_point",
    [_predict, _update_support, _calibrate],
    ids=["predict", "update_support", "calibrate"],
)


@pytest.mark.parametrize("fails_in", ["forward", "train(False)"])
@_ENTRY_POINTS
@_MODES
@_BUILDERS
def test_mode_restored_when_the_entry_point_raises(
    build, training, entry_point, fails_in
):
    """An exception inside predict/update_support/calibrate, or from the embedding's
    ``train(False)`` on the way in, still leaves the caller's mode in place."""
    model, x, y = build() if fails_in == "forward" else build(_fails_to_eval)
    _set_mode(model, training)
    if fails_in == "forward":
        model.embedding_model.fail_next = True
    else:
        model.embedding_model.fail_eval = True
    with pytest.raises(RuntimeError, match="embedding failed"):
        entry_point(model, x, y)
    _assert_mode(model, training)
    assert model.embedding_model.training is training
    assert not model.temperature.requires_grad


@_ENTRY_POINTS
@_BUILDERS
def test_every_flag_is_restored_when_train_false_raises_again(build, entry_point):
    """A frozen embedding whose ``train(False)`` raises each time it is called, also
    when its eval mode is restored: every module keeps the caller's flag."""
    model, x, y = build(_fails_to_eval)
    model.train()
    model.embedding_model.eval()
    modes = {name: m.training for name, m in model.named_modules()}
    model.embedding_model.fail_eval = True
    with pytest.raises(RuntimeError, match="embedding failed"):
        entry_point(model, x, y)
    assert {name: m.training for name, m in model.named_modules()} == modes


def _batchnorm_embedding() -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.Linear(FEATURES, 16),
        torch.nn.BatchNorm1d(16),
        torch.nn.ReLU(),
        torch.nn.Linear(16, CLASSES),
    )


def _protonet_with(make_embedding, **kwargs):
    data = overlapping_dataset(120, seed=8)
    model, x, y = quick_protonet(make_embedding, data=data, **kwargs)
    return model, x, y.long()


def _gp_with(make_embedding):
    return quick_gp(
        make_embedding, num_epochs=10, data=overlapping_dataset(120, seed=8)
    )


@pytest.mark.parametrize(
    "entry_point",
    [_predict, _update_support, _calibrate],
    ids=["predict", "update_support", "calibrate"],
)
@pytest.mark.parametrize("build", [_protonet_with, _gp_with], ids=["protonet", "gp"])
def test_frozen_embedding_stays_frozen(build, entry_point):
    """The frozen-backbone fine-tune idiom survives an inference call in between.

    ``model.train(); model.embedding_model.eval()`` keeps BatchNorm statistics (and
    dropout) fixed while the head trains. predict/update_support restore every
    submodule's own mode: the embedding stays in eval mode and its running statistics
    are untouched.
    """
    model, x, y = build(_batchnorm_embedding)
    bn = model.embedding_model[1]
    model.train()
    model.embedding_model.eval()
    running_mean = bn.running_mean.clone()
    entry_point(model, x, y)
    assert model.training is True
    assert model.embedding_model.training is False
    assert bn.training is False
    torch.testing.assert_close(bn.running_mean, running_mean, atol=0, rtol=0)
    # and the reverse mix is kept too
    model.eval()
    model.embedding_model.train()
    entry_point(model, x, y)
    assert model.training is False
    assert model.embedding_model.training is True


@pytest.mark.parametrize("frozen", ["embedding", "first-block"])
@pytest.mark.parametrize("build", [_protonet_with, _gp_with], ids=["protonet", "gp"])
def test_train_model_keeps_frozen_submodules_in_eval_mode(build, frozen):
    """``train_model`` runs a submodule whose parameters are all frozen in eval mode:
    its dropout is off and its BatchNorm statistics stay bit for bit as they were. A
    block with trainable parameters runs in training mode."""
    embedding = torch.nn.Sequential(
        *(
            torch.nn.Sequential(
                spectral_norm(torch.nn.Linear(width, CLASSES)),
                torch.nn.BatchNorm1d(CLASSES),
                torch.nn.Dropout(0.5),
            )
            for width in (FEATURES, CLASSES)
        )
    )
    (embedding if frozen == "embedding" else embedding[0]).requires_grad_(False)
    before = copy.deepcopy(embedding.state_dict())
    modes: list[list[bool]] = [[], []]
    for block, seen in zip(embedding, modes):
        block[2].register_forward_pre_hook(
            lambda m, _, seen=seen: seen.append(m.training)
        )
    build(lambda: torch.nn.Sequential(embedding))
    after = embedding.state_dict()
    changed = [name for name in before if not torch.equal(before[name], after[name])]
    assert modes[0] and not any(modes[0])
    if frozen == "embedding":
        assert not any(modes[1]) and not changed
    else:
        assert modes[1][0] and "1.1.running_mean" in changed
        assert all(name.startswith("1.") for name in changed)


class MergingLinear(torch.nn.Linear):
    """``Linear`` with a low-rank adapter that ``train()`` merges and unmerges.

    Modelled on loralib's ``Linear(merge_weights=True)``: ``train(False)``
    adds ``lora_b @ lora_a`` into ``weight`` and the forward uses ``weight``
    alone; ``train(True)`` subtracts it again and the forward adds the
    adapter's output. ``lora_a`` and ``lora_b`` get gradients only while
    unmerged.
    """

    def __init__(self, in_features: int, out_features: int, rank: int = 2) -> None:
        super().__init__(in_features, out_features)
        self.lora_a = torch.nn.Parameter(0.1 * torch.randn(rank, in_features))
        self.lora_b = torch.nn.Parameter(0.1 * torch.randn(out_features, rank))
        self.merged = False

    def train(self, mode: bool = True) -> "MergingLinear":
        super().train(mode)
        with torch.no_grad():
            if mode and self.merged:
                self.weight -= self.lora_b @ self.lora_a
                self.merged = False
            elif not mode and not self.merged:
                self.weight += self.lora_b @ self.lora_a
                self.merged = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = super().forward(x)
        if not self.merged:
            out = out + x @ (self.lora_b @ self.lora_a).t()
        return out


def _merging_embedding() -> torch.nn.Sequential:
    return torch.nn.Sequential(
        MergingLinear(FEATURES, 16), torch.nn.ReLU(), torch.nn.Linear(16, CLASSES)
    )


@pytest.mark.parametrize(
    "entry_point",
    [_predict, _update_support, _calibrate],
    ids=["predict", "update_support", "calibrate"],
)
@pytest.mark.parametrize("build", [_protonet_with, _gp_with], ids=["protonet", "gp"])
def test_train_side_effects_are_undone(build, entry_point):
    """A submodule whose train() does more than set its flag is fully restored.

    Entering eval mode merges the adapter. After predict/update_support in
    training mode the adapter is unmerged again and receives gradients; in
    eval mode it stays merged.
    """
    model, x, y = build(_merging_embedding)
    layer = model.embedding_model[0]
    model.train()
    assert not layer.merged
    weight = layer.weight.detach().clone()
    entry_point(model, x, y)
    assert layer.training is True
    assert not layer.merged
    torch.testing.assert_close(layer.weight, weight)
    model.zero_grad()
    model.embedding_model(x[:8]).sum().backward()
    assert layer.lora_a.grad is not None
    assert layer.lora_a.grad.abs().sum() > 0
    # and a caller in eval mode keeps the adapter merged
    model.eval()
    entry_point(model, x, y)
    assert layer.training is False
    assert layer.merged


def test_gp_manual_fine_tune_loop_with_predict_per_epoch():
    """A hand-written fine-tune loop (model.train(), reset_precision_matrix(),
    training batches through model(xs), predict on validation data at the end
    of each epoch) runs for two epochs: predict does not consume the training
    budget of the precision matrix and does not knock the model out of
    training mode."""
    model, x, y = _gp()
    val = x[:5]
    loss_fn = torch.nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    model.train()
    out = None
    for _ in range(2):
        model.model.reset_precision_matrix()
        for start in range(0, x.shape[0], 32):
            opt.zero_grad()
            xs = x[start : start + 32]
            ys = y[start : start + 32].long()
            loss = loss_fn(model(xs), ys)
            loss.backward()
            opt.step()
        assert model.training and model.model.training
        out = model.predict(val)
        assert model.training and model.model.training
    assert out is not None
    assert_valid_prediction(out, 5, CLASSES)


def test_gp_train_mode_forward_invalidates_the_cached_covariance():
    """A predict before the epoch's last batch must not freeze the Laplace covariance.

    predict is allowed there when that batch is smaller than
    ``train_batch_size`` (more than ``num_data - train_batch_size`` rows have
    been seen). It computes in eval mode, which caches the covariance from the
    precision matrix accumulated so far and clears ``recompute_covariance``.
    The last training forward keeps accumulating and marks the cache stale.
    """
    model, x, _ = _gp()
    laplace = model.model
    num_data = laplace.num_data
    assert num_data == x.shape[0] and laplace.train_batch_size == 32
    model.train()
    laplace.reset_precision_matrix()
    with torch.no_grad():
        for start in range(0, 96, 32):  # 96 > num_data - train_batch_size
            model(x[start : start + 32])
    model.predict(x[:5])  # allowed here; caches a covariance from 96 rows
    assert laplace.recompute_covariance is False
    with torch.no_grad():
        model(x[96:num_data])  # the epoch's last batch
    assert laplace.recompute_covariance is True
    model.eval()
    out = model.predict(x[:5])
    covariance = laplace.covariance.clone()
    laplace.recompute_covariance = True  # force a recompute from the full precision
    reference = model.predict(x[:5])
    assert torch.equal(laplace.covariance, covariance)
    _assert_same_output(out, reference)
