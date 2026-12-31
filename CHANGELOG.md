# Changelog

## Unreleased

### Added
- The constructor settings that 0.1.8 did not have are keyword-only: `pred_cov_type`,
  `min_kde_samples`, `cov_reg_type` and `ood_distance` of `EquineProtonet`, and
  `length_scale` of `EquineGP`.
- **`EquineProtonet(pred_cov_type=)`**: the covariance type of the class
  distances at prediction, which 0.1.8 fixed at DIAGONAL (`None` keeps
  DIAGONAL). Saved only when not the default. With `relative_mahal`, UNIT can
  score OOD examples as less unusual than the test set: of 126 models trained on
  the toy and VNAT data with the default model head and `ood_distance`, the OOD
  AUROC fell below 0.5 on 54 with UNIT and on none with DIAGONAL or FULL (#349).
  On frozen DINOv2 and CLIP embeddings of 80 CIFAR-100 classes, UNIT had an
  accuracy 0.016 to 0.048 higher than DIAGONAL and an OOD AUROC, with the other 20
  classes as OOD, that differed by -0.005 to 0.012 (5 class splits).
- **`update_support(calib_x=, calib_y=)`**: an explicit calibration set for
  the outlier scores, so the whole support is kept and the split is
  reproducible. Keyword-only; both or neither. Each class takes the rows of
  `calib_y` equal to its label exactly, so a class that `calib_y`'s dtype
  cannot hold (2049 in float16) has none. `update_support`'s refusal of a
  class with too few calibration examples then adds `The dtype float16 holds
  no 2049; pass int64 labels.` when int64 holds the class.
- **`EquineProtonet(min_kde_samples=k)`**: a class with fewer than `k`
  calibration examples, or whose calibration OOD distances are equal up to
  rounding (as defined under Fixed; a single example's always are), shares
  one outlier-score KDE fitted on every calibration example, in
  `update_support` and `train_model`. With `k` set, both raise `ValueError`
  when the calibration examples are fewer than 2, are all copies of one row,
  or have OOD distances all equal up to rounding. In 0.1.8 a
  class with fewer than 2 calibration examples or equal distances failed
  with a scipy error; `None` (the default) refuses such a class with a
  message naming it. With a UNIT `pred_cov_type`, `update_support` accepts a
  class with one support example. Assigning `min_kde_samples` a value other
  than `None` or an int of at least 1 raises `ValueError` with the
  constructor's message, and `save` refuses an unpickled model holding one.
- **`EquineProtonet(cov_reg_type=)`**: `"epsilon"` or `"shared"`, which blends
  each DIAGONAL or FULL class covariance with the covariance pooled over the
  classes and uses a UNIT covariance as is. `None` (the default) uses
  `"shared"` for FULL covariances (#349) and `"epsilon"`, which 0.1.8 used for
  every type, for the others. A FULL covariance of a class with at most
  `emb_out_dim` support examples is singular, and with `"epsilon"` the
  directions its examples do not span can dominate the distances: with 10
  support examples per class and `emb_out_dim=10`, a FashionMNIST model trained
  with FULL ended at a loss above 1,600, against 0.3 with `"shared"`. A model
  file with a FULL `pred_cov_type` and without the setting loads with
  `"epsilon"`, as it was fitted. Any other string, or `"shared"` with a UNIT
  `cov_type` and `pred_cov_type` (where it would never apply), raises
  `ValueError`; a value that is not `None` or a string is a type error while
  contracts are on (beartype's `BeartypeCallHintParamViolation`) and
  `ValueError` under `python -O`. In 0.1.8 it was not a parameter, and
  `"shared"` was reachable only by setting the attribute on the model's
  `Protonet` (`model.model.cov_reg_type`); on a default model (UNIT training)
  it applied at prediction, which used DIAGONAL. That configuration is
  accepted. Saved when it is not `None` or `pred_cov_type` is FULL.
- **`SpectralResidualMLP`, SNGP's embedding** (registered as
  `equine.spectral_residual_mlp`). A linear projection and `num_blocks`
  residual blocks `h + coefficient * relu(W h + b)` whose weights are
  spectrally normalized, then a spectrally normalized projection. Once torch's
  power-iteration estimate of each weight's largest singular value has
  converged, each block changes the distance between two hidden states by a
  factor between `1 - coefficient` and `1 + coefficient` (default 0.95). The
  input and output projections have no such lower bound, and `EquineGP`'s
  variance is not guaranteed to grow with an input's distance from the training
  data. Its arguments are validated like `MLP`'s (`MAX_HIDDEN_LAYERS` caps
  `num_blocks`, `MAX_PARAMETERS` the size), and it saves as a recipe like any
  registered architecture. `save()` refuses a model whose `coefficient` was
  assigned after construction, naming both values; build the module with that
  `coefficient` instead. A model using it cannot be pickled: torch serializes
  parametrized modules only through `state_dict()`, which `save()` uses;
  `copy.deepcopy` works.
- `EquineProtonet.train_model` returns each episode's loss, in episode
  order, as `"train_loss"`, a list of floats (empty when no episode ran). The
  losses are kept as tensors during training, in float32 or (from the first
  float64 loss on) float64, and converted to floats once after the last
  episode. In 0.1.8 it returned no loss.
- **`EquineGP(length_scale=)`**: the length scale of the GP's Gaussian kernel.
  `None` (the default) uses `sqrt(emb_out_dim)`, the norm that the projected
  embeddings it compares have at first. EQUINE 0.1.8 used 1, at which two
  examples more than a few units apart look unrelated: a GP could learn its
  training data and guess on new examples (#433). On frozen 84-wide
  FashionMNIST features its test accuracy was 0.21, and is 0.90 now. New models
  give different predictions. The default suits wide embeddings, such as those of
  a pretrained encoder. For narrow ones a shorter length scale can separate OOD
  examples better: `emb_out_dim**0.5 / 2` raised the OOD AUROC of `ood_scores` by
  0.014 to 0.019 on VNAT, and `length_scale=1.0`, 0.1.8's kernel, can help on data
  with very few features, such as the 2-D toy data. A model file holds its kernel,
  so models saved before keep their predictions, also when trained further. A
  value that is not `None` or a float from 1e-6 to 1e6 raises `ValueError`; one of
  another type is a type error while contracts are on (beartype's
  `BeartypeCallHintParamViolation`).
- **`EquineGP`'s projection is trained and starts orthogonal.** The matrix
  between the embedding model and the GP is a parameter (#248), trained if `opt`
  holds it; in a new model it keeps the distances between embeddings (#308). In
  EQUINE 0.1.8 it was a fixed Gaussian matrix, which stretched some directions far
  more than others. New models give different predictions. Against 0.1.8's matrix,
  with the other settings equal, the accuracy on toy, VNAT, FashionMNIST and
  synthetic data differed by -0.002 to 0.015 and the OOD AUROC of `ood_scores` by
  -0.009 to 0.029. Against a fixed orthogonal matrix, on frozen DINOv2 and CLIP
  embeddings of 80 CIFAR-100 classes, the accuracy was 0.010 to 0.028 higher and the
  AUROC 0.004 to 0.058 higher with 20 other classes as OOD; with handwritten digits
  it differed by -0.062 to 0.053. `model.model.random_matrix.requires_grad_(False)`,
  before `opt` is built, keeps the matrix as it is. A model file holds it, so models
  saved before keep their predictions; trained further, their matrix is trained too.
- **`EquineOutput.variances`** (#175): `EquineGP.predict` also returns the
  predictive variance of each example's logits, at least 0, before the
  temperature. It is usually larger for examples unlike the training data,
  while `ood_scores`, the normalized entropy of the probabilities, is also
  high for a familiar example between two classes. Its scale depends on the
  model and the training data. The `EquineOutput` documentation shows how to
  turn it into a score from 0 to 1: its rank among familiar examples that
  training did not see. It is `None` for `EquineProtonet`. `ood_scores`,
  training and model files do not change.

### Changed
- **Temperature calibration.** Both models have
  `calibrate_temperature(calib_x, calib_y)`, which `Equine` declares (#215).
  One call sets the temperature at which the examples have the lowest NLL; for an
  `EquineGP`, a share 1/(n+2) of the label of each of the n examples is spread
  over all classes, so that it is also calibrated when it classifies every
  example correctly. In
  EQUINE 0.1.8 the methods took a fixed number of small steps, so a call with
  the default settings barely moved the temperature (from 1.00 to 1.01 on an
  `EquineProtonet` whose best temperature was 2.5 to 3, #435), and
  `EquineProtonet.train_model` with `use_temperature` moved it to 1.02. The
  temperature stays as it was, with a `UserWarning`, when an `EquineProtonet`
  classifies
  every example correctly, as is common with few examples, or when the best one is
  higher and would leave the largest probability of the median example within 5% of
  an equal share, as for a model no better than guessing. Up to 1% of the examples
  (at least one) are left out of the fit, with a warning that counts them, when the
  model prefers another class to their label by more than 10 times the median range
  of its logits: one far too large value, such as a sentinel of 1e9, would decide the
  temperature (#453). When there are more such examples, all of them count, and the
  warning says so. Otherwise
  `EquineProtonet.calibrate_temperature` also sets `use_temperature` to True;
  without it, `predict` ignored the temperature it had fitted. Models calibrated
  anew give different probabilities, and an `EquineGP` also different
  `ood_scores`, which are the entropy of its probabilities; saved models keep
  theirs.
- `EquineGP.train_model` sets the temperature to `init_temperature` again, as
  `EquineProtonet.train_model` does with `use_temperature`. EQUINE 0.1.8 kept
  the temperature calibrated on the weights before the training (#453).
- **Python 3.11–3.15.** EQUINE requires Python 3.11 or later and supports
  Python 3.15 (EQUINE 0.1.8 supported 3.9 and later; 3.9 and 3.10 are end of
  life). On Python 3.15 it requires torch `>= 2.15`.
- **Dependency floors.** numpy `>= 2.0, < 3`, scipy `>= 1.13`, torchmetrics
  `>= 1.2.1` (the previous `>= 0.6` allowed releases that cannot import
  EQUINE's metrics, #201, #205), tqdm `>= 4.66.3`, beartype `>= 0.22.1`
  (`>= 0.23` on Python 3.15) and icontract `>= 2.6.2`. safetensors `>= 0.5.0` is a
  new dependency (model files are safetensors files, see below). The `tests` extra needs
  pytest `>= 7.3.2` and pytest-cov `>= 4.0`, and hypothesis `>= 6.105` with no
  upper bound (0.1.8 capped it below 6.151).
- The `tests` extra holds what the test suite needs, now including
  `pytest-xdist`; `pre-commit` and `codespell` move to a new `dev` extra
  (`pip install -e '.[dev]'`). The package metadata uses the PEP 639 license
  fields (`license = "MIT"`, `license-files`) instead of the license table
  and classifier that setuptools deprecates; building needs setuptools >= 77
  (#203).
- **Inference entry points compute in eval mode and restore the caller's
  mode** (#209, #179). `predict`, `update_support` and `calibrate_temperature`
  on both classes call `eval()` on the model for the duration of the call and
  then restore the mode every submodule had before it: each submodule whose class
  overrides `train()` gets `train()` with its previous mode, which undoes what its
  `train(False)` did (loralib layers with `merge_weights=True` unmerge their
  LoRA weights again and keep receiving gradients), and then every
  submodule's `training` flag is set back directly, also when a `train()` call
  raises. A prediction is the same
  in either mode and a hand-written fine-tune loop can call `predict` between
  epochs; `EquineGP.predict` after `model.train()` no longer accumulates into
  the Laplace precision matrix (which used to raise `Did not reset precision
  matrix at start of epoch`), calibrating an `EquineGP` after `model.train()`
  no longer adds the calibration batches to that matrix (EQUINE 0.1.8 added
  the first batch and raised the same error, or under `python -O` ran to the
  end with every batch added), `EquineProtonet.calibrate_temperature` after
  `model.train()` no longer applies dropout or updates the BatchNorm statistics
  of the embedding model, and a training-mode forward marks the cached
  Laplace covariance stale, so a covariance cached by a `predict` before the
  epoch's last batch (allowed once more than `num_data - batch_size` of the
  epoch's rows have been seen, that is, when the last batch is smaller than
  `batch_size`) is recomputed by the next eval-mode forward rather than
  reused. Because the flags are set back individually, an embedding frozen
  for fine-tuning (`model.train(); model.embedding_model.eval()`, keeping
  BatchNorm statistics and dropout fixed) is still frozen after the call, as
  is any other mix the caller set.
  `EquineGP.train_model` toggles training and eval mode on the
  wrapper rather than only on the inner module, and both classes leave the
  model in eval mode afterwards. `Protonet.update_support` computes the global
  moments of the support embeddings whatever mode the caller left the model in
  (via `train()`/`eval()`), so `update_support` works on a freshly constructed
  (untrained) `EquineProtonet`; the covariance choice per mode is unchanged
  and trained models produce the same numbers.
- **Inference embeds each input once and builds no autograd graph** (#173,
  #182, #212, #249). `predict` on both classes runs under `torch.no_grad()` and
  performs a single embedding pass (previously two); its outputs are ordinary
  tensors without a `grad_fn`, so input attribution through `predict` no
  longer works (use `forward`). `predict` no longer calls the `EquineGP` /
  `EquineProtonet` object or its inner module (`model.model`) through
  `nn.Module.__call__`, so forward hooks registered on those do not observe
  it; hooks on the embedding model still fire, once per call (previously
  twice). `EquineGP.forward` likewise no longer runs hooks registered on the
  inner `_Laplace` module (`model.model`), only on the wrapper and the
  embedding model. `EquineProtonet.update_support` and the OOD-calibration
  step of `EquineProtonet.train_model` also no longer call `model.model`
  through `__call__`, so hooks on it do not see those passes (temperature
  calibration still calls it), and hooks on the embedding model fire once per
  calibration pass there (previously twice). That calibration pass also runs
  under `torch.no_grad()` now. `save()` runs the embedding model on the first
  example of each class of the support, so its forward hooks fire once per class
  during a save. `EquineGP.update_support`
  embeds the support set once per class; loaded GP models
  expose `support_embeddings` (#214). The public
  `EquineGP.compute_prototypes()` still re-embeds the support and returns the
  prototypes without storing anything on the model.
- **Device handling** (#170, #177, #206, #216, #188). Both model classes now
  keep every tensor they own on their `device`: the `temperature` buffer, the
  support set, the GP's Laplace `seen_data` counter and the covariances it
  allocates. Inputs cross to the model in one place: the arguments of
  `predict`, `forward` and `compute_embeddings`, the support stored by
  `update_support` and the examples of `train_model` and
  `calibrate_temperature` are moved to the model device and, when floating
  point, cast to the model's parameter dtype (the embedding model's; for an
  `EquineGP` whose embedding has no parameters, such as `nn.Identity`, the
  Laplace head's). A float64 input to a float32 model used to raise; integer
  inputs, e.g. embedding indices, keep their dtype. A floating input to an
  `EquineProtonet` whose embedding has no parameters keeps its dtype; on MPS,
  which has no float64, a float64 one raises `ValueError` saying to pass it as
  float32. `EquineProtonet.train_model`
  samples its episodes and support where the dataset is and moves each batch
  at that boundary. `EquineGP.device`
  is a `str` like `EquineProtonet.device`; `EquineGP.device_type` is
  removed (see below). `model.to(...)`, like `cpu()`, `cuda()` and the
  dtype casts, also moves the support, its embeddings, the prototypes and the
  covariances. Afterwards `device` (and the inner `Protonet`'s) names the
  device they are on: it is unchanged when it already names that device, and
  otherwise becomes that device's name (`"mps:0"` after `model.to("mps")` from
  the CPU, `"cpu"` after `cpu()` or `float()` on a model unpickled onto the CPU
  from a CUDA host). A dtype cast of a fitted `EquineProtonet` casts its
  UNIT and DIAGONAL covariances too, so a model cast to float16 or bfloat16
  computes its distances and returns its probabilities in that dtype. FULL
  covariances stay in float64 (see Fixed), and the distances and probabilities
  of a half-precision model with them are float32. `predict` raises
  `ValueError` when a float16 squared distance overflows, or when the
  cast overflowed a covariance (a variance above a narrower dtype's largest
  value, 65504 in float16, also after casting back to float32), naming the
  repair: `update_support` after the cast, which rebuilds the covariances
  from the cast model's embeddings (`train_model` rebuilds them too).
  EQUINE 0.1.8 kept the covariances in their dtype through a cast and
  predicted with DIAGONAL class and OOD covariances whatever its
  `cov_type`: on 1,000 random models (a random `Linear` embedding) per dtype
  with `cov_type=CovType.FULL`, a cast to
  float16 or bfloat16 and back to float32, which rounded the embedding
  model's weights, moved probabilities by at most 0.0056 (float16) or 0.022
  (bfloat16), and a model whose weights and inputs float16 holds exactly
  predicted bit for bit as before a float16 round trip. Models fitted by
  `train_model` in float32 and cast to float16 or bfloat16 predicted float32
  probabilities (UNIT, DIAGONAL or FULL `cov_type`, inputs of standard
  deviation 1 and 300, CPU and MPS), and so did models cast to float16 and
  back to float32 at standard deviation 1000 or fitted in float64 at 1e25
  and cast to float32 (CPU, within 1e-6 of the fitted model).
  `EquineGP.load` and `load_equine_model`
  accept `device=` (positional second argument) like `EquineProtonet.load`;
  an explicit device is checked before the file is read, and `meta`, an
  unavailable device or an index at or above the device count (`cuda:7` on a
  one-GPU machine, `mps:1`) raises `ValueError`; so does loading a file
  whose tensors have a dtype the device lacks (float64 on MPS), naming the
  dtype. A file records its model's `device`, where a load without `device=` builds
  the model; pass `device="cpu"` to load one saved from an accelerator
  on a machine without one.
- **Model files no longer embed executable code** (#191). `save()`
  stores the embedding model as a recipe (the name of a registered architecture
  plus its constructor arguments) and a `state_dict`, and the dtypes of its
  floating buffers outside the `state_dict`, which loading gives the rebuilt
  module's buffers of those names. Register your embedding class once:

  ```python
  @equine.embedding_architecture("myproject.encoder")
  class Encoder(torch.nn.Module):
      def __init__(self, in_features: int, out_features: int): ...
  ```

  Constructor arguments must be plain values (numbers, strings, booleans,
  `None`, and lists, tuples and dicts of those, with `str` or `int` dict
  keys). The shipped `equine.MLP` is already registered. The example
  notebooks now register their embedding architectures.
- **Model files are safetensors files** (#168, #287). `save()` writes the
  tensors as a safetensors file, and the settings, the embedding recipe and the
  train summary as JSON in its header (`equine_format_version` 4; EQUINE 0.1.8
  wrote none). The weights are those of eval mode, which a loralib layer with
  `merge_weights=True` holds merged, and `frozen` names the parameters without
  `requires_grad`; a loaded model has the same ones, as in 0.1.8 (#452).
  An `EquineGP` file also stores `input_example`: zero rows of
  the shape of the examples the model trained on, in the dtype the model
  casts its input to, if a model file stores that dtype. Loading refuses an
  `input_example` that is not a tensor of zero rows (shape `(0, ...)`) of a
  dtype a model file stores, or one that is complex while the model's
  parameters are real. A file whose embedding model has float64, float32, float16
  or bfloat16 buffers outside its `state_dict` also stores
  `embedding_buffer_dtypes`, the name and dtype of each; loading refuses one that
  is not a dict from names to those dtypes' names, and a recorded buffer in a
  dtype that the device the model is built on lacks (float64 on MPS), naming the
  buffer and `device='cpu'`. Values JSON does not hold
  (tuples, dict keys that are not strings, NaN and infinities, `OrderedDict` and
  its module versions,
  `torch.Size`) are tagged, so they load back as they were saved, and
  `utils.load_checkpoint(map_location=)` moves the tensors an `OrderedDict`'s
  module versions hold with the others. Loading reads no pickle and runs no
  code from the file. Files written by earlier releases
  are refused with `equine.LegacyFormatError`, a `ValueError`. Rewrite each one
  once, passing the embedding architecture it was built from (only for files
  you trust: the upgrade unpickles the file without restrictions and loads its
  TorchScript):

  ```python
  # from Python
  from equine.upgrade import upgrade_model_file
  upgrade_model_file("old.eq", Encoder(6, 3))
  ```

  ```shell
  # or from the command line
  python -m equine.upgrade old.eq --import myproject.models \
      --recipe '{"builder": "myproject.encoder", "kwargs": {"in_features": 6, "out_features": 3}}'
  ```

  The upgrade copies the TorchScript weights into the architecture (including
  tensors the old module kept as plain attributes), writes a data-only file,
  loads it back and checks that its embedding reproduces the old one on the
  file's support rows and on any check inputs before replacing anything.
  `EquineGP` files usually store no support rows (`vis_support=False` is the
  default), and the upgrade refuses a file it cannot check, writing nothing.
  Pass inputs to compare on, one per row: `check_inputs=X` from Python, or
  `--check-inputs FILE` with a tensor saved by `torch.save`. To upgrade
  without the check, pass `allow_unchecked=True` (`--no-check`). The upgrade
  reads the file with `torch.load(weights_only=True)` first, and unpickles a
  file from an earlier release only after the recipe, the architecture, the
  check inputs and the output path have been validated. It stores a 0.1.x
  file's calibrated temperature as a float32 tensor and sets `init_temperature`
  to 1.0, the 0.1.x default, and writes the covariance computed from an
  `EquineGP` file's precision matrix. It refuses a file whose calibrated
  temperature is not a finite number above 0 (0.1.x calibration could drive it
  below zero, which reverses the class ranking), naming how to set it in the
  file, one whose precision matrix does not invert to a positive-definite
  covariance, and one whose embedding holds a parameter with NaN or infinite
  values or a buffer or tensor attribute with NaN values, naming them. EQUINE
  0.1.8 loaded such a file: with NaN embedding weights, an `EquineProtonet`
  predicted uniform class probabilities, and an `EquineGP` raised an error at
  `predict` (under `python -O` it returned NaN probabilities and OOD scores).
  A refused file is left unchanged, and the refusal names a repair. The upgrade
  writes to a temporary file whose name has a fixed length, whatever the output's
  name, so it upgrades a file in place whatever the length of its name.
  A file written by a development build before format 4 is not converted; save
  the model again, or retrain it.
- Upgrading a file saved by EQUINE 0.1.x needs torch 2.15 or earlier, because
  torch 2.16 removed TorchScript. With torch 2.16, `upgrade_model_file` and
  `python -m equine.upgrade` refuse the file with a message saying that this
  torch has no `torch.jit.load`, and leave the file unchanged.
- `load_equine_model` accepts `embedding_model` (keyword-only), like
  `EquineProtonet.load` and `EquineGP.load`. A load that raises leaves that
  module's parameters and buffers (their device, dtype, values, `.grad` and
  `requires_grad`) and its submodules' modes as they were; what its
  `set_extra_state` wrote stays.
- Assigning another module to `model.embedding_model` raises `AttributeError`
  naming the repair, a new model. EQUINE 0.1.8 took the assignment, and
  `predict` and `train_model` kept using the old module (#452).
- Requires `torch >= 2.14.1`, which has an MPS kernel for the entropy that
  `EquineGP` uses, so `EquineGP` trains and predicts on MPS (with EQUINE 0.1.8
  and torch 2.6 or 2.9, `EquineGP.predict` raised `NotImplementedError` there).
  On macOS this means an Apple silicon Mac with macOS 14 or later: torch 2.12 and
  later publish macOS wheels only for those, so Intel Macs are not supported.
- `save()` refuses a `train_summary` entry or embedding extra state that is not a
  plain value, a tensor, a `torch.Size` or an `OrderedDict`, and a tensor in either
  that is quantized or carries Python attributes. Dict keys must be `str` or `int`;
  in `train_summary` they may also be `float`, `bool` or `None`. It also refuses a
  tensor anywhere in the model that is nested, not dense or of a dtype a model file
  does not store (only float64, float32, float16, bfloat16, complex128, complex64,
  complex32, int64, int32, int16, int8, uint8 and bool are stored), a
  `torch.Size` with a negative or non-int size, an `OrderedDict` whose
  `_metadata` is not a dict, settings, a
  recipe, feature and label names and a summary that need more than 4 MiB of JSON
  (a recipe whose lists contain each other many levels deep can reach it), a
  model file header longer than 12 MiB, an integer or bool tensor of the
  embedding holding a value outside the range of the dtype its recipe builds
  (loading refuses such a file too), and a `feature_names` or `label_names` that
  is a string, naming it and the repair (a list of strings).
  `EquineProtonet.save()` and `equine.upgrade` refuse an outlier-score KDE
  whose weights are not all equal,
  naming its label: a model file stores unweighted KDEs (EQUINE 0.1.8 pickled the
  KDE with its weights; EQUINE fits only unweighted ones).
- Loading refuses a header other than the ones `save` writes: a header longer
  than 12 MiB, other metadata, a newer format version, JSON that is not strict
  or is larger than 4 MiB, and a stored tensor referenced from more than one
  place or from none (all checked before any tensor is read), then a tensor of a
  dtype `save` does not write, malformed tags, nesting deeper than `save` writes,
  and dict keys whose hashes repeat.
  safetensors refuses tensors whose bytes overlap or run past the file. Each
  tensor is read once. Recipes or settings that describe a model larger than
  the weights stored in the file are refused too, apart from the identity head
  of an `EquineProtonet` file without head weights. Known limit: the work done
  after loading grows with the number of support rows times the embedding's
  width (embedding the support set of a file without `support_embeddings`) and, for
  an `EquineProtonet` file without
  head weights, with the square of that width (building the identity head), and,
  for an `EquineGP` file, with the cube of `num_random_features` (the Cholesky
  factorization that checks its stored covariance), so it can exceed the file's
  size even for an honest file.
- **Loading a model embeds one support example**; EQUINE 0.1.8 embedded the whole
  support for both classes. `save()` writes the model's `support_embeddings`, one row
  for each support example, and the loaded model holds them, also when the embedding
  model changed after the last fit or the model is loaded onto another device; an
  `EquineGP`'s prototypes are their means. The first example of the support is
  embedded, so an embedding model (the file's, or the `embedding_model=` passed) that
  cannot read that example, or does not output one row of the saved number of features
  for it, is refused. A file without `support_embeddings` has its whole support
  embedded: `equine.upgrade` writes such files, and so does `save()` when the
  embeddings are not one finite row for each support example, as after removing some
  without `update_support`. Loading
  refuses `support_embeddings` with other labels than the support (or in another
  order), another number of rows or features, a dtype that is not floating-point or
  that the device lacks, or a NaN or infinite value, naming the repair.
- Settings keys that the model class does not accept are refused with a
  `ValueError`. `EquineGP` files saved by EQUINE 0.1.5 or earlier store
  `use_temperature`, which EquineGP has not accepted since 0.1.6 (such files
  failed to load); `equine.upgrade` drops it, and predictions are unchanged.
- `EquineGP` files saved by EQUINE 0.1.7 or earlier do not store
  `num_random_features`, so 0.1.8 failed to load one with a number other than
  1,024. `equine.upgrade` takes the number from the file's precision matrix.
- `EquineGP.load` and `EquineProtonet.load` refuse a file whose `train_summary`
  is not a dictionary with a string `modelType`, as `load_equine_model` does,
  and `save()` refuses such a model, naming the repair. EQUINE 0.1.8's class
  loaders loaded such a file, and its `load_equine_model` raised `TypeError` (a
  `train_summary` that is not a dictionary), `KeyError` (one without
  `modelType`) or `ValueError: Unknown model type` (a `modelType` such as 3).
  Loading also refuses, naming the entry and the repair, a file whose
  `laplace_model_save` (apart from the precision matrix, which a loaded model
  does not read to predict) or `model_head_save` holds a NaN or infinite value,
  whose outlier-score KDEs and support hold different labels, or whose
  `seen_data` is not above `num_data` minus `train_batch_size`; and `save()`
  refuses a model that would write such a file, writing nothing (EQUINE 0.1.8
  saved an `EquineProtonet` whose support `model.model.update_support` had
  replaced with other labels than its KDEs'). EQUINE 0.1.8 loaded such files: a
  NaN in the Laplace weights made `predict` fail its postcondition (NaN
  probabilities and OOD scores under `python -O`), a support without one of the
  KDE labels loaded with that class's column gone, and inconsistent counters
  made `predict` raise `AssertionError: Not seen sufficient data for precision
  matrix` (under `python -O` it predicted). Loading refuses a file whose
  support's classes hold examples of different shapes, and `save()` refuses
  such a model, naming the class, writing nothing; EQUINE 0.1.8 saved and
  loaded one whose embedding model read both shapes. `model.type(dtype)` leaves
  an `EquineGP`'s `seen_data` an int64 holding its count: the cast model
  predicts, saves and loads.
- A loaded model keeps its calibrated temperature, in float32 or float64 (a
  file's float16 or bfloat16 temperature loads as float32), and reports the
  `init_temperature` it was built with. `save()` stores the temperature as a
  tensor and `settings["init_temperature"]` as the constructor's value; EQUINE
  0.1.8 stored only the calibrated value, as `init_temperature`, so a loaded
  model rebuilt its temperature in the default dtype and reported the calibrated
  value as `init_temperature`, from which `EquineProtonet.train_model` restarted.
  `save()` refuses a model whose temperature is not a finite number above 0,
  writing nothing.
- A loaded `EquineGP` does not invert its precision matrix at its first
  prediction: `save()` stores the Laplace covariance the next prediction uses
  (float32 or wider), and the loaded model predicts with it. EQUINE 0.1.8
  stored the identity matrix for a model saved before its first prediction and
  inverted the precision matrix at the first prediction after a load. `save()`
  raises `torch.linalg.LinAlgError` and writes nothing when that precision
  matrix cannot be inverted (it holds NaN or infinite values, or is not
  positive definite) or the covariance to store is not a finite, symmetric,
  positive-definite matrix; EQUINE 0.1.8 saved a model whose precision matrix
  could not be inverted, and its first prediction then failed or used a
  covariance that was not that matrix's inverse.
- **Protonet OOD statistic.** The new `EquineProtonet` parameter
  `ood_distance` selects the statistic used with `relative_mahal=True` (the
  default): `"rmd_sqrt"` (the default, as in EQUINE 0.1.8) is the Mahalanobis
  distance to the predicted class's prototype minus the Mahalanobis distance
  to the mean of the support embeddings, and `"rmd_sq"` is the difference of
  the squared distances. Both are computed without the temperature, like the
  distances the outlier-score KDEs are fitted on; with `use_temperature=True`
  the temperature still scales the class probabilities. `save`
  writes the setting; a model file without it, which includes every file
  `equine.upgrade` writes from an EQUINE 0.1.x file, loads as `"rmd_sqrt"`.
  `load` builds the model from the file's settings and then sets
  `ood_distance`, so a subclass whose `__init__` does not take `ood_distance`
  loads files without the setting; a file that holds
  it needs a class whose `__init__` takes it. The outlier-score KDEs are fitted
  for the statistic in use: a fitted model refuses to predict or save after
  `ood_distance` changes (see below), and assigning a value other than
  `"rmd_sq"` or `"rmd_sqrt"` raises `ValueError` (#210). With `"rmd_sq"`,
  `update_support` and `train_model` refuse a class's calibration OOD distances
  whose variance float64 cannot hold (in a float64 model, squared Mahalanobis
  distances about 1e154 or more apart), naming `ood_distance="rmd_sqrt"` as a
  repair; with `min_kde_samples` set, such a class with at least
  `min_kde_samples` calibration examples shares the pooled KDE with a
  `UserWarning` naming it, and the pooled KDE is refused the same way, naming
  the classes that share it.
- A model file with an `equine_format_version` newer than this EQUINE's is
  refused with "Unsupported EQUINE model format version N".
- `Equine` declares `get_support()` and `update_support(support_x,
  support_y, *args, **kwargs)` as abstract methods, so a subclass of `Equine`
  must implement both. `update_support` on both model classes takes its
  options by keyword: `calib_frac` and `label_names` on `EquineProtonet`,
  `support_size` on `EquineGP` (passing them by position raises a
  `TypeError`, see below) (#215).
- `EquineProtonet.support`, `support_embeddings` and `prototypes` return the
  model's support examples, their embeddings and the class prototypes (the
  objects `get_support()` and `get_prototypes()` return; empty, and an empty
  tensor for `prototypes`, before the first support update) and are
  read-only: assigning one raises `AttributeError`. In EQUINE 0.1.8 they were
  empty containers that the model never filled. `Equine.__init__` no longer
  creates these attributes; `EquineGP.__init__` creates its own (#214).
- `EquineProtonet.cov_type`, `cov_reg_type` and `epsilon` read and set the
  model's `Protonet` (`model.model`), and `cov_type` takes effect at the next
  `train_model`; after a fit, a new `epsilon` or (unless `pred_cov_type` is
  UNIT) `cov_reg_type` makes the model refuse to predict or save (see below).
  `epsilon` (also `model.model.epsilon`) is 0, or a number that float32 holds as
  a finite value above 0: assigning another value raises `ValueError` naming it,
  the value and the repair, `save` refuses an unpickled model holding one, and
  `load` refuses a file whose `epsilon` is negative or that float32 rounds to 0
  or holds as infinity.
  `save` refuses a model whose `model.model.cov_type` is not a `CovType`,
  naming the value and the repair. In EQUINE 0.1.8 they were copies that an
  assignment changed without changing the model, and `save()` wrote the copy of
  `cov_type`, so the loaded model trained
  with another covariance than the saved one. A model file stores `epsilon`
  (EQUINE 0.1.8 did not, so the loaded model used 1e-05).
- After a fit (`train_model`, `update_support` or `load`), assigning a new
  value to `relative_mahal`, to `ood_distance` with `relative_mahal`, or to the
  `pred_cov_type`, `epsilon` or (unless `pred_cov_type` is UNIT)
  `cov_reg_type` of `model.model` (also through `model.epsilon` and
  `model.cov_reg_type`) makes `EquineProtonet.forward`, `predict`,
  `calibrate_temperature` and `save` raise `ValueError` naming the setting,
  until `update_support` or `train_model` refits the covariances and
  outlier-score KDEs or the fitted value is assigned back. In EQUINE 0.1.8 the
  model went on predicting with the covariances and KDEs of the old values
  (`relative_mahal = False` on a trained model moved its OOD scores by up to
  1.0).
- `EquineProtonet.predict` computes the OOD scores of the examples
  predicted as one class in one batched pass, instead of one
  `gaussian_kde.integrate_box_1d` call per example. The scores are the
  same apart from rounding in the last bits (#178).
- `generate_episode` and `generate_support` gather only the rows they
  keep (the support and the query examples) instead of every row of each
  selected class, and `update_support` on both classes no longer runs
  `torch.unique` over all the labels once per class. The random draws are
  the same `torch.randperm` calls, in the same order, so a seed selects the
  same rows until an episode draws from a large class, as described below
  (#196, #213).
- `EquineProtonet.train_model` finds the labels and each class's training
  examples once per call instead of once per episode. `EquineGP.train_model`
  (training and validation) reads a `TensorDataset` of dense tensors with at
  most 4 dimensions and of dtype uint8, int8 to int64, float16, bfloat16,
  float32, float64, complex64 or complex128 one batch at a time instead of one
  example at a time; subclasses of `TensorDataset`, other tensors and other
  datasets keep the `DataLoader`. The random draws are the same, so a seed
  selects the same batches, and the same episodes until one draws from a large
  class, as described below (#284).
- With more than 16 classes, `EquineProtonet.train_model`, `update_support`
  on both classes, `generate_support` and `stratified_train_test_split` take
  each class's examples from one stable sort of the labels instead of one
  comparison of the labels per class: the examples they draw, the counts
  they check, the calibration split (`calib_frac`) and each class's
  calibration distances for its outlier score. On a Mac (arm64) with 64 to
  1,623 classes this makes `EquineGP.update_support` 1.6 to 4.9 times,
  `EquineProtonet.update_support` 1.6 to 3.5 times and
  `EquineProtonet.train_model` (10 episodes) 1.5 to 4.5 times as fast, and
  the results and random draws are the same.
- `EquineProtonet.train_model` and `generate_episode` take the k =
  `support_size` + min(n - `support_size`, `episode_size // way`) examples of
  an episode's class of n training examples from k distinct random positions
  when n is more than 64k + 4096, and otherwise from the first k positions of
  one `torch.randperm(n)`, instead of indexing all n examples in permuted
  order; on a Mac (arm64), `train_model` with 200 episodes over 3 classes of
  66,667, 6,667 and 667 examples runs 1.86, 1.08 and 1.00 times as fast.
  For the same seed, the first episode that draws from a class of more than
  64k + 4096 training examples differs from earlier versions, and so does
  every random draw after it (the later episodes, the final support and the
  trained model); training whose episodes draw only from smaller classes
  makes the same `torch.randperm` calls.
- `EquineGP.train_model` adds each batch to the precision matrix in float64 (see
  the entry on nearly equal training rows under Fixed), on the CPU from a
  row-major copy of the transposed features instead of a transposed view and on
  CUDA with `addmm_`. On macOS, for a float32 model and a 64-row batch with 1,024
  random features, the update on the CPU takes 1.1 ms instead of 2.1 ms. For
  float64 models trained outside autocast, each batch's update can change by
  rounding, and inverting the precision matrix in `predict` can enlarge the
  change in the covariance, probabilities and OOD scores (#285).
- `EquineGP.train_model` adds the batches of an epoch to the precision matrix
  only when that epoch's validation metrics read it; the pass after the last
  epoch computes the matrix that `predict` uses. On macOS, 5 epochs on 20,000 to
  200,000 rows take 1.4 to 2.8 times less time on the CPU than when every epoch
  adds its batches. On MPS, where the sum now runs on the CPU, one epoch takes 1.6
  to 2.2 times as long as with EQUINE 0.1.8, and 5 epochs 0.7 to 1.1 times (#455).
- `EquineProtonet.predict` reads each OOD score from a float64 table of the CDF
  of the predicted class's outlier-score KDE, kept on the model, instead of
  summing a normal CDF over every KDE point. A `predict` that predicts a class
  with no table for its KDE's current points, weights and bandwidth builds one
  when it predicts the class for at least one eighth as many examples as the
  table has nodes (1,024 examples always suffice), which can make that call
  slower than before; a call with fewer examples of the class sums its KDE as
  before. Every call reads a class's table while its KDE keeps those values. An
  example's score can differ by up to 1e-13 depending on whether an earlier
  call built its class's table. Later calls that score many examples of a class
  with a table are faster; a call that scores a few examples of a class can
  take slightly longer than before. A table is not read after its KDE's points,
  weights or bandwidth change, pickling and `copy.deepcopy` leave the tables
  out, and they are never saved. A KDE is summed over its points as before when
  its table would need more than 8,192 nodes or more than 2**27 node-point
  pairs, or when it has a NaN or infinite point or weight, a negative weight,
  unequal weights whose sum differs from 1 by more than 1e-14, a bandwidth that
  is not a positive finite number, or all points equal with a bandwidth too
  small to separate two nodes; a zero bandwidth scores a distance equal to a
  point as half that point's weight. The table is within 1e-13 of the float64
  sum.
  The difference between the OOD distance and each KDE point is now taken in
  float64; when the distances and the points were both float32 or narrower, as
  in float32 models, it was taken in the wider of their two dtypes, so a
  float32 model's scores can change (by at most 6e-8 in the cases measured)
  (#286).
- `EquineGP.train_model` returns the mean of each epoch's batch losses as
  `"train_loss"`, a list of floats. It sums the losses in float32 on their
  device or, from an epoch's first float64 loss on, in float64 on that loss's
  device, and reads the sum once per epoch, where it read every batch's loss
  from the device and discarded the sum (#298).
- In evaluation mode (`predict`, and `forward` after `eval()`), `EquineGP`
  computes only the predictive variance of each example, the diagonal of the
  Laplace predictive covariance, instead of the whole batch-by-batch
  covariance matrix (1 GiB at 16384 rows in float32). Memory grows linearly
  with the batch size and large batches run faster; predictions are equal up
  to floating-point rounding (#181).
- `EquineProtonet.update_support`, the final support of `train_model`, and `load`
  of a file without `support_embeddings` embed a class of 2**15 support examples or
  more in chunks of 2**14 examples instead of in one pass, so the embedding model
  reads fewer than 2**15 support examples at a time; for an embedding model whose output
  for an example does not depend on the other examples in its batch, the
  embeddings and predictions equal those of one pass up to rounding (the same
  bits on the CPU on macOS in the cases measured; on Linux x86-64 with MKL, a
  model with a class of 40,000 examples predicted the same bits with DIAGONAL
  covariances; on MPS, the support embeddings of some class sizes differ by
  rounding).
- **Type annotations.** `load` on `Equine`, `EquineGP` and `EquineProtonet`
  is annotated to return `Self`, so a type checker reads
  `EquineProtonet.load(path)` as an `EquineProtonet` and `EquineGP.load(path)`
  as an `EquineGP` (EQUINE 0.1.8 annotated both as returning `Equine`).
  `EquineProtonet.model` is declared as a `Protonet` instead of a
  `torch.nn.Module`. The datasets that `EquineGP.train_model` takes are declared
  as `Dataset[Any]` instead of `Dataset`; they accept the same values. `Equine`
  declares `temperature` as a `torch.Tensor`, so a type checker accepts
  `model.temperature.item()` on any model, including one that
  `load_equine_model` returns (with EQUINE 0.1.8 pyright reported it as an error
  for `EquineGP` and `load_equine_model`). pyright reports no errors in `src/`
  and a 100% type-completeness score for the public API, and CI runs both checks
  (`tox -e pyright`) (#172, #208, #233).
- `generate_episode` accepts `support_size=1` (a one-shot episode;
  `EquineProtonet.train_model` still needs at least 2), and `generate_support`
  a support that takes every row of `train_x`: a `support_size` equal to the
  number of rows, or as many selected labels as rows with `support_size=1`.
  With contracts on, an icontract precondition refused both; under
  `python -O` they ran, as in EQUINE 0.1.8.
- `EquineGP.update_support` keeps every example of a class when that class is
  the only one in `support_y` and `support_size` is at least its count. With
  contracts on, an icontract precondition refused it; under `python -O` it
  ran, as in EQUINE 0.1.8.
- `cov_reg_type="shared"` with a UNIT covariance no longer warns
  ("reverting to epsilon regularization") at each covariance computation,
  which with the default UNIT `cov_type` meant every training episode. The
  UNIT covariance is used as is, as before.

- `EquineGP.train_model` refuses a `num_epochs` below 1 with `ValueError`.
  EQUINE 0.1.8 ran no epoch; a model trained before on fewer rows then failed
  `predict` with `Not seen sufficient data for precision matrix` (under
  `python -O` it predicted from its old precision matrix).
- `EquineGP.train_model` refuses `val_metrics` without a `validation_dataset`,
  which EQUINE 0.1.8 dropped, and with a `validation_dataset` of no example, on
  which EQUINE 0.1.8 computed the metrics (an accuracy of 0).
- `EquineGP.train_model` refuses validation labels that are not 1-D class
  indices, on which EQUINE 0.1.8 computed the metrics (labels such as 0.5). The
  labels are read once before training, without drawing from the global random
  number generator.
- `EquineGP` and `EquineProtonet` refuse an `init_temperature` below 1e-3, NaN,
  or too large for float32 (float64 under a float64 default dtype), where EQUINE
  0.1.8 built models that predicted NaN or, below 0, reversed the class ranking.
  `EquineGP.train_model`, and `EquineProtonet.train_model` with
  `use_temperature`, which restart the temperature from `init_temperature`, refuse
  the same values before anything changes, naming `model.init_temperature`; the
  Protonet of EQUINE 0.1.8 restarted from any value. Loading still accepts a file's `init_temperature` below 1e-3 (the
  constructor, a subclass's included, receives 1.0 and the loaded model holds
  the file's value), so a model loaded from such a file needs
  `model.init_temperature = 1.0` before such a `train_model`;
  `save()` and loading refuse one that is not finite and above 0.
- `brier_score`, `brier_skill_score`, `expected_calibration_error`,
  `generate_model_metrics` and `generate_model_summary` refuse labels that are
  not 1-D class indices of the probabilities' columns, and probabilities that
  hold NaN or infinity. The Brier scores also refuse probabilities outside
  [0, 1]; `expected_calibration_error` scores such finite values as logits,
  passing each row through a softmax, as EQUINE 0.1.8 did. EQUINE 0.1.8
  returned a value for a `(n, 1)` `y_test` (`brier_score` 6.67 for 30 rows of
  probabilities 1/3, above the largest Brier score, 2), for a label of 0.5, for
  infinite or 1e30 probabilities, for NaN ones (the Brier scores only under
  `python -O`: with contracts on their postcondition failed) and, in
  `expected_calibration_error`, for a label of -1. The three metrics refuse an
  empty `y_hat` and `y_test`, which EQUINE 0.1.8 scored NaN under `python -O`;
  `brier_skill_score` refuses one class (EQUINE 0.1.8: `ZeroDivisionError`).
- `stratified_train_test_split` refuses a NaN label, whose row EQUINE 0.1.8 left
  out of both splits under `python -O`.
- `mahalanobis_distance_nosq` refuses a `cov` holding NaN or infinity and an
  `x` that gives NaN or infinite distances, which EQUINE 0.1.8 returned, also
  under `torch.func.vmap`; a `cov` that is not positive definite raises
  `torch.linalg.LinAlgError` with a message of its own.
- `mahalanobis_distance_nosq` computes a float16 or bfloat16 `x` and `cov` in
  float32 and returns float32 distances; EQUINE 0.1.8 raised
  `NotImplementedError` (`"linalg_svd_cpu" not implemented for 'Half'`).
- `generate_episode` refuses a class with no more examples than `support_size`
  whichever classes the draw selects, and before drawing; EQUINE 0.1.8 refused
  it only when the draw selected it.
- Under `python -O`, these values that the type hints exclude raise
  `ValueError`, as beartype refuses them with contracts on: an `embedding_model`
  that is not a `torch.nn.Module`, an `EquineProtonet` `relative_mahal` or
  `use_temperature` that is not True or False, a `loss_fn` or `opt_class` that
  is not callable, an `opt`, `scheduler`, `val_metrics`, `label_order` or
  `selected_labels` of another type, a `model` or `eq_preds` of another type in
  the summary and metric helpers, and these, with which EQUINE 0.1.8 ran: a
  `Subset` in `EquineProtonet.train_model`, a `torch.device` as `device`, an int
  `init_temperature`, `relative_mahal` or `use_temperature`, `val_metrics` that
  are not torchmetrics `Metric`s and a non-`str` `date_trained`.
- `save()` refuses an `EquineProtonet` whose `relative_mahal` or
  `use_temperature` is not True or False (an EQUINE 0.1.8 model built so under
  `python -O` and unpickled), writing nothing.
- `save()` and the class loaders `EquineGP.load` and `EquineProtonet.load` take
  a `pathlib.Path` or another `os.PathLike` path with contracts on, as under
  `python -O`; with EQUINE 0.1.8 their type hints made beartype refuse one.
- `EquineGP.forward` on a float16 or bfloat16 model returns float32 logits,
  which do not overflow at a temperature of 1e-3; EQUINE 0.1.8 returned logits
  in the model's dtype.

### Deprecated
- `equine.upgrade`: it converts files saved by EQUINE 0.1.x in this release and
  is removed in the next release. Running it emits a `FutureWarning` (the
  command line prints it).

### Removed
- `EquineGP.calibrate_model`, and the `num_calibration_epochs` and
  `calibration_lr` parameters of `EquineProtonet.calibrate_temperature` and
  `EquineProtonet.train_model`: call `calibrate_temperature(calib_x, calib_y)`
  (see Changed).
- TorchScript in model files: `save(..., allow_executable=True)`,
  `load(..., trust_executable=True)` and the `trust_executable` argument of
  `load_equine_model`. A file saved by EQUINE 0.1.x, which stores its
  embedding model as TorchScript, is refused with a message that points to
  `equine.upgrade`, which converts it.
- The `torch < 2.10` cap; torch is now `>= 2.14.1, < 3`.
- Passing `update_support`'s options by position, as in 0.1.8's
  `EquineProtonet.update_support(x, y, 0.2)` and
  `EquineGP.update_support(x, y, 25)`: pass `calib_frac=`, `label_names=`
  and `support_size=` by keyword. A call that passes one option by position
  raises a `TypeError` naming them.
- `EquineGP.device_type`: read `EquineGP.device` (a `str`); to move a model,
  call `model.to(device)`. Assigning `device_type` raises an `AttributeError`
  that says so.
- `equine.equine.AnyEquine` (a `TypeVar`) and `equine.equine_gp.BatchType`
  (a type alias), which no EQUINE function used.
- The attributes `EquineGP.normalize_gp_features`, always True, and
  `EquineProtonet.model_summary`, always an empty dictionary.

### Fixed
- Input the models and utilities cannot use raised errors from torch, Python or
  the embedding model that named no argument; it now raises `ValueError` naming
  the argument and the repair. In EQUINE 0.1.8:
  - complex labels or inputs;
  - a `batch_size` of 0, or an empty `dataset`;
  - a `device` of `"bogus"`;
  - an `EquineGP` `emb_out_dim` other than the embedding's width;
  - `calib_x` and `calib_y` of different lengths;
  - a 1-D `y_hat`, or `eq_preds.classes` of `generate_model_metrics` and
    `generate_model_summary` (`IndexError`);
  - an `x` of `mahalanobis_distance_nosq` that does not match `cov`;
  - a file descriptor as a path;
  - an input the embedding model cannot read whose examples differ in shape or
    dtype from those an `EquineGP` trained on (two floating dtypes count as
    the same), or else from the support's (a bool `X` raised `RuntimeError:
    mat1 and mat2 must have the same dtype`); a first fit, and an `EquineGP`
    without a support loaded from a file upgraded from 0.1.x or without
    `input_example`, still pass on the embedding model's error;
  - an `X`, `support_x`, `calib_x`, `dataset` or `validation_dataset` whose
    examples the embedding model maps to another number of rows than examples,
    as one that pools the batch does, or to rows with an extra dimension. The
    refusal says to pass examples of the shape the model's have, or, for
    examples of that shape, to make the embedding model output one row per
    example. The rows are checked for the support, calibration and training
    inputs, and for the `X` of `predict` and `forward` when the model has a
    support or the input example it trained on. When such output started after
    the fit, as with a forward hook added then, EQUINE 0.1.8's
    `EquineProtonet.forward` and `calibrate_temperature` ran without an error
    on rows with an extra dimension, giving other probabilities and another
    temperature than without the hook; on a hook that keeps the first row,
    `predict` and `forward` returned one row for five examples in both models
    and `EquineGP.update_support` stored one embedding row per class;
  - examples without a shape, such as lists or Python numbers, in
    `EquineGP.train_model` (`AttributeError`);
  - inputs of one number per example in `EquineGP.train_model` (`IndexError`)
    and in the calibration of an `EquineGP` (`RuntimeError`), and a 0-d
    `support_y` in `EquineGP.update_support` (`TypeError`; under `python -O` it
    was taken).

  `EquineProtonet(emb_out_dim=-1)` built a model.
- Labels on another device than the examples they index, and not on the CPU,
  raise `ValueError` before either is read, naming both, their devices and
  where to put the labels: `train_y` in `generate_support` and
  `generate_episode`, `Y` in `stratified_train_test_split`, the labels of
  `dataset` in `EquineProtonet.train_model` and, with `vis_support`, in
  `EquineGP.train_model` (before the first epoch), and `support_y` in both
  `update_support` methods. So do `x` and `cov` on two devices in
  `mahalanobis_distance_nosq`; with torch 2.14.1 on MPS, the triangular
  solve it uses ends the process with a segmentation fault when given tensors
  on two devices. EQUINE 0.1.8 raised torch's `RuntimeError` for each
  (`EquineGP.train_model` after training). Labels
  on the CPU index examples on any device. `generate_support` also
  refuses a `shuffled_indexes` entry that is not a 1-D int64 or int32 tensor on
  `train_y`'s device or the CPU, holds a position outside `train_x`'s rows, or
  repeats a position among its first `support_size`. EQUINE 0.1.8 put the
  repeated example in the support twice, counted a negative position from the
  last row, gave a 2-D entry's class a 3-D support, raised `IndexError` for a
  position past the last row or a float entry and torch's `RuntimeError` for an
  entry on MPS with `train_y` on the CPU, and took a list under `python -O`.
- `EquineProtonet.update_support` fits a model given examples and labels on
  another device than the model, and `EquineProtonet.train_model` fits a model
  on MPS given float64 labels on the CPU: both use calibration labels on the CPU
  where they are and move labels on another device to the model's. EQUINE 0.1.8
  raised torch's `RuntimeError` in the first case and `TypeError: Cannot
  convert a MPS Tensor to float64 dtype` in the second.
- A model file of an `EquineProtonet` holds the prototypes, covariances and
  global moments that `predict` reads, and the loaded model uses them, so it
  predicts what the saved one predicted, in every dtype and also when the
  embedding model's weights, buffers or extra state (`get_extra_state`), or the
  support, changed after the last fit (#452). EQUINE 0.1.8 computed them again
  from the support with the changed weights but kept the saved outlier-score
  KDEs, so the loaded model predicted other class probabilities and OOD scores.
  A file without them, as `equine.upgrade` writes, loads as before. `save()`
  refuses a support whose classes were removed, added or reordered after the
  fit, naming `update_support`.
- `EquineGP.save()` refuses a support label that is not a class index of the
  model (`0.5`, `-1` or `7` on a 3-class model, added through the dictionary
  `get_support()` returns), naming it and `update_support`, and writes
  nothing. A model file stores each label as an `int`; EQUINE 0.1.8 pickled
  such a support as it was.
- An `EquineGP` given another trained GP's state through
  `nn.Module.load_state_dict` predicts with the covariance of the loaded
  precision matrix. EQUINE 0.1.8 did not recompute it when the receiving GP had
  predicted before and used the copied covariance buffer, so its OOD scores
  could differ from those of the GP whose state it holds. When the loaded
  `seen_data` is not above the GP's `num_data` minus `train_batch_size`, which
  `load_state_dict` does not copy, `predict` raises a `RuntimeError` naming the
  repair (`train_model`, or `save` and `EquineGP.load`), where EQUINE 0.1.8
  raised `AssertionError: Not seen sufficient data for precision matrix`.
- `save()` refuses a model whose `emb_out_dim` (`EquineProtonet`), or
  `num_deep_features`, `num_random_features` or `num_outputs` (`EquineGP`), was
  assigned a value other than the size its modules were built with, or whose
  `train_summary['modelType']` is not the name of its class, naming the value
  and the repair, and writes nothing. A loaded model's `modelType` is the name
  of the class whose `load` read the file. In EQUINE 0.1.8 a model whose size
  was assigned saved, and both loaders then raised torch's `RuntimeError` (`The
  size of tensor a (3) must match the size of tensor b (0) at non-singleton
  dimension 1` for an `emb_out_dim` of 0, `Error(s) in loading state_dict for
  _Laplace` for a GP's sizes); `MyProtonet.load` of a file saved by an
  `EquineProtonet` gave a `MyProtonet` whose `modelType` was `EquineProtonet`,
  and the reverse; and an `EquineProtonet` whose `modelType` was set to
  `EquineGP` saved, after which `load_equine_model` raised `TypeError:
  EquineGP.__init__() got an unexpected keyword argument 'cov_type'`.
- `generate_support` compares each selected label with `train_y` exactly.
  EQUINE 0.1.8 compared them in `train_y`'s dtype, or in the default dtype for
  a float label and integer labels, so float16 took 2049.0 as 2048 and float32
  took 16777217.0 as 16777216, and it raised `AssertionError: Not enough
  support for label 2049.0` (under `python -O`, it could return another
  class's examples). `generate_episode` builds its query labels as
  `torch.long`; EQUINE 0.1.8 built them in the default dtype, so under a
  bfloat16 default an episode of 258 classes labelled its last class's queries
  256, not 257. `EquineProtonet.train_model` and `update_support` fit floating
  labels at or above 2**63, and the model saves, loads and predicts; EQUINE
  0.1.8's `train_model` raised `OverflowError: int too big to convert`.
- Calibrating an `EquineGP` on inputs with NaN or infinite logits made the
  temperature NaN; it now raises `ValueError` naming those inputs, and keeps the
  temperature.
- `EquineGP` can be built under a float16 or bfloat16 default dtype: its random
  projection is drawn and orthonormalized in float32 and cast to the default
  dtype. EQUINE 0.1.8 raised `NotImplementedError` (`"geqrf_cpu" not
  implemented`). Under the float32 and float64 defaults the projection is
  unchanged.
- An `EquineGP` over an embedding model whose output dtype differs from the
  GP head's (a float16, bfloat16 or float64 embedding in a float32 model, for
  example) trains and predicts: the head casts the embedding's output to its
  own dtype. EQUINE 0.1.8 raised `RuntimeError: expected m1 and m2 to have the
  same dtype` at the first batch. A float64 embedding's output is rounded to a
  float32 head's dtype; `model.double()` computes in float64 throughout.
- An `EquineProtonet` builds and factors its FULL covariances in float64 (on
  the CPU for a model on MPS, which has no float64), and casts and moves keep
  them so. EQUINE 0.1.8 used them in training only, in the model's dtype. With
  fewer support examples per class than embedding dimensions such a covariance
  is nearly singular, and float32 rounding decides its distances: with float32
  covariances, the OOD scores of one model changed by up to 0.47 when it was
  cast from float64 to float32, and with float64 ones by less than 1e-4 (#454).
  A cast to bfloat16 still rounds the embeddings; it changed the OOD scores of
  the models measured by up to 0.08, or 0.21 with `cov_reg_type="epsilon"`.
  Training with FULL takes 1.1 to 1.9 times as long per episode as with float32
  covariances on the CPU, for embeddings of 64 to 512 dimensions, and 1.1 to 1.6
  times on MPS.
- An `EquineProtonet` builds its UNIT and DIAGONAL covariances (the global one
  included) in the dtype that its support embeddings' dtype and float32 promote
  to, not in the default dtype, and computes its distances in the dtype that the
  embeddings and those covariances promote to, or, with FULL ones, that the
  embeddings and float32 promote to.
  In EQUINE 0.1.8 a float32 model given its support under a float64 default
  stored float64 covariances and returned float64 probabilities; a float64
  model's epsilon was rounded through a float32 default, so a model saved under
  the float64 default and loaded under the float32 default moved its
  probabilities by about 1e-10; and a model built and trained under a bfloat16
  default raised `TypeError: Got unsupported ScalarType BFloat16`
  (`NotImplementedError` with a FULL covariance). A float16 or bfloat16 model
  given its support in that dtype computes its distances in float32 and
  returns float32 probabilities and OOD scores under any default dtype, as
  under the float32 default.
- A float16 or bfloat16 `EquineProtonet` with a FULL covariance (`cov_type`
  or `pred_cov_type`) trains and predicts on the CPU and on
  MPS. A float16 one trains and predicts where (n - 1) times a class's
  variance, a squared distance, or a prototype's difference from an example,
  exceeds 65504, float16's largest value (96 support examples of standard
  deviation 30 or 300, or classes 40000 apart). EQUINE 0.1.8, given a
  float16 or bfloat16 model with `cov_type=CovType.FULL` trained for 5
  episodes with `Adam(eps=1e-4)` on inputs of standard deviation 1, 30 or 300,
  raised `RuntimeError` (`expected m1 and m2 to have the same dtype`; on MPS,
  `Expected arguments of same type`), or `LinAlgError` from `linalg.svd` for
  float16 at standard deviation 300 (and 30 on MPS); a float16 model with the
  DIAGONAL covariance, fitted on inputs of standard deviation 300, raised
  scipy's `LinAlgError` from its outlier-score KDE.
- `EquineGP.train_model`, after each epoch's training pass, and
  `EquineProtonet.train_model`, after its episodes, raise `ValueError` when
  training made a parameter NaN or infinite, naming the parameter and the
  repair: train a new model on inputs without NaN or infinite values, scaled to
  a smaller range, or with a lower learning rate, and give a float16 model an
  optimizer epsilon that float16 holds, such as `Adam(eps=1e-4)` (Adam's default
  1e-8 is 0 in float16). The model is then untrained. EQUINE 0.1.8 returned such
  an `EquineGP`, which `save` wrote and whose `predict` raised
  `AssertionError: Precision matrix inversion failed!` (NaN probabilities and
  OOD scores under `python -O`); a float16 `EquineProtonet` failed in its KDE
  fit with scipy's `LinAlgError` (with `cov_type=CovType.FULL`,
  `RuntimeError: expected scalar type Float but found Half`). The check takes
  parameters on more than one device, as in an embedding whose layers are split
  across the CPU and an accelerator.
- `EquineGP.train_model` with `val_metrics` raises `ValueError`, and leaves
  the model untrained, when the logits of `validation_dataset` hold NaN or
  infinite values (its inputs hold NaN or infinite values or are too large for
  the model's dtype, the embedding model maps them to such values, or training
  made the weights so large that the logits overflow that dtype), naming
  `validation_dataset` and the repair: call `train_model` again with a
  `validation_dataset` without NaN or infinite values, scaled to a smaller
  range; use an embedding model that maps its inputs to finite values; or
  train a new model with a lower learning rate. The check runs once after each
  epoch's validation pass, before the metrics compute. EQUINE 0.1.8 raised
  nothing and returned the metric values computed on such logits: NaN from a
  metric summing the softmax probabilities, and from `MulticlassAccuracy` a
  value that counted each such row as a prediction (0.333 for 3 classes with
  every row NaN).
- `EquineGP.train_model` raises `ValueError`, and leaves the model untrained,
  when the precision matrix rebuilt after the last epoch holds NaN or infinite
  values (in eval mode the embedding model maps the inputs of `dataset` to NaN
  or infinite values, or to values too large for the model's dtype, or training
  made the weights so large that the embeddings overflow that dtype), naming
  the repair: train a new model on the inputs of `dataset` scaled to a smaller
  range or with a lower learning rate, and a float16 model in float32. The
  check runs before the last epoch's validation pass and, on the matrix of the
  epoch's training pass, before each earlier validation pass. For a float32
  model whose learning rate made the weights that large, EQUINE 0.1.8 on the
  CPU returned the model, which `save` wrote, whose `predict` raised
  icontract's `ViolationError` (under `python -O` it returned NaN probabilities
  and OOD scores), and whose temperature calibration set to NaN.
- `EquineProtonet` raises `ValueError` when a distance from an embedding to a
  prototype is NaN or infinite, naming the input (`X`, `support_x`, `calib_x`
  or the training `dataset`) and the repair: inputs without NaN or infinite
  values, or the model and that input cast to float64 (a model on MPS moved to
  the CPU first); a variance of 0 or below names `model.epsilon` set to a
  positive value, or `update_support` after a cast that rounded it to 0. A
  covariance that holds NaN or infinite values (support embeddings with NaN
  or infinite values or too far apart for its dtype, or a cast of the fitted
  model that overflowed it) is refused first, with
  `ValueError` naming the repair: `update_support` or `train_model` with a
  support without NaN or infinite values, scaled to a smaller range or with
  the model cast to float64. Before either, a parameter of the embedding model
  that requires grad and holds a NaN or infinite value (as after a training
  step or `load_state_dict` outside `train_model`) is named, with the repair:
  restore finite weights and call `update_support`, or train a new model. In
  EQUINE 0.1.8 finite inputs whose embeddings
  lie so far apart that their squared distance overflows (about 1e19 apart in
  float32) made `predict` and `forward` return NaN probabilities and OOD
  scores, `update_support` raise NumPy's `ValueError: array must not contain
  infs or NaNs`, and `train_model` raise scipy's `LinAlgError` (with
  `cov_type=CovType.FULL`, torch's, from `linalg.svd`).
- With contracts on, `EquineGP.predict` checks that its OOD scores lie in
  [0, 1] with one `torch.all`; EQUINE 0.1.8 used Python's `all()`, which reads
  the scores back one at a time. With the rest of this release, a 4096-row
  `predict` on MPS took about 0.8 s with `all()` and takes about 14 ms.
- An `EquineProtonet` whose support holds one class (an EQUINE 0.1.8 model
  unpickled after a one-class `train_model` failed, for example) refuses
  `predict`, `forward` and `save()` with `ValueError`, naming the repair:
  `update_support` or `train_model` with examples of at least 2 classes, and
  loading refuses a file whose support holds one class. EQUINE 0.1.8 raised
  `IndexError` from `predict` and returned a one-dimensional tensor from
  `forward`.
- `train_summary["numTrainExamples"]` of a model that `train_model` never ran
  on is an empty list, in the model and in the file `save()` writes; for a
  trained model it is a list of labels and counts. EQUINE 0.1.8 set it to 0.
- An `EquineProtonet` given its support with `update_support` alone (no
  `train_model`, e.g. on a frozen embedding) saved a file that
  `load_equine_model` refused with `Unknown model type ''`: `modelType` was
  set only by `train_model`. It is now set when the model is built, and
  `equine.upgrade` writes the class name (`EquineProtonet`, or `EquineGP` for
  an `EquineGP` file) in place of an empty `modelType` in a 0.1.x file, so
  `load_equine_model` loads the upgraded file.
- Calibration could drive the temperature to zero or below with more epochs or a
  larger learning rate, which reverses every class ranking. It now stays at or
  above 1e-3 (#317).
- The temperature is float32, or float64 in a float64 or complex128 model,
  whatever the model's dtype: when the model is built (also under a float16 or
  bfloat16 default dtype), after a cast such as `half()` or
  `to(torch.complex64)`, when `train_model` restarts it, and when
  a model is loaded; a float16 or bfloat16 model's file holds a float32
  temperature. EQUINE 0.1.8 kept it in the model's dtype: `half()` made an
  `EquineGP`'s temperature of 1e5 infinite, so every prediction was uniform,
  and its float16 logits divided by a temperature of 1e-3 overflowed to NaN
  probabilities; float16 calibration made an `EquineProtonet`'s temperature
  NaN, since Adam's eps of 1e-8 is 0 in float16; and a complex cast made it
  complex. A float16 or bfloat16 model's `predict`, and
  `EquineProtonet.forward`, still return the model's dtype.
- `predict` and `forward` of an `EquineGP`, and of an `EquineProtonet` with
  `use_temperature`, refuse a temperature that is not a floating-point tensor
  of shape (1,) holding a finite value above 0, or one by which the distances
  or logits overflow, with `ValueError` naming the repair
  (`model.temperature = torch.ones(1, device=model.device)`); EQUINE 0.1.8
  predicted with it, returning NaN probabilities and OOD scores, uniform
  probabilities for an infinite temperature, or reversed class rankings for a
  negative one. In training mode, `EquineGP.forward` refuses a temperature that
  is not such a tensor before it adds the batch to the precision matrix.
  `calibrate_temperature` refuses such a temperature before it starts.
- With a temperature, `EquineProtonet` scored OOD on the class distance
  divided by the temperature, of the class the scaled probabilities predict,
  against outlier-score KDEs fitted on unscaled distances, so changing the
  temperature moved the OOD scores (#279). The OOD scores now read the
  unscaled distances and class probabilities for both values of
  `ood_distance`, with or without `relative_mahal`; the temperature scales
  the class probabilities only. A model file without `ood_distance`, which
  includes every file `equine.upgrade` writes from an EQUINE 0.1.x file,
  loads as `"rmd_sqrt"`, the 0.1.8 statistic; this change moves its OOD
  scores only if the model was built with `use_temperature=True` and its
  temperature is not 1.
- `EquineProtonet.save` did not write `cov_reg_type`, so a model using
  `"shared"` reloaded as `"epsilon"`, with different class probabilities and
  OOD scores (#185). It is now saved when it is not `"epsilon"`. `load`
  refuses a file whose `cov_reg_type` is not `"epsilon"` or `"shared"`, or is
  `"shared"` with a UNIT `cov_type` and `pred_cov_type`; a file without it
  loads as `"epsilon"`, as before.
- A `cov_reg_type` other than `"epsilon"` or `"shared"` (in 0.1.8 settable
  only by attribute) left the class covariances unregularized. It now raises
  `ValueError` naming the two accepted values, also when set by attribute on
  the model's `Protonet`, at its next covariance computation.
- With `cov_reg_type="shared"`, the covariance pooled over the classes
  weighted every class equally and divided by the wrong count (#180): it took
  each class's number of support examples from its covariance's first
  dimension, which is the embedding width. It is now the pooled within-class
  covariance: each class covariance weighted by the class's number of support
  examples minus one, divided by the total number of support examples minus
  the number of classes. With equal class supports the old shared covariance
  was smaller by the factor `K(D - 1) / (KD - 1)` (`K` classes, embedding
  width `D`), which changed its blend with each class covariance; with uneven
  supports (after `update_support` or `load`) the classes were also weighted
  wrongly. Training, predicted classes and OOD scores of models using
  `"shared"` can change. Called directly on the model's `Protonet`
  (`model.model.compute_shared_covariance`), it now raises `ValueError` for
  a model without a support, a class that is not in the support, and classes
  with no more support examples than classes (such as an empty dict), where
  it returned a value computed without the support or, for an empty dict,
  zeros.
- `EquineProtonet.forward` (calling `model(X)`) skipped the temperature, so
  on a model with `use_temperature=True` its class probabilities differed
  from `predict(X).classes` (#183). It now divides the distances by the
  temperature before the softmax, as `predict` does, and in eval mode equals
  `predict(X).classes`. With `use_temperature=False` it is unchanged.
  Training, temperature calibration and `predict` do not call it.
- `EquineProtonet` could not train a frozen embedding model: its model head
  (`Protonet.create_model_head`) was a `torch.nn.Identity`, so `train_model`
  raised `RuntimeError` (element 0 of tensors does not require grad and does
  not have a grad_fn), or `ValueError` (optimizer got an empty parameter list)
  for an embedding model without parameters (#256). The head is now a
  `torch.nn.Linear(emb_out_dim, emb_out_dim)` with weight `I` and bias 0,
  built without drawing random numbers. `train_model` trains it when no
  parameter of the model requires grad, as with a frozen embedding model, and
  together with a trainable embedding model only after
  `model.model.model_head.requires_grad_(True)` (#432). It computes in the
  dtype of the embedding model's output, under `torch.autocast` too. Until it
  is trained it returns that output unchanged (for finite values), as the
  `Identity` did. `save()`
  writes no head weights when the head equals, dtype included, the one
  `create_model_head` builds in the default dtype (as for a model given its
  support by `update_support` alone), and `equine.upgrade` writes none for a
  file saved by 0.1.7 or 0.1.8. A model file without head weights loads with
  the identity head in the default dtype at load time (loaded under another
  default dtype than it was saved under, it predicts the same); a file with
  head weights loads them in their stored dtypes. `equine.upgrade` keeps the
  head weights of a file saved by 0.1.6 or earlier, which 0.1.8 refused to
  load. `emb_out_dim` must be the number of features the embedding model
  outputs: 0.1.8 also accepted 1, which broadcast; such a model now raises
  `ValueError` when it first embeds, and a format-4 file with it is refused.
  `equine.upgrade` sets an `emb_out_dim` of 1 in a file saved by 0.1.7 or
  0.1.8 to the embedding's output width, with a note; 0.1.x predicted with
  diagonal covariances, which an `emb_out_dim` of 1 broadcast to the same
  values, so the predictions do not change.
- `train_model` of both classes changed the frozen layers of an embedding model:
  every layer ran in training mode, so BatchNorm statistics and the vectors of
  spectral normalization were updated and dropout was applied (#447). A submodule
  of the embedding model that has parameters, none of them with `requires_grad`,
  now runs in eval mode during training, with everything in it.
- Opening an untrusted `.eq` file could execute arbitrary code (#168).
- Saved files could contain the training rows that the support examples were
  sliced from, not just the support examples themselves. Support tensors are
  now stored as copies, so a file holds only its support rows.
- Moving a model with tensors on MPS to the CPU and casting it to float64 or
  complex128 in one call (`model.to("cpu", torch.float64)`, the same with
  keywords or a CPU float64 tensor, `model.type(torch.DoubleTensor)`,
  `model.type("torch.DoubleTensor")`, and the complex128 forms, such as
  `model.to("cpu", torch.complex128)` and
  `model.type("torch.ComplexDoubleTensor")`) gave the model wrong values,
  mostly zeros, with EQUINE 0.1.8 and torch 2.14.1; torch 2.15.0 raises
  `RuntimeError: Undefined type Double` (`Undefined type ComplexDouble` for
  complex128). Both model classes now raise `ValueError` before moving
  anything, naming the two-step move `model.cpu().double()`
  (`model.cpu().to(torch.complex128)` for complex128).
- Training with `cov_type=CovType.FULL` could write NaN into the
  embedding's weights and then fail in `linalg.svd` when the embedding was
  wider than the support set; a 64-wide embedding at the default
  `support_size=25` failed in every run (#257). `mahalanobis_distance_nosq`
  now computes `x^T C^-1 x` from a Cholesky factorization, which is never
  negative and has finite gradients; its docstring had stated `x^T C x`
  (#211). A covariance whose Cholesky factorization fails now raises
  `torch.linalg.LinAlgError` instead of returning NaN or meaningless values
  (a singular covariance that rounding leaves positive definite still gives
  very large distances), and an unbatched `(dim, dim)` covariance is
  refused. In full-covariance training, a class covariance that does not
  factor (float64 rounding of a rank-deficient, very large embedding) gets the
  smallest diagonal jitter, a power of ten times machine epsilon times its
  largest variance, that lets it factor; a finite one that no
  jitter up to 1e-3 of that variance lets factor (an epsilon of 0 or below with
  a class of equal support embeddings) raises `torch.linalg.LinAlgError` naming
  that cause and the repair: `model.epsilon` set to a positive value.
  Predictions use the jitter with a FULL
  `pred_cov_type`; with the default DIAGONAL one they are unchanged.
- `generate_model_metrics` and `generate_model_summary` passed the true labels
  and the predictions to torchmetrics in the wrong order, so `accuracy` was
  wrong and `confusionMatrix` was transposed. `confusionMatrix` has one row per
  true class and one column per predicted class (#174). `accuracy` was also a mean
  over the classes, which differs from the share of correct predictions when they
  have different numbers of examples. It is that share now, and the new
  `balancedAccuracy` is the mean over the classes in the true labels.
- `generate_model_summary` let a `model.train_summary` key named like a computed
  entry (`accuracy`, `numTestExamples`) replace it. The computed entries are now
  kept; `train_summary` adds only the keys they lack.
- `brier_score` and `brier_skill_score` summed a float16 or bfloat16 `y_hat` in
  its dtype, so 70,000 columns of ones gave `inf` and `-inf`. They now sum it in
  float32; float32 and float64 inputs give the same results as before.
- `train_model` and the calibration methods of both classes raised torch's
  `RuntimeError` (`element 0 of tensors does not require grad`) under
  `torch.no_grad()` or `torch.inference_mode()`. They now run under the caller's
  grad or inference mode, also on inputs created under it.
- `train_model` of a model built, loaded, copied, cast or moved under
  `torch.inference_mode()` raised torch's `RuntimeError`, which names no
  parameter. It now raises a `ValueError` naming the parameter and the repair,
  `copy.deepcopy(model)` outside that mode, and leaves the model unchanged. A
  model over a frozen embedding model made in that mode trains.
- `EquineGP.train_model` reported each validation metric accumulated over all
  epochs so far instead of for that epoch, failed when a metric was not on the
  model's device, and computed nothing when `val_metrics` was a generator. Each
  metric is now moved to the model's device in place and reset before each
  epoch's validation pass (#171).
- `update_support` failed with `IndexError` when a class had a single example.
  `EquineGP.update_support` now accepts it. `EquineProtonet.update_support`
  raises `ValueError` naming the class when the `calib_frac` split leaves a
  class with fewer than 2 support or 2 calibration examples, and
  `EquineProtonet.train_model` does so when a class has too few training
  examples for `support_size` (one more when episodes run, for a query
  example) or fewer than 2 calibration examples, before training starts. Both failed inside scipy or partway through training, or silently
  dropped a class with no training examples (#184, #176).
- A failed `update_support` leaves the model as it was, also when a
  `KeyboardInterrupt` stops it. In 0.1.8 an error partway left an
  `EquineProtonet` with the new support and the old outlier-score KDEs, and an
  error in the embedding model left an `EquineGP` with the new support and the
  old support embeddings and prototypes. `save()` refuses a model whose
  embedding model raises on the first example of a class of its support, or does
  not output one row for it, naming the class (a support changed through the
  dictionary `get_support()` returns, or an EQUINE 0.1.8 `EquineProtonet` unpickled
  after its `update_support` or `train_model` raised in the embedding model), writing
  nothing; the loaders refuse a file whose embedding model raises on a support example
  they embed.
- A Protonet class with a single support example got a NaN variance that
  prediction treated as zero distance, so every query was assigned to that
  class. A diagonal or full covariance now needs at least 2 examples per class,
  and loading a file whose support has a class with fewer than 2 examples
  raises `ValueError`, as `save()` does for a model whose support has such a
  class (an EQUINE 0.1.8 model trained with `support_size=1` and unpickled),
  writing nothing.
  EQUINE 0.1.8 wrote such a file only when training with `support_size=1` and
  `num_episodes=0`, or under `python -O`; that model predicted uniform
  probabilities. `train_model` now refuses a `support_size` below 2 (#193).
- Fitting a Protonet's outlier scores raises `ValueError` naming the class when
  its calibration OOD distances are equal up to rounding: when they span at
  most 64 times the machine epsilon of their dtype times the largest magnitude
  among the distances they are computed from (with `relative_mahal`, the
  distance to the predicted class prototype and the distance to the mean of
  the support embeddings, both squared for `"rmd_sq"`; without it, the
  distance to the predicted class prototype). 0.1.8 raised scipy's
  `LinAlgError` when the distances were equal and fitted a KDE on distances
  within that span (#328).
- `update_support` and `train_model` raise `ValueError` naming the class and
  the repair when a class's calibration OOD distances differ so little that the
  covariance of their KDE is below float64's smallest normal number, as with a
  `model.epsilon` at or near 0: calibration examples whose OOD distances differ
  by more, or `min_kde_samples`. With `min_kde_samples` set, such a class with
  at least `min_kde_samples` calibration examples shares the pooled KDE with a
  `UserWarning` naming it, and the pooled KDE is refused the same way, naming
  the classes that share it.
  EQUINE 0.1.8 raised scipy's `LinAlgError` from the outlier-score KDE, fitted
  a KDE of bandwidth 0 whose OOD scores were NaN, or fitted one whose covariance
  was subnormal and scored with it.
- `save` on a model that was never trained wrote a file that `load` refused; it
  now raises `RuntimeError` and writes nothing (#218).
- `predict` on an empty batch raised an icontract error (Protonet) or returned
  an empty result (GP), and on input whose embeddings hold NaN or infinite
  values raised an icontract error (GP) or returned finite-looking scores
  (Protonet). Both models now raise `ValueError` in both cases; an embedding
  that maps NaN input to finite values keeps working. The non-finite check
  also runs in `EquineGP.forward` (EQUINE 0.1.8 returned NaN logits there), in
  `EquineProtonet.forward` and `calibrate_temperature`, and in the
  calibration pass of `EquineProtonet.train_model` and `update_support` (#219).
  `forward` (`model(X)`) on an empty batch returned an empty tensor in both
  models; it now raises `ValueError` in training and eval mode (#337).
- Checks written as `assert` were skipped under `python -O`. The GP's precision
  matrix checks raise `RuntimeError` (a failed inversion raises
  `torch.linalg.LinAlgError`), and support and episode sampling raise
  `ValueError`; an episode now needs more than `support_size` examples of each
  class, which was checked only by an `assert` (#217).
- `copy.deepcopy` on a trained `EquineGP` or `EquineProtonet`, or on one
  loaded from a file with a support set, raised `RuntimeError`: the
  tensors a model stores (the GP's precision matrix, support embeddings
  and prototypes, the Protonet's support embeddings, prototypes and
  covariances) kept autograd history, through which a trained GP also
  held its last epoch's training features. Training, `update_support` and
  `load` now compute them without autograd, `update_support` stores the
  support without the autograd history of `support_x`, and a deep copy's GP
  projection uses the copy's own random matrix (#250).
- `pickle` and `torch.save` take an `EquineProtonet` loaded from a file, when
  its embedding model can be pickled, and the copy predicts the same. In 0.1.8
  both raised `RuntimeError` on the TorchScript embedding of a loaded model
  (#439).
- When an error or a `KeyboardInterrupt` stopped `EquineProtonet.train_model`
  after its argument checks, the model kept whatever had changed by then. After
  an error in an episode, or before the final support update replaced the last
  episode's support, `predict` answered from that support with the previous
  outlier-score KDEs (in training mode after an episode), a file saved from the
  model predicted differently, and a model that had not been trained before
  raised `AttributeError`. After an error in the outlier-score fit, the model
  held the new support with the previous KDEs (one not trained before raised
  `KeyError` in `predict`); after one in the temperature calibration or the
  train summary, it held the new support and KDEs. Now the model is untrained:
  it has no support and no outlier-score KDEs and every module is in eval mode,
  so `forward`, `predict`, `calibrate_temperature` and `save` refuse it with a
  message naming `update_support` or `train_model`, either of which repairs it.
  The weights keep the optimizer steps taken before the error (#348).
- An `EquineProtonet.calibrate_temperature` call that raised, or that a
  `KeyboardInterrupt` stopped, left the temperature's `requires_grad` set and,
  in a later epoch, the temperature partly calibrated. It now leaves the
  temperature as it was, without gradients enabled.
- A forward pass of a trained `EquineGP` in training mode (`model.train();
  model(x)`) added the batch to the Laplace precision matrix and `seen_data`,
  then raised `AssertionError: Did not reset precision matrix at start of
  epoch`; under `python -O` it returned the logits. A file saved afterwards
  held the changed matrix, and the model loaded from it predicted other
  probabilities and OOD scores. The batch is now refused before the embedding
  model runs on it, with a `RuntimeError` that says to call `model.eval()` to
  predict or calibrate and to train with `EquineGP.train_model`; the model, its
  BatchNorm statistics included, stays as it was.
- `EquineProtonet.train_model` raised `RuntimeError: Trying to backward through
  the graph a second time` from its second episode when the inputs of `dataset`
  required grad. It now trains on them without their autograd history, and the
  `calib_x` and `calib_y` it returns have none, also when the labels require grad.
- `save()` wrote the file at `path` in place, so an error while writing (a
  full disk, an interrupt) left a truncated file where the previous model was.
  It now writes a new file next to the file `path` resolves to (following
  links), created with the permission bits of the file it replaces (less the
  umask), flushes it to disk, gives it that file's mode and renames it over
  that file. The file at `path` is always the old file or the complete new
  one: a save that fails before the rename, an interrupt included, removes the
  new file, and an interrupt that arrives as the rename completes is raised
  with the new file in place. A file the caller may not write is refused with
  `PermissionError`, as before. Saving also needs permission to write the
  directory: when the new file cannot be created there, the `OSError` names
  `path`, the directory and the repair. Other hard links to the old file keep
  the old content, and the saved file has the owner, group, ACL and extended
  attributes of a new file.
- `EquineGP.predict` and `EquineGP.forward` (`model(x)`) raised
  `RuntimeError` for a single unbatched example in eval mode; in training
  mode `forward` returned 1-D logits, counted the example's features as
  training rows and added a constant to every entry of the precision
  matrix. Both now treat it as a batch of one, as `EquineProtonet.predict`
  does (#247).
- An embedding model that drops the batch dimension of a batch of one example
  (output shape `(features,)`) gave `EquineGP.update_support` with
  `support_size=1` prototypes of shape `(classes,)` without an error, and
  `EquineGP.compute_embeddings(x[:1])` and `Protonet.compute_embeddings(x[:1])`
  returned a 1-D tensor. Such an output now gets its row dimension back where
  the rows are counted (see the refusal of another number of rows than
  examples): the prototypes hold one row of random features per class, also
  when a class has a single support example, and `compute_embeddings(x[:1])`
  of a model with a support or the input example it trained on returns one row.
- `EquineProtonet` assumed its class labels were 0 to C-1. With other labels,
  such as `{1, 2, 3}` or `{0, 2, 5}`, `predict` raised `KeyError` or scored OOD
  with another class's KDE; `train_model` on a model built with
  `use_temperature=True` raised `IndexError` on the CPU and calibrated against
  the wrong classes on MPS; and
  `generate_model_summary` failed or reported wrong metrics. Probability
  column `j` is the `j`-th label of `get_support()`; OOD scores, temperature
  calibration and the summary map columns to labels through it, and
  `generate_model_metrics` takes a keyword-only `label_order` to do the same.
  Each label maps to the column whose label it equals exactly; a column label
  that the labels' dtype cannot hold (16777217 for float32 labels) matches
  none.
  `update_support` with a different label set drops the outlier-score KDEs of
  labels no longer in the support, and `predict` on a model or file whose
  support has a label without a KDE raises `ValueError` naming it (refit with
  `update_support`) instead of using another class's KDE (#169).
- `EquineGP(..., emb_out_dim=0)` never returned: the random Fourier features
  loop did not end and memory grew until the process was killed. `EquineGP`
  now raises `ValueError` unless `emb_out_dim`, `num_classes` and
  `num_random_features` are positive integers; zero `num_classes` or
  `num_random_features` built an empty head and a negative size raised a torch
  `RuntimeError` (#264).
- Docstrings that contradicted the code now match it: `Equine.predict`
  returns probabilities, `EquineGP.forward` returns logits,
  `EquineProtonet.forward` and `Protonet.compute_classes` return
  probabilities, `EquineProtonet.calibrate_temperature` is run by
  `train_model` only when `use_temperature` is True, `generate_support` and
  `generate_episode` describe their arguments and return values, and
  `EquineGP.train_model` documents `scheduler`, `vis_support` and
  `support_size` (#208).
- The docstring of `EquineGP`'s calibration method said `train_model` also runs
  it; it does not, and `temperature` stays at `init_temperature` until
  `calibrate_temperature` is called (#192).
- The `EquineGP.train_model` docstring said it takes a `TensorDataset`.
  It needs a `dataset` whose `dataset[:]` returns the inputs and labels
  (a `TensorDataset`, a `Subset` of one or a `random_split` part) (#171).
- `generate_episode` gave 0-d labels to an episode with a single query
  example, which its postcondition refused with `IndexError` while contracts
  are on; the labels now have shape `(n,)`. When `num_episodes` is positive,
  `EquineProtonet.train_model` raises `ValueError` before training starts
  unless `way` is between 2 and the number of classes and `episode_size` is at
  least `way`. Calls that could run before and now raise include `way=1` with
  a custom `loss_fn`, and a positive `episode_size` below `way` (#280).
- One-class models could not predict: `EquineProtonet.train_model` and
  `update_support` failed partway, and a one-class `EquineGP` gave NaN
  outlier scores, which `predict`'s postcondition refuses while contracts are
  on. `EquineGP` now raises `ValueError` for a `num_classes` of 1, and
  `EquineProtonet.train_model` and `update_support` raise it for labels of
  fewer than 2 classes before the model changes; loading or upgrading a
  one-class model file raises it too. Calls that could run before and now
  raise include constructing, training and saving a one-class `EquineGP`,
  and loading a one-class file (#281).
- `EquineGP` normalizes each embedding, which maps nearly all those of 1 or 2
  features to one or two points. On well-separated classes, a model with an
  `emb_out_dim` of 1 predicted at chance; one of 2 separated two classes in 21 of
  24 trainings and three classes in 6. `EquineGP` now raises `ValueError` for an
  `emb_out_dim` below 3, and so does loading or upgrading a model file with one.
  To replace such a model, train one whose embedding model has 3 or more outputs
  (#456).
- `EquineProtonet.update_support` could merge labels with the same integer
  part, such as 0 and 0.5, into one class without an error, and so could
  `train_model` under `python -O`. Both now raise `ValueError` before the
  model changes when the labels are not 1-D or not whole numbers (NaN and
  infinities included). Calls that could run before and now raise include
  those merges and, under `python -O`, `train_model` and `update_support` on
  labels holding NaN (#289).
- `EquineGP`'s training, calibration and `update_support` truncated
  labels that are not whole numbers, so labels such as 0 and 0.5 trained,
  calibrated or entered the support as one class without an error. They now
  raise `ValueError` when the labels are not 1-D or not whole numbers (NaN
  and infinities included), before the model changes. `train_model` reads
  `dataset[:]` before training instead of after it, so a dataset that draws
  random numbers when indexed trains differently from the same seed. Calls that
  could run before and now raise include those merges, NaN labels on some
  platforms and, under `python -O`, `train_model` on 2-D labels with a `loss_fn`
  that accepts them (#290).
- `EquineGP`'s training and calibration accepted labels outside
  `[0, num_classes)`. With the default loss, rows labelled -100 were left out
  of it without an error (the default `ignore_index` of `CrossEntropyLoss`
  and `cross_entropy`). Other such labels raised `IndexError` on the CPU at
  the first batch holding one, after any earlier batches had changed the
  model; on MPS, `train_model` raised `AcceleratorError` with torch 2.15 and
  trained on them without an error with torch 2.14. `update_support` stored
  them as classes. The three methods now raise `ValueError` for them, right
  after the check for labels that are not whole numbers. Calls that could run
  before and now raise include rows labelled -100, `train_model` with a
  `loss_fn` that ignores or masks such labels (for example
  `CrossEntropyLoss(ignore_index=-1)`), `train_model` on MPS with torch 2.14,
  and `update_support` with such labels (#291).
- A float64 `EquineGP` accumulated its precision matrix in float32: the
  identity `train_model` starts each epoch from had the default dtype. Its
  covariance therefore had float32 accuracy (relative error up to about 5e-3
  on 200,000 rows). The precision matrix now takes the dtype that the GP's
  weight dtype, the default dtype at `train_model` and float32 promote to. With
  the float32 or float64 default, only models whose weights are wider than the
  default change, such as float64 models with the float32 default: their
  probabilities and OOD scores change slightly (up to about 1e-3 on 200,000
  rows), predicted classes do not, and their saved files hold a float64
  precision matrix. Under a float16 or bfloat16 default, where the precision
  was half precision, it is now float32 or wider (#294).
- With a float64 default dtype, `train_model` on a float32 `EquineGP` on MPS
  raised torch's `TypeError` about float64, because the precision matrix it
  starts each epoch from took the default dtype, which MPS does not have. On
  MPS the precision matrix now keeps its own dtype in that case (#403).
- In a float16 or bfloat16 `EquineGP`, and in a float32 `EquineGP` trained
  under `torch.autocast`, each batch's precision update `k.t() @ k` ran in
  half precision. Its rounding could leave the precision matrix without
  positive definiteness (bfloat16 after a few epochs, on CPU and MPS), and
  `predict` then raised an error, or under `python -O` returned NaN OOD
  scores. The update now runs in float64 (see the entry on nearly equal training
  rows), and autocast does not change it. When the precision holds NaN or
  infinite values, as after training that diverged, `predict` raises an error
  that says so, where the inversion could return a NaN or wrong inverse
  without an error (#297).
- A float32 `EquineGP` summed its precision matrix in float32. When many
  training rows have nearly equal features, the rounding errors of that sum
  add up instead of averaging out, and the matrix lost positive definiteness:
  trained on 10,000 rows of two distinct inputs in batches of 4,096 with 1,024
  random features, `train_model` returned and `predict` raised `LinAlgError`
  on the CPU and on MPS. A trained `EquineGP` with 1,024 random features cast
  to bfloat16 rounded its precision matrix to bfloat16, and `predict` raised
  `LinAlgError`; one trained in bfloat16 held a bfloat16 covariance, whose
  rounding could make predictive variances negative and probabilities NaN
  (under `python -O` without an error). Now:
  - The precision matrix is summed in float64 on the model's device and stored
    in its dtype (float32 or wider), and `predict` inverts it in float64 there
    and casts the covariance to that dtype. The probabilities and OOD scores
    move in their last digits (a float32 model's by up to 2e-5 on 2,000 rows of
    two Gaussian classes).
  - For a model on MPS, which has no float64, both run on the CPU. Summed and
    inverted in float32, the predictive variances of a GP trained on 200,000
    rows of two groups were off by up to 4% of the largest one, and now by up to
    0.2%, as on the CPU; on 1,000,000 such rows the matrix had no Cholesky factor
    (#455).
  - A cast to float16 or bfloat16 keeps the precision matrix and the
    covariance in float32, and the predictive variance and the mean-field
    scale `sqrt(1 + 25 * variance)` are computed in the covariance's dtype; the
    scale is then cast to the model's dtype.
  - `train_model` refuses with `ValueError`, after the rebuild and before each
    validation pass, a model whose precision matrix `predict` could not invert
    (the matrix plus the 1e-7 jitter, in the dtype `predict` inverts it in, has
    no Cholesky factor, as with millions of nearly equal rows), and leaves it
    untrained. The message names
    the repair, a float64 model: `model.double()`, or on MPS
    `model.cpu().double()`, with a new optimizer; for a float64 model, whose
    random features are then
    too large, `model.model.rff.feature_scale.fill_(2.0)`.
  - The update's cost is in the entry on the precision update under Changed.
- Under float16 or bfloat16 `torch.autocast`, `predict` and `forward` of a
  float32 `EquineGP` computed the predictive variance and the mean-field scale
  `sqrt(1 + 25 * variance)` in the autocast dtype: under float16 a variance
  above about 2,620 overflowed the scale, and the logits became 0 (uniform
  probabilities). Both are computed in the covariance's dtype with autocast
  off, and the scale is then cast to the logits' dtype.
- In eval mode, `EquineGP.forward` returns the GP mean divided by
  `sqrt(1 + 25 * variance)`, and autograd treated the variance as a constant, so
  the gradient was not that of the returned logits. In one example it was off by
  68% in the median, and for 5% of the inputs it pointed away from the true one.
  The gradient now includes the variance's, so input attribution through
  `forward` is exact; the logits are unchanged. On macOS, with 1,024 random
  features, a forward and backward pass takes 1.1 to 2 times as long. Autograd
  keeps one more tensor of shape (examples, random features), or two more in
  float32 for a float16 or bfloat16 model. `train_model` runs its validation pass
  without autograd (#457).
- `EquineGP.save` did not store a `mean_field_factor` or `ridge_penalty` assigned
  to `model.model`, and the loaded model predicted with 25 and 1, without a
  warning. `save` now refuses such a model, naming both values.
- An `EquineGP` cast or moved under `torch.inference_mode()` raised torch's
  `RuntimeError` when it predicted outside that mode. It now predicts as one cast
  or moved outside it does.
- `EquineProtonet.update_support` of a float16 model under bfloat16
  `torch.autocast`, or the reverse, raised `RuntimeError: Unexpected floating
  ScalarType`. The prototypes and covariances are now computed with autocast off.
- After an `EquineProtonet.update_support` under `torch.inference_mode()`, `forward`
  and `predict` raised torch's `RuntimeError` outside that mode. Both now work, and
  `forward` has the same gradient as after an update outside it.
- `train_model` of both classes, called inside `torch.autocast`, trained a poor
  model without an error: autocast keeps its half-precision copy of each weight
  until the outermost block ends, so every pass after the first optimizer step
  used the old weights. The copies are now dropped before each training pass and
  after the last step (#451).
- `EquineGP.train_model` left a precision matrix built while the weights were
  still training. The matrix is reset at the start of each epoch, and each
  training batch adds its features to it before the optimizer step changes
  the weights. The precision matrix that `predict` inverts for the GP
  variance and the OOD score was therefore a sum over the last epoch's
  batches, each computed with different weights, none with the final ones,
  and with the embedding model in training mode. After the last epoch's
  training pass, `train_model` now resets the precision matrix and passes
  every training example through the model once more, in dataset order and
  in batches of `batch_size`, under `torch.no_grad()` and with no optimizer
  step. The embedding model runs in eval mode: its BatchNorm statistics stay
  as training left them and dropout is off. The pass's batch loader draws no
  number from the global random number generator, and the pass changes no
  weight. It changes the probabilities and OOD scores that `predict` returns,
  not the predicted classes. The last epoch's validation metrics are computed
  after the pass; those of earlier epochs use the precision matrix of their
  own training pass. If the pass raises, the model counts as untrained:
  `forward`, `predict`, `calibrate_temperature` and `save` refuse it until
  `train_model` returns. A loaded model keeps the precision matrix stored in its
  file (#307).
- When an error or a `KeyboardInterrupt` stopped `EquineGP.train_model` in an
  epoch (in the embedding model, the loss, or the optimizer or scheduler
  step), the model stayed marked as trained, with every module in training
  mode and a precision matrix summed over only the batches seen before the
  error. `predict` returned OOD scores computed from that matrix, or raised an
  error that named no repair, and calibration raised `AssertionError:
  Did not reset precision matrix at start of epoch`. Now, if anything raises
  after `train_model` has checked its arguments and moved `val_metrics` to the
  device, the model counts as untrained: its training parameters are cleared,
  its precision matrix is reset and every module is in eval mode, so
  `forward`, `predict`, `calibrate_temperature` and `save` refuse it with a message
  that says to call `train_model`, and a `train_model` that returns repairs
  it. The weights keep the optimizer steps taken before the error.
  `vis_support=True` takes the support from `dataset[:]`
  instead of `dataset.tensors`, so a dataset without `tensors` (a `Subset`, for
  example) trains with it instead of raising `AttributeError` after the last
  epoch. A `dataset` whose `dataset[:]` raises or does not return the labels as
  a tensor (with `vis_support=True`, the inputs too) failed after the last
  epoch with an error that named no repair; `train_model` now raises
  `ValueError` before training, and the model is unchanged (#343).
- `EquineGP.predict` computed each OOD score in the probabilities' dtype and
  divided it by the entropy of a uniform distribution built in the default
  dtype, and built the jitter added before the precision matrix is inverted in
  the default dtype. A float16 or bfloat16 model's scores were therefore
  computed in half precision, and a float16 or bfloat16 default rounded the
  normalizing entropy to half precision; either could push scores above 1, and
  `predict` then raised an error (under `python -O` it returned them), or
  shift them slightly. Under a float64 default a float32 model's precision was
  inverted in float64 on the CPU, and `predict` raised on MPS. The scores are
  now computed in float32 or wider, clamped to [0, 1] and returned in the
  probabilities' dtype, and the jitter takes the dtype the precision matrix is
  inverted in (float64 or wider), so `predict` gives the same results under
  every default (#296).
- Under `python -O`, `EquineProtonet` accepted a `cov_type` or `pred_cov_type`
  that is not a `CovType` member, such as the string `"full"`,
  and `train_model` then raised `ValueError` without a message. The
  constructor, the `cov_type` setter and the inner `Protonet`'s
  `compute_covariance_by_type` and `regularize_covariance` now raise
  `ValueError` naming the argument, the `CovType` members and the value
  received, and that `CovType(value)` converts `'unit'`, `'diag'` or `'full'`.
- Under `python -O`, the exported utilities accepted input that only their
  icontract preconditions refused, and returned a wrong result or failed with
  an error that did not name the input. They now raise `ValueError` naming
  the argument and what to pass, in both modes, before any random draw (with
  contracts on, `icontract.ViolationError` before). Under `python -O` before:
  - `brier_score`, `brier_skill_score` and `expected_calibration_error`, with
    a `y_test` of another length than `y_hat`'s rows, broadcast a single row
    or label and returned a value, or raised a torch `RuntimeError`;
  - `generate_train_summary` with one-hot labels counted every element of the
    matrix (240 zeros and 120 ones for 120 rows of 3 classes), and with no
    labels returned an empty count;
  - `mahalanobis_distance_nosq` with a single `(dim, dim)` covariance returned
    one row per row of the matrix, as if there were `dim` classes, and with a
    covariance that is not square raised a torch `RuntimeError`;
  - `generate_support` with a `support_size` of 0 (empty supports) or -1 (all
    but one example of each class), no `selected_labels` (an empty support), a
    repeated label or two labels with the same integer part such as 0.5 and
    0.7 (merged into one key), a `train_x` longer than `train_y` (the extra
    rows never drawn), or `shuffled_indexes` without an entry for a selected
    label (`KeyError`) or with an entry for a label not selected (ignored);
  - `generate_episode` with a `support_size`, `way` or `episode_size` of 0 or
    less (empty supports, no queries, or `ZeroDivisionError` for `way=0`), a
    1-D `train_x` (1-D episodes), a `train_x` longer than `train_y` (the extra
    rows never drawn) or a 2-D `train_y` (a `ValueError` about shuffled
    indexes);
  - `stratified_train_test_split` with an `X` longer than `Y` (the extra rows
    dropped) or shorter (`IndexError`), or a `test_size` of 0.0 or at least
    1.0 (one side empty) or below 0 (the split inverted: for -0.25, a quarter
    of each class for training);
  - `get_num_examples_per_label` with a 2-D `Y` counted its elements, and
    `generate_model_metrics` and `generate_model_summary` with labels of another
    length than the predictions raised a torchmetrics `ValueError` that named
    neither argument.

  In both modes, a `train_x` shorter than `train_y` made `generate_support`
  and `generate_episode` raise `IndexError`, or return a support or episode
  from the rows present when no drawn row was missing; `generate_episode`
  raised `KeyError` for labels that are not whole numbers; and
  `generate_support` stored a single such label under its integer part. All
  three now raise the same `ValueError`, as do `generate_support` with a 2-D
  `train_y` or with a `train_y` holding a label that is not a whole number,
  selected or not, `generate_train_summary` with 0-d labels, and the three
  metrics and `stratified_train_test_split` with a 0-d `y_test` or `Y`
  (before, an `IndexError`; under `python -O`, `brier_score` and
  `brier_skill_score` returned a value).
  `generate_support` with a `support_size` above a selected class's count of
  examples raised `ValueError: Not enough support examples in class 0`, or
  `icontract.ViolationError` with contracts on when `support_size` reached the
  number of rows or, times the number of selected labels, exceeded it; a
  selected label without examples raised `ValueError: Class 3 has no
  examples.`; and a `shuffled_indexes` entry with fewer than `support_size`
  indexes gave that class a shorter support without an error, in both modes.
  These now raise a `ValueError` that names the class's count of examples, or
  the entry's length, and `support_size`, and says what to pass
  (`Class 0 has 4 example(s) in train_y; support_size 5 needs at least 5;
  pass a support_size of at most 4, or leave class 0 out of
  selected_labels.`). A selected label that `train_y`'s dtype cannot hold
  has 0 examples, and when int64 holds the label the message adds `The dtype
  float16 holds no 2049; pass int64 labels.`
  A `test_size` of 0.0, 1.0 or outside (0, 1) raises
  `ValueError` in both modes; an `int` `test_size` is a type error while
  contracts are on (beartype's `BeartypeCallHintParamViolation`) and
  `ValueError` under `python -O`. EQUINE 0.1.8 behaved the same, except
  that `mahalanobis_distance_nosq` raised a torch `RuntimeError` for a single
  `(dim, dim)` covariance in both modes, `generate_support` raised
  `IndexError` for a shorter `train_x` whenever a selected label had a row
  past its end and, for a selected label without examples, `AssertionError`
  (under `python -O`, an empty support for it), and `generate_episode` under
  `python -O` returned an episode of 3-D supports for a 2-D `train_y`.
- Under `python -O`, `EquineGP` and `EquineProtonet` accepted input that only
  an icontract precondition refused, and returned a wrong result, trained or
  changed the model, or failed with an error that did not name the input.
  They now raise `ValueError` naming the argument and what to pass, in both
  modes, before the model, its buffers, its support or the random number
  generator change (with contracts on, `icontract.ViolationError` before).
  Under `python -O` before:
  - `EquineGP.update_support` with a `support_size` of 0 (empty supports and
    NaN prototypes) or -1 (all but one example of each class), and
    `EquineGP.train_model(vis_support=True)` with such a `support_size` (the
    same support, after training);
  - `EquineGP.train_model` with a `batch_size` larger than the dataset, such as
    the default 64 on fewer than 64 rows, trained, and the check that refuses
    to predict before an epoch's data has been seen could no longer fire;
  - `EquineGP.forward`, `predict` and calibration on a model that was
    not trained raised `RuntimeError: Not seen sufficient data for precision
    matrix`, or `Did not reset precision matrix at start of epoch` after
    adding the batch to the Laplace precision matrix (calibration, and
    `forward` in training mode). They now say to call `train_model` first;
  - `EquineGP.compute_prototypes` on a model without a support raised
    `RuntimeError: stack expects a non-empty TensorList`, and `get_support` on
    either class and `EquineGP.get_prototypes` returned an empty dict or tensor
    (`EquineGP.get_support` after `train_model` without `vis_support`
    included). They now say to call `train_model` (with `vis_support=True` for
    `EquineGP`) or `update_support` first;
  - `EquineProtonet.update_support` and `train_model` with a `calib_frac`
    below 0 inverted the split (for -0.25, three quarters of each class held
    out for calibration), and with 0.0 or at least 1.0 raised a `ValueError`
    that named a class's count of examples after the split or, with
    `min_kde_samples` set, the pooled KDE (`train_model`: after training);
    `update_support` with `calib_x` ignored such a `calib_frac`;
  - `EquineProtonet.update_support` with a `support_x` longer than `support_y`
    ignored the extra rows, and with `calib_frac` and a shorter `support_x`
    raised `IndexError`;
  - `EquineProtonet.train_model` with 1-D inputs and a positive
    `num_episodes` trained on 1-D episodes.

  In both modes, `EquineGP.update_support` with no examples raised
  `RuntimeError: stack expects a non-empty TensorList` after replacing the
  support and its embeddings, which left the old prototypes;
  `EquineProtonet.update_support` with `calib_x` and a `support_x` shorter than
  `support_y` raised `IndexError`; `EquineProtonet.get_prototypes` on a model
  without a support raised `AttributeError`; and
  `EquineProtonet.train_model` trained on 1-D inputs with `num_episodes=0`.
  These now raise the same `ValueError` before anything changes. An `int`
  `calib_frac` is a type error while contracts are on (beartype's
  `BeartypeCallHintParamViolation`) and `ValueError` under `python -O`.
  EQUINE 0.1.8 behaved the same, except under `python -O`:
  `EquineGP.forward` and `predict` on a model that was not trained returned
  logits or predictions after adding the batch to the precision matrix, and
  calibration ran;
  `EquineProtonet.update_support` with a `calib_frac` of at least 1.0 raised
  `RuntimeError: stack expects a non-empty TensorList`, and with 0.0 scipy's
  `ValueError`, after replacing the support; and `EquineProtonet.train_model`
  with a `calib_frac` of at least 1.0 raised a `ValueError` about the way
  being above the number of labels, and with 0.0 scipy's `ValueError` after
  training. 0.1.8 had no `calib_x` or `min_kde_samples`.
- `brier_skill_score` built its random-guess baseline in the default dtype, so
  for float64 probabilities its result differed from the definition by up to
  about 4e-7 (the largest difference over 2000 random inputs). The baseline
  now has `y_hat`'s dtype; with float32 probabilities under the float32 default
  dtype the result is unchanged.
- Under a non-CPU default device (`torch.set_default_device("mps")`), both
  models on `device="cpu"` or `device="mps"` (on the CPU also in float64) train,
  calibrate, update their support,
  predict, save and load with both loaders, and `upgrade_model_file` converts a
  0.1.8 file. EQUINE creates its own tensors on a named device whatever the
  default: random draws (episodes, supports, splits, `EquineGP`'s shuffled batch
  order and its random features and weights at construction) and values bound
  for NumPy or the file on the CPU. From one seed, an `EquineProtonet` on the
  CPU trains and predicts the same bits under either default, and an `EquineGP`
  is built with the same weights; its training differs, as the `DataLoader`
  draws one number per epoch from the default device's generator. Under the CPU
  default the draws and results are unchanged. In 0.1.8 under the MPS default,
  `EquineGP`'s training and calibration raised `RuntimeError: Expected a
  'mps:0' generator device but found 'cpu'` on either device, and with
  `device="cpu"` `EquineProtonet.train_model`, both `update_support` methods and
  both `predict` methods raised `RuntimeError` (indices or tensors on two
  devices); an `EquineProtonet` on MPS worked. Run on MPS (macOS, torch 2.14.1
  and 2.15.0); CUDA was not run.
